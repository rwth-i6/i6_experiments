"""Guard: one LoRA overlay implementation for Haru / BayLing / Lychee, and one text-mode probe loop.

Both were per-architecture copies until 2026-12-03 (``duplex.lora_overlay.LoraOverlay``, ``text_mode_probe.probe``).

LoRA, on the real adapter classes (Haru: the tiny real model of ``check_haru_duplex``; BayLing / Lychee: their real
class over a stub LM with the same ``model.layers`` / ``lm_head`` shape):
  L1. ONE COPY. Each class gets add / state / load / config / save / overlay from ``LoraOverlay`` and defines none.
  L2. PARAMS. ``add_lora`` returns exactly the model's ``lora_*`` parameters in ``named_parameters`` order (the
      optimizer state of a resumed run is indexed by it), only they train, the targets are the family's
      (Haru: every LM linear; BayLing / Lychee: the decoder layers, never ``lm_head``; Lychee ``first_layer``).
  L3. FILES. ``save_checkpoint`` writes ``checkpoints/checkpoint_<step:06d>/consolidated/``: ``lora.safetensors``
      byte-equal to ``safetensors.torch.save(lora_state())`` (what every old copy wrote) and ``config.json``
      byte-equal to the old literal per family; ``release=False`` writes no ``config.json``.
  L4. LOAD. A file in the old format loads through ``load_overlay`` tensor-identical; another rank, or (Lychee)
      another ``first_layer``, is refused.
  L5. ATOMIC. A kill inside the weights write leaves the previous ``lora.safetensors`` intact; a kill while
      ``config.json`` is written leaves the step unreleased. CAN FAIL: BayLing's / Lychee's old save (both), Haru's
      old save (``config.json`` through ``open`` + ``json.dump``): mutants ``nonatomic_save``, ``handle_config``,
      ``direct_write_text`` (``config.json`` by ``Path.write_text`` in place);
      ``own_copy`` (a family re-defining ``save_checkpoint``) and ``override_no_super`` (a ``load_overlay`` override
      that does not call ``super().load_overlay``) fail L1. An override that does call it (Haru's, adding the
      user-text channel) passes L1 (AST check).
Probe, driving the real ``text_mode_probe.main`` / ``probe`` over fake LMs on CPU:
  P1. ONE LOOP. Exactly one ``for ... in range(args.max_new)`` in the module, inside ``probe``.
  P2. SAME ROWS as the two old loops (kept below as the reference): codes LM (PersonaPlex / Moshi path) 5-shot
      greedy, 5-shot sampled, persona greedy and sampled; the KV-cache LM path with masked silent ids
      (``silent_argmax``). CAN FAIL: mutants ``probe_no_stop`` (ignores the next "Question"), ``probe_cut_persona``
      (first-sentence cut on a persona reply).

moshi_family venv, CPU, ~1 min (from the setup root or a worktree view)::

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'CUDA_VISIBLE_DEVICES= \\
        PYTHONPATH=recipe \\
        python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/inference/check_lora_overlay.py [--mutant M]'
"""

import argparse
import ast
import contextlib
import inspect
import io
import json
import os
import pathlib
import sys
import tempfile
import textwrap

import torch

FAILS: list[str] = []
MUTANTS = (
    "nonatomic_save", "handle_config", "direct_write_text", "own_copy", "override_no_super", "probe_no_stop",
    "probe_cut_persona",
)  # fmt: skip
LORA_METHODS = ("add_lora", "lora_state", "load_lora", "lora_config", "save_checkpoint", "load_overlay")


def read(path: str) -> str:
    with open(path) as f:
        return f.read()


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def calls_super(fn, name: str) -> bool:
    """Whether ``fn``'s body calls ``super().<name>(...)`` (an extension of the base method, not a second copy)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == name
        and isinstance(n.func.value, ast.Call)
        and isinstance(n.func.value.func, ast.Name)
        and n.func.value.func.id == "super"
        for n in ast.walk(tree)
    )


def own_lora_copies(cls) -> list[str]:
    """The LoRA methods ``cls`` defines itself WITHOUT calling ``super()`` of the same name (an override that extends
    ``LoraOverlay``'s method, e.g. Haru's ``load_overlay`` adding the user-text channel, is not a copy)."""
    return [m for m in LORA_METHODS if m in cls.__dict__ and not calls_super(cls.__dict__[m], m)]


def _override_no_super(self, path, *, rank, scaling=2.0, **placement):
    from speech_llm.full_duplex.moshi_family.duplex.lora_overlay import LoraOverlay

    return LoraOverlay.load_overlay(self, path, rank=rank, scaling=scaling, **placement)  # bypasses super()


def mutate(obj, name: str, *pairs: tuple[str, str]):
    """Re-define ``obj.name`` from its own source with each ``old`` -> ``new`` (every one must apply)."""
    fn = getattr(obj, name)
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in pairs:
        assert src.count(old) == 1, (name, old)
        src = src.replace(old, new)
    ns = {**sys.modules[fn.__module__].__dict__, "json": json}
    exec(compile(src, f"<mutant {name}>", "exec"), ns)
    setattr(obj, name, ns[name])


# ------------------------------------------------------------------ LoRA


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = torch.nn.Linear(8, 8)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Linear(16, 8))


class Inner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(10, 8)
        self.layers = torch.nn.ModuleList([Block() for _ in range(4)])


class StubLM(torch.nn.Module):
    """The shape BayLing's GLM and Lychee's trunk have for LoRA: ``model.layers`` + a shared ``lm_head``."""

    def __init__(self):
        super().__init__()
        self.model = Inner()
        self.lm_head = torch.nn.Linear(8, 10)


def families():
    """(name, factory() -> a fresh adapter, placement kwargs, old config.json text) per family."""
    from speech_llm.full_duplex import moshi_family
    from speech_llm.full_duplex.moshi_family.bayling.duplex import BayLingDuplex
    from speech_llm.full_duplex.moshi_family.haru import duplex as hd
    from speech_llm.full_duplex.moshi_family.haru.session import DuplexConfig
    from speech_llm.full_duplex.moshi_family.lychee.duplex import LycheeDuplex

    sys.path.insert(0, os.path.join(os.path.dirname(moshi_family.__file__), "haru", "tests"))
    from check_haru_duplex import tiny_model

    def stub(cls):
        def make():
            torch.manual_seed(0)
            a = object.__new__(cls)
            a.model = StubLM()
            return a

        return make

    haru_model = tiny_model()
    import copy

    def haru():
        return hd.HaruDuplex(copy.deepcopy(haru_model), config=DuplexConfig(codec_backend="torch"))

    cfg = '{"family": "%s", "lora": {"enable": true, "rank": 4, "scaling": 2.0%s}}'
    return [
        ("haru", hd.HaruDuplex, haru, {}, cfg % ("haru", "")),
        ("bayling", BayLingDuplex, stub(BayLingDuplex), {}, cfg % ("bayling", "")),
        ("lychee", LycheeDuplex, stub(LycheeDuplex), {}, cfg % ("lychee", ', "first_layer": 0')),
        ("lychee@2", LycheeDuplex, stub(LycheeDuplex), {"first_layer": 2}, cfg % ("lychee", ', "first_layer": 2')),
    ]


class Kill(Exception):
    pass


def check_lora(fams) -> None:
    import safetensors.torch as st

    from speech_llm.full_duplex.moshi_family.duplex.lora_overlay import LoraOverlay

    for name, cls, make, place, cfg_text in fams:
        if "@" not in name:
            own = own_lora_copies(cls)
            check(issubclass(cls, LoraOverlay) and not own, f"L1 {name}: LoRA methods only from LoraOverlay {own}")
        a = make()
        params = a.add_lora(4, 2.0, **place)
        expect = [q for n, q in a.model.named_parameters() if "lora_" in n]
        trains = [q for q in a.model.parameters() if q.requires_grad]
        check(
            len(params) == len(expect) > 0
            and all(p is q for p, q in zip(params, expect))
            and len(trains) == len(params)
            and all(p is q for p, q in zip(trains, params)),
            f"L2 {name}: add_lora = the model's lora_* parameters in order, only they train",
        )
        names = [n for n, _ in a.model.named_parameters() if "lora_" in n]
        if name == "haru":
            ok = all(n.startswith("lm.") for n in names)
        else:
            first = place.get("first_layer", 0)
            ok = not any("lm_head" in n or "embed" in n for n in names) and {
                int(n.split(".")[2]) for n in names
            } == set(range(first, 4))
        check(ok, f"L2 {name}: adapters on the family's targets only")
        with torch.no_grad():
            for q in params:
                q.normal_(0, 0.1)
        state = a.lora_state()
        with tempfile.TemporaryDirectory() as td:
            path = a.save_checkpoint(td, 7, rank=4, scaling=2.0, **place)
            d = os.path.join(td, "checkpoints", "checkpoint_000007", "consolidated")
            with open(os.path.join(d, "lora.safetensors"), "rb") as f:
                saved = f.read()
            with open(os.path.join(d, "config.json")) as f:
                cfg = f.read()
            check(
                path == os.path.join(d, "lora.safetensors") and saved == st.save(state) and cfg == cfg_text,
                f"L3 {name}: lora.safetensors / config.json bytes as the old copies wrote ({cfg})",
            )
            a.save_checkpoint(td, 8, rank=4, scaling=2.0, release=False, **place)
            d8 = os.path.join(td, "checkpoints", "checkpoint_000008", "consolidated")
            check(sorted(os.listdir(d8)) == ["lora.safetensors"], f"L3 {name}: release=False writes weights only")

            old = os.path.join(td, "old.safetensors")
            st.save_file(state, old)  # the old copies' format
            b = make()
            b.load_overlay(old, rank=4, scaling=2.0, **place)
            got = b.lora_state()
            check(
                set(got) == set(state) and all(torch.equal(got[k], state[k]) for k in state)
                and not any(q.requires_grad for q in b.model.parameters()),
                f"L4 {name}: an old-format adapter loads tensor-identical, frozen",
            )  # fmt: skip
            refused = []
            for bad in [{"rank": 8, **place}] + ([{"rank": 4, "first_layer": 1}] if "lychee" in name else []):
                try:
                    make().load_overlay(old, scaling=2.0, **bad)
                    refused.append(False)
                except (AssertionError, RuntimeError):
                    refused.append(True)
            check(all(refused), f"L4 {name}: another rank / placement is refused")

            # L5 kill inside the weights write: the previous complete file must survive
            real_save_file = st.save_file

            def killed_save(sd, filename, metadata=None):
                with open(filename, "wb") as f:
                    f.write(b"partial")
                raise Kill

            st.save_file = killed_save
            try:
                a.save_checkpoint(td, 7, rank=4, scaling=2.0, **place)
            except Kill:
                pass
            finally:
                st.save_file = real_save_file
            with open(os.path.join(d, "lora.safetensors"), "rb") as f:
                check(f.read() == saved, f"L5 {name}: a kill in the weights write leaves the old weights intact")

            # L5 kill in the middle of the config.json bytes (whatever writes them: a handle + json.dump or
            # Path.write_text): the step must stay unreleased
            real_dump, real_write_text = json.dump, pathlib.Path.write_text

            def killed_dump(obj, fp, **kw):
                fp.write('{"fam')
                raise Kill

            def killed_write_text(self, data, *args, **kw):
                with open(self, "w") as f:
                    f.write(data[: len(data) // 2])
                raise Kill

            json.dump, pathlib.Path.write_text = killed_dump, killed_write_text
            try:
                a.save_checkpoint(td, 9, rank=4, scaling=2.0, **place)
            except Kill:
                pass
            finally:
                json.dump, pathlib.Path.write_text = real_dump, real_write_text
            d9 = os.path.join(td, "checkpoints", "checkpoint_000009", "consolidated")
            check(not os.path.exists(os.path.join(d9, "config.json")),
                  f"L5 {name}: a kill while config.json is written leaves the step unreleased")  # fmt: skip


# ------------------------------------------------------------------ probe

V, K = 40, 3
WORDS = ["Lima", ".", "Question", "St", " ", "Paris", "x", "is", "y", "Mr", "!", "Answer", "z"]


class FakeSP:
    """Ids >= 4 decode to WORDS; text encodes char by char."""

    def encode(self, s):
        return [4 + (ord(c) % (V - 4)) for c in s]

    def decode(self, ids):
        return "".join(WORDS[(i - 4) % len(WORDS)] if i >= 4 else "<s>" for i in ids)


def fake_logits(table, hist) -> torch.Tensor:
    """Deterministic next-token logits of a token history: the last two tokens and the whole history's sum."""
    return table[hist[-1]] + 0.5 * table[hist[-2]] + 2.0 * table[sum(hist) % V]


class FakeCodesLM:
    """A deterministic text head over the delayed codes ``[1, K, S]`` (:func:`fake_logits` of the text row)."""

    num_codebooks, zero_token_id = K, -1

    def __init__(self):
        g = torch.Generator().manual_seed(5)
        self.table = torch.randn(V, V, generator=g) * 3

    def _get_initial_token(self):
        return torch.full((1, K, 1), V - 1, dtype=torch.long)

    def forward_text(self, delayed):
        assert bool((delayed[0, 1:, 1:] == self.zero_token_id).all()), "audio codebooks must be the zero token"
        t = delayed[0, 0].tolist()
        logits = torch.zeros(1, 1, len(t) - 1, V)
        logits[0, 0, -1] = fake_logits(self.table, t)
        return None, logits


class FakeHF:
    """A KV-cache causal LM: the cache is the token history; :func:`fake_logits`, the silent ids favoured."""

    device = "cpu"

    def __init__(self, favoured):
        self.table, self.favoured = FakeCodesLM().table, favoured

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        hist = (past_key_values or []) + input_ids[0].tolist()
        lg = fake_logits(self.table, hist).clone()
        lg[self.favoured] += 2.5
        return argparse.Namespace(logits=lg[None, None].expand(1, len(input_ids[0]), V), past_key_values=hist)


def old_codes_loop(lm, sp, args, rows, out) -> None:
    """The old ``main()`` loop (PersonaPlex / Moshi), verbatim but for the device: the reference for P2."""
    from speech_llm.full_duplex.moshi_family.training.text_mode_probe import SHOTS, first_sentence

    initial, zero = lm._get_initial_token(), lm.zero_token_id
    fwd = lm.forward_text
    prefix = " ".join(f"Question: {q} Answer: {a}." for q, a in SHOTS)
    persona = args.prompt == "persona"
    if persona:
        from speech_llm.full_duplex.moshi_family.personaplex.components import (
            SystemPrompt,
            encode_system_prompt,
            question_context,
        )
        from speech_llm.full_duplex.moshi_family.personaplex.engine import DEFAULT_SYSTEM_PROMPT
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    def pick(logits):
        logits = logits.float()
        if persona:
            logits[:4] = float("-inf")
        if args.temp <= 0:
            return int(logits.argmax())
        top = torch.topk(logits, args.top_k)
        probs = torch.softmax(top.values / args.temp, dim=-1)
        return int(top.indices[torch.multinomial(probs, 1, generator=gen)])

    with open(out, "w") as f:
        for row in rows:
            if persona:
                text = SystemPrompt(
                    DEFAULT_SYSTEM_PROMPT, context_provider=lambda _k: question_context(row["question"])
                )
                ids = encode_system_prompt(sp, text.text_for("q"))
            else:
                ids = sp.encode(f"{prefix} Question: {row['question']} Answer:")
            out_ids = []
            for _ in range(args.max_new):
                seq = ids + out_ids
                codes = torch.full((1, K, len(seq)), zero, dtype=torch.long)
                codes[0, 0] = torch.tensor(seq)
                delayed = torch.cat([initial.to(codes), codes], dim=2)
                _, text_logits = fwd(delayed)
                out_ids.append(pick(text_logits[0, 0, -1]))
                if persona:
                    continue
                if "Question" in sp.decode([i for i in out_ids if i >= 4]):
                    break
            ans = sp.decode([i for i in out_ids if i >= 4]).split("Question")[0].strip()
            if not persona:
                ans = first_sentence(ans)
            f.write(json.dumps({**row, "transcription": ans}) + "\n")


def old_text_loop(lm, args, rows, out) -> None:
    """The old ``text_lm_main`` loop (Haru / HF causal): the reference for P2."""
    from speech_llm.full_duplex.moshi_family.training.text_mode_probe import SHOTS, postprocess

    prefix = " ".join(f"Question: {q} Answer: {a}." for q, a in SHOTS)
    with open(out, "w") as f:
        for row in rows:
            before = lm.silent_argmax
            lm.prefill(lm.encode(f"{prefix} Question: {row['question']} Answer:"))
            out_ids = []
            for _ in range(args.max_new):
                out_ids.append(lm.next())
                if "Question" in lm.decode(out_ids):
                    break
            rec = {**row, "transcription": postprocess(lm.decode(out_ids))}
            rec["silent_argmax"] = lm.silent_argmax - before
            f.write(json.dumps(rec) + "\n")


def fake_text_lm(tmp):
    lm = object.__new__(tmp.TextLM)  # the HF branch of __init__ without a download
    banned = [4 + WORDS.index("x"), 4 + WORDS.index("z")]  # as Haru's PAD / EOP: masked and counted
    lm.torch, lm.silent_argmax, lm.family, lm.lm = torch, 0, "hf_causal", FakeHF(banned)
    sp = FakeSP()
    lm.encode, lm.decode = sp.encode, sp.decode
    lm.banned = banned
    lm.report_silent = True
    return lm


def check_probe() -> None:
    from speech_llm.full_duplex.moshi_family.training import text_mode_probe as tmp

    tree = ast.parse(inspect.getsource(tmp))
    loops = [
        fn.name
        for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef)
        for node in ast.walk(fn)
        if isinstance(node, ast.For) and "args.max_new" in ast.unparse(node.iter)
    ]
    check(loops == ["probe"], f"P1 one decoding loop, in probe ({loops})")

    with tempfile.TemporaryDirectory() as td:
        q = os.path.join(td, "q.jsonl")
        qs = ["What is the capital of Peru?", "Who wrote it?", "Where is St. Louis?", "Name a planet.", "Why?"]
        rows = [{"index": i, "question": s, "answer": "a", "aliases": [], "category": "c"} for i, s in enumerate(qs)]
        with open(q, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        fake = FakeCodesLM()
        real_load, real_device = tmp.load_lm, tmp.CodesTextLM.device
        tmp.load_lm = lambda _args: (fake, FakeSP(), torch)
        tmp.CodesTextLM.device = "cpu"
        try:
            for prompt, temp, max_new in [("fewshot", 0.0, 24), ("fewshot", 0.9, 24), ("persona", 0.0, 9),
                                          ("persona", 0.9, 9), ("fewshot", 0.0, 3)]:  # fmt: skip
                new, ref = os.path.join(td, "new.jsonl"), os.path.join(td, "ref.jsonl")
                argv = ["x", "--family", "personaplex", "--hf_repo", "r", "--questions", q, "--out", new,
                        "--prompt", prompt, "--temp", str(temp), "--seed", "3", "--max_new", str(max_new)]  # fmt: skip
                sys.argv = argv
                with contextlib.redirect_stdout(io.StringIO()):
                    tmp.main()
                args = argparse.Namespace(prompt=prompt, temp=temp, top_k=25, seed=3, max_new=max_new)
                old_codes_loop(fake, FakeSP(), args, rows, ref)
                a, b = read(new), read(ref)
                answers = [json.loads(x)["transcription"] for x in a.splitlines()]
                check(a == b, f"P2 codes LM {prompt} temp {temp} max_new {max_new}: rows == the old loop {answers}")
        finally:
            tmp.load_lm, tmp.CodesTextLM.device = real_load, real_device

        for max_new in (24, 4):
            args = argparse.Namespace(family="hf_causal", hf_repo="r", questions=q, overlay=None, limit=None,
                                      max_new=max_new, prompt="fewshot", temp=0.0)  # fmt: skip
            new, ref = os.path.join(td, "new.jsonl"), os.path.join(td, "ref.jsonl")
            with contextlib.redirect_stdout(io.StringIO()):
                tmp.probe(fake_text_lm(tmp), argparse.Namespace(**vars(args), out=new))
            old_text_loop(fake_text_lm(tmp), args, rows, ref)
            a, b = read(new), read(ref)
            silent = [json.loads(x)["silent_argmax"] for x in a.splitlines()]
            answers = [json.loads(x)["transcription"] for x in a.splitlines()]
            check(
                a == b and any(silent),
                f"P2 KV-cache LM max_new {max_new}: rows == the old loop {answers}, silent {silent}",
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=MUTANTS)
    mutant = ap.parse_args().mutant
    torch.set_grad_enabled(True)
    from speech_llm.full_duplex.moshi_family.training import text_mode_probe as tmp
    from speech_llm.full_duplex.moshi_family.duplex.lora_overlay import LoraOverlay

    fams = families()
    # BayLing's / Lychee's old save: weights straight to the final name, config.json through a handle
    weights = ("save_tensors(Path(path), self.lora_state())",
               "__import__('safetensors.torch').torch.save_file(self.lora_state(), path)")  # fmt: skip
    # Haru's old save: atomic weights, config.json through a handle
    handle = (
        "write_checkpoint_config(Path(d), self.lora_config(rank, scaling, **placement))",
        "json.dump(self.lora_config(rank, scaling, **placement), open(os.path.join(d, 'config.json'), 'w'))",
    )
    if mutant == "nonatomic_save":
        mutate(LoraOverlay, "save_checkpoint", weights, handle)
    if mutant == "handle_config":
        mutate(LoraOverlay, "save_checkpoint", handle)
    if mutant == "direct_write_text":
        mutate(
            LoraOverlay,
            "save_checkpoint",
            (handle[0], "Path(d, 'config.json').write_text(json.dumps(self.lora_config(rank, scaling, **placement)))"),
        )
    if mutant == "own_copy":
        fams[0][1].save_checkpoint = LoraOverlay.save_checkpoint
    if mutant == "override_no_super":
        fams[0][1].load_overlay = _override_no_super
    if mutant == "probe_no_stop":
        mutate(tmp, "probe", ('if lm.stops and "Question" in lm.decode(out_ids):', "if False:"))
    if mutant == "probe_cut_persona":
        mutate(tmp, "probe", ('ans = postprocess(text) if lm.stops else text.split("Question")[0].strip()',
                              "ans = postprocess(text)"))  # fmt: skip
    check_lora(fams)
    check_probe()
    print(f"{len(FAILS)} FAILED" if FAILS else "ALL PASS", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

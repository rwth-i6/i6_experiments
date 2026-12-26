"""Guard: the pre-existing bugs found by the 2026-12-03 code reviews, each fixed and driven through its real code.

  a. PERSONA PROMPTS. ``AttachPersonaPrompts(with_other_side=True)`` refuses ``other_prompt_set == prompt_set`` when a
     level reads a prompt set (every prompt would land on the assistant side, the other side would get none);
     minimal-only reads none and builds. Mutant ``persona_equal``.
  b. MOSHIRAG LOAD. ``CheckpointInfo.get_moshi(skip_conditioners=...)`` twice on one object: both loads see the
     config without the skipped conditioners (in the conditioners and every fuser list), the object's config keeps
     them. Mutant ``moshirag_shared`` (the skips pop the object's own config).
  c. CONCAT REPEATED ROW. A row twice in one knowledge-concat item with ``user_augment``: each piece's user channel is
     its OWN stored draw (an independent replay), also when the two draws differ. Mutant ``concat_by_row`` (rows keyed
     by row: the later piece's draw overwrites the earlier one).
  d. LORA REWRITE. ``LoraOverlay.save_checkpoint(release=False)`` over a released step removes its ``config.json``
     once the new weights are complete (unreleased until the caller commits); a failed write keeps the previous
     release. Mutants ``lora_keep_config``, ``lora_remove_first``.
  1. ATTENTION PLOT. ``PlotAttentionWeightsJobV2._save_overlays``: every subplot's centre-of-gravity overlay is drawn
     from that subplot's own matrix. Mutant ``cog_last`` (the last matrix for all). The CTC alignment line of each
     subplot is drawn with that subplot's own label count (mutant ``ctc_last_labels``).
  3. SELFPLAY COPY. ``_CopyIndex.lookup`` on a corpus without one n-gram finds nothing (before: IndexError).
     Mutant ``copy_empty_crash``.
  4. CHATTERBOX LIMIT 0. ``chatterbox_inference.main --limit 0 --out_hf`` exports an empty range, never a stale
     ``dialogue_0``, and that export is an empty dataset. Mutants ``chatterbox_stale``, ``chatterbox_empty_crash``.
  5. CHATTERBOX CACHE. ``_export_hf`` removes its generator cache when the save fails. Mutant ``chatterbox_leak``.
  8. EXTRACT VALS. ``find_intermediary_wer`` on an empty recog dir reports it (before: TypeError). Mutant
     ``extract_empty``.
  m. MIXING EMPTY CHILD. ``MixingDataset2`` with an empty child of known length is at that child's end at once
     (before: ZeroDivisionError): ``wait`` and ``wrap_around`` drop it and mix the rest, ``early_exit`` ends the
     epoch, all children empty is an empty epoch. Mutants ``mixing_empty_not_at_end``, ``mixing_empty_wraps``.
     A child whose ``num_seqs`` is unknown (``NotImplementedError``) is read by its own index until it ends (before:
     ``TypeError`` on ``% None``). Mutant ``mixing_unknown_len``.
  t. SCLITE PRA. ``_pra_word_counts`` and ``FigureOutHowManyCorrectWordsAreBungedUp.read_report_dir`` count the last
     utterance of a ``sclite.pra`` that has no trailing blank line (before: dropped). Mutants ``pra_tail_counts``,
     ``pra_tail_report``.
  s. TOKEN SUBSTITUTION. ``SimulateTokenSubstitution(seed=...)`` (2026-12-07): two runs with one seed write the same
     file, and no replacement is a special label (unknown / bos / eos); ``seed=None`` hashes as before the knob (the
     legacy unseeded path). Mutants ``subst_unseeded`` (global ``random``), ``subst_special`` (any label id).

Setup venv, CPU, ~1 min (setup root or a worktree view)::

    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loaders/check_review_fixes.py [--mutant M]
"""

import argparse
import contextlib
import gzip
import inspect
import io
import json
import os
import sys
import tempfile
import textwrap
import types

sys.path[:0] = ["recipe", "recipe/sisyphus", "recipe"]

import numpy as np  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def mutate(owner, name: str, old: str, new: str) -> None:
    """Re-define ``owner.name`` from its own source with ``old`` -> ``new`` (the mutation must apply)."""
    fn = inspect.getattr_static(owner, name)
    fn = getattr(fn, "__func__", fn)
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(old) == 1, (name, old)
    mod = sys.modules[fn.__module__]
    ns = mod.__dict__ if owner is mod else dict(mod.__dict__)  # a module function sees the test's patched globals
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), ns)
    setattr(owner, name, ns[name])


def stub_module(name: str, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    m.__getattr__ = lambda attr: type(attr, (), {})  # any other name imported from it
    sys.modules[name] = m
    return m


# ---------------------------------------------------------------------------------------------------- a. persona
def check_persona(mutant):
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm import persona_prompts as pp

    if mutant == "persona_equal":
        mutate(pp.AttachPersonaPrompts, "__init__",
               'assert other_prompt_set != prompt_set, '
               'f"other_prompt_set must differ from prompt_set ({prompt_set!r})"',
               "pass")  # fmt: skip
    kw = {"train_data": tk.Path("/x/train"), "context_data": tk.Path("/x/ctx"), "voice_codes": tk.Path("/x/voice"),
              "prompt_data": [tk.Path("/x/prompts")], "per_read": True, "with_other_side": True}  # fmt: skip
    full = {"minimal": 1.0, "full": 1.0}
    pp.AttachPersonaPrompts(**kw, level_weights=full, prompt_set="s", other_prompt_set="s|other")  # control: builds
    # minimal-only reads no prompt set: equal names are harmless there
    pp.AttachPersonaPrompts(**kw, level_weights={"minimal": 1.0}, prompt_set="s", other_prompt_set="s")
    try:
        pp.AttachPersonaPrompts(**kw, level_weights=full, prompt_set="s", other_prompt_set="s")
        refused = False
    except AssertionError:
        refused = True
    check(refused, "a persona: with_other_side refuses other_prompt_set == prompt_set when a prompt set is read")


# ---------------------------------------------------------------------------------------------------- b. moshirag
def check_moshirag(mutant):
    from speech_llm.full_duplex.external_models.moshirag.models import loaders

    if mutant == "moshirag_shared":
        mutate(
            loaders.CheckpointInfo,
            "get_moshi",
            "lm_config = copy.deepcopy(self.lm_config)",
            "lm_config = self.lm_config",
        )
    ck = object.__new__(loaders.CheckpointInfo)
    cfg = {
        "dim": 8,
        "conditioners": {"a": {}, "b": {}, "c": {}},
        "fuser": {"sum": ["a", "b", "c"], "cross": ["b"], "x": "n"},
    }
    for k, v in {"lm_config": json.loads(json.dumps(cfg)), "moshi_weights": None, "lora_weights": None,
                 "model_type": "moshi"}.items():  # fmt: skip
        object.__setattr__(ck, k, v)
    seen = []
    real = loaders.get_moshi_lm
    loaders.get_moshi_lm = lambda filename, lm_kwargs=None, **kw: seen.append(json.loads(json.dumps(lm_kwargs)))
    try:
        for _ in range(2):
            ck.get_moshi(load_weight=False, skip_conditioners=["a", "b"])
        err = None
    except Exception as e:  # the shared-config mutant: the second pop of "a" raises KeyError
        err = e
    finally:
        loaders.get_moshi_lm = real
    want = {"dim": 8, "conditioners": {"c": {}}, "fuser": {"sum": ["c"], "cross": [], "x": "n"}}
    check(err is None and len(seen) == 2 and all(s == want for s in seen),
          f"b moshirag: two loads with skips both see the config without them ({err!r})")  # fmt: skip
    check(ck.lm_config == cfg, "b moshirag: the CheckpointInfo keeps its config")


# ---------------------------------------------------------------------------------------------------- c. concat
F, FR, WINDOW = 75, 12.5, 300


class Tok:
    n_q, frame_rate, num_frames = 16, FR, WINDOW
    cfg = argparse.Namespace(onset_floor=False)

    def __init__(self):
        self.items = []

    def build_codes_stored(self, ca, cu, words, *, system_prompt=None, voice_codes=None):
        self.items.append(np.asarray(cu))
        return None, None


def concat_table(td, n_rows=3):
    from datasets import Dataset

    from speech_llm.full_duplex.moshi_family.training.train_data_common import read_arrow_table

    rng = np.random.default_rng(0)
    rows = {
        k: []
        for k in (
            "id",
            "codes_assistant",
            "codes_user",
            "n_codebooks",
            "n_frames",
            "frame_rate",
            "alignments",
            "context",
            "voice_codes",
            "codes_user_aug",
            "n_user_aug",
            "user_aug_json",
        )
    }
    for r in range(n_rows):
        rows["id"].append(f"row{r}")
        for col in ("codes_assistant", "codes_user"):
            rows[col].append(rng.integers(0, 2048, size=8 * F).astype(np.int16).tolist())
        rows["n_codebooks"].append(8)
        rows["n_frames"].append(F)
        rows["frame_rate"].append(FR)
        rows["alignments"].append([{"text": f"w{j}", "start": 0.3 + 0.9 * j, "end": 0.8 + 0.9 * j, "speaker": ""}
                                   for j in range(5)])  # fmt: skip
        rows["context"].append("You are helpful.")
        rows["voice_codes"].append([1] * (8 * 30))
        rows["codes_user_aug"].append(rng.integers(0, 2048, size=2 * 8 * F).astype(np.int16).tolist())
        rows["n_user_aug"].append(2)
        rows["user_aug_json"].append(json.dumps({"clean_prob": 0.3}))
    path = os.path.join(td, "corpus")
    Dataset.from_dict(rows).save_to_disk(path)
    return read_arrow_table(path)


def check_concat(mutant):
    from speech_llm.full_duplex.moshi_family.corpora import knowledge_concat as kc

    if mutant == "concat_by_row":
        mutate(kc, "assemble", "ra, ru, words = rows[i]",
               "ra, ru, words = rows[max(j for j, q in enumerate(plan.pieces) if q.row == p.row)]")  # fmt: skip
    meta = kc.ConcatMeta(n_frames=np.full(3, F), user_start=np.zeros(3), last_asst_start=np.full(3, 2.0),
                         ans_end=np.full(3, 4.6), ok=np.ones(3, bool), barge_ok=np.ones(3, bool),
                         silence_filler=np.full((8, 40), 7, dtype=np.int64))  # fmt: skip
    seed = [3, 5]
    with tempfile.TemporaryDirectory() as td:
        t = concat_table(td)

        def same_row():
            while True:
                yield 1  # every dialogue of every item is row 1: each item repeats it

        tok, plans = Tok(), []
        stream = kc.knowledge_concat_stream(
            t,
            meta,
            tok,
            same_row(),
            seed=seed,
            cfg=kc.ConcatCfg.from_dict({"barge_prob": 0.0}),
            system_prompt_key="context",
            voice_codes_key="voice_codes",
            plans_out=plans,
            user_augment=True,
        )
        for _ in range(12):
            next(stream)
        user = np.asarray(t.column("codes_user")[1].as_py(), np.int64).reshape(8, F)
        var = np.asarray(t.column("codes_user_aug")[1].as_py(), np.int64).reshape(2, 8, F)
        ok, differing = True, 0
        for k, (cu, plan) in enumerate(zip(tok.items, plans)):
            rng = np.random.default_rng([*seed, kc.USER_AUG_TAG, k])
            draws = []
            for p in plan.pieces:
                d = "clean" if rng.random() < 0.3 else int(rng.integers(2))
                draws.append(d)
                src = user if d == "clean" else var[d]
                base = p.offset - p.src0
                u0, u1 = p.offset, min(base + p.u_end, plan.n_frames)
                ok &= bool(np.array_equal(cu[:, u0:u1], src[:, u0 - base : u1 - base]))
            differing += len(set(draws)) > 1
    check(
        ok and differing > 0,
        f"c concat: a repeated row keeps each piece's own user draw ({differing}/12 items draw differently)",
    )


# ---------------------------------------------------------------------------------------------------- d. lora
def check_lora(mutant):
    import torch

    from speech_llm.full_duplex.external_models.bayling.duplex import BayLingDuplex
    from speech_llm.full_duplex.moshi_family.duplex.lora_overlay import LoraOverlay

    if mutant == "lora_remove_first":
        mutate(
            LoraOverlay,
            "save_checkpoint",
            """        st.save_file(self.lora_state(), path + ".tmp")
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(d, "config.json"))
""",
            """        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(d, "config.json"))
        st.save_file(self.lora_state(), path + ".tmp")
""",
        )  # method source is dedented by one level
    if mutant == "lora_keep_config":
        mutate(LoraOverlay, "save_checkpoint", 'os.remove(os.path.join(d, "config.json"))', "pass")

    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(2)])

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()

    a = object.__new__(BayLingDuplex)
    a.model = Stub()
    a.add_lora(2, 2.0)
    with tempfile.TemporaryDirectory() as td:
        path = a.save_checkpoint(td, 5, rank=2, scaling=2.0)
        cfg = os.path.join(os.path.dirname(path), "config.json")
        released = os.path.exists(cfg)
        import safetensors.torch as st

        real = st.save_file

        def full_disk(*a, **k):
            raise OSError("disk full")

        st.save_file = full_disk
        try:
            with contextlib.suppress(OSError):
                a.save_checkpoint(td, 5, rank=2, scaling=2.0, release=False)
        finally:
            st.save_file = real
        kept = os.path.exists(cfg)
        a.save_checkpoint(td, 5, rank=2, scaling=2.0, release=False)
        check(released and kept, "d lora: a failed release=False rewrite keeps the step's previous release")
        check(os.path.exists(path) and not os.path.exists(cfg),
              "d lora: a release=False rewrite of a released step leaves it unreleased")  # fmt: skip


# ---------------------------------------------------------------------------------------------------- 1. attention
def check_attention(mutant):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from i6_experiments.users.dorian_koch.jobs import attention as att

    cls = att.PlotAttentionWeightsJobV2
    if mutant == "cog_last":
        mutate(cls, "_save_overlays", "self.plot_center_of_gravity(ax, att_weights)",
               "self.plot_center_of_gravity(ax, att_weights_list[-1])")  # fmt: skip
    job = object.__new__(cls)
    drawn = []
    with tempfile.TemporaryDirectory() as td:
        d = types.SimpleNamespace(get_path=lambda: td)
        job.__dict__.update(plot_w_cog=True, out_plot_w_ctc_dir=d, out_plot_w_cog_dir=d,
                            plot_ctc_alignment=lambda ax, al, num_labels, ctc_blank_idx: ax.plot([0], [0]),
                            plot_center_of_gravity=lambda ax, w: drawn.append((ax, w)))  # fmt: skip
        mats = [np.full((3, 5), 0.1), np.full((3, 5), 0.2)]
        _fig, axes = plt.subplots(2)
        job._save_overlays(list(axes), "seq/1", np.zeros(5, dtype=np.int32), mats, 0)
        plt.close("all")
    check([w is m for (_ax, w), m in zip(drawn, mats)] == [True, True] and [ax for ax, _ in drawn] == list(axes),
          "1 attention: each subplot's centre-of-gravity overlay uses its own matrix")  # fmt: skip

    # CTC overlay: each subplot's label count
    if mutant == "ctc_last_labels":
        mutate(cls, "_save_overlays", "for ax, att_weights in zip(axes, att_weights_list):\n            self.plot_ctc",
               "for ax in axes:\n            att_weights = att_weights_list[-1]\n            self.plot_ctc",
               )  # fmt: skip
    labels, lines = [], []
    job.__dict__.update(
        plot_ctc_alignment=lambda ax, al, num_labels, ctc_blank_idx: (labels.append(num_labels), ax.plot([0], [0])),
        plot_center_of_gravity=lambda ax, w: lines.append(len(ax.lines)),
    )
    mats = [np.full((3, 5), 0.1), np.full((7, 5), 0.2)]
    with tempfile.TemporaryDirectory() as td:
        d = types.SimpleNamespace(get_path=lambda: td)
        job.__dict__.update(out_plot_w_ctc_dir=d, out_plot_w_cog_dir=d)
        _fig, axes = plt.subplots(2)
        job._save_overlays(list(axes), "seq/2", np.zeros(5, dtype=np.int32), mats, 0)
        plt.close("all")
        check(
            labels == [3, 7] and lines == [0, 0], f"1 attention: ctc overlay per subplot ({labels}), then cog ({lines})"
        )


# ---------------------------------------------------------------------------------------------------- 3. selfplay copy
def check_selfplay_copy(mutant):
    from datasets import Dataset

    from i6_experiments.users.dorian_koch.speech_llm import selfplay_copy as sc

    if mutant == "copy_empty_crash":
        mutate(
            sc._CopyIndex,
            "lookup",
            """    if len(uh) == 0:  # a corpus without one n-gram: nothing is found
        z = np.zeros(len(h), dtype=bool)
        return z, z, np.zeros(len(h), dtype=np.int64)
""",
            "",
        )  # method source is dedented by one level
    with tempfile.TemporaryDirectory() as td:
        w = [{"text": "hi", "start": 0.0, "end": 0.3, "speaker": ""}]
        Dataset.from_dict({"id": ["ep#0", "ep#1"], "alignments": [w, w], "alignments_other": [w, []]}).save_to_disk(
            td + "/c"
        )
        try:
            found, other, _i = sc._CopyIndex(td + "/c", 5).lookup(np.array([7, 9], dtype=np.uint64), 0)
            res = (found.tolist(), other.tolist())
        except Exception as e:
            res = repr(e)
    check(res == ([False, False], [False, False]), f"3 selfplay copy: a corpus without an n-gram finds nothing ({res})")


# ---------------------------------------------------------------------------------------------------- 4/5. chatterbox
def chatterbox_module():
    pkg = "i6_experiments.users.dorian_koch.speech_llm"
    stub_module("chatterbox")
    stub_module(
        "chatterbox.tts_turbo", ChatterboxTurboTTS=type("T", (), {"from_pretrained": staticmethod(lambda **k: None)})
    )
    stub_module(f"{pkg}.workers.tts.chatterbox_fast", speed_s3gen=lambda model: None)
    stub_module(f"{pkg}.workers.tts.chatterbox_fast_mtl")
    stub_module("torchcodec")
    import importlib

    return importlib.import_module(f"{pkg}.workers.tts.chatterbox_inference")


def check_chatterbox(mutant):
    import torch

    cb = chatterbox_module()
    if mutant == "chatterbox_stale":
        mutate(cb, "main", "last_diag_id = None", "last_diag_id = 0")
    if mutant == "chatterbox_empty_crash":
        mutate(
            cb,
            "_export_hf",
            """    if last_diag_id < id_base:  # nothing processed (--limit 0): an empty dataset (from_generator \
refuses 0 rows)
        empty = Dataset.from_dict({k: [] for k in export_features}, features=export_features)
        empty.save_to_disk(args.out_hf, num_shards=1)
        print(f"Dataset saved successfully to {args.out_hf} (no dialogues)!")
        return
""",
            "",
        )
    if mutant == "chatterbox_leak":
        mutate(
            cb,
            "_export_hf",
            """    try:
        dataset = Dataset.from_generator(gen, features=export_features, cache_dir=gen_cache)
        dataset.save_to_disk(args.out_hf)
        del dataset
    finally:
        shutil.rmtree(gen_cache, ignore_errors=True)""",
            """    dataset = Dataset.from_generator(gen, features=export_features, cache_dir=gen_cache)
    dataset.save_to_disk(args.out_hf)
    del dataset
    shutil.rmtree(gen_cache, ignore_errors=True)""",
        )
    with tempfile.TemporaryDirectory() as td:
        jl = os.path.join(td, "in.jsonl")
        with open(jl, "w") as f:
            f.write('[{"speaker": "A", "text": "hi"}]\n')
        calls = []
        real_export, real_cuda = cb._export_hf, torch.cuda.is_available
        cb._export_hf = lambda args, id_base, last, keep: calls.append((id_base, last))
        torch.cuda.is_available = lambda: True
        argv = sys.argv
        sys.argv = ["x", "--in_jsonl", jl, "--limit", "0", "--out_dir", td, "--out_hf", td + "/hf",
                    "--speaker_directory", td]  # fmt: skip
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cb.main()
        finally:
            cb._export_hf, torch.cuda.is_available, sys.argv = real_export, real_cuda, argv
        check(calls == [(0, -1)], f"4 chatterbox: --limit 0 exports an empty range, not a stale dialogue_0 {calls}")
        os.makedirs(os.path.join(td, "dialogue_0"))
        with open(os.path.join(td, "dialogue_0", "metadata.json"), "w") as f:
            f.write("stale")  # a previous run's leftover: must not be read
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cb._export_hf(argparse.Namespace(out_hf=td + "/hf0", out_dir=td, id_prefix=""), 0, -1, [])
            from datasets import load_from_disk

            n_rows = len(load_from_disk(td + "/hf0"))
        except Exception as e:
            n_rows = repr(e)
        check(n_rows == 0, f"4 chatterbox: the export of nothing is an empty dataset ({n_rows})")

        # 5: a failing save must not leave the job-local generator cache behind
        class FailingDataset:
            @staticmethod
            def from_generator(gen, features=None, cache_dir=None):
                return types.SimpleNamespace(save_to_disk=lambda p: (_ for _ in ()).throw(OSError("disk full")))

        real_ds, cwd = cb.Dataset, os.getcwd()
        cb.Dataset = FailingDataset
        os.chdir(td)
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(OSError):
                cb._export_hf(argparse.Namespace(out_hf=td + "/hf", out_dir=td, id_prefix=""), 0, 0, [])
            left = [n for n in os.listdir(td) if n.startswith("hf_gen_cache_")]
        finally:
            cb.Dataset = real_ds
            os.chdir(cwd)
        check(not left, f"5 chatterbox: a failed save removes the generator cache {left}")


# ---------------------------------------------------------------------------------------------------- 8. extract vals
def check_extract_vals(mutant):
    import ast

    # extract_vals is a script (it reads its alias dirs on import): exec the real function definition on its own
    path = "recipe/i6_experiments/users/dorian_koch/misc/extract_vals.py"
    with open(path) as f:
        text = f.read()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "find_intermediary_wer")
    src = ast.get_source_segment(text, node)
    if mutant == "extract_empty":
        old = """    if not entries:
        print("  |", "recog results directory is empty: no epoch scored yet", directory, file=fout)
        return
"""
        assert src.count(old) == 1
        src = src.replace(old, "")
    ns = {"os": os, "important_metrics": [], "baselines": {}, "bcolors": types.SimpleNamespace(OKGREEN="", ENDC="")}
    exec(compile(src, path, "exec"), ns)
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as td:
        try:
            ns["find_intermediary_wer"](td + "/", fout=out)
            err = None
        except Exception as e:
            err = e
    check(err is None and "empty" in out.getvalue(), f"8 extract_vals: an empty recog dir is reported ({err!r})")


# ---------------------------------------------------------------------------------------------------- m. mixing
def mixing_epoch(md, empty_end: str, a_end: str = "early_exit", n_a: int = 3):
    """The seq tags of one epoch of a real ``MixingDataset2`` over an empty child ``e`` (first: it is chosen first)
    and a child ``a`` with ``n_a`` seqs, or the error it raised."""
    from returnn.datasets.basic import Dataset
    from returnn.datasets.generating import StaticDataset

    class Static(StaticDataset):
        """Also empty (StaticDataset refuses no rows, and RETURNN's ``get_seq_order_for_epoch`` asserts some)."""

        def init_seq_order(self, epoch=None, seq_list=None, seq_order=None):
            if self.data:
                return super().init_seq_order(epoch=epoch, seq_list=seq_list, seq_order=seq_order)
            Dataset.init_seq_order(self, epoch=epoch, seq_list=seq_list, seq_order=seq_order)
            self._seq_order, self._num_seqs = [], 0
            return True

    def child(n):  # an instance: a dict config goes through RETURNN's file cache, which needs dm-tree
        rows = [{"data": np.zeros((2, 4), "float32")} for _ in range(max(n, 1))]
        d = Static(data=rows, output_dim={"data": (4, 2)})
        d.data = rows[:n]
        d.initialize()
        return d

    ds = md.MixingDataset2(datasets={"e": child(0), "a": child(n_a)}, mixing_ratios={"e": 1.0, "a": 1.0},
                           how_to_handle_end_of_data={"e": empty_end, "a": a_end})  # fmt: skip
    ds.init_seq_order(epoch=1)
    tags = []
    try:
        i = 0
        while ds.is_less_than_num_seqs(i) and i < 20:
            ds.load_seqs(i, i + 1)
            tags.append(ds.get_tag(i))
            i += 1
    except Exception as e:
        return repr(e)
    return tags


def mixing_unknown_len(md) -> list | str:
    """The seq tags of one early_exit epoch over a known-length child ``b`` and a child ``a`` without ``num_seqs``, or
    the error it raised."""
    from returnn.datasets.generating import StaticDataset

    class Unknown(StaticDataset):
        @property
        def num_seqs(self):
            raise NotImplementedError

    def child(cls, n):
        d = cls(data=[{"data": np.zeros((2, 4), "float32")} for _ in range(n)], output_dim={"data": (4, 2)})
        d.initialize()
        return d

    ds = md.MixingDataset2(datasets={"a": child(Unknown, 3), "b": child(StaticDataset, 3)},
                           mixing_ratios={"a": 1.0, "b": 1.0},
                           how_to_handle_end_of_data={"a": "early_exit", "b": "early_exit"})  # fmt: skip
    ds.init_seq_order(epoch=1)
    tags = []
    try:
        i = 0
        while ds.is_less_than_num_seqs(i) and i < 20:
            ds.load_seqs(i, i + 1)
            tags.append(ds.get_tag(i))
            i += 1
    except Exception as e:
        return repr(e)
    return tags


def check_mixing(mutant):
    import importlib.util

    # the module on its own: the package's __init__ imports returnn.frontend, which needs dm-tree (not in this venv)
    name = "i6_experiments.users.dorian_koch.datasets.MixingDataset"
    spec = importlib.util.spec_from_file_location(
        name, "recipe/i6_experiments/users/dorian_koch/datasets/MixingDataset.py"
    )
    md = importlib.util.module_from_spec(spec)
    sys.modules[name] = md
    spec.loader.exec_module(md)
    cls = md.MixingDataset2
    if mutant == "mixing_empty_not_at_end":
        mutate(cls, "_run_seq_idx", "is_idx_at_end = n == 0 or (cur_idx > 0 and cur_idx % n == 0)",
               "is_idx_at_end = cur_idx > 0 and cur_idx % n == 0")  # fmt: skip
    if mutant == "mixing_empty_wraps":
        mutate(cls, "_run_seq_idx", "or self.child_ds_lens[dataset_index] == 0", "or False")
    want = ["seq-0", "seq-1", "seq-2"]
    for end in ("wait", "wrap_around"):
        got = mixing_epoch(md, end)
        check(got == want, f"m mixing: an empty {end} child is dropped, the other child mixes alone ({got})")
    got = mixing_epoch(md, "early_exit")
    check(got == [], f"m mixing: an empty early_exit child ends the epoch at once ({got})")
    got = mixing_epoch(md, "wrap_around", a_end="wrap_around", n_a=0)
    check(got == [], f"m mixing: all children empty is an empty epoch ({got})")
    if mutant == "mixing_unknown_len":
        mutate(cls, "_run_seq_idx", "j = cur_idx if n is None else cur_idx % n", "j = cur_idx % n")
    got = mixing_unknown_len(md)
    check(isinstance(got, list) and len(got) >= 3, f"m mixing: a child of unknown length is read by index ({got})")


# ---------------------------------------------------------------------------------------------------- t. sclite pra
PRA = (
    "id: (a/1)\nScores: (#C #S #D #I) 2 1 0 0\n\nREF:  the CAT sat\nHYP:  the DOG sat\nEval:   S\n\n"
    "id: (a/2)\nScores: (#C #S #D #I) 3 0 0 0\n\nREF:  one two three\nHYP:  one two three\nEval:\n"  # no final blank
)


def check_pra(mutant):
    from i6_experiments.users.dorian_koch.jobs import Text

    plain = "for line in _closed_blocks(fix_sclite_pra(f)):"
    if mutant == "pra_tail_counts":
        mutate(Text, "_pra_word_counts", plain, "for line in fix_sclite_pra(f):")
    if mutant == "pra_tail_report":
        mutate(Text.FigureOutHowManyCorrectWordsAreBungedUp, "read_report_dir", plain, "for line in fix_sclite_pra(f):")
    with tempfile.TemporaryDirectory() as td:
        with open(td + "/sclite.pra", "w") as fh:
            fh.write(PRA)
        words, errors = Text._pra_word_counts(td + "/sclite.pra")
        job = object.__new__(Text.FigureOutHowManyCorrectWordsAreBungedUp)
        report = job.read_report_dir(td)
    check(sum(words.values()) == 6 and words["three"] == 1 and errors == {"cat": 1},
          f"t pra: the last utterance without a trailing blank line is counted ({dict(words)})")  # fmt: skip
    check(sorted(report) == ["a/1", "a/2"] and report["a/2"][0] == [True] * 3,
          f"t pra: read_report_dir keeps the last utterance ({sorted(report)})")  # fmt: skip


# ---------------------------------------------------------------------------------------------------- s. token subst
def check_token_subst(mutant):
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.jobs import Text

    job_cls = Text.SimulateTokenSubstitution
    if mutant == "subst_unseeded":
        mutate(job_cls, "run", "rng = random.Random(self.seed) if seeded else random", "rng = random")
    if mutant == "subst_special":
        mutate(job_cls, "run", "regular = _regular_label_ids(vocab) if seeded else None", "regular = None")
    base = {"text_file": tk.Path("/x/text.gz"), "vocab_opts": {"vocab_file": "/x/vocab"}, "swapout_prob": (0.1, 0.2)}
    check(job_cls.hash({**base, "seed": None}) == job_cls.hash(base) != job_cls.hash({**base, "seed": 3}),
          "s token substitution: seed None hashes as before the knob, a seed re-hashes")  # fmt: skip
    special = ("<s>", "</s>", "<unk>")
    import returnn
    from sisyphus import global_settings as gs

    gs.RETURNN_ROOT = os.path.dirname(os.path.dirname(returnn.__file__))  # run() puts it on sys.path (the venv's here)
    with tempfile.TemporaryDirectory() as td:
        with open(td + "/vocab", "w") as fh:
            fh.write(repr({lab: i for i, lab in enumerate([*special, *(f"w{i}" for i in range(5))])}))
        with open(td + "/text", "w") as fh:
            fh.write("w0 w1 w2 w3 w4\n" * 400)
        outs = []
        for k, seed in enumerate((7, 7, None)):
            job = object.__new__(job_cls)  # run() alone: no job dir
            job.text_file, job.swapout_prob, job.seed = td + "/text", (0.5, 0.9), seed
            job.vocab_opts = {"vocab_file": td + "/vocab", "unknown_label": "<unk>", "bos_label": "<s>",
                              "eos_label": "</s>"}  # fmt: skip
            job.text_file_out = f"{td}/out{k}.txt.gz"
            job.run()
            with gzip.open(job.text_file_out, "rt") as fh:
                outs.append(fh.read().split())
    seeded = outs[0]
    check(seeded == outs[1] and len(seeded) == 2000 and seeded != "w0 w1 w2 w3 w4".split() * 400,
          "s token substitution: one seed, one output (tokens swapped)")  # fmt: skip
    check(not set(seeded) & set(special), f"s token substitution: no special label drawn ({sorted(set(seeded))})")
    check(len(outs[2]) == 2000, "s token substitution: seed None still runs (the legacy path)")


MUTANTS = {
    "persona_equal": check_persona, "moshirag_shared": check_moshirag, "concat_by_row": check_concat,
    "lora_keep_config": check_lora, "cog_last": check_attention,
    "ctc_last_labels": check_attention, "copy_empty_crash": check_selfplay_copy,
    "chatterbox_stale": check_chatterbox,
    "chatterbox_empty_crash": check_chatterbox,
    "lora_remove_first": check_lora, "chatterbox_leak": check_chatterbox, "extract_empty": check_extract_vals,
    "mixing_empty_not_at_end": check_mixing, "mixing_empty_wraps": check_mixing, "mixing_unknown_len": check_mixing,
    "pra_tail_counts": check_pra, "pra_tail_report": check_pra,
    "subst_unseeded": check_token_subst, "subst_special": check_token_subst,
}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    mutant = ap.parse_args().mutant
    for fn in (check_persona, check_moshirag, check_concat, check_lora, check_attention, check_selfplay_copy,
               check_chatterbox, check_extract_vals, check_mixing, check_pra, check_token_subst):  # fmt: skip
        try:
            fn(mutant)
        except Exception as e:  # a crash in one case is that case's failure
            check(False, f"{fn.__name__} raised {type(e).__name__}: {e}")
    print(f"{len(FAILS)} FAILED" if FAILS else "ALL PASS", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

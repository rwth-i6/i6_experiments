"""Guard: the speech branch (``common.moshi_lib.modules.speech_branch``, PersonaPlex ``speech_branch_layers``).

WHY. The branch is a second copy of the top ``k`` temporal layers that shares the frozen base weights and gets its own
LoRA and streaming state; the depformer reads it, ``text_linear`` reads the trunk. Each of these can go silently wrong
(a branch that shares the trunk's adapters or KV cache, a tap one layer off, an overlay that never re-attaches it) and
still train with a plausible loss. Driven through the real callers: the launcher's ``_load_model`` (attach) and
``_set_trainable`` (LoRA), ``LMModel.forward_train`` (training), ``LMGen.step`` (inference, all streams forced), the
launcher's save predicate and the engine's ``apply_finetune`` (overlay).

  1. EXACT AT ATTACH: the launcher's model with the branch (zero LoRA) == the same without it (``speech_branch_layers``
     0), bit for bit: ``forward_train`` and ``LMGen`` logits.
  2. SEPARATION: non-zero branch adapters change the audio logits and leave the text logits bit-identical (training
     and streaming); non-zero adapters on the trunk's top ``k`` layers change text and leave audio bit-identical.
  3. ROUND TRIP: the saved adapter (``speech_branch.`` keys) onto a fresh base through ``apply_finetune`` re-attaches
     the branch and reproduces the trained model's outputs.

Modes: default = a tiny random PersonaPlex ``LMModel`` (real class, 4 layers, k 2), CPU, ~1 min; ``--real`` = the
released 7B on one GPU (k 8, LoRA r128, bf16, CUDA graphs), ~1 min. ``--mutant M`` breaks one thing and must FAIL
(exit != 0): ``trunk_hidden`` (the depformer reads the trunk), ``shared_layers`` (the branch = the trunk's own layer
modules), ``tap_shift`` (the branch taps one layer too high), ``no_overlay_attach`` (inference does not re-attach),
``nan_stream`` (a NaN in the re-attached model's streaming logits).

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && python \
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/model_parity/check_speech_branch.py \
        [--real] [--mutant M]'
"""

import argparse
import inspect
import os
import sys
import tempfile
import textwrap
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/: _tiny_ppx

import torch

from speech_llm.full_duplex.common.moshi_lib.build import LoraConfig
from speech_llm.full_duplex.common.moshi_lib.modules import speech_branch as sb
from speech_llm.full_duplex.common.moshi_lib.modules import transformer as tr
from speech_llm.full_duplex.internal_models.personaplex import engine, finetune_launcher
from speech_llm.full_duplex.internal_models.personaplex.models import LMGen, loaders
from speech_llm.full_duplex.internal_models.personaplex.models import lm as ppx_lm
from speech_llm.full_duplex.common.training.train_loop import is_lora_param, save_trained_params

from _tiny_ppx import install_tiny_loaders, tiny_lm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--real", action="store_true")
ap.add_argument("--mutant", choices=["trunk_hidden", "shared_layers", "tap_shift", "no_overlay_attach", "nan_stream"])
args = ap.parse_args()

DEV = "cuda" if args.real else "cpu"
K = 8 if args.real else 2
RANK = 128 if args.real else 4
B, T = 2, (40 if args.real else 16)
torch.manual_seed(0)


def base_lm() -> ppx_lm.LMModel:
    """A fresh base LM (the released weights in ``--real``)."""
    if not args.real:
        return tiny_lm()
    from huggingface_hub import hf_hub_download

    return loaders.get_moshi_lm(hf_hub_download("nvidia/personaplex-7b-v1", loaders.MOSHI_NAME), device=DEV)


KNOBS = SimpleNamespace(hf_repo="nvidia/personaplex-7b-v1", train_scope="lora", user_text_loss_weight=None,
                        user_text_input_stream=False, user_text_layer=None, speech_branch_layers=K,
                        lora_frozen_bottom_layers=0, lora_rank=RANK, lora_scaling=2.0, grad_ckpt=True,
                        contiguous_step_inputs=False, fused_causal_attention=False,
                        fused_lora_add=False)  # fmt: skip


def launcher_lm(k: int) -> ppx_lm.LMModel:
    """The launcher's own model setup with ``speech_branch_layers`` k: ``_load_model`` (attaches the branch) then
    ``_set_trainable`` (LoRA)."""
    if not args.real:  # the tiny LM in place of the HF download
        install_tiny_loaders()
    knobs = SimpleNamespace(**{**vars(KNOBS), "speech_branch_layers": k})
    model, _head, _stream = finetune_launcher._load_model(knobs, device=DEV, log=print)
    finetune_launcher._set_trainable(model, knobs, fsdp=False, log=print)
    return model.eval()


g = torch.Generator().manual_seed(1)
CODES = torch.randint(0, 50, (B, 17, T), generator=g)
CODES[:, 0] = torch.randint(0, 100, (B, T), generator=g)
CODES = CODES.to(DEV)


@torch.no_grad()
def outputs(lm: ppx_lm.LMModel) -> dict[str, torch.Tensor]:
    """``forward_train`` text / audio logits and the forced ``LMGen`` ones."""
    o = lm.forward_train(CODES)
    out = {"train_text": torch.nan_to_num(o.text_logits.float()), "train_audio": torch.nan_to_num(o.logits.float())}
    gen = LMGen(lm, device=DEV, use_sampling=False, return_logits=True)
    text, audio = [], []
    with gen.streaming(B):
        for t in range(T):
            _, logits = gen.step(input_tokens=CODES[:, 9:17, t : t + 1], moshi_tokens=CODES[:, 1:9, t : t + 1],
                                 text_token=CODES[:, 0, t])  # fmt: skip
            if logits is not None:
                text.append(logits[0].float())
                audio.append(logits[1].float())
    out["stream_text"], out["stream_audio"] = torch.stack(text), torch.stack(audio)
    return {k: v.cpu() for k, v in out.items()}


def same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], kind: str) -> bool:
    return all(torch.equal(a[k], b[k]) for k in a if k.endswith(kind))


def diff(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> str:
    return ", ".join(f"{k} {(a[k] - b[k]).abs().max().item():.3g}" for k in a)


def set_lora_b(lm: ppx_lm.LMModel, prefixes: tuple[str, ...], std: float) -> int:
    """lora_B of every adapter under ``prefixes`` ~ N(0, std) (0 = zero); -> tensors set."""
    n = 0
    with torch.no_grad():
        for name, p in lm.named_parameters():
            if "lora_B" in name and name.startswith(prefixes):
                p.normal_(0, std, generator=torch.Generator(p.device).manual_seed(n)) if std else p.zero_()
                n += 1
    return n


def apply_mutant() -> None:
    if args.mutant == "trunk_hidden":  # the depformer reads the trunk's hidden
        orig = sb.hidden_states
        ppx_lm.hidden_states = lambda lm, x, **kw: (lambda h: (h, h))(orig(lm, x, **kw)[0])
    elif args.mutant == "shared_layers":  # the branch's modules ARE the trunk's (one KV cache, one LoRA)
        orig_copy = sb._shared_copy
        sb._shared_copy = lambda m, shared: m if isinstance(m, tr.StreamingTransformerLayer) else orig_copy(m, shared)
    elif args.mutant == "tap_shift":  # the branch taps the hidden one layer too high
        src = textwrap.dedent(inspect.getsource(tr.StreamingTransformer.forward))
        marker = "split = len(self.layers) - len(branch)"
        assert src.count(marker) == 1, "tap_shift mutant: StreamingTransformer.forward changed"
        ns = dict(vars(tr))
        exec(compile(src.replace(marker, marker + " + 1"), "<tap_shift>", "exec"), ns)
        tr.StreamingTransformer.forward = ns["forward"]
    elif args.mutant == "no_overlay_attach":
        sb.attach_for_overlay = lambda lm, overlay: 0
    elif args.mutant == "nan_stream":  # one NaN in the re-attached model's streaming logits: a max over diffs skips it
        global outputs
        real_apply, real_outputs, reattached = engine.apply_finetune, outputs, set()

        def apply_finetune(*a, **kw):
            lm = real_apply(*a, **kw)
            if kw.get("overlay"):
                reattached.add(id(lm))
            return lm

        def outputs(lm):  # noqa: F811 (the mutant's wrapper)
            out = real_outputs(lm)
            if id(lm) in reattached:
                out["stream_audio"].view(-1)[0] = float("nan")
            return out

        engine.apply_finetune = apply_finetune


def main() -> None:
    apply_mutant()
    base = launcher_lm(0)  # the same launcher setup without a branch
    ref = outputs(base)
    del base
    lm = launcher_lm(K)
    n_branch = sum(1 for n, _ in lm.named_parameters() if n.startswith("speech_branch.") and is_lora_param(n))
    assert n_branch > 0, "the branch has no adapters of its own (shared with the trunk?)"
    assert all(not p.requires_grad for n, p in lm.named_parameters() if not is_lora_param(n)), "base weights train"
    got = outputs(lm)
    assert same(ref, got, ""), f"[1] branch + zero LoRA != base: {diff(ref, got)}"
    print(f"[1] exact at attach (k={K}, {n_branch} branch adapter tensors): train + streaming logits bit-identical")

    top = tuple(f"transformer.layers.{i}." for i in range(len(lm.transformer.layers) - K, len(lm.transformer.layers)))
    assert set_lora_b(lm, ("speech_branch.",), 0.05)
    br = outputs(lm)
    assert same(ref, br, "_text"), f"[2] branch adapters changed the text logits: {diff(ref, br)}"
    assert not same(ref, br, "train_audio") and not same(ref, br, "stream_audio"), "[2] branch adapters: audio same"
    set_lora_b(lm, ("speech_branch.",), 0.0)
    assert set_lora_b(lm, top, 0.05)
    tt = outputs(lm)
    assert same(ref, tt, "_audio"), f"[2] trunk top-{K} adapters changed the audio logits: {diff(ref, tt)}"
    assert not same(ref, tt, "train_text") and not same(ref, tt, "stream_text"), "[2] trunk adapters: text same"
    print(f"[2] separation: branch adapters move audio only ({diff(ref, br)}); trunk top-{K} adapters text only")

    set_lora_b(lm, ("speech_branch.",), 0.05)
    trained = outputs(lm)
    tmp = Path(tempfile.mkdtemp(prefix="check_speech_branch_"))
    saved = save_trained_params(tmp / "lora.safetensors", lm, predicate=is_lora_param)  # the launcher's predicate
    assert sb.branch_layers(saved) == K, sorted(saved)[:3]
    del lm
    fresh = engine.apply_finetune(base_lm(), lora=LoraConfig(rank=RANK, scaling=2.0),
                                  overlay=str(tmp / "lora.safetensors"), device=DEV)  # fmt: skip
    # the launcher's grad flags, set here on purpose: the engine leaves every weight requiring grad, and that alone
    # picks another matmul path in forward_train (bf16 7B at k 0, no adapter: 0.31 off; equal flags: 0; fp32: 9e-5).
    # Whether apply_finetune itself should freeze them is open (it would change eval / RL forward_train numerics).
    for n, p in fresh.named_parameters():
        p.requires_grad_(is_lora_param(n))
    again = outputs(fresh)
    # exact: same model, same flags, same kernels (0 on CPU and on the H100 --real, 2026-12-23); torch.equal, so a NaN
    # fails too
    worst = max((again[k] - trained[k]).abs().max().item() for k in trained)
    eff = max((ref[k] - trained[k]).abs().max().item() for k in trained)
    assert eff > 0 and same(again, trained, ""), f"[3] round trip ({eff=:.3g}): {diff(again, trained)}"
    print(f"[3] round trip: {len(saved)} adapter tensors through apply_finetune re-attach k={K}; max diff {worst:.2g} "
          f"vs the adapters' effect {eff:.2g}")  # fmt: skip
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    print("OK")


main()  # a --mutant run must fail (run_guards --mutants)

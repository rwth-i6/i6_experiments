"""Guard: PersonaPlex ``lora_frozen_bottom_layers`` (``finetune_launcher._set_trainable``): the LoRA of the bottom k
temporal layers stays at its zero init, so those layers stay the base model's (spurious forgetting, arXiv 2501.13453).

Driven through the real callers: the launcher's ``_load_model`` and ``_set_trainable`` on a tiny random PersonaPlex
``LMModel`` (real class, 4 layers, k 2), a few AdamW steps on ``forward_train``'s loss over exactly the params the
launcher trains, then the launcher's checkpoint predicate (``is_lora_param``) and the engine's ``apply_finetune``.

  1. SCOPE: the bottom k layers' LoRA params are frozen, every other LoRA param trains, nothing else trains.
  2. TRAINING: after the steps the bottom k layers' adapters are bit-identical to init (``lora_B`` zero), the top
     layers' moved, and the model's outputs changed.
  3. ROUND TRIP: the saved adapter onto a fresh base through ``apply_finetune`` reproduces the trained outputs
     (to float rounding).
  Each check runs twice: without and with a speech branch (``speech_branch_layers`` 2, ``modules.speech_branch``: a
  second stack over the top 2 layers, its own LoRA): the bottom k trunk layers stay frozen, the branch's adapters
  train, and the round trip re-attaches the branch (the RL V2 feature-pair list, rl_v2.md).
  CAN FAIL: ``--mutant off`` (k = 0 in the knobs) must FAIL check 1 and 2; ``--mutant by_name`` (the bottom layers
  picked by a ``layers.<i>.`` name match, which also freezes the branch's first k layers) must FAIL check 1 and 2 with
  the branch.

CPU, < 1 min::

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && python \
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/model_parity/check_lora_frozen_bottom.py \
        [--mutant off]'
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/: _tiny_ppx

import torch

from speech_llm.full_duplex.moshi_family.build import LoraConfig
from speech_llm.full_duplex.internal_models.personaplex import engine, finetune_launcher
from speech_llm.full_duplex.internal_models.personaplex.models import lm as ppx_lm
from speech_llm.full_duplex.moshi_family.training.train_loop import is_lora_param, save_trained_params

from _tiny_ppx import install_tiny_loaders, tiny_lm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mutant", choices=["off", "by_name"])
args = ap.parse_args()

K, RANK, B, T = 2, 4, 2, 16
FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def launcher_lm(k: int, branch: int) -> ppx_lm.LMModel:
    """The launcher's model setup: ``_load_model`` then ``_set_trainable`` with ``lora_frozen_bottom_layers`` k and
    ``speech_branch_layers`` ``branch``."""
    install_tiny_loaders()
    knobs = SimpleNamespace(hf_repo="nvidia/personaplex-7b-v1", train_scope="lora", user_text_loss_weight=None,
                            user_text_input_stream=False, user_text_layer=None, speech_branch_layers=branch,
                            lora_frozen_bottom_layers=k, lora_rank=RANK, lora_scaling=2.0, grad_ckpt=False,
                            contiguous_step_inputs=False, fused_causal_attention=False,
                            fused_lora_add=False)  # fmt: skip
    model, _head, _stream = finetune_launcher._load_model(knobs, device="cpu", log=print)
    finetune_launcher._set_trainable(model, knobs, fsdp=False, log=print)
    if args.mutant == "by_name":  # the bottom layers by name, over every stack
        for n, p in model.named_parameters():
            stacks = [(f"transformer.layers.{i}.", f"speech_branch.layers.{i}.") for i in range(k)]
            if is_lora_param(n) and any(n.startswith(s) for s in stacks):
                p.requires_grad = False
    return model


g = torch.Generator().manual_seed(1)
CODES = torch.randint(0, 50, (B, 17, T), generator=g)
CODES[:, 0] = torch.randint(0, 100, (B, T), generator=g)


def layer_of(name: str) -> int | None:
    parts = name.split(".")
    return int(parts[2]) if parts[:2] == ["transformer", "layers"] else None


def main() -> int:
    for branch in (0, 2):
        run(branch)
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


def run(branch: int) -> None:
    print(f"--- speech branch {branch}", flush=True)
    model = launcher_lm(0 if args.mutant == "off" else K, branch)
    named = dict(model.named_parameters())
    lora = {n for n in named if is_lora_param(n)}
    bottom = {n for n in lora if (layer_of(n) is not None and layer_of(n) < K)}
    on_branch = {n for n in lora if n.startswith("speech_branch.")}
    trained = {n for n, p in named.items() if p.requires_grad}
    check(bool(bottom) and bool(on_branch) == bool(branch) and trained == lora - bottom,
          f"1. trained = LoRA minus the bottom {K} layers' ({len(trained)} trained, {len(bottom)} bottom LoRA params, "
          f"{len(on_branch)} branch LoRA params, {len(lora)} LoRA)")  # fmt: skip
    init = {n: p.detach().clone() for n, p in named.items() if n in lora}
    with torch.no_grad():
        before = model.forward_train(CODES).text_logits.float()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        o = model.forward_train(CODES)
        loss = sum(torch.nan_to_num(x.float()).square().mean() for x in (o.text_logits, o.logits))
        opt.zero_grad()
        loss.backward()
        opt.step()
    same = all(torch.equal(named[n], init[n]) for n in bottom)
    moved = all(not torch.equal(named[n], init[n]) for n in lora - bottom if n.endswith("lora_B.weight"))
    with torch.no_grad():
        after = model.forward_train(CODES).text_logits.float()
    check(same, f"2. the bottom {K} layers' adapters are bit-identical to init after training")
    check(moved and not torch.equal(torch.nan_to_num(before), torch.nan_to_num(after)),
          "2. the top layers' lora_B moved and the outputs changed")  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "trained_heads.safetensors"
        save_trained_params(path, model, predicate=is_lora_param)
        lora_cfg = LoraConfig(rank=RANK, scaling=2.0)
        fresh = engine.apply_finetune(tiny_lm(), lora=lora_cfg, overlay=str(path), device="cpu")
        with torch.no_grad():
            again = fresh.forward_train(CODES).text_logits.float()
    diff = (torch.nan_to_num(after) - torch.nan_to_num(again)).abs().max().item()
    check(diff < 1e-5, f"3. the saved adapter reproduces the outputs (max diff {diff:.1e})")


if __name__ == "__main__":
    sys.exit(main())

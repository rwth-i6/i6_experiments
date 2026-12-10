"""Guard: a LoRA-wrapped Linear WITH a bias keeps it on the merged paths of ``moshi_family.modules.lora``.

``replace_all_linear_with_lora`` keeps the original Linear as ``frozen_W`` (bias included), so the plain forward
adds the bias. The two paths that rebuild the layer from a merged weight used to drop it:

  1. EXPORT. ``models.loaders.get_lora_moshi(fuse_lora=True)`` (the real caller of ``replace_lora_with_linear``) on a
     module with a biased and an unbiased Linear and an adapter file: it loads at all (it builds the adapters on
     ``meta``, where the identity assert of ``replace_all_linear_with_lora`` used to call ``.item()`` and crash),
     and the fused module equals the wrapped one (W x + b + s B A x); the unbiased layer exports without a bias, as
     before. CAN FAIL: mutants ``export_no_bias`` (the old export: ``bias=False``, never copied) and
     ``meta_assert`` (the old assert).
  2. DECODE MERGE. ``enable_decode_merge`` + ``decode_merged``: the merged no-grad forward of the biased layer equals
     its plain forward. CAN FAIL: mutant ``decode_no_bias`` (the old ``F.linear(x, decode_weight)``).
  3. STACKED EXPORT. ``replace_lora_with_linear`` on a model with a stacked init adapter
     (``modules.lora.stack_init_adapter``, rl_v2.md "Init adapter stacked, not merged") equals its stacked forward,
     the exported weight and bias frozen. CAN FAIL: mutant ``export_no_init`` (W + s B A without the init adapter).
  4. DISABLED INSIDE DECODE MERGE. ``adapters_disabled`` entered inside an active ``decode_merged`` scope runs the
     frozen layer, not the stale merged weight (W = A = B = scaling = 1, input 1 -> 1). CAN FAIL: mutant
     ``decode_ignores_scaling`` (the old merged path, taken whatever the scaling). No run reaches it (2026-12-10: no
     job sets ``decode_merged_lora``; pi_ref runs in grad mode; the qctx teachers disable before the scope).
  5. LOAD HOOK. A base checkpoint (``weight`` and ``bias`` of a Linear) loaded into the wrapped model (non-strict)
     lands in ``frozen_W``, bias included, with no unexpected key. CAN FAIL: mutant ``hook_weight_only`` (the old
     hook). No model we load reaches it (biased wrapped layers, Lychee / Audex, load their base before wrapping).

No model we run reaches either path with a biased layer today (2026-12-10): the export runs only for a Moshi-family
checkpoint whose config sets ``lora``, and Moshi / PersonaPlex / Kame LMs hold no biased Linear; decode merge is
PersonaPlex-only. Lychee (Qwen2 q/k/v) wraps biased Linears, on the plain forward only.

moshi_family venv, CPU, seconds (from the setup root or a worktree view)::

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'CUDA_VISIBLE_DEVICES=
    PYTHONPATH=recipe/speech_llm/full_duplex:recipe \\
        python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/inference/check_lora_export_bias.py'
"""

import argparse
import contextlib
import os
import sys
import tempfile

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # speech_llm/tests: _guardlib
from _guardlib import source_mutant

MUTANTS = (
    "export_no_bias",
    "decode_no_bias",
    "meta_assert",
    "export_no_init",
    "decode_ignores_scaling",
    "hook_weight_only",
)
FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def tiny(seed: int) -> nn.Sequential:
    """A biased Linear (``0``) and an unbiased one (``2``), float32."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, 5, bias=True), nn.Tanh(), nn.Linear(5, 4, bias=False))


def adapter(rank: int) -> dict[str, torch.Tensor]:
    """A non-zero adapter for both layers (``<module>.lora_{A,B}.weight``)."""
    g = torch.Generator().manual_seed(3)
    return {f"{i}.lora_{ab}.weight": 0.3 * torch.randn(shape, generator=g)
            for i, (fi, fo) in ((0, (6, 5)), (2, (5, 4)))
            for ab, shape in (("A", (rank, fi)), ("B", (fo, rank)))}  # fmt: skip


def export_checks(td: str) -> None:
    from safetensors.torch import save_file

    from moshi_family.models import loaders
    from moshi_family.modules.lora import replace_all_linear_with_lora

    rank, scaling = 2, 2.0
    path = os.path.join(td, "lora.safetensors")
    save_file(adapter(rank), path)
    x = torch.randn(3, 6)
    wrapped = tiny(0)
    replace_all_linear_with_lora(wrapped, rank, scaling)
    wrapped.load_state_dict(adapter(rank), strict=False)
    with torch.no_grad():
        want = wrapped(x)
    try:
        fused = loaders.get_lora_moshi(tiny(0), path, rank, scaling, dtype=torch.float32, fuse_lora=True)
    except RuntimeError as e:
        check(False, f"1 get_lora_moshi with an adapter file loads ({e})")
        return
    with torch.no_grad():
        got = fused(x)
    plain = all(type(m) is nn.Linear for m in (fused[0], fused[2]))
    check(plain and fused[0].bias is not None and fused[2].bias is None and torch.allclose(got, want, atol=1e-5),
          f"1 export keeps the bias (max |fused - wrapped| {float((got - want).abs().max()):.2e})")  # fmt: skip


def decode_checks() -> None:
    from moshi_family.modules import lora as lora_mod

    net = tiny(1)
    lora_mod.replace_all_linear_with_lora(net, 2, 2.0)
    net.load_state_dict(adapter(2), strict=False)
    assert lora_mod.enable_decode_merge(net) == 2
    x = torch.randn(3, 6)
    with torch.no_grad():
        want = net(x)
        with lora_mod.decode_merged(net):
            got = net(x)
    check(torch.allclose(got, want, atol=1e-5),
          f"2 decode-merged forward keeps the bias (max diff {float((got - want).abs().max()):.2e})")  # fmt: skip


def stacked_export_checks() -> None:
    from moshi_family.modules import lora as lora_mod

    net = tiny(2)
    lora_mod.replace_all_linear_with_lora(net, 2, 2.0)
    net.load_state_dict(adapter(2), strict=False)
    g = torch.Generator().manual_seed(4)
    for m in (net[0], net[2]):
        a = 0.3 * torch.randn(3, m.in_features, generator=g)
        lora_mod.stack_init_adapter(m, a, 0.3 * torch.randn(m.out_features, 3, generator=g), 2.0)
    x = torch.randn(3, 6)
    with torch.no_grad():
        want = net(x)
    lora_mod.replace_lora_with_linear(net)
    with torch.no_grad():
        got = net(x)
    frozen = not any(q.requires_grad for q in net.parameters())
    check(
        frozen and torch.allclose(got, want, atol=1e-5),
        f"3 export of a stacked model = its forward, frozen (diff {float((got - want).abs().max()):.2e})",
    )


def ones_layer() -> nn.Module:
    """One wrapped Linear 1 -> 1 with W = A = B = scaling = 1 (no bias), float32."""
    from moshi_family.modules import lora as lora_mod

    net = nn.Sequential(nn.Linear(1, 1, bias=False))
    lora_mod.replace_all_linear_with_lora(net, 1, 1.0)
    with torch.no_grad():
        for q in net.parameters():
            q.fill_(1.0)
    return net


def disabled_in_decode_checks() -> None:
    from moshi_family.modules import lora as lora_mod

    net = ones_layer()
    lora_mod.enable_decode_merge(net)
    one = torch.ones(1, 1)
    with torch.no_grad(), lora_mod.decode_merged(net):
        on = float(net(one))
        with lora_mod.adapters_disabled(net):
            off = float(net(one))
        again = float(net(one))
    check(
        (on, off, again) == (2.0, 1.0, 2.0),
        f"4 adapters disabled inside decode_merged run the frozen layer (on, off, on: {(on, off, again)})",
    )


def load_hook_checks() -> None:
    from moshi_family.modules import lora as lora_mod

    base = tiny(5)
    net = tiny(6)
    lora_mod.replace_all_linear_with_lora(net, 2, 2.0)
    res = net.load_state_dict(base.state_dict(), strict=False)
    w = net[0].frozen_W
    check(not res.unexpected_keys and torch.equal(w.weight, base[0].weight) and torch.equal(w.bias, base[0].bias),
          f"5 a base checkpoint's bias lands in frozen_W (unexpected {res.unexpected_keys})")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=MUTANTS)
    args = ap.parse_args()
    from moshi_family.modules import lora as lora_mod

    with contextlib.ExitStack() as stack:
        if args.mutant == "export_no_bias":
            stack.enter_context(source_mutant(lora_mod, "replace_lora_with_linear", "bias = child.frozen_W.bias",
                                              "bias = None"))  # fmt: skip
        if args.mutant == "decode_no_bias":
            old, new = "self.decode_weight, self.frozen_W.bias)", "self.decode_weight)"
            stack.enter_context(source_mutant(lora_mod.LoRALinear, "_forward", old, new))
        if args.mutant == "meta_assert":
            stack.enter_context(source_mutant(lora_mod, "replace_all_linear_with_lora",
                                              "lora.lora_B.weight.is_meta or ", ""))  # fmt: skip
        if args.mutant == "export_no_init":
            old_w = "merged_weight = child.merge_weight()"
            new_w = (
                "merged_weight = child.frozen_W.weight.data + child.scaling * (child.lora_B.weight @ "
                "child.lora_A.weight)"
            )
            stack.enter_context(source_mutant(lora_mod, "replace_lora_with_linear", old_w, new_w))
        if args.mutant == "decode_ignores_scaling":
            old = " and self._decode_version[3] == float(self.scaling)"
            stack.enter_context(source_mutant(lora_mod.LoRALinear, "_forward", old, ""))
        if args.mutant == "hook_weight_only":
            stack.enter_context(source_mutant(lora_mod.LoRALinear, "_load_hook", '("weight", "bias")', '("weight",)'))
        td = stack.enter_context(tempfile.TemporaryDirectory())
        export_checks(td)
        decode_checks()
        stacked_export_checks()
        disabled_in_decode_checks()
        load_hook_checks()
    print("ALL PASS" if not FAILS else f"FAILED: {FAILS}", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

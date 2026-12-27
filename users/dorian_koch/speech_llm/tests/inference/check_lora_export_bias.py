"""Guard: a LoRA-wrapped Linear WITH a bias keeps it on the merged paths of ``common.moshi_lib.modules.lora``.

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
  6. DECODE BUFFER. ``decode_weight`` is a non-persistent buffer: a merged decode, then ``.to(float64)``, then a
     merged decode again equals the plain float64 forward (the buffer cast with the model and re-merged); the state
     dict holds no ``decode_weight`` key before or after. CAN FAIL: mutant ``decode_plain_attr`` (the old plain
     attribute, left in float32: dtype mismatch).
  7. STALE CACHE. W = -1, A = B = 1.0003 (plain ~6e-4): merged, then ``.half().float()`` (A, B round to 1, every
     tensor version unchanged): plain and merged both 0. CAN FAIL: mutant ``decode_key_versions_only`` (no
     ``LoRALinear._apply`` reset, no storage in the key: the merged path kept 6e-4).
  8. ``.data`` SWAP. ``lora_B.weight.data = 2`` after a merge re-merges. CAN FAIL: mutant ``decode_key_no_storage``.
  9. PER-MODEL SCOPE. Inside ``decode_merged(a)`` a model b with a stale cache runs plain. CAN FAIL: mutant
     ``decode_scope_global`` (the old module-wide flag; here: any enabled layer merged, scope or not).
 10. NESTED SCOPES restore each layer's flag. CAN FAIL: mutant ``decode_scope_no_restore``.
  8b. In-place ``.data`` edits bypass versions and storage: ``invalidate_decode_merge`` re-merges. CAN FAIL: mutant
     ``invalidate_noop``.
 11. ROW GATE DEVICE. ``install_row_gate`` on CPU, then ``.to("meta")``: the gated forward runs (the gate dict is no
     buffer; the forward moves the gate). CAN FAIL: mutant ``row_gate_stays`` (the old forward: device mismatch).
     No run reaches it: self-play installs gates after the model is on its device.

No model we run reaches either path with a biased layer today (2026-12-10): the export runs only for a Moshi-family
checkpoint whose config sets ``lora``, and Moshi / PersonaPlex / Kame LMs hold no biased Linear; decode merge is
PersonaPlex-only. Lychee (Qwen2 q/k/v) wraps biased Linears, on the plain forward only.

moshi_family venv, CPU, seconds (from the setup root or a worktree view)::

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'CUDA_VISIBLE_DEVICES=
    PYTHONPATH=recipe \\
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
    "decode_plain_attr",
    "decode_key_versions_only",
    "decode_key_no_storage",
    "decode_scope_global",
    "decode_scope_no_restore",
    "invalidate_noop",
    "row_gate_stays",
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

    from speech_llm.full_duplex.common.moshi_lib.models import loaders
    from speech_llm.full_duplex.common.moshi_lib.modules.lora import replace_all_linear_with_lora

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
    from speech_llm.full_duplex.common.moshi_lib.modules import lora as lora_mod

    net = tiny(1)
    lora_mod.replace_all_linear_with_lora(net, 2, 2.0)
    net.load_state_dict(adapter(2), strict=False)
    assert lora_mod.enable_decode_merge(net, inplace=False) == 2
    x = torch.randn(3, 6)
    with torch.no_grad():
        want = net(x)
        with lora_mod.decode_merged(net):
            got = net(x)
    check(torch.allclose(got, want, atol=1e-5),
          f"2 decode-merged forward keeps the bias (max diff {float((got - want).abs().max()):.2e})")  # fmt: skip


def stacked_export_checks() -> None:
    from speech_llm.full_duplex.common.moshi_lib.modules import lora as lora_mod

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
    from speech_llm.full_duplex.common.moshi_lib.modules import lora as lora_mod

    net = nn.Sequential(nn.Linear(1, 1, bias=False))
    lora_mod.replace_all_linear_with_lora(net, 1, 1.0)
    with torch.no_grad():
        for q in net.parameters():
            q.fill_(1.0)
    return net


def disabled_in_decode_checks() -> None:
    from speech_llm.full_duplex.common.moshi_lib.modules import lora as lora_mod

    net = ones_layer()
    lora_mod.enable_decode_merge(net, inplace=False)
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
    from speech_llm.full_duplex.common.moshi_lib.modules import lora as lora_mod

    base = tiny(5)
    net = tiny(6)
    lora_mod.replace_all_linear_with_lora(net, 2, 2.0)
    res = net.load_state_dict(base.state_dict(), strict=False)
    w = net[0].frozen_W
    check(not res.unexpected_keys and torch.equal(w.weight, base[0].weight) and torch.equal(w.bias, base[0].bias),
          f"5 a base checkpoint's bias lands in frozen_W (unexpected {res.unexpected_keys})")  # fmt: skip


def decode_buffer_checks() -> None:
    from speech_llm.full_duplex.common.moshi_lib.modules import lora as lora_mod

    net = tiny(7)
    lora_mod.replace_all_linear_with_lora(net, 2, 2.0)
    net.load_state_dict(adapter(2), strict=False)
    keys = set(net.state_dict())
    lora_mod.enable_decode_merge(net, inplace=False)
    x = torch.randn(3, 6)
    with torch.no_grad(), lora_mod.decode_merged(net):
        net(x)
    net.to(torch.float64)
    x = x.double()
    try:
        with torch.no_grad():
            want = net(x)
            with lora_mod.decode_merged(net):
                got = net(x)
        ok, what = torch.allclose(got, want, atol=1e-10), f"max diff {float((got - want).abs().max()):.1e}"
    except RuntimeError as e:
        ok, what = False, str(e)[:80]
    clean = set(net.state_dict()) == keys and net[0].decode_weight.dtype == torch.float64
    check(ok and clean, f"6 decode buffer follows .to(float64), no state-dict key ({what})")


def one_layer(w: float, ab: float) -> nn.Module:
    """One wrapped Linear 1 -> 1 with W = ``w``, A = B = ``ab``, scaling 1, decode merge on in its GPU-buffer mode
    (float32; the in-place mode: test_decode_merged_lora)."""
    from speech_llm.full_duplex.common.moshi_lib.modules import lora as lora_mod

    net = nn.Sequential(nn.Linear(1, 1, bias=False))
    lora_mod.replace_all_linear_with_lora(net, 1, 1.0)
    with torch.no_grad():
        net[0].frozen_W.weight.fill_(w)
        net[0].lora_A.weight.fill_(ab)
        net[0].lora_B.weight.fill_(ab)
    lora_mod.enable_decode_merge(net, inplace=False)
    return net


def plain_and_merged(net: nn.Module, *scope: nn.Module) -> tuple[float, float]:
    """``net``'s output on 1 outside any scope and inside ``decode_merged(*scope)`` (default: ``net``)."""
    from speech_llm.full_duplex.common.moshi_lib.modules import lora as lora_mod

    one = torch.ones(1, 1)
    with torch.no_grad():
        plain = float(net(one))
        with lora_mod.decode_merged(*(scope or (net,))):
            merged = float(net(one))
    return plain, merged


def stale_cache_checks() -> None:
    """A cached merge survives no dtype round trip or ``.data`` swap; plain 1.0003 ** 2 - 1 ~ 6e-4, half rounds A, B
    to 1 (output 0)."""
    net = one_layer(-1.0, 1.0003)
    before = plain_and_merged(net)
    net.half().float()
    after = plain_and_merged(net)
    check(before[0] > 5e-4 and after == (0.0, 0.0), f"7 half().float() re-merges (before {before}, after {after})")
    net = one_layer(-1.0, 1.0)
    plain_and_merged(net)
    net[0].lora_B.weight.data = torch.full((1, 1), 2.0)
    got = plain_and_merged(net)
    check(got == (1.0, 1.0), f"8 lora_B.weight.data = ... re-merges (plain, merged: {got})")
    from speech_llm.full_duplex.common.moshi_lib.modules import lora as lora_mod

    net[0].lora_B.weight.data.fill_(3.0)  # no version or storage change: the documented explicit invalidate
    lora_mod.invalidate_decode_merge(net)
    got = plain_and_merged(net)
    check(got == (2.0, 2.0), f"8b .data.fill_ + invalidate_decode_merge re-merges (plain, merged: {got})")


def row_gate_device_checks() -> None:
    """A row gate installed on CPU, then the model moved (to ``meta``: a second device on a CPU-only node)."""
    from speech_llm.full_duplex.common.moshi_lib.modules import lora as lora_mod

    net = one_layer(1.0, 1.0)
    lora_mod.install_row_gate(net, 2)
    net.to("meta")
    try:
        with torch.no_grad():
            out = net(torch.ones(2, 1, device="meta"))
        ok, what = out.device.type == "meta", str(out.device)
    except RuntimeError as e:
        ok, what = False, str(e)[:80]
    check(ok, f"11 a row-gated forward after the model moved runs on its device ({what})")


def per_model_scope_checks() -> None:
    """decode_merged(a) leaves model b's layers plain (b's cache stale on purpose); nested scopes restore."""
    from speech_llm.full_duplex.common.moshi_lib.modules import lora as lora_mod

    a, b = one_layer(1.0, 1.0), one_layer(1.0, 1.0)
    plain_and_merged(b)
    with torch.no_grad():
        b[0].lora_B.weight.fill_(2.0)  # b's merged cache now stale: 2, the plain forward 3
    got = plain_and_merged(b, a)
    with lora_mod.decode_merged(a):
        with lora_mod.decode_merged(a, b):
            pass
        nested = (a[0]._decode_active, b[0]._decode_active)
    out = (a[0]._decode_active, b[0]._decode_active)
    check(got == (3.0, 3.0), f"9 decode_merged(a) runs model b plain (plain, in a's scope: {got})")
    check(nested == (True, False) and out == (False, False),
          f"10 nested scopes restore per layer (a, b active after inner {nested}, after outer {out})")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=MUTANTS)
    args = ap.parse_args()
    from speech_llm.full_duplex.common.moshi_lib.modules import lora as lora_mod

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
            old = " and self._decode_scaling == float(self.scaling)"
            stack.enter_context(source_mutant(lora_mod.LoRALinear, "_forward", old, ""))
        if args.mutant == "hook_weight_only":
            stack.enter_context(source_mutant(lora_mod.LoRALinear, "_load_hook", '("weight", "bias")', '("weight",)'))
        if args.mutant == "decode_plain_attr":
            reg = 'self.register_buffer("decode_weight", None, persistent=False)'
            stack.enter_context(source_mutant(lora_mod.LoRALinear, "__init__", reg, "self.decode_weight = None"))
        if args.mutant == "decode_key_versions_only":  # the review's stale case: neither _apply nor storage
            reset = "self._decode_version = self._decode_scaling = None"
            stack.enter_context(source_mutant(lora_mod.LoRALinear, "_apply", reset, "pass"))
            stack.enter_context(source_mutant(lora_mod, "refresh_decode_merge",
                                              "a.data_ptr(), b.data_ptr(), w.data_ptr()", ""))  # fmt: skip
        if args.mutant == "decode_key_no_storage":
            stack.enter_context(source_mutant(lora_mod, "refresh_decode_merge",
                                              "a.data_ptr(), b.data_ptr(), w.data_ptr()", ""))  # fmt: skip
        if args.mutant == "decode_scope_global":
            old = "self.decode_weight is not None and self._decode_active and"
            stack.enter_context(
                source_mutant(lora_mod.LoRALinear, "_forward", old, "self.decode_weight is not None and")
            )
        if args.mutant == "invalidate_noop":
            stack.enter_context(source_mutant(lora_mod, "invalidate_decode_merge",
                                              "m._decode_version = m._decode_scaling = None", "pass"))  # fmt: skip
        if args.mutant == "row_gate_stays":
            stack.enter_context(source_mutant(lora_mod.LoRALinear, "forward", "g = g.to(x.device)", "pass"))
        if args.mutant == "decode_scope_no_restore":
            stack.enter_context(source_mutant(lora_mod, "decode_merged", "m._decode_active = prev",
                                              "m._decode_active = False"))  # fmt: skip
        td = stack.enter_context(tempfile.TemporaryDirectory())
        export_checks(td)
        decode_checks()
        stacked_export_checks()
        disabled_in_decode_checks()
        load_hook_checks()
        decode_buffer_checks()
        stale_cache_checks()
        per_model_scope_checks()
        row_gate_device_checks()
    print("ALL PASS" if not FAILS else f"FAILED: {FAILS}", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

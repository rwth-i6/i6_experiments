"""Test for the training-time per-tile range clip in the v17 weight quantizers (clip study, 2026-11-19).

Run from the repo root (CPU, seconds):
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/.../ctc/qat_0711/claude/test_v17_tile_clip.py

Checks: a 3-bit tile with clip 3/7 has the 4-bit step and equals the 4-bit output clamped to +-3 codes (2 bit with
1/3 vs 3 bit likewise), unlisted bit widths and quantizers without the flag are unchanged, the stored observers
are factor x extreme and never grow back, the checkpoint is self-describing (plain v17 quantizer loads it and gives
the same eval output), gradients are zero only for clipped weights; plus the config flag plumbing.
"""

import sys
from dataclasses import asdict
from pathlib import Path

_here = Path(__file__).resolve()
_exp_root = _here.parents[11]  # .../experiments/asr_2023
for p in [_exp_root / "recipe", _exp_root / "i6_models_full", Path("/u/hilmes/src/MiniReturnn")]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import importlib
import torch

_pkg = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc.qat_0711.claude"
cfg_mod = importlib.import_module(f"{_pkg}.memristor_v17_dynmic_prec_cfg")
m17 = importlib.import_module(f"{_pkg}.memristor_v17_dynmic_prec_modules")
torch.manual_seed(0)


def check(name, cond):
    print(f"  {'OK ' if cond else 'FAIL'} {name}")
    assert cond, name


def tiled(grid, out_f, in_f):
    return m17.TiledWeightQuantizer(
        cfg_mod.SubMatrixPrecision(grid=grid, out_features=out_f, in_features=in_f, name="t"), torch.qint8,
        "per_tensor_symmetric",
    )


def tile(t, r, c, ts=128):
    return t[r * ts:(r + 1) * ts, c * ts:(c + 1) * ts]


def main():
    out_f, in_f = 256, 256
    w = torch.randn(out_f, in_f) * 0.5

    print("uniform grids")
    for low, factor in [(3, 3 / 7), (2, 1 / 3), (7, 63 / 127)]:
        q_ref = tiled([[low + 1] * 2] * 2, out_f, in_f)
        q_clip = tiled([[low] * 2] * 2, out_f, in_f)
        q_clip.enable_tile_clip({low: factor})
        q_ref.train(), q_clip.train()
        y_ref, y_clip = q_ref(w).detach(), q_clip(w).detach()
        s_ref, _ = q_ref.packed_scales_zps()
        s_clip, _ = q_clip.packed_scales_zps()
        check(f"{low} bit clip {factor:.4f}: step equals the {low + 1}-bit step", torch.allclose(s_ref, s_clip, rtol=1e-6))
        check(f"{low} bit: stored max = factor x tile max", torch.allclose(q_clip._packed_max, q_ref._packed_max * factor))
        qmax = 2 ** (low - 1) - 1
        ok = True
        for r in range(2):
            for c in range(2):
                step = s_ref[r * 2 + c]
                expect = torch.clamp(torch.round(tile(y_ref, r, c) / step), -qmax, qmax) * step
                ok = ok and torch.allclose(tile(y_clip, r, c), expect, atol=1e-6)
        check(f"{low} bit: output = {low + 1}-bit output clamped to +-{qmax} codes", ok)

    print("mixed grid, unlisted bit widths untouched")
    grid = [[4, 2], [3, 8]]
    q_plain, q_clip = tiled(grid, out_f, in_f), tiled(grid, out_f, in_f)
    q_clip.enable_tile_clip({2: 1 / 3})
    q_plain.train(), q_clip.train()
    y_plain, y_clip = q_plain(w).detach(), q_clip(w).detach()
    ratio = q_clip._packed_max / q_plain._packed_max
    check("only the 2-bit tile is clipped", torch.allclose(ratio, torch.tensor([1.0, 1 / 3, 1.0, 1.0])))
    check("other tiles bit-exact", all(torch.equal(tile(y_plain, r, c), tile(y_clip, r, c)) for r, c in [(0, 0), (1, 0), (1, 1)]))
    check("2-bit tile changed", not torch.equal(tile(y_plain, 0, 1), tile(y_clip, 0, 1)))
    frac_zero_plain = float((tile(y_plain, 0, 1) == 0).float().mean())
    frac_zero_clip = float((tile(y_clip, 0, 1) == 0).float().mean())
    print(f"     zero weights in the 2-bit tile: {frac_zero_plain:.3f} unclipped, {frac_zero_clip:.3f} clipped")
    check("clip leaves fewer zero weights in the 2-bit tile", frac_zero_clip < frac_zero_plain)

    print("observers, gradients, checkpoint")
    before = q_clip._packed_max.clone()
    q_clip(w * 0.5)
    check("smaller weights do not shrink the stored range", torch.equal(before, q_clip._packed_max))
    q_clip(w * 2.0)
    check("larger weights grow it to factor x new extreme", torch.allclose(q_clip._packed_max, 2.0 * before))
    q3 = tiled([[3] * 2] * 2, out_f, in_f)
    q3.enable_tile_clip({3: 3 / 7})
    q3.train()
    wg = w.clone().requires_grad_(True)
    q3(wg).sum().backward()
    bound = torch.maximum(-q3._packed_min, q3._packed_max)  # symmetric range of each tile
    bound = bound.reshape(2, 2).repeat_interleave(128, 0).repeat_interleave(128, 1)
    # fake-quant passes the gradient while round(w / step) stays within +-3, i.e. up to bound + step / 2
    edge = bound * (1 + 1 / 6)
    clipped = w.abs() > edge * 1.001
    check(f"zero gradient for weights beyond bound + step/2 ({float(clipped.float().mean()):.3%}), 1 inside",
          bool(clipped.any()) and bool((wg.grad[clipped] == 0).all()) and bool((wg.grad[w.abs() < edge * 0.999] == 1).all()))
    q3.eval()
    q_load = tiled([[3] * 2] * 2, out_f, in_f)
    q_load.load_state_dict(q3.state_dict())
    q_load.eval()
    check("plain v17 quantizer loads the checkpoint, same eval output", torch.equal(q3(w), q_load(w)))
    q_none = tiled([[3] * 2] * 2, out_f, in_f)
    check("no flag -> no clip buffer", getattr(q_none, "_tile_clip", None) is None)

    print("config plumbing")
    test_tow = importlib.import_module(f"{_pkg}.test_v17_tile_observers_from_weights")
    base = test_tow.model_config_dict_from_returnn_config(test_tow.RETURNN_CONFIG)
    cfg_on = cfg_mod.QuantModelTrainConfigV16.from_dict({**base, "tile_clip": {3: 3 / 7}})
    cfg_off = cfg_mod.QuantModelTrainConfigV16.from_dict(base)
    # repr, not ==: frontend_config holds activation modules, which never compare equal across two builds
    check("flag not in asdict (hash-neutral)",
          "tile_clip" not in asdict(cfg_on) and repr(asdict(cfg_on)) == repr(asdict(cfg_off)) == repr(cfg_off.to_net_args()))
    check("to_net_args carries the flag only when set",
          cfg_on.to_net_args().get("tile_clip") == {3: 3 / 7} and "tile_clip" not in cfg_off.to_net_args())
    model_mod = importlib.import_module(f"{_pkg}.memristor_v17_dynmic_prec")
    layer = {"ff": {"lin_1": [3] * 16, "lin_2": [3] * 4}, "mhsa": {"W_i": [3] * 12, "W_o": [3] * 4, "learn_emb": 3},
             "conv": {"pconv_1": [3] * 8, "pconv_2": [3] * 4, "dconv": 3}}
    d = dict(base, num_layers=2, weight_bit_prec=[layer] * 2, weight_noise=None, weight_pruning=None)
    for key, val in [("tile_clip", {"3": 3 / 7}), (None, None)]:  # str keys = after a json round trip
        model = model_mod.Model(dict(d, **({key: val} if key else {})), epoch=1, step=0)
        qs = [m for m in model.modules() if isinstance(m, m17.TiledWeightQuantizer)]
        if key:
            check(f"Model enables the clip on all {len(qs)} tiled quantizers",
                  qs and all(torch.allclose(q._tile_clip, torch.tensor(3 / 7)) for q in qs))
        else:
            check("Model without the flag: no clip buffers", qs and all(getattr(q, "_tile_clip", None) is None for q in qs))
    print("all checks passed")


if __name__ == "__main__":
    main()

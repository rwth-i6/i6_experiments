"""Test for QuantModelTrainConfigV16.tile_observers_from_weights (2026-10-20, v17 per-tile module).

Run from the repo root (CPU, ~1 min):
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/.../ctc/qat_0711/claude/test_v17_tile_observers_from_weights.py

Loads a per-tensor 8-bit pruning checkpoint (v16 recipe, 50 passes) into the v17 per-tile model with a
uniform 8-bit tile spec. Checks: asdict() unchanged (hash-neutral), to_net_args() carries the flag only when set,
strict load (no missing / unexpected keys), tile scale == max|w_tile| / 127, per-tensor conv / linear_pos /
activation observers untouched, pruning mask path gives the same scales, and that without the flag the same
checkpoint is NOT loadable (missing tile observer keys).
"""

import ast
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
model_mod = importlib.import_module(f"{_pkg}.memristor_v17_dynmic_prec")
modules = importlib.import_module(f"{_pkg}.memristor_v17_dynmic_prec_modules")

ALIAS = _exp_root / "alias/experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
CHECKPOINT = (
    ALIAS / "pruning/long_newobs/range/ctc.qat_0711.memristor_v16_ft500eps_from100eps_newobs_per_tensor_512dim_w8_a8_seed_0"
    / "training/output/models/epoch.500.pt"
)
CHECKPOINT_TILES = (
    ALIAS / "pruning/long_newobs/structured/ctc.qat_0711.memristor_v16_ft500eps_from100eps_newobs_tiles0.4_beforequant_512dim_w8_a8_seed_0"
    / "training/output/models/epoch.500.pt"
)
# model_config_dict of an existing per-tile uniform-8 training (same architecture as the checkpoint)
RETURNN_CONFIG = (
    ALIAS / "mixed_prec/long/ctc.qat_0711.claude.memristor_v17_dynmic_prec_ft25eps_from100eps_submatrix_uniform8_512dim_a8_seed_0"
    / "training/output/returnn.config"
)


def check(name, cond):
    print(f"  {'OK ' if cond else 'FAIL'} {name}")
    assert cond, name


def model_config_dict_from_returnn_config(path):
    text = path.read_text()
    start = text.index('"model_config_dict": {') + len('"model_config_dict": ')
    depth, end = 0, start
    for end in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            break
    return ast.literal_eval(text[start : end + 1])


def build(model_config_dict, flag, pruning=None):
    d = dict(model_config_dict)
    d["weight_noise"] = None
    d["weight_pruning"] = pruning
    if flag:
        d["tile_observers_from_weights"] = True
    return model_mod.Model(d, epoch=1, step=0)


def tiled_linears(model):
    return [
        (name, m) for name, m in model.named_modules()
        if isinstance(m, modules.LinearQuant) and getattr(m.weight_quantizer, "is_tiled", False)
    ]


def main():
    print("config serialisation")
    base = model_config_dict_from_returnn_config(RETURNN_CONFIG)
    cfg_off = cfg_mod.QuantModelTrainConfigV16.from_dict(base)
    cfg_on = cfg_mod.QuantModelTrainConfigV16.from_dict({**base, "tile_observers_from_weights": True})
    check("flag not in asdict (hash-neutral)", "tile_observers_from_weights" not in asdict(cfg_off)
          and "tile_observers_from_weights" not in asdict(cfg_on))
    # (value equality is not testable: frontend_config carries an nn.Module that asdict deep-copies)
    check("to_net_args without flag has exactly asdict's keys", set(cfg_off.to_net_args()) == set(asdict(cfg_off)))
    check("to_net_args with flag carries it", cfg_on.to_net_args().get("tile_observers_from_weights") is True)
    check("from_dict reads the flag (True / default False)",
          cfg_on.tile_observers_from_weights is True and cfg_off.tile_observers_from_weights is False)

    print("checkpoint load")
    sd = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    sd = sd["model"] if "model" in sd else sd

    model_off = build(base, flag=False)
    missing, unexpected = model_off.load_state_dict(sd, strict=False)
    check(f"without the flag the per-tensor checkpoint is not loadable ({len(missing)} missing, "
          f"{len(unexpected)} unexpected)", len(missing) > 0 and len(unexpected) > 0)

    model = build(base, flag=True)
    lins = tiled_linears(model)
    check(f"{len(lins)} tiled linears found (expect 8 per layer x 12 = 96)", len(lins) == 96)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    check("strict load: no missing keys", not missing)
    check("strict load: no unexpected keys", not unexpected)
    model.load_state_dict(sd, strict=True)
    check("load_state_dict(strict=True) passes", True)

    print("tile scales")
    model.eval()
    max_rel_err, n_tiles = 0.0, 0
    for name, lin in lins:
        w = sd[f"{name}.weight"].float()
        q_tiled = lin.weight_quantizer
        for r, c, row_sl, col_sl, _ in q_tiled.sub_matrix_precision.iter_tiles():
            q = q_tiled.get_tile_quantizer(r, c)
            expected = w[row_sl, col_sl].abs().max() / 127.0
            max_rel_err = max(max_rel_err, float((q.scale - expected).abs() / expected))
            n_tiles += 1
    check(f"tile scale == max|w_tile| / 127 on {n_tiles} tiles (max rel err {max_rel_err:.2e})", max_rel_err < 1e-6)
    # the packed state of the vectorized forward must agree with the observers
    name0, lin0 = lins[0]
    scales, _ = lin0.weight_quantizer.packed_scales_zps()
    w0 = sd[f"{name0}.weight"].float()
    smp = lin0.weight_quantizer.sub_matrix_precision
    exp0 = torch.stack([w0[rs, cs].abs().max() / 127.0 for _, _, rs, cs, _ in smp.iter_tiles()])
    check("packed scales (vectorized forward) agree", torch.allclose(scales, exp0, rtol=1e-6, atol=0))
    # the fake-quantized weight is within half a step of the raw weight everywhere (ranges fit the weights)
    wq = lin0.weight_quantizer(lin0.weight.detach())
    step = exp0.max()
    check("fake-quantized weight within 0.5 step of raw weight", float((wq - lin0.weight).abs().max()) <= 0.5 * step + 1e-7)

    print("untouched observers")
    msd = model.state_dict()
    kept = [k for k in sd if k.endswith(("observer.min_val", "observer.max_val")) and k in msd]
    diffs = [k for k in kept if not torch.equal(sd[k].reshape(msd[k].shape), msd[k])]
    check(f"{len(kept)} per-tensor observer buffers (activations, linear_pos, depthwise_conv) identical to the "
          f"checkpoint", len(kept) > 0 and not diffs)
    dropped = [k for k in sd if ".weight_quantizer.observer." in k and k not in msd]
    check(f"{len(dropped)} per-tensor weight observer keys replaced by tile observers (expect 96 x 3 = 288)",
          len(dropped) == 288)

    print("pruning mask path")
    pruning = cfg_mod.PercentilePruningConfig(start_epoch=1, percentile=0.8, prune_before_quant=True)
    model_p = build(base, flag=True, pruning=asdict(pruning))
    model_p.load_state_dict(sd, strict=True)
    lins_p = dict(tiled_linears(model_p))
    same = all(
        torch.allclose(lins_p[name].weight_quantizer.packed_scales_zps()[0],
                       lin.weight_quantizer.packed_scales_zps()[0], rtol=1e-6, atol=0)
        for name, lin in lins
    )
    check("pruned (pctile 0.8) and raw weights give the same tile scales (symmetric quant)", same)

    print("structured (whole-tile) pruning checkpoint, TilePruningConfig tile_fraction 0.4")
    sd_t = torch.load(CHECKPOINT_TILES, map_location="cpu", weights_only=False)
    sd_t = sd_t["model"] if "model" in sd_t else sd_t
    tile_pruning = cfg_mod.TilePruningConfig(start_epoch=1, tile_fraction=0.4, prune_before_quant=True)
    model_t = build(base, flag=True, pruning=asdict(tile_pruning))
    model_t.load_state_dict(sd_t, strict=True)
    check("strict load of the tiles0.4 checkpoint", True)
    masked_ok, n_masked, n_all = True, 0, 0
    for name, lin in tiled_linears(model_t):
        scales, _ = lin.weight_quantizer.packed_scales_zps()
        eps = lin.weight_quantizer._eps
        w = sd_t[f"{name}.weight"].float()
        keep = tile_pruning.tile_mask(w)
        smp = lin.weight_quantizer.sub_matrix_precision
        n_tiles = smp.num_row_tiles * smp.num_col_tiles
        # the mask's own count (ties at the cutoff are dropped too), not round(0.4 * n)
        expect_drop = n_tiles - int(keep.sum().item()) // (smp.tile_size * smp.tile_size)
        is_eps = (scales <= eps).sum().item()
        n_masked += is_eps
        n_all += n_tiles
        masked_ok &= is_eps == expect_drop
        # the kept tiles carry max|w| / 127 of the raw weight (pruning only zeroes whole tiles)
        for r, c, rs, cs, _ in smp.iter_tiles():
            if keep[rs, cs].max() > 0:
                exp = w[rs, cs].abs().max() / 127.0
                masked_ok &= bool(abs(scales[r * smp.num_col_tiles + c] - exp) <= 1e-6 * exp)
    check(f"{n_masked} of {n_all} tiles masked (scale = eps) = 40 % per matrix, kept tiles scale = max|w|/127",
          masked_ok and abs(n_masked / n_all - 0.4) < 0.01)
    print("all checks passed")


if __name__ == "__main__":
    main()

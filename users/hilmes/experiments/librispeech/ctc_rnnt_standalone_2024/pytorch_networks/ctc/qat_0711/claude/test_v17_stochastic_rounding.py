"""Test for stochastic rounding in the v17 weight quantizers (allocation study A, 2026-10-20).

Run from the repo root (CPU, seconds):
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/.../ctc/qat_0711/claude/test_v17_stochastic_rounding.py

Checks: mean of 10k stochastic roundings of a fixed tensor within 1 % of the tensor (unbiased), eval mode
unchanged (bit-exact vs the deterministic path), training mode without the flag unchanged, outputs on the grid,
STE gradient = identity, and the same for the scalar WeightQuantizer; plus the config flag plumbing
(InitVar not in asdict, to_net_args carries it, Model sets it on every weight quantizer).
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


def main():
    out_f, in_f = 512, 256
    grid = [[4, 4], [8, 3], [5, 5], [2, 4]]  # mixed bit widths -> several fake-quant groups
    w = torch.randn(out_f, in_f) * 0.5

    print("TiledWeightQuantizer")
    q_det = tiled(grid, out_f, in_f)
    q_sr = tiled(grid, out_f, in_f)
    q_sr.stochastic_rounding = True
    q_det.train(), q_sr.train()
    y_det = q_det(w).detach()
    y_sr = q_sr(w).detach()
    scales, _ = q_det.packed_scales_zps()
    check("observers identical after one training forward", torch.equal(q_det._packed_max, q_sr._packed_max))
    check("stochastic output differs from deterministic in training", not torch.equal(y_det, y_sr))
    # outputs lie on the per-tile grid and never deviate more than one step from the deterministic rounding
    smp = q_det.sub_matrix_precision
    on_grid, within_step = True, True
    for r, c, rs, cs, _ in smp.iter_tiles():
        s = scales[r * smp.num_col_tiles + c]
        k = y_sr[rs, cs] / s
        on_grid &= bool((k - k.round()).abs().max() < 1e-4)
        within_step &= bool(((y_sr[rs, cs] - y_det[rs, cs]).abs() / s).max() <= 1.0 + 1e-4)
    check("stochastic outputs lie on the tile grid", on_grid)
    check("stochastic outputs within one step of the deterministic rounding", within_step)
    acc = torch.zeros_like(w)
    n = 10_000
    with torch.no_grad():
        for _ in range(n):
            acc += q_sr(w)
    mean = acc / n
    rel = float((mean - w).norm() / w.norm())
    check(f"mean of {n} stochastic roundings within 1 % of the tensor (rel. L2 err {rel:.2e})", rel < 0.01)
    max_abs = float((mean - w).abs().max() / scales.max())
    check(f"max |mean - w| = {max_abs:.3f} steps (expect ~ a few sigma / sqrt(n))", max_abs < 0.1)
    # eval: both paths identical, bit-exact
    q_det.eval(), q_sr.eval()
    check("eval forward bit-exact vs deterministic", torch.equal(q_det(w), q_sr(w)))
    # training without the flag: still deterministic
    q_sr.stochastic_rounding = False
    q_sr.train()
    check("training without the flag bit-exact vs deterministic", torch.equal(q_det.train()(w), q_sr(w)))
    # STE gradient
    q_sr.stochastic_rounding = True
    w_g = w.clone().requires_grad_(True)
    (q_sr(w_g) * torch.arange(1.0, in_f + 1)).sum().backward()
    check("STE gradient = identity", torch.allclose(w_g.grad, torch.arange(1.0, in_f + 1).expand(out_f, in_f)))

    print("WeightQuantizer (scalar)")
    wq = m17.WeightQuantizer(bit_precision=4, dtype=torch.qint8, method="per_tensor_symmetric")
    wq.stochastic_rounding = True
    wq.train()
    v = torch.randn(300, 200)
    y = wq(v).detach()
    s = wq.scale
    check("scalar: outputs on the grid", bool(((y / s) - (y / s).round()).abs().max() < 1e-4))
    acc = torch.zeros_like(v)
    with torch.no_grad():
        for _ in range(n):
            acc += wq(v)
    rel = float((acc / n - v).norm() / v.norm())
    check(f"scalar: mean of {n} roundings within 1 % (rel. L2 err {rel:.2e})", rel < 0.01)
    wq.eval()
    wq_det = m17.WeightQuantizer(bit_precision=4, dtype=torch.qint8, method="per_tensor_symmetric")
    wq_det.train(), wq_det(v), wq_det.eval()
    check("scalar: eval bit-exact vs deterministic", torch.equal(wq(v), wq_det(v)))

    print("config plumbing")
    test_tow = importlib.import_module(f"{_pkg}.test_v17_tile_observers_from_weights")
    base = test_tow.model_config_dict_from_returnn_config(test_tow.RETURNN_CONFIG)
    cfg_on = cfg_mod.QuantModelTrainConfigV16.from_dict({**base, "stochastic_rounding": True})
    cfg_off = cfg_mod.QuantModelTrainConfigV16.from_dict(base)
    check("flag not in asdict", "stochastic_rounding" not in asdict(cfg_on))
    check("to_net_args carries the flag only when set",
          cfg_on.to_net_args().get("stochastic_rounding") is True and "stochastic_rounding" not in cfg_off.to_net_args())
    model_mod = importlib.import_module(f"{_pkg}.memristor_v17_dynmic_prec")
    d = dict(base, num_layers=2, weight_bit_prec=base["weight_bit_prec"][:2], weight_noise=None, weight_pruning=None,
             stochastic_rounding=True)
    model = model_mod.Model(d, epoch=1, step=0)
    qs = [m for m in model.modules() if isinstance(m, (m17.WeightQuantizer, m17.TiledWeightQuantizer))]
    check(f"Model sets the flag on all {len(qs)} weight quantizers", qs and all(q.stochastic_rounding for q in qs))
    acts = [m for m in model.modules() if isinstance(m, m17.ActivationQuantizer)]
    check("activation quantizers untouched", acts and not any(getattr(a, "stochastic_rounding", False) for a in acts))
    print("all checks passed")


if __name__ == "__main__":
    main()

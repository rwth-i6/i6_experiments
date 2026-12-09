"""Test for claude/memristor_v17_regularized (2026-10-24). CPU, ~1 min:
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 recipe/.../ctc/qat_0711/claude/test_v17_regularized.py
Checks: Model pops the regulariser key and otherwise equals the base v17 model (same state dict as v16 / the v10 base
checkpoint, strict load); l1 value == sum |w| over the 108 conformer linears only; grouplasso value == 128 * sum of
tile Frobenius norms; train_step adds reg loss with the given scale on top of the CTC loss; gradient of the l1 term
is lambda * sign(w) on the regularised weights and zero elsewhere."""
import ast
import importlib
import sys
from pathlib import Path

_here = Path(__file__).resolve()
_exp_root = _here.parents[11]
for p in [_exp_root / "recipe", _exp_root / "i6_models_full", Path("/u/hilmes/src/MiniReturnn")]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import torch

_pkg = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc.qat_0711"
reg_mod = importlib.import_module(f"{_pkg}.claude.memristor_v17_regularized")
base_mod = importlib.import_module(f"{_pkg}.claude.memristor_v17_dynmic_prec")
ALIAS = _exp_root / "alias/experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
CHECKPOINT = ALIAS / "ctc.qat_0711.memristor_v10_100eps_512dim_w8_a8_seed_0/training/output/models/epoch.1000.pt"
RETURNN_CONFIG = (ALIAS / "mixed_prec/long/ctc.qat_0711.claude.memristor_v17_dynmic_prec_ft25eps_from100eps_submatrix_uniform8_512dim_a8_seed_0"
                  / "training/output/returnn.config")


def check(name, cond):
    print(f"  {'OK ' if cond else 'FAIL'} {name}")
    assert cond, name


def mcd(path):
    t = path.read_text()
    s = t.index('"model_config_dict": {') + len('"model_config_dict": ')
    d = 0
    for e in range(s, len(t)):
        d += {"{": 1, "}": -1}.get(t[e], 0)
        if d == 0:
            break
    return ast.literal_eval(t[s:e + 1])


def main():
    from returnn.torch.context import init_train_step_run_ctx, get_run_ctx
    cfg = mcd(RETURNN_CONFIG)
    cfg.update(weight_pruning=None, weight_noise=None, weight_bit_prec=8)
    sd = torch.load(CHECKPOINT, map_location="cpu")["model"]
    print("model")
    m_l1 = reg_mod.Model({**cfg, "weight_regularizer": {"kind": "l1", "scale": 3e-5}}, epoch=1, step=0)
    m_gl = reg_mod.Model({**cfg, "weight_regularizer": {"kind": "grouplasso", "scale": 1e-4, "tile_size": 128}}, epoch=1, step=0)
    base = base_mod.Model(cfg, epoch=1, step=0)
    check("state dict == base v17 (no new parameters)", set(m_l1.state_dict()) == set(base.state_dict()))
    mi, un = m_l1.load_state_dict(sd, strict=False)
    check("v10 w8 base loads strictly", not mi and not un)
    m_gl.load_state_dict(sd, strict=True)
    check("108 regularised linears, all under conformer.", len(m_l1.regularized) == 108 and all(n.startswith("conformer.") for n, _ in m_l1.regularized))
    try:
        base_mod.Model({**cfg, "weight_regularizer": {"kind": "l1", "scale": 1.0}}, epoch=1, step=0)
        check("base model rejects the extra key (must strip for eval)", False)
    except Exception as e:  # noqa: BLE001
        check(f"base model rejects the extra key: {type(e).__name__}", True)

    print("values")
    ref_l1 = sum(m.weight.abs().sum() for _, m in m_l1.regularized)
    check(f"l1 value = sum |w| = {float(ref_l1):.1f}", torch.allclose(reg_mod.regularizer_value(m_l1), ref_l1, rtol=1e-5))
    all_w = sum(p.abs().sum() for n, p in m_l1.named_parameters() if n.endswith("weight") and p.dim() >= 2)
    check("frontend / final linear / norms excluded", float(all_w) > float(ref_l1) * 1.001)
    ref_gl = 0.0
    for _, m in m_gl.regularized:
        w = m.weight
        ref_gl = ref_gl + 128 * w.reshape(w.shape[0] // 128, 128, -1, 128).pow(2).sum((1, 3)).sqrt().sum()
    check(f"grouplasso value = 128 * sum ||W_tile||_F = {float(ref_gl):.1f}", torch.allclose(reg_mod.regularizer_value(m_gl), ref_gl, rtol=1e-5))

    print("gradient of the l1 term")
    m_l1.zero_grad()
    (3e-5 * reg_mod.regularizer_value(m_l1)).backward()
    w = m_l1.regularized[0][1].weight
    check("d/dw = lambda * sign(w) on a regularised weight", torch.allclose(w.grad, 3e-5 * torch.sign(w.detach()), atol=1e-12))
    others = [p for n, p in m_l1.named_parameters() if p.grad is not None and not any(n.startswith(r) for r, _ in m_l1.regularized)]
    check("no gradient outside the regularised weights", not others)

    print("train_step adds the loss")
    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    run_ctx = get_run_ctx()
    run_ctx.init_step(0)
    m_l1.train()
    torch.manual_seed(0)
    raw = torch.randn(2, 16000 * 2, 1) * 0.1
    data = {"raw_audio": raw, "raw_audio:size1": torch.tensor([32000, 24000]), "labels": torch.randint(0, 120, (2, 8)),
            "labels:size1": torch.tensor([8, 6])}
    reg_mod.train_step(model=m_l1, data=data, run_ctx=run_ctx)
    names = set(run_ctx.losses)
    check(f"losses {sorted(names)}", "reg_l1" in names and any(n.startswith("ctc_loss") for n in names))
    reg_loss = run_ctx.losses["reg_l1"]
    check("reg loss = raw value, scale = lambda, no inv_norm", torch.allclose(reg_loss.loss, ref_l1.detach(), rtol=1e-4)
          and reg_loss.scale == 3e-5 and reg_loss.inv_norm_factor is None)
    ctc_part = sum(l.loss * l.scale / (l.inv_norm_factor or 1) for n, l in run_ctx.losses.items() if n != "reg_l1")
    check("total_loss = ctc part + lambda * reg", torch.allclose(run_ctx.total_loss(), ctc_part + 3e-5 * reg_loss.loss, rtol=1e-5))
    print("all checks passed")


if __name__ == "__main__":
    main()

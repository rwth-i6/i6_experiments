"""Unit test for memristor_v17_dynmic_prec_learnbits (learned per-tile bit widths, 2026-10-20).

Run from the repo root (CPU, ~1-2 min):
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/.../ctc/qat_0711/claude/test_v17_learnbits.py [--calibrate]

Checks: (a) one-hot logits reproduce the plain TiledWeightQuantizer bit-exactly, (b) the penalty equals the
hand-computed expected mean bits, (c) gradients reach logits and weights, (d) hardening yields a spec that
SubMatrixPrecision.from_spec accepts and a plain quantizer built from it reproduces the hardened forward, (e) the
learned_spec.json round trip on a 2-layer Model (plain eval Model loads the hardened checkpoint, resume re-hardens).
``--calibrate`` additionally measures CTC-vs-penalty gradient magnitudes on the logits (lambda estimate).
"""

import ast
import json
import os
import sys
import tempfile
import time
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
lb = importlib.import_module(f"{_pkg}.memristor_v17_dynmic_prec_learnbits")
from returnn.torch.context import init_train_step_run_ctx, get_run_ctx

SMP = cfg_mod.SubMatrixPrecision
ALIAS = _exp_root / "alias/experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
RETURNN_CONFIG = (
    ALIAS / "mixed_prec/long/ctc.qat_0711.claude.memristor_v17_dynmic_prec_ft25eps_from100eps_submatrix_uniform8_512dim_a8_seed_0"
    / "training/output/returnn.config"
)
CHECKPOINT = (  # per-tensor 8-bit model, only used by --calibrate (trained-weight condition)
    ALIAS / "pruning/long_newobs/range/ctc.qat_0711.memristor_v16_ft500eps_from100eps_newobs_per_tensor_512dim_w8_a8_seed_0"
    / "training/output/models/epoch.500.pt"
)
LEARN = {"candidates": [3, 4, 5], "lambda": 0.05, "harden_at_subepoch": 125}
NUM_LAYERS = 2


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


def small_config(num_layers=NUM_LAYERS, weight_bit_prec=None):
    d = dict(model_config_dict_from_returnn_config(RETURNN_CONFIG))
    d["num_layers"] = num_layers
    d["weight_bit_prec"] = weight_bit_prec if weight_bit_prec is not None else d["weight_bit_prec"][:num_layers]
    d["weight_noise"], d["weight_pruning"] = None, None
    return d


def build_model(d, learn=None, **extra):
    model = model_mod.Model({**d, **extra}, epoch=1, step=0)
    if learn is not None:
        lb.enable_learned_bits(model, learn)
    return model


def fake_batch(label_target_size, batch=3, seconds=2.0, n_labels=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    T = int(16000 * seconds)
    raw_audio = torch.randn(batch, T, 1, generator=g) * 0.1
    raw_audio_len = torch.full((batch,), T, dtype=torch.int32)
    labels = torch.randint(0, label_target_size, (batch, n_labels), generator=g)
    labels_len = torch.full((batch,), n_labels, dtype=torch.int32)
    return raw_audio, raw_audio_len, labels, labels_len


def ctc_and_penalty(model, batch):
    """the proposed train_step body: normalised CTC loss (sum / num labels) and the bits penalty"""
    raw_audio, raw_audio_len, labels, labels_len = batch
    logprobs_list, feat_len = model(raw_audio=raw_audio, raw_audio_len=raw_audio_len)
    ctc = torch.nn.functional.ctc_loss(
        logprobs_list[-1].permute(1, 0, 2), labels, input_lengths=feat_len, target_lengths=labels_len,
        blank=model.train_config.label_target_size, reduction="sum", zero_infinity=True,
    ) / labels_len.sum()
    return ctc, lb.expected_mean_bits(model)


def learned_qs(model):
    return [q for *_, q in lb.learned_quantizers(model)]


# ---------------------------------------------------------------------------------------------------------------
def test_quantizer_level():
    print("quantizer level (2048x512, 64 tiles)")
    torch.manual_seed(0)
    smp = SMP([[8] * 4 for _ in range(16)], 2048, 512, "t")
    cands = [3, 4, 5]

    # (a) one-hot logits == plain quantizer, uniform and mixed grids, both quant methods, running observers
    for method in ("per_tensor_symmetric", "per_tensor"):
        mixed_grid = [[cands[(r + c) % 3] for c in range(4)] for r in range(16)]
        for grid in ([[4] * 4 for _ in range(16)], mixed_grid):
            q = lb.LearnedBitsTiledWeightQuantizer(smp, torch.qint8, method, cands)
            plain = modules.TiledWeightQuantizer(SMP(grid, 2048, 512, "p"), torch.qint8, method)
            with torch.no_grad():
                q.bit_logits.zero_()
                for idx, (r, c, _, _, prec) in enumerate(SMP(grid, 2048, 512).iter_tiles()):
                    q.bit_logits[idx, cands.index(prec)] = 1e4  # softmax underflows to an exact one-hot
            ok = True
            for step in range(3):
                w = torch.randn(2048, 512) * (1.0 + step)
                ok &= torch.equal(q(w), plain(w))
            q.eval(), plain.eval()
            ok &= torch.equal(q(w), plain(w))
            check(f"(a) one-hot == plain, grid={'uniform4' if grid[0][0] == grid[1][0] == 4 and grid[0][1] == 4 else 'mixed'} {method}", ok)

    # (b) penalty == hand-computed expected mean bits
    q = lb.LearnedBitsTiledWeightQuantizer(smp, torch.qint8, "per_tensor_symmetric", cands)
    with torch.no_grad():
        q.bit_logits.normal_(0, 2.0)
    p = torch.softmax(q.bit_logits.detach().double(), dim=1)
    expected = (p * torch.tensor(cands, dtype=torch.double)).sum(dim=1)
    check("(b) expected_bits per tile == softmax @ candidates", torch.allclose(q.expected_bits().double(), expected, atol=1e-6))
    check("(b) init logits (zeros) give mean bits 4.0 for [3,4,5]",
          abs(float(lb.LearnedBitsTiledWeightQuantizer(smp, torch.qint8, "per_tensor_symmetric", cands).expected_bits().mean()) - 4.0) < 1e-6)

    # (c) gradients reach logits and weights (STE through every candidate)
    w = torch.randn(2048, 512, requires_grad=True)
    out = q(w)
    (out * torch.randn_like(out)).sum().backward()
    check("(c) logits grad nonzero on every tile", bool((q.bit_logits.grad.abs().sum(dim=1) > 0).all()))
    check("(c) weight grad nonzero (STE), fraction of nonzeros > 0.9",
          float((w.grad != 0).float().mean()) > 0.9)
    pen = q.expected_bits().sum() / q.num_tiles
    q.bit_logits.grad = None
    pen.backward()
    check("(c) penalty grad reaches logits", bool((q.bit_logits.grad.abs() > 0).any()))

    # (d) hardening: argmax grid, SubMatrixPrecision accepts it, plain quantizer from it == hardened forward
    q.train()
    w_obs = torch.randn(2048, 512) * 1.3
    q(w_obs)
    grid = q.harden()
    argmax_bits = [cands[i] for i in q.bit_logits.argmax(dim=1).tolist()]
    check("(d) chosen grid == argmax of the logits", [b for row in grid for b in row] == argmax_bits)
    check("(d) chosen grid is not uniform (test is meaningful)", len({b for row in grid for b in row}) > 1)
    smp_h = SMP.from_spec(grid, 2048, 512, "hardened")
    check("(d) SubMatrixPrecision.from_spec accepts the grid", smp_h is not None and smp_h.grid == grid)
    plain = modules.TiledWeightQuantizer(smp_h, torch.qint8, "per_tensor_symmetric")
    plain.load_state_dict({k: v for k, v in q.state_dict().items() if k.startswith("quantizers.")}, strict=True)
    q.eval(), plain.eval()
    w = torch.randn(2048, 512)
    check("(d) plain quantizer from the spec + observers == hardened forward (bit-exact)", torch.equal(q(w), plain(w)))
    q.set_scale_and_zp()
    plain.set_scale_and_zp()
    check("(d) per-tile scales (conversion path) equal",
          all(torch.equal(q.get_tile_quantizer(r, c).scale, plain.quantizers[r][c].scale) for r in range(16) for c in range(4)))
    check("(d) logits frozen after hardening", q.bit_logits.requires_grad is False)
    check("(d) state dict keys = v17 layout + bit_logits + chosen_bits",
          set(q.state_dict()) - set(plain.state_dict()) == set(lb.EXTRA_STATE_KEYS))

    # plain (v16/v17) checkpoint loads into a fresh learned quantizer: the two extra keys are filled in
    q_fresh = lb.LearnedBitsTiledWeightQuantizer(smp, torch.qint8, "per_tensor_symmetric", cands)
    q_fresh.load_state_dict(plain.state_dict(), strict=True)
    check("plain checkpoint -> learned quantizer loads strictly (missing keys filled), stays soft",
          not q_fresh.is_hardened and bool((q_fresh.chosen_bits < 0).all()))

    # resume: hardened checkpoint -> fresh learned quantizer re-hardens on load
    q_res = lb.LearnedBitsTiledWeightQuantizer(smp, torch.qint8, "per_tensor_symmetric", cands)
    q_res.load_state_dict(q.state_dict(), strict=True)
    q_res.eval()
    check("resume: hardened checkpoint re-hardens on load, forward bit-exact",
          q_res.is_hardened and q_res.sub_matrix_precision.grid == grid and torch.equal(q_res(w), q(w)))


def test_model_level():
    print(f"model level ({NUM_LAYERS}-layer model from {RETURNN_CONFIG.parent.parent.parent.name})")
    torch.manual_seed(0)
    base = small_config()
    t0 = time.time()
    model = build_model(base, learn=LEARN)
    print(f"  (built in {time.time() - t0:.1f}s)")
    qs = learned_qs(model)
    check(f"{len(qs)} learned matrices (expect 8 per layer)", len(qs) == 8 * NUM_LAYERS)
    extra = {k for k in model.state_dict() if k.endswith(lb.EXTRA_STATE_KEYS)}
    check(f"{len(extra)} extra state-dict keys (2 per learned matrix)", len(extra) == 2 * len(qs))

    # a plain per-tile model's checkpoint (finetune preload) loads strictly into the learn-mode model
    plain_model = build_model(base)
    plain_sd = plain_model.state_dict()
    check("plain v17 checkpoint -> learn-mode model: strict load ok",
          model.load_state_dict(plain_sd, strict=True) is not None)

    # soft training step with the proposed train_step body
    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    model.train()
    batch = fake_batch(base["label_target_size"])
    ctc, pen = ctc_and_penalty(model, batch)
    check(f"penalty at init == 4.0 (got {float(pen):.6f})", abs(float(pen) - 4.0) < 1e-5)
    (ctc + LEARN["lambda"] * pen).backward()
    check("ctc loss finite, logits receive gradient in every learned matrix",
          torch.isfinite(ctc) and all(q.bit_logits.grad is not None and bool(q.bit_logits.grad.abs().sum() > 0) for q in qs))
    # mark_as_loss path as in train_step
    run_ctx = get_run_ctx()
    run_ctx.init_step(0)
    run_ctx.mark_as_loss(name="ctc_loss_layer2", loss=ctc.detach() * 24, scale=1.0, inv_norm_factor=torch.tensor(24))
    run_ctx.mark_as_loss(name="bits_penalty", loss=pen.detach(), scale=LEARN["lambda"])
    check("run_ctx.total_loss() = ctc + lambda * penalty",
          abs(float(run_ctx.total_loss()) - float(ctc + LEARN["lambda"] * pen)) < 1e-5)

    # (e) hardening + learned_spec.json round trip
    with torch.no_grad():
        for q in qs:
            q.bit_logits.normal_(0, 2.0)
    check("harden_if_due before harden_at_subepoch is a no-op",
          lb.harden_if_due(model, LEARN["harden_at_subepoch"] - 1) is None and not any(q.is_hardened for q in qs))
    hardened_sd = None
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            spec = lb.harden_if_due(model, LEARN["harden_at_subepoch"])
            check("harden_if_due at harden_at_subepoch hardens and returns the spec", spec is not None and all(q.is_hardened for q in qs))
            check("second call is a no-op", lb.harden_if_due(model, LEARN["harden_at_subepoch"] + 1) is None)
            path = Path(tmp) / lb.LEARNED_SPEC_FILENAME
            check("learned_spec.json written to the cwd", path.exists())
            loaded = json.loads(path.read_text())
        finally:
            os.chdir(cwd)
    check("json round trip: weight_bit_prec identical", loaded["weight_bit_prec"] == spec["weight_bit_prec"])
    check(f"{len(loaded['weight_bit_prec'])} layer entries with keys ff/mhsa/conv (+ ff1/ff2 when they differ, ff == ff1)",
          len(loaded["weight_bit_prec"]) == NUM_LAYERS
          and all(set(e) in ({"ff", "mhsa", "conv"}, {"ff", "ff1", "ff2", "mhsa", "conv"})
                  and e.get("ff1", e["ff"]) == e["ff"] for e in loaded["weight_bit_prec"]))
    e0 = loaded["weight_bit_prec"][0]
    ff0 = e0["ff"]
    check("learned grids are 2D lists, scalars (learn_emb, dconv) copied from the config",
          isinstance(ff0["lin_1"][0], list) and len(ff0["lin_1"]) == 16 and len(ff0["lin_1"][0]) == 4
          and e0["mhsa"]["learn_emb"] == 8 and e0["conv"]["dconv"] == 8)
    all_bits = [b for q in qs for row in q.chosen_grid() for b in row]
    check(f"mean_bits in json == hand-computed ({loaded['mean_bits']:.4f})",
          abs(loaded["mean_bits"] - sum(all_bits) / len(all_bits)) < 1e-9
          and loaded["num_learned_weights"] == len(all_bits) * 128 * 128)
    check("per_matrix summaries present", len(loaded["per_matrix"]) == len(qs)
          and all(set(v) == {"mean_bits", "tiles", "counts"} for v in loaded["per_matrix"].values()))

    # the config validates the spec; a plain eval Model built from it loads the hardened checkpoint
    eval_cfg_dict = small_config(weight_bit_prec=loaded["weight_bit_prec"])
    cfg_mod.QuantModelTrainConfigV16.from_dict(eval_cfg_dict)
    check("QuantModelTrainConfigV16.from_dict validates the learned spec", True)
    eval_model = build_model(eval_cfg_dict)
    hardened_sd = model.state_dict()
    missing, unexpected = eval_model.load_state_dict(hardened_sd, strict=False)
    check("plain eval Model: no missing keys", not missing)
    check(f"plain eval Model: unexpected keys are exactly the {len(extra)} bit_logits/chosen_bits keys", set(unexpected) == extra)
    eval_model.load_state_dict({k: v for k, v in hardened_sd.items() if k not in extra}, strict=True)
    model.eval(), eval_model.eval()
    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    with torch.no_grad():
        out_h, _ = model(raw_audio=batch[0], raw_audio_len=batch[1])
        out_e, _ = eval_model(raw_audio=batch[0], raw_audio_len=batch[1])
    check("hardened learn model == plain eval model from the spec (bit-exact log-probs)", torch.equal(out_h[-1], out_e[-1]))
    plain_grids = [lin.weight_quantizer.sub_matrix_precision.grid for lin in
                   [m for m in eval_model.conformer.modules() if isinstance(m, modules.LinearQuant)
                    and getattr(m.weight_quantizer, "is_tiled", False)]]
    check("plain eval model carries the learned grids", sorted(map(str, plain_grids)) == sorted(str(q.chosen_grid()) for q in qs))

    # resume: a fresh learn-mode model re-hardens itself from the checkpoint (chosen_bits buffer)
    resumed = build_model(base, learn=LEARN)
    resumed.load_state_dict(hardened_sd, strict=True)
    resumed.eval()
    with torch.no_grad():
        out_r, _ = resumed(raw_audio=batch[0], raw_audio_len=batch[1])
    check("resume: strict load re-hardens, forward bit-exact, harden_if_due no-op",
          all(q.is_hardened for q in learned_qs(resumed)) and torch.equal(out_r[-1], out_h[-1])
          and lb.harden_if_due(resumed, LEARN["harden_at_subepoch"]) is None)
    check("resume: penalty is the hardened mean bits (constant)", abs(float(lb.expected_mean_bits(resumed)) - loaded["mean_bits"]) < 1e-6)


def calibrate(trained_weights: bool):
    """CALIBRATION ESTIMATE: CTC vs penalty gradient magnitudes on the logits, 2-layer model, random data."""
    label = "trained weights (layers 0-1 of the 8-bit per-tensor model)" if trained_weights else "random init"
    print(f"calibration [{label}]")
    torch.manual_seed(0)
    base = small_config()
    model = build_model(base, learn=LEARN, **({"tile_observers_from_weights": True} if trained_weights else {}))
    if trained_weights:
        sd = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        sd = sd["model"] if "model" in sd else sd
        sd = {k: v for k, v in sd.items() if not k.startswith("final_linear")}
        missing, _ = model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.startswith("final_linear")]
        assert not missing, missing[:5]
    qs = learned_qs(model)
    n_tiles_2 = sum(q.num_tiles for q in qs)
    n_tiles_12 = n_tiles_2 * 12 // NUM_LAYERS
    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    model.train()
    opt = torch.optim.RAdam(model.parameters(), lr=5e-5, weight_decay=0.01, decoupled_weight_decay=True)
    rows = []
    for step in range(4):
        batch = fake_batch(base["label_target_size"], seed=step)
        opt.zero_grad(set_to_none=True)
        ctc, pen = ctc_and_penalty(model, batch)
        ctc.backward(retain_graph=True)
        g_task = torch.cat([q.bit_logits.grad.flatten() for q in qs])
        g_w_task = torch.cat([lin.weight.grad.flatten() for lin in model.conformer.modules()
                              if isinstance(lin, modules.LinearQuant) and isinstance(lin.weight_quantizer, lb.LearnedBitsTiledWeightQuantizer)])
        for q in qs:
            q.bit_logits.grad = None
        pen.backward()
        g_pen = torch.cat([q.bit_logits.grad.flatten() for q in qs])  # lambda = 1, this 2-layer model
        rows.append((float(ctc), float(pen), g_task.abs().mean().item(), g_task.abs().median().item(),
                     g_pen.abs().mean().item(), g_w_task.abs().mean().item()))
        # one optimizer step on ctc + lambda * penalty so later rows see slightly moved logits / weights
        opt.zero_grad(set_to_none=True)
        ctc2, pen2 = ctc_and_penalty(model, batch)
        (ctc2 + LEARN["lambda"] * pen2).backward()
        opt.step()
    print("  step  ctc/label  E[bits]  |g_task(logit)| mean  median   |g_pen(logit)| mean (lambda=1, 2 layers)  |g_task(weight)| mean")
    for i, r in enumerate(rows):
        print(f"  {i:>4}  {r[0]:9.3f}  {r[1]:7.4f}  {r[2]:11.3e} {r[3]:11.3e}   {r[4]:11.3e}  {r[5]:11.3e}")
    g_task_mean = sum(r[2] for r in rows) / len(rows)
    g_pen_2 = sum(r[4] for r in rows) / len(rows)
    # per-logit penalty gradient at lambda = 1 is p_k (b_k - E[b]) / n_tiles: it shrinks with the model's tile count
    g_pen_12 = g_pen_2 * n_tiles_2 / n_tiles_12
    lam_mid_12 = g_task_mean / g_pen_12
    print(f"  tiles: {n_tiles_2} (2 layers) -> {n_tiles_12} (12 layers); |g_pen| per logit at lambda=1: "
          f"{g_pen_2:.3e} (2 layers) / {g_pen_12:.3e} (12 layers, analytic 2/9/n_tiles = {2 / 9 / n_tiles_12:.3e})")
    print(f"  lambda where penalty pull == task pull on the logits, 12-layer model: {lam_mid_12:.3g}  "
          f"(2-layer model: {g_task_mean / g_pen_2:.3g})")
    print(f"  proposed decade (12 layers): {lam_mid_12 / 3:.3g} / {lam_mid_12:.3g} / {lam_mid_12 * 3:.3g}   [{label}]")
    return lam_mid_12


def benchmark():
    print("runtime (CPU, 2048x512, 64 tiles, fwd+bwd of the weight quantizer only)")
    smp = SMP([[8] * 4 for _ in range(16)], 2048, 512, "b")
    plain = modules.TiledWeightQuantizer(smp, torch.qint8, "per_tensor_symmetric")
    soft = lb.LearnedBitsTiledWeightQuantizer(smp, torch.qint8, "per_tensor_symmetric", LEARN["candidates"])
    w = torch.randn(2048, 512, requires_grad=True)
    res = {}
    for name, q in (("plain v17", plain), ("soft K=3", soft)):
        for _ in range(3):
            q(w).sum().backward()
        t0 = time.perf_counter()
        for _ in range(20):
            q(w).sum().backward()
        res[name] = (time.perf_counter() - t0) / 20 * 1000
    print("  " + ", ".join(f"{k} {v:.2f} ms" for k, v in res.items()) + f"  -> soft/plain {res['soft K=3'] / res['plain v17']:.1f}x")


if __name__ == "__main__":
    test_quantizer_level()
    test_model_level()
    benchmark()
    print("all checks passed")
    if "--calibrate" in sys.argv:
        calibrate(trained_weights=False)
        calibrate(trained_weights=True)

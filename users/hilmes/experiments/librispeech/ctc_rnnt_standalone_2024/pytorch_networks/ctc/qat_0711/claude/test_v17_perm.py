"""Unit test for memristor_v17_dynmic_prec_perm (importance-sorted re-tiling), CPU, ~1 min.

Run from the repo root:
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/.../ctc/qat_0711/claude/test_v17_perm.py

Builds the real per-tile Model (model_config_dict of the uniform8 v17 training, cut to 2 layers), calibrates the
observers with one train-mode forward and checks:
  (a) fp32 equivariance: all quantizers replaced by identity, eval forward before == after a RANDOM permutation
      of every group (FF, MHSA q/k + v within heads, conv GLU pairs), |diff| < 1e-5
  (b) fake-quant equivariance: tile observers of all tiled linears set to the GLOBAL min/max of their matrix
      (same scale for every tile, so the fake quant commutes with the permutation), activation observers as
      calibrated (per-tensor, permutation invariant); eval forward before == after, |diff| < 1e-5
  (c) importance sorting: crafted importance -> the k most important units occupy the first rows of lin_1 /
      the first per-head positions of q/k and v / the first channels of pconv_1 (value + gate rows + dconv +
      norm + pconv_2 columns); and the gradient hook accumulates exactly sum_steps w * dL/dw (incl. a
      GradScaler-style scale)
  (d) state_dict keys unchanged (and no extra keys) after a permutation
  (e) RAdam state (exp_avg / exp_avg_sq) is permuted exactly like the parameters
  (f) maybe_permute trigger: perm_every_subepochs=2, perm_until_subepoch=4 -> permutes at the first step of
      sub-epochs 2 and 4 only, then detaches the hooks
"""

import ast
import copy
import sys
import time
from pathlib import Path

_here = Path(__file__).resolve()
_exp_root = _here.parents[11]  # .../experiments/asr_2023
for p in [_exp_root / "recipe", _exp_root / "i6_models_full", Path("/u/hilmes/src/MiniReturnn")]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import importlib
import torch
from torch import nn

_pkg = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc.qat_0711.claude"
model_mod = importlib.import_module(f"{_pkg}.memristor_v17_dynmic_prec")
modules = importlib.import_module(f"{_pkg}.memristor_v17_dynmic_prec_modules")
perm_mod = importlib.import_module(f"{_pkg}.memristor_v17_dynmic_prec_perm")
from returnn.torch.context import init_train_step_run_ctx, get_run_ctx

ALIAS = _exp_root / "alias/experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
RETURNN_CONFIG = (
    ALIAS / "mixed_prec/long/ctc.qat_0711.claude.memristor_v17_dynmic_prec_ft25eps_from100eps_submatrix_uniform8_512dim_a8_seed_0"
    / "training/output/returnn.config"
)
NUM_LAYERS = 2
TOL = 1e-5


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


class _FakeUpdater:
    def __init__(self, optimizer=None, scaler=None):
        self.optimizer = optimizer
        self._grad_scaler = scaler


class _FakeEngine:
    def __init__(self, model, optimizer=None, scaler=None):
        self._model = model
        self._updater = _FakeUpdater(optimizer, scaler)


class _FakeScaler:  # what the hook reads from torch.amp.GradScaler during backward
    def __init__(self, scale):
        self._scale = torch.tensor(scale)


def build(base):
    d = dict(base)
    d["num_layers"] = NUM_LAYERS
    d["weight_bit_prec"] = list(base["weight_bit_prec"])[:NUM_LAYERS]
    d["weight_noise"] = None
    d["weight_pruning"] = None
    return model_mod.Model(d, epoch=1, step=0)


def make_batch(seed=0, batch=2, seconds=1.5, label_len=6, num_labels=184):
    g = torch.Generator().manual_seed(seed)
    T = int(16000 * seconds)
    raw_audio = torch.randn(batch, T, 1, generator=g) * 0.1
    raw_audio_len = torch.tensor([T, T - 4000])
    labels = torch.randint(0, num_labels, (batch, label_len), generator=g)
    labels_len = torch.tensor([label_len, label_len - 2])
    return raw_audio, raw_audio_len, labels, labels_len


def forward_eval(model, raw_audio, raw_audio_len):
    model.eval()
    with torch.no_grad():
        logprobs, _ = model(raw_audio=raw_audio, raw_audio_len=raw_audio_len)
    return logprobs[-1]


def ctc_loss(model, raw_audio, raw_audio_len, labels, labels_len):
    logprobs, feat_len = model(raw_audio=raw_audio, raw_audio_len=raw_audio_len)
    return nn.functional.ctc_loss(
        logprobs[-1].permute(1, 0, 2), labels, feat_len, labels_len,
        blank=model.train_config.label_target_size, reduction="sum", zero_infinity=True,
    )


def disable_quantizers(model):
    n = 0
    for m in model.modules():
        if isinstance(m, (modules.WeightQuantizer, modules.TiledWeightQuantizer, modules.ActivationQuantizer)):
            m.forward = lambda t: t
            n += 1
    return n


def tiled_linears(model):
    return [m for m in model.modules() if isinstance(m, modules.LinearQuant) and getattr(m.weight_quantizer, "is_tiled", False)]


def random_permute_all(model, seed):
    """apply a random permutation to every group (random importance), no optimizer"""
    g = torch.Generator().manual_seed(seed)
    groups = perm_mod.collect_groups(model)
    for group in groups:
        imp = torch.rand(group.importance(None).shape, generator=g)
        group.apply(imp, optimizer=None)
    return groups


def main():
    torch.manual_seed(0)
    base = model_config_dict_from_returnn_config(RETURNN_CONFIG)
    model = build(base)
    model.train_config.perm_every_subepochs = 0  # cfg.py fields not present yet: set as attributes
    model.train_config.perm_until_subepoch = 0
    raw_audio, raw_audio_len, labels, labels_len = make_batch()
    init_train_step_run_ctx(device="cpu", engine=_FakeEngine(model), epoch=1)  # epoch 1 < specaug start

    print("setup")
    groups = perm_mod.collect_groups(model)
    kinds = [g.kind for g in groups]
    check(f"{len(groups)} groups for {NUM_LAYERS} layers, order per block {kinds[:4]}",
          len(groups) == 4 * NUM_LAYERS and kinds[:4] == ["ff", "mhsa", "conv", "ff"])
    # calibrate observers (weights + activations) with one train-mode forward
    model.train()
    with torch.no_grad():
        model(raw_audio=raw_audio, raw_audio_len=raw_audio_len)
    ref_out = forward_eval(model, raw_audio, raw_audio_len)
    check(f"calibrated eval forward is finite, out shape {tuple(ref_out.shape)}", torch.isfinite(ref_out).all())

    print("(a) fp32 equivariance (quantizers = identity, random permutation of every group)")
    m_ref = copy.deepcopy(model)
    m_perm = copy.deepcopy(model)
    nq = disable_quantizers(m_ref)
    disable_quantizers(m_perm)
    out_ref = forward_eval(m_ref, raw_audio, raw_audio_len)
    groups_a = random_permute_all(m_perm, seed=1)
    out_perm = forward_eval(m_perm, raw_audio, raw_audio_len)
    diff = float((out_ref - out_perm).abs().max())
    check(f"{nq} quantizers disabled, max |diff| = {diff:.2e} < {TOL}", diff < TOL)
    changed = sum(not torch.equal(a, b) for a, b in zip(m_ref.state_dict().values(), m_perm.state_dict().values()))
    check(f"permutation did change parameters ({changed} tensors differ)", changed > 0)
    # sanity against identity permutations: every group really moved units
    check("no group permutation is the identity",
          all(not torch.equal(g.last_perm, torch.arange(g.last_perm.numel())) for g in groups_a))

    print("(b) fake-quant equivariance (tile observers = global min/max per matrix)")
    m_ref = copy.deepcopy(model)
    for lin in tiled_linears(m_ref):
        perm_mod.reset_tile_observers(lin, mode="global")
    m_perm = copy.deepcopy(m_ref)
    out_ref = forward_eval(m_ref, raw_audio, raw_audio_len)
    groups_b = random_permute_all(m_perm, seed=2)
    for lin in tiled_linears(m_perm):
        perm_mod.reset_tile_observers(lin, mode="global")
    out_perm = forward_eval(m_perm, raw_audio, raw_audio_len)
    scales_ref, _ = tiled_linears(m_ref)[0].weight_quantizer.packed_scales_zps()
    check("global mode gives one scale for all tiles", bool((scales_ref == scales_ref[0]).all()))
    # (b-i) the fake-quantized weights are exactly the permuted fake-quantized weights (bitwise)
    g_ref, g_perm = perm_mod.collect_groups(m_ref), groups_b
    with torch.no_grad():
        exact = True
        for gr, gp in zip(g_ref, g_perm):
            for lr_, lp_ in zip(gr.tiled_linears(), gp.tiled_linears()):
                fq_r = lr_.quantize_and_prune(lr_.weight, False)
                fq_p = lp_.quantize_and_prune(lp_.weight, False)
                exact &= torch.equal(fq_r.flatten().sort().values, fq_p.flatten().sort().values)
            lr_, lp_ = gr.tiled_linears()[0], gp.tiled_linears()[0]  # producing matrix: row-permuted bitwise
            fq_r = lr_.quantize_and_prune(lr_.weight, False)
            fq_p = lp_.quantize_and_prune(lp_.weight, False)
            rows = gp.last_perm if gp.kind != "conv" else torch.cat([gp.last_perm, gp.C + gp.last_perm])
            exact &= torch.equal(fq_p, fq_r[rows])
    check("fake-quantized weights of every tiled linear are exactly the permuted ones (bitwise)", exact)
    # (b-ii) weight fake-quant active, activation quantizers = identity: continuous path, strict tolerance
    m_ref_w, m_perm_w = copy.deepcopy(m_ref), copy.deepcopy(m_perm)
    for mm in (m_ref_w, m_perm_w):
        for sub in mm.modules():
            if isinstance(sub, modules.ActivationQuantizer):
                sub.forward = lambda t: t
    diff_w = float((forward_eval(m_ref_w, raw_audio, raw_audio_len) - forward_eval(m_perm_w, raw_audio, raw_audio_len)).abs().max())
    check(f"weight-quantized forward (activation quantizers off): max |diff| = {diff_w:.2e} < {TOL}", diff_w < TOL)
    # (b-iii) full fake-quant forward: activation rounding is discontinuous, a 1e-6 summation-order change can flip
    # single activation LSBs (seen: 1 element in 2 of 8 blocks, 1 LSB = 0.0086); bound at LSB level, report
    d = (out_ref - out_perm).abs()
    frac = float((d > TOL).float().mean())
    check(f"full fake-quant forward: max |diff| = {float(d.max()):.2e} (< 1e-2, one activation LSB), "
          f"{frac * 100:.1f}% of outputs > {TOL} (< 5%)", float(d.max()) < 1e-2 and frac < 0.05)
    # and with the per-tile reset (the training behaviour) the output differs only by quantization noise
    m_tile = copy.deepcopy(m_perm)
    for lin in tiled_linears(m_tile):
        perm_mod.reset_tile_observers(lin, mode="per_tile")
    out_tile = forward_eval(m_tile, raw_audio, raw_audio_len)
    print(f"      info: per-tile observer reset after permutation moves the output by max {float((out_tile - out_ref).abs().max()):.2e}")
    lin0 = tiled_linears(m_tile)[0]
    smp = lin0.weight_quantizer.sub_matrix_precision
    exp_min = torch.stack([lin0.weight[rs, cs].min() for _, _, rs, cs, _ in smp.iter_tiles()])
    exp_max = torch.stack([lin0.weight[rs, cs].max() for _, _, rs, cs, _ in smp.iter_tiles()])
    obs_min = torch.stack([q.observer.min_val for row in lin0.weight_quantizer.quantizers for q in row])
    check("per-tile reset: packed min/max and observer children == tile min/max of the permuted weight",
          torch.equal(lin0.weight_quantizer._packed_min, exp_min) and torch.equal(lin0.weight_quantizer._packed_max, exp_max)
          and torch.equal(obs_min, exp_min))

    print("(c) importance sorting + gradient hook")
    m = copy.deepcopy(model)
    opt = torch.optim.RAdam(m.parameters(), lr=1e-3, decoupled_weight_decay=True, weight_decay=0.01, eps=1e-12)
    state = perm_mod.PermState(m, optimizer=opt, grad_scaler=_FakeScaler(4.0))
    state.attach_hooks()
    m.train()
    manual = {id(g.producing): torch.zeros_like(g.producing) for g in state.groups}
    for step in range(2):
        opt.zero_grad()
        loss = ctc_loss(m, raw_audio, raw_audio_len, labels, labels_len) * 4.0  # scaled loss like GradScaler
        loss.backward()
        for g in state.groups:
            manual[id(g.producing)] += g.producing.detach() * g.producing.grad / 4.0
        opt.step()
    opt.zero_grad()
    max_err = max(float((state.acc[k] - v).abs().max()) for k, v in manual.items())
    nonzero = all(float(v.abs().sum()) > 0 for v in manual.values())
    check(f"hook accumulates sum_steps w * dL/dw over 2 steps (unscaled), max err {max_err:.2e}, stats nonzero",
          max_err < 1e-6 and nonzero and state.has_stats)
    # crafted importance: unit u gets importance (u * 7919) % N -> known descending order
    g_ff, g_mhsa, g_conv = state.groups[0], state.groups[1], state.groups[2]
    w1_old = g_ff.lin_1.weight.detach().clone()
    b1_old = g_ff.lin_1.bias.detach().clone()
    w2_old = g_ff.lin_2.weight.detach().clone()
    N = w1_old.shape[0]
    imp_ff = ((torch.arange(N) * 7919) % N).float()
    expect = torch.argsort(imp_ff, descending=True, stable=True)
    g_ff.apply(imp_ff, optimizer=None)
    k = 128
    check("FF: first 128 rows of lin_1 are the 128 most important units (row i = old row expect[i])",
          torch.equal(g_ff.lin_1.weight.detach()[:k], w1_old[expect[:k]]) and torch.equal(g_ff.lin_1.bias.detach(), b1_old[expect])
          and torch.equal(g_ff.lin_2.weight.detach(), w2_old[:, expect]))
    H, D, E = g_mhsa.H, g_mhsa.D, g_mhsa.E
    qkv_old = g_mhsa.qkv.weight.detach().clone()
    out_old = g_mhsa.out.weight.detach().clone()
    pos_old = g_mhsa.mhsa.linear_pos.weight.detach().clone()
    pbu_old = g_mhsa.mhsa.pos_bias_u.detach().clone()
    imp = torch.rand(2, H, D)
    g_mhsa.apply(imp, optimizer=None)
    e_qk = torch.argsort(imp[0], dim=1, descending=True, stable=True)
    e_v = torch.argsort(imp[1], dim=1, descending=True, stable=True)
    q_idx = (torch.arange(H)[:, None] * D + e_qk).reshape(-1)
    v_idx = (torch.arange(H)[:, None] * D + e_v).reshape(-1)
    check("MHSA: q and k rows sorted within each head by q+k importance, v rows by v importance",
          torch.equal(g_mhsa.qkv.weight.detach()[:E], qkv_old[q_idx]) and torch.equal(g_mhsa.qkv.weight.detach()[E:2 * E], qkv_old[E + q_idx])
          and torch.equal(g_mhsa.qkv.weight.detach()[2 * E:], qkv_old[2 * E + v_idx]))
    check("MHSA: linear_pos rows and pos_bias_u follow the q/k permutation, out_proj columns the v permutation",
          torch.equal(g_mhsa.mhsa.linear_pos.weight.detach(), pos_old[q_idx])
          and torch.equal(g_mhsa.mhsa.pos_bias_u.detach(), pbu_old.reshape(-1)[q_idx].view(H, D))
          and torch.equal(g_mhsa.out.weight.detach(), out_old[:, v_idx]))
    check("MHSA: within-head permutation never changes tile membership (tile change 0.0)", g_mhsa.last_tile_change == 0.0)
    C = g_conv.C
    p1_old = g_conv.pconv_1.weight.detach().clone()
    dw_old = g_conv.dconv.weight.detach().clone()
    nw_old = g_conv.norm.weight.detach().clone()
    p2_old = g_conv.pconv_2.weight.detach().clone()
    imp_c = torch.rand(C)
    e_c = torch.argsort(imp_c, descending=True, stable=True)
    g_conv.apply(imp_c, optimizer=None)
    check("conv: GLU value + gate rows, dconv channels, norm weight and pconv_2 columns all follow the channel sort",
          torch.equal(g_conv.pconv_1.weight.detach()[:C], p1_old[e_c]) and torch.equal(g_conv.pconv_1.weight.detach()[C:], p1_old[C + e_c])
          and torch.equal(g_conv.dconv.weight.detach(), dw_old[e_c]) and torch.equal(g_conv.norm.weight.detach(), nw_old[e_c])
          and torch.equal(g_conv.pconv_2.weight.detach(), p2_old[:, e_c]))
    # the real importance path: grad-stat importance of the FF group is |acc| row-summed
    acc = state.acc[id(g_ff.producing)]
    check("FF importance from stats == |acc|.sum(row)", torch.equal(g_ff.importance(acc), acc.abs().sum(1)))
    check("FF fallback importance == squared L2 of the fake-quantized rows (positive)",
          bool((g_ff.importance(None) > 0).all()) and g_ff.importance(None).shape == (N,))

    print("(d) state_dict keys")
    keys_before = list(model.state_dict().keys())
    keys_after = list(m.state_dict().keys())
    check(f"{len(keys_before)} keys identical before / after permutation, no extra keys",
          keys_before == keys_after and not any("perm" in k for k in keys_after))
    check("_perm_state is a plain attribute, not a submodule", "_perm_state" not in dict(m.named_modules()))
    # checkpoint round trip: the permuted model saved and loaded strictly into a fresh model gives the same output
    m_fresh = build(base)
    m_fresh.load_state_dict(copy.deepcopy(m.state_dict()), strict=True)
    diff_rt = float((forward_eval(m, raw_audio, raw_audio_len) - forward_eval(m_fresh, raw_audio, raw_audio_len)).abs().max())
    check(f"state_dict of the permuted model loads strictly into a fresh model, same eval output (diff {diff_rt:.1e})",
          diff_rt == 0.0)

    print("(e) optimizer state follows the permutation")
    m = copy.deepcopy(model)
    opt = torch.optim.RAdam(m.parameters(), lr=1e-3, decoupled_weight_decay=True, weight_decay=0.01, eps=1e-12)
    state = perm_mod.PermState(m, optimizer=opt)
    state.attach_hooks()
    m.train()
    for _ in range(2):
        opt.zero_grad()
        ctc_loss(m, raw_audio, raw_audio_len, labels, labels_len).backward()
        opt.step()
    opt.zero_grad()
    g_ff, g_conv = state.groups[0], state.groups[2]
    ea_old = opt.state[g_ff.lin_1.weight]["exp_avg"].clone()
    es_old = opt.state[g_ff.lin_2.weight]["exp_avg_sq"].clone()
    ea_dw_old = opt.state[g_conv.dconv.weight]["exp_avg"].clone()
    step_old = opt.state[g_ff.lin_1.weight]["step"].clone()
    t0 = time.time()
    stats = state.permute_all()
    dt = time.time() - t0
    p_ff, p_conv = g_ff.last_perm, g_conv.last_perm
    check("RAdam exp_avg (lin_1 rows), exp_avg_sq (lin_2 columns), dconv exp_avg permuted like the parameters",
          torch.equal(opt.state[g_ff.lin_1.weight]["exp_avg"], ea_old[p_ff])
          and torch.equal(opt.state[g_ff.lin_2.weight]["exp_avg_sq"], es_old[:, p_ff])
          and torch.equal(opt.state[g_conv.dconv.weight]["exp_avg"], ea_dw_old[p_conv])
          and torch.equal(opt.state[g_ff.lin_1.weight]["step"], step_old))
    check(f"permute_all used grad stats, tile change ff {stats['ff']:.2f} conv {stats['conv']:.2f} mhsa {stats['mhsa']:.2f}",
          stats["from_grad_stats"] == 1.0 and stats["ff"] > 0 and stats["mhsa"] == 0.0)
    print(f"      info: permute_all for {NUM_LAYERS} layers took {dt:.3f}s on CPU (~{dt * 12 / NUM_LAYERS:.2f}s for 12 layers)")
    # the model still trains after the permutation (hooks + optimizer intact)
    opt.zero_grad()
    loss_after = ctc_loss(m, raw_audio, raw_audio_len, labels, labels_len)
    loss_after.backward()
    opt.step()
    check(f"train step after permutation runs, loss {float(loss_after):.2f} finite", torch.isfinite(loss_after))
    check("importance was reset after the permutation and accumulates again", state.has_stats
          and float(state.acc[id(g_ff.producing)].abs().sum()) > 0)
    # importance sorted -> the top-128 grad-importance units sit in tile row 0 of lin_1
    imp_now = g_ff.importance(state.acc[id(g_ff.producing)])
    state.permute_all()
    top = torch.topk(imp_now, 128).indices
    check("after re-sorting, the 128 highest-importance lin_1 units are rows 0..127",
          set(g_ff.last_perm[:128].tolist()) == set(top.tolist()))

    print("(f) maybe_permute trigger logic")
    m = copy.deepcopy(model)
    m.train_config.perm_every_subepochs = 2
    m.train_config.perm_until_subepoch = 4
    opt = torch.optim.RAdam(m.parameters(), lr=1e-3)
    engine = _FakeEngine(m, optimizer=opt)
    log = []
    for epoch, steps in [(1, 2), (2, 2), (3, 1), (4, 2), (5, 1), (6, 1)]:
        init_train_step_run_ctx(device="cpu", engine=engine, epoch=epoch)
        for _ in range(steps):
            m.train()
            res = perm_mod.maybe_permute(m, get_run_ctx())
            log.append((epoch, res is not None))
            if epoch <= 4:  # one real step so that stats exist
                opt.zero_grad()
                ctc_loss(m, raw_audio, raw_audio_len, labels, labels_len).backward()
                opt.step()
                opt.zero_grad()
    perm_epochs = [e for e, did in log if did]
    check(f"permuted exactly at the first step of sub-epochs 2 and 4: {perm_epochs}", perm_epochs == [2, 4])
    st = m._perm_state
    check("optimizer picked up from run_ctx.engine._updater.optimizer", st.optimizer is opt)
    check("after perm_until_subepoch the hooks are detached and accumulators freed", st.hooks == [] and st.acc == {})
    check("num_perms == 2", st.num_perms == 2)
    m.train_config.perm_every_subepochs = 0
    init_train_step_run_ctx(device="cpu", engine=engine, epoch=2)
    check("perm_every_subepochs = 0 is a no-op", perm_mod.maybe_permute(m, get_run_ctx()) is None)
    print("all checks passed")


if __name__ == "__main__":
    main()

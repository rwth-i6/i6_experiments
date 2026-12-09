"""
CPU test of the fast_frontend training/eval modules with the exact net_args of experiments/ctc_bpe/fast_frontend.py
(rf4, rf6): a few train steps (train module, compile off on CPU), checkpoint save -> load into the eval module ->
identical logits (B=1, as the RASR decoder runs), output lengths 4x / 6x, varlen-vs-SDPA attention on CPU (varlen
replaced by a per-sequence reference).
  PYTHONPATH=/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 <this file>
"""

import copy
import io
import types

import torch

PKG = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024"
import importlib  # noqa: E402

ff = importlib.import_module(PKG + ".experiments.ctc_bpe.fast_frontend")
train_mod = importlib.import_module(PKG + ".pytorch_networks.ctc.compiled_1007.memristor_v17_fast_train_v1")
eval_mod = importlib.import_module(PKG + ".pytorch_networks.ctc.compiled_1007.memristor_v17_fast_eval_v1")
v17 = importlib.import_module(PKG + ".pytorch_networks.ctc.qat_0711.claude.memristor_v17_dynmic_prec")
v17.get_run_ctx = lambda: types.SimpleNamespace(epoch=20)  # SpecAugment on

_, train_args = ff.bpe_ls960_1016_fast_frontend(check_only=True)
ok = True
CALLS = []


def varlen_ref(q, k, v, cu_q, cu_k, max_q, max_k, **kw):
    """CPU stand-in for torch.nn.attention.varlen.varlen_attn: per-sequence unmasked SDPA on packed rows"""
    CALLS.append(1)
    out = torch.empty_like(q)
    for i in range(len(cu_q) - 1):
        a, b = int(cu_q[i]), int(cu_q[i + 1])
        out[a:b] = torch.nn.functional.scaled_dot_product_attention(
            q[a:b].transpose(0, 1), k[a:b].transpose(0, 1), v[a:b].transpose(0, 1)
        ).transpose(0, 1)
    return out


for key in ["rf4", "rf6", "rope4"]:
    from i6_core.util import instanciate_delayed

    net_args = instanciate_delayed(copy.deepcopy(train_args[key]["net_args"]))  # vocab size Variable -> 184
    assert train_args[key]["network_module"] == "ctc.compiled_1007.memristor_v17_fast_train_v1"
    fo = dict(net_args["fast_opts"], compile="none")  # no Inductor on this CPU test; the module is otherwise as trained
    mcd = net_args["model_config_dict"]
    torch.manual_seed(0)
    m = train_mod.Model(model_config_dict=copy.deepcopy(mcd), fast_opts=fo, epoch=1, step=0).train()
    opt = torch.optim.SGD(m.parameters(), lr=1e-4)
    lens = torch.tensor([64000, 41000, 23000])
    audio = torch.randn(3, int(lens.max()), 1) * 0.1
    for i, n in enumerate(lens):
        audio[i, n:] = 0
    labels = torch.randint(0, 184, (3, 20))
    llen = torch.tensor([20, 14, 8])
    losses = []
    for it in range(3):
        lps, flen = m(raw_audio=audio, raw_audio_len=lens)
        loss = torch.nn.functional.ctc_loss(
            lps[-1].permute(1, 0, 2), labels, flen, llen, blank=184, reduction="sum", zero_infinity=True
        ) / llen.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    feat = (lens - 400) // 160 + 1
    exp = feat
    if net_args["fast_opts"].get("frontend") == "rf":
        for s in net_args["fast_opts"]["rf_strides"]:
            exp = -(-exp // s)
    else:  # VGG: i6_models mask_pool as in v17 (ceil per sequence, floor of the padded length)
        from i6_models.parts.frontend.common import mask_pool as _mp
        msk = torch.arange(int(feat.max()))[None, :] < feat[:, None]
        for _ in range(2):
            msk = _mp(msk, kernel_size=2, stride=2, padding=0)
        exp = msk.sum(1)
    good = torch.equal(flen.long(), exp.long()) and all(l == l for l in losses)
    ratio = float(feat[0]) / float(flen[0])
    print(f"{'OK ' if good else 'BAD'} {key} train: strides {net_args['fast_opts'].get('rf_strides', 'vgg')}, enc lens {flen.tolist()} "
          f"(feature frames / enc frames {ratio:.2f}), losses {[round(x, 3) for x in losses]}")
    ok &= good

    # checkpoint round trip into the eval module, B=1 logits
    buf = io.BytesIO()
    torch.save({"model": m.state_dict()}, buf)
    buf.seek(0)
    e = eval_mod.Model(model_config_dict=copy.deepcopy(mcd), fast_opts=net_args["fast_opts"], epoch=500, step=0)
    missing, unexpected = e.load_state_dict(torch.load(buf)["model"], strict=True), None
    m.eval(), e.eval()
    with torch.no_grad():
        x1, l1 = audio[1:2, : int(lens[1])], lens[1:2]
        a, _ = m(raw_audio=x1, raw_audio_len=l1)
        b, _ = e(raw_audio=x1, raw_audio_len=l1)
    diff = (a[-1] - b[-1]).abs().max().item()
    good = diff == 0.0 and e.fast_opts["compile"] == "none"
    print(f"{'OK ' if good else 'BAD'} {key} eval module: strict load OK, B=1 logits max diff {diff:.1e}")
    ok &= good

    # attention: varlen (reference on CPU) vs masked SDPA on valid frames, one MHSA module in train mode, no dropout
    mhsa = m.conformer.module_list[0].module_list[1].mhsa.train()
    train_mod.varlen_attn = varlen_ref
    T, B = 40, 3
    x = torch.randn(B, T, mhsa.embed_dim)
    sl = torch.tensor([40, 27, 9])
    smask = torch.arange(T)[None] < sl[:, None]
    idx = torch.cat([i * T + torch.arange(int(n)) for i, n in enumerate(sl.tolist())])
    cu = torch.cat([torch.zeros(1, dtype=torch.int32), torch.cumsum(sl, 0).to(torch.int32)])
    with torch.no_grad():
        for mod in mhsa.modules():
            if isinstance(mod, torch.nn.Dropout) or type(mod).__name__ == "BroadcastDropout":
                mod.p = 0.0
        y_var = mhsa(x, smask, {"idx": idx, "cu": cu, "max_len": int(sl.max())})
        y_sdpa = mhsa(x, smask, None)
    d = ((y_var - y_sdpa).abs() * smask[..., None]).max().item()
    good = d < 1e-5 and len(CALLS) == 1
    CALLS.clear()
    print(f"{'OK ' if good else 'BAD'} {key} attention varlen(ref) vs SDPA fallback, valid frames: max diff {d:.1e}")
    ok &= good

print("RESULT", "OK" if ok else "FAIL")

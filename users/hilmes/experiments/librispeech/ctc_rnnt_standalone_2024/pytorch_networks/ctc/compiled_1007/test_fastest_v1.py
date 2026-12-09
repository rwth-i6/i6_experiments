"""
CPU sanity test of memristor_v17_fastest_v1 (tiny config, no compile): every CPU-capable variant builds, its forward +
backward is finite, the loss drops over a few SGD steps, CPU encoder lengths == model lengths, quantizer counts.
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 <this file> [--flex]
(--flex: also the FlexAttention path, needs torch >= 2.5, e.g. inside the torch-2.12 image)
"""

import argparse
import copy
import pickle
import sys
import types

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--flex", action="store_true")
ap.add_argument("--mcd", default="/work/asr4/hilmes/dev/graph_tests/mcd.pkl")
ap.add_argument("--rf-ref", default="/work/asr4/hilmes/dev/returnn_main_5f17c326",
                help="RETURNN main checkout for the RF ConformerConvSubsample reference ('' = skip)")
args = ap.parse_args()

PKG = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc"
import importlib  # noqa: E402

v17 = importlib.import_module(PKG + ".qat_0711.claude.memristor_v17_dynmic_prec")
fast = importlib.import_module(PKG + ".compiled_1007.memristor_v17_fastest_v1")
v17.get_run_ctx = lambda: types.SimpleNamespace(epoch=20)  # SpecAugment on

mcd = pickle.load(open(args.mcd, "rb"))
mcd.update(weight_bit_prec=8, num_layers=2, conformer_size=128, ff_dim=256, num_heads=4)
mcd["frontend_config"] = dict(mcd["frontend_config"], out_features=128)

VARIANTS = {
    "eager_relpos": dict(att="eager_relpos", compile="none"),
    "sdpa_relpos": dict(att="sdpa_relpos", compile="none"),
    "sdpa_relpos_6x": dict(att="sdpa_relpos", compile="none", subsample6=True),
    "rope_sdpa": dict(att="rope_sdpa", compile="none"),
    "rope_sdpa_p0_nosync": dict(att="rope_sdpa", compile="none", att_dropout=0.0, nosync=True),
    "rope_sdpa_6x_nosync": dict(att="rope_sdpa", compile="none", att_dropout=0.0, subsample6=True, nosync=True),
    "rf_frontend_4x": dict(att="rope_sdpa", compile="none", att_dropout=0.0, frontend="rf", rf_strides=(1, 2, 2)),
    "rf_frontend_6x_nosync": dict(att="rope_sdpa", compile="none", att_dropout=0.0, frontend="rf", rf_strides=(1, 3, 2),
                                  nosync=True),
    "vgg_cl_6x": dict(att="rope_sdpa", compile="none", att_dropout=0.0, frontend="vgg_cl", subsample6=True),
    "noquant_diag": dict(att="rope_sdpa", compile="none", att_dropout=0.0, noquant=True),
}
if args.flex:
    VARIANTS["rope_flex_6x_nosync"] = dict(att="rope_flex", compile="none", att_dropout=0.0, subsample6=True, nosync=True)

torch.manual_seed(0)
lens = torch.tensor([48000, 35000, 21000])
audio = torch.randn(3, int(lens.max()), 1) * 0.1
for i, n in enumerate(lens):
    audio[i, n:] = 0
labels = torch.randint(0, 184, (3, 20))
llen = torch.tensor([20, 14, 8])


def n_quant(m):
    return sum("Quantizer" in type(x).__name__ for x in m.modules())


ok = True
ref = v17.Model(model_config_dict=copy.deepcopy(mcd), epoch=20, step=0)
print(f"v17 reference: quantizer modules {n_quant(ref)}, params {sum(p.numel() for p in ref.parameters())}")
for name, opts in VARIANTS.items():
    torch.manual_seed(0)
    m = fast.FastModel(model_config_dict=copy.deepcopy(mcd), fast_opts=opts, epoch=20, step=0).train()
    opt = torch.optim.SGD(m.parameters(), lr=1e-3)
    losses = []
    for it in range(6):
        lps, flen = m(raw_audio=audio, raw_audio_len=lens)
        loss = torch.nn.functional.ctc_loss(
            lps[-1].permute(1, 0, 2), labels, flen, llen, blank=184, reduction="sum", zero_infinity=True
        ) / llen.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        grads_ok = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        opt.step()
        losses.append(float(loss))
    enc_cpu, t_enc = m.encoder_lengths_cpu(lens, audio.shape[1])
    good = all(map(lambda x: x == x and abs(x) < 1e9, losses)) and grads_ok and losses[-1] < losses[0]
    good &= lps[-1].shape[1] == t_enc and torch.equal(enc_cpu.long(), flen.cpu().long())
    if opts.get("frontend") == "rf":  # RF rule: every strided "same" conv gives ceil(L / s)
        exp = (lens - 400) // 160 + 1
        for st in opts["rf_strides"]:
            exp = -(-exp // st)
        good &= torch.equal(enc_cpu.long(), exp.long())
        fe_names = [n for n, _ in m.named_parameters() if n.startswith("conformer.frontend.")]
        # v17 mem_init_hook only accepts non-memristor linear/conv weights whose name contains frontend/final
        bad = [n for n, _ in m.named_parameters() if "weight" in n and any(x in n for x in ["linear", "conv"])
               and not any(x in n for x in ["frontend", "final", "module_list"])]
        good &= len(fe_names) == 8 and not bad
        print(f"    frontend params {fe_names}, unexcluded {bad}")
    ok &= good
    print(
        f"{'OK ' if good else 'BAD'} {name}: T_enc {t_enc}, enc lens {enc_cpu.tolist()}, quantizers {n_quant(m)},"
        f" params {sum(p.numel() for p in m.parameters())}, loss {losses[0]:.3f} -> {losses[-1]:.3f}"
    )


def rf_reference_check():
    """RfConvSubsampleFrontend vs RETURNN's own ConformerConvSubsample (Zeyer default), same weights, fp32 CPU"""
    sys.path = [p for p in sys.path if "MiniReturnn" not in p]
    for k in [k for k in sys.modules if k == "returnn" or k.startswith("returnn.")]:
        del sys.modules[k]
    sys.path.insert(0, args.rf_ref)
    import returnn.frontend as rf
    from returnn.config import Config, set_global_config
    from returnn.tensor import Dim, Tensor
    from returnn.util.basic import BehaviorVersion
    from returnn.frontend.encoder.conformer import ConformerConvSubsample

    set_global_config(Config({"behavior_version": 29}))
    BehaviorVersion.set(29)
    rf.select_backend_torch()
    res = True
    for strides in [(1, 2, 2), (1, 3, 2)]:
        torch.manual_seed(0)
        ours = fast.RfConvSubsampleFrontend(80, 64, strides).eval()
        in_dim = Dim(80, name="in")
        ref = ConformerConvSubsample(
            in_dim, out_dims=[Dim(32, name="c1"), Dim(64, name="c2"), Dim(64, name="c3")],
            filter_sizes=[(3, 3)] * 3, strides=[(s, 1) for s in strides], pool_sizes=[(1, 2)],
        )
        for conv, rconv in zip(ours.convs, ref.conv_layers):
            assert tuple(rconv.filter.raw_tensor.shape) == tuple(conv.weight.shape), rconv.filter.dims
            rconv.filter.raw_tensor = conv.weight.detach().clone()
            rconv.bias.raw_tensor = conv.bias.detach().clone()
        lens = torch.tensor([97, 64, 31, 50], dtype=torch.int32)
        x = torch.randn(4, 97, 80)
        time = Dim(Tensor("time_len", dims=[Dim(4, name="b")], dtype="int32", raw_tensor=lens), name="time")
        bdim = time.dyn_size_ext.dims[0]
        src = Tensor("x", dims=[bdim, time, in_dim], dtype="float32", raw_tensor=x)
        out, out_time = ref(src, in_spatial_dim=time)
        y_ref = out.copy_compatible_to_dims_raw([bdim, out_time, ref.out_dim])  # [B,T',F'*C]
        ref_order = [d.name for d in out.dims]
        mask = torch.arange(97)[None] < lens[:, None]
        conv_out = x[:, None]
        m_ = mask
        for i, (conv, s) in enumerate(zip(ours.convs, strides)):  # ours up to the merge (no final linear)
            conv_out = conv_out * m_[:, None, :, None]
            tl, tr = fast._same_pad(conv_out.shape[2], 3, s)
            conv_out = torch.relu(conv(torch.nn.functional.pad(conv_out, (1, 1, tl, tr))))
            m_ = m_[:, ::s]
            if i == 0:
                conv_out = torch.nn.functional.max_pool2d(conv_out, (1, 2), (1, 2))
        b, c, t, f = conv_out.shape
        y = conv_out.permute(0, 2, 3, 1).reshape(b, t, f * c)
        ref_lens = out_time.dyn_size_ext.raw_tensor.long()
        _, our_mask = ours(x, mask)
        valid = (torch.arange(t)[None] < ref_lens[:, None])[..., None]
        diff = ((y - y_ref).abs() * valid).max().item()
        good = y.shape == y_ref.shape and torch.equal(ref_lens, our_mask.sum(1).long()) and diff < 1e-5
        res &= good
        print(f"{'OK ' if good else 'BAD'} rf reference {strides}: out {tuple(y.shape)} vs {tuple(y_ref.shape)}, "
              f"lens {our_mask.sum(1).tolist()} vs {ref_lens.tolist()}, max diff (valid frames) {diff:.2e}, dims {ref_order}")
    return res


if args.rf_ref:
    ok &= rf_reference_check()
print("RESULT", "OK" if ok else "FAIL")

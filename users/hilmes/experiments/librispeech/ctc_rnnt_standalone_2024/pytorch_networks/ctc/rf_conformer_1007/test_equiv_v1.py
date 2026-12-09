"""
Equivalence tests: RF fp_v1.Model vs the native model run per sequence (B=1), weights copied via convert_v1.
Dropout/SpecAugment off (train_flag False, epoch 1). Uses mainline RETURNN; the native file's MiniReturnn import
(returnn.torch.context) is stubbed via sys.modules.

  cd /u/hilmes/experiments/asr_2023
  CPU: python3 <this file> [--small] [--fp64] [--tests init,roundtrip,specaug,padded,packed,specaug_model,mhsa,pe_sensitivity]
  GPU (torch-2.12 image): ... --device cuda --amp --tests mhsa,padded,packed,specaug_model,graph
  (--amp: in fp32 the packed Triton kernel needs more shared memory than a 3090 has)
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import tempfile
import time
import types

_THIS = os.path.abspath(__file__)
_RECIPE = _THIS.split("/recipe/")[0] + "/recipe"
_ROOT = os.path.dirname(_RECIPE)
RETURNN_MAIN = os.environ.get("RETURNN_MAIN", "/work/asr4/hilmes/dev/returnn_main_5f17c326")
sys.path = [p for p in sys.path if "MiniReturnn" not in p]
sys.path[:0] = [RETURNN_MAIN, _RECIPE, _ROOT + "/i6_models_full"]

import numpy as np
import torch

PKG = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc"

# = batch_study.py _make_fp_model_config(512) (pickled at /work/asr4/hilmes/dev/graph_tests/mcd_fp.pkl)
MODEL_CONFIG_DICT = {
    "att_weights_dropout": 0.1,
    "aux_ctc_loss_layers": None,
    "aux_ctc_loss_scales": None,
    "conformer_size": 512,
    "conv_dropout": 0.1,
    "conv_kernel_size": 31,
    "dropout_broadcast_axes": None,
    "feature_extraction_config": {
        "center": False,
        "f_max": 7600,
        "f_min": 60,
        "hop_size": 0.01,
        "min_amp": 1e-10,
        "n_fft": 400,
        "num_filters": 80,
        "sample_rate": 16000,
        "win_size": 0.025,
    },
    "ff_dim": 2048,
    "ff_dropout": 0.1,
    "final_dropout": 0.1,
    "frontend_config": {
        "activation": None,
        "activation_str": "ReLU",
        "conv1_channels": 32,
        "conv2_channels": 64,
        "conv3_channels": 64,
        "conv4_channels": 32,
        "conv_kernel_size": (3, 3),
        "conv_padding": None,
        "in_features": 80,
        "out_features": 512,
        "pool1_kernel_size": (2, 1),
        "pool1_padding": None,
        "pool1_stride": (2, 1),
        "pool2_kernel_size": (2, 1),
        "pool2_padding": None,
        "pool2_stride": (2, 1),
    },
    "label_target_size": 184,
    "mhsa_dropout": 0.1,
    "mhsa_with_bias": True,
    "module_list": ["ff", "conv", "mhsa", "ff"],
    "module_scales": [0.5, 1.0, 1.0, 0.5],
    "num_heads": 8,
    "num_layers": 12,
    "pos_emb_config": {
        "learnable_pos_emb": False,
        "pos_emb_dropout": 0.0,
        "rel_pos_clip": 16,
        "separate_pos_emb_per_head": True,
        "with_linear_pos": True,
        "with_pos_bias": True,
    },
    "specauc_start_epoch": 11,
    "specaug_config": {"max_dim_feat": 16, "max_dim_time": 20, "num_repeat_feat": 5, "repeat_per_n_frames": 25},
}


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- setup


def setup_returnn(extra_config=None):
    from returnn.config import Config, set_global_config
    from returnn.util.basic import BehaviorVersion
    import returnn.frontend as rf

    set_global_config(
        Config(
            {
                "behavior_version": 29,
                "rf_dropout_broadcast": False,
                "rf_att_dropout_broadcast": False,
                **(extra_config or {}),
            }
        )
    )
    BehaviorVersion.set(29)
    rf.select_backend_torch()


def import_native():
    """native model module; its `from returnn.torch.context import get_run_ctx` (MiniReturnn) is stubbed"""
    import importlib

    ctx = types.SimpleNamespace(epoch=1)
    stub = types.ModuleType("returnn.torch.context")
    stub.get_run_ctx = lambda: ctx
    sys.modules["returnn.torch.context"] = stub
    return importlib.import_module(f"{PKG}.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1")


def import_rf():
    import importlib

    fp = importlib.import_module(f"{PKG}.rf_conformer_1007.fp_v1")
    conv = importlib.import_module(f"{PKG}.rf_conformer_1007.convert_v1")
    return fp, conv


def make_config(small: bool, zero_dropout: bool = False):
    d = copy.deepcopy(MODEL_CONFIG_DICT)
    if small:
        d["num_layers"] = 2
    if zero_dropout:
        for k in ("att_weights_dropout", "conv_dropout", "ff_dropout", "mhsa_dropout", "final_dropout"):
            d[k] = 0.0
    return d


def make_data(small: bool, seed: int = 0):
    """variable-length synthetic audio (2-17 s, 4-8 seqs) + random labels; incl. odd lengths for floor pooling"""
    rng = np.random.default_rng(seed)
    if small:
        n = 4
        secs = rng.uniform(1.0, 4.0, size=n)
    else:
        n = int(rng.integers(4, 9))
        secs = rng.uniform(2.0, 17.0, size=n)
        secs[0], secs[1] = 2.0, 17.0
    lens = (secs * 16000).astype(np.int64) + rng.integers(0, 160, size=n)
    t = np.arange(int(lens.max())) / 16000.0
    audio = np.zeros((n, int(lens.max())), dtype=np.float32)
    for i, L in enumerate(lens):
        f0 = rng.uniform(100, 300)
        sig = 0.3 * np.sin(2 * np.pi * f0 * t[:L]) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t[:L]))
        audio[i, :L] = (sig + 0.05 * rng.standard_normal(L)).astype(np.float32)
    enc_lens = ((lens - 400) // 160 + 1) // 2 // 2
    lab_lens = np.maximum(1, (enc_lens // 4) - rng.integers(0, 3, size=n))
    labels = np.zeros((n, int(lab_lens.max())), dtype=np.int64)
    for i, L in enumerate(lab_lens):
        labels[i, :L] = rng.integers(0, 184, size=L)
    return (
        torch.tensor(audio),
        torch.tensor(lens, dtype=torch.int32),
        torch.tensor(labels, dtype=torch.int32),
        torch.tensor(lab_lens, dtype=torch.int32),
    )


def _autocast(device, amp):
    import contextlib

    return torch.autocast(device_type=device, dtype=torch.bfloat16) if amp else contextlib.nullcontext()


def build_models(native_mod, fp, conv, cfg, device, seed=0, dtype="float32"):
    """native (torch init, seed) + RF model with the converted weights; dtype float32 or float64"""
    from returnn.torch.frontend.bridge import rf_module_to_pt_module
    import returnn.frontend as rf

    torch.manual_seed(seed)
    native = native_mod.Model(model_config_dict=copy.deepcopy(cfg)).to(device)
    native.eval()
    with rf.set_default_device_ctx(device), rf.set_default_float_dtype_ctx(dtype):
        rf_model = fp.Model(copy.deepcopy(cfg))
    pt = rf_module_to_pt_module(rf_model).to(device)
    pt.load_state_dict(conv.native_to_rf_state_dict(native.state_dict()), strict=True)
    if dtype == "float64":
        native = native.double()
    return native, rf_model, pt


# ---------------------------------------------------------------- native reference (per seq, B=1)


def native_reference(native, data, device, amp=False):
    """per-seq log-probs + loss sum/num_labels + grads (native layout), exactly the native train_step math"""
    audio, lens, labels, lab_lens = data
    dtype = next(native.parameters()).dtype
    prev_default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)  # native builds its PE table in the default dtype
    native.zero_grad(set_to_none=True)
    total_labels = int(lab_lens.sum())
    lps, losses = [], []
    try:
        for i in range(len(lens)):
            L = int(lens[i])
            with _autocast(device, amp):
                lp_list, out_len = native(
                    raw_audio=audio[i : i + 1, :L, None].to(device, dtype), raw_audio_len=lens[i : i + 1]
                )
                lp = lp_list[0]
                loss = torch.nn.functional.ctc_loss(
                    lp.permute(1, 0, 2),
                    labels[i : i + 1, : int(lab_lens[i])].to(device).long(),
                    input_lengths=out_len,
                    target_lengths=lab_lens[i : i + 1].to(device),
                    blank=184,
                    reduction="sum",
                    zero_infinity=True,
                )
            (loss / total_labels).backward()
            lps.append(lp[0].detach().float().cpu() if dtype != torch.float64 else lp[0].detach().cpu())
            losses.append(float(loss.detach()))
    finally:
        torch.set_default_dtype(prev_default)
    grads = {k: p.grad.detach().clone().cpu() for k, p in native.named_parameters() if p.grad is not None}
    return lps, sum(losses) / total_labels, grads


# ---------------------------------------------------------------- RF runs


def make_template(dtype="float32"):
    from returnn.tensor import Dim, TensorDict
    from returnn.torch.data.extern_data import extern_data_template_from_config_opts

    batch_dim = Dim(None, name="batch", kind=Dim.Types.Batch)
    time_dim = Dim(None, name="time", kind=Dim.Types.Spatial)
    audio_dim = Dim(1, name="audio", kind=Dim.Types.Feature)
    lab_time = Dim(None, name="labels_time", kind=Dim.Types.Spatial)
    vocab = Dim(184, name="vocab", kind=Dim.Types.Feature)
    template: TensorDict = extern_data_template_from_config_opts(
        {
            "raw_audio": {"dim_tags": [batch_dim, time_dim, audio_dim], "dtype": dtype},
            "labels": {"dim_tags": [batch_dim, lab_time], "sparse_dim": vocab, "dtype": "int32"},
        }
    )
    return template


def to_raw_dict(data, packed_opts=None, dtype="float32"):
    audio, lens, labels, lab_lens = data
    audio = audio.to(getattr(torch, dtype))
    n = len(lens)
    d = {
        "labels": labels.contiguous(),
        "labels:seq_len": lab_lens.clone(),
        "raw_audio:seq_len": lens.clone(),
        "seq_tag": np.array([f"seq-{i}" for i in range(n)]),
    }
    if packed_opts is not None:
        d["raw_audio"] = torch.cat([audio[i, : int(lens[i]), None] for i in range(n)], 0).contiguous()
        d["raw_audio:packed"] = dict(packed_opts)
    else:
        d["raw_audio"] = audio[:, :, None].contiguous()
    return d


def rf_run(fp, rf_model, pt, data, device, packed_opts=None, train_flag=False, epoch=1, amp=False):
    """RF train_step (loss + grads) and a separate no-grad forward for the log-probs"""
    import returnn.frontend as rf
    from returnn.torch.data.extern_data import raw_dict_to_extern_data
    from returnn.frontend import _packed_backend as packed

    dtype = str(next(pt.parameters()).dtype).split(".")[-1]
    raw = to_raw_dict(data, packed_opts, dtype=dtype)
    pt.zero_grad(set_to_none=True)
    extern_data = raw_dict_to_extern_data(raw, extern_data_template=make_template(dtype), device=device)
    rf.init_train_step_run_ctx(train_flag=train_flag, step=0, epoch=epoch)
    with rf.set_default_device_ctx(device), rf.set_default_float_dtype_ctx(dtype), _autocast(device, amp):
        fp.train_step(model=rf_model, extern_data=extern_data)
        total = rf.get_run_ctx().total_loss()
    total.raw_tensor.backward()
    loss = float(total.raw_tensor.detach())
    grads = {k: p.grad.detach().clone().cpu() for k, p in pt.named_parameters() if p.grad is not None}

    extern_data = raw_dict_to_extern_data(raw, extern_data_template=make_template(dtype), device=device)
    rf.init_train_step_run_ctx(train_flag=train_flag, step=0, epoch=1)
    with torch.no_grad(), rf.set_default_device_ctx(device), rf.set_default_float_dtype_ctx(dtype), _autocast(
        device, amp
    ):
        audio = extern_data["raw_audio"]
        lp_list, enc_dim = rf_model(audio, in_spatial_dim=audio.get_time_dim_tag())
        lp = lp_list[0]
        if packed.is_packed(lp):
            lp = packed.unpack(lp)
        batch_dim = audio.dims[0]
        lp_raw = lp.copy_transpose([batch_dim, enc_dim, rf_model.wb_target_dim]).raw_tensor.cpu()
        enc_lens = enc_dim.get_size_tensor().raw_tensor.cpu()
    if dtype != "float64":
        lp_raw = lp_raw.float()
    lps = [lp_raw[i, : int(enc_lens[i])] for i in range(lp_raw.shape[0])]
    log(f"    attention paths {dict(packed.attention_path_counts)}, fallbacks {sorted(packed._warned_fallback_ops)}")
    packed.attention_path_counts.clear()
    return lps, loss, grads


def errors(conv, ref, got, got_is_rf=True):
    """max-rel log-probs error, loss rel error, per-param grad rel-norm errors (native keys)"""
    ref_lps, ref_loss, ref_grads = ref
    lps, loss, grads = got
    assert len(lps) == len(ref_lps)
    lp_err = 0.0
    for i, (a, b) in enumerate(zip(lps, ref_lps)):
        if a.shape != b.shape:
            log(f"    seq {i}: shape mismatch {tuple(a.shape)} vs ref {tuple(b.shape)}")
            lp_err = float("inf")
            continue
        lp_err = max(lp_err, float((a.double() - b.double()).abs().max() / b.double().abs().max()))
    g_err = {}
    for k, g in grads.items():
        k_nat, g = (conv.rf_key_to_native(k), conv.rf_tensor_to_native(k, g)) if got_is_rf else (k, g)
        if k_nat not in ref_grads:
            g_err[k_nat] = float("inf")
            continue
        g_ref = ref_grads[k_nat].double()
        g_err[k_nat] = float((g.double() - g_ref).norm() / max(float(g_ref.norm()), 1e-30))
    for k in set(ref_grads) - set(g_err):
        g_err[k] = float("inf")
    return lp_err, abs(loss - ref_loss) / abs(ref_loss), g_err


def report(name, errs, tol_logits, tol_loss, tol_grad, floor=None):
    """tol_grad may be relaxed per param to 2x the fp32 floor (native fp32 vs native fp64), if given"""
    lp_err, loss_err, g_err = errs
    bad = []
    for k, e in g_err.items():
        lim = max(tol_grad, 2.0 * floor[k]) if floor is not None else tol_grad
        if not e <= lim:
            bad.append(k)
    worst = max(g_err, key=g_err.get)
    ok = lp_err <= tol_logits and loss_err <= tol_loss and not bad
    extra = f", floor there {floor[worst]:.2e}" if floor is not None else ""
    log(
        f"  [{name}] {'OK' if ok else 'FAIL'}: log-probs max rel {lp_err:.2e} (tol {tol_logits:g}),"
        f" loss rel {loss_err:.2e} (tol {tol_loss:g}), grads worst rel-norm {g_err[worst]:.2e} @ {worst}{extra}"
        f" (tol {tol_grad:g}{' or 2x floor' if floor is not None else ''}), {len(g_err)} params"
        + (f", over tol: {bad[:4]}" if bad else "")
    )
    return ok


def compare(name, conv, ref, got, tol_logits=1e-5, tol_grad=1e-4, tol_loss=1e-4, floor=None):
    return report(name, errors(conv, ref, got), tol_logits, tol_loss, tol_grad, floor=floor)


# ---------------------------------------------------------------- tests


def test_init(native_mod, fp, conv, cfg, device):
    """RF init distributions = torch defaults (same bounds; LN ones/zeros)"""
    from returnn.torch.frontend.bridge import rf_module_to_pt_module
    import returnn.frontend as rf

    torch.manual_seed(1)
    native = native_mod.Model(model_config_dict=copy.deepcopy(cfg))
    rf.set_random_seed(1)
    with rf.set_default_device_ctx("cpu"):
        pt = rf_module_to_pt_module(fp.Model(copy.deepcopy(cfg)))
    nat = conv.native_to_rf_state_dict(native.state_dict())
    rf_sd = pt.state_dict()
    assert set(nat) == set(rf_sd), (set(nat) ^ set(rf_sd))
    ok = True
    for k, v in rf_sd.items():
        a, b = v.double(), nat[k].double()
        if a.shape != b.shape:
            log(f"  [init] shape {k}: {tuple(a.shape)} vs {tuple(b.shape)}")
            ok = False
        elif b.numel() >= 256 and b.std() > 0:
            r = float(a.std() / b.std())
            bound_ok = float(a.abs().max()) <= float(b.abs().max()) * 1.05 + 1e-6
            if not (0.9 < r < 1.1 and bound_ok):
                log(f"  [init] {k}: std ratio {r:.3f}, max {float(a.abs().max()):.4f} vs {float(b.abs().max()):.4f}")
                ok = False
        elif b.std() == 0 and not torch.equal(a, b):
            log(f"  [init] {k}: constant init differs")
            ok = False
    log(f"  [init] {'OK' if ok else 'FAIL'}: {len(rf_sd)} params, shapes + init std/bounds match torch defaults")
    return ok


def test_roundtrip(native_mod, fp, conv, cfg, device, data):
    """native -> RF -> native exact (incl. mel/window buffers); loads strict; checkpoint files; same logits"""
    import librosa

    torch.manual_seed(2)
    native = native_mod.Model(model_config_dict=copy.deepcopy(cfg)).eval()
    sd = native.state_dict()
    ok = True
    mel_lib = librosa.filters.mel(sr=16000, n_fft=400, n_mels=80, fmin=60, fmax=7600)
    ok &= np.array_equal(conv.librosa_slaney_mel_np(sr=16000, n_fft=400, n_mels=80, fmin=60, fmax=7600), mel_lib)
    back = conv.rf_to_native_state_dict(conv.native_to_rf_state_dict(sd), cfg)
    if set(back) != set(sd):
        log(f"  [roundtrip] key mismatch {set(back) ^ set(sd)}")
        ok = False
    bad = [k for k in sd if k in back and not (torch.equal(back[k], sd[k]) and back[k].dtype == sd[k].dtype)]
    if bad:
        log(f"  [roundtrip] differing tensors: {bad[:5]}")
        ok = False
    with tempfile.TemporaryDirectory() as tmp:
        p_nat, p_rf, p_back = (os.path.join(tmp, n) for n in ("nat.pt", "rf.pt", "back.pt"))
        torch.save({"model": sd, "epoch": 7, "step": 123}, p_nat)
        conv.convert_checkpoint_native_to_rf(p_nat, p_rf)
        conv.convert_checkpoint_rf_to_native(p_rf, p_back, cfg)
        ck = torch.load(p_back, weights_only=False)
        ok &= ck["epoch"] == 7 and ck["step"] == 123
        ok &= set(ck["model"]) == set(sd) and all(torch.equal(ck["model"][k], sd[k]) for k in sd)
        fresh = native_mod.Model(model_config_dict=copy.deepcopy(cfg)).eval()
        missing, unexpected = fresh.load_state_dict(ck["model"], strict=True)
        audio, lens, _, _ = data
        L = int(lens[0])
        with torch.no_grad():
            a = native(raw_audio=audio[:1, :L, None], raw_audio_len=lens[:1])[0][0]
            b = fresh(raw_audio=audio[:1, :L, None], raw_audio_len=lens[:1])[0][0]
        ok &= torch.equal(a, b)
    log(f"  [roundtrip] {'OK' if ok else 'FAIL'}: mel == librosa, native->RF->native exact, ckpt files, strict load, same logits")
    return ok


def test_vs_native(native_mod, fp, conv, cfg, device, data, variants, fp64=False, amp=False):
    """
    fp32: RF vs native fp32 (tol 1e-5 / 1e-4 / 1e-4).
    fp64: native fp64 is the exact reference; native fp32 vs it gives the fp32 noise floor per param;
      RF fp64 vs it must be ~exact (1e-9); RF fp32 grads may then exceed 1e-4 by up to 2x the floor.
    amp (GPU): bf16 autocast; RF bf16 error vs native fp32 must be <= 3x native bf16's own error.
    """
    native, rf_model, pt = build_models(native_mod, fp, conv, cfg, device)
    t0 = time.time()
    ref = native_reference(native, data, device)
    log(f"  native fp32 per-seq reference: {time.time() - t0:.1f} s, loss {ref[1]:.6f}")
    ok = True
    floor = None
    if fp64:
        native64, rf64, pt64 = build_models(native_mod, fp, conv, cfg, device, dtype="float64")
        ref64 = native_reference(native64, data, device)
        floor_errs = errors(conv, ref64, ref, got_is_rf=False)
        floor = floor_errs[2]
        wk = max(floor, key=floor.get)
        log(
            f"  fp32 floor (native fp32 vs native fp64): log-probs {floor_errs[0]:.2e}, loss {floor_errs[1]:.2e},"
            f" grads worst {floor[wk]:.2e} @ {wk}"
        )
        for name, packed_opts in variants:
            got64 = rf_run(fp, rf64, pt64, data, device, packed_opts=packed_opts)
            if packed_opts is None:
                ok &= compare(f"{name} fp64 vs native fp64", conv, ref64, got64, tol_logits=1e-9, tol_loss=1e-9, tol_grad=1e-9)
            else:  # the packed CTC op is float32-only: loss/grads at fp32 precision
                ok &= compare(
                    f"{name} fp64 vs native fp64", conv, ref64, got64, tol_logits=1e-9, tol_loss=1e-6, floor=floor
                )
    if amp:
        ref16 = native_reference(native, data, device, amp=True)
        fl_lp, fl_loss, fl_g = errors(conv, ref, ref16, got_is_rf=False)
        log(f"  bf16 floor (native bf16 vs native fp32): log-probs {fl_lp:.2e}, loss {fl_loss:.2e}, grads worst {max(fl_g.values()):.2e}")
    for name, packed_opts in variants:
        t0 = time.time()
        got = rf_run(fp, rf_model, pt, data, device, packed_opts=packed_opts, amp=amp)
        log(f"  {name}: {time.time() - t0:.1f} s")
        if amp:
            lp_e, loss_e, g_e = errors(conv, ref, got)
            g_ok = all(g_e[k] <= 3 * fl_g[k] + 1e-6 for k in g_e)
            k_w = max(g_e, key=lambda k: g_e[k] / max(fl_g[k], 1e-12))
            good = lp_e <= 3 * fl_lp and loss_e <= 3 * fl_loss + 1e-6 and g_ok
            log(
                f"  [{name} bf16] {'OK' if good else 'FAIL'}: vs native fp32: log-probs {lp_e:.2e} (3x floor"
                f" {3 * fl_lp:.2e}), loss {loss_e:.2e} (3x floor {3 * fl_loss:.2e}), worst grad ratio to floor"
                f" {g_e[k_w] / max(fl_g[k_w], 1e-12):.2f} @ {k_w}"
            )
            ok &= good
        else:
            ok &= compare(name, conv, ref, got, floor=floor)
    return ok


def test_specaug(device, n_trials: int = 20):
    """RF SpecAugment (TODO port): runs padded; per seq mask counts/widths within the native ranges"""
    import returnn.frontend as rf
    from returnn.tensor import Dim, Tensor

    import importlib

    common = importlib.import_module(f"{PKG}.rf_conformer_1007.common_v1")
    lens = torch.tensor([60, 230, 517, 1001], dtype=torch.int32)
    batch_dim = Dim(len(lens), name="B")
    time_dim = Dim(Tensor("T", [batch_dim], "int32", raw_tensor=lens), name="T")
    feat_dim = Dim(80, name="F")
    ok = True
    rf.init_train_step_run_ctx(train_flag=True, step=0, epoch=20)
    for trial in range(n_trials):
        x = rf.convert_to_tensor(torch.ones(len(lens), int(lens.max()), 80, device=device), dims=[batch_dim, time_dim, feat_dim])
        y = common.specaugment_v1_by_length_per_seq(
            x,
            spatial_dim=time_dim,
            feature_dim=feat_dim,
            time_min_num_masks=2,
            time_max_mask_per_n_frames=25,
            time_mask_max_size=20,
            freq_min_num_masks=2,
            freq_max_num_masks=5,
            freq_mask_max_size=16,
        )
        y = y.copy_transpose([batch_dim, time_dim, feat_dim]).raw_tensor.cpu()
        for b, L in enumerate(lens.tolist()):
            yb = y[b]
            beyond_ok = not bool((yb[L:] == 0).all(dim=1).any())  # no time mask beyond the seq
            t_masked = (yb[:L] == 0).all(dim=1)
            f_masked = (yb[:L] == 0).all(dim=0)
            n_t, n_f = int(t_masked.sum()), int(f_masked.sum())
            good = beyond_ok and 1 <= n_t <= 20 * max(L // 25, 2) and 1 <= n_f <= 16 * 5
            if not good and trial < 2:
                log(f"    seq {b} len {L}: beyond-ok {beyond_ok}, time-masked {n_t}, freq-masked {n_f}")
            ok &= good
    log(f"  [specaug] {'OK' if ok else 'FAIL'}: {n_trials} trials, time masks only inside seqs, counts within native ranges")
    return ok


def test_specaug_model(native_mod, fp, conv, cfg, device, data, amp=False):
    """whole train step with SpecAugment on (epoch 20, train flag), padded and packed: finite loss + grads"""
    native, rf_model, pt = build_models(native_mod, fp, conv, cfg, device)
    ok = True
    for name, packed_opts in (("padded", None), ("packed-g0", {"gap": 0, "align": 640})):
        _, loss, grads = rf_run(
            fp, rf_model, pt, data, device, packed_opts=packed_opts, train_flag=True, epoch=20, amp=amp
        )
        good = np.isfinite(loss) and all(bool(torch.isfinite(g).all()) for g in grads.values())
        log(f"  [specaug_model] {name}: loss {loss:.4f}, grads finite {good}")
        ok &= good
    return ok


def test_pe_sensitivity(native_mod, fp, conv, cfg, device, data):
    """sanity of the test itself: RF's own PE (ascending, concatenated sin/cos) must visibly break equivalence"""
    import importlib
    import returnn.frontend as rf

    common = importlib.import_module(f"{PKG}.rf_conformer_1007.common_v1")
    native, rf_model, pt = build_models(native_mod, fp, conv, cfg, device)
    ref = native_reference(native, data, device)
    orig = common.native_rel_pos_encoding

    def rf_pe(*, axis, feat_dim, device=None):
        return rf.relative_positional_encoding(
            query_spatial_dim=axis, key_value_spatial_dim=axis, feat_dim=feat_dim, device=device
        )

    common.native_rel_pos_encoding = rf_pe
    try:
        lp_err = errors(conv, ref, rf_run(fp, rf_model, pt, data, device))[0]
    finally:
        common.native_rel_pos_encoding = orig
    ok = lp_err > 1e-3
    log(f"  [pe_sensitivity] {'OK' if ok else 'FAIL'}: with RF's own PE the log-probs differ by {lp_err:.2e} (> 1e-3)")
    return ok


def test_mhsa(conv, device, amp=False, lens=(5, 37, 64, 120), pe_gain=8.0):
    """
    MHSA module alone vs native ConformerMHSARelPosV1 per seq, padded + packed (GPU: Triton kernel), fwd + grads.
    linear_pos / pos_bias_v are amplified so the position term dominates; RF's own PE must fail clearly.
    With amp: errors must stay <= 3x native bf16's own error, RF's own PE must exceed 10x.
    """
    import importlib
    import returnn.frontend as rf
    from returnn.tensor import Dim, Tensor
    from returnn.torch.frontend.bridge import rf_module_to_pt_module
    from returnn.frontend import _packed_backend as packed
    from i6_models.parts.conformer.mhsa_rel_pos import ConformerMHSARelPosV1, ConformerMHSARelPosV1Config

    common = importlib.import_module(f"{PKG}.rf_conformer_1007.common_v1")
    torch.manual_seed(3)
    ncfg = ConformerMHSARelPosV1Config(
        input_dim=512, num_att_heads=8, with_bias=True, att_weights_dropout=0.0, learnable_pos_emb=False,
        rel_pos_clip=16, with_linear_pos=True, with_pos_bias=True, separate_pos_emb_per_head=True,
        pos_emb_dropout=0.0, dropout=0.0, dropout_broadcast_axes=None,
    )
    native = ConformerMHSARelPosV1(ncfg).to(device).eval()
    with torch.no_grad():
        native.linear_pos.weight.mul_(pe_gain)
        native.pos_bias_v.mul_(pe_gain)
    model_dim = Dim(512, name="model")
    with rf.set_default_device_ctx(device):
        rf_mod = common.ConformerMHSARelPosModuleV1(model_dim, num_heads=8, with_bias=True, att_dropout=0.0, dropout=0.0)
    pt = rf_module_to_pt_module(rf_mod).to(device)
    pt.load_state_dict(conv.native_to_rf_state_dict(native.state_dict()), strict=True)
    xs = [torch.randn(L, 512, device=device) for L in lens]
    ws = [torch.randn(L, 512, device=device) for L in lens]

    def run_native(use_amp):
        native.zero_grad(set_to_none=True)
        outs = []
        for x, w in zip(xs, ws):
            with _autocast(device, use_amp):
                y = native(x[None], torch.ones(1, x.shape[0], dtype=torch.bool, device=device))[0]
            (y.float() * w).sum().backward()
            outs.append(y.detach().float().cpu())
        return outs, {k: p.grad.detach().float().cpu() for k, p in native.named_parameters()}

    def run_rf(packed_mode):
        pt.zero_grad(set_to_none=True)
        batch_dim = Dim(len(lens), name="B")
        lens_t = torch.tensor(lens, dtype=torch.int32)
        time_dim = Dim(Tensor("T", [batch_dim], "int32", raw_tensor=lens_t), name="T")
        if packed_mode:
            tot = Dim(Tensor("tot", [], "int32", raw_tensor=torch.tensor(sum(lens), dtype=torch.int32)), name="tot")
            inner = rf.convert_to_tensor(torch.cat(xs, 0), dims=[tot, model_dim], feature_dim=model_dim)
            x = rf.pack_import(inner, batch_dim=batch_dim, spatial_dim=time_dim, packed_dim=tot, feature_dim=model_dim)
        else:
            raw = torch.zeros(len(lens), max(lens), 512, device=device)
            for i, x_ in enumerate(xs):
                raw[i, : lens[i]] = x_
            x = rf.convert_to_tensor(raw, dims=[batch_dim, time_dim, model_dim], feature_dim=model_dim)
        rf.init_train_step_run_ctx(train_flag=False, step=0, epoch=1)
        with rf.set_default_device_ctx(device), _autocast(device, amp):
            y = rf_mod(x, axis=time_dim)
        if packed.is_packed(y):
            y = packed.unpack(y)
        y_raw = y.copy_transpose([batch_dim, time_dim, model_dim]).raw_tensor
        outs = [y_raw[i, : lens[i]] for i in range(len(lens))]
        sum(((o.float() * w).sum() for o, w in zip(outs, ws))).backward()
        grads = {k: p.grad.detach().float().cpu() for k, p in pt.named_parameters()}
        paths = dict(packed.attention_path_counts)
        packed.attention_path_counts.clear()
        return [o.detach().float().cpu() for o in outs], grads, paths

    def err(ref, got, got_is_rf=True):
        (ro, rg), (go, gg) = ref, got
        o_err = max(float((a - b).abs().max() / b.abs().max()) for a, b in zip(go, ro))
        g_err = 0.0
        for k, g in gg.items():
            kn, g = (conv.rf_key_to_native(k), conv.rf_tensor_to_native(k, g)) if got_is_rf else (k, g)
            g_err = max(g_err, float((g - rg[kn]).norm() / rg[kn].norm()))
        return o_err, g_err

    ref = run_native(False)
    if amp:
        fl = err(ref, run_native(True), got_is_rf=False)
        tol = (3 * fl[0], 3 * fl[1])
        log(f"  [mhsa] bf16 floor (native bf16 vs fp32): out {fl[0]:.2e}, grads {fl[1]:.2e}")
    else:
        tol = (1e-5, 1e-4)
    ok = True
    for packed_mode in (False, True):
        o, g, paths = run_rf(packed_mode)
        e = err(ref, (o, g))
        good = e[0] <= tol[0] and e[1] <= tol[1]
        ok &= good
        log(f"  [mhsa {'packed' if packed_mode else 'padded'}] {'OK' if good else 'FAIL'}: out {e[0]:.2e}, grads {e[1]:.2e}"
            f" (tol {tol[0]:.1e} / {tol[1]:.1e}), attention paths {paths}")
    orig = common.native_rel_pos_encoding
    common.native_rel_pos_encoding = lambda *, axis, feat_dim, device=None: rf.relative_positional_encoding(
        query_spatial_dim=axis, key_value_spatial_dim=axis, feat_dim=feat_dim, device=device
    )
    try:
        for packed_mode in (False, True):
            o, g, _ = run_rf(packed_mode)
            e = err(ref, (o, g))
            good = e[0] > 10 * tol[0]
            ok &= good
            log(f"  [mhsa {'packed' if packed_mode else 'padded'} with RF's own PE] {'OK' if good else 'FAIL'}:"
                f" out {e[0]:.2e} must be > 10x tol")
    finally:
        common.native_rel_pos_encoding = orig
    return ok


def test_graph(native_mod, fp, conv, cfg, device, small, n_steps=4, packed_opts=None, amp=True, diag=False):
    """
    GPU: packed eager vs packed + compile + CUDA-graph capture on identical models, one new batch per step.
    lr=0 (replay over varying lengths) and lr=1e-4 (AdamW trajectory). Reference: eager padded in fp32.
    Losses and grad norms of graphc must be as close to it as eager bf16 is: <= max(tol, 2x eager's deviation).
    diag: also compile without capture ("compile_only").
    """
    import traceback
    import returnn.frontend as rf
    from returnn.torch.data.extern_data import raw_dict_to_extern_data
    from returnn.torch.util import graph_capture

    assert device == "cuda"
    packed_opts = packed_opts or {"gap": 0, "align": 640}
    batches = [make_data(small, seed=s) for s in range(n_steps)]
    raws = [to_raw_dict(b, packed_opts) for b in batches]
    raws_padded = [to_raw_dict(b, None) for b in batches]

    def run_variant(variant, lr):
        _, rf_model, pt = build_models(native_mod, fp, conv, cfg, device)
        params = list(pt.parameters())
        opt = torch.optim.AdamW(params, lr=lr, eps=1e-16, weight_decay=1e-2)
        template = make_template()
        norms, losses = [], []

        use_amp = amp and variant != "ref_fp32_padded"

        def run_step(extern_data, *, step):
            rf.init_train_step_run_ctx(train_flag=True, step=step, epoch=1)
            with rf.set_default_device_ctx(device), _autocast(device, use_amp):
                fp.train_step(model=rf_model, extern_data=extern_data)

        def clip_and_step():
            norms.append(float(torch.nn.utils.clip_grad_norm_(params, 1.0)))
            opt.step()

        if variant in ("eager", "eager_padded", "ref_fp32_padded"):
            for i, raw in enumerate(raws if variant == "eager" else raws_padded):
                ed = raw_dict_to_extern_data(raw, extern_data_template=template, device=device)
                run_step(ed, step=i)
                total = rf.get_run_ctx().total_loss()
                opt.zero_grad(set_to_none=True)
                total.raw_tensor.backward()
                clip_and_step()
                losses.append(float(total.raw_tensor.detach()))
            return losses, norms
        max_len = max(int(b[1].max()) for b in batches)
        opts = {
            "batch_size_bound": max(len(b[1]) for b in batches),
            "dim_capacity": {"raw_audio": -(-max_len // 640) * 640, "labels": max(int(b[3].max()) for b in batches)},
            "packed_total_bound": {
                "raw_audio": max(
                    -(-(int(b[1].sum()) + len(b[1]) * (packed_opts["gap"] + 639)) // 640) * 640 for b in batches
                )
            },
            "warmup_steps": 1,
            "capture_optimizer": False,
            "compile": True,
            "capture": variant != "compile_only",
        }
        gcs = graph_capture.GraphCapturedTrainStep(
            opts=opts,
            extern_data_template=template,
            device=device,
            float_dtype=None,
            params=params,
            run_step=run_step,
            post_step=clip_and_step,
            get_optimizer=lambda: opt,
            rf_params=list(rf_model.parameters()),
            packed_batch_size=None,
        )
        for i, raw in enumerate(raws):
            ctx = gcs.run_train_step(raw, global_train_step=i)
            if not gcs.captures_optimizer:
                clip_and_step()
            loss = ctx.losses["ctc_loss_layer%i" % cfg["num_layers"]]
            inv = loss.get_inv_norm_factor()
            inv = inv.raw_tensor if hasattr(inv, "raw_tensor") else inv
            losses.append(float(loss.get_summed_loss().raw_tensor.detach() / inv))
        return losses, norms

    def rel(a, b):
        return max(abs(x - y) / abs(x) for x, y in zip(a, b))

    ok = True
    for lr, tol in ((0.0, 1e-3), (1e-4, 1e-2)):
        extra = ("eager_padded",) + (("compile_only",) if diag else ()) if lr == 0.0 else ()
        res = {}
        for variant in ("ref_fp32_padded", "eager", "graphc") + extra:
            try:
                res[variant] = run_variant(variant, lr)
            except Exception:
                log(f"  [graph lr={lr:g}] {variant} FAILED:\n{traceback.format_exc()}")
                ok = False
                continue
            losses, norms = res[variant]
            log(f"  [graph lr={lr:g}] {variant}: losses {['%.6f' % x for x in losses]}, grad norms {['%.4f' % x for x in norms]}")
        if not {"ref_fp32_padded", "eager", "graphc"} <= set(res):
            continue
        for v in extra[1:]:
            if v in res:
                log(f"  [graph lr=0] diag {v}: max rel vs eager: loss {rel(res['eager'][0], res[v][0]):.2e}, grad norm {rel(res['eager'][1], res[v][1]):.2e}")
        ref = res["ref_fp32_padded"]
        e_loss, e_norm = rel(ref[0], res["eager"][0]), rel(ref[1], res["eager"][1])
        g_loss, g_norm = rel(ref[0], res["graphc"][0]), rel(ref[1], res["graphc"][1])
        lim_loss, lim_norm = max(tol, 2 * e_loss), max(tol, 2 * e_norm)
        good = g_loss <= lim_loss and g_norm <= lim_norm
        ok &= good
        log(
            f"  [graph lr={lr:g}] {'OK' if good else 'FAIL'}: vs fp32 eager padded: eager bf16 loss {e_loss:.2e} /"
            f" grad norm {e_norm:.2e}; graphc loss {g_loss:.2e} (lim {lim_loss:.2e}) / grad norm {g_norm:.2e}"
            f" (lim {lim_norm:.2e}); eager vs graphc directly: loss {rel(res['eager'][0], res['graphc'][0]):.2e},"
            f" grad norm {rel(res['eager'][1], res['graphc'][1]):.2e}"
        )
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true", help="2 layers, 4 short seqs (quick)")
    ap.add_argument("--tests", default="init,roundtrip,specaug,padded,packed")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--packed-gaps", default="0,10240")
    ap.add_argument("--fp64", action="store_true", help="also native/RF fp64 (exact reference + fp32 noise floor)")
    ap.add_argument("--amp", action="store_true", help="GPU: bf16 autocast for the vs-native runs")
    ap.add_argument("--graph-diag", action="store_true", help="graph test: also compile without capture")
    ap.add_argument("--no-triton", action="store_true", help="disable the packed Triton rel-pos kernel (fp32 on small-smem GPUs)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    setup_returnn()
    if args.no_triton:
        from returnn.torch.util import rel_pos_att_triton

        rel_pos_att_triton.is_available = lambda: False
    native_mod = import_native()
    fp, conv = import_rf()
    import returnn

    log(f"returnn {returnn.__file__}, torch {torch.__version__}, device {args.device}, small {args.small}")
    cfg = make_config(args.small)
    data = make_data(args.small)
    log(f"data: {len(data[1])} seqs, secs {[round(int(x) / 16000, 2) for x in data[1]]}, labels {data[3].tolist()}")
    tests = args.tests.split(",")
    results = {}
    if "init" in tests:
        results["init"] = test_init(native_mod, fp, conv, cfg, args.device)
    if "roundtrip" in tests:
        results["roundtrip"] = test_roundtrip(native_mod, fp, conv, cfg, args.device, data)
    variants = []
    if "padded" in tests:
        variants.append(("padded", None))
    if "packed" in tests:
        for g in args.packed_gaps.split(","):
            variants.append((f"packed-g{g}", {"gap": int(g), "align": 640}))
    if variants:
        results["vs_native"] = test_vs_native(
            native_mod, fp, conv, cfg, args.device, data, variants, fp64=args.fp64, amp=args.amp
        )
    if "specaug" in tests:
        results["specaug"] = test_specaug(args.device)
    if "mhsa" in tests:
        results["mhsa"] = test_mhsa(conv, args.device, amp=args.amp)
    if "pe_sensitivity" in tests:
        results["pe_sensitivity"] = test_pe_sensitivity(native_mod, fp, conv, cfg, args.device, data)
    if "specaug_model" in tests:
        results["specaug_model"] = test_specaug_model(native_mod, fp, conv, cfg, args.device, data, amp=args.amp)
    if "graph" in tests:
        results["graph"] = test_graph(
            native_mod,
            fp,
            conv,
            make_config(args.small, zero_dropout=True),
            args.device,
            args.small,
            amp=args.amp,
            diag=args.graph_diag,
        )
    log(f"RESULT: {results}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()

"""
Checkpoint converter native (i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1) <-> RF (fp_v1.Model).

RF uses the native module names, except: LayerNorm weight = scale, conv weight = filter,
MHSA qkv_proj = qkv, out_proj = proj. rf.Linear weights are [in, out] (torch: [out, in]).
Native-only buffers (feature_extraction.mel_basis / window) are recomputed from the config.
Only torch + numpy are needed (no RETURNN import), so it runs under MiniReturnn and mainline alike.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch


def librosa_slaney_mel_np(*, sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """
    Same numbers as librosa.filters.mel(htk=False, norm="slaney", dtype=float32) (librosa 0.11 code path),
    i.e. the native i6_models mel_basis. Shape [n_mels, n_fft // 2 + 1].
    """
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(f):
        f = np.asanyarray(f)
        mels = f / f_sp
        if f >= min_log_hz:
            mels = min_log_mel + np.log(f / min_log_hz) / logstep
        return mels

    def mel_to_hz(mels):
        freqs = f_sp * mels
        log_t = mels >= min_log_mel
        freqs[log_t] = min_log_hz * np.exp(logstep * (mels[log_t] - min_log_mel))
        return freqs

    weights = np.zeros((n_mels, int(1 + n_fft // 2)), dtype=np.float32)
    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights


_NATIVE_TO_RF_SEGMENT = {"qkv_proj": "qkv", "out_proj": "proj"}
_RF_TO_NATIVE_SEGMENT = {v: k for k, v in _NATIVE_TO_RF_SEGMENT.items()}
NATIVE_FEATURE_BUFFERS = ("feature_extraction.mel_basis", "feature_extraction.window")


def native_key_to_rf(key: str, ndim: int) -> str:
    """map one native param key (ndim of the tensor) to the RF key"""
    *mods, leaf = key.split(".")
    mods = [_NATIVE_TO_RF_SEGMENT.get(m, m) for m in mods]
    if leaf == "weight":
        if ndim == 1:
            leaf = "scale"  # LayerNorm
        elif ndim >= 3:
            leaf = "filter"  # conv
    return ".".join(mods + [leaf])


def rf_key_to_native(key: str) -> str:
    """map one RF param key to the native key"""
    *mods, leaf = key.split(".")
    mods = [_RF_TO_NATIVE_SEGMENT.get(m, m) for m in mods]
    if leaf in ("scale", "filter"):
        leaf = "weight"
    return ".".join(mods + [leaf])


def _is_linear_weight(key: str, ndim: int) -> bool:
    return key.endswith(".weight") and ndim == 2


def native_tensor_to_rf(key: str, value: torch.Tensor) -> torch.Tensor:
    """same transform for params and their gradients"""
    return value.t().contiguous() if _is_linear_weight(key, value.ndim) else value


def rf_tensor_to_native(rf_key: str, value: torch.Tensor) -> torch.Tensor:
    return value.t().contiguous() if _is_linear_weight(rf_key, value.ndim) else value


def native_to_rf_state_dict(native_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """native state_dict (or grad dict) -> RF state_dict; native feature buffers are dropped"""
    out = {}
    for k, v in native_sd.items():
        if k in NATIVE_FEATURE_BUFFERS:
            continue
        out[native_key_to_rf(k, v.ndim)] = native_tensor_to_rf(k, v)
    return out


def native_feature_buffers(model_config_dict: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """the native LogMelFeatureExtractionV1 buffers, bit-identical to librosa (checked in test_equiv_v1.py)"""
    fe = model_config_dict["feature_extraction_config"]
    fe = fe if isinstance(fe, dict) else vars(fe)
    win = int(fe["win_size"] * fe["sample_rate"])
    n_fft = fe.get("n_fft") or win
    mel = librosa_slaney_mel_np(
        sr=fe["sample_rate"], n_fft=n_fft, n_mels=fe["num_filters"], fmin=fe["f_min"], fmax=fe["f_max"]
    )
    return {
        "feature_extraction.mel_basis": torch.tensor(np.asarray(mel)),
        "feature_extraction.window": torch.hann_window(win),
    }


def rf_to_native_state_dict(
    rf_sd: Dict[str, torch.Tensor], model_config_dict: Optional[Dict[str, Any]] = None
) -> Dict[str, torch.Tensor]:
    """RF state_dict -> native state_dict; with model_config_dict the feature buffers are added (full native sd)"""
    out = {}
    if model_config_dict is not None:
        out.update(native_feature_buffers(model_config_dict))
    for k, v in rf_sd.items():
        out[rf_key_to_native(k)] = rf_tensor_to_native(k, v)
    return out


def convert_checkpoint_rf_to_native(rf_ckpt_path: str, out_path: str, model_config_dict: Dict[str, Any]):
    """RETURNN (mainline, RF) checkpoint -> MiniReturnn/native checkpoint {"model", "epoch", "step"}"""
    ckpt = torch.load(rf_ckpt_path, map_location="cpu", weights_only=False)
    out = {
        "model": rf_to_native_state_dict(ckpt["model"], model_config_dict),
        "epoch": ckpt["epoch"],
        "step": ckpt["step"],
    }
    torch.save(out, out_path)


def convert_checkpoint_native_to_rf(native_ckpt_path: str, out_path: str):
    """native checkpoint -> RF checkpoint (e.g. to continue a native training in RF)"""
    ckpt = torch.load(native_ckpt_path, map_location="cpu", weights_only=False)
    out = {"model": native_to_rf_state_dict(ckpt["model"]), "epoch": ckpt["epoch"], "step": ckpt["step"]}
    torch.save(out, out_path)

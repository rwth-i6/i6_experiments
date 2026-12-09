"""
Shared RETURNN-frontend (RF) building blocks for the port of the native i6_models CTC conformer
(conformer_distill_1007/i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1.py), FP and later INT8.

Module and parameter names mirror the native model, so convert_v1.py is a rename + transpose.
Semantics are per sequence (as if every sequence ran alone, B=1). Notes: observations/chains/rf_port_m1_fp_state.md
"""

from __future__ import annotations

import functools
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import returnn.frontend as rf
from returnn.tensor import Tensor, Dim

from .convert_v1 import librosa_slaney_mel_np

LN_EPS = 1e-5  # torch.nn.LayerNorm default; RF's default is 1e-6


# ---------------------------------------------------------------- init + constants


class TorchUniformInit(rf.init.ParamInit):
    """U(-bound, bound): torch's default Linear/Conv init (bound 1/sqrt(fan_in)) and xavier_uniform."""

    def __init__(self, bound: float):
        self.bound = bound

    def __call__(self, dims, dtype, *, sparse_dim=None, device=None, out=None):
        return rf.random(
            distribution="uniform",
            static=True,
            dims=dims,
            minval=-self.bound,
            maxval=self.bound,
            dtype=dtype,
            sparse_dim=sparse_dim,
            device=device,
            out=out,
        )


def make_linear(in_dim: Dim, out_dim: Dim, *, with_bias: bool = True) -> rf.Linear:
    """rf.Linear with torch's default nn.Linear init. Note: RF weight is [in, out] (torch: [out, in])."""
    lin = rf.Linear(in_dim, out_dim, with_bias=with_bias)
    bound = 1.0 / math.sqrt(in_dim.dimension)
    lin.weight.initial = TorchUniformInit(bound)
    if with_bias:
        lin.bias.initial = TorchUniformInit(bound)
    return lin


def make_layer_norm(dim: Dim) -> rf.LayerNorm:
    """rf.LayerNorm with torch's eps"""
    return rf.LayerNorm(dim, eps=LN_EPS)


def _init_conv_torch_default(conv: rf.Module, *, fan_in: int):
    bound = 1.0 / math.sqrt(fan_in)
    conv.filter.initial = TorchUniformInit(bound)
    if conv.bias is not None:
        conv.bias.initial = TorchUniformInit(bound)


_const_cache: Dict[tuple, Tensor] = {}


def device_constant(name: str, value: np.ndarray, *, dims: Sequence[Dim], device: Optional[str]) -> Tensor:
    """
    Constant created directly on the target device (as rf mel_filterbank does), cached only in eager mode.
    """
    key = (name, value.shape, str(value.dtype), device)
    hit = _const_cache.get(key)
    if hit is not None:
        out = Tensor(name, dims=dims, dtype=hit.dtype)
        out.raw_tensor = hit.raw_tensor
        return out
    out = rf.convert_to_tensor(value, dims=dims, device=device)
    # noinspection PyProtectedMember
    if out._raw_backend.executing_eagerly() and not rf.is_static_traceable():
        _const_cache[key] = out
    return out


# ---------------------------------------------------------------- features


class LogMelFeatureExtractionV1(rf.Module):
    """
    i6_models LogMelFeatureExtractionV1 (center=False): |STFT|^2 (periodic Hann) -> Slaney mel -> log10(clamp).
    Frames per seq: (len - n_fft) // hop + 1. No parameters.
    """

    def __init__(
        self,
        out_dim: Dim,
        *,
        sample_rate: int,
        win_size: float,
        hop_size: float,
        f_min: float,
        f_max: float,
        min_amp: float,
        n_fft: Optional[int] = None,
        center: bool = False,
    ):
        super().__init__()
        assert not center, "only center=False is ported"
        self.out_dim = out_dim
        self.hop_length = int(hop_size * sample_rate)
        self.win_length = int(win_size * sample_rate)
        self.n_fft = n_fft or self.win_length
        assert self.n_fft == self.win_length, "n_fft != win_length not ported (rf.stft out-dim differs then)"
        self.min_amp = min_amp
        self.mel_basis_np = librosa_slaney_mel_np(
            sr=sample_rate, n_fft=self.n_fft, n_mels=out_dim.dimension, fmin=f_min, fmax=f_max
        )  # [mel, freq]

    def __call__(self, raw_audio: Tensor, *, in_spatial_dim: Dim) -> Tuple[Tensor, Dim]:
        if raw_audio.feature_dim is not None and raw_audio.feature_dim.dimension == 1:
            raw_audio = rf.squeeze(raw_audio, axis=raw_audio.feature_dim)
        spec, out_spatial_dim, freq_dim = rf.stft(
            raw_audio,
            in_spatial_dim=in_spatial_dim,
            frame_step=self.hop_length,
            frame_length=self.win_length,
            fft_length=self.n_fft,
            window_use_frame_length=False,
            align_window_left=False,
            window_enforce_even=False,
        )
        power = rf.abs(spec) ** 2.0
        power = rf.cast(power, raw_audio.dtype)  # stft may upcast
        mel_mat = device_constant(
            "mel_basis_T", np.ascontiguousarray(self.mel_basis_np.T), dims=(freq_dim, self.out_dim), device=power.device
        )
        mel_mat = rf.cast(mel_mat, power.dtype)
        mel = rf.matmul(power, mel_mat, reduce=freq_dim)
        feats = rf.log(rf.maximum(mel, self.min_amp)) * (1.0 / math.log(10.0))
        feats = rf.stop_gradient(feats)
        feats.feature_dim = self.out_dim
        return feats, out_spatial_dim


def _random_mask_per_seq(
    x: Tensor,
    *,
    axis: Dim,
    axis_len: Optional[Tensor],
    batch_dims: Sequence[Dim],
    min_num: int,
    max_num,
    k_bound: int,
    max_len: int,
) -> Tensor:
    """N in [min_num, max_num] masks per seq, distinct uniform starts in [0, len), widths in [1, max_len]."""
    k_bound = max(int(k_bound), min_num)
    k_dim = Dim(k_bound, name=f"specaug_k_{axis.description}")
    z = rf.random_uniform(list(batch_dims) + [axis], dtype="float32", device=x.device)
    pos = rf.range_over_dim(axis, device=x.device)
    if axis_len is not None:
        z = rf.where(rf.compare_bc(pos, "<", axis_len), z, -1.0)
    _, starts, _ = rf.top_k(z, axis=axis, k=k_bound, k_dim=k_dim)  # distinct starts, as native topk
    starts = rf.cast(starts, "int32")
    span = rf.cast(max_num, "float32") - float(min_num) + 1.0 if isinstance(max_num, Tensor) else float(max_num - min_num + 1)
    num = rf.cast(rf.floor(rf.random_uniform(list(batch_dims), dtype="float32", device=x.device) * span), "int32") + min_num
    widths = rf.cast(
        rf.floor(rf.random_uniform(list(batch_dims) + [k_dim], dtype="float32", device=x.device) * float(max_len)), "int32"
    ) + 1
    ends = starts + widths
    if axis_len is not None:
        ends = rf.minimum(ends, rf.cast(axis_len, "int32"))
    else:
        ends = rf.minimum(ends, axis.dimension)
    k_range = rf.range_over_dim(k_dim, device=x.device)
    active = rf.compare_bc(k_range, "<", num)  # [B, K]
    m = rf.compare_bc(pos, ">=", starts) & rf.compare_bc(pos, "<", ends) & active  # [B, K, axis]
    m = rf.reduce_any(m, axis=k_dim)
    return rf.where(m, 0.0, x)


def specaugment_v1_by_length_per_seq(
    x: Tensor,
    *,
    spatial_dim: Dim,
    feature_dim: Dim,
    time_min_num_masks: int,
    time_max_mask_per_n_frames: int,
    time_mask_max_size: int,
    freq_min_num_masks: int,
    freq_max_num_masks: int,
    freq_mask_max_size: int,
) -> Tensor:
    """
    TODO(rf-port): not a bit-exact port of i6_models specaugment_v1_by_length (other RNG stream).
    Same ranges, but per sequence: time masks in [2, max(len//25, 2)] (native: from the padded batch length).
    """
    batch_dims = x.remaining_dims((spatial_dim, feature_dim))
    seq_len = spatial_dim.get_size_tensor(device=x.device)
    t_max_num = rf.maximum(rf.cast(seq_len, "int32") // time_max_mask_per_n_frames, time_min_num_masks)
    t_bound = max(int(spatial_dim.get_dim_value()) // time_max_mask_per_n_frames, time_min_num_masks)
    x = _random_mask_per_seq(
        x,
        axis=spatial_dim,
        axis_len=seq_len,
        batch_dims=batch_dims,
        min_num=time_min_num_masks,
        max_num=t_max_num,
        k_bound=t_bound,
        max_len=time_mask_max_size,
    )
    x = _random_mask_per_seq(
        x,
        axis=feature_dim,
        axis_len=None,
        batch_dims=batch_dims,
        min_num=freq_min_num_masks,
        max_num=max(freq_max_num_masks, freq_min_num_masks),
        k_bound=max(freq_max_num_masks, freq_min_num_masks),
        max_len=freq_mask_max_size,
    )
    return x


# ---------------------------------------------------------------- frontend


class VGG4LayerActFrontendV1(rf.Module):
    """
    i6_models VGG4LayerActFrontendV1: conv1, conv2, act, pool1 (time), conv3, conv4, act, pool2 (time),
    flatten in (C, F) order, linear with bias. Time pooling is "valid" (floor), like native at B=1.
    """

    def __init__(
        self,
        in_dim: Dim,
        out_dim: Dim,
        *,
        conv1_channels: int,
        conv2_channels: int,
        conv3_channels: int,
        conv4_channels: int,
        conv_kernel_size: Tuple[int, int],
        pool1_kernel_size: Tuple[int, int],
        pool1_stride: Optional[Tuple[int, int]],
        pool2_kernel_size: Tuple[int, int],
        pool2_stride: Optional[Tuple[int, int]],
        activation: str = "relu",
    ):
        super().__init__()
        assert activation == "relu"
        assert all(k % 2 == 1 for k in conv_kernel_size), "native 'same' padding only for odd kernels"
        for k, s in ((pool1_kernel_size, pool1_stride), (pool2_kernel_size, pool2_stride)):
            assert s is None or tuple(s) == tuple(k), "pool stride != kernel not ported"
            assert k[1] == 1, "feature pooling not ported"
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.in_channel_dim = Dim(1, name="vgg_in_ch")
        chans = [conv1_channels, conv2_channels, conv3_channels, conv4_channels]
        self.channel_dims = [Dim(c, name=f"vgg_conv{i + 1}") for i, c in enumerate(chans)]
        self.conv_kernel_size = list(conv_kernel_size)
        self.pool_sizes = [tuple(pool1_kernel_size), tuple(pool2_kernel_size)]
        ins = [self.in_channel_dim] + self.channel_dims[:-1]
        for i in range(4):
            conv = rf.Conv2d(ins[i], self.channel_dims[i], filter_size=self.conv_kernel_size, padding="same")
            _init_conv_torch_default(conv, fan_in=ins[i].dimension * int(np.prod(self.conv_kernel_size)))
            setattr(self, f"conv{i + 1}", conv)
        self.flat_dim = Dim(conv4_channels * in_dim.dimension, name="vgg_flat")
        self.linear = make_linear(self.flat_dim, out_dim)

    def _conv(self, i: int, x: Tensor, spatial_dims: List[Dim]) -> Tuple[Tensor, List[Dim]]:
        x, spatial_dims = getattr(self, f"conv{i}")(x, in_spatial_dims=spatial_dims)
        return x, list(spatial_dims)

    def _pool(self, j: int, x: Tensor, spatial_dims: List[Dim]) -> Tuple[Tensor, List[Dim]]:
        x, spatial_dims = rf.pool2d(
            x, mode="max", pool_size=self.pool_sizes[j], padding="valid", in_spatial_dims=spatial_dims
        )
        return x, list(spatial_dims)

    def __call__(self, x: Tensor, *, in_spatial_dim: Dim) -> Tuple[Tensor, Dim]:
        x = rf.expand_dim(x, dim=self.in_channel_dim)
        dims = [in_spatial_dim, self.in_dim]
        x, dims = self._conv(1, x, dims)
        x, dims = self._conv(2, x, dims)
        x = rf.relu(x)
        x, dims = self._pool(0, x, dims)
        x, dims = self._conv(3, x, dims)
        x, dims = self._conv(4, x, dims)
        x = rf.relu(x)
        x, dims = self._pool(1, x, dims)
        x, _ = rf.merge_dims(x, dims=(self.channel_dims[-1], dims[1]), out_dim=self.flat_dim)  # (C, F) order
        return self.linear(x), dims[0]


# ---------------------------------------------------------------- conformer modules


class ConformerFFModuleV1(rf.Module):
    """i6_models ConformerPositionwiseFeedForwardV2: LN -> linear -> SiLU -> dropout -> linear -> dropout"""

    def __init__(self, dim: Dim, ff_dim: Dim, *, dropout: float):
        super().__init__()
        self.layer_norm = make_layer_norm(dim)
        self.linear_ff = make_linear(dim, ff_dim)
        self.linear_out = make_linear(ff_dim, dim)
        self.dropout = dropout

    def __call__(self, x: Tensor) -> Tensor:
        x = self.layer_norm(x)
        x = self.linear_ff(x)
        x = rf.silu(x)
        x = rf.dropout(x, self.dropout)
        x = self.linear_out(x)
        return rf.dropout(x, self.dropout)


class ConformerConvModuleV1(rf.Module):
    """
    i6_models ConformerConvolutionV2 with LayerNormNC:
    LN -> linear(2F) -> GLU -> depthwise conv ("same", bias) -> LN over channels -> SiLU -> linear -> dropout
    """

    def __init__(self, dim: Dim, *, kernel_size: int, dropout: float):
        super().__init__()
        assert kernel_size % 2 == 1
        self.dim = dim
        self.layer_norm = make_layer_norm(dim)
        self.pointwise_conv1 = make_linear(dim, 2 * dim)
        self.depthwise_conv = rf.Conv1d(dim, dim, filter_size=kernel_size, groups=dim.dimension, padding="same")
        _init_conv_torch_default(self.depthwise_conv, fan_in=kernel_size)
        self.norm = make_layer_norm(dim)
        self.pointwise_conv2 = make_linear(dim, dim)
        self.dropout = dropout

    def __call__(self, x: Tensor, *, spatial_dim: Dim) -> Tensor:
        x = self.layer_norm(x)
        x = self.pointwise_conv1(x)
        x, _ = rf.gating(x, axis=self.pointwise_conv1.out_dim, out_dim=self.dim)
        x, _ = self.depthwise_conv(x, in_spatial_dim=spatial_dim)
        x = self.norm(x)
        x = rf.silu(x)
        x = self.pointwise_conv2(x)
        return rf.dropout(x, self.dropout)


@functools.lru_cache()
def native_inv_freq_np(d: int, dtype: str) -> np.ndarray:
    """native formula via torch on CPU (bit-identical); call it outside tracing, e.g. in __init__"""
    return (1 / (10000 ** (torch.arange(0.0, d, 2.0, dtype=getattr(torch, dtype)) / d))).numpy()


def native_rel_pos_encoding(*, axis: Dim, feat_dim: Dim, device: Optional[str] = None) -> Tuple[Tensor, Dim]:
    """
    Native i6_models sinusoidal rel-pos table: positions T-1 ... -(T-1) (descending), interleaved sin/cos.
    Same centered 2T-1 layout as rf.relative_positional_encoding, so the RF rel-shift / Triton kernel yield pe(i-j).
    """
    # noinspection PyProtectedMember
    from returnn.frontend.attention import _make_indices

    indices, pos_dim = _make_indices(axis, axis, device=device)  # -(T-1) ... T-1
    dtype = rf.get_default_float_dtype()
    pos = rf.cast(-indices, dtype)
    d = feat_dim.dimension
    feat2_dim = feat_dim.div_left(2)
    inv_freq_np = native_inv_freq_np(d, dtype)
    inv_freq = device_constant("rel_pos_inv_freq", inv_freq_np, dims=[feat2_dim], device=device)
    arg = rf.combine_bc(pos, "*", inv_freq)
    sincos_dim = Dim(2, name="sincos")
    emb, _ = rf.stack([rf.sin(arg), rf.cos(arg)], out_dim=sincos_dim)
    emb, _ = rf.merge_dims(emb, dims=(feat2_dim, sincos_dim), out_dim=feat_dim)  # interleaved
    emb.feature_dim = feat_dim
    return emb, pos_dim


class ConformerMHSARelPosModuleV1(rf.RelPosSelfAttention):
    """
    i6_models ConformerMHSARelPosV1 (Transformer-XL style, linear_pos, pos bias, separate per head):
    LN -> qkv [q|k|v][head] -> rel-pos attention -> out proj -> dropout.
    Native names: qkv_proj = self.qkv, out_proj = self.proj, layernorm = self.layernorm.
    """

    def __init__(
        self,
        dim: Dim,
        *,
        num_heads: int,
        with_bias: bool,
        att_dropout: float,
        dropout: float,
        pos_emb_dropout: float = 0.0,
    ):
        super().__init__(
            in_dim=dim,
            proj_dim=dim,
            key_dim_total=dim,
            value_dim_total=dim,
            num_heads=num_heads,
            with_bias=with_bias,
            with_linear_pos=True,
            with_pos_bias=True,
            learnable_pos_emb=False,
            separate_pos_emb_per_head=True,
            pos_emb_dropout=pos_emb_dropout,
            att_dropout=att_dropout,
        )
        self.att_dropout_broadcast = False  # native: elementwise; also needed for the packed Triton path
        native_inv_freq_np(dim.dimension, rf.get_default_float_dtype())
        self.layernorm = make_layer_norm(dim)
        self.dropout = dropout
        bound = 1.0 / math.sqrt(dim.dimension)  # torch nn.Linear default init
        for p in (self.qkv.weight, self.qkv.bias, self.proj.weight, self.proj.bias, self.linear_pos.weight):
            if p is not None:
                p.initial = TorchUniformInit(bound)
        xavier = math.sqrt(6.0 / (num_heads + self.key_dim_per_head.dimension))
        self.pos_bias_u.initial = TorchUniformInit(xavier)
        self.pos_bias_v.initial = TorchUniformInit(xavier)

    def forward_qkv(self, source: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """native layout: split q|k|v first, then heads"""
        qkv = self.qkv(source)
        q, k, v = rf.split(
            qkv, axis=self.qkv_dim_total, out_dims=(self.key_dim_total, self.key_dim_total, self.value_dim_total)
        )
        q = rf.split_dims(q, axis=self.key_dim_total, dims=(self.num_heads, self.key_dim_per_head))
        k = rf.split_dims(k, axis=self.key_dim_total, dims=(self.num_heads, self.key_dim_per_head))
        v = rf.split_dims(v, axis=self.value_dim_total, dims=(self.num_heads, self.value_dim_per_head))
        return q, k, v

    def forward_pos_emb(self, pos_emb: Tensor) -> Tensor:
        """table [2T-1, F] -> [2T-1, head, F']"""
        if self.pos_emb_dropout:
            pos_emb = rf.dropout(pos_emb, self.pos_emb_dropout)
        pos_emb = self.linear_pos(pos_emb)
        return rf.split_dims(pos_emb, axis=self.key_dim_total, dims=(self.num_heads, self.key_dim_per_head))

    def attention_core(
        self, q: Tensor, k: Tensor, v: Tensor, pos_emb: Tensor, *, axis: Dim, pos_emb_spatial_dim: Dim
    ) -> Tensor:
        """scores (ac + bd) * dh^-0.5 -> softmax -> dropout -> weighted sum, heads merged"""
        # noinspection PyProtectedMember
        from returnn.frontend.attention import _rel_pos_self_attention

        hist_dim = Dim(None, name=f"{axis.description}:kv")
        k, _ = rf.replace_dim(k, in_dim=axis, out_dim=hist_dim)
        v, _ = rf.replace_dim(v, in_dim=axis, out_dim=hist_dim)
        att = _rel_pos_self_attention(
            q,
            k,
            v,
            pos_emb,
            pos_bias_u=self.pos_bias_u,
            pos_bias_v=self.pos_bias_v,
            att_dropout=self.att_dropout,
            att_dropout_broadcast=self.att_dropout_broadcast,
            v_feat_dim=self.value_dim_per_head,
            qk_feat_dim=self.key_dim_per_head,
            kv_spatial_dim=hist_dim,
            query_spatial_dim=axis,
            pos_emb_spatial_dim=pos_emb_spatial_dim,
        )
        out, _ = rf.merge_dims(att, dims=(self.num_heads, self.value_dim_per_head), out_dim=self.value_dim_total)
        return out

    def __call__(
        self, source: Tensor, *, axis: Dim, pos_emb_table: Optional[Tuple[Tensor, Dim]] = None, **_kwargs
    ) -> Tensor:
        x = self.layernorm(source)
        if pos_emb_table is None:
            pos_emb_table = native_rel_pos_encoding(axis=axis, feat_dim=self.pos_emb_feat_dim, device=x.device)
        pos_emb_raw, pos_emb_spatial_dim = pos_emb_table
        pos_emb = self.forward_pos_emb(pos_emb_raw)
        q, k, v = self.forward_qkv(x)
        out = self.attention_core(q, k, v, pos_emb, axis=axis, pos_emb_spatial_dim=pos_emb_spatial_dim)
        out = self.proj(out)
        return rf.dropout(out, self.dropout)


class ConformerBlockV1(rf.Module):
    """i6_models ConformerRelPosBlockV1: x = s*m(x) + x for each module in order, then final LN"""

    def __init__(
        self,
        dim: Dim,
        *,
        ff_dim: Dim,
        num_heads: int,
        conv_kernel_size: int,
        modules: Sequence[str],
        scales: Sequence[float],
        ff_dropout: float,
        conv_dropout: float,
        mhsa_dropout: float,
        att_weights_dropout: float,
        mhsa_with_bias: bool,
        pos_emb_dropout: float = 0.0,
    ):
        super().__init__()
        assert len(modules) == len(scales)
        self.module_names = list(modules)
        self.scales = [float(s) for s in scales]
        mods = []
        for name in self.module_names:
            if name == "ff":
                mods.append(ConformerFFModuleV1(dim, ff_dim, dropout=ff_dropout))
            elif name == "conv":
                mods.append(ConformerConvModuleV1(dim, kernel_size=conv_kernel_size, dropout=conv_dropout))
            elif name == "mhsa":
                mods.append(
                    ConformerMHSARelPosModuleV1(
                        dim,
                        num_heads=num_heads,
                        with_bias=mhsa_with_bias,
                        att_dropout=att_weights_dropout,
                        dropout=mhsa_dropout,
                        pos_emb_dropout=pos_emb_dropout,
                    )
                )
            else:
                raise ValueError(f"unknown conformer module {name!r}")
        self.module_list = rf.ModuleList(mods)
        self.final_layer_norm = make_layer_norm(dim)

    def __call__(
        self, x: Tensor, *, spatial_dim: Dim, pos_emb_table: Optional[Tuple[Tensor, Dim]] = None
    ) -> Tensor:
        for name, scale, mod in zip(self.module_names, self.scales, self.module_list):
            if name == "mhsa":
                y = mod(x, axis=spatial_dim, pos_emb_table=pos_emb_table)
            elif name == "conv":
                y = mod(x, spatial_dim=spatial_dim)
            else:
                y = mod(x)
            x = scale * y + x
        return self.final_layer_norm(x)


class ConformerEncoderV1(rf.Module):
    """i6_models ConformerRelPosEncoderV1: frontend + blocks; the rel-pos table is built once per forward"""

    def __init__(self, dim: Dim, *, frontend: rf.Module, blocks: Sequence[ConformerBlockV1]):
        super().__init__()
        self.dim = dim
        self.frontend = frontend
        self.module_list = rf.ModuleList(list(blocks))
        native_inv_freq_np(dim.dimension, rf.get_default_float_dtype())  # warm cache (no .numpy() under tracing)

    def __call__(
        self, x: Tensor, *, in_spatial_dim: Dim, return_layers: Sequence[int]
    ) -> Tuple[List[Tensor], Dim]:
        x, spatial_dim = self.frontend(x, in_spatial_dim=in_spatial_dim)
        pos_emb_table = native_rel_pos_encoding(axis=spatial_dim, feat_dim=self.dim, device=x.device)
        outs = []
        for i in range(max(return_layers) + 1):
            x = self.module_list[i](x, spatial_dim=spatial_dim, pos_emb_table=pos_emb_table)
            if i in return_layers:
                outs.append(x)
        return outs, spatial_dim

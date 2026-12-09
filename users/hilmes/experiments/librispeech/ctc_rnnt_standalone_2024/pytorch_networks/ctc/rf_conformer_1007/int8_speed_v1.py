"""
SPEED-ONLY INT8 RF model for the M2 go/no-go benchmark. NOT equivalence-tested against v17.

M1 FP blocks (common_v1) with the M3a quantizers (quant_v1) at the v17 positions
(qat_0711/claude/memristor_v17_dynmic_prec.py, scalar w8/a8, per-tensor symmetric):
- FF: lin_1_in/out, lin_2_in/out + weight quantizers of linear_ff / linear_out
- MHSA: in_proj_in, qkv weights, q, k, learn_emb_in (REL mask), linear_pos weights, learn_emb_out (REL mask),
  out_proj_in, proj weights, out_proj_out (v is not quantized, as v17)
- conv: pconv_1_in/out, dconv_1_in/out, pconv_2_in/out + weight quantizers of both pointwise + the depthwise conv
- frontend and output linear unquantized (quantize_output False)
Quantizer names mirror v17 (<linear>.weight_quantizer, <...>_quant) so a later M3b may reuse this after testing.
Notes: observations/chains/rf_port_m2_bench_state.md
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Optional, Tuple

import returnn.frontend as rf
from returnn.frontend import _utils as rf_utils
from returnn.tensor import Tensor, Dim

from . import fp_v1
from .common_v1 import (
    ConformerBlockV1,
    ConformerConvModuleV1,
    ConformerFFModuleV1,
    ConformerMHSARelPosModuleV1,
    make_layer_norm,
)
from .quant_v1 import ActivationQuantizerV1, WeightQuantizerV1, rel_pos_observer_mask


def quant_weight(lin: rf.Linear) -> Tensor:
    """
    lin.weight_quantizer(lin.weight). Square weights with in_dim == out_dim (same Dim) break the all-dims observer
    reduce in quant_v1 (both resolve to axis 0), so those are observed through a view with a distinct out dim.
    """
    w = lin.weight
    if lin.in_dim != lin.out_dim:
        return lin.weight_quantizer(w)
    tmp = getattr(lin, "_wq_tmp_out_dim", None)
    if tmp is None:
        tmp = lin._wq_tmp_out_dim = Dim(lin.out_dim.dimension, name=f"{lin.out_dim.description}_wq")
    view = Tensor("weight_view", dims=(lin.in_dim, tmp), dtype=w.dtype, raw_tensor=w.raw_tensor)
    wq = lin.weight_quantizer(view).copy_transpose((lin.in_dim, tmp))
    return Tensor("weight_quant", dims=w.dims, dtype=wq.dtype, raw_tensor=wq.raw_tensor)  # w.dims: match priority


def qlinear(lin: rf.Linear, x: Tensor) -> Tensor:
    """rf.Linear with the fake-quantized weight (lin.weight_quantizer), same dtype handling as rf.Linear"""
    out = rf.matmul(x, quant_weight(lin), reduce=lin.in_dim)
    out.feature_dim = lin.out_dim
    if lin.with_bias:
        in_dtype = out.dtype
        out += lin.bias
        out = rf_utils.keep_dtype(out, in_dtype)
    return out


def qconv1d(conv: rf.Conv1d, x: Tensor, *, spatial_dim: Dim) -> Tensor:
    """rf.Conv1d with the fake-quantized filter (conv.weight_quantizer)"""
    out, _ = rf.conv(
        x,
        in_dim=conv.in_dim,
        out_dim=conv.out_dim,
        in_spatial_dims=[spatial_dim],
        filter=conv.weight_quantizer(conv.filter),
        filter_size=conv.filter_size,
        padding=conv.padding,
        strides=conv.strides,
        dilation_rate=conv.dilation_rate,
        groups=conv.groups,
        bias=conv.bias if conv.with_bias else None,
    )
    return out


class FFQuantSpeedV1(ConformerFFModuleV1):
    """v17 ConformerPositionwiseFeedForwardQuant"""

    def __init__(self, dim: Dim, ff_dim: Dim, *, dropout: float, w_bits: int, a_bits: int):
        super().__init__(dim, ff_dim, dropout=dropout)
        for lin in (self.linear_ff, self.linear_out):
            lin.weight_quantizer = WeightQuantizerV1(bit_prec=w_bits)
        self.lin_1_in_quant = ActivationQuantizerV1(bit_prec=a_bits)
        self.lin_1_out_quant = ActivationQuantizerV1(bit_prec=a_bits)
        self.lin_2_in_quant = ActivationQuantizerV1(bit_prec=a_bits)
        self.lin_2_out_quant = ActivationQuantizerV1(bit_prec=a_bits)

    def __call__(self, x: Tensor) -> Tensor:
        x = self.layer_norm(x)
        x = self.lin_1_out_quant(qlinear(self.linear_ff, self.lin_1_in_quant(x)))
        x = rf.dropout(rf.silu(x), self.dropout)
        x = self.lin_2_out_quant(qlinear(self.linear_out, self.lin_2_in_quant(x)))
        return rf.dropout(x, self.dropout)


class ConvQuantSpeedV1(ConformerConvModuleV1):
    """v17 ConformerConvolutionQuant"""

    def __init__(self, dim: Dim, *, kernel_size: int, dropout: float, w_bits: int, a_bits: int):
        super().__init__(dim, kernel_size=kernel_size, dropout=dropout)
        for mod in (self.pointwise_conv1, self.depthwise_conv, self.pointwise_conv2):
            mod.weight_quantizer = WeightQuantizerV1(bit_prec=w_bits)
        for name in ("pconv_1_in", "pconv_1_out", "dconv_1_in", "dconv_1_out", "pconv_2_in", "pconv_2_out"):
            setattr(self, f"{name}_quant", ActivationQuantizerV1(bit_prec=a_bits))

    def __call__(self, x: Tensor, *, spatial_dim: Dim) -> Tensor:
        x = self.layer_norm(x)
        x = self.pconv_1_out_quant(qlinear(self.pointwise_conv1, self.pconv_1_in_quant(x)))
        x, _ = rf.gating(x, axis=self.pointwise_conv1.out_dim, out_dim=self.dim)
        x = self.dconv_1_in_quant(x)
        x = self.dconv_1_out_quant(qconv1d(self.depthwise_conv, x, spatial_dim=spatial_dim))
        x = rf.silu(self.norm(x))
        x = self.pconv_2_out_quant(qlinear(self.pointwise_conv2, self.pconv_2_in_quant(x)))
        return rf.dropout(x, self.dropout)


class MHSAQuantSpeedV1(ConformerMHSARelPosModuleV1):
    """v17 QuantizedMultiheadAttention (+ the ConformerMHSAQuant wrapper, whose own LN/dropout are dead)"""

    def __init__(self, dim: Dim, *, w_bits: int, a_bits: int, **kwargs):
        super().__init__(dim, **kwargs)
        for lin in (self.qkv, self.linear_pos, self.proj):
            lin.weight_quantizer = WeightQuantizerV1(bit_prec=w_bits)
        for name in ("in_proj_in", "learn_emb_in", "learn_emb_out", "out_proj_in", "out_proj_out"):
            setattr(self, f"{name}_quant", ActivationQuantizerV1(bit_prec=a_bits))
        self.q_quantizer = ActivationQuantizerV1(bit_prec=a_bits)
        self.k_quantizer = ActivationQuantizerV1(bit_prec=a_bits)

    def forward_qkv(self, source: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        qkv = qlinear(self.qkv, self.in_proj_in_quant(source))
        q, k, v = rf.split(
            qkv, axis=self.qkv_dim_total, out_dims=(self.key_dim_total, self.key_dim_total, self.value_dim_total)
        )
        q = rf.split_dims(q, axis=self.key_dim_total, dims=(self.num_heads, self.key_dim_per_head))
        k = rf.split_dims(k, axis=self.key_dim_total, dims=(self.num_heads, self.key_dim_per_head))
        v = rf.split_dims(v, axis=self.value_dim_total, dims=(self.num_heads, self.value_dim_per_head))
        return self.q_quantizer(q), self.k_quantizer(k), v

    def forward_pos_emb_quant(self, pos_emb: Tensor, *, rel_mask: Tensor) -> Tensor:
        """table [2T-1, F] -> quant -> linear_pos (quant weight) -> quant -> [2T-1, head, F']"""
        assert not self.pos_emb_dropout
        pos_emb = self.learn_emb_in_quant(pos_emb, observer_mask=rel_mask)
        pos_emb = self.learn_emb_out_quant(qlinear(self.linear_pos, pos_emb), observer_mask=rel_mask)
        return rf.split_dims(pos_emb, axis=self.key_dim_total, dims=(self.num_heads, self.key_dim_per_head))

    def __call__(
        self, source: Tensor, *, axis: Dim, pos_emb_table: Optional[Tuple[Tensor, Dim]] = None, **_kwargs
    ) -> Tensor:
        from .common_v1 import native_rel_pos_encoding

        x = self.layernorm(source)
        if pos_emb_table is None:
            pos_emb_table = native_rel_pos_encoding(axis=axis, feat_dim=self.pos_emb_feat_dim, device=x.device)
        pos_emb_raw, pos_emb_spatial_dim = pos_emb_table
        rel_mask = rel_pos_observer_mask(pos_emb_spatial_dim, axis, device=x.device)
        pos_emb = self.forward_pos_emb_quant(pos_emb_raw, rel_mask=rel_mask)
        q, k, v = self.forward_qkv(x)
        out = self.attention_core(q, k, v, pos_emb, axis=axis, pos_emb_spatial_dim=pos_emb_spatial_dim)
        out = self.out_proj_out_quant(qlinear(self.proj, self.out_proj_in_quant(out)))
        return rf.dropout(out, self.dropout)


class BlockQuantSpeedV1(ConformerBlockV1):
    """ConformerBlockV1 (same __call__) with the quantized modules"""

    def __init__(self, dim: Dim, *, ff_dim: Dim, fp_cfg: fp_v1.FPModelConfigV1, w_bits: int, a_bits: int):
        rf.Module.__init__(self)
        c = fp_cfg
        assert len(c.module_list) == len(c.module_scales)
        self.module_names = list(c.module_list)
        self.scales = [float(s) for s in c.module_scales]
        q = dict(w_bits=w_bits, a_bits=a_bits)
        mods = []
        for name in self.module_names:
            if name == "ff":
                mods.append(FFQuantSpeedV1(dim, ff_dim, dropout=c.ff_dropout, **q))
            elif name == "conv":
                mods.append(ConvQuantSpeedV1(dim, kernel_size=c.conv_kernel_size, dropout=c.conv_dropout, **q))
            elif name == "mhsa":
                mods.append(
                    MHSAQuantSpeedV1(
                        dim,
                        num_heads=c.num_heads,
                        with_bias=c.mhsa_with_bias,
                        att_dropout=c.att_weights_dropout,
                        dropout=c.mhsa_dropout,
                        pos_emb_dropout=c.pos_emb_config["pos_emb_dropout"],
                        **q,
                    )
                )
            else:
                raise ValueError(f"unknown conformer module {name!r}")
        self.module_list = rf.ModuleList(mods)
        self.final_layer_norm = make_layer_norm(dim)


_FP_KEYS = {f.name for f in dataclasses.fields(fp_v1.FPModelConfigV1)}


class Model(fp_v1.Model):
    """fp_v1.Model with quantized conformer blocks; takes the v17 model_config_dict (scalar weight_bit_prec)"""

    def __init__(self, model_config_dict: Dict[str, Any], **_kwargs):
        d = dict(model_config_dict)
        w_bits, a_bits = d["weight_bit_prec"], d["activation_bit_prec"]
        assert isinstance(w_bits, int) and isinstance(a_bits, int), "speed variant: scalar integer precisions only"
        for k in ("weight_quant_method", "activation_quant_method", "dot_quant_method"):
            assert d.get(k, "per_tensor_symmetric") == "per_tensor_symmetric", (k, d.get(k))
        assert d.get("moving_average") is None and not d.get("quantize_output", False)
        assert d.get("weight_noise") is None and not d.get("weight_dropout") and d.get("weight_pruning") is None
        fp_d = {k: v for k, v in d.items() if k in _FP_KEYS}
        fp_d.setdefault("mhsa_with_bias", True)  # v17 hardcodes with_bias=True
        num_layers = fp_d["num_layers"]
        fp_d["num_layers"] = 0  # no FP blocks; the quantized ones are built below
        super().__init__(fp_d)
        self.cfg.num_layers = num_layers
        self.conformer.module_list = rf.ModuleList(
            [
                BlockQuantSpeedV1(self.model_dim, ff_dim=self.ff_dim, fp_cfg=self.cfg, w_bits=w_bits, a_bits=a_bits)
                for _ in range(num_layers)
            ]
        )
        self.return_layers = self.cfg.aux_ctc_loss_layers or [num_layers - 1]


train_step = fp_v1.train_step

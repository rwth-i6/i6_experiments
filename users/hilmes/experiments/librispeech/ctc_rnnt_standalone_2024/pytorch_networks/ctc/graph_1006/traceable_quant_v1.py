"""
torch.compile / CUDA-graph friendly drop-ins for the v17 quantizers (same math and buffers / state dict).
- MinMaxObserver.forward (on Dynamo's skip list) and the tensor-qparams fake-quant op (no fake-tensor impl) are
  inlined as plain ops, bit-exact in eager mode (verified 2026-09-27, see training_speed_packed_compile_observations.md).
- Optional observer mask: while set_observer_mask(mask) is active, activation observers only see real frames
  (sync-free, so bucket padding for CUDA graphs does not widen the quantizer ranges).
make_traceable() swaps the classes of a built v17 model in place.
"""

import math

import torch
import torch.ao.quantization as torch_quant
import torch.nn.functional as F
from i6_models.util import compat

from ..qat_0711.claude.memristor_v17_dynmic_prec_modules import (
    ActivationQuantizer,
    WeightQuantizer,
    TiledWeightQuantizer,
    QuantizedMultiheadAttention,
    _fast_qparams,
)

_OBSERVER_MASK = {"mask": None}  # [B,T] bool (True = real frame) of the encoder frames, or None


def set_observer_mask(mask):
    _OBSERVER_MASK["mask"] = mask


def _observer_mask_for(x: torch.Tensor, layout):
    """broadcastable bool mask for x, or None (= observe all values)"""
    mask = _OBSERVER_MASK["mask"]
    if mask is None or layout is None:
        return None
    if layout == "BT":  # [B,T,...]
        return mask.view(*mask.shape, *([1] * (x.dim() - 2)))
    if layout == "BFT":  # [B,F,T] (depthwise conv)
        return mask.view(mask.shape[0], 1, mask.shape[1])
    if layout == "REL":  # [1, 2T-1, ...] rel. positions T-1 .. -(T-1): keep distances below the longest real seq
        t = mask.shape[1]
        max_len = mask.sum(dim=1).max()
        dist = torch.arange(t - 1, -t, -1, device=x.device).abs()
        return (dist < max_len).view(1, 2 * t - 1, *([1] * (x.dim() - 2)))
    raise ValueError(layout)


def _minmax_observer_update(observer: torch_quant.observer.MinMaxObserver, x_orig: torch.Tensor, mask=None):
    """= MinMaxObserver.forward (torch 2.4-2.12) minus the numel()==0 early return; optional value mask"""
    x = x_orig.detach()
    x = x.to(observer.min_val.dtype)
    if mask is None:
        min_val_cur, max_val_cur = torch.aminmax(x)
    else:
        min_val_cur = torch.where(mask, x, float("inf")).amin()
        max_val_cur = torch.where(mask, x, float("-inf")).amax()
    min_val = torch.min(min_val_cur, observer.min_val)
    max_val = torch.max(max_val_cur, observer.max_val)
    observer.min_val.copy_(min_val)
    observer.max_val.copy_(max_val)


def fake_quant_per_tensor(x: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, qmin: int, qmax: int):
    """
    = torch.fake_quantize_per_tensor_affine with tensor qparams (whose aten op has no fake-tensor impl
    -> graph break): q = round(x * (1/scale)) + zp, out = (clamp(q) - zp) * scale, STE grad inside the range
    """
    with torch.no_grad():
        inv_scale = 1.0 / scale
        qval = torch.round(x * inv_scale) + zero_point
        mask = (qval >= qmin) & (qval <= qmax)
        out = (torch.clamp(qval, qmin, qmax) - zero_point) * scale
    if not x.requires_grad:
        return out
    return out + (x - x.detach()) * mask


class TraceableActivationQuantizer(ActivationQuantizer):
    observer_layout = None  # set per instance by make_traceable

    def forward(self, tensor: torch.Tensor):
        if self.training:
            _minmax_observer_update(self.observer, tensor, _observer_mask_for(tensor, self.observer_layout))
        scale, zero_point = _fast_qparams(
            self.observer.min_val,
            self.observer.max_val,
            self._quant_min_int,
            self._quant_max_int,
            self.observer.eps,
            self._symmetric,
        )
        with torch.autocast(device_type=tensor.device.type, enabled=False, dtype=torch.bfloat16):
            tensor = fake_quant_per_tensor(tensor.float(), scale, zero_point, self._quant_min_int, self._quant_max_int)
        return tensor


class TraceableWeightQuantizer(WeightQuantizer):
    def forward(self, tensor: torch.Tensor):
        if self.training:
            _minmax_observer_update(self.observer, tensor)
        scale, zero_point = _fast_qparams(
            self.observer.min_val,
            self.observer.max_val,
            self._quant_min_int,
            self._quant_max_int,
            self.observer.eps,
            self._symmetric,
        )
        return fake_quant_per_tensor(tensor, scale, zero_point, self._quant_min_int, self._quant_max_int)


class TraceableTiledWeightQuantizer(TiledWeightQuantizer):
    """v17 vectorized per-tile forward; the per-channel fake-quant op syncs (not capturable) -> plain ops"""

    def forward(self, tensor: torch.Tensor):
        smp = self.sub_matrix_precision
        num_rows, num_cols, ts = smp.num_row_tiles, smp.num_col_tiles, smp.tile_size
        flat = tensor.reshape(num_rows, ts, num_cols, ts).permute(0, 2, 1, 3).reshape(num_rows * num_cols, ts * ts)
        if self.training:
            mn, mx = torch.aminmax(flat.detach(), dim=1)
            torch.minimum(self._packed_min, mn, out=self._packed_min)
            torch.maximum(self._packed_max, mx, out=self._packed_max)
        min_neg = torch.clamp(self._packed_min, max=0.0)
        max_pos = torch.clamp(self._packed_max, min=0.0)
        if self._symmetric:
            max_pos = torch.maximum(-min_neg, max_pos)
            scales = torch.maximum(max_pos / self._half_ranges, self._eps)
            zps = self._zp_zeros
        else:
            scales = torch.maximum((max_pos - min_neg) / self._full_ranges, self._eps)
            zps = torch.clamp(self._qmins_f - torch.round(min_neg / scales), self._qmins_f, self._qmaxs_f).to(
                torch.int32
            )
        if len(self._groups) == 1:
            qmin, qmax, _ = self._groups[0]
            quantized = fake_quant_per_tensor(flat, scales[:, None], zps[:, None], qmin, qmax)
        else:
            reordered = flat[self._order]
            scales_r, zps_r = scales[self._order], zps[self._order]
            outs, start = [], 0
            for qmin, qmax, size in self._groups:
                sl = slice(start, start + size)
                outs.append(fake_quant_per_tensor(reordered[sl], scales_r[sl, None], zps_r[sl, None], qmin, qmax))
                start += size
            quantized = torch.cat(outs, dim=0)[self._inv_order]
        return (
            quantized.reshape(num_rows, num_cols, ts, ts).permute(0, 2, 1, 3).reshape(smp.out_features, smp.in_features)
        )


@torch.compiler.disable
def _rel_pos_attention_eager(m, q, k, value_seq, rel_pos_embeddings, mask, batch_dim_size, time_dim_size):
    """v17 attention core, kept out of torch.compile (Inductor fuses rel_shift + softmax into a very slow kernel)"""
    q_with_bias_u = q + m.pos_bias_u if m.with_pos_bias else q
    q_with_bias_v = q + m.pos_bias_v if m.with_pos_bias else q
    attn_ac = torch.einsum("bihf, bjhf -> bhij", q_with_bias_u, k)
    attn_bd = torch.einsum("bihf, ijhf -> bhij", q_with_bias_v, rel_pos_embeddings)
    attn_bd = m._rel_shift_bhij(attn_bd, k_len=time_dim_size)
    attn = attn_ac + attn_bd + mask
    attn_scaled = attn * (math.sqrt(1.0 / float(m.embed_dim_per_head)))
    attn_output_weights = m.att_weights_dropout(F.softmax(attn_scaled, dim=-1))
    v = value_seq.view(batch_dim_size, -1, m.num_heads, m.embed_dim_per_head)
    return torch.einsum("bhij, bjhf -> bihf", attn_output_weights, v).reshape(batch_dim_size, -1, m.embed_dim)


class CompileFriendlyMultiheadAttention(QuantizedMultiheadAttention):
    """v17 QuantizedMultiheadAttention.forward, same op order; only the attention core runs uncompiled"""

    def forward(self, input_tensor: torch.Tensor, sequence_mask: torch.Tensor) -> torch.Tensor:
        output_tensor = self.layernorm(input_tensor)
        time_dim_size = output_tensor.shape[1]
        batch_dim_size = output_tensor.shape[0]
        inv_sequence_mask = compat.logical_not(sequence_mask)
        # length-0 bucket dummies: no key mask (finite, unused rows) instead of an all -inf softmax row (NaN)
        inv_sequence_mask = inv_sequence_mask & sequence_mask.any(dim=1, keepdim=True)
        mask = (
            torch.zeros_like(inv_sequence_mask, dtype=input_tensor.dtype)
            .masked_fill(inv_sequence_mask, float("-inf"))
            .reshape(batch_dim_size, 1, 1, time_dim_size)
        )
        output_tensor = self.in_proj_in_quant(output_tensor)
        query_seq, key_seq, value_seq = self.qkv_proj(output_tensor).chunk(3, dim=-1)
        q = query_seq.view(batch_dim_size, -1, self.num_heads, self.embed_dim_per_head)
        k = key_seq.view(batch_dim_size, -1, self.num_heads, self.embed_dim_per_head)
        q = self.q_quantizer(q)
        k = self.k_quantizer(k)
        assert not self.learnable_pos_emb, "only the sinusoidal rel. pos. variant is used/supported here"
        rel_pos_embeddings = self._sinusoidal_pe(
            torch.arange(time_dim_size - 1, -time_dim_size, -1, device=input_tensor.device, dtype=torch.float32),
            self.pos_emb_dim,
        ).view(1, 2 * time_dim_size - 1, self.pos_emb_dim)
        rel_pos_embeddings = self.pos_emb_dropout(rel_pos_embeddings)
        rel_pos_embeddings = rel_pos_embeddings.unsqueeze(2)
        if self.cfg.with_linear_pos:
            rel_pos_embeddings = self.learn_emb_in_quant(rel_pos_embeddings)
        rel_pos_embeddings = self.linear_pos(rel_pos_embeddings)
        if self.cfg.with_linear_pos:
            rel_pos_embeddings = self.learn_emb_out_quant(rel_pos_embeddings)
        if self.separate_pos_emb_per_head:
            rel_pos_embeddings = rel_pos_embeddings.squeeze(2).reshape(
                *rel_pos_embeddings.shape[:2], -1, self.embed_dim_per_head
            )
        attn_output = _rel_pos_attention_eager(
            self, q, k, value_seq, rel_pos_embeddings, mask, batch_dim_size, time_dim_size
        )
        attn_output = self.out_proj_in_quant(attn_output)
        output_tensor = self.out_proj(attn_output)
        output_tensor = self.out_proj_out_quant(output_tensor)
        return self.dropout(output_tensor)


def _layout_for(name: str):
    if name.endswith(("dconv_1_in_quant", "dconv_1_out_quant")):
        return "BFT"
    if name.endswith(("learn_emb_in_quant", "learn_emb_out_quant")):
        return "REL"
    return "BT"


def make_traceable(model: torch.nn.Module) -> torch.nn.Module:
    """swap the quantizer / MHSA classes in place; only exact MinMaxObserver + per-tensor fast paths are supported"""
    for name, mod in model.named_modules():
        if type(mod) is ActivationQuantizer:
            assert mod._fast_path and type(mod.observer) is torch_quant.observer.MinMaxObserver, name
            mod.__class__ = TraceableActivationQuantizer
            mod.observer_layout = _layout_for(name)
        elif type(mod) is WeightQuantizer:
            assert type(mod.observer) is torch_quant.observer.MinMaxObserver, name
            mod.__class__ = TraceableWeightQuantizer
        elif type(mod) is QuantizedMultiheadAttention:
            mod.__class__ = CompileFriendlyMultiheadAttention
        elif type(mod) is TiledWeightQuantizer:
            assert mod._exact_tiling, "ragged tiling falls back to the per-tile python loop"
            mod.__class__ = TraceableTiledWeightQuantizer
    return model


def seed_tiled_quantizers(model: torch.nn.Module):
    """seed the packed per-tile state eagerly (else the first compiled call flips a python flag)"""
    for mod in model.modules():
        if isinstance(mod, TiledWeightQuantizer) and not mod._packed_seeded:
            mod._seed_packed_from_observers()

"""
compiled_v1 (v17 + traceable quantizers + compiled ff/mhsa/conv submodules) plus two speed options (2026-10-13):
- SDPA_ATTENTION: the rel-pos attention core runs through F.scaled_dot_product_attention with the rel-shifted
  pos term as additive bias (fused softmax + dropout), inside the compiled region. Same math as v17; differs
  only in float rounding and the attention-dropout random stream.
- CUDNN_BENCHMARK: torch.backends.cudnn.benchmark = True (conv algorithm choice only).
State dict = v17's; recognition uses the v17 module. Numbers: observations/training_speed_rf_port_observations.md
"""

import math

import torch
import torch._dynamo
import torch.nn.functional as F

from ..qat_0711.claude import memristor_v17_dynmic_prec as _v17
from ..qat_0711.claude.memristor_v17_dynmic_prec import *  # noqa: F401,F403
from ..graph_1006.traceable_quant_v1 import CompileFriendlyMultiheadAttention, make_traceable, seed_tiled_quantizers

# module-level switches; dev test configs override them before get_model is called
SDPA_ATTENTION = True
CUDNN_BENCHMARK = True


def _rel_pos_attention_sdpa(m, q, k, value_seq, rel_pos_embeddings, mask, batch_dim_size, time_dim_size):
    """= traceable_quant_v1._rel_pos_attention_eager: softmax((ac + rel_shift(bd) + mask) * s) @ v, dropout on probs"""
    scale = math.sqrt(1.0 / float(m.embed_dim_per_head))
    q_with_bias_u = q + m.pos_bias_u if m.with_pos_bias else q
    q_with_bias_v = q + m.pos_bias_v if m.with_pos_bias else q
    attn_bd = torch.einsum("bihf, ijhf -> bhij", q_with_bias_v, rel_pos_embeddings)
    attn_bd = m._rel_shift_bhij(attn_bd, k_len=time_dim_size)
    v = value_seq.view(batch_dim_size, -1, m.num_heads, m.embed_dim_per_head)
    out = F.scaled_dot_product_attention(
        q_with_bias_u.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=attn_bd * scale + mask,
        dropout_p=m.att_weights_dropout.p if m.training else 0.0,
        scale=scale,
    )  # [B, H, T, F']
    return out.transpose(1, 2).reshape(batch_dim_size, -1, m.embed_dim)


class SdpaMultiheadAttention(CompileFriendlyMultiheadAttention):
    """CompileFriendlyMultiheadAttention.forward with the attention core swapped (same op order otherwise)"""

    def forward(self, input_tensor: torch.Tensor, sequence_mask: torch.Tensor) -> torch.Tensor:
        output_tensor = self.layernorm(input_tensor)
        time_dim_size = output_tensor.shape[1]
        batch_dim_size = output_tensor.shape[0]
        inv_sequence_mask = torch.logical_not(sequence_mask)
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
        attn_output = _rel_pos_attention_sdpa(
            self, q, k, value_seq, rel_pos_embeddings, mask, batch_dim_size, time_dim_size
        )
        attn_output = self.out_proj_in_quant(attn_output)
        output_tensor = self.out_proj(attn_output)
        output_tensor = self.out_proj_out_quant(output_tensor)
        return self.dropout(output_tensor)


def make_sdpa(model: torch.nn.Module) -> torch.nn.Module:
    """after make_traceable: swap the attention class in place (state dict unchanged)"""
    for mod in model.modules():
        if type(mod) is CompileFriendlyMultiheadAttention:
            mod.__class__ = SdpaMultiheadAttention
    return model


class Model(_v17.Model):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        make_traceable(self)
        if SDPA_ATTENTION:
            make_sdpa(self)
        seed_tiled_quantizers(self)
        if CUDNN_BENCHMARK:
            torch.backends.cudnn.benchmark = True
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        for block in self.conformer.module_list:
            for sub in block.module_list:
                sub.compile(dynamic=True)


def train_step(*, model: Model, data, run_ctx, **kwargs):
    return _v17.train_step(model=model, data=data, run_ctx=run_ctx, **kwargs)

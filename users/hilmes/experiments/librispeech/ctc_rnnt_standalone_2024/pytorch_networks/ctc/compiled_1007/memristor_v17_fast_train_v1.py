"""
FROZEN copy (2026-10-16) of memristor_v17_fastest_v1.py for real trainings (fast_frontend study: rf4 / rf6); never edit
in place, sisyphus imports this file at every (re)start. Changes vs fastest_v1: varlen attention only in training on
CUDA >= sm80, otherwise RoPE SDPA with key mask on the mem-efficient/math kernels (recognition, prior, old GPUs).
Model gets its options via net_args["fast_opts"]; eval/recognition module: memristor_v17_fast_eval_v1 (no compile).
--- docstring of memristor_v17_fastest_v1 ---

Speed variants of v17 (INT8 QAT CTC conformer) for the "fastest training step" benchmark (2026-10-15), model changes
allowed. SPEED ONLY: no WER claims, the RoPE / 6x / no-att-dropout variants are different models (new state dicts).
All weight/activation quantizers stay (except those of the removed linear_pos in the RoPE variants).

fast_opts (dict, see FastModel):
  att:        "eager_relpos" (= compiled_v1), "sdpa_relpos" (= compiled_v2), "triton_relpos" (RETURNN Triton kernel,
              padded rows), "rope_sdpa", "rope_varlen" (flash varlen, packed), "rope_flex" (FlexAttention, pad mask)
  att_dropout: None = keep config value, else override
  subsample6: frontend pool1 (3,1) instead of (2,1) -> 6x time subsampling (VGG frontends only)
  frontend:   "vgg" (v17 VGG4LayerActFrontendV1), "vgg_cl" (same, channels_last convs),
              "rf" (native port of RF ConformerConvSubsample, Zeyer default; time strides from rf_strides)
  rf_strides: time strides of the 3 rf convs, (1, 2, 2) = 4x, (1, 3, 2) = 6x
  compile:    "none" | "sub" (every ff/mhsa/conv compiled, = compiled_v1) | "whole" | "whole_cg"
  compile_mode: torch.compile mode for "whole" (e.g. "max-autotune-no-cudagraphs")
  traceable:  swap in the traceable quantizers (needed for any compile)
  nosync:     sync-free step: CPU-computed masks/lengths (pinned, non_blocking), SpecAugment without H2D syncs,
              forward returns CPU encoder lengths (CTC needs no device->host copy)
  noquant:    DIAGNOSTIC ONLY, all quantizers identity (not a QAT model, used for the cost breakdown)
Numbers and rationale: observations/training_speed_rf_port_observations.md "Fastest-variant benchmark".
"""

import copy
import math
from typing import Optional

import torch
import torch._dynamo
import torch.nn.functional as F

from i6_models.parts.frontend.common import mask_pool

from ..qat_0711.claude import memristor_v17_dynmic_prec as _v17
from ..qat_0711.claude.memristor_v17_dynmic_prec import *  # noqa: F401,F403
from ..graph_1006 import traceable_quant_v1 as _tq
from ..graph_1006.traceable_quant_v1 import CompileFriendlyMultiheadAttention, make_traceable, seed_tiled_quantizers
from .memristor_v17_t212_compiled_v2 import SdpaMultiheadAttention

try:  # torch >= 2.5 / 2.10 (module-level imports: no import statements inside compiled code)
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
except ImportError:
    create_block_mask = flex_attention = None
try:
    from torch.nn.attention.varlen import varlen_attn
except ImportError:
    varlen_attn = None
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:
    SDPBackend = sdpa_kernel = None


def _varlen_usable(t: torch.Tensor, training: bool) -> bool:
    """flash varlen: training on CUDA >= sm80 with torch >= 2.10 only"""
    return training and varlen_attn is not None and t.is_cuda and torch.cuda.get_device_capability(t.device)[0] >= 8


def _sdpa_masked(q, k, v, mask, p):
    """[B,T,H,D] SDPA with bool key mask [B,T]; no cuDNN backend (it re-plans per shape)"""
    args = (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    kw = dict(attn_mask=mask[:, None, None, :], dropout_p=p)
    if sdpa_kernel is None or torch.compiler.is_compiling():
        return F.scaled_dot_product_attention(*args, **kw).transpose(1, 2)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        return F.scaled_dot_product_attention(*args, **kw).transpose(1, 2)

DEFAULT_OPTS = dict(
    att="eager_relpos", att_dropout=None, subsample6=False, compile="sub", compile_mode=None, traceable=True,
    noquant=False, nosync=False, frontend="vgg", rf_strides=(1, 2, 2),
)
PROFILE = {"on": False}  # bench profiling: record_function ranges in the eager glue (blocks, features, specaug)
_TRITON = {}  # lazily imported RETURNN rel_pos_att_triton module (CUDA + triton only)


TRITON_FILE = "/work/asr4/hilmes/dev/returnn_main_5f17c326/returnn/torch/util/rel_pos_att_triton.py"


def _triton_mod():
    """load the kernel file by path (imports only torch + triton), so MiniReturnn can stay the returnn package"""
    if "m" not in _TRITON:
        import importlib.util

        import sys

        spec = importlib.util.spec_from_file_location("rel_pos_att_triton_returnn_main", TRITON_FILE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dynamo re-imports functions' modules by name
        spec.loader.exec_module(mod)
        _TRITON["m"] = mod
    return _TRITON["m"]


def _amp_dtype(value_seq: torch.Tensor) -> torch.dtype:
    """attention-core dtype = dtype of the qkv projection output (bf16 under autocast, as einsum/SDPA would use)"""
    return value_seq.dtype


# ---------------------------------------------------------------- Triton rel-pos core (behaviour-preserving)


def _rel_pos_attention_triton(m, q, k, value_seq, rel_pos_embeddings, seq_lens, batch_dim_size, time_dim_size):
    """= _rel_pos_attention_eager via RETURNN's fused-bd Triton kernel on the padded batch (rows b*T + i)"""
    B, T, H, D = batch_dim_size, time_dim_size, m.num_heads, m.embed_dim_per_head
    dt = _amp_dtype(value_seq)
    scale = 1.0 / math.sqrt(D)
    qu = (q + m.pos_bias_u if m.with_pos_bias else q).to(dt).reshape(B * T, H, D)
    qv = (q + m.pos_bias_v if m.with_pos_bias else q).to(dt).reshape(B * T, H, D)
    kk = k.to(dt).reshape(B * T, H, D)
    vv = value_seq.to(dt).reshape(B * T, H, D)
    pos = rel_pos_embeddings.reshape(2 * T - 1, H, D).to(dt)  # positions T-1 .. -(T-1), kernel: center + j - i
    starts = torch.arange(B, device=q.device, dtype=torch.int32) * T
    p = m.att_weights_dropout.p if m.training else 0.0
    seed = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=q.device)
    out = _triton_mod().rel_pos_att_varlen_fused_bd(
        qu, kk, vv, qv, pos, starts, seq_lens, T, dropout_p=p, seed=seed, bd_scale=scale, scale=scale
    )
    return out.reshape(B, T, m.embed_dim)


class TritonRelPosMultiheadAttention(CompileFriendlyMultiheadAttention):
    """SdpaMultiheadAttention.forward with the core swapped for the Triton kernel (same params / state dict)"""

    def forward(self, input_tensor: torch.Tensor, sequence_mask: torch.Tensor, att_ctx=None) -> torch.Tensor:
        output_tensor = self.layernorm(input_tensor)
        time_dim_size = output_tensor.shape[1]
        batch_dim_size = output_tensor.shape[0]
        seq_lens = sequence_mask.sum(dim=1, dtype=torch.int32)
        output_tensor = self.in_proj_in_quant(output_tensor)
        query_seq, key_seq, value_seq = self.qkv_proj(output_tensor).chunk(3, dim=-1)
        q = query_seq.view(batch_dim_size, -1, self.num_heads, self.embed_dim_per_head)
        k = key_seq.view(batch_dim_size, -1, self.num_heads, self.embed_dim_per_head)
        q = self.q_quantizer(q)
        k = self.k_quantizer(k)
        assert not self.learnable_pos_emb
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
        assert self.separate_pos_emb_per_head
        rel_pos_embeddings = rel_pos_embeddings.squeeze(2).reshape(
            *rel_pos_embeddings.shape[:2], -1, self.embed_dim_per_head
        )
        attn_output = _rel_pos_attention_triton(
            self, q, k, value_seq, rel_pos_embeddings, seq_lens, batch_dim_size, time_dim_size
        )
        attn_output = self.out_proj_in_quant(attn_output)
        output_tensor = self.out_proj(attn_output)
        output_tensor = self.out_proj_out_quant(output_tensor)
        return self.dropout(output_tensor)


class SdpaRelPosMultiheadAttention(SdpaMultiheadAttention):
    """compiled_v2 SDPA core; only accepts (and ignores) att_ctx"""

    def forward(self, input_tensor, sequence_mask, att_ctx=None):
        return super().forward(input_tensor, sequence_mask)


class EagerRelPosMultiheadAttention(CompileFriendlyMultiheadAttention):
    """compiled_v1 core; only accepts (and ignores) att_ctx"""

    def forward(self, input_tensor, sequence_mask, att_ctx=None):
        return super().forward(input_tensor, sequence_mask)


# ---------------------------------------------------------------- RoPE attention (model change)


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    """rotary position embedding on [B, T, H, D] (rotate-half layout, base 10000), computed in fp32"""
    t, d = x.shape[1], x.shape[-1]
    inv_freq = 1.0 / (10000 ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    ang = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * inv_freq[None, :]  # [T, D/2]
    cos, sin = ang.cos()[None, :, None, :], ang.sin()[None, :, None, :]
    x = x.float()
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


_FLEX = {"lens": None}


def _flex_pad_mask(b, h, q_idx, kv_idx):
    """fixed module-level mask_mod (no per-step closure -> no dynamo guard failure); reads the lens buffer"""
    return kv_idx < _FLEX["lens"][b]


class RopeMultiheadAttention(CompileFriendlyMultiheadAttention):
    """
    v17 MHSA without Transformer-XL rel. pos. (no linear_pos / pos_bias_u/v): q, k rotated after their quantizers.
    Core: SDPA with key padding mask ("sdpa"), flash varlen on packed rows ("varlen") or FlexAttention ("flex").
    """

    att_impl = "sdpa"

    def forward(self, input_tensor: torch.Tensor, sequence_mask: torch.Tensor, att_ctx=None) -> torch.Tensor:
        x = self.layernorm(input_tensor)
        B, T = x.shape[0], x.shape[1]
        H, D = self.num_heads, self.embed_dim_per_head
        x = self.in_proj_in_quant(x)
        query_seq, key_seq, value_seq = self.qkv_proj(x).chunk(3, dim=-1)
        q = self.q_quantizer(query_seq.view(B, T, H, D))
        k = self.k_quantizer(key_seq.view(B, T, H, D))
        dt = _amp_dtype(value_seq)
        q, k = apply_rope(q).to(dt), apply_rope(k).to(dt)
        v = value_seq.reshape(B, T, H, D).to(dt)
        p = self.att_weights_dropout.p if self.training else 0.0
        impl = self.att_impl
        if impl == "varlen" and (att_ctx is None or not self.training):
            impl = "sdpa"  # recognition / prior / pre-Ampere (make_att_ctx gives None): same math, padded batch
        if impl == "sdpa":
            mask = sequence_mask | ~sequence_mask.any(dim=1, keepdim=True)  # all-pad dummies: no key mask
            out = _sdpa_masked(q, k, v, mask, p)
        elif impl == "varlen":
            assert p == 0.0, "flash varlen has no dropout"
            idx, cu, max_len = att_ctx["idx"], att_ctx["cu"], att_ctx["max_len"]
            qp = q.reshape(B * T, H, D).index_select(0, idx)
            kp = k.reshape(B * T, H, D).index_select(0, idx)
            vp = v.reshape(B * T, H, D).index_select(0, idx)
            o = varlen_attn(qp, kp, vp, cu, cu, max_len, max_len)
            out = o.new_zeros(B * T, H, D).index_copy(0, idx, o)
        elif self.att_impl == "flex":
            assert p == 0.0, "FlexAttention has no dropout"
            out = flex_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), block_mask=att_ctx["block_mask"]
            ).transpose(1, 2)
        else:
            raise ValueError(self.att_impl)
        out = out.reshape(B, T, self.embed_dim)
        out = self.out_proj_in_quant(out)
        out = self.out_proj(out)
        out = self.out_proj_out_quant(out)
        return self.dropout(out)


def _to_rope(mod: CompileFriendlyMultiheadAttention, impl: str):
    mod.__class__ = RopeMultiheadAttention
    mod.att_impl = impl
    for name in ["linear_pos", "learn_emb_in_quant", "learn_emb_out_quant"]:
        if hasattr(mod, name):
            delattr(mod, name)
    mod.pos_bias_u = None
    mod.pos_bias_v = None


# ---------------------------------------------------------------- block / encoder passing att_ctx


class _NoQuant(torch.nn.Module):
    """DIAGNOSTIC: identity in place of a quantizer"""

    def forward(self, tensor):
        return tensor


class FastMHSAWrapper(_v17.ConformerMHSAQuant):
    def forward(self, input_tensor, sequence_mask, att_ctx=None):
        return self.mhsa(input_tensor, sequence_mask=sequence_mask, att_ctx=att_ctx)


def _range(name):
    import contextlib

    return torch.profiler.record_function(name) if PROFILE["on"] else contextlib.nullcontext()


class FastBlock(_v17.ConformerBlockQuant):
    def forward(self, x, /, sequence_mask, att_ctx=None):
        for scale, module in zip(self.scales, self.module_list):
            if isinstance(module, _v17.ConformerMHSAQuant):
                with _range("cat:mhsa"):
                    x = scale * module(x, sequence_mask, att_ctx) + x
            elif isinstance(module, _v17.ConformerConvolutionQuant):
                with _range("cat:conv"):
                    x = scale * module(x) + x
            else:
                with _range("cat:ff"):
                    x = scale * module(x) + x
        with _range("cat:block_ln"):
            return self.final_layer_norm(x)


class FastEncoder(_v17.ConformerEncoderQuant):
    fixed_return_layers = None  # set by FastModel: under dynamic whole-encoder compile a list arg came back empty

    def forward(self, data_tensor, sequence_mask, return_layers=None, att_ctx=None):
        if self.fixed_return_layers is not None:
            return_layers = self.fixed_return_layers
        if return_layers is None:
            return_layers = [len(self.module_list) - 1]
        with _range("cat:frontend"):
            x, sequence_mask = self.frontend(data_tensor, sequence_mask)
        blocks = getattr(self, "_blocks_compiled", None)
        if blocks is not None:  # all blocks in one compiled graph (frontend stays eager)
            assert tuple(return_layers) == (len(self.module_list) - 1,), return_layers
            return [blocks(x, sequence_mask, att_ctx)], sequence_mask
        outputs = []
        for i in range(max(return_layers) + 1):
            x = self.module_list[i](x, sequence_mask, att_ctx)
            if i in return_layers:
                outputs.append(x)
        return outputs, sequence_mask

    def blocks_forward(self, x, sequence_mask, att_ctx=None):
        for block in self.module_list:
            x = block(x, sequence_mask, att_ctx)
        return x


# ---------------------------------------------------------------- sync-free helpers


def _h2d(t: torch.Tensor, device) -> torch.Tensor:
    """CPU -> device without a stream sync (pinned + non_blocking)"""
    if device.type != "cuda":
        return t.to(device)
    return t.pin_memory().to(device, non_blocking=True)


def _mask_nosync(tensor, batch_axis, axis, pos, max_len):
    """= i6_models specaugment._mask without the per-call H2D tensor (clamp instead of min with a host tensor)"""
    batch_dim_size, mask_dim_size = tensor.shape[batch_axis], tensor.shape[axis]
    mask_len = torch.randint(1, max_len + 1, (batch_dim_size,), dtype=torch.int32, device=tensor.device)
    end_pos = torch.clamp(pos + mask_len, max=mask_dim_size)
    idxs = torch.arange(0, mask_dim_size, device=tensor.device).unsqueeze(0)
    mask = (idxs >= pos.unsqueeze(1)) & (idxs < end_pos.unsqueeze(1))
    if batch_axis > axis:
        mask = mask.transpose(0, 1)
    mask = torch.reshape(mask, [tensor.shape[i] if i in (batch_axis, axis) else 1 for i in range(tensor.ndim)])
    return torch.where(mask, 0.0, tensor)


def _random_mask_nosync(tensor, batch_axis, axis, min_num, max_num, max_len):
    """= i6_models specaugment._random_mask, mask counts drawn on CPU and copied pinned/non_blocking"""
    batch_dim_size = tensor.shape[batch_axis]
    max_num = max(max_num, min_num)
    num_masks = torch.randint(min_num, max_num + 1, size=(batch_dim_size,), device="cpu")
    max_num_masks = int(num_masks.max())
    z = torch.rand((batch_dim_size, tensor.shape[axis]), device=tensor.device)
    _, indices = torch.topk(z, max_num_masks, dim=1)
    shape = [1] * batch_axis + [batch_dim_size] + [1] * (tensor.dim() - batch_axis - 1)
    num_masks = _h2d(num_masks.reshape(shape), tensor.device)
    for i in range(max_num_masks):
        tensor = torch.where(i < num_masks, _mask_nosync(tensor, batch_axis, axis, indices[:, i], max_len), tensor)
    return tensor


def specaugment_by_length_nosync(
    audio_features, *, time_min_num_masks, time_max_mask_per_n_frames, time_mask_max_size, freq_min_num_masks,
    freq_max_num_masks, freq_mask_max_size,
):
    """= specaugment_v1_by_length (same distribution, other random stream), no host syncs"""
    t_max = max(audio_features.size(1) // time_max_mask_per_n_frames, time_min_num_masks)
    x = _random_mask_nosync(audio_features, 0, 1, time_min_num_masks, t_max, time_mask_max_size)
    return _random_mask_nosync(x, 0, 2, freq_min_num_masks, freq_max_num_masks, freq_mask_max_size)


# ---------------------------------------------------------------- RF ConformerConvSubsample port (frontend)


def _same_pad(t_len: int, k: int, s: int):
    """RF torch backend "same" padding: total k-1-(T-1)%s, left half floor -> out len ceil(T/s)"""
    pad = k - 1 - (t_len - 1) % s
    return pad // 2, pad - pad // 2


class RfConvSubsampleFrontend(torch.nn.Module):
    """
    = returnn.frontend.encoder.conformer.ConformerConvSubsample with Zeyer's default (users/zeyer/nn_rf/frontend.py):
    conv 1->32 (3x3), relu, maxpool (1,2) over freq, conv 32->64, relu, conv 64->64, relu, merge (F', C), linear -> D.
    Every conv masks its input to 0 beyond the seq len (RF use_mask); seq lens shrink as ceil(L/s), mask = mask[:, ::s].
    """

    def __init__(self, in_features: int, out_features: int, time_strides=(1, 2, 2), channels=(32, 64, 64)):
        super().__init__()
        self.time_strides = tuple(time_strides)
        chans = (1,) + tuple(channels)
        self.convs = torch.nn.ModuleList(
            [torch.nn.Conv2d(chans[i], chans[i + 1], kernel_size=(3, 3), stride=(s, 1)) for i, s in enumerate(time_strides)]
        )
        self.freq_out = -(-in_features // 2)  # pool (1,2) "same" over freq
        self.linear = torch.nn.Linear(self.freq_out * channels[-1], out_features)

    @staticmethod
    def out_mask(mask: torch.Tensor, time_strides) -> torch.Tensor:
        """[B,T] prefix mask -> encoder mask (works on CPU and device, no sync)"""
        for s in time_strides:
            mask = mask[:, ::s]
        return mask

    def forward(self, tensor: torch.Tensor, sequence_mask: torch.Tensor):
        x = tensor[:, None]  # [B,1,T,F]
        mask = sequence_mask
        for i, (conv, s) in enumerate(zip(self.convs, self.time_strides)):
            x = x * mask[:, None, :, None].to(x.dtype)
            t_l, t_r = _same_pad(x.shape[2], 3, s)
            x = torch.relu(conv(F.pad(x, (1, 1, t_l, t_r))))
            mask = mask[:, ::s]
            if i == 0:
                f = x.shape[3]
                x = F.max_pool2d(x, kernel_size=(1, 2), stride=(1, 2), padding=0, ceil_mode=f % 2 == 1)
        b, c, t, f = x.shape
        x = x.permute(0, 2, 3, 1).reshape(b, t, f * c)  # RF merge_dims order (F', C)
        return self.linear(x), mask


# ---------------------------------------------------------------- model


class FastModel(_v17.Model):
    def __init__(self, model_config_dict, fast_opts: Optional[dict] = None, **kwargs):
        opts = dict(DEFAULT_OPTS, **(fast_opts or {}))
        self.fast_opts = opts
        mcd = copy.deepcopy(model_config_dict)
        if opts["subsample6"]:
            fc = mcd["frontend_config"]
            fc["pool1_kernel_size"], fc["pool1_stride"] = (3, 1), (3, 1)
        if opts["att_dropout"] is not None:
            mcd["att_weights_dropout"] = opts["att_dropout"]
        super().__init__(model_config_dict=mcd, **kwargs)
        if opts["frontend"] == "rf":  # same attribute name -> stays excluded from the memristor conversion
            self.conformer.frontend = RfConvSubsampleFrontend(
                mcd["frontend_config"]["in_features"], self.train_config.conformer_size, opts["rf_strides"]
            )
        elif opts["frontend"] == "vgg_cl":
            self.conformer.frontend.to(memory_format=torch.channels_last)
        else:
            assert opts["frontend"] == "vgg", opts["frontend"]
        self.conformer.__class__ = FastEncoder
        self.conformer.fixed_return_layers = tuple(self.return_layers)
        for block in self.conformer.module_list:
            block.__class__ = FastBlock
        if opts["traceable"] or opts["compile"] != "none":
            make_traceable(self)
            seed_tiled_quantizers(self)
        att = opts["att"]
        if att == "triton_relpos" and torch.cuda.is_available():
            _triton_mod()  # load (and register the custom ops) outside any compiled region
        for mod in list(self.modules()):
            if isinstance(mod, _v17.ConformerMHSAQuant):
                mod.__class__ = FastMHSAWrapper
            if isinstance(mod, _v17.QuantizedMultiheadAttention):
                if att == "eager_relpos":
                    mod.__class__ = EagerRelPosMultiheadAttention
                elif att == "sdpa_relpos":
                    mod.__class__ = SdpaRelPosMultiheadAttention
                elif att == "triton_relpos":
                    mod.__class__ = TritonRelPosMultiheadAttention
                elif att.startswith("rope_"):
                    _to_rope(mod, att[len("rope_"):])
                else:
                    raise ValueError(att)
        if opts["noquant"]:
            self._strip_quantizers()
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        if opts["compile"] == "sub":
            for block in self.conformer.module_list:
                for sub in block.module_list:
                    sub.compile(dynamic=True)
        elif opts["compile"] in ("whole", "whole_cg"):
            mode = "reduce-overhead" if opts["compile"] == "whole_cg" else opts["compile_mode"]
            # self.conformer.compile(dynamic=True, mode=mode)  # until 2026-10-16: empty output list / Inductor errors
            self.conformer._blocks_compiled = torch.compile(self.conformer.blocks_forward, dynamic=True, mode=mode)

    def _strip_quantizers(self):
        for parent in list(self.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, (_v17.ActivationQuantizer,)):
                    setattr(parent, name, _NoQuant())
                elif name == "weight_quantizer":
                    setattr(parent, name, _NoQuant())

    def encoder_lengths_cpu(self, raw_audio_len: torch.Tensor, n_samples: int):
        """(enc. frame lengths [B] int64, padded enc. frames T) on CPU, same pooling as the frontend (no sync)"""
        fe = self.feature_extraction
        t_feat = (n_samples - fe.n_fft) // fe.hop_length + 1
        flen = (raw_audio_len.cpu().long() - fe.n_fft) // fe.hop_length + 1
        mask = torch.arange(t_feat)[None, :] < flen[:, None]
        front = self.conformer.frontend
        if isinstance(front, RfConvSubsampleFrontend):
            mask = front.out_mask(mask, front.time_strides)
        else:
            for pool in [front.pool1, front.pool2]:
                mask = mask_pool(mask, kernel_size=pool.kernel_size[0], stride=pool.stride[0], padding=pool.padding[0])
        return mask.sum(1), mask.shape[1]

    def make_att_ctx(self, raw_audio_len: torch.Tensor, n_samples: int, device):
        att = self.fast_opts["att"]
        if att not in ("rope_varlen", "rope_flex"):
            return None
        if att == "rope_varlen" and not _varlen_usable(torch.empty(0, device=device), self.training):
            return None
        lens, t = self.encoder_lengths_cpu(raw_audio_len, n_samples)
        b = lens.shape[0]
        if att == "rope_varlen":
            idx = torch.cat([i * t + torch.arange(int(n)) for i, n in enumerate(lens.tolist())])
            cu = torch.zeros(b + 1, dtype=torch.int32)
            cu[1:] = torch.cumsum(lens, 0).to(torch.int32)
            return {"idx": _h2d(idx, device), "cu": _h2d(cu, device), "max_len": int(lens.max())}
        _FLEX["lens"] = _h2d(lens.to(torch.int32), device)
        return {"block_mask": create_block_mask(_flex_pad_mask, b, None, t, t, device=device)}

    def forward(self, raw_audio: torch.Tensor, raw_audio_len: torch.Tensor):
        squeezed_features = torch.squeeze(raw_audio, dim=-1)
        nosync = self.fast_opts["nosync"]
        with torch.no_grad(), _range("cat:features_specaug"):
            audio_features, audio_features_len = self.feature_extraction(squeezed_features, raw_audio_len)
            run_ctx = _v17.get_run_ctx()
            if self.training and run_ctx.epoch >= self.specaug_start_epoch:
                audio_features = (specaugment_by_length_nosync if nosync else _v17.specaugment_v1_by_length)(
                    audio_features,
                    time_min_num_masks=2,
                    time_max_mask_per_n_frames=self.train_config.specaug_config.repeat_per_n_frames,
                    time_mask_max_size=self.train_config.specaug_config.max_dim_time,
                    freq_min_num_masks=2,
                    freq_mask_max_size=self.train_config.specaug_config.max_dim_feat,
                    freq_max_num_masks=self.train_config.specaug_config.num_repeat_feat,
                )
        if nosync:
            t = audio_features.shape[1]
            mask = _h2d(torch.arange(t)[None, :] < audio_features_len.cpu()[:, None], raw_audio.device)
            enc_len_cpu, _ = self.encoder_lengths_cpu(raw_audio_len, raw_audio.shape[1])
        else:
            mask = _v17.mask_tensor(audio_features, audio_features_len)
        att_ctx = self.make_att_ctx(raw_audio_len, raw_audio.shape[1], raw_audio.device)
        conformer_out_layers, out_mask = self.conformer(
            audio_features, mask, return_layers=self.return_layers, att_ctx=att_ctx
        )
        log_probs_list = []
        for i, (out_layer, scale) in enumerate(zip(conformer_out_layers, self.scales)):
            if scale == 0.0:
                continue
            logits = self.final_linear[i](self.final_dropout(out_layer))
            log_probs_list.append(torch.log_softmax(logits, dim=2))
        if nosync:
            return log_probs_list, enc_len_cpu
        return log_probs_list, torch.sum(out_mask, dim=1)


Model = FastModel


def train_step(*, model: FastModel, data, run_ctx, **kwargs):
    return _v17.train_step(model=model, data=data, run_ctx=run_ctx, **kwargs)

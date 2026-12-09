"""
v15 + ADC rounding in training (2026-12-01, greedy degradation study).

The device rounds the column current of every bit plane and every 128-input tile before the 2^bit weighted
sum (TiledMemristorLinear / MemristorConv1d). This module adds exactly that rounding error to the output of
every layer that is put on the crossbar, with a straight-through gradient (the error is a detached constant,
gradients are those of the plain v15 layer). Ideal cells are assumed (on = 1, off = 0).

Wrapper around memristor_v15: no parameters added, checkpoints are plain v15 checkpoints, so recognition,
prior and conversion use memristor_v15 unchanged. Settings come as the extra net arg `adc_train_config`.
Local check: test_memristor_v15_adc.py
"""
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from ..memristor_v15 import (  # noqa: F401 (re-exported entry points)
    Model as _BaseModel,
    ConformerPositionwiseFeedForwardQuant,
    ConformerConvolutionQuant,
    train_step,
    prior_init_hook,
    prior_finish_hook,
    prior_step,
)
from ..memristor_v15_modules import LinearQuant, Conv1dQuant, QuantizedMultiheadAttention


@dataclass
class AdcTrainConfig:
    """
    ADC as in recognition (DacAdcHardwareSettings): step 2^-precision, clip at +-2^(range - 1)

    :param top_planes: only the top-k bit planes are rounded (None = all); the top 3 carry 98 % of the variance
    """

    input_bits: int = 8
    output_precision_bits: int = 4
    output_range_bits: int = 4
    posenc_output_precision_bits: int = 1
    posenc_output_range_bits: int = 7
    tile_inputs: int = 128
    top_planes: Optional[int] = None


def _dac(x: torch.Tensor, input_bits: int) -> torch.Tensor:
    """DacAdcPair.dac without the voltage factor: grid 2^-(bits-1), clip at +-1"""
    levels = 2 ** (input_bits - 1)
    return torch.clamp(torch.round(x * levels), -levels, levels) / levels


def _adc_error(s: torch.Tensor, precision_bits: int, range_bits: int) -> torch.Tensor:
    """DacAdcPair.adc(s) - s"""
    adc_max = 2 ** (precision_bits + range_bits - 1)
    # q = torch.clamp(torch.round(s * 2**precision_bits), -adc_max, adc_max).div_(2**precision_bits)  # 3 passes
    q = torch.fake_quantize_per_tensor_affine(s, 1 / 2**precision_bits, 0, -adc_max, adc_max)
    return q.sub_(s)


def _planes(w_int: torch.Tensor, weight_precision: int, top_planes: Optional[int]):
    """yields (bit, signed 0/1 plane) from the top plane down, as init_from_linear_quant splits them"""
    sign = torch.sign(w_int)
    mag = torch.abs(w_int).to(torch.int32)
    bits = list(reversed(range(weight_precision - 1)))
    for bit in bits if top_planes is None else bits[:top_planes]:
        yield bit, ((mag >> bit) & 1).to(w_int.dtype) * sign


def linear_adc_error(xd, w_int, weight_precision, precision_bits, range_bits, tile_inputs=128, top_planes=None):
    """
    :param xd: DAC output [..., in] (unit range)
    :param w_int: integer weights [out, in]
    :return: device sum minus exact sum [..., out], in integer-weight x unit-input units
    """
    out_features, in_features = w_int.shape
    num_tiles = (in_features + tile_inputs - 1) // tile_inputs
    pad = num_tiles * tile_inputs - in_features
    x = F.pad(xd.reshape(-1, in_features), (0, pad)).view(-1, num_tiles, tile_inputs).transpose(0, 1)
    err = xd.new_zeros((x.shape[1], out_features))
    for bit, plane in _planes(w_int, weight_precision, top_planes):
        plane = F.pad(plane, (0, pad)).view(out_features, num_tiles, tile_inputs).permute(1, 2, 0)
        s = torch.bmm(x, plane)  # [tiles, N, out], one ADC per tile and output
        err.add_(_adc_error(s, precision_bits, range_bits).sum(dim=0), alpha=float(2**bit))
    return err.view(*xd.shape[:-1], out_features)


def conv1d_adc_error(xd, w_int, weight_precision, precision_bits, range_bits, stride, padding, dilation, groups,
                     top_planes=None):
    """as linear_adc_error for MemristorConv1d (one ADC per output channel and frame); xd [B, F, T]"""
    err = None
    for bit, plane in _planes(w_int, weight_precision, top_planes):
        s = F.conv1d(xd, plane, None, stride, padding, dilation, groups)
        e = _adc_error(s, precision_bits, range_bits).mul_(float(2**bit))
        err = e if err is None else err.add_(e)
    return err


def _make_hook(act_quant, cfg: AdcTrainConfig, precision_bits: int, range_bits: int):
    """forward hook for a LinearQuant / Conv1dQuant fed by act_quant (closure: no submodule registered)"""

    def hook(module, inputs, output):
        if not module.training:
            return None
        x = inputs[0]
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            weight_precision = int(module.weight_bit_prec)
            assert weight_precision == module.weight_bit_prec, "integer weight precisions only"
            w_quant = module.weight_quantizer
            w_scale = w_quant.scale.float()
            a_range = act_quant.scale.float() * int(act_quant.quant_max)  # = 1 / device input_factor
            w_int = torch.clamp(torch.round(module.weight.float() / w_scale), int(w_quant.quant_min), int(w_quant.quant_max))
            xd = _dac(x.float() / a_range, cfg.input_bits)
            if isinstance(module, Conv1dQuant):
                err = conv1d_adc_error(
                    xd, w_int, weight_precision, precision_bits, range_bits,
                    module.stride, module.padding, module.dilation, module.groups, cfg.top_planes,
                )
            else:
                err = linear_adc_error(
                    xd, w_int, weight_precision, precision_bits, range_bits, cfg.tile_inputs, cfg.top_planes
                )
            delta = err * (w_scale * a_range)  # device output_factor
        return output.float() + delta

    return hook


def attach_adc_emulation(model: torch.nn.Module, cfg: AdcTrainConfig) -> int:
    """registers the hooks on every (input quantizer, layer) pair that prep_quant puts on the crossbar"""
    main = (cfg.output_precision_bits, cfg.output_range_bits)
    posenc = (cfg.posenc_output_precision_bits, cfg.posenc_output_range_bits)
    pairs = []
    for module in model.modules():
        if isinstance(module, ConformerPositionwiseFeedForwardQuant):
            pairs += [(module.lin_1_in_quant, module.linear_ff, main), (module.lin_2_in_quant, module.linear_out, main)]
        elif isinstance(module, ConformerConvolutionQuant):
            pairs += [
                (module.pconv_1_in_quant, module.pointwise_conv1, main),
                (module.dconv_1_in_quant, module.depthwise_conv, main),
                (module.pconv_2_in_quant, module.pointwise_conv2, main),
            ]
        elif isinstance(module, QuantizedMultiheadAttention):
            pairs += [(module.in_proj_in_quant, module.qkv_proj, main), (module.out_proj_in_quant, module.out_proj, main)]
            if module.cfg.with_linear_pos:
                pairs.append((module.learn_emb_in_quant, module.linear_pos, posenc))
    for act_quant, layer, (precision_bits, range_bits) in pairs:
        assert isinstance(layer, (LinearQuant, Conv1dQuant)), type(layer)
        layer.register_forward_hook(_make_hook(act_quant, cfg, precision_bits, range_bits))
    return len(pairs)


class Model(_BaseModel):
    def __init__(self, model_config_dict, adc_train_config=None, **kwargs):
        super().__init__(model_config_dict, **kwargs)
        assert self.train_config.quantize_output is False, "final linear on the crossbar is not covered"
        self.adc_train_config = AdcTrainConfig(**(adc_train_config or {}))
        num_layers = attach_adc_emulation(self, self.adc_train_config)
        print(f"ADC emulation in training on {num_layers} layers: {self.adc_train_config}")

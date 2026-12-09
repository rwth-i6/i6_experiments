"""
v4 adds num cycles
v5 adds Conv
v6 adds option for noise to weights for Linear
v7 adds option for cycle correction
v8 adds positional encodings to MHSA
v9 fixed quantize output errors
v10 splits forward and init
v11 adds option for separate dac for pos encs
split from the mainline into quant_front
v2 fixes the module list
v3 adds frontend options: quant after activation (unsigned), weight range clipping, ReLU6
v4 adds encoder_weight_clip_std: the same weight range clipping for the encoder ff/mhsa/conv layers
"""

import math

import numpy as np
import torch
from torch import nn
import copy
from typing import Tuple, Optional, List

from i6_models.parts.conformer.norm import LayerNormNC
from i6_models.config import ModuleFactoryV1
from i6_models.parts.frontend.common import get_same_padding, mask_pool, calculate_output_dim
from i6_models.util import compat

from i6_models.primitives.specaugment import specaugment_v1_by_length
from i6_models.primitives.feature_extraction import LogMelFeatureExtractionV1

from returnn.torch.context import get_run_ctx

from .memristor_quant_front_v4_cfg import (
    QuantModelTrainConfigV11,
    ConformerPositionwiseFeedForwardQuantV4Config,
    QuantizedConformerMHSARelPosV1Config,
    ConformerConvolutionQuantV4Config,
    ConformerBlockQuantV1Config,
    ConformerEncoderQuantV1Config,
    VGG4LayerActFrontendV1Config,
)
from .memristor_quant_front_v4_modules import LinearQuant, ActivationQuantizer, QuantizedMultiheadAttention, Conv1dQuant, Conv2dQuant
from torch.nn.quantized._reference.modules import Linear, Conv1d

# from lovely_tensors import monkey_patch

class QuantVGG4LayerActFrontendV1(nn.Module):
    """
    Convolutional Front-End

    The frond-end utilizes convolutional and pooling layers, as well as activation functions
    to transform a feature vector, typically Log-Mel or Gammatone for audio, into an intermediate
    representation.

    Structure of the front-end:
      - Conv
      - Conv
      - Activation
      - Pool
      - Conv
      - Conv
      - Activation
      - Pool

    Uses explicit padding for ONNX exportability, see:
    https://github.com/pytorch/pytorch/issues/68880
    """

    def __init__(self, model_cfg: VGG4LayerActFrontendV1Config):
        """
        :param model_cfg: model configuration for this module
        """
        super().__init__()

        model_cfg.check_valid()

        self.cfg = model_cfg

        conv_padding = (
            model_cfg.conv_padding
            if model_cfg.conv_padding is not None
            else get_same_padding(model_cfg.conv_kernel_size)
        )
        pool1_padding = model_cfg.pool1_padding if model_cfg.pool1_padding is not None else (0, 0)
        pool2_padding = model_cfg.pool2_padding if model_cfg.pool2_padding is not None else (0, 0)

        self.conv1 = Conv2dQuant(
            in_channels=1,
            out_channels=model_cfg.conv1_channels,
            kernel_size=model_cfg.conv_kernel_size,
            padding=conv_padding,
            bias=True,
            stride=1,
            dilation=1,
            groups=1,
            weight_bit_prec=model_cfg.weight_bit_prec,
            weight_quant_dtype=model_cfg.weight_quant_dtype,
            weight_quant_method=model_cfg.weight_quant_method,
            weight_clip_std=model_cfg.weight_clip_std,
        )
        self.conv_1_in_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=model_cfg.activation_quant_dtype,
            method=model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )
        self.conv_1_out_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=model_cfg.activation_quant_dtype,
            method=model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )


        self.conv2 = Conv2dQuant(
            in_channels=model_cfg.conv1_channels,
            out_channels=model_cfg.conv2_channels,
            kernel_size=model_cfg.conv_kernel_size,
            padding=conv_padding,
            bias=True,
            stride=1,
            dilation=1,
            groups=1,
            weight_bit_prec=model_cfg.weight_bit_prec,
            weight_quant_dtype=model_cfg.weight_quant_dtype,
            weight_quant_method=model_cfg.weight_quant_method,
            weight_clip_std=model_cfg.weight_clip_std,
        )
        self.conv_2_in_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=model_cfg.activation_quant_dtype,
            method=model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )
        # with quant_after_act the following (post-activation) input quantizer takes over
        self.conv_2_out_quant = None
        if not model_cfg.quant_after_act:
            self.conv_2_out_quant = ActivationQuantizer(
                bit_precision=model_cfg.activation_bit_prec,
                dtype=model_cfg.activation_quant_dtype,
                method=model_cfg.activation_quant_method,
                channel_axis=1,
                moving_avrg=model_cfg.moving_average,
            )
        self.pool1 = nn.MaxPool2d(
            kernel_size=model_cfg.pool1_kernel_size,
            stride=model_cfg.pool1_stride,
            padding=pool1_padding,
        )
        self.conv3 = Conv2dQuant(
            in_channels=model_cfg.conv2_channels,
            out_channels=model_cfg.conv3_channels,
            kernel_size=model_cfg.conv_kernel_size,
            padding=conv_padding,
            bias=True,
            stride=1,
            dilation=1,
            groups=1,
            weight_bit_prec=model_cfg.weight_bit_prec,
            weight_quant_dtype=model_cfg.weight_quant_dtype,
            weight_quant_method=model_cfg.weight_quant_method,
            weight_clip_std=model_cfg.weight_clip_std,
        )
        self.conv_3_in_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=torch.quint8 if model_cfg.quant_after_act else model_cfg.activation_quant_dtype,
            method="per_tensor" if model_cfg.quant_after_act else model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )
        self.conv_3_out_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=model_cfg.activation_quant_dtype,
            method=model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )
        self.conv4 = Conv2dQuant(
            in_channels=model_cfg.conv3_channels,
            out_channels=model_cfg.conv4_channels,
            kernel_size=model_cfg.conv_kernel_size,
            padding=conv_padding,
            bias=True,
            stride=1,
            dilation=1,
            groups=1,
            weight_bit_prec=model_cfg.weight_bit_prec,
            weight_quant_dtype=model_cfg.weight_quant_dtype,
            weight_quant_method=model_cfg.weight_quant_method,
            weight_clip_std=model_cfg.weight_clip_std,
        )

        self.conv_4_in_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=model_cfg.activation_quant_dtype,
            method=model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )
        # with quant_after_act the following (post-activation) input quantizer takes over
        self.conv_4_out_quant = None
        if not model_cfg.quant_after_act:
            self.conv_4_out_quant = ActivationQuantizer(
                bit_precision=model_cfg.activation_bit_prec,
                dtype=model_cfg.activation_quant_dtype,
                method=model_cfg.activation_quant_method,
                channel_axis=1,
                moving_avrg=model_cfg.moving_average,
            )
        self.pool2 = nn.MaxPool2d(
            kernel_size=model_cfg.pool2_kernel_size,
            stride=model_cfg.pool2_stride,
            padding=pool2_padding,
        )
        self.activation = model_cfg.activation
        self.linear = LinearQuant(
            in_features=self._calculate_dim(),
            out_features=model_cfg.out_features,
            bias=True,
            weight_bit_prec=model_cfg.weight_bit_prec,
            weight_quant_dtype=model_cfg.weight_quant_dtype,
            weight_quant_method=model_cfg.weight_quant_method,
            weight_noise_func=model_cfg.weight_noise_func,
            weight_noise_values=model_cfg.weight_noise_values,
            weight_noise_start_epoch=model_cfg.weight_noise_start_epoch,
            weight_clip_std=model_cfg.weight_clip_std,
        )

        self.linear_in_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=torch.quint8 if model_cfg.quant_after_act else model_cfg.activation_quant_dtype,
            method="per_tensor" if model_cfg.quant_after_act else model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )
        self.linear_out_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=model_cfg.activation_quant_dtype,
            method=model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )

    def forward(self, tensor: torch.Tensor, sequence_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        T might be reduced to T' or T'' depending on stride of the layers

        stride is only allowed for the pool1 and pool2 operation.
        other ops do not have stride configurable -> no update of mask sequence required but added anyway

        :param tensor: input tensor of shape [B,T,F]
        :param sequence_mask: the sequence mask for the tensor
        :return: torch.Tensor of shape [B,T",F'] and the shape of the sequence mask
        """
        assert tensor.shape[-1] == self.cfg.in_features, f"shape {tensor.shape} vs in features {self.cfg.in_features}"
        # and add a dim
        tensor = tensor[:, None, :, :]  # [B,C=1,T,F]

        tensor = self.conv_1_in_quant(tensor)
        tensor = self.conv1(tensor)
        tensor = self.conv_1_out_quant(tensor)

        sequence_mask = mask_pool(
            seq_mask=sequence_mask,
            kernel_size=self.conv1.kernel_size[0],
            stride=self.conv1.stride[0],
            padding=self.conv1.padding[0],
        )

        tensor = self.conv_2_in_quant(tensor)
        tensor = self.conv2(tensor)
        if self.conv_2_out_quant is not None:
            tensor = self.conv_2_out_quant(tensor)

        sequence_mask = mask_pool(
            sequence_mask,
            kernel_size=self.conv2.kernel_size[0],
            stride=self.conv2.stride[0],
            padding=self.conv2.padding[0],
        )

        tensor = self.activation(tensor)
        tensor = self.pool1(tensor)  # [B,C,T',F']
        sequence_mask = mask_pool(
            sequence_mask,
            kernel_size=self.pool1.kernel_size[0],
            stride=self.pool1.stride[0],
            padding=self.pool1.padding[0],
        )

        tensor = self.conv_3_in_quant(tensor)
        tensor = self.conv3(tensor)
        tensor = self.conv_3_out_quant(tensor)

        sequence_mask = mask_pool(
            sequence_mask,
            kernel_size=self.conv3.kernel_size[0],
            stride=self.conv3.stride[0],
            padding=self.conv3.padding[0],
        )

        tensor = self.conv_4_in_quant(tensor)
        tensor = self.conv4(tensor)
        if self.conv_4_out_quant is not None:
            tensor = self.conv_4_out_quant(tensor)

        sequence_mask = mask_pool(
            sequence_mask,
            kernel_size=self.conv4.kernel_size[0],
            stride=self.conv4.stride[0],
            padding=self.conv4.padding[0],
        )

        tensor = self.activation(tensor)
        tensor = self.pool2(tensor)  # [B,C,T",F"]
        sequence_mask = mask_pool(
            sequence_mask,
            kernel_size=self.pool2.kernel_size[0],
            stride=self.pool2.stride[0],
            padding=self.pool2.padding[0],
        )

        tensor = torch.transpose(tensor, 1, 2)  # transpose to [B,T",C,F"]
        tensor = torch.flatten(tensor, start_dim=2, end_dim=-1)  # [B,T",C*F"]

        tensor = self.linear_in_quant(tensor)
        tensor = self.linear(tensor)
        tensor = self.linear_out_quant(tensor)

        return tensor, sequence_mask

    def _calculate_dim(self) -> int:
        # conv1
        out_dim = calculate_output_dim(
            in_dim=self.cfg.in_features,
            filter_size=self.conv1.kernel_size[1],
            stride=self.conv1.stride[1],
            padding=self.conv1.padding[1],
        )
        # conv2
        out_dim = calculate_output_dim(
            in_dim=out_dim,
            filter_size=self.conv2.kernel_size[1],
            stride=self.conv2.stride[1],
            padding=self.conv2.padding[1],
        )
        # pool1
        out_dim = calculate_output_dim(
            in_dim=out_dim,
            filter_size=self.pool1.kernel_size[1],
            stride=self.pool1.stride[1],
            padding=self.pool1.padding[1],
        )
        # conv3
        out_dim = calculate_output_dim(
            in_dim=out_dim,
            filter_size=self.conv3.kernel_size[1],
            stride=self.conv3.stride[1],
            padding=self.conv3.padding[1],
        )
        # conv4
        out_dim = calculate_output_dim(
            in_dim=out_dim,
            filter_size=self.conv4.kernel_size[1],
            stride=self.conv4.stride[1],
            padding=self.conv4.padding[1],
        )
        # pool2
        out_dim = calculate_output_dim(
            in_dim=out_dim,
            filter_size=self.pool2.kernel_size[1],
            stride=self.pool2.stride[1],
            padding=self.pool2.padding[1],
        )
        out_dim *= self.conv4.out_channels
        return out_dim

    def prep_quant(self, converter_hardware_settings, num_cycles: int, conv_tiling=None):
        # convs -> chunked MemristorConv2d, linear -> TiledMemristorLinear; input quantizers become the DACs
        from .memristor_conv2d_chunked import ChunkedMemristorConv2d
        from synaptogen_ml.memristor_modules.linear import TiledMemristorLinear

        for conv_name, in_quant_name in [
            ("conv1", "conv_1_in_quant"), ("conv2", "conv_2_in_quant"), ("conv3", "conv_3_in_quant"), ("conv4", "conv_4_in_quant")
        ]:
            conv = getattr(self, conv_name)
            in_quant = getattr(self, in_quant_name)
            conv.weight_quantizer.set_scale_and_zp()
            in_quant.set_scale_and_zp()
            mem_conv = ChunkedMemristorConv2d(
                in_channels=conv.in_channels,
                out_channels=conv.out_channels,
                kernel_size=conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                groups=conv.groups,
                weight_precision=conv.weight_bit_prec,
                converter_hardware_settings=converter_hardware_settings,
                bias=conv.bias is not None,
                tiling=conv_tiling,
            )
            mem_conv.init_from_conv_quant(
                activation_quant=in_quant,
                conv_quant=conv,
                num_cycles_init=num_cycles,
                correction_settings=None,  # not implemented for Conv2d in synaptogen_ml
            )
            setattr(self, conv_name, mem_conv)
            setattr(self, in_quant_name, nn.Identity())

        self.linear.weight_quantizer.set_scale_and_zp()
        self.linear_in_quant.set_scale_and_zp()
        mem_lin = TiledMemristorLinear(
            in_features=self.linear.in_features,
            out_features=self.linear.out_features,
            weight_precision=self.linear.weight_bit_prec,
            converter_hardware_settings=converter_hardware_settings,
            memristor_inputs=conv_tiling or 128,
            memristor_outputs=128,
        )
        mem_lin.init_from_linear_quant(
            activation_quant=self.linear_in_quant,
            linear_quant=self.linear,
            num_cycles_init=num_cycles,
            correction_settings=None,
        )
        self.linear = mem_lin
        self.linear_in_quant = nn.Identity()

class ConformerPositionwiseFeedForwardQuant(nn.Module):
    """
    Conformer feedforward module
    """

    def __init__(self, cfg: ConformerPositionwiseFeedForwardQuantV4Config):
        super().__init__()
        # monkey_patch()

        self.model_cfg = cfg
        self.layer_norm = nn.LayerNorm(cfg.input_dim)
        self.linear_ff = LinearQuant(
            in_features=cfg.input_dim,
            out_features=cfg.hidden_dim,
            weight_bit_prec=cfg.weight_bit_prec,
            weight_quant_dtype=cfg.weight_quant_dtype,
            weight_quant_method=cfg.weight_quant_method,
            bias=True,
            weight_noise_func=cfg.weight_noise_func,
            weight_noise_start_epoch=cfg.weight_noise_start_epoch,
            weight_noise_values=cfg.weight_noise_values,
            weight_clip_std=cfg.weight_clip_std,
        )
        self.activation = cfg.activation
        self.linear_out = LinearQuant(
            in_features=cfg.hidden_dim,
            out_features=cfg.input_dim,
            weight_bit_prec=cfg.weight_bit_prec,
            weight_quant_dtype=cfg.weight_quant_dtype,
            weight_quant_method=cfg.weight_quant_method,
            bias=True,
            weight_noise_func=cfg.weight_noise_func,
            weight_noise_start_epoch=cfg.weight_noise_start_epoch,
            weight_noise_values=cfg.weight_noise_values,
            weight_clip_std=cfg.weight_clip_std,
        )

        self.lin_1_in_quant = ActivationQuantizer(
            bit_precision=cfg.activation_bit_prec,
            dtype=cfg.activation_quant_dtype,
            method=cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=cfg.moving_average,
        )

        self.lin_1_out_quant = ActivationQuantizer(
            bit_precision=cfg.activation_bit_prec,
            dtype=cfg.activation_quant_dtype,
            method=cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=cfg.moving_average,
        )

        self.lin_2_in_quant = ActivationQuantizer(
            bit_precision=cfg.activation_bit_prec,
            dtype=cfg.activation_quant_dtype,
            method=cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=cfg.moving_average,
        )

        self.lin_2_out_quant = ActivationQuantizer(
            bit_precision=cfg.activation_bit_prec,
            dtype=cfg.activation_quant_dtype,
            method=cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=cfg.moving_average,
        )
        self.dropout = cfg.dropout
        self.converter_hardware_settings = cfg.converter_hardware_settings


    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        :param tensor: shape [B,T,F], F=input_dim
        :return: shape [B,T,F], F=input_dim
        """
        tensor = self.layer_norm(tensor)
        tensor = self.lin_1_in_quant(tensor)
        tensor = self.linear_ff(tensor)  # [B,T,F]
        tensor = self.lin_1_out_quant(tensor)
        tensor = self.activation(tensor)  # [B,T,F]
        tensor = nn.functional.dropout(tensor, p=self.dropout, training=self.training)  # [B,T,F]
        tensor = self.lin_2_in_quant(tensor)
        tensor = self.linear_out(tensor)  # [B,T,F]
        tensor = self.lin_2_out_quant(tensor)
        tensor = nn.functional.dropout(tensor, p=self.dropout, training=self.training)  # [B,T,F]
        return tensor

    def prep_quant(self):

        self.linear_ff.weight_quantizer.set_scale_and_zp()
        self.lin_1_in_quant.set_scale_and_zp()
        from synaptogen_ml.memristor_modules.linear import TiledMemristorLinear

        mem_lin = TiledMemristorLinear(
            in_features=self.linear_ff.in_features,
            out_features=self.linear_ff.out_features,
            weight_precision=self.linear_ff.weight_bit_prec if not self.linear_ff.weight_bit_prec == 1.5 else 2,
            converter_hardware_settings=self.converter_hardware_settings,
            memristor_inputs=self.model_cfg.memristor_tiling,
            memristor_outputs=128,
        )
        mem_lin.init_from_linear_quant(
            activation_quant=self.lin_1_in_quant,
            linear_quant=self.linear_ff,
            num_cycles_init=self.model_cfg.num_cycles,
            correction_settings=self.model_cfg.correction_settings,
        )
        self.linear_ff = mem_lin


        self.linear_out.weight_quantizer.set_scale_and_zp()
        self.lin_2_in_quant.set_scale_and_zp()
        mem_lin = TiledMemristorLinear(
            in_features=self.linear_out.in_features,
            out_features=self.linear_out.out_features,
            weight_precision=self.linear_out.weight_bit_prec if not self.linear_out.weight_bit_prec == 1.5 else 2,
            converter_hardware_settings=self.converter_hardware_settings,
            memristor_inputs=self.model_cfg.memristor_tiling,
            memristor_outputs=128,
        )
        mem_lin.init_from_linear_quant(
            activation_quant=self.lin_2_in_quant,
            linear_quant=self.linear_out,
            num_cycles_init=self.model_cfg.num_cycles,
            correction_settings=self.model_cfg.correction_settings,
        )
        self.linear_out = mem_lin

        self.lin_1_in_quant = nn.Identity()
        self.lin_2_in_quant = nn.Identity()

    def prep_torch_quant(self):
        self.linear_ff.weight_quantizer.set_scale_and_zp()
        self.linear_ff = Linear.from_float(
            self.linear_ff,
            weight_qparams={
                "qscheme": self.linear_ff.weight_quantizer.method,
                "dtype": self.linear_ff.weight_quant_dtype,
                "zero_point": self.linear_ff.weight_quantizer.zero_point,
                "scale": self.linear_ff.weight_quantizer.scale,
                "quant_min": self.linear_ff.weight_quantizer.quant_min,
                "quant_max": self.linear_ff.weight_quantizer.quant_max,
            },
        )
        self.linear_out.weight_quantizer.set_scale_and_zp()
        self.linear_out = Linear.from_float(
            self.linear_out,
            weight_qparams={
                "qscheme": self.linear_out.weight_quantizer.method,
                "dtype": self.linear_out.weight_quant_dtype,
                "zero_point": self.linear_out.weight_quantizer.zero_point,
                "scale": self.linear_out.weight_quantizer.scale,
                "quant_min": self.linear_out.weight_quantizer.quant_min,
                "quant_max": self.linear_out.weight_quantizer.quant_max,
            },
        )
        self.lin_1_in_quant = nn.Identity()
        self.lin_2_in_quant = nn.Identity()


class ConformerMHSAQuant(torch.nn.Module):
    """
    Conformer multi-headed self-attention module
    """

    def __init__(self, cfg: QuantizedConformerMHSARelPosV1Config):

        super().__init__()

        # self.layernorm = torch.nn.LayerNorm(cfg.input_dim)
        self.mhsa = QuantizedMultiheadAttention(cfg=cfg)
        # self.dropout = cfg.dropout

    def forward(self, input_tensor: torch.Tensor, sequence_mask: torch.Tensor) -> torch.Tensor:
        """
        Apply layer norm and multi-head self attention and dropout

        :param input_tensor: Input to the self attention of shape (B, T, F)
        :param sequence_mask: bool mask of shape (B, T), True signals within sequence, False outside, will be inverted
        which will be applied/added to dot product, used to mask padded key positions out
        """
        # inv_sequence_mask = compat.logical_not(sequence_mask)
        # output_tensor = self.layernorm(input_tensor)  # [B,T,F]

        output_tensor = self.mhsa(input_tensor, sequence_mask=sequence_mask)  # [B,T,F]
        # output_tensor = torch.nn.functional.dropout(output_tensor, p=self.dropout, training=self.training)  # [B,T,F]

        return output_tensor

    def prep_quant(self):
        self.mhsa.prep_quant()

    def prep_torch_quant(self):
        self.mhsa.prep_torch_quant()


class ConformerConvolutionQuant(nn.Module):
    """
    Conformer convolution module.
    see also: https://github.com/espnet/espnet/blob/713e784c0815ebba2053131307db5f00af5159ea/espnet/nets/pytorch_backend/conformer/convolution.py#L13

    Uses explicit padding for ONNX exportability, see:
    https://github.com/pytorch/pytorch/issues/68880
    """

    def __init__(self, model_cfg: ConformerConvolutionQuantV4Config):
        """
        :param model_cfg: model configuration for this module
        """
        super().__init__()
        model_cfg.check_valid()
        self.model_cfg = model_cfg
        self.pointwise_conv1 = LinearQuant(
            in_features=model_cfg.channels,
            out_features=2 * model_cfg.channels,
            weight_bit_prec=model_cfg.weight_bit_prec,
            weight_quant_dtype=model_cfg.weight_quant_dtype,
            weight_quant_method=model_cfg.weight_quant_method,
            bias=True,
            weight_noise_func=model_cfg.weight_noise_func,
            weight_noise_start_epoch=model_cfg.weight_noise_start_epoch,
            weight_noise_values=model_cfg.weight_noise_values,
            weight_clip_std=model_cfg.weight_clip_std,
        )
        self.depthwise_conv = Conv1dQuant(
            in_channels=model_cfg.channels,
            out_channels=model_cfg.channels,
            kernel_size=model_cfg.kernel_size,
            padding=(model_cfg.kernel_size - 1) // 2,
            groups=model_cfg.channels,
            bias=True,
            stride=1,
            dilation=1,
            weight_bit_prec=model_cfg.weight_bit_prec,
            weight_quant_dtype=model_cfg.weight_quant_dtype,
            weight_quant_method=model_cfg.weight_quant_method,
            weight_noise_func=model_cfg.weight_noise_func,
            weight_noise_start_epoch=model_cfg.weight_noise_start_epoch,
            weight_noise_values=model_cfg.weight_noise_values,
            weight_clip_std=model_cfg.weight_clip_std,
        )
        self.dconv_1_in_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=model_cfg.activation_quant_dtype,
            method=model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )

        self.dconv_1_out_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=model_cfg.activation_quant_dtype,
            method=model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )

        self.pointwise_conv2 = LinearQuant(
            in_features=model_cfg.channels,
            out_features=model_cfg.channels,
            weight_bit_prec=model_cfg.weight_bit_prec,
            weight_quant_dtype=model_cfg.weight_quant_dtype,
            weight_quant_method=model_cfg.weight_quant_method,
            bias=True,
            weight_noise_func=model_cfg.weight_noise_func,
            weight_noise_start_epoch=model_cfg.weight_noise_start_epoch,
            weight_noise_values=model_cfg.weight_noise_values,
            weight_clip_std=model_cfg.weight_clip_std,
        )
        self.pconv_1_in_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=model_cfg.activation_quant_dtype,
            method=model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )

        self.pconv_1_out_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=model_cfg.activation_quant_dtype,
            method=model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )

        self.pconv_2_in_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=model_cfg.activation_quant_dtype,
            method=model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )

        self.pconv_2_out_quant = ActivationQuantizer(
            bit_precision=model_cfg.activation_bit_prec,
            dtype=model_cfg.activation_quant_dtype,
            method=model_cfg.activation_quant_method,
            channel_axis=1,
            moving_avrg=model_cfg.moving_average,
        )
        self.layer_norm = nn.LayerNorm(model_cfg.channels)
        self.norm = copy.deepcopy(model_cfg.norm)
        self.dropout = nn.Dropout(model_cfg.dropout)
        self.activation = model_cfg.activation
        self.converter_hardware_settings = model_cfg.converter_hardware_settings

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        :param tensor: input tensor of shape [B,T,F]
        :return: torch.Tensor of shape [B,T,F]
        """
        tensor = self.layer_norm(tensor)
        tensor = self.pconv_1_in_quant(tensor)
        tensor = self.pointwise_conv1(tensor)  # [B,T,2F]
        tensor = self.pconv_1_out_quant(tensor)
        tensor = nn.functional.glu(tensor, dim=-1)  # [B,T,F]

        # conv layers expect shape [B,F,T] so we have to transpose here
        tensor = tensor.transpose(1, 2)  # [B,F,T]
        tensor = self.dconv_1_in_quant(tensor)
        tensor = self.depthwise_conv(tensor)
        tensor = self.dconv_1_out_quant(tensor)

        tensor = self.norm(tensor)
        tensor = tensor.transpose(1, 2)  # transpose back to [B,T,F]

        tensor = self.activation(tensor)
        tensor = self.pconv_2_in_quant(tensor)
        tensor = self.pointwise_conv2(tensor)
        tensor = self.pconv_2_out_quant(tensor)

        return self.dropout(tensor)

    def prep_quant(self):
        self.pointwise_conv1.weight_quantizer.set_scale_and_zp()
        self.pconv_1_in_quant.set_scale_and_zp()
        from synaptogen_ml.memristor_modules.linear import TiledMemristorLinear
        from synaptogen_ml.memristor_modules.conv import MemristorConv1d

        mem_lin = TiledMemristorLinear(
            in_features=self.pointwise_conv1.in_features,
            out_features=self.pointwise_conv1.out_features,
            weight_precision=self.pointwise_conv1.weight_bit_prec
            if not self.pointwise_conv1.weight_bit_prec == 1.5
            else 2,
            converter_hardware_settings=self.converter_hardware_settings,
            memristor_inputs=self.model_cfg.memristor_tiling,
            memristor_outputs=128,
        )
        mem_lin.init_from_linear_quant(
            activation_quant=self.pconv_1_in_quant,
            linear_quant=self.pointwise_conv1,
            num_cycles_init=self.model_cfg.num_cycles,
            correction_settings=self.model_cfg.correction_settings,
        )
        self.pointwise_conv1 = mem_lin

        self.depthwise_conv.weight_quantizer.set_scale_and_zp()
        self.dconv_1_in_quant.set_scale_and_zp()
        mem_conv = MemristorConv1d(
            in_channels=self.depthwise_conv.in_channels,
            out_channels=self.depthwise_conv.out_channels,
            kernel_size=self.depthwise_conv.kernel_size,
            stride=self.depthwise_conv.stride,
            groups=self.depthwise_conv.groups,
            weight_precision=self.depthwise_conv.weight_bit_prec
            if not self.depthwise_conv.weight_bit_prec == 1.5
            else 2,
            converter_hardware_settings=self.converter_hardware_settings,
            padding=(self.depthwise_conv.kernel_size - 1) // 2,
        )
        mem_conv.init_from_conv_quant(
            activation_quant=self.dconv_1_in_quant,
            conv_quant=self.depthwise_conv,
            num_cycles_init=self.model_cfg.num_cycles,
            correction_settings=self.model_cfg.correction_settings,
        )
        # self.depth_tmp = self.depthwise_conv
        self.depthwise_conv = mem_conv

        self.pointwise_conv2.weight_quantizer.set_scale_and_zp()
        self.pconv_2_in_quant.set_scale_and_zp()
        mem_lin = TiledMemristorLinear(
            in_features=self.pointwise_conv2.in_features,
            out_features=self.pointwise_conv2.out_features,
            weight_precision=self.pointwise_conv2.weight_bit_prec
            if not self.pointwise_conv2.weight_bit_prec == 1.5
            else 2,
            converter_hardware_settings=self.converter_hardware_settings,
            memristor_inputs=self.model_cfg.memristor_tiling,
            memristor_outputs=128,
        )
        mem_lin.init_from_linear_quant(
            activation_quant=self.pconv_2_in_quant,
            linear_quant=self.pointwise_conv2,
            num_cycles_init=self.model_cfg.num_cycles,
            correction_settings=self.model_cfg.correction_settings,
        )
        self.pointwise_conv2 = mem_lin

        self.pconv_1_in_quant = nn.Identity()
        self.pconv_2_in_quant = nn.Identity()
        self.dconv_1_in_quant = nn.Identity()

    def prep_torch_quant(self):
        self.pointwise_conv1.weight_quantizer.set_scale_and_zp()
        self.pointwise_conv1 = Linear.from_float(
            self.pointwise_conv1,
            weight_qparams={
                "qscheme": self.pointwise_conv1.weight_quantizer.method,
                "dtype": self.pointwise_conv1.weight_quant_dtype,
                "zero_point": self.pointwise_conv1.weight_quantizer.zero_point,
                "scale": self.pointwise_conv1.weight_quantizer.scale,
                "quant_min": self.pointwise_conv1.weight_quantizer.quant_min,
                "quant_max": self.pointwise_conv1.weight_quantizer.quant_max,
            },
        )
        self.depthwise_conv.weight_quantizer.set_scale_and_zp()
        self.depthwise_conv = Conv1d.from_float(
            self.depthwise_conv,
            weight_qparams={
                "qscheme": self.depthwise_conv.weight_quantizer.method,
                "dtype": self.depthwise_conv.weight_quant_dtype,
                "zero_point": self.depthwise_conv.weight_quantizer.zero_point,
                "scale": self.depthwise_conv.weight_quantizer.scale,
                "quant_min": self.depthwise_conv.weight_quantizer.quant_min,
                "quant_max": self.depthwise_conv.weight_quantizer.quant_max,
            },
        )
        self.pointwise_conv2.weight_quantizer.set_scale_and_zp()
        self.pointwise_conv2 = Linear.from_float(
            self.pointwise_conv2,
            weight_qparams={
                "qscheme": self.pointwise_conv2.weight_quantizer.method,
                "dtype": self.pointwise_conv2.weight_quant_dtype,
                "zero_point": self.pointwise_conv2.weight_quantizer.zero_point,
                "scale": self.pointwise_conv2.weight_quantizer.scale,
                "quant_min": self.pointwise_conv2.weight_quantizer.quant_min,
                "quant_max": self.pointwise_conv2.weight_quantizer.quant_max,
            },
        )
        self.pconv_1_in_quant = nn.Identity()
        self.pconv_1_out_quant = nn.Identity()
        self.dconv_1_in_quant = nn.Identity()
        self.dconv_1_out_quant = nn.Identity()
        self.pconv_2_in_quant = nn.Identity()
        self.pconv_2_out_quant = nn.Identity()

class ConformerBlockQuant(nn.Module):
    """
    Conformer block module
    """

    def __init__(self, cfg: ConformerBlockQuantV1Config):
        """
        :param cfg: conformer block configuration with subunits for the different conformer parts
        """
        super().__init__()
        self.final_layer_norm = torch.nn.LayerNorm(cfg.ff_cfg.input_dim)

        modules = []
        for module_name in cfg.modules:
            if module_name == "ff":
                modules.append(ConformerPositionwiseFeedForwardQuant(cfg=cfg.ff_cfg))
            elif module_name == "mhsa":
                modules.append(ConformerMHSAQuant(cfg=cfg.mhsa_cfg))
            elif module_name == "conv":
                modules.append(ConformerConvolutionQuant(model_cfg=cfg.conv_cfg))
            else:
                raise NotImplementedError

        self.module_list = nn.ModuleList(modules)
        self.scales = cfg.scales

    def forward(self, x: torch.Tensor, /, sequence_mask: torch.Tensor) -> torch.Tensor:
        """
        :param x: input tensor of shape [B, T, F]
        :param sequence_mask: mask tensor where 0 defines positions within the sequence and 1 outside, shape: [B, T]
        :return: torch.Tensor of shape [B, T, F]
        """
        for scale, module in zip(self.scales, self.module_list):
            if isinstance(module, ConformerMHSAQuant):
                x = scale * module(x, sequence_mask) + x
            else:
                x = scale * module(x) + x
        x = self.final_layer_norm(x)  #  [B, T, F]
        return x

    def prep_quant(self):
        for module in self.module_list:
            module.prep_quant()

    def prep_torch_quant(self):
        for module in self.module_list:
            module.prep_torch_quant()


class ConformerEncoderQuant(nn.Module):
    """
    Implementation of the convolution-augmented Transformer (short Conformer), as in the original publication.
    The model consists of a frontend and a stack of N conformer blocks.
    C.f. https://arxiv.org/pdf/2005.08100.pdf
    """

    def __init__(self, cfg: ConformerEncoderQuantV1Config):
        """
        :param cfg: conformer encoder configuration with subunits for frontend and conformer blocks
        """
        super().__init__()

        self.frontend = cfg.frontend()
        self.module_list = torch.nn.ModuleList([ConformerBlockQuant(cfg.block_cfg) for _ in range(cfg.num_layers)])

    def forward(self, data_tensor: torch.Tensor, sequence_mask: torch.Tensor, return_layers: Optional[List[int]] = None) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        :param data_tensor: input tensor of shape [B, T', F]
        :param sequence_mask: mask tensor where 0 defines positions within the sequence and 1 outside, shape: [B, T']
        :return: (output, out_seq_mask)
            where output is torch.Tensor of shape [B, T, F'],
            out_seq_mask is a torch.Tensor of shape [B, T]

        F: input feature dim, F': internal and output feature dim
        T': data time dim, T: down-sampled time dim (internal time dim)
        """
        if return_layers is None:
            return_layers = [len(self.module_list) - 1]

        x, sequence_mask = self.frontend(data_tensor, sequence_mask)  # [B, T, F']

        outputs = []
        assert (
            max(return_layers) < len(self.module_list) and min(return_layers) >= 0
        ), f"invalid layer index, should be between 0 and {len(self.module_list)-1}"

        for i in range(max(return_layers) + 1):
            x = self.module_list[i](x, sequence_mask)  # [B, T, F']
            if i in return_layers:
                outputs.append(x)

        return outputs, sequence_mask

    def prep_quant(self):
        for module in self.module_list:
            module.prep_quant()

    def prep_torch_quant(self):
        for module in self.module_list:
            module.prep_torch_quant()


def mask_tensor(tensor: torch.Tensor, seq_len: torch.Tensor) -> torch.Tensor:
    """
    mask a tensor with a "positive" mask (boolean true means position is used)

    This function is traceable.

    :param tensor: [B,T,....]
    :param seq_len: [B]
    :return: [B,T]
    """
    seq_len = seq_len.to(device=tensor.device)
    r = torch.arange(tensor.shape[1], device=tensor.device)  # [T]
    seq_mask = torch.less(r[None, :], seq_len[:, None])  # broadcast to [B,T]
    return seq_mask


class Model(torch.nn.Module):
    def __init__(self, model_config_dict, **kwargs):
        epoch = kwargs.pop("epoch")
        step = kwargs.pop("step")
        if len(kwargs) >= 2:
            assert False, f"You did not use all kwargs: {kwargs}"
        elif len(kwargs) == 1:
            assert "random" in list(kwargs.keys())[0], "This must only be RETURNN random arg"

        super().__init__()
        self.train_config = QuantModelTrainConfigV11.from_dict(model_config_dict)
        fe_config = self.train_config.feature_extraction_config
        frontend_config = self.train_config.frontend_config
        conformer_size = self.train_config.conformer_size
        self.feature_extraction = LogMelFeatureExtractionV1(cfg=fe_config)
        encoder_tiling = getattr(self.train_config, "encoder_tiling", None) or 128  # recognition-only extra
        conformer_config = ConformerEncoderQuantV1Config(
            num_layers=self.train_config.num_layers,
            frontend=ModuleFactoryV1(module_class=QuantVGG4LayerActFrontendV1, cfg=frontend_config),
            block_cfg=ConformerBlockQuantV1Config(
                ff_cfg=ConformerPositionwiseFeedForwardQuantV4Config(
                    memristor_tiling=encoder_tiling,
                    weight_clip_std=self.train_config.encoder_weight_clip_std,
                    input_dim=conformer_size,
                    hidden_dim=self.train_config.ff_dim,
                    dropout=self.train_config.ff_dropout,
                    activation=nn.functional.silu,
                    weight_quant_dtype=self.train_config.weight_quant_dtype,
                    weight_quant_method=self.train_config.weight_quant_method,
                    activation_quant_dtype=self.train_config.activation_quant_dtype,
                    activation_quant_method=self.train_config.activation_quant_method,
                    moving_average=self.train_config.moving_average,
                    weight_bit_prec=self.train_config.weight_bit_prec,
                    activation_bit_prec=self.train_config.activation_bit_prec,
                    converter_hardware_settings=self.train_config.converter_hardware_settings,
                    num_cycles=self.train_config.num_cycles,
                    weight_noise_func=self.train_config.weight_noise_func,
                    weight_noise_start_epoch=self.train_config.weight_noise_start_epoch,
                    weight_noise_values=self.train_config.weight_noise_values,
                    correction_settings=self.train_config.correction_settings
                ),
                mhsa_cfg=QuantizedConformerMHSARelPosV1Config(
                    memristor_tiling=encoder_tiling,
                    weight_clip_std=self.train_config.encoder_weight_clip_std,
                    input_dim=conformer_size,
                    num_att_heads=self.train_config.num_heads,
                    att_weights_dropout=self.train_config.att_weights_dropout,
                    dropout=self.train_config.mhsa_dropout,
                    weight_quant_dtype=self.train_config.weight_quant_dtype,
                    weight_quant_method=self.train_config.weight_quant_method,
                    activation_quant_dtype=self.train_config.activation_quant_dtype,
                    activation_quant_method=self.train_config.activation_quant_method,
                    activation_bit_prec=self.train_config.activation_bit_prec,
                    dot_quant_dtype=self.train_config.dot_quant_dtype,
                    dot_quant_method=self.train_config.dot_quant_method,
                    Av_quant_dtype=self.train_config.Av_quant_dtype,
                    Av_quant_method=self.train_config.Av_quant_method,
                    bit_prec_W_i=self.train_config.weight_bit_prec,
                    bit_prec_dot=self.train_config.weight_bit_prec,
                    bit_prec_W_o=self.train_config.weight_bit_prec,
                    moving_average=self.train_config.moving_average,
                    quant_in_linear=self.train_config.quant_in_linear,
                    converter_hardware_settings=self.train_config.converter_hardware_settings,
                    num_cycles=self.train_config.num_cycles,
                    weight_noise_func=self.train_config.weight_noise_func,
                    weight_noise_start_epoch=self.train_config.weight_noise_start_epoch,
                    weight_noise_values=self.train_config.weight_noise_values,
                    correction_settings=self.train_config.correction_settings,
                    with_bias=True,
                    bit_prec_learn_emb=self.train_config.weight_bit_prec,
                    learnable_pos_emb=self.train_config.pos_emb_config.learnable_pos_emb,
                    rel_pos_clip=self.train_config.pos_emb_config.rel_pos_clip,
                    with_linear_pos=self.train_config.pos_emb_config.with_linear_pos,
                    with_pos_bias=self.train_config.pos_emb_config.with_pos_bias,
                    separate_pos_emb_per_head=self.train_config.pos_emb_config.separate_pos_emb_per_head,
                    pos_emb_dropout=self.train_config.pos_emb_config.pos_emb_dropout,
                    dropout_broadcast_axes=self.train_config.dropout_broadcast_axes,
                    pos_enc_converter_hardware_settings=self.train_config.pos_enc_converter_hardware_settings,
                ),
                conv_cfg=ConformerConvolutionQuantV4Config(
                    memristor_tiling=encoder_tiling,
                    weight_clip_std=self.train_config.encoder_weight_clip_std,
                    channels=conformer_size,
                    kernel_size=self.train_config.conv_kernel_size,
                    dropout=self.train_config.conv_dropout,
                    activation=nn.functional.silu,
                    norm=LayerNormNC(conformer_size),
                    weight_bit_prec=self.train_config.weight_bit_prec,
                    weight_quant_dtype=self.train_config.weight_quant_dtype,
                    weight_quant_method=self.train_config.weight_quant_method,
                    activation_bit_prec=self.train_config.activation_bit_prec,
                    activation_quant_dtype=self.train_config.activation_quant_dtype,
                    activation_quant_method=self.train_config.activation_quant_method,
                    moving_average=self.train_config.moving_average,
                    converter_hardware_settings=self.train_config.converter_hardware_settings,
                    num_cycles=self.train_config.num_cycles,
                    weight_noise_func=self.train_config.weight_noise_func,
                    weight_noise_start_epoch=self.train_config.weight_noise_start_epoch,
                    weight_noise_values=self.train_config.weight_noise_values,
                    correction_settings=self.train_config.correction_settings
                ),
                modules=self.train_config.module_list,
                scales=self.train_config.module_scales,
            ),
        )
        self.conformer = ConformerEncoderQuant(cfg=conformer_config)

        self.num_output_linears = 1 if self.train_config.aux_ctc_loss_layers is None else len(self.train_config.aux_ctc_loss_layers)
        if self.train_config.quantize_output is True:
            self.lin_out = [
                LinearQuant(
                    in_features=self.train_config.conformer_size,
                    out_features=self.train_config.label_target_size + 1,
                    weight_bit_prec=self.train_config.weight_bit_prec,
                    weight_quant_dtype=self.train_config.weight_quant_dtype,
                    weight_quant_method=self.train_config.weight_quant_method,
                    bias=True,
                    weight_noise_func=self.train_config.weight_noise_func,
                    weight_noise_start_epoch=self.train_config.weight_noise_start_epoch,
                    weight_noise_values=self.train_config.weight_noise_values,
                ) for _ in range(self.num_output_linears)
            ]
            self.lin_out_in_quant = [
                ActivationQuantizer(
                bit_precision=self.train_config.activation_bit_prec,
                dtype=self.train_config.activation_quant_dtype,
                method=self.train_config.activation_quant_method,
                channel_axis=1,
                moving_avrg=self.train_config.moving_average,
            ) for _ in range(self.num_output_linears)
            ]
            self.lin_out_out_quant = [
                ActivationQuantizer(
                bit_precision=self.train_config.activation_bit_prec,
                dtype=self.train_config.activation_quant_dtype,
                method=self.train_config.activation_quant_method,
                channel_axis=1,
                moving_avrg=self.train_config.moving_average,
            ) for _ in range(self.num_output_linears)
            ]
            self.final_linear = torch.nn.ModuleList([torch.nn.Sequential(self.lin_out_in_quant[i], self.lin_out[i], self.lin_out_out_quant[i]) for i in range(self.num_output_linears)])
        else:
            self.final_linear = nn.ModuleList(
            [
                nn.Linear(conformer_size, self.train_config.label_target_size + 1)  # + CTC blank
                for _ in range(self.num_output_linears)
            ]
        )

        self.final_dropout = nn.Dropout(p=self.train_config.final_dropout)
        self.return_layers = self.train_config.aux_ctc_loss_layers or [self.train_config.num_layers - 1]
        self.scales = self.train_config.aux_ctc_loss_scales or [1.0]
        self.specaug_start_epoch = self.train_config.specauc_start_epoch
        self.converter_hardware_settings = self.train_config.converter_hardware_settings
        # No particular weight init!

    def forward(
        self,
        raw_audio: torch.Tensor,
        raw_audio_len: torch.Tensor,
    ):
        """
        :param raw_audio: Audio samples as [B, T, 1]
        :param raw_audio_len: length of T as [B]
        :return: logprobs [B, T, #labels + blank]
        """
        from lovely_tensors import monkey_patch
        monkey_patch()
        squeezed_features = torch.squeeze(raw_audio, dim=-1)
        with torch.no_grad():

            audio_features, audio_features_len = self.feature_extraction(squeezed_features, raw_audio_len)

            run_ctx = get_run_ctx()
            if self.training and run_ctx.epoch >= self.specaug_start_epoch:
                audio_features_masked_2 = specaugment_v1_by_length(
                    audio_features,
                    time_min_num_masks=2,
                    time_max_mask_per_n_frames=self.train_config.specaug_config.repeat_per_n_frames,
                    time_mask_max_size=self.train_config.specaug_config.max_dim_time,
                    freq_min_num_masks=2,
                    freq_mask_max_size=self.train_config.specaug_config.max_dim_feat,
                    freq_max_num_masks=self.train_config.specaug_config.num_repeat_feat,
                )
            else:
                audio_features_masked_2 = audio_features

        conformer_in = audio_features_masked_2
        # create the mask for the conformer input
        mask = mask_tensor(conformer_in, audio_features_len)

        conformer_out_layers, out_mask = self.conformer(conformer_in, mask, return_layers=self.return_layers)
        log_probs_list = []
        for i, (out_layer, scale) in enumerate(zip(conformer_out_layers, self.scales)):
            if scale == 0.0:
                continue
            conformer_out = self.final_dropout(out_layer)
            logits = self.final_linear[i](conformer_out)
            log_probs = torch.log_softmax(logits, dim=2)
            log_probs_list.append(log_probs)

        return log_probs_list, torch.sum(out_mask, dim=1)

    def prep_quant(self):

        print("Simulating Model with Memristor Hardware")

        if self.train_config.quantize_output is True:
            self.lin_out[-1].weight_quantizer.set_scale_and_zp()
            self.lin_out_in_quant[-1].set_scale_and_zp()
            from synaptogen_ml.memristor_modules.linear import TiledMemristorLinear

            mem_lin = TiledMemristorLinear(
                in_features=self.lin_out[-1].in_features,
                out_features=self.lin_out[-1].out_features * 2,
                weight_precision=self.lin_out[-1].weight_bit_prec if not self.lin_out[-1].weight_bit_prec == 1.5 else 2,
                converter_hardware_settings=self.converter_hardware_settings,
                memristor_inputs=128,
                memristor_outputs=128,
            )
            mem_lin.init_from_linear_quant(
                activation_quant=self.lin_out_in_quant[-1],
                linear_quant=self.lin_out[-1],
                num_cycles_init=self.train_config.num_cycles,
                correction_settings=self.train_config.correction_settings
            )
            self.final_linear = torch.nn.ModuleList([mem_lin])

        # recognition-only extras (QuantModelTrainConfigV11Recog): frontend DAC/ADC override and conv tiling
        front_dac = getattr(self.train_config, "frontend_converter_hardware_settings", None) or self.converter_hardware_settings
        if not getattr(self.train_config, "frontend_digital", False):
            self.conformer.frontend.prep_quant(front_dac, self.train_config.num_cycles, getattr(self.train_config, "frontend_conv_tiling", None))
        self.conformer.prep_quant()

    def prep_torch_quant(self):
        print("Converting Model for efficient inference")
        if self.train_config.quantize_output is True:
            print(self.lin_out)
            print(self.lin_out[0])
            print(self.lin_out[-1])
            self.lin_out[-1].weight_quantizer.set_scale_and_zp()
            lin_out = self.lin_out[-1]
            final_lin = Linear.from_float(
                lin_out,
                weight_qparams={
                    "qscheme": lin_out.weight_quantizer.method,
                    "dtype": lin_out.weight_quant_dtype,
                    "zero_point": lin_out.weight_quantizer.zero_point,
                    "scale": lin_out.weight_quantizer.scale,
                    "quant_min": lin_out.weight_quantizer.quant_min,
                    "quant_max": lin_out.weight_quantizer.quant_max,
                },
            )
            self.final_linear = torch.nn.Sequential(self.lin_out_in_quant[-1], final_lin, self.lin_out_out_quant[-1])
        self.conformer.prep_torch_quant()



def train_step(*, model: Model, data, run_ctx, **kwargs):

    raw_audio = data["raw_audio"]  # [B, T', F]
    raw_audio_len = data["raw_audio:size1"].to("cpu")  # [B]

    labels = data["labels"]  # [B, N] (sparse)
    labels_len = data["labels:size1"]  # [B, N]

    logprobs_list, audio_features_len = model(
        raw_audio=raw_audio,
        raw_audio_len=raw_audio_len,
    )
    for logprobs, layer_index, scale in zip(logprobs_list, model.return_layers, model.scales):
        transposed_logprobs = torch.permute(logprobs, (1, 0, 2))  # CTC needs [T, B, F]
        ctc_loss = nn.functional.ctc_loss(
            transposed_logprobs,
            labels,
            input_lengths=audio_features_len,
            target_lengths=labels_len,
            blank=model.train_config.label_target_size,
            reduction="sum",
            zero_infinity=True,
        )
        num_phonemes = torch.sum(labels_len)
        run_ctx.mark_as_loss(
            name=f"ctc_loss_layer{layer_index + 1}", loss=ctc_loss, scale=scale, inv_norm_factor=num_phonemes
        )


def prior_init_hook(run_ctx, **kwargs):
    # we are storing durations, but call it output.hdf to match
    # the default output of the ReturnnForwardJob
    run_ctx.sum_probs = None
    run_ctx.sum_frames = 0


def prior_finish_hook(run_ctx, **kwargs):
    all_frames = run_ctx.sum_frames.detach().cpu().numpy()
    all_probs = run_ctx.sum_probs.detach().cpu().numpy()
    average_probs = all_probs / all_frames
    log_average_probs = np.log(average_probs)
    print("Prior sum in std-space (should be close to 1.0):", np.sum(average_probs))
    with open("prior.txt", "w") as f:
        np.savetxt(f, log_average_probs, delimiter=" ")
    print("Saved prior in prior.txt in +log space.")


def prior_step(*, model: Model, data, run_ctx, **kwargs):
    raw_audio = data["raw_audio"]  # [B, T', F]
    raw_audio_len = data["raw_audio:size1"]  # [B]

    logprobs, audio_features_len = model(
        raw_audio=raw_audio,
        raw_audio_len=raw_audio_len,
    )
    logprobs = logprobs[-1]

    probs = torch.exp(logprobs)
    run_ctx.sum_frames = run_ctx.sum_frames + torch.sum(audio_features_len)
    if run_ctx.sum_probs is None:
        run_ctx.sum_probs = torch.sum(probs, dim=(0, 1))
    else:
        run_ctx.sum_probs += torch.sum(probs, dim=(0, 1))


def mem_init_hook(run_ctx, **kwargs):
    run_ctx.engine._model.prep_quant()
    for name, param in run_ctx.engine._model.state_dict().items():
        # if "bias" in name:
        #     print(name)
        #     print(param)
        #     assert False, name
        if "weight" in name and not "memristor" in name:
            print(name)
            if any(x in name for x in ["linear", "conv"]):
                digital_front = getattr(run_ctx.engine._model.train_config, "frontend_digital", False)
                if not any(x in name for x in ["final"] + (["frontend"] if digital_front else [])):
                    assert False, (name, "There should not be a non memristor weight here")
    print("Save model under converted_model.pt")
    torch.save({"model": run_ctx.engine._model.state_dict(), "epoch": 500, "step": run_ctx.engine._train_step}, "converted_model.pt")

def mem_finish_hook(run_ctx, **kwargs):
    pass

def mem_step(*, model: Model, data, run_ctx, **kwargs):
    pass

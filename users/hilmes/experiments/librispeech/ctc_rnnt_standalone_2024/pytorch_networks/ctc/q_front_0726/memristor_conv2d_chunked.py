"""
MemristorConv2d evaluated in time chunks.

SynaptogenML's MemristorConv2d materialises one entry per (position, output channel, input
channel, kernel tap) and bit plane, i.e. ~B*T*F*out*in*9 floats; for the VGG frontend at the
100 Hz feature rate a single 35 s utterance needs >50 GB. Splitting the time axis with a
one-frame halo (kernel 3, same padding, stride 1) gives the same result as the unchunked
conv: the halo rows replace the zero padding the library would apply at the chunk borders.
"""

from typing import Optional, Tuple

import torch
from torch import nn


class ChunkedMemristorConv2d(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int],
        stride: Tuple[int, int],
        padding: Tuple[int, int],
        groups: int,
        weight_precision: int,
        converter_hardware_settings,
        bias: bool = True,
        max_cells: int = 2**28,
        tiling: Optional[int] = None,
    ):
        super().__init__()
        assert tuple(stride) == (1, 1) and tuple(padding) == (kernel_size[0] // 2, kernel_size[1] // 2), (
            "chunking assumes stride 1 and same padding", stride, padding, kernel_size)
        conv_kwargs = dict(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=tuple(kernel_size),
            stride=tuple(stride),
            padding=tuple(padding),
            groups=groups,
            weight_precision=weight_precision,
            converter_hardware_settings=converter_hardware_settings,
            bias=bias,
        )
        if tiling is None:
            from synaptogen_ml.memristor_modules.conv import MemristorConv2d
            self.conv = MemristorConv2d(**conv_kwargs)
        else:
            # one ADC per <tiling>-row tile like TiledMemristorLinear (needs the tiled-conv SynaptogenML pin)
            from synaptogen_ml.memristor_modules.conv import TiledMemristorConv2d
            self.conv = TiledMemristorConv2d(**conv_kwargs, memristor_inputs=tiling, memristor_outputs=128)
        # same attributes as Conv2dQuant, the frontend reads them for mask_pool
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride, self.padding = tuple(kernel_size), tuple(stride), tuple(padding)
        self.halo = kernel_size[0] // 2
        self.cells_per_position = out_channels * (in_channels // groups) * kernel_size[0] * kernel_size[1]
        self.max_cells = max_cells

    def init_from_conv_quant(self, **kwargs):
        self.conv.init_from_conv_quant(**kwargs)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        :param tensor: [B, C, T, F]
        :return: [B, C', T, F]
        """
        batch, _, time, freq = tensor.shape
        chunk = max(1, self.max_cells // (batch * freq * self.cells_per_position))
        if time <= chunk:
            return self.conv(tensor)
        outputs = []
        for t0 in range(0, time, chunk):
            t1 = min(time, t0 + chunk)
            a, b = max(0, t0 - self.halo), min(time, t1 + self.halo)
            out = self.conv(tensor[:, :, a:b])
            outputs.append(out[:, :, t0 - a : t0 - a + (t1 - t0)])
        return torch.cat(outputs, dim=2)

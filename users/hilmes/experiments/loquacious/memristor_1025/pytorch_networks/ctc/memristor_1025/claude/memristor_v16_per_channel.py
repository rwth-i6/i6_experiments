# Port of librispeech/ctc_rnnt_standalone_2024/pytorch_networks/ctc/qat_0711/memristor_v16_per_channel.py (copied 2026-12-01 by energy-loq).
# Only package-relative imports are changed; keep in sync with the source by re-copying.
"""Per-output-channel weight ranges on the crossbar (2026-09-17).

Training side: ``WeightQuantizer(method="per_channel_symmetric")`` in memristor_v16_modules.py
(one range per output channel = per crossbar column). Device side: the pinned SynaptogenML
``TiledMemristorLinear`` only knows a scalar weight scale (``output_factor``), so the subclass
below programs the integer levels (scale folded out) and re-applies the per-channel scale after
the ADC sum. This is exact: a column scale is a digital factor per output, the analog part of
the crossbar is unchanged. Per-tensor ranges keep using the plain class.
"""
import torch
from torch import nn

_CLS_CACHE = {}


def tiled_memristor_linear_cls(weight_quant_method: str):
    """TiledMemristorLinear for per-tensor ranges, the per-channel subclass otherwise."""
    try:
        from synaptogen_ml.memristor_modules.linear import TiledMemristorLinear
    except ModuleNotFoundError:
        from torch_memristor.memristor_modules import TiledMemristorLinear
    if weight_quant_method != "per_channel_symmetric":
        return TiledMemristorLinear
    if TiledMemristorLinear not in _CLS_CACHE:
        _CLS_CACHE[TiledMemristorLinear] = _make_per_channel_cls(TiledMemristorLinear)
    return _CLS_CACHE[TiledMemristorLinear]


class _UnitQuantizer:
    """Weight quantizer stand-in for the init: the shim weights are already integer levels."""

    scale = 1.0

    def __call__(self, weight):
        return weight


class _LevelShim:
    """Duck-typed LinearQuant carrying integer levels and the pre-divided bias."""

    def __init__(self, levels, bias):
        self.weight = levels
        self.weight_quantizer = _UnitQuantizer()
        self.bias = bias


def _make_per_channel_cls(base):
    class PerChannelTiledMemristorLinear(base):
        def __init__(self, in_features, out_features, *args, **kwargs):
            super().__init__(in_features, out_features, *args, **kwargs)
            # overwritten by init_from_linear_quant / load_state_dict
            self.channel_scale = nn.Parameter(torch.ones(out_features), requires_grad=False)
            # SynaptogenML's forward asserts output_factor != 1.0 as an "initialized?" check. With
            # the weight scale folded out, output_factor = act_scale * quant_max, which IS exactly
            # 1.0 for the positional-encoding projection (sinusoidal inputs in [-1, 1]) -> every
            # per-channel recognition crashed there (2026-09-23). Keep a power-of-two factor in
            # channel_scale instead (exact), also after loading a conversion checkpoint.
            self.register_load_state_dict_post_hook(lambda module, incompatible: module._fold_unit_factor())

        def _fold_unit_factor(self):
            with torch.no_grad():
                while bool(self.output_factor == 1.0):
                    self.output_factor.mul_(0.5)
                    self.channel_scale.mul_(2.0)

        def init_from_linear_quant(self, activation_quant, linear_quant, num_cycles_init, correction_settings):
            quantizer = linear_quant.weight_quantizer
            quantizer.set_scale_and_zp()
            scale = quantizer.scale.detach().float().reshape(-1)  # [out]
            assert scale.numel() == self.out_features, (scale.shape, self.out_features)
            quant_weight = quantizer(linear_quant.weight).detach()
            levels = torch.round(quant_weight / scale[:, None])  # integers in [quant_min, quant_max]
            bias = linear_quant.bias
            if bias is not None:
                # the base forward adds the bias before our column scale: (x + b/s) * s = x*s + b
                bias = nn.Parameter((bias.detach() / scale).clone(), requires_grad=False)
            super().init_from_linear_quant(
                activation_quant=activation_quant,
                linear_quant=_LevelShim(levels, bias),
                num_cycles_init=num_cycles_init,
                correction_settings=correction_settings,
            )
            self.channel_scale = nn.Parameter(scale.clone(), requires_grad=False)
            self._fold_unit_factor()

        def forward(self, inputs):
            return super().forward(inputs) * self.channel_scale

    return PerChannelTiledMemristorLinear

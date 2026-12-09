# Port of librispeech/ctc_rnnt_standalone_2024/pytorch_networks/ctc/qat_0711/memristor_v16_cfg.py (copied 2026-12-01 by energy-loq).
# Only package-relative imports are changed; keep in sync with the source by re-copying.
"""
v14 adds weight sparsity / pruning
"""

from dataclasses import dataclass, field

import torch
from torch import nn
from typing import Callable, Optional, Union, Dict, Literal, List

from i6_models.parts.frontend.vgg_act import VGG4LayerActFrontendV1Config
from i6_models.config import ModuleFactoryV1, ModelConfiguration
from i6_models.primitives.feature_extraction import LogMelFeatureExtractionV1Config
try:
    from synaptogen_ml.memristor_modules.memristor import DacAdcHardwareSettings
    from synaptogen_ml.memristor_modules.config import CycleCorrectionSettings
except ModuleNotFoundError:
    from torch_memristor.memristor_modules import DacAdcHardwareSettings, CycleCorrectionSettings


@dataclass
class ThresholdPruningConfig:
    """Prune weights whose absolute value is below a fixed threshold.

    :param prune_before_quant: if True the prune mask is computed and applied on the raw
        (continuous) weight *before* the weight quantizer; if False pruning is applied to the
        already fake-quantized weight, so the zeros live on the quantization grid.
    """
    start_epoch: int
    threshold: float
    prune_before_quant: bool

    def apply(self, weight: torch.Tensor, training: bool) -> torch.Tensor:
        from returnn.torch.context import get_run_ctx
        if training and get_run_ctx().epoch < self.start_epoch:
            return weight
        return weight * (weight.abs() >= self.threshold).to(weight.dtype)


@dataclass
class PercentilePruningConfig:
    """Prune the bottom `percentile` fraction of weights by absolute value (value in [0, 1]).

    :param prune_before_quant: if True the prune mask is computed and applied on the raw
        (continuous) weight *before* the weight quantizer; if False pruning is applied to the
        already fake-quantized weight, so the zeros live on the quantization grid. Computing the
        percentile on the continuous weights gives the requested sparsity more reliably, since the
        fake-quantized weights are tied to a discrete grid.
    """
    start_epoch: int
    percentile: float
    prune_before_quant: bool

    def apply(self, weight: torch.Tensor, training: bool) -> torch.Tensor:
        from returnn.torch.context import get_run_ctx
        if training and get_run_ctx().epoch < self.start_epoch:
            return weight
        cutoff = torch.quantile(weight.abs(), self.percentile)
        return weight * (weight.abs() >= cutoff).to(weight.dtype)


@dataclass
class PercentileThresholdPruningConfig:
    """Percentile pruning with a fixed threshold applied on top (union of both masks).

    A weight is pruned if it is in the bottom `percentile` fraction by absolute value OR its
    absolute value is below `threshold`, i.e. kept iff ``|w| >= max(percentile_cutoff, threshold)``.
    Intended for applying a threshold at recognition on top of a percentile-pruned training
    without un-pruning weights between the threshold and a larger percentile cutoff.

    :param prune_before_quant: if True the prune mask is computed and applied on the raw
        (continuous) weight *before* the weight quantizer; if False pruning is applied to the
        already fake-quantized weight, so the zeros live on the quantization grid.
    """
    start_epoch: int
    percentile: float
    threshold: float
    prune_before_quant: bool

    def apply(self, weight: torch.Tensor, training: bool) -> torch.Tensor:
        from returnn.torch.context import get_run_ctx
        if training and get_run_ctx().epoch < self.start_epoch:
            return weight
        cutoff = torch.clamp_min(torch.quantile(weight.abs(), self.percentile), self.threshold)
        return weight * (weight.abs() >= cutoff).to(weight.dtype)


@dataclass
class TilePruningConfig:
    """Structured pruning: zero whole ``tile_size`` x ``tile_size`` tiles of the [out, in] weight.

    Tiles are ranked per matrix by their L2 norm and the lowest ``tile_fraction`` of them are
    dropped, so every bit-slice crossbar of a dropped tile disappears from the mapping (the
    energy report counts them as inactive arrays). The mask is recomputed every step on the
    continuous weight (``prune_before_quant`` kept for symmetry with the other configs; only
    True is meaningful). Weights whose dims are no multiple of ``tile_size`` (depthwise conv)
    are left untouched; pointwise convs [out, in, 1] are treated as [out, in].
    """
    start_epoch: int
    tile_fraction: float
    prune_before_quant: bool
    tile_size: int = 128

    def tile_mask(self, weight: torch.Tensor) -> Optional[torch.Tensor]:
        """[out, in] keep-mask (1 = keep), or None if the weight is not tileable / nothing dropped."""
        if weight.dim() < 2:
            return None
        w2 = weight.reshape(weight.shape[0], -1)
        out_f, in_f, ts = w2.shape[0], w2.shape[1], self.tile_size
        if out_f % ts or in_f % ts:
            return None
        nr, nc = out_f // ts, in_f // ts
        num_drop = int(round(self.tile_fraction * nr * nc))
        if num_drop <= 0:
            return None
        norms = w2.detach().float().reshape(nr, ts, nc, ts).pow(2).sum(dim=(1, 3))  # [nr, nc]
        cutoff = torch.kthvalue(norms.flatten(), num_drop).values
        keep = (norms > cutoff).to(weight.dtype)  # ties at the cutoff are dropped as well
        return keep[:, None, :, None].expand(nr, ts, nc, ts).reshape(out_f, in_f)

    def apply(self, weight: torch.Tensor, training: bool) -> torch.Tensor:
        from returnn.torch.context import get_run_ctx
        if training and get_run_ctx().epoch < self.start_epoch:
            return weight
        mask = self.tile_mask(weight)
        if mask is None:
            return weight
        return (weight.reshape(weight.shape[0], -1) * mask).reshape(weight.shape)


@dataclass
class TilePruningConfigV2(TilePruningConfig):
    """TilePruningConfig with module exclusion (2026-09-18): ``skip_pos_enc`` leaves the
    positional-encoding projection (linear_pos) unpruned. Separate class so the serialized dicts
    (and job hashes) of the existing TilePruningConfig runs stay unchanged."""
    skip_pos_enc: bool = False


@dataclass
class TilePruningConfigV3(TilePruningConfigV2):
    """TilePruningConfigV2 + tile ranking ``criterion`` (2026-10-24, noft study): "l2" (Frobenius, = V2), "l1"
    (sum |w|) or "inw" (sum_ij |w_ij| E|x_j|; E|x_j| per input column from the json at ``input_stats_path``,
    keyed by the LinearQuant's module name, which LinearQuant passes as ``key``). Own class: V2 dicts/hashes unchanged."""
    criterion: str = "l2"
    input_stats_path: Optional[str] = None
    per_matrix = True  # class attribute, not a field: LinearQuant routes apply(..., key=<module name>)

    def _input_stats(self, key: str) -> torch.Tensor:
        cache = self.__dict__.setdefault("_input_stats_cache", {})
        if "_json" not in cache:
            import json
            assert self.input_stats_path is not None, "criterion 'inw' needs input_stats_path"
            with open(self.input_stats_path) as f:
                cache["_json"] = json.load(f)
        if key not in cache:
            assert key in cache["_json"], f"no input statistics for {key!r} in {self.input_stats_path}"
            cache[key] = torch.tensor(cache["_json"][key], dtype=torch.float32)
        return cache[key]

    def tile_mask(self, weight: torch.Tensor, key: Optional[str] = None) -> Optional[torch.Tensor]:
        """as TilePruningConfig.tile_mask, tiles scored by ``criterion`` instead of the squared L2 norm"""
        if weight.dim() < 2:
            return None
        w2 = weight.reshape(weight.shape[0], -1)
        out_f, in_f, ts = w2.shape[0], w2.shape[1], self.tile_size
        if out_f % ts or in_f % ts:
            return None
        nr, nc = out_f // ts, in_f // ts
        num_drop = int(round(self.tile_fraction * nr * nc))
        if num_drop <= 0:
            return None
        w = w2.detach().float()
        if self.criterion == "l2":
            scores = w.pow(2)
        elif self.criterion == "l1":
            scores = w.abs()
        elif self.criterion == "inw":
            assert key is not None, "criterion 'inw' needs the module name as key"
            stats = self._input_stats(key).to(w.device)
            assert stats.numel() == in_f, f"{key}: {stats.numel()} input statistics for {in_f} input columns"
            scores = w.abs() * stats[None, :]
        else:
            raise NotImplementedError(f"unknown tile criterion {self.criterion!r}")
        scores = scores.reshape(nr, ts, nc, ts).sum(dim=(1, 3))  # [nr, nc]
        cutoff = torch.kthvalue(scores.flatten(), num_drop).values
        keep = (scores > cutoff).to(weight.dtype)  # ties at the cutoff are dropped as well
        return keep[:, None, :, None].expand(nr, ts, nc, ts).reshape(out_f, in_f)

    def apply(self, weight: torch.Tensor, training: bool, key: Optional[str] = None) -> torch.Tensor:
        from returnn.torch.context import get_run_ctx
        if training and get_run_ctx().epoch < self.start_epoch:
            return weight
        mask = self.tile_mask(weight, key=key)
        if mask is None:
            return weight
        return (weight.reshape(weight.shape[0], -1) * mask).reshape(weight.shape)


WeightPruningConfig = Union[
    ThresholdPruningConfig, PercentilePruningConfig, PercentileThresholdPruningConfig, TilePruningConfig,
    TilePruningConfigV2, TilePruningConfigV3,
]


@dataclass
class GaussianWeightNoiseConfig:
    """Per-bit Gaussian noise simulating memristor read uncertainty."""
    dev: float
    start_epoch: int

    def apply(self, weight: torch.Tensor, weight_quantizer, weight_bit_prec: int, training: bool) -> torch.Tensor:
        from returnn.torch.context import get_run_ctx
        if training and get_run_ctx().epoch < self.start_epoch:
            return weight
        for i in range(weight_bit_prec - 1):
            mean = 2 * (-weight_quantizer.zero_point).expand(weight.shape).to(weight.device).to(torch.float32)
            std = (torch.tensor(self.dev) * (2 ** i)).expand(weight.shape).to(weight.device).to(torch.float32)
            std = 2**0.5 * std
            noise = torch.normal(mean=mean, std=std).to(weight.device) * weight_quantizer.scale
            weight = weight + noise
        return weight


@dataclass
class BitFlipWeightNoiseConfig:
    """Per-bit random bit-flip noise simulating memristor programming errors.

    Each bit of the quantized weight is independently flipped (0→1 or 1→0)
    with probability `p`, modelling a device being programmed into the wrong state.
    """
    p: float
    start_epoch: int

    def apply(self, weight: torch.Tensor, weight_quantizer, weight_bit_prec: int, training: bool) -> torch.Tensor:
        from returnn.torch.context import get_run_ctx
        if training and get_run_ctx().epoch < self.start_epoch:
            return weight
        scale = weight_quantizer.scale.to(weight.device).to(torch.float32)
        zero_point = weight_quantizer.zero_point.to(weight.device).to(torch.int32)
        n = weight_bit_prec
        bit_mask = (1 << n) - 1
        # Re-quantize to signed integer, then extract the n-bit pattern
        q_int = (weight.to(torch.float32) / scale).round().to(torch.int32) + zero_point
        q_bits = q_int & bit_mask
        # Flip each bit independently with probability p
        for i in range(n):
            flip_mask = torch.bernoulli(
                torch.full(weight.shape, self.p, dtype=torch.float32, device=weight.device)
            ).to(torch.int32)
            q_bits = q_bits ^ (flip_mask * (1 << i))
        q_bits = q_bits & bit_mask
        # Convert n-bit unsigned back to signed (two's complement)
        sign_bit_val = 1 << (n - 1)
        q_signed = (q_bits ^ sign_bit_val) - sign_bit_val
        # Dequantize
        return (q_signed - zero_point).to(weight.dtype) * scale


WeightNoiseConfig = Union[GaussianWeightNoiseConfig, BitFlipWeightNoiseConfig]


@dataclass(kw_only=True)
class VGG4LayerActFrontendV1Config_mod(VGG4LayerActFrontendV1Config):
    activation: Optional[Union[nn.Module, Callable[[torch.Tensor], torch.Tensor]]]
    activation_str: str = ""

    @classmethod
    def from_dict(cls, d):
        d = d.copy()
        activation_str = d.pop("activation_str")
        if activation_str == "ReLU":
            from torch.nn import ReLU

            activation = ReLU()
        else:
            assert False, "Unsupported activation %s" % d["activation_str"]
        d["activation"] = activation
        return VGG4LayerActFrontendV1Config(**d)


@dataclass
class ConformerPositionwiseFeedForwardQuantV4Config(ModelConfiguration):
    """
    Attributes:
        input_dim: input dimension
        hidden_dim: hidden dimension (normally set to 4*input_dim as suggested by the paper)
        dropout: dropout probability
        activation: activation function
    """

    input_dim: int
    hidden_dim: int
    dropout: float
    weight_bit_prec: Union[int, float]
    activation_bit_prec: Union[int, float]
    weight_quant_dtype: torch.dtype
    weight_quant_method: str
    activation_quant_dtype: torch.dtype
    activation_quant_method: str
    moving_average: Optional[float]  # Moving average for input quantization
    converter_hardware_settings: Optional[DacAdcHardwareSettings]
    num_cycles: int
    weight_noise: Optional[WeightNoiseConfig]
    correction_settings: Optional[CycleCorrectionSettings]
    weight_dropout: float
    weight_pruning: Optional[WeightPruningConfig]
    activation: Callable[[torch.Tensor], torch.Tensor] = nn.functional.silu

@dataclass
class ConformerPosEmbConfig(ModelConfiguration):
    learnable_pos_emb: bool
    rel_pos_clip: Optional[int]
    with_linear_pos: bool
    with_pos_bias: bool
    separate_pos_emb_per_head: bool
    pos_emb_dropout: float

@dataclass
class QuantizedConformerMHSARelPosV1Config(ModelConfiguration):

    input_dim: int
    num_att_heads: int
    with_bias: bool
    att_weights_dropout: float
    weight_quant_dtype: torch.dtype
    weight_quant_method: str
    activation_quant_dtype: torch.dtype
    activation_quant_method: str
    dot_quant_dtype: torch.dtype
    dot_quant_method: str
    Av_quant_dtype: torch.dtype
    Av_quant_method: str
    bit_prec_W_i: Union[int, float]
    bit_prec_W_o: Union[int, float]
    bit_prec_learn_emb: Union[int, float]
    activation_bit_prec: Union[int, float]
    moving_average: Optional[float]  # Moving average for input quantization
    dropout: float
    quant_in_linear: bool
    converter_hardware_settings: Optional[DacAdcHardwareSettings]
    pos_enc_converter_hardware_settings: Optional[DacAdcHardwareSettings]
    num_cycles: int
    correction_settings: Optional[CycleCorrectionSettings]
    weight_noise: Optional[WeightNoiseConfig]
    learnable_pos_emb: bool
    rel_pos_clip: Optional[int]
    with_linear_pos: bool
    with_pos_bias: bool
    separate_pos_emb_per_head: bool
    pos_emb_dropout: float
    dropout_broadcast_axes: Optional[Literal["B", "T", "BT"]]
    weight_dropout: float
    weight_pruning: Optional[WeightPruningConfig]

    def __post_init__(self) -> None:
        super().__post_init__()
        assert self.input_dim % self.num_att_heads == 0, "input_dim must be divisible by num_att_heads"
        assert self.dropout_broadcast_axes in [
            None,
            "B",
            "T",
            "BT",
        ], "invalid value, supported are None, 'B', 'T' and 'BT'"


@dataclass
class ConformerConvolutionQuantV4Config(ModelConfiguration):
    """
    Attributes:
        channels: number of channels for conv layers
        kernel_size: kernel size of conv layers
        dropout: dropout probability
        activation: activation function applied after normalization
        norm: normalization layer with input of shape [N,C,T]
    """

    channels: int
    kernel_size: int
    dropout: float
    activation: Union[nn.Module, Callable[[torch.Tensor], torch.Tensor]]
    norm: Union[nn.Module, Callable[[torch.Tensor], torch.Tensor]]
    weight_bit_prec: Union[int, float]
    activation_bit_prec: Union[int, float]
    weight_quant_dtype: torch.dtype
    weight_quant_method: str
    activation_quant_dtype: torch.dtype
    activation_quant_method: str
    moving_average: Optional[float]  # Moving average for input quantization
    converter_hardware_settings: Optional[DacAdcHardwareSettings]
    num_cycles: int
    correction_settings: Optional[CycleCorrectionSettings]
    weight_noise: Optional[WeightNoiseConfig]
    weight_dropout: float
    weight_pruning: Optional[WeightPruningConfig]

    def check_valid(self):
        assert self.kernel_size % 2 == 1, "ConformerConvolutionV1 only supports odd kernel sizes"

    def __post_init__(self):
        super().__post_init__()
        self.check_valid()


@dataclass
class ConformerBlockQuantV1Config(ModelConfiguration):
    """
    Attributes:
        ff_cfg: Configuration for ConformerPositionwiseFeedForwardV1 (first ff, or both if ff2_cfg is None)
        ff2_cfg: Optional separate config for the second ff module; if None, ff_cfg is reused
        mhsa_cfg: Configuration for ConformerMHSAV1
        conv_cfg: Configuration for ConformerConvolutionV1
    """

    # nested configurations
    ff_cfg: ConformerPositionwiseFeedForwardQuantV4Config
    mhsa_cfg: QuantizedConformerMHSARelPosV1Config
    conv_cfg: ConformerConvolutionQuantV4Config
    ff2_cfg: Optional[ConformerPositionwiseFeedForwardQuantV4Config] = None
    modules: List[str] = field(default_factory=lambda: ["ff", "mhsa", "conv", "ff"])
    scales: List[float] = field(default_factory=lambda: [0.5, 1.0, 1.0, 0.5])


@dataclass
class ConformerEncoderQuantV1Config(ModelConfiguration):
    """
    Attributes:
        num_layers: Number of conformer layers in the conformer encoder
        frontend: A pair of ConformerFrontend and corresponding config
        block_cfg: Configuration for ConformerBlockV1
    """

    num_layers: int

    # nested configurations
    frontend: ModuleFactoryV1
    block_cfg: Union[ConformerBlockQuantV1Config, List[ConformerBlockQuantV1Config]]


@dataclass
class SpecaugConfig(ModelConfiguration):
    repeat_per_n_frames: int
    max_dim_time: int
    num_repeat_feat: int
    max_dim_feat: int

    @classmethod
    def from_dict(cls, d):
        d = d.copy()
        return SpecaugConfig(**d)


@dataclass
class QuantModelTrainConfigV16:
    feature_extraction_config: LogMelFeatureExtractionV1Config
    frontend_config: VGG4LayerActFrontendV1Config
    specaug_config: SpecaugConfig
    pos_emb_config: ConformerPosEmbConfig
    specauc_start_epoch: int
    label_target_size: int
    conformer_size: int
    num_layers: int
    num_heads: int
    ff_dim: int
    att_weights_dropout: float
    conv_dropout: float
    ff_dropout: float
    mhsa_dropout: float
    conv_kernel_size: int
    final_dropout: float
    dropout_broadcast_axes: Optional[Literal["B", "T", "BT"]]
    weight_quant_dtype: Union[torch.dtype, str]
    weight_quant_method: str
    activation_quant_dtype: Union[torch.dtype, str]
    activation_quant_method: str
    dot_quant_dtype: Union[torch.dtype, str]
    dot_quant_method: str
    Av_quant_dtype: Union[torch.dtype, str]
    Av_quant_method: str
    moving_average: Optional[float]  # default if enabled should be 0.01, if set enables moving average
    weight_bit_prec: Union[int, float, List[Union[int, float, Dict[str, Union[int, float]]]]]
    activation_bit_prec: Union[int, float]
    quantize_output: bool
    quant_in_linear: bool
    converter_hardware_settings: Optional[DacAdcHardwareSettings]
    pos_enc_converter_hardware_settings: Optional[DacAdcHardwareSettings]
    num_cycles: int
    correction_settings: Optional[CycleCorrectionSettings]
    weight_noise: Optional[WeightNoiseConfig]
    module_list: List[str]
    module_scales: List[float]
    aux_ctc_loss_layers: Optional[List[int]]
    aux_ctc_loss_scales: Optional[List[float]]
    weight_dropout: float
    weight_pruning: Optional[WeightPruningConfig]

    @classmethod
    def from_dict(cls, d):
        d = d.copy()
        d["feature_extraction_config"] = LogMelFeatureExtractionV1Config(**d["feature_extraction_config"])
        d["frontend_config"] = VGG4LayerActFrontendV1Config_mod.from_dict(d["frontend_config"])
        d["specaug_config"] = SpecaugConfig.from_dict(d["specaug_config"])
        d["converter_hardware_settings"] = DacAdcHardwareSettings(**d["converter_hardware_settings"]) if d["converter_hardware_settings"] is not None else None
        d["pos_enc_converter_hardware_settings"] = DacAdcHardwareSettings(**d["pos_enc_converter_hardware_settings"]) if d["pos_enc_converter_hardware_settings"] is not None else None
        d["correction_settings"] = CycleCorrectionSettings(**d["correction_settings"]) if d["correction_settings"] is not None else None
        d["pos_emb_config"] = ConformerPosEmbConfig(**d["pos_emb_config"])
        if d.get("weight_pruning") is not None:
            pruning_d = d["weight_pruning"]
            if "tile_fraction" in pruning_d:
                # tile_cls = TilePruningConfigV2 if "skip_pos_enc" in pruning_d else TilePruningConfig
                # extra = {"skip_pos_enc": pruning_d["skip_pos_enc"]} if "skip_pos_enc" in pruning_d else {}
                tile_cls = TilePruningConfigV2 if "skip_pos_enc" in pruning_d else TilePruningConfig
                extra = {"skip_pos_enc": pruning_d["skip_pos_enc"]} if "skip_pos_enc" in pruning_d else {}
                if "criterion" in pruning_d:  # V3 (2026-10-24)
                    tile_cls = TilePruningConfigV3
                    extra.update(criterion=pruning_d["criterion"], input_stats_path=pruning_d["input_stats_path"])
                d["weight_pruning"] = tile_cls(
                    start_epoch=pruning_d["start_epoch"],
                    tile_fraction=pruning_d["tile_fraction"],
                    prune_before_quant=pruning_d["prune_before_quant"],
                    tile_size=pruning_d.get("tile_size", 128),
                    **extra,
                )
            elif "threshold" in pruning_d and "percentile" in pruning_d:
                d["weight_pruning"] = PercentileThresholdPruningConfig(
                    start_epoch=pruning_d["start_epoch"],
                    percentile=pruning_d["percentile"],
                    threshold=pruning_d["threshold"],
                    prune_before_quant=pruning_d["prune_before_quant"],
                )
            elif "threshold" in pruning_d:
                d["weight_pruning"] = ThresholdPruningConfig(
                    start_epoch=pruning_d["start_epoch"],
                    threshold=pruning_d["threshold"],
                    prune_before_quant=pruning_d["prune_before_quant"],
                )
            elif "percentile" in pruning_d:
                d["weight_pruning"] = PercentilePruningConfig(
                    start_epoch=pruning_d["start_epoch"],
                    percentile=pruning_d["percentile"],
                    prune_before_quant=pruning_d["prune_before_quant"],
                )
            else:
                raise NotImplementedError(f"Cannot determine pruning type from keys: {list(pruning_d.keys())}")
        else:
            d["weight_pruning"] = None

        for name in ["weight_quant_dtype", "activation_quant_dtype", "dot_quant_dtype", "Av_quant_dtype"]:
            if d[name] == "qint8":
                weight_dtype = torch.qint8
            elif d[name] == "quint8":
                weight_dtype = torch.quint8
            else:
                raise NotImplementedError
            d[name] = weight_dtype
        if d.get("weight_noise") is not None:
            noise_d = d["weight_noise"]
            if "dev" in noise_d:
                d["weight_noise"] = GaussianWeightNoiseConfig(dev=noise_d["dev"], start_epoch=noise_d["start_epoch"])
            elif "p" in noise_d:
                d["weight_noise"] = BitFlipWeightNoiseConfig(p=noise_d["p"], start_epoch=noise_d["start_epoch"])
            else:
                raise NotImplementedError(f"Cannot determine noise type from keys: {list(noise_d.keys())}")
        else:
            d["weight_noise"] = None
        return QuantModelTrainConfigV16(**d)

    def __post_init__(self):
        if isinstance(self.weight_bit_prec, list):
            assert len(self.weight_bit_prec) == self.num_layers, (
                f"weight_bit_prec list length {len(self.weight_bit_prec)} must match num_layers {self.num_layers}"
            )
            _valid_keys = {"ff", "ff1", "ff2", "mhsa", "conv"}
            for entry in self.weight_bit_prec:
                if isinstance(entry, dict):
                    assert set(entry.keys()) <= _valid_keys, (
                        f"weight_bit_prec dict keys must be a subset of {_valid_keys}, got {set(entry.keys())}"
                    )
                    assert "ff" in entry or ("ff1" in entry and "ff2" in entry), (
                        "weight_bit_prec dict must contain 'ff' or both 'ff1' and 'ff2'"
                    )
                    assert "mhsa" in entry, "weight_bit_prec dict must contain 'mhsa'"
                    assert "conv" in entry, "weight_bit_prec dict must contain 'conv'"
        for param in [self.weight_quant_dtype, self.activation_quant_dtype, self.dot_quant_dtype, self.Av_quant_dtype]:
            if param == "qint8":
                param = torch.qint8
            elif param == "quint8":
                param = torch.quint8
            elif any(param == x for x in [torch.quint8, torch.qint8]):
                continue
            else:
                raise NotImplementedError

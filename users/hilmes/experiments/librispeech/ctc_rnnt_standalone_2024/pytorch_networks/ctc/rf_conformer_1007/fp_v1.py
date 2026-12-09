"""
RF (RETURNN frontend, mainline RETURNN) port of the FP CTC conformer
conformer_distill_1007/i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1.py.
Takes the same model_config_dict. Per-sequence semantics; see observations/chains/rf_port_m1_fp_state.md
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import returnn.frontend as rf
from returnn.tensor import Tensor, Dim, TensorDict

from .common_v1 import (
    LogMelFeatureExtractionV1,
    VGG4LayerActFrontendV1,
    ConformerBlockV1,
    ConformerEncoderV1,
    make_linear,
    specaugment_v1_by_length_per_seq,
)


@dataclass
class FPModelConfigV1:
    """the subset of the native ModelConfig dict that the port uses (unsupported options are asserted)"""

    feature_extraction_config: Dict[str, Any]
    frontend_config: Dict[str, Any]
    specaug_config: Dict[str, Any]
    pos_emb_config: Dict[str, Any]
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
    mhsa_with_bias: bool
    conv_kernel_size: int
    final_dropout: float
    dropout_broadcast_axes: Optional[str]
    module_list: List[str]
    module_scales: List[float]
    aux_ctc_loss_layers: Optional[List[int]]
    aux_ctc_loss_scales: Optional[List[float]]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FPModelConfigV1":
        d = dict(d)
        for k in ("feature_extraction_config", "frontend_config", "specaug_config", "pos_emb_config"):
            if not isinstance(d[k], dict):  # dataclass instance
                d[k] = dict(vars(d[k]))
        cfg = cls(**d)
        pe = cfg.pos_emb_config
        assert not pe["learnable_pos_emb"] and pe["with_linear_pos"] and pe["with_pos_bias"]
        assert pe["separate_pos_emb_per_head"]
        assert cfg.dropout_broadcast_axes is None, "only elementwise dropout is ported"
        fe = cfg.frontend_config
        assert fe.get("activation_str", "ReLU") == "ReLU"
        assert fe["conv_padding"] is None and fe["pool1_padding"] is None and fe["pool2_padding"] is None
        return cfg


class Model(rf.Module):
    """log-mel -> (SpecAugment) -> VGG4 frontend -> conformer blocks -> dropout -> linear -> log_softmax"""

    def __init__(self, model_config_dict: Dict[str, Any], **_kwargs):
        super().__init__()
        self.cfg = cfg = FPModelConfigV1.from_dict(model_config_dict)
        fe = cfg.feature_extraction_config
        fr = cfg.frontend_config
        self.feat_dim = Dim(fe["num_filters"], name="logmel")
        self.model_dim = Dim(cfg.conformer_size, name="model")
        self.ff_dim = Dim(cfg.ff_dim, name="ff")
        self.target_dim = Dim(cfg.label_target_size, name="vocab")
        self.wb_target_dim = Dim(cfg.label_target_size + 1, name="vocab_wb")
        self.blank_idx = cfg.label_target_size

        self.feature_extraction = LogMelFeatureExtractionV1(
            self.feat_dim,
            sample_rate=fe["sample_rate"],
            win_size=fe["win_size"],
            hop_size=fe["hop_size"],
            f_min=fe["f_min"],
            f_max=fe["f_max"],
            min_amp=fe["min_amp"],
            n_fft=fe.get("n_fft"),
            center=fe["center"],
        )
        assert fr["in_features"] == fe["num_filters"] and fr["out_features"] == cfg.conformer_size
        frontend = VGG4LayerActFrontendV1(
            self.feat_dim,
            self.model_dim,
            conv1_channels=fr["conv1_channels"],
            conv2_channels=fr["conv2_channels"],
            conv3_channels=fr["conv3_channels"],
            conv4_channels=fr["conv4_channels"],
            conv_kernel_size=tuple(fr["conv_kernel_size"]),
            pool1_kernel_size=tuple(fr["pool1_kernel_size"]),
            pool1_stride=fr["pool1_stride"],
            pool2_kernel_size=tuple(fr["pool2_kernel_size"]),
            pool2_stride=fr["pool2_stride"],
        )
        blocks = [
            ConformerBlockV1(
                self.model_dim,
                ff_dim=self.ff_dim,
                num_heads=cfg.num_heads,
                conv_kernel_size=cfg.conv_kernel_size,
                modules=cfg.module_list,
                scales=cfg.module_scales,
                ff_dropout=cfg.ff_dropout,
                conv_dropout=cfg.conv_dropout,
                mhsa_dropout=cfg.mhsa_dropout,
                att_weights_dropout=cfg.att_weights_dropout,
                mhsa_with_bias=cfg.mhsa_with_bias,
                pos_emb_dropout=cfg.pos_emb_config["pos_emb_dropout"],
            )
            for _ in range(cfg.num_layers)
        ]
        self.conformer = ConformerEncoderV1(self.model_dim, frontend=frontend, blocks=blocks)
        self.return_layers = cfg.aux_ctc_loss_layers or [cfg.num_layers - 1]
        self.scales = cfg.aux_ctc_loss_scales or [1.0]
        self.output_linears = rf.ModuleList(
            [make_linear(self.model_dim, self.wb_target_dim) for _ in range(len(self.return_layers))]
        )
        self.specaug_start_epoch = cfg.specauc_start_epoch

    def _specaug_active(self) -> bool:
        # TODO(rf-port): epoch from the run ctx; under graph capture this needs an aux flag (M4)
        ctx = rf.get_run_ctx()
        return bool(ctx.train_flag) and ctx.epoch >= self.specaug_start_epoch

    def __call__(self, raw_audio: Tensor, *, in_spatial_dim: Dim) -> Tuple[List[Tensor], Dim]:
        """
        :return: log-probs per return layer (scale != 0) [B, T', vocab_wb], out spatial dim
        """
        feats, feat_spatial_dim = self.feature_extraction(raw_audio, in_spatial_dim=in_spatial_dim)
        if self._specaug_active():
            sa = self.cfg.specaug_config
            feats = specaugment_v1_by_length_per_seq(
                feats,
                spatial_dim=feat_spatial_dim,
                feature_dim=self.feat_dim,
                time_min_num_masks=2,
                time_max_mask_per_n_frames=sa["repeat_per_n_frames"],
                time_mask_max_size=sa["max_dim_time"],
                freq_min_num_masks=2,
                freq_max_num_masks=sa["num_repeat_feat"],
                freq_mask_max_size=sa["max_dim_feat"],
            )
        outs, out_spatial_dim = self.conformer(
            feats, in_spatial_dim=feat_spatial_dim, return_layers=self.return_layers
        )
        log_probs_list = []
        for i, (out, scale) in enumerate(zip(outs, self.scales)):
            if scale == 0.0:
                continue
            out = rf.dropout(out, self.cfg.final_dropout)
            logits = self.output_linears[i](out)
            log_probs_list.append(rf.log_softmax(logits, axis=self.wb_target_dim))
        return log_probs_list, out_spatial_dim


def _get_data(extern_data: TensorDict, *keys: str) -> Tensor:
    for k in keys:
        if k in extern_data.data:
            return extern_data[k]
    raise KeyError(f"none of {keys} in extern_data {list(extern_data.data.keys())}")


def train_step(*, model: Model, extern_data: TensorDict, **_kwargs):
    """CTC loss summed over seqs, normalized by the summed label lengths (as native train_step)"""
    audio = _get_data(extern_data, "raw_audio", "data")
    labels = _get_data(extern_data, "labels", "classes")
    audio_spatial_dim = audio.get_time_dim_tag()
    labels_spatial_dim = labels.get_time_dim_tag()
    log_probs_list, enc_spatial_dim = model(audio, in_spatial_dim=audio_spatial_dim)
    num_labels = labels_spatial_dim.get_size_tensor(device=labels.device)
    layers = [(l, s) for l, s in zip(model.return_layers, model.scales) if s != 0.0]
    for log_probs, (layer_index, scale) in zip(log_probs_list, layers):
        loss = rf.ctc_loss(
            logits=log_probs,
            logits_normalized=True,
            targets=labels,
            input_spatial_dim=enc_spatial_dim,
            targets_spatial_dim=labels_spatial_dim,
            blank_index=model.blank_idx,
        )
        loss.mark_as_loss(
            f"ctc_loss_layer{layer_index + 1}",
            scale=scale,
            custom_inv_norm_factor=num_labels,
            use_normalized_loss=True,
        )

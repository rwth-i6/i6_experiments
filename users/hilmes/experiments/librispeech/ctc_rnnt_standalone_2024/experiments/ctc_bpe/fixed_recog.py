"""
Fixed device recognitions of finished trainings (Phase A of observations/model_size_scaling_plan.md, section 1).

Small graph on purpose: no other study function is called. Every training is re-created verbatim from its
original study (same configs, datasets and dataset prefix -> same ReturnnTrainingJob hash) and only gets a
digital single-point reference plus the device cycles with the simulator settings below. A training whose
finished.run.1 is missing is held and gets no evals (= its hash diverged from the original).
Exception: group "noise_ft" (plan section 5a) holds 12 NEW v15 finetunes of 6 bases; they train unless their base is held.
Hash check without the manager: fixed_recog_hash_check.py (same directory); noise_ft CPU test: fixed_recog_noise_ft_test.py.
State / notes: observations/chains/fixed_recog_state.md
"""
from sisyphus import tk

import copy
import os
from dataclasses import asdict
from functools import partial
from typing import cast

import numpy as np

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream

from ...data.common import DatasetSettings, build_test_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...default_tools import RETURNN_EXE, MINI_RETURNN_ROOT
from ...lm import get_arpa_lm_config
from ...pipeline import training
from ...report import build_qat_report_v2

from ..ctc_phon.tune_eval import eval_model
from .memristor import get_observer_excludes, run_memristor_cycle_eval
from .greedy_breakdown import wire_greedy_breakdown

# ---- recognition settings (one block; change before the first manager run) ----
READOUT_NOISE = "physical"  # corrected readout constants, pin READOUT_NOISE_PIN (new_v6)
NO_OUTQ = True
FAST_INFERENCE = True
LM_SCALE = 0.8
PRIOR_SCALE = 0.5
FORWARD_BATCH_SIZE = 3500000  # flat for all rows
CHIPS_SMALL_DIM = 5  # dim <= 512
CHIPS_LARGE_DIM = 3  # dim > 512
# tune_eval routes every memristor search to the 48 GB queue (L40S only); strict keeps the balancer from moving them
SEARCH_GPU = 48
SEARCH_GPU_STRICT = True
# rows with a greedy vs LM error breakdown job (CPU only, hypotheses of the evals below)
BREAKDOWN_ROWS = ("width/w8_512", "width/w4_512", "noise/v15_unifbit0.1_w8", "noise/v15_unifbit0.1_w4")
WITH_DIGITAL_REFERENCE = True  # digital lm/prior point + greedy, the same jobs the original studies ran
# row groups that get evals; drop groups to run in waves (each new conversion keeps a 2-30 GB converted_model.pt)
# ACTIVE_GROUPS = ("width", "depth", "length", "v17_50p", "best", "noise")
ACTIVE_GROUPS = ("width", "depth", "length", "v17_50p", "best", "noise", "noise_ft")

# ---- noise_ft group (plan section 5a): +25p v15 finetunes of finished v10 bases, best scalar noise vs. noise off ----
NOISE_FT_BASES = ("length/w8_300p", "length/w8_200p", "length/w4_300p", "width/w8_1024", "width/w8_1536", "depth/w8_16lay")
NOISE_FT_EPOCHS = 250  # sub-epochs = 25 passes, the noise study's finetune length
# best scalar recipe per weight bit (noisefix observations, fixed + no out-q): w8 5.66, w4 6.00
NOISE_FT_UNIFBIT = {8: 0.1, 4: 0.1}
# local rqmt as the noise study's HPC-down path; True -> its HPC chain path (cpu 12, c25g 12 h segments)
# NOISE_FT_MOVE_TO_HPC = False
NOISE_FT_MOVE_TO_HPC = True  # HPC back 2026-10-26
# already running locally (1536 unifbit, 237/250 on 10-26): stays on the local path
NOISE_FT_KEEP_LOCAL = ("UsvTcjYs6aJM",)

BASE_PREFIX = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
PREFIX_NAME = BASE_PREFIX + "/fixed_recog"

# expected ReturnnTrainingJob hashes (plan section 1), checked at graph time and by fixed_recog_hash_check.py
EXPECTED_TRAIN_HASHES = {
    "width/w8_384": "GRjjU9Bxsi4k",
    "width/w8_512": "b4JUc3ZKBZ4S",
    "width/w8_768": "r4S58VekbPsV",
    "width/w8_1024": "IlL0nA0u9b35",
    "width/w8_1536": "XGgFT9YurrK9",
    "width/w4_512": "DEnNctifNZaN",
    "width/w4_1024": "NcCX89psPUL5",
    "depth/w8_14lay": "TukZZGUp0Oqf",
    "depth/w8_16lay": "azVkvdz4H6oR",
    "length/w8_50p": "7GbV83BzkxVD",
    "length/w8_200p": "zg83wzRhKLs0",
    "length/w8_300p": "jSiTk0NF251h",
    "length/w4_200p": "YNgLuMHLbDDk",
    "length/w4_300p": "FP1i5weqK1IE",
    "v17_50p/w8_512": "5PU9lSXqd6vl",
    "v17_50p/w8_1024": "sxas2XwWMWsC",
    "best/tile_u8_long": "AxEeCYjVvrLX",
    "best/tile_u4_aggressive": "QAftg7znyWhN",
    "best/pruning_per_channel_w8": "DUpxIv0FeGiQ",
    "noise/tile_u8_gauss0.04": "zJFkiU59OS3p",
    "noise/tile_u4_gauss0.05": "G4gYlGMtynKF",
    "noise/v15_unifbit0.1_w8": "LHMh1h5QmXfn",
    "noise/v15_unifbit0.1_w4": "djvRzUMWsRcC",  # 2026-11-16: w4 sibling (noise.py, base width/w4_512)
}
# new noise_ft trainings (not run yet), checked like the above
NOISE_FT_TRAIN_HASHES = {
    "noise_ft/length_w8_300p_unifbit0.1_ep1": "TyFRwQRQDh4p",
    "noise_ft/length_w8_300p_nonoise": "IcAbrPjrg0Kt",
    "noise_ft/length_w8_200p_unifbit0.1_ep1": "I3JbLaIED6bM",
    "noise_ft/length_w8_200p_nonoise": "p7KrhSh6H5c5",
    "noise_ft/length_w4_300p_unifbit0.1_ep1": "EwQIWvpHhMJ6",
    "noise_ft/length_w4_300p_nonoise": "zHgIejI9ybYf",
    "noise_ft/width_w8_1024_unifbit0.1_ep1": "wGxRDZJkTZ5i",
    "noise_ft/width_w8_1024_nonoise": "PcSsMq1QIxrY",
    "noise_ft/width_w8_1536_unifbit0.1_ep1": "UsvTcjYs6aJM",
    "noise_ft/width_w8_1536_nonoise": "trsLTX4kHieV",
    "noise_ft/depth_w8_16lay_unifbit0.1_ep1": "caNWv4MgPIqm",
    "noise_ft/depth_w8_16lay_nonoise": "vwhSxP1ApDh1",
}
GROUP_TITLES = {
    "width": "width, v10 100p (12 layers)",
    "depth": "depth, v10 100p 512 w8",
    "length": "length, v10 512 (12 layers)",
    "v17_50p": "v17 (new study module), 50p w8",
    "best": "best per precision (finetunes, 25p)",
    "noise": "noise-trained (finetunes, 25p)",
    "noise_ft": "noise finetunes of long/wide/deep bases (+25p)",
}


def _wer(value):
    from i6_core.util import instanciate_delayed
    try:
        return float(instanciate_delayed(copy.deepcopy(value)))
    except Exception:
        return None


def _fixed_recog_report(rows, flat_report):
    """Grouped table (plan order): digital lm/prior + greedy, device LM / greedy mean (min-max, n), LM gap;
    build_qat_report_v2 of the same results below."""
    def _stats(dic):
        vals = [w for w in (_wer(v) for k, v in (dic or {}).items() if "other" in k) if w is not None]
        if not vals:
            return None, "-"
        mean = float(np.mean(vals))
        return mean, f"{mean:5.2f} ({min(vals):.2f}-{max(vals):.2f}, n={len(vals)})"

    def _single(dic):
        vals = [w for w in (_wer(v) for k, v in (dic or {}).items() if "other" in k) if w is not None]
        return (vals[0], f"{vals[0]:5.2f}") if vals else (None, "-")

    lines = [
        f"fixed device recognitions: readout_noise={READOUT_NOISE}, no_outq={NO_OUTQ}, lm {LM_SCALE} / prior "
        f"{PRIOR_SCALE}, batch {FORWARD_BATCH_SIZE}, dev-other WER",
        "",
    ]
    header = f"{'row':<28} {'train job':<14} {'dig LM':>7} {'dig gr':>7}  {'device LM':<26} {'device greedy':<26} {'gap LM':>6}"
    current_group = None
    for row in rows:
        if row["group"] == "noise_ft":
            continue  # own section below, with the base's numbers
        if row["group"] != current_group:
            current_group = row["group"]
            lines += ["", f"## {GROUP_TITLES.get(current_group, current_group)}", header]
        if row["held"]:
            lines.append(f"{row['label']:<28} {row['hash']:<14} HELD (finished.run.1 missing, hash mismatch?)")
            continue
        dig_lm, dig_lm_s = _single(row["digital"])
        _, dig_gr_s = _single(row["digital_greedy"])
        dev_lm, dev_lm_s = _stats(row["device"])
        _, dev_gr_s = _stats(row["device_greedy"])
        gap = f"{dev_lm - dig_lm:6.2f}" if dev_lm is not None and dig_lm is not None else "     -"
        lines.append(f"{row['label']:<28} {row['hash']:<14} {dig_lm_s:>7} {dig_gr_s:>7}  {dev_lm_s:<26} {dev_gr_s:<26} {gap}")

    ft_rows = [row for row in rows if row["group"] == "noise_ft"]
    if ft_rows:
        lines += ["", f"## {GROUP_TITLES['noise_ft']}",
                  "base = the v10 row it was finetuned from (same eval); d dev = device LM finetune - base", ""]
        lines.append(f"{'row':<34} {'train job':<14} {'dig LM':>7} {'dig gr':>7}  {'device LM':<26} {'device greedy':<26} "
                     f"{'gap LM':>6} | {'base dig':>8} {'base dev':>8} {'d dev':>6}")
        for row in ft_rows:
            base = row["base_row"]
            base_dig, _ = _single(base["digital"])
            base_dev, _ = _stats(base["device"])
            base_s = f"{base_dig if base_dig is not None else float('nan'):8.2f} {base_dev if base_dev is not None else float('nan'):8.2f}"
            if row["held"]:
                lines.append(f"{row['label']:<34} {row['hash']:<14} HELD (base held)")
                continue
            dig_lm, dig_lm_s = _single(row["digital"])
            _, dig_gr_s = _single(row["digital_greedy"])
            dev_lm, dev_lm_s = _stats(row["device"])
            _, dev_gr_s = _stats(row["device_greedy"])
            gap = f"{dev_lm - dig_lm:6.2f}" if dev_lm is not None and dig_lm is not None else "     -"
            d_dev = f"{dev_lm - base_dev:6.2f}" if dev_lm is not None and base_dev is not None else "     -"
            lines.append(f"{row['label']:<34} {row['hash']:<14} {dig_lm_s:>7} {dig_gr_s:>7}  {dev_lm_s:<26} {dev_gr_s:<26} "
                         f"{gap} | {base_s} {d_dev}")
    lines += ["", "", "build_qat_report_v2 view:", ""]
    try:
        lines.append(build_qat_report_v2(flat_report))
    except Exception as e:  # the grouped table above stays usable
        lines.append(f"(build_qat_report_v2 failed: {type(e).__name__}: {e})")
    return "\n".join(lines)


# def bpe_ls960_1015_fixed_recog(check_only: bool = False):
def bpe_ls960_1015_fixed_recog(check_only: bool = False, rows_out: dict = None):
    """
    :param check_only: build only the 22 trainings (no evals, no report); used by fixed_recog_hash_check.py
    :param rows_out: if given, filled with {row key: builder output} (train_config, model_config, dim, ...);
        used by memristor_device_backend.py to re-use the trainings (2026-11-03)
    :return: {row key: train job}
    """
    datasets = {}

    def _train_data(prefix):
        # dataset-build prefix identical to the original study (hash dedup)
        if prefix not in datasets:
            datasets[prefix] = build_bpe_training_datasets(
                prefix=prefix,
                librispeech_key="train-other-960",
                bpe_size=128,
                settings=train_settings,
                use_postfix=False,
            )
        return datasets[prefix]

    train_settings = DatasetSettings(
        preemphasis=0.97,
        peak_normalization=True,
        train_partition_epoch=10,
        train_seq_ordering="laplace:.1000",
    )
    label_datastream_bpe128 = cast(LabelDatastream, _train_data(BASE_PREFIX).datastreams["labels"])
    vocab_size_without_blank = label_datastream_bpe128.vocab_size

    default_returnn = {
        "returnn_exe": RETURNN_EXE,
        "returnn_root": MINI_RETURNN_ROOT,
    }

    from ...pytorch_networks.ctc.conformer_1023.i6modelsV1_VGG4LayerActFrontendV1_v6_cfg import (
        SpecaugConfig, VGG4LayerActFrontendV1Config_mod, LogMelFeatureExtractionV1Config,
    )
    from ...pytorch_networks.ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1_cfg import (
        ConformerPosEmbConfig,
    )
    from ...pytorch_networks.ctc.qat_0711.memristor_v8_cfg import QuantModelTrainConfigV8
    from ...pytorch_networks.ctc.qat_0711.memristor_v11_cfg import QuantModelTrainConfigV11
    from ...pytorch_networks.ctc.qat_0711.memristor_v15_cfg import QuantModelTrainConfigV15, UniformBitNoiseConfig
    from ...pytorch_networks.ctc.qat_0711.memristor_v16_cfg import QuantModelTrainConfigV16
    from ...pytorch_networks.ctc.qat_0711.claude.memristor_v16_dynmic_prec_cfg import (
        QuantModelTrainConfigV16 as QuantModelTrainConfigV16SubMatrix,
        GaussianWeightNoiseConfig as SubMatrixGaussianWeightNoiseConfig,
    )
    from ...pytorch_networks.ctc.qat_0711.claude.memristor_v17_dynmic_prec_cfg import (
        QuantModelTrainConfigV16 as QuantModelTrainConfigV17,
    )
    # same fields as the torch_memristor class of the originals -> identical asdict() and hashes
    from synaptogen_ml.memristor_modules import DacAdcHardwareSettings

    fe_config = LogMelFeatureExtractionV1Config(
        sample_rate=16000,
        win_size=0.025,
        hop_size=0.01,
        f_min=60,
        f_max=7600,
        min_amp=1e-10,
        num_filters=80,
        center=False,
    )
    specaug_config_full = SpecaugConfig(
        repeat_per_n_frames=25,
        max_dim_time=20,
        max_dim_feat=16,
        num_repeat_feat=5,
    )
    pos_emb_cfg = ConformerPosEmbConfig(
        learnable_pos_emb=False,
        rel_pos_clip=16,
        with_linear_pos=True,
        with_pos_bias=True,
        separate_pos_emb_per_head=True,
        pos_emb_dropout=0.0,
    )
    prior_train_dac_settings = DacAdcHardwareSettings(
        input_bits=0,
        output_precision_bits=0,
        output_range_bits=0,
        hardware_input_vmax=0.6,
        hardware_output_current_scaling=8020.0,
    )

    def _make_frontend_config(out_features):
        return VGG4LayerActFrontendV1Config_mod(
            in_features=80,
            conv1_channels=32,
            conv2_channels=64,
            conv3_channels=64,
            conv4_channels=32,
            conv_kernel_size=(3, 3),
            conv_padding=None,
            pool1_kernel_size=(2, 1),
            pool1_stride=(2, 1),
            pool1_padding=None,
            pool2_kernel_size=(2, 1),
            pool2_stride=(2, 1),
            pool2_padding=None,
            activation_str="ReLU",
            out_features=out_features,
            activation=None,
        )

    def _common_kwargs(dim, module_list):
        """fields shared by all quantized model configs of the original studies"""
        return dict(
            feature_extraction_config=fe_config,
            frontend_config=_make_frontend_config(dim),
            specaug_config=specaug_config_full,
            label_target_size=vocab_size_without_blank,
            conformer_size=dim,
            num_layers=12,
            num_heads=8,
            ff_dim=dim * 4,
            att_weights_dropout=0.1,
            conv_dropout=0.1,
            ff_dropout=0.1,
            mhsa_dropout=0.1,
            conv_kernel_size=31,
            final_dropout=0.1,
            specauc_start_epoch=11,
            weight_quant_dtype="qint8",
            weight_quant_method="per_tensor_symmetric",
            activation_quant_dtype="qint8",
            activation_quant_method="per_tensor_symmetric",
            dot_quant_dtype="qint8",
            dot_quant_method="per_tensor_symmetric",
            Av_quant_dtype="qint8",
            Av_quant_method="per_tensor_symmetric",
            moving_average=None,
            activation_bit_prec=8,
            quantize_output=False,
            converter_hardware_settings=prior_train_dac_settings,
            quant_in_linear=True,
            num_cycles=0,
            correction_settings=None,
            pos_emb_config=pos_emb_cfg,
            module_list=module_list,
            module_scales=[0.5, 1.0, 1.0, 0.5],
            aux_ctc_loss_layers=None,
            aux_ctc_loss_scales=None,
            dropout_broadcast_axes=None,
        )

    def _base_learning_rates(epochs):
        return (
            list(np.linspace(7e-6, 5e-4, (epochs // 2 - 20)))
            + list(np.linspace(5e-4, 5e-5, (epochs // 2 - 20)))
            + list(np.linspace(5e-5, 1e-7, 40))
        )

    def _finetune_learning_rates(num_finetune_epochs):
        return (
            list(np.linspace(7e-6, 1e-4, num_finetune_epochs // 2))
            + list(np.linspace(1e-4, 1e-7, num_finetune_epochs // 2))
        )

    radam_opts = {"class": "radam", "epsilon": 1e-12, "weight_decay": 1e-2, "decoupled_weight_decay": True}

    def _train_config(learning_rates, preload=None):
        config = {
            "optimizer": copy.deepcopy(radam_opts),
            "learning_rates": learning_rates,
            "batch_size": 360 * 16000,
            "max_seq_length": {"audio_features": 35 * 16000},
            "accum_grad_multiple_step": 1,
            "gradient_clip_norm": 1.0,
            "seed": 0,
            "torch_amp_options": {"dtype": "bfloat16"},
        }
        if preload is not None:
            config["preload_from_files"] = {"model": preload}
        return config

    def _train_args(train_config, network_module, model_config):
        return {
            "config": train_config,
            "network_module": network_module,
            "net_args": {"model_config_dict": asdict(model_config)},
            "debug": False,
            "post_config": {"num_workers_per_gpu": 8},
            "use_speed_perturbation": True,
        }

    network_module_v10 = "ctc.qat_0711.memristor_v10"
    network_module_v11 = "ctc.qat_0711.memristor_v11"
    network_module_v15 = "ctc.qat_0711.memristor_v15"
    network_module_v16 = "ctc.qat_0711.memristor_v16"
    network_module_v17 = "ctc.qat_0711.claude.memristor_v17_dynmic_prec"

    # ---- builders, one per original study family; each returns a dict with the training + eval inputs ----
    def _v10_from_scratch(dim, num_layers, epochs, weight_bit):
        """train_ablation.py: bpe_ls960_1225_memristor_width (dedups with train_ablation / memristor.py)"""
        kwargs = _common_kwargs(dim, ["ff", "conv", "mhsa", "ff"])
        kwargs.update(weight_noise_func=None, weight_noise_values=None, weight_noise_start_epoch=None)
        kwargs["num_layers"] = num_layers
        model_config = QuantModelTrainConfigV8(**kwargs, weight_bit_prec=weight_bit)
        train_config = _train_config(_base_learning_rates(epochs))
        name = network_module_v10 + f"_{epochs // 10}eps_{num_layers}lay_{dim}dim_w{weight_bit}_a8_seed_0"
        return dict(
            name=name, dim=dim, epochs=epochs, data_prefix=BASE_PREFIX,
            train_args=_train_args(train_config, network_module_v10, model_config),
            train_config=train_config, model_config=model_config,
            prior_module=network_module_v10, recog_module=network_module_v11,
            recog_config_class=QuantModelTrainConfigV11, digital_nostats=False,
        )

    def _v17_from_scratch(dim, epochs=500):
        """batch_study.py: int8_v17w8, 360 s laplace batches, RAdam"""
        kwargs = _common_kwargs(dim, ["ff", "mhsa", "conv", "ff"])
        model_config = QuantModelTrainConfigV17(
            **kwargs,
            weight_bit_prec=8,
            weight_noise=None,
            pos_enc_converter_hardware_settings=prior_train_dac_settings,
            weight_dropout=0.0,
            weight_pruning=None,
        )
        train_config = _train_config([lr * 1.0 for lr in _base_learning_rates(epochs)])
        name = network_module_v17 + f"_{epochs // 10}eps_{dim}dim_w8_a8_bs360_laplace1000_radam_seed_0"
        return dict(
            name=name, dim=dim, epochs=epochs, data_prefix=BASE_PREFIX,
            train_args=_train_args(train_config, network_module_v17, model_config),
            train_config=train_config, model_config=model_config,
            prior_module=network_module_v17, recog_module=network_module_v17,
            recog_config_class=None, digital_nostats=True,
        )

    def _stretch_prec_pattern(pattern, out_features, tile_size=128):
        num_tiles = out_features // tile_size
        assert num_tiles % len(pattern) == 0, (num_tiles, pattern)
        return [prec for prec in pattern for _ in range(num_tiles // len(pattern))]

    def _uniform_tile_layout(bits, dim):
        """memristor_mixed_prec.py _tile_layout([b], [b] * 3, [b], b)"""
        return {
            "ff": {"lin_1": _stretch_prec_pattern([bits], dim * 4), "lin_2": _stretch_prec_pattern([bits], dim)},
            "mhsa": {
                "W_i": _stretch_prec_pattern([bits] * 3, 3 * dim),
                "W_o": _stretch_prec_pattern([bits], dim),
                "learn_emb": bits,
            },
            "conv": {
                "pconv_1": _stretch_prec_pattern([bits], 2 * dim),
                "pconv_2": _stretch_prec_pattern([bits], dim),
                "dconv": bits,
            },
        }

    def _v17_tile_finetune(subfolder, prec_name, bits, noise_cfg, base_checkpoint, num_finetune_epochs=250, dim=512):
        """memristor_mixed_prec.py: v17 per-tile finetunes from the 100p 512 w8 base, ff observers reset"""
        kwargs = _common_kwargs(dim, ["ff", "mhsa", "conv", "ff"])
        model_config = QuantModelTrainConfigV16SubMatrix(
            **kwargs,
            weight_bit_prec=[_uniform_tile_layout(bits, dim)] * 12,
            weight_noise=noise_cfg,
            pos_enc_converter_hardware_settings=prior_train_dac_settings,
            weight_dropout=0.0,
            weight_pruning=None,
        )
        train_config = _train_config(
            _finetune_learning_rates(num_finetune_epochs),
            preload={
                "filename": base_checkpoint,
                "init_for_train": True,
                "ignore_missing": False,
                "ignore_params_prefixes": get_observer_excludes(),
                "allowed_missing_suffix": [".observer.min_val", ".observer.max_val", ".observer.eps"],
            },
        )
        name = (
            subfolder + "/" + network_module_v17
            + f"_ft{num_finetune_epochs // 10}eps_from100eps_submatrix_{prec_name}_{dim}dim_a8_seed_0"
        )
        return dict(
            name=name, dim=dim, epochs=num_finetune_epochs, data_prefix=BASE_PREFIX + "/mixed_prec",
            train_args=_train_args(train_config, network_module_v17, model_config),
            train_config=train_config, model_config=model_config,
            prior_module=network_module_v17, recog_module=network_module_v17,
            recog_config_class=None, digital_nostats=False,
        )

    def _v16_pruning_range(weight_bit, quant_method, base_checkpoint, num_finetune_epochs=250, dim=512):
        """memristor_pruning.py: long_newobs/range (no pruning), observers reset at preload"""
        kwargs = _common_kwargs(dim, ["ff", "mhsa", "conv", "ff"])
        kwargs["weight_noise"] = None
        kwargs["weight_quant_method"] = quant_method
        model_config = QuantModelTrainConfigV16(
            **kwargs,
            weight_bit_prec=weight_bit,
            pos_enc_converter_hardware_settings=prior_train_dac_settings,
            weight_dropout=0.0,
            weight_pruning=None,
        )
        train_config = _train_config(
            _finetune_learning_rates(num_finetune_epochs),
            preload={
                "filename": base_checkpoint,
                "init_for_train": True,
                "ignore_missing": False,
                "ignore_params_prefixes": get_observer_excludes(),
            },
        )
        range_name = {"per_tensor_symmetric": "per_tensor", "per_channel_symmetric": "per_channel"}[quant_method]
        name = (
            "long_newobs/range/" + network_module_v16
            + f"_ft{num_finetune_epochs}eps_from100eps_newobs_{range_name}_{dim}dim_w{weight_bit}_a8_seed_0"
        )
        return dict(
            name=name, dim=dim, epochs=num_finetune_epochs, data_prefix=BASE_PREFIX + "/pruning",
            train_args=_train_args(train_config, network_module_v16, model_config),
            train_config=train_config, model_config=model_config,
            prior_module=network_module_v16, recog_module=network_module_v16,
            recog_config_class=None, digital_nostats=True,
        )

    def _v15_noise_finetune(weight_bit, noise_cfg, noise_name, base_checkpoint, finetune_epochs=250, dim=512):
        """noise.py: bpe_ls960_0426_noise v15 finetunes (verbatim copy in bpe_ls960_0426_noise_noisefix)"""
        kwargs = _common_kwargs(dim, ["ff", "conv", "mhsa", "ff"])
        kwargs.pop("activation_bit_prec")
        kwargs["weight_noise"] = noise_cfg
        model_config = QuantModelTrainConfigV15(
            **kwargs,
            weight_bit_prec=weight_bit,
            activation_bit_prec=8,
            pos_enc_converter_hardware_settings=prior_train_dac_settings,
            weight_pruning=None,
            weight_dropout=0.0,
        )
        model_config.module_list = ["ff", "mhsa", "conv", "ff"]
        train_config = _train_config(
            _finetune_learning_rates(finetune_epochs),
            preload={"filename": base_checkpoint, "init_for_train": True, "ignore_missing": False},
        )
        # recognition / prior / digital eval without the training noise, as in noise.py
        prior_config = copy.deepcopy(model_config)
        prior_config.weight_noise = None
        name = (
            network_module_v15
            + f"_{finetune_epochs // 10}eps_from100eps_{dim}dim_w{weight_bit}_a8_noise_{noise_name}_drop0.1_seed_0"
        )
        return dict(
            name=name, dim=dim, epochs=finetune_epochs, data_prefix=BASE_PREFIX + "/noise",
            train_args=_train_args(train_config, network_module_v15, model_config),
            train_config=train_config, model_config=prior_config,
            digital_train_args=_train_args(train_config, network_module_v15, prior_config),
            prior_module=network_module_v15, recog_module=network_module_v15,
            recog_config_class=QuantModelTrainConfigV15, digital_nostats=False,
        )

    def _v15_noise_ft(base_key, noise_cfg, noise_name, finetune_epochs=NOISE_FT_EPOCHS):
        """noise_ft group: _v15_noise_finetune recipe on a finished v10 base (any dim / depth / length)"""
        base = built_rows[base_key]
        base_cfg = base["model_config"]  # QuantModelTrainConfigV8 of the v10 base
        dim, num_layers, weight_bit = base_cfg.conformer_size, base_cfg.num_layers, base_cfg.weight_bit_prec
        kwargs = _common_kwargs(dim, ["ff", "conv", "mhsa", "ff"])
        kwargs["num_layers"] = num_layers
        kwargs.pop("activation_bit_prec")
        kwargs["weight_noise"] = noise_cfg
        model_config = QuantModelTrainConfigV15(
            **kwargs,
            weight_bit_prec=weight_bit,
            activation_bit_prec=8,
            pos_enc_converter_hardware_settings=prior_train_dac_settings,
            weight_pruning=None,
            weight_dropout=0.0,
        )
        # v10 ignores module_list (effective ff,mhsa,conv,ff), v15 honors it
        model_config.module_list = ["ff", "mhsa", "conv", "ff"]
        train_config = _train_config(
            _finetune_learning_rates(finetune_epochs),
            preload={
                "filename": train_jobs[base_key].out_checkpoints[base["epochs"]],
                "init_for_train": True,
                "ignore_missing": False,
            },
        )
        prior_config = copy.deepcopy(model_config)
        prior_config.weight_noise = None
        name = (
            network_module_v15 + f"_{finetune_epochs // 10}eps_from{base['epochs'] // 10}eps_{num_layers}lay_{dim}dim"
            f"_w{weight_bit}_a8_noise_{noise_name}_seed_0"
        )
        return dict(
            name=name, dim=dim, num_layers=num_layers, epochs=finetune_epochs, data_prefix=BASE_PREFIX, base_key=base_key,
            train_args=_train_args(train_config, network_module_v15, model_config),
            train_config=train_config, model_config=prior_config,
            digital_train_args=_train_args(train_config, network_module_v15, prior_config),
            prior_module=network_module_v15, recog_module=network_module_v15,
            recog_config_class=QuantModelTrainConfigV15, digital_nostats=True,
        )

    # ---- decoder configs ----
    from ...pytorch_networks.ctc.decoder.rasr_ctc_v1 import DecoderConfig as RasrDecoderConfig
    from ...pytorch_networks.ctc.decoder.greedy_bpe_ctc_quant_v1 import DecoderConfig as GreedyDecoderConfig
    from ...rasr_recog_config import (
        get_tree_timesync_recog_config,
        get_tree_timesync_recog_config_no_stepstats,
        get_no_op_label_scorer_config,
    )

    bpe_lexicon = get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, librispeech_key="train-other-960")
    rasr_kwargs = dict(
        lexicon_file=bpe_lexicon,
        collapse_repeated_labels=True,
        label_scorer_config=get_no_op_label_scorer_config(),
        blank_index=vocab_size_without_blank,
        max_beam_size=2048,
        score_threshold=18.0,
        logfile_suffix="recog",
        lm_config=get_arpa_lm_config("4gram", lexicon_file=bpe_lexicon, scale=0.0),
    )

    def _rasr_decoder_config(no_stepstats, memristor):
        get_config = get_tree_timesync_recog_config_no_stepstats if no_stepstats else get_tree_timesync_recog_config
        rasr_config, rasr_post_config = get_config(**rasr_kwargs)
        return RasrDecoderConfig(
            rasr_config_file=rasr_config,
            rasr_post_config=rasr_post_config,
            blank_log_penalty=None,
            prior_scale=0.0,  # overwritten internally
            prior_file=None,
            turn_off_quant=False if memristor else "leave_as_is",
        )

    # digital rows reuse the config their study ran with (stepstats flag is hashed); device rows: no stepstats
    digital_rasr_configs = {False: _rasr_decoder_config(False, False), True: _rasr_decoder_config(True, False)}
    device_rasr_config = _rasr_decoder_config(True, True)
    digital_greedy_config = GreedyDecoderConfig(returnn_vocab=label_datastream_bpe128.vocab, turn_off_quant="leave_as_is")
    device_greedy_config = copy.deepcopy(digital_greedy_config)
    device_greedy_config.turn_off_quant = False

    dev_dataset_tuples = {"dev-other": build_test_dataset(dataset_key="dev-other", settings=train_settings)}

    # ---- rows (plan section 1 order) ----
    specs = []  # (row key, label, spec)
    for weight_bit in [8]:
        for dim in [384, 512, 768, 1024, 1536]:
            specs.append((f"width/w{weight_bit}_{dim}", f"w{weight_bit} dim {dim}", ("v10", dim, 12, 1000, weight_bit)))
    for weight_bit in [4]:
        for dim in [512, 1024]:
            specs.append((f"width/w{weight_bit}_{dim}", f"w{weight_bit} dim {dim}", ("v10", dim, 12, 1000, weight_bit)))
    for weight_bit in [8]:
        for num_layers in [14, 16]:
            specs.append((f"depth/w{weight_bit}_{num_layers}lay", f"w{weight_bit} {num_layers} layers",
                          ("v10", 512, num_layers, 1000, weight_bit)))
    for weight_bit, epoch_list in [(8, [500, 2000, 3000]), (4, [2000, 3000])]:
        for epochs in epoch_list:
            specs.append((f"length/w{weight_bit}_{epochs // 10}p", f"w{weight_bit} {epochs // 10} passes",
                          ("v10", 512, 12, epochs, weight_bit)))
    for dim in [512, 1024]:
        specs.append((f"v17_50p/w8_{dim}", f"v17 w8 dim {dim}", ("v17", dim)))
    specs += [
        ("best/tile_u8_long", "per-tile u8 (long)", ("tile", "long", "uniform8", 8, None)),
        ("best/tile_u4_aggressive", "per-tile u4 (aggressive)", ("tile", "aggressive", "uniform4", 4, None)),
        ("best/pruning_per_channel_w8", "per-channel w8 (pruning)", ("range", 8, "per_channel_symmetric")),
    ]
    for noise_bits, noise_dev in [(8, 0.04), (4, 0.05)]:
        specs.append((f"noise/tile_u{noise_bits}_gauss{noise_dev}", f"per-tile u{noise_bits} gauss{noise_dev}",
                      ("tile", "noise", f"uniform{noise_bits}_gauss{noise_dev}", noise_bits,
                       SubMatrixGaussianWeightNoiseConfig(dev=noise_dev, start_epoch=1))))
    specs.append(("noise/v15_unifbit0.1_w8", "v15 w8 unifbit0.1",
                  ("v15", 8, UniformBitNoiseConfig(bit_amplitude=0.1, start_epoch=1), "unifbit0.1_ep1")))
    # 2026-11-16: plain 4-bit sibling for the device-backend study (same recipe on the w4 100p base)
    specs.append(("noise/v15_unifbit0.1_w4", "v15 w4 unifbit0.1",
                  ("v15", 4, UniformBitNoiseConfig(bit_amplitude=0.1, start_epoch=1), "unifbit0.1_ep1")))
    # noise_ft: per base (a) best scalar noise of its weight bit, (b) the same finetune without noise
    for base_key in NOISE_FT_BASES:
        weight_bit = int(base_key.split("/")[1].split("_")[0][1:])
        for noise_variant in ["noise", "nonoise"]:
            if noise_variant == "noise":
                amplitude = NOISE_FT_UNIFBIT[weight_bit]
                noise_cfg, noise_name = UniformBitNoiseConfig(bit_amplitude=amplitude, start_epoch=1), f"unifbit{amplitude}_ep1"
            else:
                noise_cfg, noise_name = None, "nonoise"
            specs.append((f"noise_ft/{base_key.replace('/', '_')}_{noise_name}", f"{base_key} + {noise_name}",
                          ("noise_ft", base_key, noise_cfg, noise_name)))

    def _set_noise_ft_rqmt(train_job, row):
        """noise study finetune rqmt: local 48 GB path (HPC down) or its HPC chain path"""
        # if NOISE_FT_MOVE_TO_HPC:
        if NOISE_FT_MOVE_TO_HPC and train_job._sis_id().split(".")[-1] not in NOISE_FT_KEEP_LOCAL:
            train_job.rqmt["cpu"] = 12
            # 36 h = unifbit fast class at 512 x 12; larger bases: estimate
            train_job.rqmt["time"] = 36 if (row["dim"], row["num_layers"]) == (512, 12) else 96
            train_job.hold()  # no local submission; sis_itc_helper moves it
            train_job.move_to_hpc = True
            train_job.use_new_partition = True
        else:
            train_job.rqmt["gpu_mem"] = 48
            train_job.rqmt["mem"] = 36
            train_job.rqmt["cpu"] = 8
            train_job.rqmt["time"] = 168  # local cap; the job resumes from its last checkpoint

    train_jobs = {}
    built_rows = {}  # row key -> builder output (noise_ft reads its base here)
    report_rows = {}  # row key -> report row
    rows = []
    flat_report = {}
    search_jobs = {}  # collector for the breakdown jobs (not hashed)
    base_checkpoint = None

    for row_key, label, spec in specs:
        kind = spec[0]
        if kind == "v10":
            row = _v10_from_scratch(*spec[1:])
        elif kind == "v17":
            row = _v17_from_scratch(*spec[1:])
        else:
            if base_checkpoint is None:
                # finetune base = v10 100p 512 w8 (b4JUc3ZKBZ4S) = the width row, built above
                base_checkpoint = train_jobs["width/w8_512"].out_checkpoints[1000]
            if kind == "tile":
                row = _v17_tile_finetune(*spec[1:], base_checkpoint=base_checkpoint)
            elif kind == "range":
                row = _v16_pruning_range(*spec[1:], base_checkpoint=base_checkpoint)
            elif kind == "v15":
                # row = _v15_noise_finetune(*spec[1:], base_checkpoint=base_checkpoint)  # pre-2026-11-16: w8 base only
                v15_base = train_jobs["width/w4_512"].out_checkpoints[1000] if spec[1] == 4 else base_checkpoint
                row = _v15_noise_finetune(*spec[1:], base_checkpoint=v15_base)
            elif kind == "noise_ft":
                row = _v15_noise_ft(*spec[1:])
            else:
                raise ValueError(kind)
        built_rows[row_key] = row

        group = row_key.split("/")[0]
        training_name = PREFIX_NAME + "/" + group + "/" + row["name"]
        train_data = _train_data(row["data_prefix"])
        train_job = training(training_name, train_data, row["train_args"], num_epochs=row["epochs"], **default_returnn)
        train_jobs[row_key] = train_job
        job_hash = train_job._sis_id().split(".")[-1]
        # if job_hash != EXPECTED_TRAIN_HASHES[row_key]:
        #     print(f"fixed_recog: {row_key} hash {job_hash} != expected {EXPECTED_TRAIN_HASHES[row_key]}")
        expected_hash = {**EXPECTED_TRAIN_HASHES, **NOISE_FT_TRAIN_HASHES}.get(row_key)
        if job_hash != expected_hash:
            print(f"fixed_recog: {row_key} hash {job_hash} != expected {expected_hash}")
        if kind == "noise_ft":
            # new training: runs unless its base is held
            held = report_rows[row["base_key"]]["held"]
            if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                _set_noise_ft_rqmt(train_job, row)
        else:
            held = not os.path.exists(f"{train_job._sis_path()}/finished.run.1")
        if held:
            # hash guard: never train from this config
            train_job.hold()
            print(f"fixed_recog: HELD {row_key} ({train_job._sis_id()}), no evals attached")
        report_row = dict(group=group, label=label, hash=job_hash, held=held,
                          digital={}, digital_greedy={}, device={}, device_greedy={})
        if kind == "noise_ft":
            report_row["base_row"] = report_rows[row["base_key"]]
        report_rows[row_key] = report_row
        rows.append(report_row)
        if held or check_only or group not in ACTIVE_GROUPS:
            continue

        if WITH_DIGITAL_REFERENCE:
            digital_args = row.get("digital_train_args", row["train_args"])
            report_row["digital"] = eval_model(
                training_name=training_name + ("_without_noise" if kind in ("v15", "noise_ft") else ""),
                train_job=train_job,
                train_args=digital_args,
                train_data=train_data,
                decoder_config=digital_rasr_configs[row["digital_nostats"]],
                dev_dataset_tuples=dev_dataset_tuples,
                result_dict={},
                decoder_module="ctc.decoder.rasr_ctc_v1",
                prior_scales=[PRIOR_SCALE],
                lm_scales=[LM_SCALE],
                prior_args=digital_args if kind in ("v15", "noise_ft") else None,
                import_memristor=True,
                run_rasr=True,
                run_best_4=False,
                run_best=False,
                search_job_collector=search_jobs,
            )
            report_row["digital_greedy"] = eval_model(
                training_name=training_name + "/greedy",
                train_job=train_job,
                train_args=digital_args,
                train_data=train_data,
                decoder_config=digital_greedy_config,
                dev_dataset_tuples=dev_dataset_tuples,
                result_dict={},
                decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1",
                prior_scales=[0.0],
                lm_scales=[0.0],
                import_memristor=True,
                run_rasr=False,
                run_best_4=False,
                run_best=False,
                with_prior=False,
                search_job_collector=search_jobs,
            )
            flat_report[training_name] = report_row["digital"]
            flat_report[training_name + "_greedy"] = report_row["digital_greedy"]

        row_report = {}
        run_memristor_cycle_eval(
            train_job=train_job,
            train_data=train_data,
            train_config=row["train_config"],
            model_config=row["model_config"],
            recog_name_prefix=training_name + f"_{READOUT_NOISE}",
            rasr_config=device_rasr_config,
            greedy_config=device_greedy_config,
            dev_dataset_tuples=dev_dataset_tuples,
            prior_scales=[PRIOR_SCALE],
            lm_scales=[LM_SCALE],
            batch_size=FORWARD_BATCH_SIZE,
            max_runs=CHIPS_SMALL_DIM if row["dim"] <= 512 else CHIPS_LARGE_DIM,
            report_dict=row_report,
            prior_network_module=row["prior_module"],
            recog_network_module=row["recog_module"],
            recog_model_config_class=row["recog_config_class"],
            search_gpu=SEARCH_GPU,
            search_gpu_strict=SEARCH_GPU_STRICT,
            fast_inference=FAST_INFERENCE,
            no_outq=NO_OUTQ,
            readout_noise=READOUT_NOISE,
            search_job_collector=search_jobs,
        )
        for key, res in row_report.items():
            report_row["device_greedy" if key.endswith("_greedy") else "device"] = res
            flat_report[key] = res
        if row_key in BREAKDOWN_ROWS and WITH_DIGITAL_REFERENCE:
            wire_greedy_breakdown(
                search_jobs,
                out_name=training_name + f"/greedy_breakdown_{READOUT_NOISE}",
                digital_lm_name=training_name + ("_without_noise" if kind in ("v15", "noise_ft") else ""),
                digital_greedy_name=training_name + "/greedy",
                device_prefix=training_name + f"_{READOUT_NOISE}" + ("_no_outq" if NO_OUTQ else ""),
                epoch=row["epochs"],
                cycles=CHIPS_SMALL_DIM if row["dim"] <= 512 else CHIPS_LARGE_DIM,
                reference_corpus=dev_dataset_tuples["dev-other"][1],
                lm_scale=LM_SCALE,
                prior_scale=PRIOR_SCALE,
            )

    if not check_only:
        tk.register_report(
            "reports/lbs/v2/memristor_bpe_fixed_recog",
            partial(_fixed_recog_report, rows, flat_report),
            required=flat_report,
            update_frequency=400,
        )
    if rows_out is not None:
        rows_out.update(built_rows)
    return train_jobs

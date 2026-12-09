"""
Regularised w8 bases for easier pruning (2026-10-24, energy-pruning chain, user's brief via energy-orch).

v10 base recipe (100 passes from scratch, RAdam, decoupled wd 1e-2, one-cycle LR, bs 360 s, bf16, speed
perturbation, seed 0) trained with the v17 integer-precision module (state dict identical to v10 / v16, ~5x faster)
plus one extra loss on the fp latent weights of the 108 conformer LinearQuants (claude/memristor_v17_regularized.py):
arm "l1" = sum |w|, arm "grouplasso" = sum_tiles 128 ||W_tile||_F; 7 lambdas per arm (half-decades, centre from
claude/calib_grad_l1.py). Evals as the pruning chain: digital 28-point sweep, 5 device cycles at lm 0.8 / prior 0.5
(legacy readout noise, out-quants on, nostats decoder), energy forward, weight statistics per checkpoint
(tools/weight_reg_stats.py). Prune-without-finetune rows attach per base via NOFT_BASES (off until the user's go).
Alias: bpe_ls960_memristor/l1_base/{l1,grouplasso}/...; dataset-build prefix stays the pruning one (hash dedup).
State / results: observations/chains/energy-pruning.state.md
"""
from dataclasses import asdict
from typing import cast
import os
import copy
from functools import partial

import numpy as np
from sisyphus import tk

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream

from ...data.common import DatasetSettings, build_test_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...default_tools import RETURNN_EXE, MINI_RETURNN_ROOT
from ...lm import get_arpa_lm_config
from ...pipeline import training
from ...report import build_qat_report_v2
from .memristor import (
    BASE_ENERGY_STATS,
    bpe_ls960_1225_memristor,
    multi_scale_search_kwargs,
    run_memristor_cycle_eval,
    run_non_memristor_eval,
)

ARMS = ["l1", "grouplasso"]
# LAMBDA_GRID = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]  # proposed grid; calibration 10-24: median |g| 3.6e-6 below its middle
# LAMBDA_GRID = [3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4]  # half-decade shift down; ends meant to be no-effect / divergent
# 2026-11-11: 3e-7 already breaks the device (97 % WER); extended down to ~no effect, new values appended
LAMBDA_GRID = [3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-7, 3e-8, 1e-8, 3e-9]
NOFT_BASES = []  # (arm, lambda) of the bases that get prune-without-finetune rows; empty until the user's go
NOFT_PERCENTILES = [0.2, 0.4, 0.6, 0.8]
# device signal-loss test (2026-11-12): (tag, ideal programming, ADC precision bits, ADC range bits); "" = default row + greedy
# DEVICE_TEST_BASES = [("l1", 3e-7)]  # pre-2026-11-16: every variant on every listed base
# 2026-11-16 (user): ideal programming also for grouplasso 3e-7 and the 1e-6 bases; value = variant tags to run
# DEVICE_TEST_BASES = {
#     ("l1", 3e-7): ["", "adc6p2", "ideal", "ideal_adc6p2"],
#     ("grouplasso", 3e-7): ["ideal"],
#     ("l1", 1e-6): ["ideal"],
#     ("grouplasso", 1e-6): ["ideal"],
# }
# DEVICE_TEST_VARIANTS = [("", False, 4, 4), ("adc6p2", False, 6, 2), ("ideal", True, 4, 4), ("ideal_adc6p2", True, 6, 2)]
# 2026-11-19 (user): "skiparrays" = all-HRS bit-slice arrays are not read (claude/skip_empty_readout.py), real programming
# "skipbitlines" (same day): additionally single empty bit lines are not read
DEVICE_TEST_BASES = {
    ("l1", 3e-7): ["", "adc6p2", "ideal", "ideal_adc6p2", "skiparrays", "skipbitlines"],
    ("grouplasso", 3e-7): ["ideal", "skiparrays", "skipbitlines"],
    ("l1", 1e-6): ["ideal", "skiparrays", "skipbitlines"],
    ("grouplasso", 1e-6): ["ideal", "skiparrays", "skipbitlines"],
}
DEVICE_TEST_VARIANTS = [
    ("", False, 4, 4), ("adc6p2", False, 6, 2), ("ideal", True, 4, 4), ("ideal_adc6p2", True, 6, 2),
    ("skiparrays", False, 4, 4), ("skipbitlines", False, 4, 4),
]
DEVICE_TEST_SKIP_MODULE_SUFFIX = {"skiparrays": "_skip_arrays", "skipbitlines": "_skip_bitlines"}
NOFT_TILE_FRACTIONS = [0.1, 0.2, 0.3, 0.4]
# 2026-12-02 (user via energy-paper / energy-orch): weight observers re-tightened to max |w| (E2 transform), then digital
# + tuned multi-scale device rows for every base and the v10 w8 reference; skip rows for RETIGHTEN_SKIP_BASES
RETIGHTEN = True
# RETIGHTEN_SKIP_BASES = [("l1", 3e-7), ("grouplasso", 3e-7), ("l1", 1e-6), ("grouplasso", 1e-6)]
# 2026-12-02 (user via energy-paper / energy-orch): + l1 3e-9
RETIGHTEN_SKIP_BASES = [("l1", 3e-7), ("grouplasso", 3e-7), ("l1", 1e-6), ("grouplasso", 1e-6), ("l1", 3e-9)]
RETIGHTEN_SKIP_TAGS = ["skiparrays", "skipbitlines"]


class _CheckpointTrainJob:
    """duck type of a training for eval_model / run_memristor_cycle_eval: one given final checkpoint"""

    def __init__(self, epoch, checkpoint):
        from types import SimpleNamespace
        self.returnn_config = SimpleNamespace(post_config={"num_epochs": epoch})
        self.out_checkpoints = {epoch: checkpoint}


def _lam_str(lam: float) -> str:
    """1e-06 -> '1e-6' (training-name token)"""
    return f"{lam:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def bpe_ls960_1024_l1_base():
    finetune_models, pretrain_report = bpe_ls960_1225_memristor(chains_only=True)  # w8 base rows as references
    baseline_prefix_name = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
    dataset_prefix_name = baseline_prefix_name + "/" + "pruning"  # same dataset jobs as the pruning chain
    prefix_name = baseline_prefix_name + "/" + "l1_base"

    train_settings = DatasetSettings(
        preemphasis=0.97,
        peak_normalization=True,
        train_partition_epoch=10,
        train_seq_ordering="laplace:.1000",
    )
    train_data_bpe128 = build_bpe_training_datasets(
        prefix=dataset_prefix_name,
        librispeech_key="train-other-960",
        bpe_size=128,
        settings=train_settings,
        use_postfix=False,
    )
    label_datastream_bpe128 = cast(LabelDatastream, train_data_bpe128.datastreams["labels"])
    vocab_size_without_blank = label_datastream_bpe128.vocab_size

    dev_dataset_tuples = {}
    for testset in ["dev-other"]:
        dev_dataset_tuples[testset] = build_test_dataset(dataset_key=testset, settings=train_settings)

    default_returnn = {"returnn_exe": RETURNN_EXE, "returnn_root": MINI_RETURNN_ROOT}

    from ...pytorch_networks.ctc.decoder.rasr_ctc_v1 import DecoderConfig as RasrDecoderConfig
    from ...rasr_recog_config import get_tree_timesync_recog_config_no_stepstats, get_no_op_label_scorer_config

    recog_rasr_config_nostats, recog_rasr_post_config_nostats = get_tree_timesync_recog_config_no_stepstats(
        lexicon_file=get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, librispeech_key="train-other-960"),
        collapse_repeated_labels=True,
        label_scorer_config=get_no_op_label_scorer_config(),
        blank_index=vocab_size_without_blank,
        max_beam_size=2048,
        score_threshold=18.0,
        logfile_suffix="recog",
        lm_config=get_arpa_lm_config(
            "4gram",
            lexicon_file=get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, librispeech_key="train-other-960"),
            scale=0.0,
        ),
    )
    as_training_rasr_config_nostats = RasrDecoderConfig(
        rasr_config_file=recog_rasr_config_nostats,
        rasr_post_config=recog_rasr_post_config_nostats,
        blank_log_penalty=None,
        prior_scale=0.0,
        prior_file=None,
        turn_off_quant="leave_as_is",
    )
    rasr_config_memristor_nostats = copy.deepcopy(as_training_rasr_config_nostats)
    rasr_config_memristor_nostats.turn_off_quant = False

    rasr_prior_scales = [0.2, 0.3, 0.4, 0.5]
    rasr_lm_scales = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]

    from ...pytorch_networks.ctc.decoder.greedy_bpe_ctc_quant_v1 import DecoderConfig as GreedyDecoderConfig
    as_training_greedy_decoder_config = GreedyDecoderConfig(
        returnn_vocab=label_datastream_bpe128.vocab,
        turn_off_quant="leave_as_is",
    )

    device_greedy_decoder_config = GreedyDecoderConfig(returnn_vocab=label_datastream_bpe128.vocab, turn_off_quant=False)
    from synaptogen_ml.memristor_modules.config import CycleCorrectionSettings

    from ...pytorch_networks.ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1_cfg import (
        ConformerPosEmbConfig,
    )
    from ...pytorch_networks.ctc.conformer_1023.i6modelsV1_VGG4LayerActFrontendV1_v6_cfg import (
        SpecaugConfig, VGG4LayerActFrontendV1Config_mod, LogMelFeatureExtractionV1Config,
    )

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

    def _make_model_config_kwargs(frontend_config, conformer_size, activation_bit, converter_hardware_settings):
        """= memristor_pruning._make_v15_model_config_kwargs (v15 / v16 / v17 configs share these fields)"""
        return dict(
            feature_extraction_config=fe_config,
            frontend_config=frontend_config,
            specaug_config=specaug_config_full,
            label_target_size=vocab_size_without_blank,
            conformer_size=conformer_size,
            num_layers=12,
            num_heads=8,
            ff_dim=conformer_size * 4,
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
            activation_bit_prec=activation_bit,
            quantize_output=False,
            converter_hardware_settings=converter_hardware_settings,
            quant_in_linear=True,
            num_cycles=0,
            correction_settings=None,
            weight_noise=None,
            pos_emb_config=pos_emb_cfg,
            module_list=["ff", "mhsa", "conv", "ff"],
            module_scales=[0.5, 1.0, 1.0, 0.5],
            aux_ctc_loss_layers=None,
            aux_ctc_loss_scales=None,
            dropout_broadcast_axes=None,
        )

    from ...pytorch_networks.ctc.qat_0711.claude.memristor_v17_dynmic_prec_cfg import (
        QuantModelTrainConfigV16 as ModelConfigV17,
    )
    from ...pytorch_networks.ctc.qat_0711.memristor_v16_cfg import (
        QuantModelTrainConfigV16 as ModelConfigV16,
        PercentilePruningConfig as PercentilePruningConfigV2,
        TilePruningConfigV3,
    )
    from torch_memristor.memristor_modules import DacAdcHardwareSettings

    network_module_v17 = "ctc.qat_0711.claude.memristor_v17_dynmic_prec"  # prior / conversion / recognition
    network_module_v17_reg = "ctc.qat_0711.claude.memristor_v17_regularized"  # training only
    network_module_v16 = "ctc.qat_0711.memristor_v16"  # noft rows (runtime pruning mask)

    # references: the w8 base rows of the slim base build (digital, chainref device + energy)
    memristor_report = {k: v for k, v in pretrain_report.items() if "_100eps_512dim_w8_a8_seed_0" in k}
    energy_stats = {k: v for k, v in BASE_ENERGY_STATS.items() if "w8_a8" in k}
    pruning_stats = {}
    retighten_report = {}
    retighten_shared = {}  # eval configs of the w8 rows (identical for every arm / lambda), for the v10 reference row

    def _retighten_rows(name, checkpoint, epochs, model_config, eval_train_args, train_config, skip_tags):
        """name: alias under l1_base/retighten/; digital 28-point sweep + 5 device cycles on the multi-scale grid"""
        from i6_experiments.users.hilmes.tools.checkpoint_transforms import RetightenWeightObserversJob
        transform_job = RetightenWeightObserversJob(checkpoint)
        transform_job.add_alias(name + "/transform")
        tk.register_output(name + "/retighten.json", transform_job.out_log)
        tight_job = _CheckpointTrainJob(epochs, transform_job.out_checkpoint)
        run_non_memristor_eval(
            training_name=name,
            train_job=tight_job,
            train_args=eval_train_args,
            train_data=train_data_bpe128,
            rasr_config=as_training_rasr_config_nostats,
            greedy_config=as_training_greedy_decoder_config,
            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
            rasr_prior_scales=rasr_prior_scales,
            rasr_lm_scales=rasr_lm_scales,
            report_dict=retighten_report,
        )
        for tag in [""] + skip_tags:
            run_memristor_cycle_eval(
                train_job=tight_job,
                train_data=train_data_bpe128,
                train_config=train_config,
                model_config=model_config,
                recog_name_prefix=name + (f"_{tag}" if tag else ""),
                rasr_config=rasr_config_memristor_nostats,
                greedy_config=None,
                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                **multi_scale_search_kwargs(),
                batch_size=3500000,
                max_runs=5,
                report_dict=retighten_report,
                prior_network_module=network_module_v17,
                recog_network_module=network_module_v17 + DEVICE_TEST_SKIP_MODULE_SUFFIX.get(tag, ""),
                fast_inference=True,
            )

    def _energy_kwargs():
        return {
            "energy_recog_network_module": network_module_v17,
            "energy_cycles": [1],
            "energy_lm_scale": 0.8,
            "energy_prior_scale": 0.5,
            "energy_measure_args": {
                "detail": "summary",
                "raw_batches": 0,
                "raw_layers": [],
                "raw_max_rows": 0,
                "raw_dtype": "float16",
                "percell_map_layers": [],
                "enabled": True,
                "input_stats": True,
            },
            "energy_report_dict": energy_stats,
        }

    def _register_weight_stats(training_name, train_job, num_epochs):
        from i6_experiments.users.hilmes.tools.weight_reg_stats import WeightRegStatsJob
        job = WeightRegStatsJob(checkpoint=train_job.out_checkpoints[num_epochs])
        job.add_alias(training_name + "/weight_stats")
        tk.register_output(training_name + "/weight_stats.txt", job.out_report)
        tk.register_output(training_name + "/tile_norms.png", job.out_plot)

    def _register_pruning_stats(training_name, train_job, num_epochs, pruning_cfg):
        from i6_experiments.users.hilmes.tools.pruning_stats import CalculatePruningStatsJob
        job = CalculatePruningStatsJob(
            checkpoint=train_job.out_checkpoints[num_epochs],
            percentile=getattr(pruning_cfg, "percentile", None),
            tile_fraction=getattr(pruning_cfg, "tile_fraction", None),
            tile_size=getattr(pruning_cfg, "tile_size", 128),
            weight_name_patterns=[
                r"linear_ff\.weight$", r"linear_out\.weight$", r"pointwise_conv1\.weight$", r"pointwise_conv2\.weight$",
                r"qkv_proj\.weight$", r"out_proj\.weight$", r"linear_pos\.weight$",
            ],
        )
        job.add_alias(training_name + "/pruning_stats")
        tk.register_output(training_name + "/pruning_stats.txt", job.out_report)
        pruning_stats[training_name] = job.out_pruning_percent

    def _noft_rows(base_training_name, train_job, model_config_kwargs, weight_bit, activation_bit, dim, epochs,
                   prior_train_dac_settings, train_config):
        """prune-without-finetune rows of one base: v16 recognition of the base checkpoint with a runtime pruning mask"""
        variants = [(PercentilePruningConfigV2(start_epoch=1, percentile=p, prune_before_quant=True), f"pctile{p}_beforequant")
                    for p in NOFT_PERCENTILES]
        variants += [(TilePruningConfigV3(start_epoch=1, tile_fraction=f, prune_before_quant=True, criterion="l2"),
                      f"tiles{f}_beforequant") for f in NOFT_TILE_FRACTIONS]
        for pruning_cfg, pruning_name in variants:
            model_config = ModelConfigV16(
                **model_config_kwargs,
                weight_bit_prec=weight_bit,
                pos_enc_converter_hardware_settings=prior_train_dac_settings,
                weight_dropout=0.0,
                weight_pruning=pruning_cfg,
            )
            train_args = {
                "config": train_config,
                "network_module": network_module_v16,
                "net_args": {"model_config_dict": asdict(model_config)},
                "debug": False,
                "post_config": {"num_workers_per_gpu": 8},
                "use_speed_perturbation": True,
            }
            training_name = base_training_name.replace(f"_{dim}dim_w", f"_noft_{pruning_name}_{dim}dim_w")
            _register_pruning_stats(training_name, train_job, epochs, pruning_cfg)
            run_non_memristor_eval(
                training_name=training_name,
                train_job=train_job,
                train_args=train_args,
                train_data=train_data_bpe128,
                rasr_config=as_training_rasr_config_nostats,
                greedy_config=as_training_greedy_decoder_config,
                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                rasr_prior_scales=rasr_prior_scales,
                rasr_lm_scales=rasr_lm_scales,
                report_dict=memristor_report,
            )
            run_memristor_cycle_eval(
                train_job=train_job,
                train_data=train_data_bpe128,
                train_config=train_config,
                model_config=model_config,
                recog_name_prefix=training_name,
                rasr_config=rasr_config_memristor_nostats,
                greedy_config=None,
                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                **multi_scale_search_kwargs(),
                batch_size=3500000,
                energy_batch_size=3500000,
                max_runs=5,
                report_dict=memristor_report,
                prior_network_module=network_module_v16,
                recog_network_module=network_module_v16,
                fast_inference=True,
                **{**_energy_kwargs(), "energy_recog_network_module": network_module_v16},
            )

    for arm in ARMS:
        for lam in LAMBDA_GRID:
            for weight_bit in [8]:
                for activation_bit in [8]:
                    for epochs in [1000]:
                        for dim in [512]:
                            frontend_config_dim = _make_frontend_config(dim)
                            prior_train_dac_settings = DacAdcHardwareSettings(
                                input_bits=0,
                                output_precision_bits=0,
                                output_range_bits=0,
                                hardware_input_vmax=0.6,
                                hardware_output_current_scaling=8020.0,
                            )
                            model_config_kwargs = _make_model_config_kwargs(
                                frontend_config_dim, dim, activation_bit, prior_train_dac_settings
                            )
                            model_config = ModelConfigV17(
                                **model_config_kwargs,
                                weight_bit_prec=weight_bit,
                                pos_enc_converter_hardware_settings=prior_train_dac_settings,
                                weight_dropout=0.0,
                                weight_pruning=None,
                            )
                            regularizer = {"kind": arm, "scale": lam}
                            if arm == "grouplasso":
                                regularizer["tile_size"] = 128
                            train_config = {  # = train_config_24gbgpu of the v10 bases (memristor.py)
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": list(np.linspace(7e-6, 5e-4, (epochs // 2 - 20)))
                                                  + list(np.linspace(5e-4, 5e-5, (epochs // 2 - 20)))
                                                  + list(np.linspace(5e-5, 1e-7, 40)),
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": 0,
                                "torch_amp_options": {"dtype": "bfloat16"},
                            }
                            train_args = {
                                "config": train_config,
                                "network_module": network_module_v17_reg,
                                "net_args": {"model_config_dict": {**asdict(model_config), "weight_regularizer": regularizer}},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            training_name = (
                                prefix_name + f"/{arm}/" + network_module_v17_reg
                                + f"_{epochs // 10}eps_{arm}{_lam_str(lam)}_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                            )
                            train_job = training(
                                training_name, train_data_bpe128, train_args, num_epochs=epochs, **default_returnn
                            )
                            if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                                train_job.rqmt['cpu'] = 8
                                train_job.hold()
                                train_job.move_to_hpc = True
                                train_job.rqmt['time'] = 30  # ~20 h (v17, H100): chain of 12 h c25g segments
                                train_job.use_new_partition = True
                                continue  # no eval jobs until the training is pulled (pruning chain rule, 2026-10-12)

                            _register_weight_stats(training_name, train_job, epochs)
                            # evals on the plain v17 config / module (the regulariser key is training-only)
                            eval_train_args = copy.deepcopy(train_args)
                            eval_train_args["network_module"] = network_module_v17
                            eval_train_args["net_args"] = {"model_config_dict": asdict(model_config)}
                            _ = run_non_memristor_eval(
                                training_name=training_name,
                                train_job=train_job,
                                train_args=eval_train_args,
                                train_data=train_data_bpe128,
                                rasr_config=as_training_rasr_config_nostats,
                                greedy_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                rasr_prior_scales=rasr_prior_scales,
                                rasr_lm_scales=rasr_lm_scales,
                                report_dict=memristor_report,
                            )
                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config,
                                model_config=model_config,
                                recog_name_prefix=training_name,
                                rasr_config=rasr_config_memristor_nostats,
                                greedy_config=None,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.5],
                                lm_scales=[0.8],
                                batch_size=3500000,
                                energy_batch_size=3500000,
                                max_runs=5,
                                report_dict=memristor_report,
                                prior_network_module=network_module_v17,
                                recog_network_module=network_module_v17,
                                fast_inference=True,
                                **_energy_kwargs(),
                            )
                            # 2026-11-12 (user, via energy-orch): signal-loss test on the mildest trained L1 base, LM + greedy
                            if (arm, lam) in DEVICE_TEST_BASES:
                                # for tag, ideal_prog, adc_precision, adc_range in DEVICE_TEST_VARIANTS:
                                for tag, ideal_prog, adc_precision, adc_range in [
                                    v for v in DEVICE_TEST_VARIANTS if v[0] in DEVICE_TEST_BASES[(arm, lam)]
                                ]:
                                    scaling = 5476.0 if ideal_prog else 8020.0  # ideal rows: scaling of the base "_ideal" rows
                                    model_config_test = copy.deepcopy(model_config)
                                    if ideal_prog:
                                        model_config_test.correction_settings = CycleCorrectionSettings(
                                            num_cycles=None, test_input_value=None, relative_deviation=None,
                                            ideal_programming=True,
                                        )
                                    run_memristor_cycle_eval(
                                        train_job=train_job,
                                        train_data=train_data_bpe128,
                                        train_config=train_config,
                                        model_config=model_config_test,
                                        recog_name_prefix=training_name + (f"_{tag}" if tag else ""),
                                        rasr_config=rasr_config_memristor_nostats,
                                        greedy_config=device_greedy_decoder_config,
                                        dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                        prior_scales=[0.5],
                                        lm_scales=[0.8],
                                        batch_size=3500000,
                                        max_runs=5 if not tag else 3,  # "" = the existing default row (+ greedy)
                                        report_dict=memristor_report,
                                        prior_network_module=network_module_v17,
                                        # recog_network_module=network_module_v17,
                                        # recog_network_module=network_module_v17 + ("_skip_arrays" if "skiparrays" in tag else ""),
                                        recog_network_module=network_module_v17 + DEVICE_TEST_SKIP_MODULE_SUFFIX.get(tag, ""),
                                        recog_dac_settings=DacAdcHardwareSettings(
                                            input_bits=8, output_precision_bits=adc_precision, output_range_bits=adc_range,
                                            hardware_input_vmax=0.6, hardware_output_current_scaling=scaling,
                                        ),
                                        posenc_dac_settings=DacAdcHardwareSettings(
                                            input_bits=8, output_precision_bits=1, output_range_bits=7,
                                            hardware_input_vmax=0.6, hardware_output_current_scaling=scaling,
                                        ),
                                        fast_inference=True,
                                    )
                            if RETIGHTEN:
                                retighten_shared.update(
                                    model_config=model_config, eval_train_args=eval_train_args, train_config=train_config,
                                    epochs=epochs,
                                )
                                _retighten_rows(
                                    training_name.replace(prefix_name + "/", prefix_name + "/retighten/"),
                                    train_job.out_checkpoints[epochs], epochs, model_config, eval_train_args, train_config,
                                    RETIGHTEN_SKIP_TAGS if (arm, lam) in RETIGHTEN_SKIP_BASES else [],
                                )
                            if (arm, lam) in NOFT_BASES:
                                _noft_rows(training_name, train_job, model_config_kwargs, weight_bit, activation_bit, dim,
                                           epochs, prior_train_dac_settings, train_config)

    if RETIGHTEN and retighten_shared:
        # v10 w8 100-pass reference (same state-dict keys), evaluated through the same v17 modules as the L1 rows
        base_name = "ctc.qat_0711.memristor_v10_100eps_512dim_w8_a8_seed_0"
        _retighten_rows(
            prefix_name + "/retighten/base/" + base_name,
            finetune_models[baseline_prefix_name + "/" + base_name], retighten_shared["epochs"],
            retighten_shared["model_config"], retighten_shared["eval_train_args"], retighten_shared["train_config"], [],
        )
        tk.register_report(
            "reports/lbs/v2/memristor_bpe_l1_retighten",
            partial(build_qat_report_v2, retighten_report),
            required=retighten_report,
            update_frequency=400,
        )

    tk.register_report(
        "reports/lbs/v2/memristor_bpe_l1_base",
        partial(build_qat_report_v2, memristor_report, pruning_stats if NOFT_BASES else None, energy_info=energy_stats),
        required=memristor_report,
        update_frequency=400,
    )

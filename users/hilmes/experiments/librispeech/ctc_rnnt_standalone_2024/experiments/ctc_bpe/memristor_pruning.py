# structured + unstructured pruning chain (session energy-pruning)
# moved verbatim out of memristor.py on 2026-10-05 (backup memristor.py.bak_20261005b); shared helpers stay there
from dataclasses import asdict
from typing import cast
import os


from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream

from ...data.common import DatasetSettings, build_test_dataset
from ...default_tools import RETURNN_EXE, MINI_RETURNN_ROOT
from ...lm import get_4gram_binary_lm, get_arpa_lm_config
from ...pipeline import training
from ...report import generate_report, build_qat_report_v2, multi_scale_cycle_report_format

from ..ctc_phon.tune_eval import eval_model
from functools import partial
from sisyphus import tk
import numpy as np
import copy
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from .memristor import (
    bpe_ls960_1225_memristor,
    get_observer_excludes,
    multi_scale_search_kwargs,
    run_memristor_cycle_eval,
    run_non_memristor_eval,
)


def bpe_ls960_1225_memristor_pruning():
    # finetune_models, pretrain_report = bpe_ls960_1225_memristor()
    finetune_models, pretrain_report = bpe_ls960_1225_memristor(chains_only=True)  # 2026-10-12: slim base, see memristor.py

    baseline_prefix_name = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
    prefix_name = baseline_prefix_name + "/" + "pruning"

    train_settings = DatasetSettings(
        preemphasis=0.97,
        peak_normalization=True,
        train_partition_epoch=10,
        train_seq_ordering="laplace:.1000",
    )

    train_data_bpe128 = build_bpe_training_datasets(
        prefix=prefix_name,
        librispeech_key="train-other-960",
        bpe_size=128,
        settings=train_settings,
        use_postfix=False,
    )
    label_datastream_bpe128 = cast(LabelDatastream, train_data_bpe128.datastreams["labels"])
    vocab_size_without_blank = label_datastream_bpe128.vocab_size

    dev_dataset_tuples = {}
    for testset in ["dev-clean", "dev-other"]:
        dev_dataset_tuples[testset] = build_test_dataset(
            dataset_key=testset,
            settings=train_settings,
        )

    default_returnn = {
        "returnn_exe": RETURNN_EXE,
        "returnn_root": MINI_RETURNN_ROOT,
    }

    from ...pytorch_networks.ctc.decoder.rasr_ctc_v1 import DecoderConfig as RasrDecoderConfig
    from ...rasr_recog_config import get_tree_timesync_recog_config, get_no_op_label_scorer_config

    recog_rasr_config, recog_rasr_post_config = get_tree_timesync_recog_config(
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
    as_training_rasr_config = RasrDecoderConfig(
        rasr_config_file=recog_rasr_config,
        rasr_post_config=recog_rasr_post_config,
        blank_log_penalty=None,
        prior_scale=0.0,
        prior_file=None,
        turn_off_quant="leave_as_is",
    )
    rasr_config_memristor = copy.deepcopy(as_training_rasr_config)
    rasr_config_memristor.turn_off_quant = False
    # 2026-10-05: same decoders without per-frame search stats (small rasr logs), for all multi-scale device
    # searches. The flag is hashed: the digital tuning sweeps of already recognised rows keep the old config
    from ...rasr_recog_config import get_tree_timesync_recog_config_no_stepstats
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
    greedy_decoder_memristor = copy.deepcopy(as_training_greedy_decoder_config)
    greedy_decoder_memristor.turn_off_quant = False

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
            weight_noise_func=None,
            weight_noise_values=None,
            weight_noise_start_epoch=None,
            pos_emb_config=pos_emb_cfg,
            module_list=["ff", "mhsa", "conv", "ff"], # this was handled wrong internally, so this was the correct ordering
            module_scales=[0.5, 1.0, 1.0, 0.5],
            aux_ctc_loss_layers=None,
            aux_ctc_loss_scales=None,
            dropout_broadcast_axes=None,
        )

    from ...pytorch_networks.ctc.qat_0711.memristor_v14_cfg import (
        QuantModelTrainConfigV14 as MemristorModelTrainConfigV14,
        ThresholdPruningConfig,
        PercentilePruningConfig,
    )
    from ...pytorch_networks.ctc.qat_0711.memristor_v15_cfg import (
        QuantModelTrainConfigV15 as MemristorModelTrainConfigV15,
    )
    from ...pytorch_networks.ctc.qat_0711.memristor_v16_cfg import (
        QuantModelTrainConfigV16 as MemristorModelTrainConfigV16,
    )
    from torch_memristor.memristor_modules import DacAdcHardwareSettings

    network_module_mem_v10 = "ctc.qat_0711.memristor_v10"
    network_module_mem_v14 = "ctc.qat_0711.memristor_v14"
    network_module_mem_v15 = "ctc.qat_0711.memristor_v15"
    network_module_mem_v16 = "ctc.qat_0711.memristor_v16"
    baseline_network_module = "ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1"

    fp32_baseline_name = (
        baseline_prefix_name + "/" + baseline_network_module
        + ".baseline_512dim_sub4_48gbgpu_100eps_radam_bs360_sp"
    )
    memristor_report = {
        k: pretrain_report[k]
        for k in [fp32_baseline_name, fp32_baseline_name + "_greedy"]
        if k in pretrain_report
    }

    pruning_stats = {}
    # fast-path energy summaries per energy eval, own table in the report
    energy_stats = {}
    # 2026-10-04: the inherited-observer finetunes (v15/v16 preload keeps the base min/max observers,
    # ~25 % inflated FF ranges -> device WER too high) are out of the graph; only the from-scratch
    # trainings and the observer-reset (`_newobs`) runs remain. Set True to rebuild the old rows.
    STALE_OBSERVER_RUNS = False

    def _register_pruning_stats(training_name, train_job, num_epochs, pruning_cfg, weight_name_patterns=None):
        from i6_experiments.users.hilmes.tools.pruning_stats import CalculatePruningStatsJob

        stats_job = CalculatePruningStatsJob(
            checkpoint=train_job.out_checkpoints[num_epochs],
            threshold=getattr(pruning_cfg, "threshold", None),
            percentile=getattr(pruning_cfg, "percentile", None),
            tile_fraction=getattr(pruning_cfg, "tile_fraction", None),
            tile_size=getattr(pruning_cfg, "tile_size", 128),
            # exactly the LinearQuant weights that get a pruning_config in memristor_v14/v15/v16
            # (quantize_output=False, so the final linear is not pruned; depthwise_conv neither)
            weight_name_patterns=weight_name_patterns or [
                r"linear_ff\.weight$",
                r"linear_out\.weight$",
                r"pointwise_conv1\.weight$",
                r"pointwise_conv2\.weight$",
                r"qkv_proj\.weight$",
                r"out_proj\.weight$",
                r"linear_pos\.weight$",
            ],
        )
        stats_job.add_alias(training_name + "/pruning_stats")
        tk.register_output(training_name + "/pruning_stats.txt", stats_job.out_report)
        tk.register_output(training_name + "/pruning_histogram.png", stats_job.out_plot)
        pruning_stats[training_name] = stats_job.out_pruning_percent

    # from-scratch pruning
    for weight_bit in [4, 8]:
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
                    # seed non-pruned QAT baseline for this (weight_bit, dim, epochs)
                    base_name = (
                        baseline_prefix_name + "/" + network_module_mem_v10
                        + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                    )
                    for key in [base_name, base_name + "_greedy"]:
                        if key in pretrain_report:
                            memristor_report[key] = pretrain_report[key]
                    # Thresholding in comb. with weight decay causes a lot of weights to be pruned over training
                    for pruning_cfg, pruning_name in [
                        (ThresholdPruningConfig(start_epoch=1, threshold=0.02), "thresh0.02"),
                        (PercentilePruningConfig(start_epoch=1, percentile=0.1), "pctile0.1"),
                    ]:
                        model_config = MemristorModelTrainConfigV14(
                            **_make_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
                            weight_bit_prec=weight_bit,
                            pos_enc_converter_hardware_settings=prior_train_dac_settings,
                            weight_dropout=0.0,
                            weight_pruning=pruning_cfg,
                        )
                        for seed in range(1):
                            train_config_24gbgpu = {
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": (
                                    list(np.linspace(7e-6, 5e-4, (epochs // 2 - 20)))
                                    + list(np.linspace(5e-4, 5e-5, (epochs // 2 - 20)))
                                    + list(np.linspace(5e-5, 1e-7, 40))
                                ),
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": seed,
                                "torch_amp_options": {"dtype": "bfloat16"},
                            }
                            train_args = {
                                "config": train_config_24gbgpu,
                                "network_module": network_module_mem_v14,
                                "net_args": {"model_config_dict": asdict(model_config)},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            training_name = (
                                prefix_name + "/" + network_module_mem_v14
                                + f"_{epochs // 10}eps_{pruning_name}_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}"
                            )
                            train_job = training(
                                training_name, train_data_bpe128, train_args,
                                num_epochs=epochs, **default_returnn,
                            )
                            _register_pruning_stats(training_name, train_job, epochs, pruning_cfg)

                            if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                                train_job.rqmt['cpu'] = 8
                                train_job.hold()
                                train_job.move_to_hpc = True
                                continue  # 2026-10-12: no eval jobs until the training is pulled (waiting job dirs cost an NFS lookup per scan)

                            _ = run_non_memristor_eval(
                                training_name=training_name,
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data_bpe128,
                                rasr_config=as_training_rasr_config,
                                greedy_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                rasr_prior_scales=rasr_prior_scales,
                                rasr_lm_scales=rasr_lm_scales,
                                report_dict=memristor_report,
                            )
                            if "pctile" in pruning_name:
                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_24gbgpu,
                                    model_config=model_config,
                                    recog_name_prefix=training_name,
                                    # rasr_config=rasr_config_memristor,
                                    rasr_config=rasr_config_memristor_nostats,  # 2026-10-05: multi-scale search like the long loop
                                    greedy_config=None,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    # prior_scales=[0.5], lm_scales=[0.8],
                                    **multi_scale_search_kwargs(),
                                    # batch_size=3500000 if weight_bit not in [8] else 2500000,
                                    batch_size=3500000,
                                    max_runs=5,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v14,
                                    recog_network_module=network_module_mem_v14,
                                    fast_inference=True,
                                )

    def _make_v15_model_config_kwargs(frontend_config, conformer_size, activation_bit, converter_hardware_settings):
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

    # finetuning from non-pruned v10 checkpoints with v15
    for weight_bit in ([4, 8] if STALE_OBSERVER_RUNS else []):  # inherited observers, see STALE_OBSERVER_RUNS
        for activation_bit in [8]:
            for base_epochs in [1000]:
                for num_finetune_epochs in [50]:
                    for dim in [512]:
                        frontend_config_dim = _make_frontend_config(dim)
                        prior_train_dac_settings = DacAdcHardwareSettings(
                            input_bits=0,
                            output_precision_bits=0,
                            output_range_bits=0,
                            hardware_input_vmax=0.6,
                            hardware_output_current_scaling=8020.0,
                        )
                        base_checkpoint_name = (
                            baseline_prefix_name + "/" + network_module_mem_v10
                            + f"_{base_epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                        )
                        for key in [base_checkpoint_name, base_checkpoint_name + "_greedy"]:
                            if key in pretrain_report:
                                memristor_report[key] = pretrain_report[key]
                        for pruning_cfg, pruning_name in [
                            (ThresholdPruningConfig(start_epoch=1, threshold=0.02), "thresh0.02"),
                            (ThresholdPruningConfig(start_epoch=1, threshold=0.1), "thresh0.1"),
                            (ThresholdPruningConfig(start_epoch=1, threshold=1.0), "thresh1.0"),
                            (PercentilePruningConfig(start_epoch=1, percentile=0.1), "pctile0.1"),
                            (PercentilePruningConfig(start_epoch=1, percentile=0.2), "pctile0.2"),
                            (PercentilePruningConfig(start_epoch=1, percentile=0.3), "pctile0.3"),
                            (PercentilePruningConfig(start_epoch=1, percentile=0.4), "pctile0.4"),
                            (PercentilePruningConfig(start_epoch=1, percentile=0.8), "pctile0.8"),
                        ]:
                            model_config = MemristorModelTrainConfigV15(
                                **_make_v15_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
                                weight_bit_prec=weight_bit,
                                pos_enc_converter_hardware_settings=prior_train_dac_settings,
                                weight_dropout=0.0,
                                weight_pruning=pruning_cfg,
                            )
                            train_config_finetune = {
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": (
                                    list(np.linspace(7e-6, 1e-4, num_finetune_epochs // 2))
                                    + list(np.linspace(1e-4, 1e-7, num_finetune_epochs // 2))
                                ),
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": 0,
                                "torch_amp_options": {"dtype": "bfloat16"},
                                "preload_from_files": {
                                    "model": {
                                        "filename": finetune_models[base_checkpoint_name],
                                        "init_for_train": True,
                                        "ignore_missing": False,
                                    }
                                },
                            }
                            train_args = {
                                "config": train_config_finetune,
                                "network_module": network_module_mem_v15,
                                "net_args": {"model_config_dict": asdict(model_config)},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            training_name = (
                                prefix_name + "/" + network_module_mem_v15
                                + f"_ft{num_finetune_epochs}eps_from{base_epochs // 10}eps"
                                f"_{pruning_name}_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                            )
                            train_job = training(
                                training_name, train_data_bpe128, train_args,
                                num_epochs=num_finetune_epochs, **default_returnn,
                            )
                            _register_pruning_stats(training_name, train_job, num_finetune_epochs, pruning_cfg)

                            if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                                train_job.rqmt['cpu'] = 8
                                train_job.hold()
                                train_job.move_to_hpc = True

                            _ = run_non_memristor_eval(
                                training_name=training_name,
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data_bpe128,
                                rasr_config=as_training_rasr_config,
                                greedy_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                rasr_prior_scales=rasr_prior_scales,
                                rasr_lm_scales=rasr_lm_scales,
                                report_dict=memristor_report,
                            )

                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_finetune,
                                model_config=model_config,
                                recog_name_prefix=training_name,
                                rasr_config=rasr_config_memristor,
                                greedy_config=None,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.5],
                                lm_scales=[0.8],
                                batch_size=3500000 if weight_bit not in [8] else 2500000,
                                max_runs=5,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v15,
                                recog_network_module=network_module_mem_v15,
                                fast_inference=True,
                            )

                            model_config_no_prune = copy.deepcopy(model_config)
                            model_config_no_prune.weight_pruning = None
                            train_args_no_prune = copy.deepcopy(train_args)
                            train_args_no_prune["net_args"] = {"model_config_dict": asdict(model_config_no_prune)}

                            # _ = run_non_memristor_eval(
                            #     training_name=training_name + "/no_pruning",
                            #     train_job=train_job,
                            #     train_args=train_args_no_prune,
                            #     train_data=train_data_bpe128,
                            #     rasr_config=as_training_rasr_config,
                            #     greedy_config=as_training_greedy_decoder_config,
                            #     dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            #     rasr_prior_scales=rasr_prior_scales,
                            #     rasr_lm_scales=rasr_lm_scales,
                            #     report_dict=memristor_report,
                            # )
                            #
                            # run_memristor_cycle_eval(
                            #     train_job=train_job,
                            #     train_data=train_data_bpe128,
                            #     train_config=train_config_finetune,
                            #     model_config=model_config_no_prune,
                            #     recog_name_prefix=training_name + "/no_pruning",
                            #     rasr_config=rasr_config_memristor,
                            #     greedy_config=greedy_decoder_memristor,
                            #     dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            #     prior_scales=[0.5],
                            #     lm_scales=[0.8],
                            #     batch_size=3500000 if weight_bit not in [8] else 2500000,
                            #     max_runs=5,
                            #     report_dict=memristor_report,
                            #     prior_network_module=network_module_mem_v15,
                            #     recog_network_module=network_module_mem_v15,
                            # )

                            # explicit pruning comparison: pre-prune checkpoint via job, then eval with same
                            # pruning config (runtime masking becomes a no-op on already-zero weights)
                            # _ = run_non_memristor_eval(
                            #     training_name=training_name + "/explicit_pruning",
                            #     train_job=train_job,
                            #     train_args=train_args,
                            #     train_data=train_data_bpe128,
                            #     rasr_config=as_training_rasr_config,
                            #     greedy_config=as_training_greedy_decoder_config,
                            #     dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            #     rasr_prior_scales=rasr_prior_scales,
                            #     rasr_lm_scales=rasr_lm_scales,
                            #     report_dict=memristor_report,
                            #     prune_weights=True,
                            # )
    from ...pytorch_networks.ctc.qat_0711.memristor_v16_cfg import (
        ThresholdPruningConfig as ThreholdPruningConfigV2,
        PercentilePruningConfig as PercentilePruningConfigV2,
        PercentileThresholdPruningConfig,
        TilePruningConfig,
        GaussianWeightNoiseConfig as GaussianWeightNoiseConfigV16,  # pruning + noise rows (2026-10-20)
        TilePruningConfigV3,  # tile ranking criterion, noft rows (2026-10-24)
    )
    for weight_bit in ([4, 8] if STALE_OBSERVER_RUNS else []):  # inherited observers, see STALE_OBSERVER_RUNS
        for activation_bit in [8]:
            for base_epochs in [1000]:
                for num_finetune_epochs in [50]:
                    for dim in [512]:
                        frontend_config_dim = _make_frontend_config(dim)
                        prior_train_dac_settings = DacAdcHardwareSettings(
                            input_bits=0,
                            output_precision_bits=0,
                            output_range_bits=0,
                            hardware_input_vmax=0.6,
                            hardware_output_current_scaling=8020.0,
                        )
                        base_checkpoint_name = (
                            baseline_prefix_name + "/" + network_module_mem_v10
                            + f"_{base_epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                        )
                        for key in [base_checkpoint_name, base_checkpoint_name + "_greedy"]:
                            if key in pretrain_report:
                                memristor_report[key] = pretrain_report[key]
                        # v15 is identical to v16 when prune_before_quant is False
                        for pruning_cfg, pruning_name in [
                            (ThreholdPruningConfigV2(start_epoch=1, threshold=0.02, prune_before_quant=True), "thresh0.02_beforequant"),
                            (ThreholdPruningConfigV2(start_epoch=1, threshold=0.1, prune_before_quant=True), "thresh0.1_beforequant"),
                            (ThreholdPruningConfigV2(start_epoch=1, threshold=1.0, prune_before_quant=True), "thresh1.0_beforequant"),
                            (PercentilePruningConfigV2(start_epoch=1, percentile=0.1, prune_before_quant=True), "pctile0.1_beforequant"),
                            (PercentilePruningConfigV2(start_epoch=1, percentile=0.2, prune_before_quant=True), "pctile0.2_beforequant"),
                            (PercentilePruningConfigV2(start_epoch=1, percentile=0.3, prune_before_quant=True), "pctile0.3_beforequant"),
                            (PercentilePruningConfigV2(start_epoch=1, percentile=0.4, prune_before_quant=True), "pctile0.4_beforequant"),
                            (PercentilePruningConfigV2(start_epoch=1, percentile=0.8, prune_before_quant=True), "pctile0.8_beforequant"),
                        ]:
                            model_config = MemristorModelTrainConfigV16(
                                **_make_v15_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
                                weight_bit_prec=weight_bit,
                                pos_enc_converter_hardware_settings=prior_train_dac_settings,
                                weight_dropout=0.0,
                                weight_pruning=pruning_cfg,
                            )
                            train_config_finetune = {
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": (
                                    list(np.linspace(7e-6, 1e-4, num_finetune_epochs // 2))
                                    + list(np.linspace(1e-4, 1e-7, num_finetune_epochs // 2))
                                ),
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": 0,
                                "torch_amp_options": {"dtype": "bfloat16"},
                                "preload_from_files": {
                                    "model": {
                                        "filename": finetune_models[base_checkpoint_name],
                                        "init_for_train": True,
                                        "ignore_missing": False,
                                    }
                                },
                            }
                            train_args = {
                                "config": train_config_finetune,
                                "network_module": network_module_mem_v16,
                                "net_args": {"model_config_dict": asdict(model_config)},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            training_name = (
                                prefix_name + "/" + network_module_mem_v16
                                + f"_ft{num_finetune_epochs}eps_from{base_epochs // 10}eps"
                                f"_{pruning_name}_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                            )
                            train_job = training(
                                training_name, train_data_bpe128, train_args,
                                num_epochs=num_finetune_epochs, **default_returnn,
                            )
                            _register_pruning_stats(training_name, train_job, num_finetune_epochs, pruning_cfg)

                            if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                                train_job.rqmt['cpu'] = 8
                                train_job.hold()
                                train_job.move_to_hpc = True

                            _ = run_non_memristor_eval(
                                training_name=training_name,
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data_bpe128,
                                rasr_config=as_training_rasr_config,
                                greedy_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                rasr_prior_scales=rasr_prior_scales,
                                rasr_lm_scales=rasr_lm_scales,
                                report_dict=memristor_report,
                            )

                            # fast-path energy for the percentile sparsity axis (cycle 1 only,
                            # energy is cycle-invariant, see mixed_prec); thresh rows are
                            # WER-broken or redundant with pctile
                            if "pctile" in pruning_name:
                                energy_kwargs = {
                                    "energy_recog_network_module": network_module_mem_v16,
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
                                    },
                                    "energy_report_dict": energy_stats,
                                }
                            else:
                                energy_kwargs = {}

                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_finetune,
                                model_config=model_config,
                                recog_name_prefix=training_name,
                                rasr_config=rasr_config_memristor,
                                greedy_config=None,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.5],
                                lm_scales=[0.8],
                                batch_size=3500000 if weight_bit not in [8] else 2500000,
                                max_runs=5,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v16,
                                recog_network_module=network_module_mem_v16,
                                fast_inference=True,
                                **energy_kwargs,
                            )

                            if weight_bit == 4 and pruning_name in [
                                "thresh0.02_beforequant", "pctile0.2_beforequant",
                            ]:
                                # parallel no_outq eval (out-quants -> nn.Identity) for two
                                # pruning settings; conversion/prior jobs shared with the run
                                # above, results land under <training_name>_no_outq
                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_finetune,
                                    model_config=model_config,
                                    recog_name_prefix=training_name,
                                    rasr_config=rasr_config_memristor,
                                    greedy_config=None,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    prior_scales=[0.5],
                                    lm_scales=[0.8],
                                    batch_size=3500000,
                                    max_runs=5,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v16,
                                    recog_network_module=network_module_mem_v16,
                                    fast_inference=True,
                                    no_outq=True,
                                )

                            # model_config_no_prune = copy.deepcopy(model_config)
                            # model_config_no_prune.weight_pruning = None
                            # train_args_no_prune = copy.deepcopy(train_args)
                            # train_args_no_prune["net_args"] = {"model_config_dict": asdict(model_config_no_prune)}
                            #
                            # _ = run_non_memristor_eval(
                            #     training_name=training_name + "/no_pruning",
                            #     train_job=train_job,
                            #     train_args=train_args_no_prune,
                            #     train_data=train_data_bpe128,
                            #     rasr_config=as_training_rasr_config,
                            #     greedy_config=as_training_greedy_decoder_config,
                            #     dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            #     rasr_prior_scales=rasr_prior_scales,
                            #     rasr_lm_scales=rasr_lm_scales,
                            #     report_dict=memristor_report,
                            # )
                            #
                            # run_memristor_cycle_eval(
                            #     train_job=train_job,
                            #     train_data=train_data_bpe128,
                            #     train_config=train_config_finetune,
                            #     model_config=model_config_no_prune,
                            #     recog_name_prefix=training_name + "/no_pruning",
                            #     rasr_config=rasr_config_memristor,
                            #     greedy_config=greedy_decoder_memristor,
                            #     dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            #     prior_scales=[0.5],
                            #     lm_scales=[0.8],
                            #     batch_size=3500000 if weight_bit not in [8] else 2500000,
                            #     max_runs=5,
                            #     report_dict=memristor_report,
                            #     prior_network_module=network_module_mem_v16,
                            #     recog_network_module=network_module_mem_v16,
                            # )

                            # unpruned anchor for the energy axis: same checkpoint, pruning mask
                            # dropped at conversion (isolates the mask's device/current savings);
                            # once per weight_bit, new conversion/prior jobs
                            if pruning_name == "pctile0.1_beforequant":
                                model_config_no_prune = copy.deepcopy(model_config)
                                model_config_no_prune.weight_pruning = None
                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_finetune,
                                    model_config=model_config_no_prune,
                                    recog_name_prefix=training_name + "/no_pruning",
                                    rasr_config=rasr_config_memristor,
                                    greedy_config=None,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    prior_scales=[0.5],
                                    lm_scales=[0.8],
                                    batch_size=3500000 if weight_bit not in [8] else 2500000,
                                    max_runs=5,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v16,
                                    recog_network_module=network_module_mem_v16,
                                    fast_inference=True,
                                    **energy_kwargs,
                                )
                                # DAC input statistics (zero inputs, |V| histogram) for the
                                # unpruned w4/w8 references: one extra energy recognition on
                                # the cached conversion, keyed "<...>_energy_in"
                                energy_kwargs_in = copy.deepcopy(energy_kwargs)
                                energy_kwargs_in["energy_measure_args"]["input_stats"] = True
                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_finetune,
                                    model_config=model_config_no_prune,
                                    recog_name_prefix=training_name + "/no_pruning",
                                    rasr_config=rasr_config_memristor,
                                    greedy_config=None,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    prior_scales=[0.5],
                                    lm_scales=[0.8],
                                    batch_size=3500000 if weight_bit not in [8] else 2500000,
                                    max_runs=5,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v16,
                                    recog_network_module=network_module_mem_v16,
                                    fast_inference=True,
                                    energy_name_suffix="_in",
                                    **energy_kwargs_in,
                                )

                            # # explicit pruning comparison: pre-prune checkpoint via job, then eval with same
                            # # pruning config (runtime masking becomes a no-op on already-zero weights)
                            # _ = run_non_memristor_eval(
                            #     training_name=training_name + "/explicit_pruning",
                            #     train_job=train_job,
                            #     train_args=train_args,
                            #     train_data=train_data_bpe128,
                            #     rasr_config=as_training_rasr_config,
                            #     greedy_config=as_training_greedy_decoder_config,
                            #     dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            #     rasr_prior_scales=rasr_prior_scales,
                            #     rasr_lm_scales=rasr_lm_scales,
                            #     report_dict=memristor_report,
                            #     prune_weights=True,
                            # )

    # energy measurement on the plain v16 module, incl. DAC input statistics; shared by the
    # ft25 references, the structured runs and the cliff runs below
    # digital -> device gap decomposition for plain-v16 checkpoints (2026-09-18), same three arms
    # as _gap_decomposition_evals in the mixed-prec function: readout noise off / ideal
    # programming / both off; recognition only, fast path
    def _gap_decomposition_evals_v16(train_job, train_config, model_config, training_name, batch_size):
        from synaptogen_ml.memristor_modules.config import CycleCorrectionSettings
        model_config_ideal = copy.deepcopy(model_config)
        model_config_ideal.correction_settings = CycleCorrectionSettings(
            num_cycles=None, test_input_value=None, relative_deviation=None, ideal_programming=True
        )
        for suffix, cfg, max_runs, nonoise in [
            ("nonoise", model_config, 5, True),
            ("ideal", model_config_ideal, 3, False),
            ("ideal_nonoise", model_config_ideal, 1, True),
        ]:
            run_memristor_cycle_eval(
                train_job=train_job,
                train_data=train_data_bpe128,
                train_config=train_config,
                model_config=cfg,
                recog_name_prefix=training_name + "/" + suffix,
                rasr_config=rasr_config_memristor,
                greedy_config=None,
                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                prior_scales=[0.5],
                lm_scales=[0.8],
                batch_size=batch_size,
                max_runs=max_runs,
                report_dict=memristor_report,
                prior_network_module=network_module_mem_v16,
                recog_network_module=network_module_mem_v16,
                fast_inference=True,
                noise_free_inference=nonoise,
            )

    def _v16_energy_kwargs():
        return {
            "energy_recog_network_module": network_module_mem_v16,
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

    # 25-eps percentile finetune with thresholds applied on top at recognition only
    # (union mask via PercentileThresholdPruningConfig, no retraining per threshold)
    for weight_bit in ([4, 8] if STALE_OBSERVER_RUNS else []):  # inherited observers, see STALE_OBSERVER_RUNS
        for activation_bit in [8]:
            for base_epochs in [1000]:
                for num_finetune_epochs in [25]:
                    for dim in [512]:
                        frontend_config_dim = _make_frontend_config(dim)
                        prior_train_dac_settings = DacAdcHardwareSettings(
                            input_bits=0,
                            output_precision_bits=0,
                            output_range_bits=0,
                            hardware_input_vmax=0.6,
                            hardware_output_current_scaling=8020.0,
                        )
                        base_checkpoint_name = (
                            baseline_prefix_name + "/" + network_module_mem_v10
                            + f"_{base_epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                        )
                        for key in [base_checkpoint_name, base_checkpoint_name + "_greedy"]:
                            if key in pretrain_report:
                                memristor_report[key] = pretrain_report[key]
                        for percentile in [0.1, 0.2, 0.4]:
                            pruning_cfg = PercentilePruningConfigV2(
                                start_epoch=1, percentile=percentile, prune_before_quant=True
                            )
                            pruning_name = f"pctile{percentile}_beforequant"
                            model_config = MemristorModelTrainConfigV16(
                                **_make_v15_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
                                weight_bit_prec=weight_bit,
                                pos_enc_converter_hardware_settings=prior_train_dac_settings,
                                weight_dropout=0.0,
                                weight_pruning=pruning_cfg,
                            )
                            train_config_finetune = {
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": (
                                    list(np.linspace(7e-6, 1e-4, num_finetune_epochs // 2))
                                    + list(np.linspace(1e-4, 1e-7, num_finetune_epochs // 2))
                                ),
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": 0,
                                "torch_amp_options": {"dtype": "bfloat16"},
                                "preload_from_files": {
                                    "model": {
                                        "filename": finetune_models[base_checkpoint_name],
                                        "init_for_train": True,
                                        "ignore_missing": False,
                                    }
                                },
                            }
                            train_args = {
                                "config": train_config_finetune,
                                "network_module": network_module_mem_v16,
                                "net_args": {"model_config_dict": asdict(model_config)},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            training_name = (
                                prefix_name + "/pctile_thresh/" + network_module_mem_v16
                                + f"_ft{num_finetune_epochs}eps_from{base_epochs // 10}eps"
                                f"_{pruning_name}_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                            )
                            train_job = training(
                                training_name, train_data_bpe128, train_args,
                                num_epochs=num_finetune_epochs, **default_returnn,
                            )
                            _register_pruning_stats(training_name, train_job, num_finetune_epochs, pruning_cfg)

                            if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                                train_job.rqmt['cpu'] = 8
                                train_job.hold()
                                train_job.move_to_hpc = True
                                train_job.rqmt['time'] = 12

                            _ = run_non_memristor_eval(
                                training_name=training_name,
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data_bpe128,
                                rasr_config=as_training_rasr_config,
                                greedy_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                rasr_prior_scales=rasr_prior_scales,
                                rasr_lm_scales=rasr_lm_scales,
                                report_dict=memristor_report,
                            )

                            # hardware eval of the ft25 pctile runs (fast path): same-recipe
                            # unstructured reference for the ft25 structured/cliff runs below;
                            # energy added 2026-09-16 (extra recognition on the cached conversion)
                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_finetune,
                                model_config=model_config,
                                recog_name_prefix=training_name,
                                rasr_config=rasr_config_memristor,
                                greedy_config=None,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.5],
                                lm_scales=[0.8],
                                batch_size=3500000 if weight_bit not in [8] else 2500000,
                                max_runs=5,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v16,
                                recog_network_module=network_module_mem_v16,
                                fast_inference=True,
                                **_v16_energy_kwargs(),
                            )

                            # unpruned ft25 anchor (0 % row of the poster tables): same checkpoint,
                            # mask dropped at conversion, like the ft50 no_pruning eval above
                            if pruning_name == "pctile0.1_beforequant":
                                model_config_no_prune = copy.deepcopy(model_config)
                                model_config_no_prune.weight_pruning = None
                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_finetune,
                                    model_config=model_config_no_prune,
                                    recog_name_prefix=training_name + "/no_pruning",
                                    rasr_config=rasr_config_memristor,
                                    greedy_config=None,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    prior_scales=[0.5],
                                    lm_scales=[0.8],
                                    batch_size=3500000 if weight_bit not in [8] else 2500000,
                                    max_runs=5,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v16,
                                    recog_network_module=network_module_mem_v16,
                                    fast_inference=True,
                                    **_v16_energy_kwargs(),
                                )

                            for threshold in [0.02, 0.05, 0.1]:
                                combined_cfg = PercentileThresholdPruningConfig(
                                    start_epoch=1,
                                    percentile=percentile,
                                    threshold=threshold,
                                    prune_before_quant=True,
                                )
                                model_config_thresh = copy.deepcopy(model_config)
                                model_config_thresh.weight_pruning = combined_cfg
                                train_args_thresh = copy.deepcopy(train_args)
                                train_args_thresh["net_args"] = {"model_config_dict": asdict(model_config_thresh)}
                                variant_name = training_name + f"/thresh{threshold}_on_top"

                                _ = run_non_memristor_eval(
                                    training_name=variant_name,
                                    train_job=train_job,
                                    train_args=train_args_thresh,
                                    train_data=train_data_bpe128,
                                    rasr_config=as_training_rasr_config,
                                    greedy_config=as_training_greedy_decoder_config,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    rasr_prior_scales=rasr_prior_scales,
                                    rasr_lm_scales=rasr_lm_scales,
                                    report_dict=memristor_report,
                                )
                                _register_pruning_stats(variant_name, train_job, num_finetune_epochs, combined_cfg)

                                if os.path.exists(f"{train_job._sis_path()}/finished.run.1") and False:
                                    run_memristor_cycle_eval(
                                        train_job=train_job,
                                        train_data=train_data_bpe128,
                                        train_config=train_config_finetune,
                                        model_config=model_config_thresh,
                                        recog_name_prefix=variant_name,
                                        rasr_config=rasr_config_memristor,
                                        greedy_config=None,
                                        dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                        prior_scales=[0.5],
                                        lm_scales=[0.8],
                                        batch_size=3500000 if weight_bit not in [8] else 2500000,
                                        max_runs=5,
                                        report_dict=memristor_report,
                                        prior_network_module=network_module_mem_v16,
                                        recog_network_module=network_module_mem_v16,
                                    )

    # structured pruning (whole 128x128 tiles, their crossbars disappear -> "arr act/all" in the
    # energy table) and the unstructured cliff (50-80 % for both bit widths); ft25 (QAT within
    # 0.1 of ft50, on device identical), fast-path eval + energy incl. DAC input statistics
    for weight_bit in ([4, 8] if STALE_OBSERVER_RUNS else []):  # inherited observers, see STALE_OBSERVER_RUNS
        for activation_bit in [8]:
            for base_epochs in [1000]:
                for num_finetune_epochs in [25]:
                    for dim in [512]:
                        frontend_config_dim = _make_frontend_config(dim)
                        prior_train_dac_settings = DacAdcHardwareSettings(
                            input_bits=0,
                            output_precision_bits=0,
                            output_range_bits=0,
                            hardware_input_vmax=0.6,
                            hardware_output_current_scaling=8020.0,
                        )
                        base_checkpoint_name = (
                            baseline_prefix_name + "/" + network_module_mem_v10
                            + f"_{base_epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                        )
                        variants = [
                            ("structured", TilePruningConfig(start_epoch=1, tile_fraction=f, prune_before_quant=True),
                             f"tiles{f}_beforequant")
                            for f in [0.1, 0.2, 0.3, 0.4]
                        ] + [
                            ("cliff", PercentilePruningConfigV2(start_epoch=1, percentile=p, prune_before_quant=True),
                             f"pctile{p}_beforequant")
                            for p in {4: [0.5, 0.6, 0.7, 0.8], 8: [0.5, 0.6, 0.7, 0.8]}[weight_bit]  # 0.7/0.8 added 2026-09-16: symmetric ft25 table
                        ]
                        for subfolder, pruning_cfg, pruning_name in variants:
                            model_config = MemristorModelTrainConfigV16(
                                **_make_v15_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
                                weight_bit_prec=weight_bit,
                                pos_enc_converter_hardware_settings=prior_train_dac_settings,
                                weight_dropout=0.0,
                                weight_pruning=pruning_cfg,
                            )
                            train_config_finetune = {
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": (
                                    list(np.linspace(7e-6, 1e-4, num_finetune_epochs // 2))
                                    + list(np.linspace(1e-4, 1e-7, num_finetune_epochs // 2))
                                ),
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": 0,
                                "torch_amp_options": {"dtype": "bfloat16"},
                                "preload_from_files": {
                                    "model": {
                                        "filename": finetune_models[base_checkpoint_name],
                                        "init_for_train": True,
                                        "ignore_missing": False,
                                    }
                                },
                            }
                            train_args = {
                                "config": train_config_finetune,
                                "network_module": network_module_mem_v16,
                                "net_args": {"model_config_dict": asdict(model_config)},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            training_name = (
                                prefix_name + f"/{subfolder}/" + network_module_mem_v16
                                + f"_ft{num_finetune_epochs}eps_from{base_epochs // 10}eps"
                                f"_{pruning_name}_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                            )
                            train_job = training(
                                training_name, train_data_bpe128, train_args,
                                num_epochs=num_finetune_epochs, **default_returnn,
                            )
                            _register_pruning_stats(training_name, train_job, num_finetune_epochs, pruning_cfg)

                            if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                                train_job.rqmt['cpu'] = 8
                                train_job.hold()
                                train_job.move_to_hpc = True
                                train_job.rqmt['time'] = 12

                            _ = run_non_memristor_eval(
                                training_name=training_name,
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data_bpe128,
                                rasr_config=as_training_rasr_config,
                                greedy_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                rasr_prior_scales=rasr_prior_scales,
                                rasr_lm_scales=rasr_lm_scales,
                                report_dict=memristor_report,
                            )
                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_finetune,
                                model_config=model_config,
                                recog_name_prefix=training_name,
                                rasr_config=rasr_config_memristor,
                                greedy_config=None,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.5],
                                lm_scales=[0.8],
                                batch_size=3500000 if weight_bit not in [8] else 2500000,
                                max_runs=5,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v16,
                                recog_network_module=network_module_mem_v16,
                                fast_inference=True,
                                **_v16_energy_kwargs(),
                            )
                            if subfolder == "structured" and weight_bit == 8 and pruning_name in [
                                "tiles0.2_beforequant", "tiles0.4_beforequant"
                            ]:
                                _gap_decomposition_evals_v16(
                                    train_job, train_config_finetune, model_config, training_name, batch_size=2500000
                                )

    # structured-pruning diagnostics (2026-09-18), 8 bit, 20 % tiles: why do tiles cost so much more
    # than single weights? (a) 50-epoch finetune (recovery length), (b) positional-encoding
    # projection left unpruned (the device-sensitive matrix), (c) 64x64 and (d) 32x32 tiles (block
    # size; crossbars stay 128x128, so only WER and LRS cells are informative there)
    from ...pytorch_networks.ctc.qat_0711.memristor_v16_cfg import TilePruningConfigV2
    _patterns_no_pos = [
        r"linear_ff\.weight$", r"linear_out\.weight$", r"pointwise_conv1\.weight$",
        r"pointwise_conv2\.weight$", r"qkv_proj\.weight$", r"out_proj\.weight$",
    ]
    for weight_bit in ([8] if STALE_OBSERVER_RUNS else []):  # inherited observers, see STALE_OBSERVER_RUNS
        for activation_bit in [8]:
            for base_epochs in [1000]:
                for dim in [512]:
                    frontend_config_dim = _make_frontend_config(dim)
                    prior_train_dac_settings = DacAdcHardwareSettings(
                        input_bits=0,
                        output_precision_bits=0,
                        output_range_bits=0,
                        hardware_input_vmax=0.6,
                        hardware_output_current_scaling=8020.0,
                    )
                    base_checkpoint_name = (
                        baseline_prefix_name + "/" + network_module_mem_v10
                        + f"_{base_epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                    )
                    variants = [
                        (50, TilePruningConfig(start_epoch=1, tile_fraction=0.2, prune_before_quant=True),
                         "tiles0.2_beforequant", None),
                        (25, TilePruningConfigV2(start_epoch=1, tile_fraction=0.2, prune_before_quant=True, skip_pos_enc=True),
                         "tiles0.2_nopos_beforequant", _patterns_no_pos),
                        (25, TilePruningConfig(start_epoch=1, tile_fraction=0.2, prune_before_quant=True, tile_size=64),
                         "tiles0.2_ts64_beforequant", None),
                        (25, TilePruningConfig(start_epoch=1, tile_fraction=0.2, prune_before_quant=True, tile_size=32),
                         "tiles0.2_ts32_beforequant", None),
                    ]
                    for num_finetune_epochs, pruning_cfg, pruning_name, stats_patterns in variants:
                        model_config = MemristorModelTrainConfigV16(
                            **_make_v15_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
                            weight_bit_prec=weight_bit,
                            pos_enc_converter_hardware_settings=prior_train_dac_settings,
                            weight_dropout=0.0,
                            weight_pruning=pruning_cfg,
                        )
                        train_config_finetune = {
                            "optimizer": {
                                "class": "radam",
                                "epsilon": 1e-12,
                                "weight_decay": 1e-2,
                                "decoupled_weight_decay": True,
                            },
                            "learning_rates": (
                                list(np.linspace(7e-6, 1e-4, num_finetune_epochs // 2))
                                + list(np.linspace(1e-4, 1e-7, num_finetune_epochs // 2))
                            ),
                            "batch_size": 360 * 16000,
                            "max_seq_length": {"audio_features": 35 * 16000},
                            "accum_grad_multiple_step": 1,
                            "gradient_clip_norm": 1.0,
                            "seed": 0,
                            "torch_amp_options": {"dtype": "bfloat16"},
                            "preload_from_files": {
                                "model": {
                                    "filename": finetune_models[base_checkpoint_name],
                                    "init_for_train": True,
                                    "ignore_missing": False,
                                }
                            },
                        }
                        train_args = {
                            "config": train_config_finetune,
                            "network_module": network_module_mem_v16,
                            "net_args": {"model_config_dict": asdict(model_config)},
                            "debug": False,
                            "post_config": {"num_workers_per_gpu": 8},
                            "use_speed_perturbation": True,
                        }
                        training_name = (
                            prefix_name + "/structured_diag/" + network_module_mem_v16
                            + f"_ft{num_finetune_epochs}eps_from{base_epochs // 10}eps"
                            f"_{pruning_name}_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                        )
                        train_job = training(
                            training_name, train_data_bpe128, train_args,
                            num_epochs=num_finetune_epochs, **default_returnn,
                        )
                        _register_pruning_stats(
                            training_name, train_job, num_finetune_epochs, pruning_cfg, weight_name_patterns=stats_patterns
                        )

                        if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                            train_job.rqmt['cpu'] = 8
                            train_job.hold()
                            train_job.move_to_hpc = True
                            train_job.rqmt['time'] = 12

                        _ = run_non_memristor_eval(
                            training_name=training_name,
                            train_job=train_job,
                            train_args=train_args,
                            train_data=train_data_bpe128,
                            rasr_config=as_training_rasr_config,
                            greedy_config=as_training_greedy_decoder_config,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            rasr_prior_scales=rasr_prior_scales,
                            rasr_lm_scales=rasr_lm_scales,
                            report_dict=memristor_report,
                        )
                        run_memristor_cycle_eval(
                            train_job=train_job,
                            train_data=train_data_bpe128,
                            train_config=train_config_finetune,
                            model_config=model_config,
                            recog_name_prefix=training_name,
                            rasr_config=rasr_config_memristor,
                            greedy_config=None,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            prior_scales=[0.5],
                            lm_scales=[0.8],
                            batch_size=2500000,
                            max_runs=5,
                            report_dict=memristor_report,
                            prior_network_module=network_module_mem_v16,
                            recog_network_module=network_module_mem_v16,
                            fast_inference=True,
                            **_v16_energy_kwargs(),
                        )

    # quantization-range granularity control (2026-09-17): per-tensor vs per-output-channel
    # ranges, same ft25 recipe, no pruning. Per-channel = one digital scale per crossbar column
    # (memristor_v16_per_channel.py); convs stay per tensor like in the per-tile models. The
    # per-tensor run doubles as the clean 0 % reference of the pruning tables.
    for weight_bit in ([4, 8] if STALE_OBSERVER_RUNS else []):  # inherited observers, see STALE_OBSERVER_RUNS
        for activation_bit in [8]:
            for base_epochs in [1000]:
                for num_finetune_epochs in [25]:
                    for dim in [512]:
                        frontend_config_dim = _make_frontend_config(dim)
                        prior_train_dac_settings = DacAdcHardwareSettings(
                            input_bits=0,
                            output_precision_bits=0,
                            output_range_bits=0,
                            hardware_input_vmax=0.6,
                            hardware_output_current_scaling=8020.0,
                        )
                        base_checkpoint_name = (
                            baseline_prefix_name + "/" + network_module_mem_v10
                            + f"_{base_epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                        )
                        for range_name, quant_method in [
                            ("per_tensor", "per_tensor_symmetric"),
                            ("per_channel", "per_channel_symmetric"),
                        ]:
                            model_config_kwargs = _make_v15_model_config_kwargs(
                                frontend_config_dim, dim, activation_bit, prior_train_dac_settings
                            )
                            model_config_kwargs["weight_quant_method"] = quant_method
                            model_config = MemristorModelTrainConfigV16(
                                **model_config_kwargs,
                                weight_bit_prec=weight_bit,
                                pos_enc_converter_hardware_settings=prior_train_dac_settings,
                                weight_dropout=0.0,
                                weight_pruning=None,
                            )
                            train_config_finetune = {
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": (
                                    list(np.linspace(7e-6, 1e-4, num_finetune_epochs // 2))
                                    + list(np.linspace(1e-4, 1e-7, num_finetune_epochs // 2))
                                ),
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": 0,
                                "torch_amp_options": {"dtype": "bfloat16"},
                                "preload_from_files": {
                                    "model": {
                                        "filename": finetune_models[base_checkpoint_name],
                                        "init_for_train": True,
                                        "ignore_missing": False,
                                    }
                                },
                            }
                            train_args = {
                                "config": train_config_finetune,
                                "network_module": network_module_mem_v16,
                                "net_args": {"model_config_dict": asdict(model_config)},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            training_name = (
                                prefix_name + "/range/" + network_module_mem_v16
                                + f"_ft{num_finetune_epochs}eps_from{base_epochs // 10}eps"
                                f"_{range_name}_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                            )
                            train_job = training(
                                training_name, train_data_bpe128, train_args,
                                num_epochs=num_finetune_epochs, **default_returnn,
                            )

                            if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                                train_job.rqmt['cpu'] = 8
                                train_job.hold()
                                train_job.move_to_hpc = True
                                train_job.rqmt['time'] = 12

                            _ = run_non_memristor_eval(
                                training_name=training_name,
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data_bpe128,
                                rasr_config=as_training_rasr_config,
                                greedy_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                rasr_prior_scales=rasr_prior_scales,
                                rasr_lm_scales=rasr_lm_scales,
                                report_dict=memristor_report,
                            )
                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_finetune,
                                model_config=model_config,
                                recog_name_prefix=training_name,
                                rasr_config=rasr_config_memristor,
                                greedy_config=None,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.5],
                                lm_scales=[0.8],
                                batch_size=3500000 if weight_bit not in [8] else 2500000,
                                max_runs=5,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v16,
                                recog_network_module=network_module_mem_v16,
                                fast_inference=True,
                                **_v16_energy_kwargs(),
                            )

    # comparable finetune length (2026-09-19): the poster's pruning numbers were 25 SUB-epochs
    # (2.5 passes, partition 10) while the bit-level models got 100 sub-epochs (10 passes) and the
    # structured runs were still improving when their schedule ended. Every poster configuration
    # of the pruning recipe again at 100 and 250 sub-epochs (10 / 25 passes), same schedule shape.
    # NOTE: the pruning-recipe names count sub-epochs ("ft100eps" = 10 passes), the mixed_prec
    # names divide by 10 ("ft10eps" = 100 sub-epochs = 10 passes).
    # (no-stepstats decoder configs: defined next to rasr_config_memristor at the top of this function)
    # 2026-10-20 diagnostic (energy-paper, user's go): 50-pass w8 rows re-quantized with per-tile 8-bit weight
    # ranges (tile observers from the final weights, energy-bitlevel's v17 per-tile module); recognition only
    from ...pytorch_networks.ctc.qat_0711.claude.memristor_v17_dynmic_prec_cfg import (
        QuantModelTrainConfigV16 as MemristorModelTrainConfigV17SubMatrix,
    )
    network_module_mem_v17_submatrix = "ctc.qat_0711.claude.memristor_v17_dynmic_prec"
    # TILERANGE_DIAG_ROWS = ["pctile0.8_beforequant", "per_tensor"]  # until the v17 cfg knew TilePruningConfig
    TILERANGE_DIAG_ROWS = ["tiles0.4_beforequant", "pctile0.8_beforequant", "per_tensor"]
    # 2026-10-20 (user): pruning + weight-noise trainings, (finetune sub-epochs, pruning_name), w8 / newobs only
    NOISE_ROWS = {(100, "per_tensor"), (100, "pctile0.4_beforequant"), (100, "pctile0.6_beforequant"),
                  (500, "per_tensor"), (500, "pctile0.8_beforequant")}
    # 2026-11-18 (user): structured pruning + the same noise, 20 / 40 % at 10 / 25 / 50 passes
    NOISE_ROWS |= {(e, f"tiles{f}_beforequant") for e in [100, 250, 500] for f in [0.2, 0.4]}

    def _uniform_tile_layout(bits, dim, tile=128):
        """one precision per 128-row tile of every linear (= mixed_prec's _tile_layout([b], [b] * 3, [b], b))"""
        rows = lambda out: [bits] * (out // tile)
        return {
            "ff": {"lin_1": rows(dim * 4), "lin_2": rows(dim)},
            "mhsa": {"W_i": rows(3 * dim), "W_o": rows(dim), "learn_emb": bits},
            "conv": {"pconv_1": rows(2 * dim), "pconv_2": rows(dim), "dconv": bits},
        }

    for weight_bit in [4, 8]:
        for activation_bit in [8]:
            for base_epochs in [1000]:
                # for num_finetune_epochs in [100, 250]:
                for num_finetune_epochs in [100, 250, 500]:  # 500 (50 passes) only with observer reset, 2026-10-04
                    for dim in [512]:
                        frontend_config_dim = _make_frontend_config(dim)
                        prior_train_dac_settings = DacAdcHardwareSettings(
                            input_bits=0,
                            output_precision_bits=0,
                            output_range_bits=0,
                            hardware_input_vmax=0.6,
                            hardware_output_current_scaling=8020.0,
                        )
                        base_checkpoint_name = (
                            baseline_prefix_name + "/" + network_module_mem_v10
                            + f"_{base_epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                        )
                        variants = [
                            ("structured", TilePruningConfig(start_epoch=1, tile_fraction=f, prune_before_quant=True),
                             f"tiles{f}_beforequant", "per_tensor_symmetric")
                            for f in [0.1, 0.2, 0.3, 0.4]
                        ] + [
                            ("unstructured", PercentilePruningConfigV2(start_epoch=1, percentile=p, prune_before_quant=True),
                             f"pctile{p}_beforequant", "per_tensor_symmetric")
                            for p in [0.1, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8]
                        ] + [
                            ("range", None, "per_tensor", "per_tensor_symmetric"),   # = unpruned anchor (0 % rows)
                            ("range", None, "per_channel", "per_channel_symmetric"),
                        ] + [
                            # 2026-10-20 (user): unstructured pruning + per-bit Gaussian weight noise (dev of the bit-level
                            # gauss rows), 5th element = noise cfg; w8 / newobs rows of NOISE_ROWS only (filter below)
                            ("noise", PercentilePruningConfigV2(start_epoch=1, percentile=p, prune_before_quant=True) if p else None,
                             f"pctile{p}_beforequant" if p else "per_tensor", "per_tensor_symmetric",
                             GaussianWeightNoiseConfigV16(dev=0.05, start_epoch=1))
                            for p in [None, 0.4, 0.6, 0.8]
                        ] + [
                            # 2026-11-18 (user): structured pruning + per-bit Gaussian weight noise (rows of NOISE_ROWS)
                            ("noise", TilePruningConfig(start_epoch=1, tile_fraction=f, prune_before_quant=True),
                             f"tiles{f}_beforequant", "per_tensor_symmetric",
                             GaussianWeightNoiseConfigV16(dev=0.05, start_epoch=1))
                            for f in [0.2, 0.4]
                        ] + [
                            # 2026-11-18 (user): prune tiles smaller than the 128x128 arrays; 10 passes / newobs only
                            ("structured_small",
                             TilePruningConfig(start_epoch=1, tile_fraction=f, prune_before_quant=True, tile_size=ts),
                             f"tiles{f}_ts{ts}_beforequant", "per_tensor_symmetric")
                            for ts in [64, 32, 16]
                            for f in [0.1, 0.4]
                        ]
                        # 2026-09-26: tables (1)/(2) again (8 and 4 bit) with the observers reset at preload
                        # (get_observer_excludes, as the v14 "newobs" anchor); the inherited base observers
                        # carry a ~25 % inflated feed-forward range -> 7.2 vs 6.6 on device at 8 bit
                        # 2026-10-04: reset variants also at 250 / 500 sub-epochs (25 / 50 passes), poster levels only
                        # for observer_reset in ([False, True] if num_finetune_epochs == 100 else [False]):
                        # for observer_reset in {100: [False, True], 250: [False, True], 500: [True]}[num_finetune_epochs]:
                        # for observer_reset in ([False, True] if STALE_OBSERVER_RUNS else [True]):
                        for observer_reset in [False, True]:  # 2026-10-05: non-reset rows are filtered below
                          # for subfolder, pruning_cfg, pruning_name, quant_method in variants:
                          for subfolder, pruning_cfg, pruning_name, quant_method, *extra in variants:
                            noise_cfg = extra[0] if extra else None  # 5th element: weight noise (2026-10-20)
                            if noise_cfg is not None and not (
                                observer_reset and weight_bit == 8 and (num_finetune_epochs, pruning_name) in NOISE_ROWS
                            ):
                                continue
                            if subfolder == "structured_small" and not (observer_reset and num_finetune_epochs == 100):
                                continue
                            # rows wired 2026-11-18: no recognition has run -> no-stepstats RASR configs
                            new_1118 = subfolder == "structured_small" or (
                                noise_cfg is not None and pruning_name.startswith("tiles"))
                            per_channel = quant_method != "per_tensor_symmetric"
                            # if observer_reset and quant_method != "per_tensor_symmetric":
                            #     continue  # per-channel already resets its observers in the module
                            if not observer_reset and not STALE_OBSERVER_RUNS and (not per_channel or num_finetune_epochs > 250):
                                continue  # kept: finished per-channel rows; module resets only their linear weight observers
                            if observer_reset and per_channel and num_finetune_epochs != 250:
                                continue  # per-channel with the _newobs preload excludes: 25 passes only (2026-10-05)
                            if observer_reset and num_finetune_epochs > 100 and pruning_name.startswith("pctile0.1_"):
                                continue  # 10 % unstructured is not on the poster
                            # no recognition of the reset rows at 250 / 500 sub-epochs has run yet -> no stepwise stats
                            # no_stepstats = observer_reset and num_finetune_epochs > 100
                            no_stepstats = (observer_reset and num_finetune_epochs > 100) or new_1118
                            model_config_kwargs = _make_v15_model_config_kwargs(
                                frontend_config_dim, dim, activation_bit, prior_train_dac_settings
                            )
                            model_config_kwargs["weight_quant_method"] = quant_method
                            model_config_kwargs["weight_noise"] = noise_cfg  # None for every row before 2026-10-20
                            model_config = MemristorModelTrainConfigV16(
                                **model_config_kwargs,
                                weight_bit_prec=weight_bit,
                                pos_enc_converter_hardware_settings=prior_train_dac_settings,
                                weight_dropout=0.0,
                                weight_pruning=pruning_cfg,
                            )
                            train_config_finetune = {
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": (
                                    list(np.linspace(7e-6, 1e-4, num_finetune_epochs // 2))
                                    + list(np.linspace(1e-4, 1e-7, num_finetune_epochs // 2))
                                ),
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": 0,
                                "torch_amp_options": {"dtype": "bfloat16"},
                                "preload_from_files": {
                                    "model": {
                                        "filename": finetune_models[base_checkpoint_name],
                                        "init_for_train": True,
                                        "ignore_missing": False,
                                        **({"ignore_params_prefixes": get_observer_excludes()} if observer_reset else {}),
                                    }
                                },
                            }
                            train_args = {
                                "config": train_config_finetune,
                                "network_module": network_module_mem_v16,
                                "net_args": {"model_config_dict": asdict(model_config)},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            # training_name = (  # (before 2026-09-26: only the inherited-observer runs)
                            #     prefix_name + f"/long/{subfolder}/" + network_module_mem_v16
                            #     + f"_ft{num_finetune_epochs}eps_from{base_epochs // 10}eps"
                            #     f"_{pruning_name}_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                            # )
                            training_name = (
                                prefix_name + f"/{'long_newobs' if observer_reset else 'long'}/{subfolder}/" + network_module_mem_v16
                                + f"_ft{num_finetune_epochs}eps_from{base_epochs // 10}eps"
                                + ("_newobs" if observer_reset else "")
                                # + f"_{pruning_name}_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                                + f"_{pruning_name}" + (f"_gauss{noise_cfg.dev}" if noise_cfg is not None else "")
                                + f"_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                            )
                            train_job = training(
                                training_name, train_data_bpe128, train_args,
                                num_epochs=num_finetune_epochs, **default_returnn,
                            )
                            if pruning_cfg is not None:
                                _register_pruning_stats(training_name, train_job, num_finetune_epochs, pruning_cfg)

                            if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                                train_job.rqmt['cpu'] = 8
                                train_job.hold()
                                train_job.move_to_hpc = True
                                if num_finetune_epochs <= 100:
                                    train_job.rqmt['time'] = 12   # ~9 h on an H100
                                else:
                                    # ~22 h (250) / ~45 h (500): submit as a chain of 12 h segments on c25g (24 h cap),
                                    # RETURNN resumes from the last checkpoint at each boundary
                                    # train_job.rqmt['time'] = 30
                                    train_job.rqmt['time'] = 30 if num_finetune_epochs <= 250 else 60
                                    train_job.use_new_partition = True
                                continue  # 2026-10-12: no eval jobs until the training is pulled (waiting job dirs cost an NFS lookup per scan)

                            # noise rows: every eval on the noise-free config (apply() has no eval guard), as noise.py's prior_config
                            eval_model_config, eval_train_args = model_config, train_args
                            if noise_cfg is not None:
                                eval_model_config = copy.deepcopy(model_config)
                                eval_model_config.weight_noise = None
                                eval_train_args = copy.deepcopy(train_args)
                                eval_train_args["net_args"] = {"model_config_dict": asdict(eval_model_config)}
                            _ = run_non_memristor_eval(
                                training_name=training_name,
                                train_job=train_job,
                                # train_args=train_args,
                                train_args=eval_train_args,
                                train_data=train_data_bpe128,
                                # rasr_config=as_training_rasr_config,
                                rasr_config=as_training_rasr_config_nostats if no_stepstats else as_training_rasr_config,
                                greedy_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                rasr_prior_scales=rasr_prior_scales,
                                rasr_lm_scales=rasr_lm_scales,
                                report_dict=memristor_report,
                            )
                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_finetune,
                                # model_config=model_config,
                                model_config=eval_model_config,
                                recog_name_prefix=training_name,
                                # rasr_config=rasr_config_memristor,
                                # rasr_config=rasr_config_memristor_nostats if no_stepstats else rasr_config_memristor,
                                # 2026-10-05: all rows on the multi-scale search (no-stepstats config); a finished energy
                                # forward keeps its old decoder config via energy_rasr_config, so it does not rehash
                                rasr_config=rasr_config_memristor_nostats,
                                energy_rasr_config=None if no_stepstats else rasr_config_memristor,
                                greedy_config=None,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                # prior_scales=[0.5], lm_scales=[0.8],
                                # 2026-10-05: rows without any recognition yet search the scale grid in one job per cycle
                                # **(multi_scale_search_kwargs() if no_stepstats else {"prior_scales": [0.5], "lm_scales": [0.8]}),
                                **multi_scale_search_kwargs(),
                                # batch_size=3500000 if weight_bit not in [8] else 2500000,
                                # batch_size=3500000 if (no_stepstats or weight_bit not in [8]) else 2500000,  # multi rows: flat 3.5M
                                batch_size=3500000,  # multi rows: flat 3.5M
                                # energy forward with 88 batches at both widths (pos-enc projection runs once per batch)
                                energy_batch_size=3500000,
                                max_runs=5,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v16,
                                recog_network_module=network_module_mem_v16,
                                fast_inference=True,
                                **_v16_energy_kwargs(),
                            )
                            # per-tile range diagnostic: same checkpoint, uniform 8-bit tile ranges, no energy forward
                            if (observer_reset and num_finetune_epochs == 500 and weight_bit == 8 and noise_cfg is None
                                    and pruning_name in TILERANGE_DIAG_ROWS):
                                model_config_tile = MemristorModelTrainConfigV17SubMatrix(
                                    **model_config_kwargs,
                                    weight_bit_prec=[_uniform_tile_layout(8, dim)] * 12,
                                    pos_enc_converter_hardware_settings=prior_train_dac_settings,
                                    weight_dropout=0.0,
                                    weight_pruning=pruning_cfg,
                                    tile_observers_from_weights=True,
                                )
                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_finetune,
                                    model_config=model_config_tile,
                                    recog_name_prefix=training_name + "_tilerange8",
                                    rasr_config=rasr_config_memristor_nostats,
                                    greedy_config=None,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    **multi_scale_search_kwargs(),
                                    batch_size=3500000,
                                    max_runs=5,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v17_submatrix,
                                    recog_network_module=network_module_mem_v17_submatrix,
                                    fast_inference=True,
                                )
                            # 2026-11-18: do not read empty crossbars (claude/skip_empty_readout.py); recognition only,
                            # w8 / 10 passes: tiles rows x {tiles, bitlines}, 40 % + arrays, unpruned x {arrays, bitlines}
                            skip_granularities = []
                            # if observer_reset and num_finetune_epochs == 100 and weight_bit == 8 and noise_cfg is None:
                            #     if subfolder == "structured":
                            #         skip_granularities = ["tiles", "bitlines"] + (["arrays"] if pruning_name.startswith("tiles0.4_") else [])
                            #     elif pruning_name == "per_tensor":
                            #         skip_granularities = ["arrays", "bitlines"]
                            # 2026-11-26 (user via energy-paper): full grid for paper table 1, w8 + w4, all three granularities
                            if observer_reset and num_finetune_epochs == 100 and weight_bit in (8, 4) and noise_cfg is None:
                                if subfolder == "structured":
                                    skip_granularities = ["tiles", "bitlines", "arrays"]
                                # elif pruning_name == "per_tensor":
                                # 2026-11-26 (user): + all unstructured (pctile) rows, no empty tiles there
                                elif pruning_name == "per_tensor" or subfolder == "unstructured":
                                    skip_granularities = ["arrays", "bitlines"]
                            for granularity in skip_granularities:
                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_finetune,
                                    model_config=model_config,
                                    recog_name_prefix=training_name + f"_skip{granularity}",
                                    rasr_config=rasr_config_memristor_nostats,
                                    greedy_config=None,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    **multi_scale_search_kwargs(),
                                    batch_size=3500000,
                                    max_runs=5,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v16,
                                    recog_network_module=f"ctc.qat_0711.claude.memristor_v16_skip_{granularity}",
                                    fast_inference=True,
                                )

    # 2026-10-24 (user go via energy-orch): prune-without-finetune ("noft") rows of the plain v10 100-pass bases and the
    # tile-ranking criterion study: l2 (current Frobenius) / l1 (sum |w|) / inw (sum |w_ij| E|x_j|). Recognition only:
    # the v16 module recomputes the tile mask from the base weights at load; base per-tensor observers, no reset.
    # E|x_j| per LinearQuant input column comes from one calibration forward per base over a train-other-500 slice
    # (never dev-other), claude/input_stats_forward.py; keys = module names (test: claude/test_tile_criterion.py)
    from i6_core.returnn.forward import ReturnnForwardJobV2
    from i6_core.returnn.config import ReturnnConfig
    from i6_experiments.common.datasets.librispeech import get_ogg_zip_dict, get_bliss_corpus_dict
    from i6_experiments.users.hilmes.tools.corpus_slice import SampleCorpusSegmentsJob
    from ...serializer import serialize_forward

    calib_hours = 0.7  # ~200 utterances
    calib_set = f"train-other-500-slice{calib_hours}h"
    calib_slice_job = SampleCorpusSegmentsJob(
        ogg_zip=get_ogg_zip_dict("corpora", returnn_root=MINI_RETURNN_ROOT, returnn_python_exe=RETURNN_EXE)["train-other-960"],
        hours=calib_hours,
        seed=0,
        restrict_bliss=get_bliss_corpus_dict()["train-other-500"],
    )
    calib_slice_job.add_alias(prefix_name + "/noft/data/" + calib_set)
    calib_dataset = build_test_dataset(
        dataset_key="train-other-960", settings=train_settings, segment_file=calib_slice_job.out_segments
    )[0]
    network_module_input_stats = "ctc.qat_0711.claude.input_stats_forward"

    def _input_stats_job(name, checkpoint, train_args):
        """digital forward of the base over the calibration slice -> input_stats.json (mean |x_j| per input column)"""
        serializer = serialize_forward(
            network_module=train_args["network_module"],
            net_args=train_args["net_args"],
            forward_module=network_module_input_stats,
            forward_step_name="forward",
            import_memristor=True,
        )
        returnn_config = ReturnnConfig(
            config={"batch_size": 300 * 16000, "max_seqs": 60, "forward": calib_dataset.as_returnn_opts()},
            post_config={"backend": "torch", "num_workers_per_gpu": 2},
            python_epilog=[serializer],
        )
        job = ReturnnForwardJobV2(
            model_checkpoint=checkpoint,
            returnn_config=returnn_config,
            log_verbosity=5,
            mem_rqmt=16,
            time_rqmt=2,
            device="gpu",
            cpu_rqmt=4,
            returnn_python_exe=RETURNN_EXE,
            returnn_root=MINI_RETURNN_ROOT,
            output_files=["input_stats.json"],
        )
        job.rqmt["gpu_mem"] = 11
        job.add_alias(name + "/input_stats")
        tk.register_output(name + "/input_stats.json", job.out_files["input_stats.json"])
        return job.out_files["input_stats.json"]

    noft_train_config = {  # prior-forward config of the recognition-only rows: no optimizer / LR / preload
        "batch_size": 360 * 16000,
        "max_seq_length": {"audio_features": 35 * 16000},
        "seed": 0,
        "torch_amp_options": {"dtype": "bfloat16"},
    }
    for weight_bit in [8, 4]:
        for activation_bit in [8]:
            for base_epochs in [1000]:
                for dim in [512]:
                    frontend_config_dim = _make_frontend_config(dim)
                    prior_train_dac_settings = DacAdcHardwareSettings(
                        input_bits=0,
                        output_precision_bits=0,
                        output_range_bits=0,
                        hardware_input_vmax=0.6,
                        hardware_output_current_scaling=8020.0,
                    )
                    base_checkpoint_name = (
                        baseline_prefix_name + "/" + network_module_mem_v10
                        + f"_{base_epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                    )
                    base_checkpoint = finetune_models[base_checkpoint_name]
                    base_train_job = base_checkpoint.path.creator  # the v10 training itself, checkpoint = its last epoch
                    model_config_kwargs = _make_v15_model_config_kwargs(
                        frontend_config_dim, dim, activation_bit, prior_train_dac_settings
                    )

                    def _noft_model_config(pruning_cfg):
                        return MemristorModelTrainConfigV16(
                            **model_config_kwargs,
                            weight_bit_prec=weight_bit,
                            pos_enc_converter_hardware_settings=prior_train_dac_settings,
                            weight_dropout=0.0,
                            weight_pruning=pruning_cfg,
                        )

                    def _noft_train_args(model_config):
                        return {
                            "config": noft_train_config,
                            "network_module": network_module_mem_v16,
                            "net_args": {"model_config_dict": asdict(model_config)},
                            "debug": False,
                            "post_config": {"num_workers_per_gpu": 8},
                            "use_speed_perturbation": True,
                        }

                    row_suffix = f"_{base_epochs // 10}eps_noft_{{}}_{dim}dim_w{weight_bit}_a{activation_bit}_seed_0"
                    input_stats = _input_stats_job(
                        prefix_name + "/noft/calib/" + network_module_mem_v16 + row_suffix.format("base"),
                        base_checkpoint,
                        _noft_train_args(_noft_model_config(None)),
                    )
                    for tile_fraction in [0.2, 0.4]:
                        for criterion in ["l2", "l1", "inw"]:
                            pruning_cfg = TilePruningConfigV3(
                                start_epoch=1,
                                tile_fraction=tile_fraction,
                                prune_before_quant=True,
                                criterion=criterion,
                                input_stats_path=input_stats if criterion == "inw" else None,
                            )
                            model_config = _noft_model_config(pruning_cfg)
                            train_args = _noft_train_args(model_config)
                            training_name = (
                                prefix_name + f"/noft/{criterion}/" + network_module_mem_v16
                                + row_suffix.format(f"tiles{tile_fraction}_{criterion}")
                            )
                            # the stats job ranks tiles by L2; the pruned fraction is the same for every criterion
                            _register_pruning_stats(training_name, base_train_job, base_epochs, pruning_cfg)
                            _ = run_non_memristor_eval(
                                training_name=training_name,
                                train_job=base_train_job,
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
                                train_job=base_train_job,
                                train_data=train_data_bpe128,
                                train_config=noft_train_config,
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
                                prior_network_module=network_module_mem_v16,
                                recog_network_module=network_module_mem_v16,
                                fast_inference=True,
                                **_v16_energy_kwargs(),
                            )

    tk.register_report(
        "reports/lbs/v2/memristor_bpe_pruning",
        partial(build_qat_report_v2, memristor_report, pruning_stats, energy_info=energy_stats),
        required=memristor_report,
        update_frequency=400,
    )

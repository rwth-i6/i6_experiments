# bit-level / per-tile precision chain (session energy-bitlevel)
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
    get_observer_excludes_v2,
    multi_scale_search_kwargs,
    run_memristor_cycle_eval,
    run_non_memristor_eval,
)


def bpe_ls960_1225_memristor_mixed_prec():
    # finetune_models, pretrain_report = bpe_ls960_1225_memristor()
    finetune_models, pretrain_report = bpe_ls960_1225_memristor(chains_only=True)  # 2026-10-12: slim base, see memristor.py

    prefix_name = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor/mixed_prec"

    # digital -> device gap decomposition (2026-09-17), recognition only on the fast path:
    #   nonoise        readout noise (Johnson + shot) off, programming noise on, 5 cycles
    #   ideal          ideal programming, readout noise on, 3 runs
    #   ideal_nonoise  both off -> only DAC/ADC quantization left, deterministic
    # Names get their own subfolder so the report keys stay apart from the plain evals.
    def _gap_decomposition_evals(train_job, train_config, model_config, training_name, network_module, batch_size):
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
                prior_network_module=network_module,
                recog_network_module=network_module,
                fast_inference=True,
                noise_free_inference=nonoise,
            )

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
    )
    from torch_memristor.memristor_modules import DacAdcHardwareSettings

    network_module_mem_v10 = "ctc.qat_0711.memristor_v10"
    network_module_mem_v14 = "ctc.qat_0711.memristor_v14"
    baseline_network_module = "ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1"

    # seed report with float32 baseline (1000 epoch, 512dim)
    baseline_prefix = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
    fp32_baseline_name = (
        baseline_prefix + "/" + baseline_network_module
        + ".baseline_512dim_sub4_48gbgpu_100eps_radam_bs360_sp"
    )
    memristor_report = {
        k: pretrain_report[k]
        for k in [fp32_baseline_name, fp32_baseline_name + "_greedy"]
        if k in pretrain_report
    }

    # device usage (crossbars / individual resistances) of the QAT baseline, shown as an
    # extra report column; keyed like memristor_report so the report can match the rows
    device_stats = {}
    # fast-path energy summaries per energy eval, own table in the report
    energy_stats = {}

    # 2026-10-05: decoder without per-frame search stats (small rasr logs) for all NEW recognitions;
    # finished / running ones keep as_training_rasr_config / rasr_config_memristor (the flag is hashed)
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

    def _device_stats_spec(layer_cfg):
        """Convert one layer's weight_bit_prec cfg (v14 module-type scalars or v16
        per-matrix sub-specs) into the {regex: spec} format of the device stats job."""
        ff, mhsa, conv = layer_cfg["ff"], layer_cfg["mhsa"], layer_cfg["conv"]
        if isinstance(ff, dict):  # v16 per-matrix (sub-matrix precision) specs
            return {
                r"linear_ff\.weight$": ff["lin_1"],
                r"linear_out\.weight$": ff["lin_2"],
                r"qkv_proj\.weight$": mhsa["W_i"],
                r"out_proj\.weight$": mhsa["W_o"],
                r"linear_pos\.weight$": mhsa["learn_emb"],
                r"pointwise_conv1\.weight$": conv["pconv_1"],
                r"pointwise_conv2\.weight$": conv["pconv_2"],
                r"depthwise_conv\.weight$": conv["dconv"],
            }
        return {
            r"linear_ff\.weight$|linear_out\.weight$": ff,
            r"qkv_proj\.weight$|out_proj\.weight$|linear_pos\.weight$": mhsa,
            r"pointwise_conv1\.weight$|pointwise_conv2\.weight$|depthwise_conv\.weight$": conv,
        }

    def _device_stats_spec_per_layer(layer_cfgs):
        """layer-anchored patterns for per-layer differing v16 specs (learned layouts, 2026-11-09); state-dict names
        conformer.module_list.<L>.module_list.<k>.*, k = 0 ff1, 1 mhsa, 2 conv, 3 ff2 (v17 block order)"""
        spec = {}
        for layer_idx, cfg in enumerate(layer_cfgs):
            ff1 = cfg["ff1"] if "ff1" in cfg else cfg["ff"]
            ff2 = cfg["ff2"] if "ff2" in cfg else cfg["ff"]
            mhsa, conv = cfg["mhsa"], cfg["conv"]
            assert all(isinstance(x, dict) for x in (ff1, ff2, mhsa, conv)), f"per-layer stats need v16 per-matrix specs (layer {layer_idx})"
            p = rf"conformer\.module_list\.{layer_idx}\.module_list\."
            spec.update({
                p + r"0\.linear_ff\.weight$": ff1["lin_1"],
                p + r"0\.linear_out\.weight$": ff1["lin_2"],
                p + r"1\.mhsa\.qkv_proj\.weight$": mhsa["W_i"],
                p + r"1\.mhsa\.out_proj\.weight$": mhsa["W_o"],
                p + r"1\.mhsa\.linear_pos\.weight$": mhsa["learn_emb"],
                p + r"2\.pointwise_conv1\.weight$": conv["pconv_1"],
                p + r"2\.pointwise_conv2\.weight$": conv["pconv_2"],
                p + r"2\.depthwise_conv\.weight$": conv["dconv"],
                p + r"3\.linear_ff\.weight$": ff2["lin_1"],
                p + r"3\.linear_out\.weight$": ff2["lin_2"],
            })
        return spec

    def _register_device_stats(exp_key, checkpoint=None, layer_cfgs=None):
        """checkpoint defaults to the pretrained model of exp_key; layer_cfgs is the
        per-layer weight_bit_prec list of the model config (uniform 8 bit if None)."""
        if exp_key in device_stats:
            return
        if checkpoint is None:
            if exp_key not in finetune_models:
                return
            checkpoint = finetune_models[exp_key]
        if layer_cfgs is None:
            weight_bit_prec = 8
        else:
            # the job addresses matrices by name across all layers, so the per-layer
            # cfgs must be identical (holds for all current sweeps)
            # assert all(cfg == layer_cfgs[0] for cfg in layer_cfgs), exp_key
            if all(cfg == layer_cfgs[0] for cfg in layer_cfgs):
                weight_bit_prec = _device_stats_spec(layer_cfgs[0])
            else:  # 2026-11-09: learned layouts differ per layer -> layer-anchored patterns (same job, new hash)
                weight_bit_prec = _device_stats_spec_per_layer(layer_cfgs)
        from i6_experiments.users.hilmes.tools.device_stats import CalculateMemristorDeviceStatsJob

        stats_job = CalculateMemristorDeviceStatsJob(
            checkpoint=checkpoint,
            weight_bit_prec=weight_bit_prec,
        )
        stats_job.add_alias(exp_key + "/device_stats")
        tk.register_output(exp_key + "/device_stats.txt", stats_job.out_report)
        device_stats[exp_key] = (stats_job.out_num_crossbars, stats_job.out_num_resistances)

    base_checkpoint_name = (
        baseline_prefix + "/" + network_module_mem_v10
        + f"_{1000 // 10}eps_{512}dim_w4_a{8}_seed_0"
    )
    # seed pretrain QAT baseline for this finetune configuration
    for key in [base_checkpoint_name, base_checkpoint_name + "_greedy"]:
        if key in pretrain_report:
            memristor_report[key] = pretrain_report[key]
    # 2026-10-20: native v10 w4 / w8 base device rows under the chain settings (energy-orch, memristor.py chainref/)
    for key in pretrain_report:
        if "/chainref/" in key:
            memristor_report[key] = pretrain_report[key]
    from .memristor import BASE_ENERGY_STATS
    energy_stats.update(BASE_ENERGY_STATS)

    for activation_bit in [8]:
        for base_epochs in [1000]:
            for num_finetune_epochs in [50, 100, 250, 500, 750, 1000]:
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
                        baseline_prefix + "/" + network_module_mem_v10
                        + f"_{base_epochs // 10}eps_{dim}dim_w8_a{activation_bit}_seed_0"
                    )
                    # seed pretrain QAT baseline for this finetune configuration
                    for key in [base_checkpoint_name, base_checkpoint_name + "_greedy"]:
                        if key in pretrain_report:
                            memristor_report[key] = pretrain_report[key]
                    _register_device_stats(base_checkpoint_name)
                    # 2026-10-05: uniform precision sweep (per tensor N/N/N), 25 passes only; 2 bit = ternary
                    uniform_sweep_bits = [7, 5, 3, 2]
                    uniform_sweep_names = [f"ff{bits}mhsa{bits}conv{bits}" for bits in uniform_sweep_bits]
                    # for mixed_prec_cfg, prec_name in [
                    # optional 3rd element "fullobs" = complete observer reset test (2026-10-05), 10 passes only
                    for mixed_prec_cfg, prec_name, *obs in [
                        ([{"ff": 4, "mhsa": 8, "conv": 4}] * 12, "ff4mhsa8conv4"),
                        ([{"ff": 4, "mhsa": 6, "conv": 4}] * 12, "ff4mhsa6conv4"),
                        ([{"ff": 6, "mhsa": 6, "conv": 6}] * 12, "ff6mhsa6conv6"),
                        ([{"ff": 8, "mhsa": 4, "conv": 4}] * 12, "ff8mhsa4conv4"),
                        ([{"ff": 8, "mhsa": 3, "conv": 3}] * 12, "ff8mhsa3conv3"),
                        ([{"ff": 8, "mhsa": 3, "conv": 2}] * 12, "ff8mhsa3conv2"),
                        ([{"ff": 4, "mhsa": 4, "conv": 8}] * 12, "ff4mhsa4conv8"),
                        ([{"ff": 4, "mhsa": 4, "conv": 4}] * 12, "ff4mhsa4conv4"),
                        ([{"ff": 8, "mhsa": 8, "conv": 8}] * 12, "ff8mhsa8conv8"),
                        *[
                            ([{"ff": bits, "mhsa": bits, "conv": bits}] * 12, f"ff{bits}mhsa{bits}conv{bits}")
                            for bits in uniform_sweep_bits
                        ],
                        ([{"ff": 8, "mhsa": 8, "conv": 8}] * 12, "ff8mhsa8conv8", "fullobs"),
                        ([{"ff": 4, "mhsa": 4, "conv": 4}] * 12, "ff4mhsa4conv4", "fullobs"),
                    ]:
                        # 2026-10-20: 4-bit history row, 4/4/4 newobs for 100 passes (same bits/passes as the native w4 base)
                        history_row = num_finetune_epochs == 1000 and prec_name == "ff4mhsa4conv4" and not obs
                        # if prec_name != "ff4mhsa8conv4" and num_finetune_epochs not in [50, 100, 250]:
                        if prec_name != "ff4mhsa8conv4" and num_finetune_epochs not in [50, 100, 250] and not history_row:
                            continue
                        if prec_name in uniform_sweep_names and num_finetune_epochs != 250:
                            continue
                        obs_tag = obs[0] if obs else "newobs"
                        if obs_tag == "fullobs" and num_finetune_epochs != 100:
                            continue
                        # fullobs: reset ALL base observers, not only the ff blocks
                        obs_excludes = get_observer_excludes_v2() if obs_tag == "fullobs" else get_observer_excludes()
                        # rows wired from 2026-10-05 on: RASR config without stepwise stats (new recognitions only)
                        # new_row = prec_name in uniform_sweep_names or obs_tag == "fullobs"
                        new_row = prec_name in uniform_sweep_names or obs_tag == "fullobs" or history_row
                        row_rasr_config = as_training_rasr_config_nostats if new_row else as_training_rasr_config
                        row_rasr_config_memristor = rasr_config_memristor_nostats if new_row else rasr_config_memristor

                        model_config = MemristorModelTrainConfigV14(
                            **_make_model_config_kwargs(
                                frontend_config_dim, dim, activation_bit, prior_train_dac_settings
                            ),
                            weight_bit_prec=mixed_prec_cfg,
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
                            "network_module": network_module_mem_v14,
                            "net_args": {"model_config_dict": asdict(model_config)},
                            "debug": False,
                            "post_config": {"num_workers_per_gpu": 8},
                            "use_speed_perturbation": True,
                        }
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
                                    # 'ignore_params_prefixes': get_observer_excludes(),
                                    'ignore_params_prefixes': obs_excludes,
                                }
                            },
                        }
                        train_args = {
                            "config": train_config_finetune,
                            "network_module": network_module_mem_v14,
                            "net_args": {"model_config_dict": asdict(model_config)},
                            "debug": False,
                            "post_config": {"num_workers_per_gpu": 8},
                            "use_speed_perturbation": True,
                        }
                        training_name = (
                            # prefix_name + "/" + network_module_mem_v14
                            prefix_name + ("/history/" if history_row else "/") + network_module_mem_v14
                            + f"_ft{num_finetune_epochs//10}eps_from{base_epochs // 10}eps"
                              # f"_mixedprec_newobs_{prec_name}_{dim}dim_a{activation_bit}_seed_0"
                              f"_mixedprec_{obs_tag}_{prec_name}_{dim}dim_a{activation_bit}_seed_0"
                        )
                        train_job = training(
                            training_name, train_data_bpe128, train_args,
                            num_epochs=num_finetune_epochs, **default_returnn,
                        )
                        _register_device_stats(
                            training_name, train_job.out_checkpoints[num_finetune_epochs], mixed_prec_cfg
                        )

                        if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                            train_job.rqmt['cpu'] = 8
                            train_job.hold()
                            train_job.move_to_hpc = True
                            train_job.rqmt['time'] = 24
                            if prec_name in uniform_sweep_names:
                                # v14 at 250 sub-epochs measured ~24 h: 12 h chain segments like the v17 rows
                                train_job.rqmt['time'] = 30
                                train_job.use_new_partition = True
                            if history_row:  # 1000 sub-epochs at ~10 h per 100: 12 h chain segments
                                train_job.rqmt['time'] = 110
                                train_job.use_new_partition = True
                            continue  # 2026-10-12: no eval jobs until the training is pulled (waiting job dirs cost an NFS lookup per scan)

                        _ = run_non_memristor_eval(
                            training_name=training_name,
                            train_job=train_job,
                            train_args=train_args,
                            train_data=train_data_bpe128,
                            # rasr_config=as_training_rasr_config,
                            rasr_config=row_rasr_config,
                            greedy_config=as_training_greedy_decoder_config,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            rasr_prior_scales=rasr_prior_scales,
                            rasr_lm_scales=rasr_lm_scales,
                            report_dict=memristor_report,
                        )

                        # fast_inference replaced the slow eval under the same name after
                        # being validated against it (36 rasr + 6 greedy pairs within
                        # cycle noise; same switch as in noise.py). The finished fast
                        # results (previously "_newsynap_fast_hpctest_" rows) carry over
                        # unchanged since the name is not hashed; the slow searches were
                        # removed from the graph and cancelled.
                        # energy (fast path, cycle 1, cached conversion) for the per-tensor rows
                        # of the poster's bit-level table at 10 and 25 passes (2026-09-21); the
                        # fast collector wraps the synaptogen arrays, so the v14 module needs no
                        # dedicated energy variant
                        energy_kwargs_v14 = {}
                        # 2026-12-02 (energy-paper via energy-orch): energy forward for the five 25-pass per-tensor
                        # layouts that had it only at 10 passes; new wiring -> decoder config without stepwise stats
                        late_energy_row = num_finetune_epochs == 250 and obs_tag == "newobs" and prec_name in (
                            "ff4mhsa8conv4", "ff4mhsa6conv4", "ff4mhsa4conv8", "ff8mhsa3conv3", "ff8mhsa3conv2"
                        )
                        # if num_finetune_epochs in (100, 250) and prec_name in (
                        #     "ff8mhsa8conv8", "ff6mhsa6conv6", "ff8mhsa4conv4", "ff4mhsa4conv4"
                        # ):
                        # 2026-09-26: the five remaining 10-pass per-tensor layouts join the poster table
                        if (num_finetune_epochs in (100, 250) and prec_name in (
                            "ff8mhsa8conv8", "ff6mhsa6conv6", "ff8mhsa4conv4", "ff4mhsa4conv4"
                        )) or (num_finetune_epochs == 100 and prec_name in (
                            "ff4mhsa8conv4", "ff4mhsa6conv4", "ff4mhsa4conv8", "ff8mhsa3conv3", "ff8mhsa3conv2"
                        # )):
                        # )) or (num_finetune_epochs == 250 and prec_name in uniform_sweep_names) or history_row:  # sweep 10-05, history 10-20
                        )) or (num_finetune_epochs == 250 and prec_name in uniform_sweep_names) or history_row or late_energy_row:
                            energy_kwargs_v14 = {
                                "energy_recog_network_module": network_module_mem_v14,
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
                        run_memristor_cycle_eval(
                            train_job=train_job,
                            train_data=train_data_bpe128,
                            train_config=train_config_finetune,
                            model_config=model_config,
                            recog_name_prefix=training_name,
                            # rasr_config=rasr_config_memristor,
                            # rasr_config=row_rasr_config_memristor,
                            # 2026-10-05: all rows on the multi-scale search (no-stepstats config); a finished energy
                            # forward keeps its old decoder config via energy_rasr_config, so it does not rehash
                            rasr_config=rasr_config_memristor_nostats,
                            # energy_rasr_config=row_rasr_config_memristor,
                            energy_rasr_config=rasr_config_memristor_nostats if late_energy_row else row_rasr_config_memristor,
                            greedy_config=greedy_decoder_memristor,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            # prior_scales=[0.5], lm_scales=[0.8],
                            # 2026-10-05: rows without any recognition yet search the scale grid in one job per cycle
                            # **(multi_scale_search_kwargs() if new_row else {"prior_scales": [0.5], "lm_scales": [0.8]}),
                            **multi_scale_search_kwargs(),
                            batch_size=3500000,
                            max_runs=5,
                            report_dict=memristor_report,
                            prior_network_module=network_module_mem_v14,
                            recog_network_module=network_module_mem_v14,
                            fast_inference=True,
                            **energy_kwargs_v14,
                        )
                        # if prec_name == "ff8mhsa8conv8" and num_finetune_epochs == 100:
                        if prec_name == "ff8mhsa8conv8" and num_finetune_epochs == 100 and obs_tag == "newobs":
                            _gap_decomposition_evals(
                                train_job, train_config_finetune, model_config, training_name,
                                network_module_mem_v14, batch_size=3500000,
                            )

    # sub-matrix mixed precision: different 128x128 memristor subarrays of one weight matrix
    # are quantized to different bit precisions (claude v16 network)
    # 2026-10-21: v17 cfg (same dataclass fields -> same asdict/hash) adds to_net_args() + the opt-in InitVar flags
    # from ...pytorch_networks.ctc.qat_0711.claude.memristor_v16_dynmic_prec_cfg import (
    from ...pytorch_networks.ctc.qat_0711.claude.memristor_v17_dynmic_prec_cfg import (
        QuantModelTrainConfigV16 as MemristorModelTrainConfigV16SubMatrix,
        GaussianWeightNoiseConfig as SubMatrixGaussianWeightNoiseConfig,  # per-bit noise (2026-09-27)
    )

    network_module_mem_v16_submatrix = "ctc.qat_0711.claude.memristor_v16_dynmic_prec"

    def _stretch_prec_pattern(pattern, out_features, tile_size=128):
        """Stretch a precision pattern (one entry per equally sized band of output tile rows of
        W [out, in]) to one precision per 128-row tile,
        e.g. [8, 6, 6, 4] for out_features=2048 (16 tiles) -> [8]*4 + [6]*8 + [4]*4."""
        num_tiles = out_features // tile_size
        assert num_tiles % len(pattern) == 0, (num_tiles, pattern)
        return [prec for prec in pattern for _ in range(num_tiles // len(pattern))]

    def _rotated_prec_grid(base_pattern, out_features, in_features, tile_size=128, shift=1):
        """Build a balanced ("rotated") 2D precision grid for W [out_features, in_features].

        ``base_pattern`` is stretched (same banding rule as _stretch_prec_pattern) to one
        precision per input (column) tile, giving the layout of output-row-tile 0. Each
        subsequent row tile r is that pattern cyclically rotated by ``r * shift`` positions, so
        every row is a permutation of the same multiset (equal row sums, i.e. equal total
        precision per output channel) and -- when num_row_tiles is a multiple of num_col_tiles --
        every column is balanced too. Unlike the row-band _stretch_prec_pattern, no output
        channel runs entirely at the lowest precision. Cost-neutral: same multiset of tile
        precisions as the row-band layout. Returns a 2D list[list[int]] usable as a
        SubMatrixPrecision 2D spec, e.g. [8, 6, 4] on a 3x3 grid -> [[8,6,4],[6,4,8],[4,8,6]]."""
        num_row_tiles = out_features // tile_size
        num_col_tiles = in_features // tile_size
        assert num_col_tiles > 1, (
            f"rotated layout needs >1 input tile column (got in_features={in_features}); "
            f"use a row-band spec instead"
        )
        base_col = _stretch_prec_pattern(base_pattern, in_features, tile_size)
        return [
            [base_col[(c + r * shift) % num_col_tiles] for c in range(num_col_tiles)]
            for r in range(num_row_tiles)
        ]

    for activation_bit in [8]:
        for base_epochs in [1000]:
            for num_finetune_epochs in [10, 50, 100]:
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
                        baseline_prefix + "/" + network_module_mem_v10
                        + f"_{base_epochs // 10}eps_{dim}dim_w8_a{activation_bit}_seed_0"
                    )
                    for key in [base_checkpoint_name, base_checkpoint_name + "_greedy"]:
                        if key in pretrain_report:
                            memristor_report[key] = pretrain_report[key]
                    _register_device_stats(base_checkpoint_name)

                    # example: row-tapered precision over the output tile rows of the large
                    # linears; in the qkv projection the query/key parts (attention logits,
                    # sensitive) stay at 8 bit while the value part runs at 4 bit
                    taper_pattern = [8, 6, 6, 4]
                    sub_prec_layer = {
                        "ff": {
                            "lin_1": _stretch_prec_pattern(taper_pattern, dim * 4),
                            "lin_2": _stretch_prec_pattern(taper_pattern, dim),
                        },
                        "mhsa": {
                            "W_i": _stretch_prec_pattern([8, 8, 4], 3 * dim),  # query/key/value bands
                            "W_o": _stretch_prec_pattern(taper_pattern, dim),
                            "learn_emb": 8,
                        },
                        "conv": {
                            "pconv_1": _stretch_prec_pattern(taper_pattern, 2 * dim),
                            "pconv_2": _stretch_prec_pattern(taper_pattern, dim),
                            "dconv": 8,
                        },
                    }
                    # balanced ("rotated") variant: same taper multiset, but distributed across
                    # the input tiles of each output-row tile and cyclically rotated down the
                    # rows, so every output channel gets a mix of precisions (Latin-square layout)
                    # instead of whole channels running at a single precision. qkv keeps its
                    # semantic row-band assignment (query/key 8 bit, value 4 bit).
                    # per-column balance is only approximate here: lin_2 is 4x16 (num_row_tiles
                    # not a multiple of num_col_tiles), so only 4 of the 16 rotations are sampled
                    # and its input tile columns range from all-8-bit to all-4-bit (col sums
                    # 32..16). The "rotb" variant below fixes this with shift=4 for lin_2.
                    sub_prec_layer_rot = {
                        "ff": {
                            "lin_1": _rotated_prec_grid(taper_pattern, dim * 4, dim),
                            "lin_2": _rotated_prec_grid(taper_pattern, dim, dim * 4),
                        },
                        "mhsa": {
                            "W_i": _stretch_prec_pattern([8, 8, 4], 3 * dim),  # keep semantic row-band
                            "W_o": _rotated_prec_grid(taper_pattern, dim, dim),
                            "learn_emb": 8,
                        },
                        "conv": {
                            "pconv_1": _rotated_prec_grid(taper_pattern, 2 * dim, dim),
                            "pconv_2": _rotated_prec_grid(taper_pattern, dim, dim),
                            "dconv": 8,
                        },
                    }
                    # fully balanced rotated variant: identical to sub_prec_layer_rot except that
                    # lin_2 rotates by one whole precision band per row tile (shift = band width
                    # = num_col_tiles // len(taper_pattern) = 4) instead of one tile, so the 4
                    # sampled rotations hit each band exactly once and every input tile column
                    # sums to the same total precision (all 24 instead of 32..16). Cost-neutral:
                    # same tile-precision multiset as the other two layouts.
                    sub_prec_layer_rot_bal = {
                        "ff": {
                            "lin_1": _rotated_prec_grid(taper_pattern, dim * 4, dim),
                            "lin_2": _rotated_prec_grid(taper_pattern, dim, dim * 4, shift=4),
                        },
                        "mhsa": {
                            "W_i": _stretch_prec_pattern([8, 8, 4], 3 * dim),  # keep semantic row-band
                            "W_o": _rotated_prec_grid(taper_pattern, dim, dim),
                            "learn_emb": 8,
                        },
                        "conv": {
                            "pconv_1": _rotated_prec_grid(taper_pattern, 2 * dim, dim),
                            "pconv_2": _rotated_prec_grid(taper_pattern, dim, dim),
                            "dconv": 8,
                        },
                    }
                    # ablation: every tensor at 6 bit like v14 ff6mhsa6conv6 (same device count),
                    # but through the v16 per-tile quantizers ([6] is a 1D spec -> per-tile
                    # observers/scales; a scalar would fall back to the legacy per-tensor
                    # quantizer). Isolates the per-tile-scale machinery from the taper layout.
                    # learn_emb and dconv stay scalar (per-tensor) as in the taper variants;
                    # conv weights do not support per-tile specs.
                    sub_prec_layer_uniform6 = {
                        "ff": {
                            "lin_1": _stretch_prec_pattern([6], dim * 4),
                            "lin_2": _stretch_prec_pattern([6], dim),
                        },
                        "mhsa": {
                            "W_i": _stretch_prec_pattern([6], 3 * dim),
                            "W_o": _stretch_prec_pattern([6], dim),
                            "learn_emb": 6,
                        },
                        "conv": {
                            "pconv_1": _stretch_prec_pattern([6], 2 * dim),
                            "pconv_2": _stretch_prec_pattern([6], dim),
                            "dconv": 6,
                        },
                    }
                    # prec_name scheme: "taper<pattern>" = output-row precision pattern of the
                    # large linears (taper8664 = [8, 6, 6, 4]), "qk8v4" = qkv projection with
                    # query/key at 8 bit and value at 4 bit, "rot" = balanced/rotated tile layout,
                    # "rotb" = rot with per-column balance recovered for lin_2 (shift=4),
                    # "uniform6" = all-6-bit per-tile ablation (device budget of ff6mhsa6conv6)
                    for sub_prec_cfg, prec_name in [
                        ([sub_prec_layer] * 12, "taper8664_qk8v4"),
                        ([sub_prec_layer_rot] * 12, "taper8664_rot_qk8v4"),
                        ([sub_prec_layer_rot_bal] * 12, "taper8664_rotb_qk8v4"),
                        ([sub_prec_layer_uniform6] * 12, "uniform6"),
                    ]:
                        v16_kwargs = _make_model_config_kwargs(
                            frontend_config_dim, dim, activation_bit, prior_train_dac_settings
                        )
                        # the claude v16 config replaces the v14 weight noise args
                        for noise_key in ["weight_noise_func", "weight_noise_values", "weight_noise_start_epoch"]:
                            v16_kwargs.pop(noise_key)
                        model_config = MemristorModelTrainConfigV16SubMatrix(
                            **v16_kwargs,
                            weight_bit_prec=sub_prec_cfg,
                            weight_noise=None,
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
                                    "ignore_params_prefixes": get_observer_excludes(),
                                    # The uniform base checkpoint has a single weight observer per
                                    # matrix (...weight_quantizer.observer.*), but the mixed-precision
                                    # model expects per-tile observers
                                    # (...weight_quantizer.quantizers.R.C.observer.*). Since
                                    # get_observer_excludes() drops the checkpoint observers, the
                                    # per-tile ones would be reported missing; allow that and let the
                                    # MinMax observers recalibrate from data during finetuning.
                                    "allowed_missing_suffix": [
                                        ".observer.min_val",
                                        ".observer.max_val",
                                        ".observer.eps",
                                    ],
                                }
                            },
                        }
                        train_args = {
                            "config": train_config_finetune,
                            "network_module": network_module_mem_v16_submatrix,
                            "net_args": {"model_config_dict": asdict(model_config)},
                            "debug": False,
                            "post_config": {"num_workers_per_gpu": 8},
                            "use_speed_perturbation": True,
                        }
                        training_name = (
                            prefix_name + "/" + network_module_mem_v16_submatrix
                            + f"_ft{num_finetune_epochs//10}eps_from{base_epochs // 10}eps"
                              f"_submatrix_{prec_name}_{dim}dim_a{activation_bit}_seed_0"
                        )
                        train_job = training(
                            training_name, train_data_bpe128, train_args,
                            num_epochs=num_finetune_epochs, **default_returnn,
                        )
                        _register_device_stats(
                            training_name, train_job.out_checkpoints[num_finetune_epochs], sub_prec_cfg
                        )

                        if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                            train_job.rqmt['cpu'] = 8
                            # train_job.rqmt['gpu_mem'] = 24
                            # train_job.has_priority = True
                            train_job.hold()
                            train_job.move_to_hpc = True
                            train_job.rqmt['time'] = 12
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
                        # energy for all finetune lengths (conversions all cached): cycle 1
                        # everywhere, plus cycle 5 on ft1eps as the cycle-invariance check
                        energy_kwargs = {
                            "energy_recog_network_module" : network_module_mem_v16_submatrix,
                            "energy_cycles" : [1, 5] if num_finetune_epochs == 10 else [1],
                            "energy_lm_scale" : 0.8,
                            "energy_prior_scale" : 0.5,
                            "energy_measure_args" : {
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
                        # fast_inference replaced the slow eval under the same name (see
                        # the v14 block above / noise.py); energy evals ride along
                        # unchanged and keep running locally.
                        run_memristor_cycle_eval(
                            train_job=train_job,
                            train_data=train_data_bpe128,
                            train_config=train_config_finetune,
                            model_config=model_config,
                            recog_name_prefix=training_name,
                            # rasr_config=rasr_config_memristor,
                            # 2026-10-05: all rows on the multi-scale search (no-stepstats config); a finished energy
                            # forward keeps its old decoder config via energy_rasr_config, so it does not rehash
                            rasr_config=rasr_config_memristor_nostats,
                            energy_rasr_config=rasr_config_memristor,
                            greedy_config=greedy_decoder_memristor,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            # prior_scales=[0.5], lm_scales=[0.8],
                            **multi_scale_search_kwargs(),
                            batch_size=3500000,
                            max_runs=5,
                            report_dict=memristor_report,
                            prior_network_module=network_module_mem_v16_submatrix,
                            recog_network_module=network_module_mem_v16_submatrix,
                            fast_inference=True,
                            **energy_kwargs,
                        )
                        # DAC input statistics for the per-tile 6 bit reference (cycle 1 only,
                        # cached conversion), keyed "<...>_energy_in"
                        if prec_name == "uniform6" and num_finetune_epochs == 100:
                            energy_kwargs_in = copy.deepcopy(energy_kwargs)
                            energy_kwargs_in["energy_cycles"] = [1]
                            energy_kwargs_in["energy_measure_args"]["input_stats"] = True
                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_finetune,
                                model_config=model_config,
                                recog_name_prefix=training_name,
                                # rasr_config=rasr_config_memristor,
                                # 2026-10-05: all rows on the multi-scale search (no-stepstats config); a finished energy
                                # forward keeps its old decoder config via energy_rasr_config, so it does not rehash
                                rasr_config=rasr_config_memristor_nostats,
                                energy_rasr_config=rasr_config_memristor,
                                greedy_config=greedy_decoder_memristor,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                # prior_scales=[0.5], lm_scales=[0.8],
                                **multi_scale_search_kwargs(),
                                batch_size=3500000,
                                max_runs=5,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v16_submatrix,
                                recog_network_module=network_module_mem_v16_submatrix,
                                fast_inference=True,
                                energy_name_suffix="_in",
                                **energy_kwargs_in,
                            )
                            _gap_decomposition_evals(
                                train_job, train_config_finetune, model_config, training_name,
                                network_module_mem_v16_submatrix, batch_size=3500000,
                            )

                        # v17 comparison run: identical setting to the v16 taper ft1eps run
                        # above (same base checkpoint, config and HPC hardware), only the
                        # network module changes to the vectorized/sync-free QAT
                        # implementation (bit-exact vs v16, see claude/test_v17_speed_equiv.py).
                        # Single run to compare training wall-clock and, as a sanity check,
                        # QAT + cycle WER; no energy evals.
                        if prec_name == "taper8664_qk8v4" and num_finetune_epochs == 10:
                            for network_module_mem_v17_submatrix in ["ctc.qat_0711.claude.memristor_v17_dynmic_prec"]:
                                train_args_v17 = copy.deepcopy(train_args)
                                train_args_v17["network_module"] = network_module_mem_v17_submatrix
                                training_name_v17 = (
                                    prefix_name + "/" + network_module_mem_v17_submatrix
                                    + f"_ft{num_finetune_epochs//10}eps_from{base_epochs // 10}eps"
                                      f"_submatrix_{prec_name}_{dim}dim_a{activation_bit}_seed_0"
                                )
                                train_job_v17 = training(
                                    training_name_v17, train_data_bpe128, train_args_v17,
                                    num_epochs=num_finetune_epochs, **default_returnn,
                                )
                                _register_device_stats(
                                    training_name_v17,
                                    train_job_v17.out_checkpoints[num_finetune_epochs],
                                    sub_prec_cfg,
                                )
                                if not os.path.exists(f"{train_job_v17._sis_path()}/finished.run.1"):
                                    train_job_v17.rqmt['cpu'] = 8
                                    train_job_v17.hold()
                                    train_job_v17.move_to_hpc = True
                                    train_job_v17.rqmt['time'] = 12
                                    continue  # 2026-10-12: no eval jobs until the training is pulled (waiting job dirs cost an NFS lookup per scan)
                                _ = run_non_memristor_eval(
                                    training_name=training_name_v17,
                                    train_job=train_job_v17,
                                    train_args=train_args_v17,
                                    train_data=train_data_bpe128,
                                    rasr_config=as_training_rasr_config,
                                    greedy_config=as_training_greedy_decoder_config,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    rasr_prior_scales=rasr_prior_scales,
                                    rasr_lm_scales=rasr_lm_scales,
                                    report_dict=memristor_report,
                                )
                                run_memristor_cycle_eval(
                                    train_job=train_job_v17,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_finetune,
                                    model_config=model_config,
                                    recog_name_prefix=training_name_v17,
                                    # rasr_config=rasr_config_memristor,
                                    # 2026-10-05: all rows on the multi-scale search (no-stepstats config); a finished energy
                                    # forward keeps its old decoder config via energy_rasr_config, so it does not rehash
                                    rasr_config=rasr_config_memristor_nostats,
                                    energy_rasr_config=rasr_config_memristor,
                                    greedy_config=greedy_decoder_memristor,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    # prior_scales=[0.5], lm_scales=[0.8],
                                    **multi_scale_search_kwargs(),
                                    batch_size=3500000,
                                    max_runs=5,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v17_submatrix,
                                    recog_network_module=network_module_mem_v17_submatrix,
                                    fast_inference=True,
                                )

    # aggressive bit-level pruning (per-tile precision at / below the uniform-4-bit budget) and
    # bit-level + unstructured pruning stacked; v17 module (bit-exact vs v16, 5.3x faster
    # training), ft10 from the 100-ep 8-bit model, fast-path eval + energy incl. DAC input stats.
    # pconv stays >= 4 bit (conv2 was the catastrophic per-tensor case), dconv/learn_emb scalar.
    from ...pytorch_networks.ctc.qat_0711.claude.memristor_v16_dynmic_prec_cfg import (
        PercentilePruningConfig as PercentilePruningConfigTile,
    )
    network_module_mem_v17_submatrix = "ctc.qat_0711.claude.memristor_v17_dynmic_prec"

    def _tile_layout(taper, qkv, pconv, scalar, rotated=False):
        """per-layer precision spec: taper = output-row bands of the large linears (or a rotated
        grid), qkv = [q, k, v] bands, pconv = bands of the pointwise convs, scalar = learn_emb/dconv"""
        if rotated:
            lin_1 = _rotated_prec_grid(taper, dim * 4, dim)
            lin_2 = _rotated_prec_grid(taper, dim, dim * 4, shift=4)
            w_o = _rotated_prec_grid(taper, dim, dim)
        else:
            lin_1 = _stretch_prec_pattern(taper, dim * 4)
            lin_2 = _stretch_prec_pattern(taper, dim)
            w_o = _stretch_prec_pattern(taper, dim)
        return {
            "ff": {"lin_1": lin_1, "lin_2": lin_2},
            "mhsa": {"W_i": _stretch_prec_pattern(qkv, 3 * dim), "W_o": w_o, "learn_emb": scalar},
            "conv": {
                "pconv_1": _stretch_prec_pattern(pconv, 2 * dim),
                "pconv_2": _stretch_prec_pattern(pconv, dim),
                "dconv": scalar,
            },
        }

    def _clip_factors(src_layout, tgt_layout):
        """{observer-name regex: factor} for ScaleWeightObserversJob: a tile going from b to b' bit gets its range
        scaled by (2^(b'-1)-1)/(2^(b-1)-1) = same step, top plane(s) dropped. Row-band specs, scalars unchanged."""
        factors = {}
        for block, key, module in [
            ("ff", "lin_1", "linear_ff"), ("ff", "lin_2", "linear_out"), ("mhsa", "W_i", "qkv_proj"),
            ("mhsa", "W_o", "out_proj"), ("conv", "pconv_1", "pointwise_conv1"), ("conv", "pconv_2", "pointwise_conv2"),
        ]:
            src, tgt = src_layout[block][key], tgt_layout[block][key]
            assert len(src) == len(tgt) and all(isinstance(bits, int) for bits in src + tgt), (key, src, tgt)
            rows_by_factor = {}
            for row, (src_bits, tgt_bits) in enumerate(zip(src, tgt)):
                assert tgt_bits <= src_bits, (key, src, tgt)
                if tgt_bits != src_bits:
                    factor = (2 ** (tgt_bits - 1) - 1) / (2 ** (src_bits - 1) - 1)
                    rows_by_factor.setdefault(factor, []).append(str(row))
            for factor, rows in rows_by_factor.items():
                factors[rf".*\.{module}\.weight_quantizer\.quantizers\.(?:{'|'.join(rows)})\.\d+"] = factor
        for block, key in [("mhsa", "learn_emb"), ("conv", "dconv")]:
            assert src_layout[block][key] == tgt_layout[block][key], (key, "per-tensor observers are not scaled")
        return factors

    class _ClipCheckpointJob:
        """duck type of the training for the eval helpers: only the final checkpoint replaced (as in device_scaling.py)"""

        def __init__(self, train_job, epoch, checkpoint):
            assert train_job.returnn_config.post_config["num_epochs"] == epoch, (train_job, epoch)
            self.returnn_config = train_job.returnn_config
            self.out_checkpoints = {epoch: checkpoint}

    for activation_bit in [8]:
        for base_epochs in [1000]:
            # for num_finetune_epochs in [100]:
            for num_finetune_epochs in [100, 250]:  # 250 sub-epochs = 25 passes added 2026-09-19 (comparable length study)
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
                        baseline_prefix + "/" + network_module_mem_v10
                        + f"_{base_epochs // 10}eps_{dim}dim_w8_a{activation_bit}_seed_0"
                    )
                    variants = [
                        # (alias subfolder, name, per-layer layout, pruning)
                        # per-tile uniform 8 bit (2026-09-21): same bits as per-tensor 8/8/8, only the
                        # range granularity differs -> the cleanest control for the "per-tile range" claim
                        ("long", "uniform8", _tile_layout([8], [8, 8, 8], [8], 8), None),
                        ("aggressive", "uniform4", _tile_layout([4], [4, 4, 4], [4], 4), None),
                        ("aggressive", "taper4442_qk4v4", _tile_layout([4, 4, 4, 2], [4, 4, 4], [4], 4), None),
                        ("aggressive", "taper6442_qk6v4", _tile_layout([6, 4, 4, 2], [6, 6, 4], [6, 4, 4, 4], 6), None),
                        ("aggressive", "taper4422_rotb_qk4v2", _tile_layout([4, 4, 2, 2], [4, 4, 2], [4], 4, rotated=True), None),
                        ("stacked", "uniform6_pctile0.2", _tile_layout([6], [6, 6, 6], [6], 6),
                         PercentilePruningConfigTile(start_epoch=1, percentile=0.2, prune_before_quant=True)),
                        ("stacked", "uniform6_pctile0.4", _tile_layout([6], [6, 6, 6], [6], 6),
                         PercentilePruningConfigTile(start_epoch=1, percentile=0.4, prune_before_quant=True)),
                    ]
                    if num_finetune_epochs == 100:
                        # 2026-09-26: unstructured pruning on top of per-tile 8 / 4 bit, the poster's table (2)
                        # levels at the same 10 passes as every other bit-level row
                        for stacked_bits in [8, 4]:
                            for stacked_pct in [0.1, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8]:
                                variants.append((
                                    "stacked_table2", f"uniform{stacked_bits}_pctile{stacked_pct}",
                                    _tile_layout([stacked_bits], [stacked_bits] * 3, [stacked_bits], stacked_bits),
                                    PercentilePruningConfigTile(start_epoch=1, percentile=stacked_pct, prune_before_quant=True),
                                ))
                        # 2026-10-05: complete observer reset test (get_observer_excludes_v2 instead of the
                        # ff-only list), per-tile 8 / 4 bit at 10 passes; alias subfolder fullobs_test/
                        for fullobs_bits in [8, 4]:
                            variants.append((
                                "fullobs_test", f"uniform{fullobs_bits}_fullobs",
                                _tile_layout([fullobs_bits], [fullobs_bits] * 3, [fullobs_bits], fullobs_bits), None,
                            ))
                    if num_finetune_epochs == 250:
                        # the two v16 poster rows again with the v17 module (bit-exact) at 25 passes;
                        # at 100 sub-epochs they exist as v16 runs (mixed_prec/..._v16_dynmic_prec_ft10eps_...).
                        # Layouts copied 1:1 from the v16 block (uniform6; taper8664_rot = the poster's
                        # "8·6·6·4" row: rotated grids incl. both pointwise convs, shift=1 for lin_2)
                        _taper = [8, 6, 6, 4]
                        _rot_layout = {
                            "ff": {
                                "lin_1": _rotated_prec_grid(_taper, dim * 4, dim),
                                "lin_2": _rotated_prec_grid(_taper, dim, dim * 4),
                            },
                            "mhsa": {
                                "W_i": _stretch_prec_pattern([8, 8, 4], 3 * dim),
                                "W_o": _rotated_prec_grid(_taper, dim, dim),
                                "learn_emb": 8,
                            },
                            "conv": {
                                "pconv_1": _rotated_prec_grid(_taper, 2 * dim, dim),
                                "pconv_2": _rotated_prec_grid(_taper, dim, dim),
                                "dconv": 8,
                            },
                        }
                        variants += [
                            ("long", "uniform6", _tile_layout([6], [6, 6, 6], [6], 6), None),
                            ("long", "taper8664_rot_qk8v4", _rot_layout, None),
                        ]
                        # 2026-09-27: Gaussian noise-aware finetune on top of per-tile ranges (noise study's
                        # best magnitudes at 25 passes: gauss 0.04 / 0.05); alias subfolder noise/
                        for noise_bits in [8, 4]:  # the noise paper's widths (w8 / w4 per-tensor)
                            for noise_dev in [0.05, 0.04]:
                                variants.append((
                                    "noise", f"uniform{noise_bits}_gauss{noise_dev}",
                                    _tile_layout([noise_bits], [noise_bits] * 3, [noise_bits], noise_bits), None,
                                    SubMatrixGaussianWeightNoiseConfig(dev=noise_dev, start_epoch=1),
                                ))
                        # 2026-10-05: uniform precision sweep (per tile), 25 passes only; alias subfolder
                        # uniform_sweep/. uniform8/6/4 exist in long/ and aggressive/. 2 bit = ternary.
                        for sweep_bits in [7, 5, 3, 2]:
                            variants.append((
                                "uniform_sweep", f"uniform{sweep_bits}",
                                _tile_layout([sweep_bits], [sweep_bits] * 3, [sweep_bits], sweep_bits), None,
                            ))
                        # 2026-10-20 (energy-paper): tapers without 2-bit tiles between uniform 4 and uniform 3;
                        # taper4442's scheme: q/k = top band, v = lowest band, pointwise convs + scalars = top band
                        for taper_bands, taper_name in [
                            ([4, 4, 3, 3], "taper4433_qk4v3"),
                            ([4, 3, 3, 3], "taper4333_qk4v3"),
                            ([5, 4, 4, 3], "taper5443_qk5v4"),
                        ]:
                            variants.append((
                                "taper_sweep", taper_name,
                                _tile_layout(taper_bands, [taper_bands[0], taper_bands[0], taper_bands[-1]],
                                             [taper_bands[0]], taper_bands[0]), None,
                            ))
                        # 2026-10-20 allocation study A (noise): gauss 0.05 vs stochastic rounding on a taper with and
                        # without 2-bit tiles, control uniform4 + SR (uniform4 + gauss exists in noise/)
                        _alloc_layouts = {
                            "taper4442_qk4v4": _tile_layout([4, 4, 4, 2], [4, 4, 4], [4], 4),
                            "taper5443_qk5v4": _tile_layout([5, 4, 4, 3], [5, 5, 4], [5], 5),
                            "uniform4": _tile_layout([4], [4, 4, 4], [4], 4),
                            "taper4433_qk4v3": _tile_layout([4, 4, 3, 3], [4, 4, 3], [4], 4),  # = taper_sweep row
                            "uniform3": _tile_layout([3], [3, 3, 3], [3], 3),  # = uniform_sweep row
                        }
                        for alloc_name, alloc_noise, alloc_cfg in [
                            ("taper4442_qk4v4_gauss0.05", SubMatrixGaussianWeightNoiseConfig(dev=0.05, start_epoch=1), {}),
                            ("taper4442_qk4v4_sr", None, {"stochastic_rounding": True}),
                            ("taper5443_qk5v4_gauss0.05", SubMatrixGaussianWeightNoiseConfig(dev=0.05, start_epoch=1), {}),
                            ("taper5443_qk5v4_sr", None, {"stochastic_rounding": True}),
                            ("uniform4_sr", None, {"stochastic_rounding": True}),
                        ]:
                            variants.append((
                                "alloc_study/noise", alloc_name, _alloc_layouts[alloc_name.rsplit("_", 1)[0]], None,
                                alloc_noise, alloc_cfg,
                            ))
                        # 2026-11-05: gauss 0.05 on the two cheap layouts without 2-bit tiles (plain rows: taper_sweep/, uniform_sweep/)
                        for alloc_name in ["taper4433_qk4v3_gauss0.05", "uniform3_gauss0.05"]:
                            variants.append((
                                "alloc_study/noise", alloc_name, _alloc_layouts[alloc_name.rsplit("_", 1)[0]], None,
                                SubMatrixGaussianWeightNoiseConfig(dev=0.05, start_epoch=1), {},
                            ))
                        # allocation study C: per-tile bits learned among [3, 4, 5] (soft mixture, hardened at sub-epoch
                        # 125, learned_spec.json); lambda = weight of the expected mean bits, decade from the CPU calibration
                        for learn_lambda in [10, 30, 100]:
                            variants.append((
                                "alloc_study/learnbits", f"learnbits345_lambda{learn_lambda}", _alloc_layouts["uniform4"], None,
                                None, {"learn_bits": {"candidates": [3, 4, 5], "lambda": learn_lambda, "harden_at_subepoch": 125}},
                            ))
                        # 2026-11-05 re-run: the 10/30/100 decade hardened to 3 bit on every tile -> weaker lambdas, plus the
                        # budget variant lambda * (mean bits - target)^2 (lambda 100 pins the mean, CTC redistributes the bits)
                        for learn_lambda in [0.3, 1, 3]:
                            variants.append((
                                "alloc_study/learnbits", f"learnbits345_lambda{learn_lambda}", _alloc_layouts["uniform4"], None,
                                None, {"learn_bits": {"candidates": [3, 4, 5], "lambda": learn_lambda, "harden_at_subepoch": 125}},
                            ))
                        for target_bits in [3.5, 3.75, 4.0]:
                            variants.append((
                                "alloc_study/learnbits", f"learnbits345_budget{target_bits}", _alloc_layouts["uniform4"], None,
                                None, {"learn_bits": {"candidates": [3, 4, 5], "lambda": 100, "harden_at_subepoch": 125,
                                                      "target_bits": target_bits}},
                            ))
                        # allocation study B: importance-sorted re-tiling of the inner units every 10 sub-epochs until 125
                        for perm_layout in ["taper5443_qk5v4", "taper4442_qk4v4", "uniform4"]:
                            variants.append((
                                "alloc_study/perm", f"{perm_layout}_perm10until125", _alloc_layouts[perm_layout], None,
                                None, {"perm_every_subepochs": 10, "perm_until_subepoch": 125},
                            ))
                    if num_finetune_epochs == 250:
                        # 2026-11-19 clip study: finetunes with the per-tile range clipped in training (tile_clip =
                        # {tile bits: factor}; 3/7 and 1/3 = next-higher precision without its top plane); alias clip_ft/
                        for clip_ft_name, clip_ft_layout, clip_ft_factors in [
                            ("uniform3_clip3of7", _tile_layout([3], [3, 3, 3], [3], 3), {3: 3 / 7}),
                            ("uniform2_clip1of3", _tile_layout([2], [2, 2, 2], [2], 3), {2: 1 / 3}),
                            ("taper4222_qk4v2_clip1of3", _tile_layout([4, 2, 2, 2], [4, 4, 2], [4], 4), {2: 1 / 3}),
                        ]:
                            variants.append((
                                "clip_ft", clip_ft_name, clip_ft_layout, None, None, {"tile_clip": clip_ft_factors},
                            ))
                        # 2026-12-01 (user): clipped 2 bit + gauss noise, 6 bit at the 8-bit step (top two planes
                        # dropped, 31/127), 4 bit at the 5-bit step (7/15)
                        for clip_ft_name, clip_ft_layout, clip_ft_factors, clip_ft_noise in [
                            ("uniform2_clip1of3_gauss0.05", _tile_layout([2], [2, 2, 2], [2], 3), {2: 1 / 3},
                             SubMatrixGaussianWeightNoiseConfig(dev=0.05, start_epoch=1)),
                            ("uniform6_clip31of127", _tile_layout([6], [6, 6, 6], [6], 6), {6: 31 / 127}, None),
                            ("uniform4_clip7of15", _tile_layout([4], [4, 4, 4], [4], 4), {4: 7 / 15}, None),
                        ]:
                            variants.append((
                                "clip_ft", clip_ft_name, clip_ft_layout, None, clip_ft_noise, {"tile_clip": clip_ft_factors},
                            ))
                    # 2026-11-18 clip test (recognition only, 25-pass rows): source row -> (name, eval layout, transform).
                    # transform=False = plain lower-bit eval of the same checkpoint (LSB drop, control); scalars stay
                    clip_rows = {}
                    if num_finetune_epochs == 250:
                        def _uniform_clip_layout(bits, scalar):
                            return _tile_layout([bits], [bits] * 3, [bits], scalar)
                        clip_rows = {
                            # ("aggressive", "uniform4"): [("clip_to3", _uniform_clip_layout(3, 4), True)],
                            # 2026-11-30 set-bit test (alias reround_test/): weights re-rounded to the code with the
                            # fewest set bits within tol steps (dict transform); lsbdrop_to3 = plain 3-bit eval control
                            ("aggressive", "uniform4"): [
                                ("clip_to3", _uniform_clip_layout(3, 4), True),
                                ("reround_tol0.75", _uniform_clip_layout(4, 4), {"bits": 4, "tolerance": 0.75}, "reround_test"),
                                ("reround_tol1.0", _uniform_clip_layout(4, 4), {"bits": 4, "tolerance": 1.0}, "reround_test"),
                                ("lsbdrop_to3", _uniform_clip_layout(3, 4), False, "reround_test"),
                            ],
                            ("noise", "uniform4_gauss0.05"): [("clip_to3", _uniform_clip_layout(3, 4), True)],
                            ("long", "uniform8"): [
                                ("clip_to7", _uniform_clip_layout(7, 8), True),
                                ("clip_to6", _uniform_clip_layout(6, 8), True),
                                ("lsbdrop_to7", _uniform_clip_layout(7, 8), False),
                            ],
                            ("uniform_sweep", "uniform3"): [("clip_to2", _uniform_clip_layout(2, 3), True)],
                            ("alloc_study/noise", "uniform3_gauss0.05"): [("clip_to2", _uniform_clip_layout(2, 3), True)],
                            ("taper_sweep", "taper4333_qk4v3"): [
                                ("clip_to_taper4222_qk4v2", _tile_layout([4, 2, 2, 2], [4, 4, 2], [4], 4), True),
                            ],
                        }
                    for subfolder, prec_name, sub_prec_layer, pruning_cfg, *extra in variants:
                        noise_cfg = extra[0] if extra else None  # optional 5th element: weight noise (2026-09-27)
                        extra_cfg = extra[1] if len(extra) > 1 else {}  # optional 6th: opt-in model-config kwargs (2026-10-20)
                        # rows wired from 2026-10-05 on: RASR config without stepwise stats (new recognitions only)
                        # new_row = subfolder in ("uniform_sweep", "fullobs_test")
                        # new_row = subfolder in ("uniform_sweep", "fullobs_test", "taper_sweep") or subfolder.startswith("alloc_study")
                        new_row = (subfolder in ("uniform_sweep", "fullobs_test", "taper_sweep", "clip_ft")
                                   or subfolder.startswith("alloc_study"))
                        row_rasr_config = as_training_rasr_config_nostats if new_row else as_training_rasr_config
                        row_rasr_config_memristor = rasr_config_memristor_nostats if new_row else rasr_config_memristor
                        # fullobs_test: reset ALL base observers, not only the ff blocks
                        obs_excludes = get_observer_excludes_v2() if subfolder == "fullobs_test" else get_observer_excludes()
                        sub_prec_cfg = [sub_prec_layer] * 12
                        v16_kwargs = _make_model_config_kwargs(
                            frontend_config_dim, dim, activation_bit, prior_train_dac_settings
                        )
                        for noise_key in ["weight_noise_func", "weight_noise_values", "weight_noise_start_epoch"]:
                            v16_kwargs.pop(noise_key)
                        model_config = MemristorModelTrainConfigV16SubMatrix(
                            **v16_kwargs,
                            weight_bit_prec=sub_prec_cfg,
                            # weight_noise=None,  # (before 2026-09-27)
                            weight_noise=noise_cfg,
                            pos_enc_converter_hardware_settings=prior_train_dac_settings,
                            weight_dropout=0.0,
                            weight_pruning=pruning_cfg,
                            **extra_cfg,
                        )
                        # 2026-10-20: evals (prior, digital sweep, energy) without the training weight noise; the noise
                        # config also fires in eval mode, so the gauss rows' digital numbers before this were noisy
                        eval_model_config = copy.deepcopy(model_config)
                        eval_model_config.weight_noise = None
                        # training-only opt-ins (allocation study) are off in the eval configs; learn_bits rows get
                        # their learned spec after the finished.run.1 gate below
                        eval_model_config.stochastic_rounding = False
                        eval_model_config.perm_every_subepochs = 0
                        eval_model_config.learn_bits = None
                        eval_model_config.tile_clip = None  # 2026-11-19: the clip acts in the training observers only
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
                                    # "ignore_params_prefixes": get_observer_excludes(),
                                    "ignore_params_prefixes": obs_excludes,
                                    # per-tile observers recalibrate from data (see the v16 block)
                                    "allowed_missing_suffix": [
                                        ".observer.min_val",
                                        ".observer.max_val",
                                        ".observer.eps",
                                    ],
                                }
                            },
                        }
                        train_args = {
                            "config": train_config_finetune,
                            "network_module": network_module_mem_v17_submatrix,
                            # "net_args": {"model_config_dict": asdict(model_config)},
                            "net_args": {"model_config_dict": model_config.to_net_args()},  # = asdict unless opt-in flags
                            "debug": False,
                            "post_config": {"num_workers_per_gpu": 8},
                            "use_speed_perturbation": True,
                        }
                        eval_train_args = copy.deepcopy(train_args)  # noise-free model config for the digital evals
                        eval_train_args["net_args"] = {"model_config_dict": eval_model_config.to_net_args()}
                        training_name = (
                            prefix_name + f"/{subfolder}/" + network_module_mem_v17_submatrix
                            + f"_ft{num_finetune_epochs//10}eps_from{base_epochs // 10}eps"
                              f"_submatrix_{prec_name}_{dim}dim_a{activation_bit}_seed_0"
                        )
                        train_job = training(
                            training_name, train_data_bpe128, train_args,
                            num_epochs=num_finetune_epochs, **default_returnn,
                        )
                        if extra_cfg.get("learn_bits") is None:  # learn_bits rows: registered with the learned spec below
                            _register_device_stats(
                                training_name, train_job.out_checkpoints[num_finetune_epochs], sub_prec_cfg
                            )
                        if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                            train_job.rqmt['cpu'] = 8
                            train_job.hold()
                            train_job.move_to_hpc = True
                            if num_finetune_epochs <= 100:
                                train_job.rqmt['time'] = 12
                            else:
                                # ~22 h (v17: ~9 h per 100 sub-epochs): 12 h chain segments on c25g
                                train_job.rqmt['time'] = 30
                                train_job.use_new_partition = True
                            continue  # 2026-10-12: no eval jobs until the training is pulled (waiting job dirs cost an NFS lookup per scan)

                        if extra_cfg.get("learn_bits") is not None:
                            # learned layout of the hardened checkpoint (written by harden_if_due into the job's work dir);
                            # evals, prior and conversion run with it as a plain per-tile spec
                            import json
                            with open(f"{train_job._sis_path()}/work/learned_spec.json") as spec_file:
                                learned_spec = json.load(spec_file)["weight_bit_prec"]
                            eval_model_config = MemristorModelTrainConfigV16SubMatrix(
                                **v16_kwargs, weight_bit_prec=learned_spec, weight_noise=None,
                                pos_enc_converter_hardware_settings=prior_train_dac_settings, weight_dropout=0.0,
                                weight_pruning=pruning_cfg,
                            )
                            eval_train_args["net_args"] = {"model_config_dict": eval_model_config.to_net_args()}
                            _register_device_stats(training_name, train_job.out_checkpoints[num_finetune_epochs], learned_spec)

                        _ = run_non_memristor_eval(
                            training_name=training_name,
                            train_job=train_job,
                            # train_args=train_args,
                            train_args=eval_train_args,  # 2026-10-20: digital sweep without weight noise (= train_args otherwise)
                            train_data=train_data_bpe128,
                            # rasr_config=as_training_rasr_config,
                            rasr_config=row_rasr_config,
                            greedy_config=as_training_greedy_decoder_config,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            rasr_prior_scales=rasr_prior_scales,
                            rasr_lm_scales=rasr_lm_scales,
                            report_dict=memristor_report,
                        )
                        # if noise_cfg is not None:
                        if noise_cfg is not None and subfolder != "clip_ft":  # 2026-12-01: no noisy digital eval for new rows
                            # the old noisy digital evals (same jobs) stay in the report as an explicit "_with_noise" row
                            _ = run_non_memristor_eval(
                                training_name=training_name + "_with_noise",
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data_bpe128,
                                rasr_config=row_rasr_config,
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
                            model_config=eval_model_config,  # 2026-10-20: prior / conversion without weight noise
                            recog_name_prefix=training_name,
                            # rasr_config=rasr_config_memristor,
                            # rasr_config=row_rasr_config_memristor,
                            # 2026-10-05: all rows on the multi-scale search (no-stepstats config); a finished energy
                            # forward keeps its old decoder config via energy_rasr_config, so it does not rehash
                            rasr_config=rasr_config_memristor_nostats,
                            energy_rasr_config=row_rasr_config_memristor,
                            greedy_config=greedy_decoder_memristor,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            # prior_scales=[0.5], lm_scales=[0.8],
                            # 2026-10-05: rows without any recognition yet search the scale grid in one job per cycle
                            # **(multi_scale_search_kwargs() if new_row else {"prior_scales": [0.5], "lm_scales": [0.8]}),
                            **multi_scale_search_kwargs(),
                            batch_size=3500000,
                            max_runs=5,
                            report_dict=memristor_report,
                            prior_network_module=network_module_mem_v17_submatrix,
                            recog_network_module=network_module_mem_v17_submatrix,
                            fast_inference=True,
                            energy_recog_network_module=network_module_mem_v17_submatrix,
                            energy_cycles=[1],
                            energy_lm_scale=0.8,
                            energy_prior_scale=0.5,
                            energy_measure_args={
                                "detail": "summary",
                                "raw_batches": 0,
                                "raw_layers": [],
                                "raw_max_rows": 0,
                                "raw_dtype": "float16",
                                "percell_map_layers": [],
                                "enabled": True,
                                "input_stats": True,
                            },
                            energy_report_dict=energy_stats,
                        )
                        # 2026-12-01 (user via energy-orch): physical readout arm of five 25-pass rows, recognition only
                        # (pin new_v6, otherwise as the legacy call above, no energy cycle); alias suffix _physical
                        if num_finetune_epochs == 250 and (subfolder, prec_name) in [
                            ("taper_sweep", "taper4333_qk4v3"), ("taper_sweep", "taper5443_qk5v4"),
                            ("long", "taper8664_rot_qk8v4"), ("clip_ft", "uniform3_clip3of7"), ("aggressive", "uniform4"),
                        ]:
                          # uniform4 also with legacy constants on new_v6 (pin control for the legacy/physical pair)
                          for v6_arm in ["physical"] + (["legacy"] if prec_name == "uniform4" else []):
                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_finetune,
                                model_config=eval_model_config,
                                # recog_name_prefix=training_name + "_physical",
                                recog_name_prefix=training_name + ("_physical" if v6_arm == "physical" else "_legacy_v6"),
                                rasr_config=rasr_config_memristor_nostats,
                                greedy_config=greedy_decoder_memristor,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                **multi_scale_search_kwargs(),
                                batch_size=3500000,
                                max_runs=5,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v17_submatrix,
                                recog_network_module=network_module_mem_v17_submatrix,
                                fast_inference=True,
                                # readout_noise="physical",
                                readout_noise=v6_arm,
                                synaptogen_pin="new_v6",
                            )
                        if prec_name == "uniform4":
                            _gap_decomposition_evals(
                                train_job, train_config_finetune, model_config, training_name,
                                network_module_mem_v17_submatrix, batch_size=3500000,
                            )
                        # 2026-11-18 clip test: the finished checkpoint with scaled per-tile observers, evaluated with the
                        # lower-bit layout (legacy readout, out-quants on, multi-scale, no-stepstats; alias clip_test/)
                        # for clip_name, clip_layout, clip_transform in clip_rows.get((subfolder, prec_name), []):
                        for clip_name, clip_layout, clip_transform, *clip_folder in clip_rows.get((subfolder, prec_name), []):
                            clip_folder = clip_folder[0] if clip_folder else "clip_test"  # optional 4th: alias subfolder
                            from i6_experiments.users.hilmes.tools.checkpoint_transforms import ScaleWeightObserversJob
                            assert pruning_cfg is None and not extra_cfg, (subfolder, prec_name)
                            clip_cfg = [clip_layout] * 12
                            clip_model_config = MemristorModelTrainConfigV16SubMatrix(
                                **v16_kwargs, weight_bit_prec=clip_cfg, weight_noise=None,
                                pos_enc_converter_hardware_settings=prior_train_dac_settings, weight_dropout=0.0,
                                weight_pruning=None,
                            )
                            clip_train_args = copy.deepcopy(eval_train_args)
                            clip_train_args["net_args"] = {"model_config_dict": clip_model_config.to_net_args()}
                            clip_training_name = (
                                # prefix_name + "/clip_test/" + network_module_mem_v17_submatrix
                                prefix_name + f"/{clip_folder}/" + network_module_mem_v17_submatrix
                                + f"_ft{num_finetune_epochs//10}eps_from{base_epochs // 10}eps"
                                  f"_submatrix_{prec_name}_{clip_name}_{dim}dim_a{activation_bit}_seed_0"
                            )
                            clip_job = train_job
                            if isinstance(clip_transform, dict):  # 2026-11-30 set-bit test: weights re-rounded, observers kept
                                from i6_experiments.users.hilmes.tools.checkpoint_transforms import ReroundMinSetBitsJob
                                assert clip_layout == sub_prec_layer, (prec_name, clip_name)
                                reround_job = ReroundMinSetBitsJob(
                                    train_job.out_checkpoints[num_finetune_epochs], clip_transform["bits"],
                                    clip_transform["tolerance"],
                                )
                                reround_job.add_alias(clip_training_name + "/reround")
                                clip_job = _ClipCheckpointJob(train_job, num_finetune_epochs, reround_job.out_checkpoint)
                            # if clip_transform:
                            elif clip_transform:
                                scale_job = ScaleWeightObserversJob(
                                    train_job.out_checkpoints[num_finetune_epochs], _clip_factors(sub_prec_layer, clip_layout)
                                )
                                scale_job.add_alias(clip_training_name + "/scale_observers")
                                clip_job = _ClipCheckpointJob(train_job, num_finetune_epochs, scale_job.out_checkpoint)
                            _register_device_stats(
                                clip_training_name, clip_job.out_checkpoints[num_finetune_epochs], clip_cfg
                            )
                            _ = run_non_memristor_eval(
                                training_name=clip_training_name,
                                train_job=clip_job,
                                train_args=clip_train_args,
                                train_data=train_data_bpe128,
                                rasr_config=as_training_rasr_config_nostats,
                                greedy_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                rasr_prior_scales=rasr_prior_scales,
                                rasr_lm_scales=rasr_lm_scales,
                                report_dict=memristor_report,
                            )
                            run_memristor_cycle_eval(
                                train_job=clip_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_finetune,
                                model_config=clip_model_config,
                                recog_name_prefix=clip_training_name,
                                rasr_config=rasr_config_memristor_nostats,
                                energy_rasr_config=rasr_config_memristor_nostats,
                                greedy_config=greedy_decoder_memristor,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                **multi_scale_search_kwargs(),
                                batch_size=3500000,
                                max_runs=5,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v17_submatrix,
                                recog_network_module=network_module_mem_v17_submatrix,
                                fast_inference=True,
                                energy_recog_network_module=network_module_mem_v17_submatrix,
                                energy_cycles=[1],
                                energy_lm_scale=0.8,
                                energy_prior_scale=0.5,
                                energy_measure_args={
                                    "detail": "summary",
                                    "raw_batches": 0,
                                    "raw_layers": [],
                                    "raw_max_rows": 0,
                                    "raw_dtype": "float16",
                                    "percell_map_layers": [],
                                    "enabled": True,
                                    "input_stats": True,
                                },
                                energy_report_dict=energy_stats,
                            )

    # 2026-10-04: the per-tile layouts of table (3) trained FROM SCRATCH (no 8-bit base checkpoint): same
    # 100-epoch recipe as the v10 per-tensor bases (one-cycle schedule, bf16, speed perturbation, seed 0),
    # v17 module, observers trained from the start. Question: are the taper layouts worse only because the
    # finetune starts from weights shaped by uniform 8-bit QAT? Alias subfolder scratch/.
    for activation_bit in [8]:
        # 2026-11-05: + 1250 sub-epochs = 125 passes (same data as 100-pass base + 25-pass finetune); one-cycle LR scales with epochs
        # for epochs in [1000]:
        for epochs in [1000, 1250]:
            for dim in [512]:
                frontend_config_dim = _make_frontend_config(dim)
                prior_train_dac_settings = DacAdcHardwareSettings(
                    input_bits=0,
                    output_precision_bits=0,
                    output_range_bits=0,
                    hardware_input_vmax=0.6,
                    hardware_output_current_scaling=8020.0,
                )
                scratch_variants = [
                    ("uniform8", _tile_layout([8], [8, 8, 8], [8], 8)),
                    ("uniform6", _tile_layout([6], [6, 6, 6], [6], 6)),
                    ("uniform4", _tile_layout([4], [4, 4, 4], [4], 4)),
                    ("taper8664_qk8v4", _tile_layout([8, 6, 6, 4], [8, 8, 4], [8, 6, 6, 4], 8)),  # = the v16 poster row
                    ("taper6442_qk6v4", _tile_layout([6, 4, 4, 2], [6, 6, 4], [6, 4, 4, 4], 6)),
                    ("taper4442_qk4v4", _tile_layout([4, 4, 4, 2], [4, 4, 4], [4], 4)),
                    ("taper4422_rotb_qk4v2", _tile_layout([4, 4, 2, 2], [4, 4, 2], [4], 4, rotated=True)),
                ]
                for prec_name, sub_prec_layer in scratch_variants:
                    sub_prec_cfg = [sub_prec_layer] * 12
                    v16_kwargs = _make_model_config_kwargs(
                        frontend_config_dim, dim, activation_bit, prior_train_dac_settings
                    )
                    for noise_key in ["weight_noise_func", "weight_noise_values", "weight_noise_start_epoch"]:
                        v16_kwargs.pop(noise_key)
                    model_config = MemristorModelTrainConfigV16SubMatrix(
                        **v16_kwargs,
                        weight_bit_prec=sub_prec_cfg,
                        weight_noise=None,
                        pos_enc_converter_hardware_settings=prior_train_dac_settings,
                        weight_dropout=0.0,
                        weight_pruning=None,
                    )
                    train_config_scratch = {  # = train_config_24gbgpu of the v10 bases (bpe_ls960_1225_memristor)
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
                        "config": train_config_scratch,
                        "network_module": network_module_mem_v17_submatrix,
                        "net_args": {"model_config_dict": asdict(model_config)},
                        "debug": False,
                        "post_config": {"num_workers_per_gpu": 8},
                        "use_speed_perturbation": True,
                    }
                    training_name = (
                        prefix_name + "/scratch/" + network_module_mem_v17_submatrix
                        + f"_{epochs // 10}eps_submatrix_{prec_name}_{dim}dim_a{activation_bit}_seed_0"
                    )
                    train_job = training(
                        training_name, train_data_bpe128, train_args, num_epochs=epochs, **default_returnn,
                    )
                    _register_device_stats(training_name, train_job.out_checkpoints[epochs], sub_prec_cfg)
                    if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                        train_job.rqmt['cpu'] = 8
                        train_job.hold()
                        train_job.move_to_hpc = True
                        # ~5.5 min per sub-epoch on an H100 (v17 per-tile) -> ~90 h (1000) / ~115 h (1250): 12 h chain segments on c25g
                        # train_job.rqmt['time'] = 200
                        # train_job.rqmt['time'] = 110
                        train_job.rqmt['time'] = 110 if epochs == 1000 else 140
                        train_job.use_new_partition = True
                        continue  # 2026-10-12: no eval jobs until the training is pulled (waiting job dirs cost an NFS lookup per scan)
                    _ = run_non_memristor_eval(
                        training_name=training_name,
                        train_job=train_job,
                        train_args=train_args,
                        train_data=train_data_bpe128,
                        # rasr_config=as_training_rasr_config,  # (before 2026-10-05, no eval had run yet)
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
                        train_config=train_config_scratch,
                        model_config=model_config,
                        recog_name_prefix=training_name,
                        # rasr_config=rasr_config_memristor,  # (before 2026-10-05, no eval had run yet)
                        rasr_config=rasr_config_memristor_nostats,
                        greedy_config=greedy_decoder_memristor,
                        dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                        # prior_scales=[0.5], lm_scales=[0.8],
                        # 2026-10-05: rows without any recognition yet search the scale grid in one job per cycle
                        **multi_scale_search_kwargs(),
                        batch_size=3500000,
                        max_runs=5,
                        report_dict=memristor_report,
                        prior_network_module=network_module_mem_v17_submatrix,
                        recog_network_module=network_module_mem_v17_submatrix,
                        fast_inference=True,
                        energy_recog_network_module=network_module_mem_v17_submatrix,
                        energy_cycles=[1],
                        energy_lm_scale=0.8,
                        energy_prior_scale=0.5,
                        energy_measure_args={
                            "detail": "summary",
                            "raw_batches": 0,
                            "raw_layers": [],
                            "raw_max_rows": 0,
                            "raw_dtype": "float16",
                            "percell_map_layers": [],
                            "enabled": True,
                            "input_stats": True,
                        },
                        energy_report_dict=energy_stats,
                    )

    tk.register_report(
        "reports/lbs/v2/memristor_bpe_mixed_prec",
        partial(build_qat_report_v2, memristor_report, device_info=device_stats, energy_info=energy_stats),
        required=memristor_report,
        update_frequency=400,
    )

from sisyphus import tk

import copy
from dataclasses import asdict
import numpy as np
from typing import cast
import os
from functools import partial

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream

from ...data.common import DatasetSettings, build_test_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...default_tools import RETURNN_EXE, MINI_RETURNN_ROOT, TORCH_MEMRISTOR_PATH_v7
from ...lm import get_4gram_binary_lm, get_arpa_lm_config
from ...pipeline import training
from ...report import generate_report, build_qat_report_v2

from ..ctc_phon.tune_eval import eval_model
from .memristor import run_memristor_cycle_eval, multi_scale_search_kwargs


def get_observer_excludes(num_layers: int = 12):
    excludes = []
    checkpoint_prefix = "conformer.module_list"
    for layer in range(num_layers):
        excludes.extend(
            [
                f'{checkpoint_prefix}.{layer}.module_list.0.linear_ff.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.0.linear_out.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.0.lin_1_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.0.lin_1_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.0.lin_2_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.0.lin_2_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.1.pconv_2_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.1.dconv_1_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.1.pconv_2_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.1.pointwise_conv2.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.1.depthwise_conv.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.1.dconv_1_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.1.pointwise_conv1.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.1.pconv_1_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.1.pconv_1_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.linear_pos.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.qkv_proj.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.learn_emb_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.in_proj_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.learn_emb_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.in_proj_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.q_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.k_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.3.lin_1_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.3.linear_ff.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.3.lin_1_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.3.lin_2_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.3.linear_out.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.3.lin_2_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.layernorm.weight',
                f'{checkpoint_prefix}.{layer}.module_list.2.layernorm.bias',
            ]
        )
    excludes.extend([f'conformer.frontend.linear_in_quant.observer.min_val'])
    excludes.extend([f'conformer.frontend.linear_in_quant.observer.max_val'])
    excludes.extend([f'conformer.frontend.linear_out_quant.observer.min_val'])
    excludes.extend([f'conformer.frontend.linear_out_quant.observer.max_val'])
    excludes.extend([f'conformer.frontend.conv_1_out_quant.observer.min_val'])
    excludes.extend([f'conformer.frontend.conv_1_out_quant.observer.max_val'])
    excludes.extend([f'conformer.frontend.conv_2_out_quant.observer.min_val'])
    excludes.extend([f'conformer.frontend.conv_2_out_quant.observer.max_val'])
    excludes.extend([f'conformer.frontend.conv_3_out_quant.observer.min_val'])
    excludes.extend([f'conformer.frontend.conv_3_out_quant.observer.max_val'])
    excludes.extend([f'conformer.frontend.conv_4_out_quant.observer.min_val'])
    excludes.extend([f'conformer.frontend.conv_4_out_quant.observer.max_val'])
    excludes.extend([f'conformer.frontend.conv_1_in_quant.observer.min_val'])
    excludes.extend([f'conformer.frontend.conv_1_in_quant.observer.max_val'])
    excludes.extend([f'conformer.frontend.conv_2_in_quant.observer.min_val'])
    excludes.extend([f'conformer.frontend.conv_2_in_quant.observer.max_val'])
    excludes.extend([f'conformer.frontend.conv_3_in_quant.observer.min_val'])
    excludes.extend([f'conformer.frontend.conv_3_in_quant.observer.max_val'])
    excludes.extend([f'conformer.frontend.conv_4_in_quant.observer.min_val'])
    excludes.extend([f'conformer.frontend.conv_4_in_quant.observer.max_val'])
    excludes.extend([f'conformer.frontend.conv1.weight_quantizer.observer.min_val'])
    excludes.extend([f'conformer.frontend.conv1.weight_quantizer.observer.max_val'])
    excludes.extend([f'conformer.frontend.conv2.weight_quantizer.observer.min_val'])
    excludes.extend([f'conformer.frontend.conv2.weight_quantizer.observer.max_val'])
    excludes.extend([f'conformer.frontend.conv3.weight_quantizer.observer.min_val'])
    excludes.extend([f'conformer.frontend.conv3.weight_quantizer.observer.max_val'])
    excludes.extend([f'conformer.frontend.conv4.weight_quantizer.observer.min_val'])
    excludes.extend([f'conformer.frontend.conv4.weight_quantizer.observer.max_val'])
    excludes.extend([f'conformer.frontend.linear.weight_quantizer.observer.min_val'])
    excludes.extend([f'conformer.frontend.linear.weight_quantizer.observer.max_val'])


    return excludes


def get_base_var_name_mapping(num_layers: int = 12):
    # quant model key -> FP baseline checkpoint key
    checkpoint_prefix = "conformer.module_list"
    return {
        new: old
        for layer in range(num_layers)
        for old, new in [
            (f"{checkpoint_prefix}.{layer}.module_list.2.layernorm.weight",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.layernorm.weight"),
            (f"{checkpoint_prefix}.{layer}.module_list.2.layernorm.bias",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.layernorm.bias"),
            (f"{checkpoint_prefix}.{layer}.module_list.2.pos_bias_u",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.pos_bias_u"),
            (f"{checkpoint_prefix}.{layer}.module_list.2.pos_bias_v",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.pos_bias_v"),
            (f"{checkpoint_prefix}.{layer}.module_list.2.qkv_proj.weight",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.qkv_proj.weight"),
            (f"{checkpoint_prefix}.{layer}.module_list.2.qkv_proj.bias",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.qkv_proj.bias"),
            (f"{checkpoint_prefix}.{layer}.module_list.2.out_proj.weight",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj.weight"),
            (f"{checkpoint_prefix}.{layer}.module_list.2.out_proj.bias",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj.bias"),
            (f"{checkpoint_prefix}.{layer}.module_list.2.linear_pos.weight",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.linear_pos.weight"),
            ("output_linears.0.weight", "final_linear.0.weight"),
            ("output_linears.0.bias", "final_linear.0.bias"),
        ]
    }


def bpe_ls960_0426_memristor_frontend():
    prefix_name = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor/frontend"
    train_settings = DatasetSettings(
        preemphasis=0.97,  # TODO: Check if this is really useful
        peak_normalization=True,  # TODO: Also check if really useful, older Attention setups did not have that
        # training
        train_partition_epoch=10,
        train_seq_ordering="laplace:.1000",
    )

    # build the training datasets object containing train, cv, dev-train and the extern_data dict
    train_data = build_bpe_training_datasets(
        prefix=prefix_name,
        librispeech_key="train-other-960",
        bpe_size=128,
        settings=train_settings,
        use_postfix=False,
    )

    label_datastream = cast(LabelDatastream, train_data.datastreams["labels"])
    vocab_size_without_blank = label_datastream.vocab_size

    dev_dataset_tuples = {}
    for testset in ["dev-clean", "dev-other"]:
        dev_dataset_tuples[testset] = build_test_dataset(
            dataset_key=testset,
            settings=train_settings,
        )

    test_dataset_tuples = {}
    for testset in ["test-clean", "test-other"]:
        test_dataset_tuples[testset] = build_test_dataset(
            dataset_key=testset,
            settings=train_settings,
        )

    default_returnn = {
        "returnn_exe": RETURNN_EXE,
        "returnn_root": MINI_RETURNN_ROOT,
    }

    from ...pytorch_networks.ctc.decoder.greedy_bpe_ctc_quant_v1 import DecoderConfig as GreedyDecoderConfig

    as_training_greedy_decoder_config = GreedyDecoderConfig(
        returnn_vocab=label_datastream.vocab,
        turn_off_quant="leave_as_is",
    )
    greedy_decoder_memristor = copy.deepcopy(as_training_greedy_decoder_config)
    greedy_decoder_memristor.turn_off_quant = False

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
        prior_scale=0.0,  # this will be overwritten internally
        prior_file=None,
        turn_off_quant="leave_as_is",  # this does not have memristor
    )
    rasr_config_memristor = copy.deepcopy(as_training_rasr_config)
    rasr_config_memristor.turn_off_quant = False

    rasr_prior_scales = [0.2, 0.3, 0.4, 0.5]
    rasr_lm_scales = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]

    from ...pytorch_networks.ctc.qat_0711.memristor_v11_quant_front_cfg import \
        (QuantModelTrainConfigV11 as
    MemristorModelTrainConfigV11,
        VGG4LayerActFrontendV1Config_mod,
        LogMelFeatureExtractionV1Config,
        SpecaugConfig,
        ConformerPosEmbConfig,
        DacAdcHardwareSettings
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

    pos_emb_cfg = ConformerPosEmbConfig(
        learnable_pos_emb=False,
        rel_pos_clip=16,
        with_linear_pos=True,
        with_pos_bias=True,
        separate_pos_emb_per_head=True,
        pos_emb_dropout=0.0,
    )

    specaug_config_full = SpecaugConfig(
        repeat_per_n_frames=25,
        max_dim_time=20,
        max_dim_feat=16,  # Normal Style
        num_repeat_feat=5,
    )
    network_module_mem_v11 = "ctc.qat_0711.memristor_v11_quant_front"
    network_front_v2 = "ctc.q_front_0726.memristor_quant_front_v2"
    memristor_report = {}

    train_config_24gbgpu = {
        "optimizer": {
            "class": "radam",
            "epsilon": 1e-12,
            "weight_decay": 1e-2,
            "decoupled_weight_decay": True,
        },
        "learning_rates": list(np.linspace(7e-6, 5e-4, 480))
                          + list(np.linspace(5e-4, 5e-5, 480))
                          + list(np.linspace(5e-5, 1e-7, 40)),
        #############
        "batch_size": 360 * 16000,
        "max_seq_length": {"audio_features": 35 * 16000},
        "accum_grad_multiple_step": 1,
        "gradient_clip_norm": 1.0,
    }
    baseline_network_module = "ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1"
    from ...pytorch_networks.ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1_cfg import (
        ModelConfig as RelPosModelConfigV1,
        VGG4LayerActFrontendV1Config_mod as VGG4LayerActFrontendV1Config_noquant,
    )
    FINETUNE_MODELS = {}
    frontend_config = VGG4LayerActFrontendV1Config_noquant(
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
        out_features=512,
        activation=None,
    )
    model_config = RelPosModelConfigV1(
        feature_extraction_config=fe_config,
        frontend_config=frontend_config,
        specaug_config=specaug_config_full,
        label_target_size=vocab_size_without_blank,
        conformer_size=512,
        num_layers=12,
        num_heads=8,
        ff_dim=2048,
        att_weights_dropout=0.1,
        conv_dropout=0.1,
        ff_dropout=0.1,
        mhsa_dropout=0.1,
        conv_kernel_size=31,
        final_dropout=0.1,
        specauc_start_epoch=11,
        pos_emb_config=pos_emb_cfg,
        module_list=["ff", "conv", "mhsa", "ff"],
        module_scales=[0.5, 1.0, 1.0, 0.5],
        aux_ctc_loss_layers=None,
        aux_ctc_loss_scales=None,
        dropout_broadcast_axes=None,
        mhsa_with_bias=True,
    )
    train_args_base = {
        "config": train_config_24gbgpu,
        "network_module": baseline_network_module,
        "net_args": {"model_config_dict": asdict(model_config)},
        "debug": False,
        "use_speed_perturbation": True,
        "post_config": {"num_workers_per_gpu": 8}
    }
    name = ".baseline_512dim_sub4_48gbgpu_100eps_radam_bs360_sp"
    training_name = prefix_name + "/" + baseline_network_module + name
    baseline_training_name = training_name
    train_job = training(training_name, train_data, train_args_base, num_epochs=1000, **default_returnn)
    FINETUNE_MODELS[training_name] = train_job.out_checkpoints[1000]
    if not os.path.exists(
        f"{train_job._sis_path()}/finished.run.1"):  # sync back was successful
        train_job.hold()
        train_job.move_to_hpc = True

    results = {}
    results, best_params_job = eval_model(
        training_name=training_name,
        train_job=train_job,
        train_args=train_args_base,
        train_data=train_data,
        decoder_config=as_training_rasr_config,
        dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
        result_dict=results,
        decoder_module="ctc.decoder.rasr_ctc_v1",
        prior_scales=rasr_prior_scales,
        lm_scales=rasr_lm_scales,
        import_memristor=True,
        get_best_params=True,
        run_rasr=True,
        run_best_4=False,
        run_best=False,
    )
    generate_report(results=results, exp_name=training_name)
    memristor_report[training_name] = results

    results = {}
    results, _ = eval_model(
        training_name=training_name + "/greedy",
        train_job=train_job,
        train_args=train_args_base,
        train_data=train_data,
        decoder_config=as_training_greedy_decoder_config,
        dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
        result_dict=results,
        decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1",
        prior_scales=[0.0],
        lm_scales=[0.0],
        import_memristor=True,
        get_best_params=True,
        run_rasr=False,
        run_best_4=False,
        run_best=False,
        with_prior=False,
    )
    generate_report(results=results, exp_name=training_name + "_greedy")
    memristor_report[training_name + "_greedy"] = results

    for activation_bit in [8]:
        for epochs in [1000]:
            for dim in [512]:
                for weight_bit in [4, 8]:
                        pos_emb_cfg = ConformerPosEmbConfig(
                            learnable_pos_emb=False,
                            rel_pos_clip=16,
                            with_linear_pos=True,
                            with_pos_bias=True,
                            separate_pos_emb_per_head=True,
                            pos_emb_dropout=0.0,
                        )
                        frontend_config_dim = VGG4LayerActFrontendV1Config_mod(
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
                            out_features=dim,
                            activation=None,
                            weight_noise_func=None,
                            weight_noise_values=None,
                            weight_noise_start_epoch=None,
                            weight_bit_prec=weight_bit,
                            activation_bit_prec=activation_bit,
                            moving_average=None,
                            weight_quant_dtype="qint8",
                            weight_quant_method="per_tensor_symmetric",
                            activation_quant_dtype="qint8",
                            activation_quant_method="per_tensor_symmetric",
                        )
                        prior_train_dac_settings = DacAdcHardwareSettings(
                            input_bits=0,
                            output_precision_bits=0,
                            output_range_bits=0,
                            hardware_input_vmax=0.6,
                            hardware_output_current_scaling=8020.0,
                        )
                        model_config = MemristorModelTrainConfigV11(
                            feature_extraction_config=fe_config,
                            frontend_config=frontend_config_dim,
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
                            weight_bit_prec=weight_bit,
                            activation_bit_prec=activation_bit,
                            quantize_output=False,
                            converter_hardware_settings=prior_train_dac_settings,
                            pos_enc_converter_hardware_settings=prior_train_dac_settings,
                            quant_in_linear=True,
                            num_cycles=0,
                            correction_settings=None,
                            weight_noise_func=None,
                            weight_noise_values=None,
                            weight_noise_start_epoch=None,
                            pos_emb_config=pos_emb_cfg,
                            module_list=["ff", "conv", "mhsa", "ff"],
                            module_scales=[0.5, 1.0, 1.0, 0.5],
                            aux_ctc_loss_layers=None,
                            aux_ctc_loss_scales=None,
                            dropout_broadcast_axes=None,
                        )

                        for seed in range(1):
                            train_config_24gbgpu = {
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": list(np.linspace(7e-6, 5e-4, (1000 // 2 - 20)))
                                                  + list(np.linspace(5e-4, 5e-5, (1000 // 2 - 20)))
                                                  + list(np.linspace(5e-5, 1e-7, 40)),
                                #############
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": seed,
                                "torch_amp_options": {"dtype": "bfloat16"},
                            }
                            train_args = {
                                "config": train_config_24gbgpu,
                                "network_module": network_module_mem_v11,
                                "net_args": {"model_config_dict": asdict(model_config)},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            training_name = prefix_name + "/" + network_module_mem_v11 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}"
                            train_job = training(training_name, train_data, train_args, num_epochs=epochs,
                                **default_returnn)
                            # if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):  # sync back was successful
                            #     train_job.rqmt['cpu'] = 12
                            #     train_job.hold()
                            #     train_job.move_to_hpc = True
                            train_job.rqmt["gpu_mem"] = 48
                            train_job.rqmt['mem'] = 36
                            train_job.rqmt['cpu'] = 8
                            train_job.has_priority = True

                            results = {}
                            results, best_params_job = eval_model(
                                training_name=training_name,
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data,
                                decoder_config=as_training_rasr_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                result_dict=results,
                                decoder_module="ctc.decoder.rasr_ctc_v1",
                                prior_scales=rasr_prior_scales,
                                lm_scales=rasr_lm_scales,
                                import_memristor=True,
                                get_best_params=True,
                                run_rasr=True,
                                run_best_4=False,
                                run_best=False,
                            )
                            generate_report(results=results, exp_name=training_name + "/non_memristor")
                            memristor_report[training_name] = results

                            results = {}
                            results, _ = eval_model(
                                training_name=training_name + "/greedy",
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data,
                                decoder_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                result_dict=results,
                                decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1",
                                prior_scales=[0.0],
                                lm_scales=[0.0],
                                import_memristor=True,
                                get_best_params=True,
                                run_rasr=False,
                                run_best_4=False,
                                run_best=False,
                                with_prior=False,
                            )
                            generate_report(results=results, exp_name=training_name + "/greedy/non_memristor")
                            memristor_report[training_name + "_greedy"] = results

                            # TODO: run test without frontend mapped
                            # TODO: run test with frontend mapped
                            if seed == 0:
                                checkpoint_prefix = "conformer.module_list"
                                for num_finetune_epochs in [10, 20, 50, 100, 250]:
                                    train_config_24gbgpu = {
                                        "optimizer": {
                                            "class": "radam",
                                            "epsilon": 1e-12,
                                            "weight_decay": 1e-2,
                                            "decoupled_weight_decay": True,
                                        },
                                        "learning_rates": list(np.linspace(7e-6, 5e-4, (num_finetune_epochs // 2)))
                                                          + list(np.linspace(5e-4, 1e-7, (num_finetune_epochs // 2))),
                                        #############
                                        "batch_size": 360 * 16000,
                                        "max_seq_length": {"audio_features": 35 * 16000},
                                        "accum_grad_multiple_step": 1,
                                        "gradient_clip_norm": 1.0,
                                        "seed": seed,
                                        "torch_amp_options": {"dtype": "bfloat16"},
                                        "preload_from_files": {
                                            "conformer": {
                                                "filename": FINETUNE_MODELS[baseline_training_name],
                                                "init_for_train": True,
                                                "ignore_missing": False,
                                                "var_name_mapping": {
                                                    **{
                                                        new: old
                                                        for layer in range(12)
                                                        for old, new in [
                                                            (f"{checkpoint_prefix}.{layer}.module_list.2.layernorm.weight",
                                                                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.layernorm.weight"),
                                                            (f"{checkpoint_prefix}.{layer}.module_list.2.layernorm.bias",
                                                                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.layernorm.bias"),
                                                            (f"{checkpoint_prefix}.{layer}.module_list.2.pos_bias_u",
                                                                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.pos_bias_u"),
                                                            (f"{checkpoint_prefix}.{layer}.module_list.2.pos_bias_v",
                                                                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.pos_bias_v"),
                                                            (f"{checkpoint_prefix}.{layer}.module_list.2.qkv_proj.weight",
                                                                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.qkv_proj.weight"),
                                                            (f"{checkpoint_prefix}.{layer}.module_list.2.qkv_proj.bias",
                                                                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.qkv_proj.bias"),
                                                            (f"{checkpoint_prefix}.{layer}.module_list.2.out_proj.weight",
                                                                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj.weight"),
                                                            (f"{checkpoint_prefix}.{layer}.module_list.2.out_proj.bias",
                                                                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj.bias"),
                                                            (f"{checkpoint_prefix}.{layer}.module_list.2.linear_pos.weight",
                                                                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.linear_pos.weight"),
                                                            ("output_linears.0.weight", "final_linear.0.weight"),
                                                            ("output_linears.0.bias", "final_linear.0.bias"),
                                                        ]
                                                    },
                                                },
                                                'allowed_missing_prefix': get_observer_excludes(),
                                            }
                                        }
                                    }
                                    train_args = {
                                        "config": train_config_24gbgpu,
                                        "network_module": network_front_v2,
                                        "net_args": {"model_config_dict": asdict(model_config)},
                                        "debug": False,
                                        "post_config": {"num_workers_per_gpu": 8},
                                        "use_speed_perturbation": True,
                                    }
                                    training_name = prefix_name + "/" + network_front_v2 + f"_ft{num_finetune_epochs // 10}eps_frombase_{dim}dim_w{weight_bit}_a{activation_bit}_linear_seed_{seed}"
                                    train_job = training(training_name, train_data, train_args,
                                        num_epochs=num_finetune_epochs,
                                        **default_returnn)
                                    # if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):  # sync back was successful
                                    #     train_job.rqmt['cpu'] = 12
                                    #     train_job.hold()
                                    #     train_job.move_to_hpc = True
                                    train_job.rqmt["gpu_mem"] = 48
                                    train_job.rqmt['mem'] = 36
                                    train_job.rqmt['cpu'] = 8
                                    train_job.has_priority = True
                                    results = {}
                                    results, best_params_job = eval_model(
                                        training_name=training_name,
                                        train_job=train_job,
                                        train_args=train_args,
                                        train_data=train_data,
                                        decoder_config=as_training_rasr_config,
                                        dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                        result_dict=results,
                                        decoder_module="ctc.decoder.rasr_ctc_v1",
                                        prior_scales=rasr_prior_scales,
                                        lm_scales=rasr_lm_scales,
                                        import_memristor=True,
                                        get_best_params=True,
                                        run_rasr=True,
                                        run_best_4=False,
                                        run_best=False,
                                    )
                                    generate_report(results=results, exp_name=training_name + "/non_memristor")
                                    memristor_report[training_name] = results

                                    results = {}
                                    results, _ = eval_model(
                                        training_name=training_name + "/greedy",
                                        train_job=train_job,
                                        train_args=train_args,
                                        train_data=train_data,
                                        decoder_config=as_training_greedy_decoder_config,
                                        dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                        result_dict=results,
                                        decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1",
                                        prior_scales=[0.0],
                                        lm_scales=[0.0],
                                        import_memristor=True,
                                        get_best_params=True,
                                        run_rasr=False,
                                        run_best_4=False,
                                        run_best=False,
                                        with_prior=False,
                                    )
                                    generate_report(results=results, exp_name=training_name + "/greedy/non_memristor")
                                    memristor_report[training_name + "_greedy"] = results

    # frontend quant ablations (v3 module), finetune from the FP baseline, QAT-only evals
    from ...rasr_recog_config import get_tree_timesync_recog_config_no_stepstats
    from ...pytorch_networks.ctc.q_front_0726.memristor_quant_front_v3_cfg import (
        QuantModelTrainConfigV11 as FrontV3ModelTrainConfig,
        VGG4LayerActFrontendV1Config_mod as FrontV3FrontendConfig,
        LogMelFeatureExtractionV1Config as FrontV3LogMelConfig,
        SpecaugConfig as FrontV3SpecaugConfig,
        ConformerPosEmbConfig as FrontV3PosEmbConfig,
        DacAdcHardwareSettings as FrontV3DacAdcSettings,
        QuantModelTrainConfigV11Recog as FrontV3ModelTrainConfigRecog,
    )
    from ...pytorch_networks.ctc.q_front_0726.memristor_quant_front_v3_recog_cfg import (
        QuantModelTrainConfigV11RecogTiling as FrontV3ModelTrainConfigRecogTiling,
    )

    network_front_v3 = "ctc.q_front_0726.memristor_quant_front_v3"
    ablation_prefix = prefix_name + "/ablation"

    recog_rasr_config_nostep, recog_rasr_post_config_nostep = get_tree_timesync_recog_config_no_stepstats(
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
    as_training_rasr_config_nostep = RasrDecoderConfig(
        rasr_config_file=recog_rasr_config_nostep,
        rasr_post_config=recog_rasr_post_config_nostep,
        blank_log_penalty=None,
        prior_scale=0.0,  # this will be overwritten internally
        prior_file=None,
        turn_off_quant="leave_as_is",  # this does not have memristor
    )

    rasr_config_memristor_nostep = copy.deepcopy(as_training_rasr_config_nostep)
    rasr_config_memristor_nostep.turn_off_quant = False

    def get_front_v3_model_config(dim, weight_bit, activation_bit, abl_args):
        # v3 model config with the frontend overrides of one ablation (encoder stays at weight_bit / activation_bit)
        frontend_args = {
            "in_features": 80,
            "conv1_channels": 32,
            "conv2_channels": 64,
            "conv3_channels": 64,
            "conv4_channels": 32,
            "conv_kernel_size": (3, 3),
            "conv_padding": None,
            "pool1_kernel_size": (2, 1),
            "pool1_stride": (2, 1),
            "pool1_padding": None,
            "pool2_kernel_size": (2, 1),
            "pool2_stride": (2, 1),
            "pool2_padding": None,
            "activation_str": "ReLU",
            "out_features": dim,
            "activation": None,
            "weight_noise_func": None,
            "weight_noise_values": None,
            "weight_noise_start_epoch": None,
            "weight_bit_prec": weight_bit,
            "activation_bit_prec": activation_bit,
            "moving_average": None,
            "weight_quant_dtype": "qint8",
            "weight_quant_method": "per_tensor_symmetric",
            "activation_quant_dtype": "qint8",
            "activation_quant_method": "per_tensor_symmetric",
            "quant_after_act": False,
            "weight_clip_std": None,
        }
        frontend_args.update(abl_args)
        frontend_config_abl = FrontV3FrontendConfig(**frontend_args)
        dac_settings_abl = FrontV3DacAdcSettings(
            input_bits=0,
            output_precision_bits=0,
            output_range_bits=0,
            hardware_input_vmax=0.6,
            hardware_output_current_scaling=8020.0,
        )
        model_config = FrontV3ModelTrainConfig(
            feature_extraction_config=FrontV3LogMelConfig(**asdict(fe_config)),
            frontend_config=frontend_config_abl,
            specaug_config=FrontV3SpecaugConfig(**asdict(specaug_config_full)),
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
            weight_bit_prec=weight_bit,
            activation_bit_prec=activation_bit,
            quantize_output=False,
            converter_hardware_settings=dac_settings_abl,
            pos_enc_converter_hardware_settings=dac_settings_abl,
            quant_in_linear=True,
            num_cycles=0,
            correction_settings=None,
            weight_noise_func=None,
            weight_noise_values=None,
            weight_noise_start_epoch=None,
            pos_emb_config=FrontV3PosEmbConfig(
                learnable_pos_emb=False,
                rel_pos_clip=16,
                with_linear_pos=True,
                with_pos_bias=True,
                separate_pos_emb_per_head=True,
                pos_emb_dropout=0.0,
            ),
            module_list=["ff", "conv", "mhsa", "ff"],
            module_scales=[0.5, 1.0, 1.0, 0.5],
            aux_ctc_loss_layers=None,
            aux_ctc_loss_scales=None,
            dropout_broadcast_axes=None,
        )
        return model_config

    # frontend config overrides per ablation; the encoder stays at weight_bit / activation_bit
    front_ablations = {
        "fw8": {"weight_bit_prec": 8},
        "mavg0.01": {"moving_average": 0.01},
        "postact": {"quant_after_act": True},
        "postact_relu6": {"quant_after_act": True, "activation_str": "ReLU6"},
        "wclip3.0": {"weight_clip_std": 3.0},
        "postact_mavg0.01_wclip3.0": {"quant_after_act": True, "moving_average": 0.01, "weight_clip_std": 3.0},
        "postact_mavg0.01_fw8": {"quant_after_act": True, "moving_average": 0.01, "weight_bit_prec": 8},
        "postact_wclip3.0": {"quant_after_act": True, "weight_clip_std": 3.0},  # 2026-10-22: is mavg needed?
    }
    # hardware cycles (frontend convs + linear on the crossbar too): pin v6 = conv2d fix + readout-noise API
    # (readout_noise, no_outq, alias tag, recognition-only config extras, synaptogen pin)
    # diagnostics 2026-10-08: the untiled MemristorConv2d reads 288-576 rows into an ADC sized for 128 (adc_max = 2^(4+4-1)),
    # so _frontadc4_12 lifts the frontend ADC range (4 precision / 12 range bits) and _tiled128 uses 128-row tiles with own ADCs
    front_adc_4_12 = FrontV3DacAdcSettings(
        input_bits=8, output_precision_bits=4, output_range_bits=12, hardware_input_vmax=0.6, hardware_output_current_scaling=8020.0
    )
    # same 8 ADC bits as the encoder's 4/4, split towards range: 2/6 = full scale 32 cells at step 1/4, 0/8 = 128 at step 1
    front_adc_2_6 = FrontV3DacAdcSettings(
        input_bits=8, output_precision_bits=2, output_range_bits=6, hardware_input_vmax=0.6, hardware_output_current_scaling=8020.0
    )
    front_adc_0_8 = FrontV3DacAdcSettings(
        input_bits=8, output_precision_bits=0, output_range_bits=8, hardware_input_vmax=0.6, hardware_output_current_scaling=8020.0
    )
    tiled_conv_pin = "new_v7" if TORCH_MEMRISTOR_PATH_v7 is not None else None  # None until the pin commit is filled in
    memristor_ablations = {
        "postact_mavg0.01_fw8": [
            ("legacy", False, "", {}, "new_v6"),
            ("legacy", True, "", {}, "new_v6"),
            ("physical", False, "", {}, "new_v6"),
            ("physical", True, "", {}, "new_v6"),
            ("physical", True, "_frontadc4_12", {"frontend_converter_hardware_settings": front_adc_4_12}, "new_v6"),
            ("physical", True, "_frontadc2_6", {"frontend_converter_hardware_settings": front_adc_2_6}, "new_v6"),
            ("physical", True, "_frontadc0_8", {"frontend_converter_hardware_settings": front_adc_0_8}, "new_v6"),
            ("physical", True, "_tiled128", {"frontend_conv_tiling": 128}, tiled_conv_pin),
            # 2026-10-08: tile-size series (FrontV3ModelTrainConfigRecogTiling: new config file, keeps the hashes above)
            ("physical", True, "_tiled64", {"frontend_conv_tiling": 64}, tiled_conv_pin),
            ("physical", True, "_tiled32", {"frontend_conv_tiling": 32}, tiled_conv_pin),
            ("physical", True, "_tiled64_all", {"frontend_conv_tiling": 64, "encoder_tiling": 64}, tiled_conv_pin),
            ("physical", True, "_tiled32_all", {"frontend_conv_tiling": 32, "encoder_tiling": 32}, tiled_conv_pin),
            ("physical", True, "_frontdigital", {"frontend_digital": True}, "new_v6"),
        ],
        "postact_mavg0.01_wclip3.0": [("physical", True, "", {}, "new_v6")],
        "postact": [("physical", True, "", {}, "new_v6")],  # 2026-10-22: 4-bit frontend without clip on the crossbar
    }
    for activation_bit in [8]:
        for dim in [512]:
            for weight_bit in [4]:
                for num_finetune_epochs in [100]:
                    for seed in [0]:
                        for abl_name, abl_args in front_ablations.items():
                            model_config = get_front_v3_model_config(dim, weight_bit, activation_bit, abl_args)
                            # inlined until 2026-10-07 (now get_front_v3_model_config):
                            # frontend_args = {
                            #     "in_features": 80,
                            #     "conv1_channels": 32,
                            #     "conv2_channels": 64,
                            #     "conv3_channels": 64,
                            #     "conv4_channels": 32,
                            #     "conv_kernel_size": (3, 3),
                            #     "conv_padding": None,
                            #     "pool1_kernel_size": (2, 1),
                            #     "pool1_stride": (2, 1),
                            #     "pool1_padding": None,
                            #     "pool2_kernel_size": (2, 1),
                            #     "pool2_stride": (2, 1),
                            #     "pool2_padding": None,
                            #     "activation_str": "ReLU",
                            #     "out_features": dim,
                            #     "activation": None,
                            #     "weight_noise_func": None,
                            #     "weight_noise_values": None,
                            #     "weight_noise_start_epoch": None,
                            #     "weight_bit_prec": weight_bit,
                            #     "activation_bit_prec": activation_bit,
                            #     "moving_average": None,
                            #     "weight_quant_dtype": "qint8",
                            #     "weight_quant_method": "per_tensor_symmetric",
                            #     "activation_quant_dtype": "qint8",
                            #     "activation_quant_method": "per_tensor_symmetric",
                            #     "quant_after_act": False,
                            #     "weight_clip_std": None,
                            # }
                            # frontend_args.update(abl_args)
                            # frontend_config_abl = FrontV3FrontendConfig(**frontend_args)
                            # dac_settings_abl = FrontV3DacAdcSettings(
                            #     input_bits=0,
                            #     output_precision_bits=0,
                            #     output_range_bits=0,
                            #     hardware_input_vmax=0.6,
                            #     hardware_output_current_scaling=8020.0,
                            # )
                            # model_config = FrontV3ModelTrainConfig(
                            #     feature_extraction_config=FrontV3LogMelConfig(**asdict(fe_config)),
                            #     frontend_config=frontend_config_abl,
                            #     specaug_config=FrontV3SpecaugConfig(**asdict(specaug_config_full)),
                            #     label_target_size=vocab_size_without_blank,
                            #     conformer_size=dim,
                            #     num_layers=12,
                            #     num_heads=8,
                            #     ff_dim=dim * 4,
                            #     att_weights_dropout=0.1,
                            #     conv_dropout=0.1,
                            #     ff_dropout=0.1,
                            #     mhsa_dropout=0.1,
                            #     conv_kernel_size=31,
                            #     final_dropout=0.1,
                            #     specauc_start_epoch=11,
                            #     weight_quant_dtype="qint8",
                            #     weight_quant_method="per_tensor_symmetric",
                            #     activation_quant_dtype="qint8",
                            #     activation_quant_method="per_tensor_symmetric",
                            #     dot_quant_dtype="qint8",
                            #     dot_quant_method="per_tensor_symmetric",
                            #     Av_quant_dtype="qint8",
                            #     Av_quant_method="per_tensor_symmetric",
                            #     moving_average=None,
                            #     weight_bit_prec=weight_bit,
                            #     activation_bit_prec=activation_bit,
                            #     quantize_output=False,
                            #     converter_hardware_settings=dac_settings_abl,
                            #     pos_enc_converter_hardware_settings=dac_settings_abl,
                            #     quant_in_linear=True,
                            #     num_cycles=0,
                            #     correction_settings=None,
                            #     weight_noise_func=None,
                            #     weight_noise_values=None,
                            #     weight_noise_start_epoch=None,
                            #     pos_emb_config=FrontV3PosEmbConfig(
                            #         learnable_pos_emb=False,
                            #         rel_pos_clip=16,
                            #         with_linear_pos=True,
                            #         with_pos_bias=True,
                            #         separate_pos_emb_per_head=True,
                            #         pos_emb_dropout=0.0,
                            #     ),
                            #     module_list=["ff", "conv", "mhsa", "ff"],
                            #     module_scales=[0.5, 1.0, 1.0, 0.5],
                            #     aux_ctc_loss_layers=None,
                            #     aux_ctc_loss_scales=None,
                            #     dropout_broadcast_axes=None,
                            # )
                            train_config_24gbgpu = {
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": list(np.linspace(7e-6, 5e-4, (num_finetune_epochs // 2)))
                                                  + list(np.linspace(5e-4, 1e-7, (num_finetune_epochs // 2))),
                                #############
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": seed,
                                "torch_amp_options": {"dtype": "bfloat16"},
                                "preload_from_files": {
                                    "conformer": {
                                        "filename": FINETUNE_MODELS[baseline_training_name],
                                        "init_for_train": True,
                                        "ignore_missing": False,
                                        "var_name_mapping": get_base_var_name_mapping(),
                                        "allowed_missing_prefix": get_observer_excludes(),
                                    }
                                },
                            }
                            train_args = {
                                "config": train_config_24gbgpu,
                                "network_module": network_front_v3,
                                "net_args": {"model_config_dict": asdict(model_config)},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            training_name = ablation_prefix + "/" + network_front_v3 + f"_ft{num_finetune_epochs // 10}eps_frombase_{dim}dim_w{weight_bit}_a{activation_bit}_{abl_name}_seed_{seed}"
                            train_job = training(training_name, train_data, train_args,
                                num_epochs=num_finetune_epochs,
                                **default_returnn)
                            train_job.rqmt["gpu_mem"] = 48
                            train_job.rqmt['mem'] = 36
                            train_job.rqmt['cpu'] = 8
                            train_job.has_priority = True

                            results = {}
                            results, best_params_job = eval_model(
                                training_name=training_name,
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data,
                                decoder_config=as_training_rasr_config_nostep,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                result_dict=results,
                                decoder_module="ctc.decoder.rasr_ctc_v1",
                                prior_scales=rasr_prior_scales,
                                lm_scales=rasr_lm_scales,
                                import_memristor=True,
                                get_best_params=True,
                                run_rasr=True,
                                run_best_4=False,
                                run_best=False,
                            )
                            generate_report(results=results, exp_name=training_name + "/non_memristor")
                            memristor_report[training_name] = results

                            results = {}
                            results, _ = eval_model(
                                training_name=training_name + "/greedy",
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data,
                                decoder_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                result_dict=results,
                                decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1",
                                prior_scales=[0.0],
                                lm_scales=[0.0],
                                import_memristor=True,
                                get_best_params=True,
                                run_rasr=False,
                                run_best_4=False,
                                run_best=False,
                                with_prior=False,
                            )
                            generate_report(results=results, exp_name=training_name + "/greedy/non_memristor")
                            memristor_report[training_name + "_greedy"] = results

                            if abl_name in memristor_ablations:
                                for readout_noise, no_outq, mem_tag, recog_extras, synaptogen_pin in memristor_ablations[abl_name]:
                                    if synaptogen_pin is None:
                                        continue
                                    for memristor_runs in [5]:
                                        run_memristor_cycle_eval(
                                            train_job=train_job,
                                            train_data=train_data,
                                            train_config=train_config_24gbgpu,
                                            model_config=model_config,
                                            recog_name_prefix=training_name + f"_mem_{readout_noise}{mem_tag}",
                                            recog_model_config_class=(
                                                partial(FrontV3ModelTrainConfigRecogTiling, **recog_extras)
                                                if any(k in recog_extras for k in ("encoder_tiling", "frontend_digital")) or mem_tag in ("_tiled64", "_tiled32")
                                                else partial(FrontV3ModelTrainConfigRecog, **recog_extras)
                                            ) if recog_extras else None,
                                            rasr_config=rasr_config_memristor_nostep,
                                            greedy_config=greedy_decoder_memristor,
                                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                            batch_size=3500000,
                                            max_runs=memristor_runs,
                                            report_dict=memristor_report,
                                            prior_network_module=network_front_v3,
                                            recog_network_module=network_front_v3,
                                            fast_inference=True,
                                            no_outq=no_outq,
                                            readout_noise=readout_noise,
                                            synaptogen_pin=synaptogen_pin,
                                            search_gpu_strict=True,  # frontend conv2d sim needs >24 GB, keep off gpu_11gb
                                            **multi_scale_search_kwargs(),
                                        )

    # from-scratch training of the chosen frontend config (ablation winner, 2026-10-07), mainline regime
    scratch_front_configs = ["postact_mavg0.01_wclip3.0", "postact_wclip3.0"]
    for activation_bit in [8]:
        for epochs in [1000]:
            for dim in [512]:
                for weight_bit in [4, 8]:
                    for seed in [0]:
                        for abl_name in scratch_front_configs:
                            model_config = get_front_v3_model_config(dim, weight_bit, activation_bit, front_ablations[abl_name])
                            train_config_24gbgpu = {
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": list(np.linspace(7e-6, 5e-4, (epochs // 2 - 20)))
                                                  + list(np.linspace(5e-4, 5e-5, (epochs // 2 - 20)))
                                                  + list(np.linspace(5e-5, 1e-7, 40)),
                                #############
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": seed,
                                "torch_amp_options": {"dtype": "bfloat16"},
                            }
                            train_args = {
                                "config": train_config_24gbgpu,
                                "network_module": network_front_v3,
                                "net_args": {"model_config_dict": asdict(model_config)},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            training_name = prefix_name + "/scratch/" + network_front_v3 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_{abl_name}_seed_{seed}"
                            train_job = training(training_name, train_data, train_args, num_epochs=epochs,
                                **default_returnn)
                            train_job.rqmt["gpu_mem"] = 48
                            train_job.rqmt['mem'] = 36
                            train_job.rqmt['cpu'] = 8
                            train_job.has_priority = True

                            results = {}
                            results, best_params_job = eval_model(
                                training_name=training_name,
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data,
                                decoder_config=as_training_rasr_config_nostep,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                result_dict=results,
                                decoder_module="ctc.decoder.rasr_ctc_v1",
                                prior_scales=rasr_prior_scales,
                                lm_scales=rasr_lm_scales,
                                import_memristor=True,
                                get_best_params=True,
                                run_rasr=True,
                                run_best_4=False,
                                run_best=False,
                            )
                            generate_report(results=results, exp_name=training_name + "/non_memristor")
                            memristor_report[training_name] = results

                            results = {}
                            results, _ = eval_model(
                                training_name=training_name + "/greedy",
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data,
                                decoder_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                result_dict=results,
                                decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1",
                                prior_scales=[0.0],
                                lm_scales=[0.0],
                                import_memristor=True,
                                get_best_params=True,
                                run_rasr=False,
                                run_best_4=False,
                                run_best=False,
                                with_prior=False,
                            )
                            generate_report(results=results, exp_name=training_name + "/greedy/non_memristor")
                            memristor_report[training_name + "_greedy"] = results

                            # device chains for the scratch models (2026-10-17): physical noise, outq and no_outq, untiled;
                            # _frontdigital (2026-10-20) = same model with the frontend kept digital, encoder on device
                            for readout_noise, no_outq, mem_tag, recog_extras, synaptogen_pin in [
                                ("physical", False, "", {}, "new_v6"),
                                ("physical", True, "", {}, "new_v6"),
                                ("physical", True, "_frontdigital", {"frontend_digital": True}, "new_v6"),
                                ("physical", False, "_frontdigital", {"frontend_digital": True}, "new_v6"),
                            ]:
                                for memristor_runs in [5]:
                                    run_memristor_cycle_eval(
                                        train_job=train_job,
                                        train_data=train_data,
                                        train_config=train_config_24gbgpu,
                                        model_config=model_config,
                                        recog_name_prefix=training_name + f"_mem_{readout_noise}{mem_tag}",
                                        recog_model_config_class=partial(FrontV3ModelTrainConfigRecogTiling, **recog_extras) if recog_extras else None,
                                        rasr_config=rasr_config_memristor_nostep,
                                        greedy_config=greedy_decoder_memristor,
                                        dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                        batch_size=3500000,
                                        max_runs=memristor_runs,
                                        report_dict=memristor_report,
                                        prior_network_module=network_front_v3,
                                        recog_network_module=network_front_v3,
                                        fast_inference=True,
                                        no_outq=no_outq,
                                        readout_noise=readout_noise,
                                        synaptogen_pin=synaptogen_pin,
                                        search_gpu_strict=True,  # frontend conv2d sim needs >24 GB, keep off gpu_11gb
                                        **multi_scale_search_kwargs(),
                                    )

    # v4 (2026-10-22): frontend recipe + the same 3*std weight range clipping in the encoder (ff/mhsa/conv);
    # new module file memristor_quant_front_v4 (new config field encoder_weight_clip_std), v3 hashes untouched
    from ...pytorch_networks.ctc.q_front_0726.memristor_quant_front_v4_cfg import (
        QuantModelTrainConfigV11 as FrontV4ModelTrainConfig,
        QuantModelTrainConfigV11Recog as FrontV4ModelTrainConfigRecog,
    )
    network_front_v4 = "ctc.q_front_0726.memristor_quant_front_v4"
    v4_scratch_configs = [("postact_mavg0.01_wclip3.0", 3.0)]  # (frontend ablation, encoder_weight_clip_std)
    for activation_bit in [8]:
        for epochs in [1000]:
            for dim in [512]:
                for weight_bit in [4, 8]:
                    for seed in [0]:
                        for abl_name, encoder_clip in v4_scratch_configs:
                            model_config = FrontV4ModelTrainConfig(
                                **asdict(get_front_v3_model_config(dim, weight_bit, activation_bit, front_ablations[abl_name])),
                                encoder_weight_clip_std=encoder_clip,
                            )
                            train_config_24gbgpu = {
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": list(np.linspace(7e-6, 5e-4, (epochs // 2 - 20)))
                                                  + list(np.linspace(5e-4, 5e-5, (epochs // 2 - 20)))
                                                  + list(np.linspace(5e-5, 1e-7, 40)),
                                #############
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": seed,
                                "torch_amp_options": {"dtype": "bfloat16"},
                            }
                            train_args = {
                                "config": train_config_24gbgpu,
                                "network_module": network_front_v4,
                                "net_args": {"model_config_dict": asdict(model_config)},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            training_name = prefix_name + "/scratch/" + network_front_v4 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_{abl_name}_eclip{encoder_clip}_seed_{seed}"
                            train_job = training(training_name, train_data, train_args, num_epochs=epochs,
                                **default_returnn)
                            train_job.rqmt["gpu_mem"] = 48
                            train_job.rqmt['mem'] = 36
                            train_job.rqmt['cpu'] = 8
                            train_job.has_priority = True

                            results = {}
                            results, best_params_job = eval_model(
                                training_name=training_name,
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data,
                                decoder_config=as_training_rasr_config_nostep,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                result_dict=results,
                                decoder_module="ctc.decoder.rasr_ctc_v1",
                                prior_scales=rasr_prior_scales,
                                lm_scales=rasr_lm_scales,
                                import_memristor=True,
                                get_best_params=True,
                                run_rasr=True,
                                run_best_4=False,
                                run_best=False,
                            )
                            generate_report(results=results, exp_name=training_name + "/non_memristor")
                            memristor_report[training_name] = results

                            results = {}
                            results, _ = eval_model(
                                training_name=training_name + "/greedy",
                                train_job=train_job,
                                train_args=train_args,
                                train_data=train_data,
                                decoder_config=as_training_greedy_decoder_config,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                result_dict=results,
                                decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1",
                                prior_scales=[0.0],
                                lm_scales=[0.0],
                                import_memristor=True,
                                get_best_params=True,
                                run_rasr=False,
                                run_best_4=False,
                                run_best=False,
                                with_prior=False,
                            )
                            generate_report(results=results, exp_name=training_name + "/greedy/non_memristor")
                            memristor_report[training_name + "_greedy"] = results

                            # device chains as for the v3 scratch models: physical noise, outq/no_outq, frontend on crossbar/digital
                            for readout_noise, no_outq, mem_tag, recog_extras, synaptogen_pin in [
                                ("physical", False, "", {}, "new_v6"),
                                ("physical", True, "", {}, "new_v6"),
                                ("physical", True, "_frontdigital", {"frontend_digital": True}, "new_v6"),
                                ("physical", False, "_frontdigital", {"frontend_digital": True}, "new_v6"),
                            ]:
                                for memristor_runs in [5]:
                                    run_memristor_cycle_eval(
                                        train_job=train_job,
                                        train_data=train_data,
                                        train_config=train_config_24gbgpu,
                                        model_config=model_config,
                                        recog_name_prefix=training_name + f"_mem_{readout_noise}{mem_tag}",
                                        recog_model_config_class=partial(FrontV4ModelTrainConfigRecog, **recog_extras) if recog_extras else None,
                                        rasr_config=rasr_config_memristor_nostep,
                                        greedy_config=greedy_decoder_memristor,
                                        dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                        batch_size=3500000,
                                        max_runs=memristor_runs,
                                        report_dict=memristor_report,
                                        prior_network_module=network_front_v4,
                                        recog_network_module=network_front_v4,
                                        fast_inference=True,
                                        no_outq=no_outq,
                                        readout_noise=readout_noise,
                                        synaptogen_pin=synaptogen_pin,
                                        search_gpu_strict=True,  # frontend conv2d sim needs >24 GB, keep off gpu_11gb
                                        **multi_scale_search_kwargs(),
                                    )

    tk.register_report("reports/lbs/v2/memristor_bpe_frontend", partial(build_qat_report_v2, memristor_report),
        required=memristor_report, update_frequency=400)

"""
Native torch.compile study (2026-10-07): v17 INT8 (per-tensor w8/a8) of the batch study (512 dim, 360 s laplace,
RAdam, 50 passes, seed 0), trained in the torch-2.12 image: eager control vs traceable quantizers + compiled
conformer submodules. Same checkpoints as v17 -> recognition with the v17 module.
Notes: observations/training_speed_cuda_graph_observations.md, observations/training_speed_rf_port_observations.md
"""

from dataclasses import asdict
from typing import cast
import copy
import os
from functools import partial

import numpy as np
from sisyphus import tk

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream

from ...data.common import DatasetSettings, build_test_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...default_tools import RETURNN_EXE
from ...default_tools_t212 import MINI_RETURNN_ROOT_C737
from ...lm import get_4gram_binary_lm, get_arpa_lm_config
from ...pipeline import training
from ...report import build_qat_report_v2
from .memristor import run_non_memristor_eval


def bpe_ls960_1007_native_compile(seed: int = 0):
    data_prefix = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
    prefix_name = data_prefix + "/native_compile"

    train_data = {}
    for seq_ordering in ["laplace:.1000"]:
        settings = DatasetSettings(
            preemphasis=0.97,
            peak_normalization=True,
            train_partition_epoch=10,
            train_seq_ordering=seq_ordering,
        )
        train_data[seq_ordering] = build_bpe_training_datasets(
            prefix=data_prefix,
            librispeech_key="train-other-960",
            bpe_size=128,
            settings=settings,
            use_postfix=False,
        )
    default_settings = DatasetSettings(
        preemphasis=0.97, peak_normalization=True, train_partition_epoch=10, train_seq_ordering="laplace:.1000"
    )
    label_datastream_bpe128 = cast(LabelDatastream, train_data["laplace:.1000"].datastreams["labels"])
    vocab_size_without_blank = label_datastream_bpe128.vocab_size

    dev_dataset_tuples = {}
    for testset in ["dev-clean", "dev-other"]:
        dev_dataset_tuples[testset] = build_test_dataset(dataset_key=testset, settings=default_settings)

    arpa_4gram_lm = get_4gram_binary_lm(prefix_name=prefix_name)  # noqa: F841 (kept as in the other studies)

    # trainings: newest MiniReturnn (user, 2026-10-07); evals keep the default root (old image)
    default_returnn = {
        "returnn_exe": RETURNN_EXE,
        "returnn_root": MINI_RETURNN_ROOT_C737,
    }

    from ...pytorch_networks.ctc.decoder.rasr_ctc_v1 import DecoderConfig as RasrDecoderConfig
    from ...rasr_recog_config import get_tree_timesync_recog_config_no_stepstats, get_no_op_label_scorer_config

    bpe_lexicon = get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, librispeech_key="train-other-960")
    # no per-frame search statistics -> small rasr.recog.log (was: get_tree_timesync_recog_config)
    recog_rasr_config, recog_rasr_post_config = get_tree_timesync_recog_config_no_stepstats(
        lexicon_file=bpe_lexicon,
        collapse_repeated_labels=True,
        label_scorer_config=get_no_op_label_scorer_config(),
        blank_index=vocab_size_without_blank,
        max_beam_size=2048,
        score_threshold=18.0,
        logfile_suffix="recog",
        lm_config=get_arpa_lm_config("4gram", lexicon_file=bpe_lexicon, scale=0.0),
    )
    as_training_rasr_config = RasrDecoderConfig(
        rasr_config_file=recog_rasr_config,
        rasr_post_config=recog_rasr_post_config,
        blank_log_penalty=None,
        prior_scale=0.0,  # overwritten internally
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

    from ...pytorch_networks.ctc.conformer_1023.i6modelsV1_VGG4LayerActFrontendV1_v6_cfg import (
        SpecaugConfig,
        VGG4LayerActFrontendV1Config_mod,
        LogMelFeatureExtractionV1Config,
    )
    from ...pytorch_networks.ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1_cfg import (
        ModelConfig as RelPosModelConfigV1,
        ConformerPosEmbConfig,
    )
    from ...pytorch_networks.ctc.qat_0711.claude.memristor_v17_dynmic_prec_cfg import QuantModelTrainConfigV16
    from synaptogen_ml.memristor_modules.memristor import DacAdcHardwareSettings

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
    train_dac_settings = DacAdcHardwareSettings(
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

    def _make_int8_model_config(dim):
        # = mixed_prec v17 kwargs (memristor.py) with scalar per-tensor w8; v17 honours module_list
        return QuantModelTrainConfigV16(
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
            converter_hardware_settings=train_dac_settings,
            quant_in_linear=True,
            num_cycles=0,
            correction_settings=None,
            pos_emb_config=pos_emb_cfg,
            module_list=["ff", "mhsa", "conv", "ff"],
            module_scales=[0.5, 1.0, 1.0, 0.5],
            aux_ctc_loss_layers=None,
            aux_ctc_loss_scales=None,
            dropout_broadcast_axes=None,
            weight_bit_prec=8,
            weight_noise=None,
            pos_enc_converter_hardware_settings=train_dac_settings,
            weight_dropout=0.0,
            weight_pruning=None,
        )


    # training modules (torch-2.12 image); evals always with plain v17 (identical state_dict, old image)
    network_modules = {
        "t212_eager": "ctc.compiled_1007.memristor_v17_t212_eager_v1",
        "t212_compiled": "ctc.compiled_1007.memristor_v17_t212_compiled_v1",
    }
    eval_network_module = "ctc.qat_0711.claude.memristor_v17_dynmic_prec"

    def _base_learning_rates(epochs):
        return (
            list(np.linspace(7e-6, 5e-4, (epochs // 2 - 20)))
            + list(np.linspace(5e-4, 5e-5, (epochs // 2 - 20)))
            + list(np.linspace(5e-5, 1e-7, 40))
        )

    radam_opts = {"class": "radam", "epsilon": 1e-12, "weight_decay": 1e-2, "decoupled_weight_decay": True}
    order_names = {"laplace:.1000": "laplace1000"}

    report = {}
    trained = {}

    def _run(variant, dim, seq_ordering, batch_s, epochs=500):
        """one training + its evals; config = batch study int8_v17w8 (radam); epochs are sub-epochs"""
        training_name = (
            prefix_name + "/" + network_modules[variant]
            + f"_{epochs // 10}eps_{dim}dim_w8_a8_bs{batch_s}_{order_names[seq_ordering]}_radam_seed_{seed}"
        )
        if training_name in trained:
            return
        model_config = _make_int8_model_config(dim)
        train_config = {
            "optimizer": copy.deepcopy(radam_opts),
            "learning_rates": _base_learning_rates(epochs),
            "batch_size": batch_s * 16000,
            "max_seq_length": {"audio_features": 35 * 16000},
            "accum_grad_multiple_step": 1,
            "gradient_clip_norm": 1.0,
            "seed": seed,
            "torch_amp_options": {"dtype": "bfloat16"},
        }
        train_args = {
            "config": train_config,
            "network_module": network_modules[variant],
            "net_args": {"model_config_dict": asdict(model_config)},
            "debug": False,
            "post_config": {"num_workers_per_gpu": 8},
            "use_speed_perturbation": True,
        }
        train_job = training(training_name, train_data[seq_ordering], train_args, num_epochs=epochs, **default_returnn)
        trained[training_name] = train_job
        if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
            train_job.rqmt["cpu"] = 8
            train_job.hold()
            train_job.move_to_hpc = True
            train_job.rqmt["time"] = 96
            train_job.use_new_partition = True
            train_job.hpc_image = "t212"  # sis_itc_helper -> run_job.sh -i t212 (torch-2.12 image)

        eval_args = copy.deepcopy(train_args)
        eval_args["network_module"] = eval_network_module
        run_non_memristor_eval(
            training_name=training_name,
            train_job=train_job,
            train_args=eval_args,
            train_data=train_data[seq_ordering],
            rasr_config=as_training_rasr_config,
            greedy_config=as_training_greedy_decoder_config,
            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
            rasr_prior_scales=rasr_prior_scales,
            rasr_lm_scales=rasr_lm_scales,
            report_dict=report,
        )

    # reference: batch study int8_v17w8 512dim bs360 laplace radam (torch 2.4 image, eager)
    for variant in ["t212_eager", "t212_compiled"]:
        for dim in [512]:
            for seq_ordering in ["laplace:.1000"]:
                for batch_s in [360]:
                    _run(variant, dim, seq_ordering, batch_s)

    tk.register_report(
        "reports/lbs/v2/memristor_bpe_native_compile",
        partial(build_qat_report_v2, report),
        required=report,
        update_frequency=400,
    )
    return trained, report

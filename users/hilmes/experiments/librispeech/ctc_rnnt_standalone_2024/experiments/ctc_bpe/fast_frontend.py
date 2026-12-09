"""
fast_frontend study (2026-10-16): one 4-row comparison at 50 passes, 512 dim, v17 w8/a8, 360 s laplace, RAdam, seed 0.
  1 Baseline (4×)              native_compile t212_eager (re-created verbatim, hash HRKaKt5EuBk3)
  2 Baseline + speedups (4×)   native_compile t212_compiled (re-created verbatim, hash 4JBWVKqo1ktt)
  3 Model changes (4×)         rf4: RoPE, att. dropout 0, flash varlen, sub-compile, RF ConvSubsample frontend (1,2,2)
  4 Model changes (6×)         rf6: the same with time strides (1,3,2)
  3b Model changes, VGG (4×)   rope4: rf4 with the v17 VGG frontend (changes 1-4; rf4 vs rope4 isolates the frontend)
Rows 1-2 keep native_compile's names -> digital evals dedup; device evals (physical v6, no_outq) are new.
Rows 3-4: digital evals now; device evals need a memristor inference module for RoPE + RF frontend (follow-up).
Notes: observations/training_speed_rf_port_observations.md, observations/chains/fast_frontend_state.md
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
from .memristor import run_non_memristor_eval, run_memristor_cycle_eval
from .train_step_time_job import TrainStepTimeJob

# device recognitions: constants of fixed_recog.py
READOUT_NOISE = "physical"
NO_OUTQ = True
FAST_INFERENCE = True
LM_SCALE = 0.8
PRIOR_SCALE = 0.5
FORWARD_BATCH_SIZE = 3500000
DEVICE_CHIPS = 5
SEARCH_GPU = 48
SEARCH_GPU_STRICT = True
EXPECTED_TRAIN_HASHES = {"t212_eager": "HRKaKt5EuBk3", "t212_compiled": "4JBWVKqo1ktt"}
ROW_LABELS = {
    "t212_eager": "1 Baseline (4×)",
    "t212_compiled": "2 Baseline + speedups (4×)",
    "rf4": "3 Model changes (4×)",
    "rf6": "4 Model changes (6×)",
    "rope4": "3b Model changes, VGG frontend (4×)",
    "compiled_100p": "2b Baseline + speedups, 100p (4×)",
    "compiled_200p": "2c Baseline + speedups, 200p (4×)",
}
# HPC time rqmt (h) of the longer compiled rows: ~148 ms/step x 1195 steps/sub-epoch + evals
LONG_TIME_RQMT = {1000: 72, 2000: 132}


def _wer(value):
    from i6_core.util import instanciate_delayed

    try:
        return float(instanciate_delayed(copy.deepcopy(value)))
    except Exception:
        return None


def _other_wers(dic):
    return [w for w in (_wer(v) for k, v in (dic or {}).items() if "other" in k) if w is not None]


def _fast_frontend_report(rows):
    """the 4-row table: dev-other WERs, device LM mean ± std over chips, ms/step from the training logs"""
    import json

    lines = [
        "fast_frontend: 50 passes, 512 dim, v17 w8/a8, 360 s laplace, RAdam, seed 0; dev-other WER [%]",
        f"digital LM = best of the prior/LM grid; device = {READOUT_NOISE} readout (v6), no_outq={NO_OUTQ}, lm {LM_SCALE}"
        f" / prior {PRIOR_SCALE}, {DEVICE_CHIPS} chips (mean ± std)",
        "ms/step = median train-step 'total time' over all steps of sub-epochs >= 2 (sub-epoch 1 excluded: compile"
        " warm-up); H100 h = sum over all steps (train steps only, no evals/checkpointing)",
        "",
        f"{'row':<28} {'train job':<14} {'dig greedy':>10} {'dig LM':>7} {'device LM':>16} {'ms/step':>8} "
        f"{'speedup':>8} {'H100 h':>7}  GPU",
    ]
    stats = {}
    for row in rows:
        path = row["time_stats"].get_path() if row["time_stats"] is not None else None
        stats[row["key"]] = json.load(open(path)) if path and os.path.exists(path) else None
    ref = (stats.get("t212_eager") or {}).get("median_total_ms")
    for row in rows:
        st = stats[row["key"]] or {}
        if row["held"]:
            lines.append(f"{row['label']:<28} {row['hash']:<14} HELD (finished.run.1 missing / hash mismatch?)")
            continue
        gr = _other_wers(row["digital_greedy"])
        lm = _other_wers(row["digital"])
        dev = _other_wers(row["device"])
        gr_s = f"{gr[0]:.2f}" if gr else "-"
        lm_s = f"{min(lm):.2f}" if lm else "-"
        dev_s = f"{np.mean(dev):.2f} ± {np.std(dev):.2f} (n={len(dev)})" if dev else row.get("device_note", "-")
        ms = st.get("median_total_ms")
        ms_s = f"{ms:.0f}" if ms else "-"
        sp_s = f"{ref / ms:.2f}x" if ms and ref else "-"
        h_s = f"{st['train_step_hours_all_epochs']:.1f}" if st else "-"
        gpu_s = ",".join(st.get("gpus", [])) if st else "-"
        lines.append(
            f"{row['label']:<28} {row['hash']:<14} {gr_s:>10} {lm_s:>7} {dev_s:>16} {ms_s:>8} {sp_s:>8} {h_s:>7}  {gpu_s}"
        )
    return "\n".join(lines)



def bpe_ls960_1016_fast_frontend(seed: int = 0, check_only: bool = False):
    """
    :param check_only: build only the 4 trainings (no evals, no report); used by fast_frontend_hash_check.py
    :return: ({row key: train job}, {row key: train_args})
    """
    data_prefix = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
    native_prefix = data_prefix + "/native_compile"  # rows 1-2: native_compile names -> identical digital eval jobs
    prefix_name = data_prefix + "/fast_frontend"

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

    arpa_4gram_lm = get_4gram_binary_lm(prefix_name=native_prefix)  # noqa: F841 (kept as in the other studies)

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


    # rows 1-2: native_compile's training modules; rows 3-4: frozen fast module (eval module: no compile, SDPA)
    network_modules = {
        "t212_eager": "ctc.compiled_1007.memristor_v17_t212_eager_v1",
        "t212_compiled": "ctc.compiled_1007.memristor_v17_t212_compiled_v1",
        "compiled_long": "ctc.compiled_1007.memristor_v17_t212_compiled_v1",
        "rf": "ctc.compiled_1007.memristor_v17_fast_train_v1",
        "rope": "ctc.compiled_1007.memristor_v17_fast_train_v1",
    }
    eval_network_modules = {
        "t212_eager": "ctc.qat_0711.claude.memristor_v17_dynmic_prec",
        "t212_compiled": "ctc.qat_0711.claude.memristor_v17_dynmic_prec",
        "compiled_long": "ctc.qat_0711.claude.memristor_v17_dynmic_prec",
        "rf": "ctc.compiled_1007.memristor_v17_fast_eval_v1",
        "rope": "ctc.compiled_1007.memristor_v17_fast_eval_v1",
    }

    def _base_learning_rates(epochs):
        return (
            list(np.linspace(7e-6, 5e-4, (epochs // 2 - 20)))
            + list(np.linspace(5e-4, 5e-5, (epochs // 2 - 20)))
            + list(np.linspace(5e-5, 1e-7, 40))
        )

    radam_opts = {"class": "radam", "epsilon": 1e-12, "weight_decay": 1e-2, "decoupled_weight_decay": True}
    order_names = {"laplace:.1000": "laplace1000"}

    train_jobs = {}
    train_args_out = {}
    rows = []

    def _train_config(epochs, batch_s):
        return {
            "optimizer": copy.deepcopy(radam_opts),
            "learning_rates": _base_learning_rates(epochs),
            "batch_size": batch_s * 16000,
            "max_seq_length": {"audio_features": 35 * 16000},
            "accum_grad_multiple_step": 1,
            "gradient_clip_norm": 1.0,
            "seed": seed,
            "torch_amp_options": {"dtype": "bfloat16"},
        }

    def _run(row_key, kind, dim, seq_ordering, batch_s, epochs=500, rf_strides=None):
        """one row: training (+ digital evals, device evals, step timing); epochs are sub-epochs"""
        model_config = _make_int8_model_config(dim)
        train_config = _train_config(epochs, batch_s)
        net_args = {"model_config_dict": asdict(model_config)}
        suffix = f"_{epochs // 10}eps_{dim}dim_w8_a8_bs{batch_s}_{order_names[seq_ordering]}_radam_seed_{seed}"
        if kind == "rf":
            model_config.att_weights_dropout = 0.0  # flash varlen has no attention dropout
            net_args = {
                "model_config_dict": asdict(model_config),
                "fast_opts": {
                    "att": "rope_varlen", "compile": "sub", "nosync": True, "frontend": "rf",
                    "rf_strides": tuple(rf_strides),
                },
            }
            sub_factor = int(np.prod(rf_strides))  # time subsampling; the (1,2) pool is over frequency only
            training_name = prefix_name + "/" + network_modules[kind] + f"_rope_varlen_rf{sub_factor}x" + suffix
        elif kind == "rope":
            model_config.att_weights_dropout = 0.0  # flash varlen has no attention dropout
            net_args = {
                "model_config_dict": asdict(model_config),
                "fast_opts": {"att": "rope_varlen", "compile": "sub", "nosync": True, "frontend": "vgg"},
            }
            training_name = prefix_name + "/" + network_modules[kind] + "_rope_varlen_vgg4x" + suffix
        elif kind == "compiled_long":  # row 2 recipe at 100p / 200p, new names under fast_frontend/
            training_name = prefix_name + "/" + network_modules[kind] + suffix
        else:
            training_name = native_prefix + "/" + network_modules[kind] + suffix
        train_args = {
            "config": train_config,
            "network_module": network_modules[kind],
            "net_args": net_args,
            "debug": False,
            "post_config": {"num_workers_per_gpu": 8},
            "use_speed_perturbation": True,
        }
        train_job = training(training_name, train_data[seq_ordering], train_args, num_epochs=epochs, **default_returnn)
        train_jobs[row_key] = train_job
        train_args_out[row_key] = train_args
        job_hash = train_job._sis_id().split(".")[-1]
        finished = os.path.exists(f"{train_job._sis_path()}/finished.run.1")
        held = False
        if kind in ["rf", "rope", "compiled_long"]:
            if not finished:  # = native_compile's HPC block
                train_job.rqmt["cpu"] = 8
                train_job.hold()
                train_job.move_to_hpc = True
                train_job.rqmt["time"] = LONG_TIME_RQMT[epochs] if kind == "compiled_long" else 96
                train_job.use_new_partition = True
                train_job.hpc_image = "t212"
        else:
            if job_hash != EXPECTED_TRAIN_HASHES[row_key]:
                print(f"fast_frontend: {row_key} hash {job_hash} != expected {EXPECTED_TRAIN_HASHES[row_key]}")
                held = True
            if not finished:
                train_job.hold()  # hash guard: native_compile owns (and runs) this training
                held = held or job_hash != EXPECTED_TRAIN_HASHES[row_key]
        row = dict(key=row_key, label=ROW_LABELS[row_key], hash=job_hash, held=held, digital={}, digital_greedy={},
                   device={}, time_stats=None)
        rows.append(row)
        if check_only or held:
            return
        row["time_stats"] = TrainStepTimeJob(train_job.out_learning_rates, exclude_epochs=1).out_stats

        eval_args = copy.deepcopy(train_args)
        eval_args["network_module"] = eval_network_modules[kind]
        report = {}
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
        row["digital"] = report[training_name]
        row["digital_greedy"] = report[training_name + "_greedy"]

        if kind in ["rf", "rope"]:
            row["device_note"] = "follow-up (RoPE/RF memristor module)"
            return
        device_report = {}
        device_name = prefix_name + "/" + network_modules[kind] + suffix + f"_{READOUT_NOISE}"
        run_memristor_cycle_eval(
            train_job=train_job,
            train_data=train_data[seq_ordering],
            train_config=train_config,
            model_config=model_config,
            recog_name_prefix=device_name,
            rasr_config=rasr_config_memristor,
            greedy_config=greedy_decoder_memristor,
            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
            prior_scales=[PRIOR_SCALE],
            lm_scales=[LM_SCALE],
            batch_size=FORWARD_BATCH_SIZE,
            max_runs=DEVICE_CHIPS,
            report_dict=device_report,
            prior_network_module=eval_network_modules[kind],
            recog_network_module=eval_network_modules[kind],
            recog_model_config_class=None,
            search_gpu=SEARCH_GPU,
            search_gpu_strict=SEARCH_GPU_STRICT,
            fast_inference=FAST_INFERENCE,
            no_outq=NO_OUTQ,
            readout_noise=READOUT_NOISE,
        )
        # row["device"] = {k: v for k, v in device_report.items() if not k.endswith("_greedy")}
        for k, v in device_report.items():  # {recog name: {chip/dev-other: WER}}, unwrap as in fixed_recog
            if not k.endswith("_greedy"):
                row["device"] = v

    for row_key, kind in [("t212_eager", "t212_eager"), ("t212_compiled", "t212_compiled")]:
        for dim in [512]:
            for seq_ordering in ["laplace:.1000"]:
                for batch_s in [360]:
                    _run(row_key, kind, dim, seq_ordering, batch_s)
    for epochs in [1000, 2000]:  # 2b/2c: compile only, longer (user 2026-10-29)
        for dim in [512]:
            for seq_ordering in ["laplace:.1000"]:
                for batch_s in [360]:
                    _run(f"compiled_{epochs // 10}p", "compiled_long", dim, seq_ordering, batch_s, epochs=epochs)
    for rf_strides in [(1, 2, 2), (1, 3, 2)]:
        for dim in [512]:
            for seq_ordering in ["laplace:.1000"]:
                for batch_s in [360]:
                    _run(f"rf{int(np.prod(rf_strides))}", "rf", dim, seq_ordering, batch_s, rf_strides=rf_strides)
    for dim in [512]:  # 3b: changes 1-4 with the VGG frontend
        for seq_ordering in ["laplace:.1000"]:
            for batch_s in [360]:
                _run("rope4", "rope", dim, seq_ordering, batch_s)

    if not check_only:
        required = {}
        for row in rows:
            for part in ["digital", "digital_greedy", "device"]:
                for k, v in row[part].items():
                    required[f"{row['key']}/{part}/{k}"] = v
            if row["time_stats"] is not None:  # else TrainStepTimeJob never runs
                required[f"{row['key']}/time_stats"] = row["time_stats"]
        tk.register_report(
            "reports/lbs/v2/memristor_bpe_fast_frontend",
            partial(_fast_frontend_report, rows),
            required=required,
            update_frequency=400,
        )
    return train_jobs, train_args_out

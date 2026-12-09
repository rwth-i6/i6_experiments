"""
Long / deep trainings and noise finetuning (2026-11-05), follow-up of the noise_ft group in fixed_recog.py:
1. longer and weaker unifbit finetunes of the v10 300p base, 2. 16 layers at 200p (compiled v17) + unifbit,
3. weight / observer ranges of finished checkpoints (why does long training collapse on device?).

Eval constants come from fixed_recog.py, so the rows are comparable with its table. Finished trainings are re-used
through rows_out; reference rows keep their fixed_recog names and dedup. Check: long_noise_test.py (same directory).
State / notes: observations/chains/long_noise_state.md
"""
from sisyphus import tk

import json
import os
from dataclasses import asdict, replace
from functools import partial
from typing import cast

import numpy as np

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream
from i6_experiments.users.hilmes.tools.checkpoint_ranges import CheckpointRangeStatsJob
from i6_experiments.users.hilmes.tools.checkpoint_transforms import RetightenWeightObserversJob

from ...data.common import DatasetSettings, build_test_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...default_tools import RETURNN_EXE, MINI_RETURNN_ROOT
from ...default_tools_t212 import MINI_RETURNN_ROOT_C737
from ...lm import get_arpa_lm_config
from ...pipeline import training

from ..ctc_phon.tune_eval import eval_model
from .memristor import run_memristor_cycle_eval
from .greedy_breakdown import wire_greedy_breakdown
from .fixed_recog import (
    bpe_ls960_1015_fixed_recog,
    _wer,
    BASE_PREFIX,
    CHIPS_LARGE_DIM,
    CHIPS_SMALL_DIM,
    FAST_INFERENCE,
    FORWARD_BATCH_SIZE,
    LM_SCALE,
    NO_OUTQ,
    PREFIX_NAME as FIXED_RECOG_PREFIX,
    PRIOR_SCALE,
    READOUT_NOISE,
    SEARCH_GPU,
    SEARCH_GPU_STRICT,
)
from .train_step_time_job import TrainStepTimeJob
from .device_scaling import _CheckpointTrainJob

PREFIX_NAME = BASE_PREFIX + "/long_noise"
# drop "deep_long" to submit the 300p finetunes first (they need no new base)
# ACTIVE_STEPS = ("noise_length", "deep_long")  # pre-2026-11-19
ACTIVE_STEPS = ("noise_length", "deep_long", "retighten")
# step 4 (2026-11-19): device_scaling E2 transform on the step 1 + 2 checkpoints; physical only like the rest
RETIGHTEN_GROUPS = ("noise_length", "deep_long")

# ---- step 1: finetunes of the v10 300p base ----
NOISE_LENGTH_BASE = "length/w8_300p"
NOISE_AMPLITUDES = [0.1, 0.05]
NOISE_FT_EPOCH_LIST = [250, 500, 1000]  # sub-epochs: +25p, +50p, +100p
# HPC hours; TyFRwQRQDh4p took ~27 h for +25p (0.26-0.34 s/step)
NOISE_FT_TIME_H = {250: 36, 500: 72, 1000: 144}

# ---- step 2: deeper + longer on the compile path ----
DEEP_NUM_LAYERS = 16
DEEP_EPOCHS = 2000  # sub-epochs = 200p
DEEP_TIME_H = 180  # 2c (12 layers, 200p) ~120 h x 16/12 + margin
DEEP_FT_EPOCHS = 250
DEEP_FT_AMPLITUDE = 0.1
DEEP_FT_TIME_H = 48
NETWORK_MODULE_COMPILED = "ctc.compiled_1007.memristor_v17_t212_compiled_v1"

# ---- step 3: checkpoints of the range comparison, in table order: (name, fixed_recog row, final sub-epoch) ----
RANGE_CHECKPOINTS = [
    ("w8 50p", "length/w8_50p", 500),
    ("w8 100p", "width/w8_512", 1000),
    ("w8 200p", "length/w8_200p", 2000),
    ("w8 300p", "length/w8_300p", 3000),
    ("w8 200p + unifbit0.1", "noise_ft/length_w8_200p_unifbit0.1_ep1", 250),
    ("w8 200p + nonoise", "noise_ft/length_w8_200p_nonoise", 250),
    ("w8 300p + unifbit0.1", "noise_ft/length_w8_300p_unifbit0.1_ep1", 250),
    ("w8 300p + nonoise", "noise_ft/length_w8_300p_nonoise", 250),
    ("w8 16 layers 100p", "depth/w8_16lay", 1000),
]

# hash guards: re-built recipes must give the finished / queued jobs
EXPECTED_HASHES = {
    "noise_length/unifbit0.1_250": "TyFRwQRQDh4p",
    "guard/compiled_12lay_2000": "9n356cw6hwgO",
}
GROUP_TITLES = {
    "reference": "references (fixed_recog rows)",
    "noise_length": "step 1: unifbit finetunes of the v10 300p base",
    "deep_long": "step 2: 16 layers, 200p, compiled v17",
    "retighten": "step 4: steps 1 + 2 with weight observers re-tightened to max |w| (gap vs the tight digital)",
}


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


def _long_noise_report(rows, ranges_table):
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
        f"long + deep + noise: readout_noise={READOUT_NOISE}, no_outq={NO_OUTQ}, lm {LM_SCALE} / prior {PRIOR_SCALE}, "
        f"batch {FORWARD_BATCH_SIZE}, dev-other WER",
    ]
    header = (
        f"{'row':<38} {'train job':<14} {'dig LM':>7} {'dig gr':>7}  {'device LM':<26} {'device greedy':<26} "
        f"{'gap LM':>6} {'ms/step':>8}"
    )
    current_group = None
    for row in rows:
        if row["group"] != current_group:
            current_group = row["group"]
            lines += ["", f"## {GROUP_TITLES[current_group]}", header]
        dig_lm, dig_lm_s = _single(row["digital"])
        _, dig_gr_s = _single(row["digital_greedy"])
        dev_lm, dev_lm_s = _stats(row["device"])
        _, dev_gr_s = _stats(row["device_greedy"])
        gap = f"{dev_lm - dig_lm:6.2f}" if dev_lm is not None and dig_lm is not None else "     -"
        ms_s = "-"
        if row["time_stats"] is not None and os.path.exists(row["time_stats"].get_path()):
            with open(row["time_stats"].get_path()) as f:
                ms_s = f"{json.load(f)['median_total_ms']:.0f}"
        lines.append(
            f"{row['label']:<38} {row['hash']:<14} {dig_lm_s:>7} {dig_gr_s:>7}  {dev_lm_s:<26} {dev_gr_s:<26} {gap} {ms_s:>8}"
        )
    lines += ["", "", "## step 3: weight and observer ranges", ""]
    if os.path.exists(ranges_table.get_path()):
        with open(ranges_table.get_path()) as f:
            lines.append(f.read())
    else:
        lines.append("(pending)")
    return "\n".join(lines)


def bpe_ls960_1105_long_noise(check_only: bool = False):
    """
    :param check_only: build only the trainings (no evals, no report); used by long_noise_test.py
    :return: ({row key: train job}, {row key: row dict}, {fixed_recog row key: train job})
    """
    from ...pytorch_networks.ctc.qat_0711.memristor_v15_cfg import UniformBitNoiseConfig

    fixed_rows = {}
    fixed_jobs = bpe_ls960_1015_fixed_recog(check_only=True, rows_out=fixed_rows)

    train_settings = DatasetSettings(
        preemphasis=0.97,
        peak_normalization=True,
        train_partition_epoch=10,
        train_seq_ordering="laplace:.1000",
    )
    # dataset-build prefix identical to fixed_recog (hash dedup); only the aliases differ
    train_data = build_bpe_training_datasets(
        prefix=BASE_PREFIX, librispeech_key="train-other-960", bpe_size=128, settings=train_settings, use_postfix=False
    )
    label_datastream_bpe128 = cast(LabelDatastream, train_data.datastreams["labels"])
    vocab_size_without_blank = label_datastream_bpe128.vocab_size
    dev_dataset_tuples = {"dev-other": build_test_dataset(dataset_key="dev-other", settings=train_settings)}

    # ---- decoder configs (as in fixed_recog) ----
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

    digital_rasr_configs = {False: _rasr_decoder_config(False, False), True: _rasr_decoder_config(True, False)}
    device_rasr_config = _rasr_decoder_config(True, True)
    digital_greedy_config = GreedyDecoderConfig(returnn_vocab=label_datastream_bpe128.vocab, turn_off_quant="leave_as_is")
    device_greedy_config = GreedyDecoderConfig(returnn_vocab=label_datastream_bpe128.vocab, turn_off_quant=False)

    # ---- row builders ----
    def _unifbit_finetune(template, amplitude, finetune_epochs, name, preload=None):
        """fixed_recog noise_ft row with another amplitude / length / base; template = its unifbit row"""
        noise_cfg = UniformBitNoiseConfig(bit_amplitude=amplitude, start_epoch=1)
        model_config = replace(template["model_config"], weight_noise=noise_cfg)
        train_config = dict(template["train_config"])
        train_config["learning_rates"] = _finetune_learning_rates(finetune_epochs)
        if preload is not None:
            train_config["preload_from_files"] = {"model": preload}
        return {
            **template,
            "name": name,
            "epochs": finetune_epochs,
            "train_config": train_config,
            "train_args": {
                **template["train_args"],
                "config": train_config,
                "net_args": {"model_config_dict": asdict(model_config)},
            },
            "digital_train_args": {**template["digital_train_args"], "config": train_config},
        }

    def _compiled_v17(num_layers, epochs):
        """fast_frontend compiled_long recipe (rows 2b / 2c) with another depth; evals on the plain v17 module"""
        template = fixed_rows["v17_50p/w8_512"]
        model_config = replace(template["model_config"], num_layers=num_layers)
        train_config = dict(template["train_config"])
        train_config["learning_rates"] = _base_learning_rates(epochs)
        train_args = {
            **template["train_args"],
            "config": train_config,
            "network_module": NETWORK_MODULE_COMPILED,
            "net_args": {"model_config_dict": asdict(model_config)},
        }
        return {
            **template,
            "name": f"{NETWORK_MODULE_COMPILED}_{epochs // 10}eps_{num_layers}lay_512dim_w8_a8_bs360_laplace1000_radam_seed_0",
            "num_layers": num_layers,
            "epochs": epochs,
            "model_config": model_config,
            "train_config": train_config,
            "train_args": train_args,
            "digital_train_args": {**train_args, "network_module": template["recog_module"]},
        }

    def _move_to_hpc(train_job, cpu, time_h, image=None):
        if os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
            return
        train_job.rqmt["cpu"] = cpu
        train_job.rqmt["time"] = time_h
        train_job.hold()  # no local submission; sis_itc_helper moves it
        train_job.move_to_hpc = True
        train_job.use_new_partition = True
        if image is not None:
            train_job.hpc_image = image

    # ---- rows ----
    train_jobs = {}
    built_rows = {}
    rows = []
    flat_report = {}
    trained = []  # (row key, group, label, is_v15) in table order, for step 4

    search_jobs = {}  # collector for the breakdown jobs (not hashed)

    def _attach_evals(row, training_name, train_job, report_row, is_v15):
        digital_args = row.get("digital_train_args", row["train_args"])
        report_row["digital"] = eval_model(
            training_name=training_name + ("_without_noise" if is_v15 else ""),
            train_job=train_job,
            train_args=digital_args,
            train_data=train_data,
            decoder_config=digital_rasr_configs[row["digital_nostats"]],
            dev_dataset_tuples=dev_dataset_tuples,
            result_dict={},
            decoder_module="ctc.decoder.rasr_ctc_v1",
            prior_scales=[PRIOR_SCALE],
            lm_scales=[LM_SCALE],
            prior_args=digital_args if is_v15 else None,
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
        # greedy vs LM error breakdown (CPU only)
        wire_greedy_breakdown(
            search_jobs,
            out_name=training_name + f"/greedy_breakdown_{READOUT_NOISE}",
            digital_lm_name=training_name + ("_without_noise" if is_v15 else ""),
            digital_greedy_name=training_name + "/greedy",
            device_prefix=training_name + f"_{READOUT_NOISE}" + ("_no_outq" if NO_OUTQ else ""),
            epoch=row["epochs"],
            cycles=CHIPS_SMALL_DIM if row["dim"] <= 512 else CHIPS_LARGE_DIM,
            reference_corpus=dev_dataset_tuples["dev-other"][1],
            lm_scale=LM_SCALE,
            prior_scale=PRIOR_SCALE,
        )

    def _new_report_row(group, label, job_hash):
        report_row = dict(group=group, label=label, hash=job_hash, digital={}, digital_greedy={},
                          device={}, device_greedy={}, time_stats=None)
        rows.append(report_row)
        return report_row

    def _add_reference(row_key, label):
        """finished fixed_recog row: same name + evals as there, so nothing new runs"""
        row, train_job = fixed_rows[row_key], fixed_jobs[row_key]
        report_row = _new_report_row("reference", label, train_job._sis_id().split(".")[-1])
        if not check_only:
            group = row_key.split("/")[0]
            _attach_evals(row, FIXED_RECOG_PREFIX + "/" + group + "/" + row["name"], train_job, report_row,
                          is_v15=group == "noise_ft")

    def _add_training(row_key, group, label, row, cpu, time_h, is_v15, image=None, returnn_root=MINI_RETURNN_ROOT):
        training_name = PREFIX_NAME + "/" + group + "/" + row["name"]
        train_job = training(training_name, train_data, row["train_args"], num_epochs=row["epochs"],
                             returnn_exe=RETURNN_EXE, returnn_root=returnn_root)
        job_hash = train_job._sis_id().split(".")[-1]
        expected = EXPECTED_HASHES.get(row_key)
        if expected is not None and job_hash != expected:
            raise AssertionError(f"long_noise: {row_key} hash {job_hash} != expected {expected}")
        _move_to_hpc(train_job, cpu, time_h, image)
        train_jobs[row_key] = train_job
        built_rows[row_key] = row
        trained.append((row_key, group, label, is_v15))
        report_row = _new_report_row(group, label, job_hash)
        if not check_only:
            _attach_evals(row, training_name, train_job, report_row, is_v15)
        return train_job, report_row

    _add_reference("noise_ft/length_w8_200p_unifbit0.1_ep1", "w8 200p + unifbit0.1 +25p")
    _add_reference("noise_ft/depth_w8_16lay_unifbit0.1_ep1", "w8 16 layers 100p + unifbit0.1 +25p")
    _add_reference(NOISE_LENGTH_BASE, "w8 300p, no finetune")

    if "noise_length" in ACTIVE_STEPS:
        template = fixed_rows["noise_ft/length_w8_300p_unifbit0.1_ep1"]
        for amplitude in NOISE_AMPLITUDES:
            for finetune_epochs in NOISE_FT_EPOCH_LIST:
                name = (
                    "ctc.qat_0711.memristor_v15" + f"_{finetune_epochs // 10}eps_from300eps_12lay_512dim_w8_a8"
                    f"_noise_unifbit{amplitude}_ep1_seed_0"
                )
                row = _unifbit_finetune(template, amplitude, finetune_epochs, name)
                _add_training(f"noise_length/unifbit{amplitude}_{finetune_epochs}", "noise_length",
                              f"300p + unifbit{amplitude} +{finetune_epochs // 10}p", row,
                              cpu=12, time_h=NOISE_FT_TIME_H[finetune_epochs], is_v15=True)

    if "deep_long" in ACTIVE_STEPS:
        for num_layers in [DEEP_NUM_LAYERS]:
            for epochs in [DEEP_EPOCHS]:
                base_row = _compiled_v17(num_layers, epochs)
                base_job, base_report = _add_training(
                    f"deep_long/{num_layers}lay_{epochs}", "deep_long", f"{num_layers} layers {epochs // 10}p compiled",
                    base_row, cpu=8, time_h=DEEP_TIME_H, is_v15=False, image="t212", returnn_root=MINI_RETURNN_ROOT_C737,
                )
                if not check_only:
                    base_report["time_stats"] = TrainStepTimeJob(base_job.out_learning_rates, exclude_epochs=1).out_stats
                    flat_report["time_stats/deep_long"] = base_report["time_stats"]
                for amplitude in [DEEP_FT_AMPLITUDE]:
                    for finetune_epochs in [DEEP_FT_EPOCHS]:
                        name = (
                            "ctc.qat_0711.memristor_v15" + f"_{finetune_epochs // 10}eps_from{epochs // 10}eps_compiled"
                            f"_{num_layers}lay_512dim_w8_a8_noise_unifbit{amplitude}_ep1_seed_0"
                        )
                        preload = {
                            "filename": base_job.out_checkpoints[epochs],
                            "init_for_train": True,
                            "ignore_missing": False,
                        }
                        row = _unifbit_finetune(fixed_rows["noise_ft/depth_w8_16lay_unifbit0.1_ep1"], amplitude,
                                                finetune_epochs, name, preload=preload)
                        _add_training(f"deep_long/{num_layers}lay_{epochs}_unifbit{amplitude}_{finetune_epochs}", "deep_long",
                                      f"{num_layers} layers {epochs // 10}p + unifbit{amplitude} +{finetune_epochs // 10}p",
                                      row, cpu=12, time_h=DEEP_FT_TIME_H, is_v15=True)

    # ---- step 4: re-tightened weight observers (transform of the final checkpoint, evals as steps 1-2) ----
    if "retighten" in ACTIVE_STEPS:
        for row_key, group, label, is_v15 in [t for t in trained if t[1] in RETIGHTEN_GROUPS]:
            row, train_job = built_rows[row_key], train_jobs[row_key]
            transform_job = RetightenWeightObserversJob(train_job.out_checkpoints[row["epochs"]])
            transform_job.add_alias(PREFIX_NAME + "/retighten/" + row["name"] + "/transform")
            report_row = _new_report_row("retighten", label + ", tight", train_job._sis_id().split(".")[-1])
            if not check_only:
                tight_job = _CheckpointTrainJob(train_job, row["epochs"], transform_job.out_checkpoint)
                _attach_evals(row, PREFIX_NAME + "/retighten/" + row["name"], tight_job, report_row, is_v15)

    if check_only:
        guard_row = _compiled_v17(12, 2000)
        guard_job = training(PREFIX_NAME + "/guard/" + guard_row["name"], train_data, guard_row["train_args"], num_epochs=2000,
                             returnn_exe=RETURNN_EXE, returnn_root=MINI_RETURNN_ROOT_C737)
        guard_hash = guard_job._sis_id().split(".")[-1]
        if guard_hash != EXPECTED_HASHES["guard/compiled_12lay_2000"]:
            raise AssertionError(f"long_noise: compiled recipe hash {guard_hash} != 2c")
        return train_jobs, built_rows, fixed_jobs

    # ---- step 3 ----
    range_job = CheckpointRangeStatsJob(
        checkpoints={name: fixed_jobs[key].out_checkpoints[epoch] for name, key, epoch in RANGE_CHECKPOINTS},
        weight_bits={name: 8 for name, _, _ in RANGE_CHECKPOINTS},
    )
    range_job.add_alias(PREFIX_NAME + "/checkpoint_ranges")
    tk.register_output(PREFIX_NAME + "/checkpoint_ranges.txt", range_job.out_table)

    tk.register_report(
        "reports/lbs/v2/memristor_bpe_long_noise",
        partial(_long_noise_report, rows, range_job.out_table),
        required=flat_report,
        update_frequency=400,
    )
    return train_jobs, built_rows, fixed_jobs

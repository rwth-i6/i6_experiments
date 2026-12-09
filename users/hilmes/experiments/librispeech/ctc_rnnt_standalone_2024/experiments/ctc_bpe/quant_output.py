"""
Quantized output layer on the memristor (2026-12-01): the final linear (512 -> 185, BPE 128 = 184 labels + blank) quantized in training and
mapped onto the crossbar in recognition; until now every BPE device row kept a float output layer.

1. scratch: v10 100p 12x512 trainings with quantize_output=True: w8, w4, w4 body + 8-bit output.
2. noise_ft: the noise study's v15 unifbit 0.1 +25p finetune on each scratch model (output quantized throughout).
3. retrofit: the same finetune from the float-output v10 100p bases (w8, w4); QuantizeOutputInitJob keeps the
   trained output weights and adds fresh observers, so the preload stays strict.
References = the float-output twins in fixed_recog (width/w{8,4}_512 and noise/v15_unifbit0.1_w{8,4}).
Modules: claude/memristor_v{10,11,15}_qout{,8}_v1 (fixes of the untested v10/v11/v15 quantize_output device path,
see claude/qout_v1.py). Eval constants from fixed_recog; physical + legacy readout. All trainings on HPC.
Check: quant_output_test.py (same directory). State / notes: observations/chains/quant_output_state.md
"""
from sisyphus import tk

import copy
import os
from dataclasses import asdict, replace
from functools import partial
from typing import cast

import numpy as np

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream
from i6_experiments.users.hilmes.tools.checkpoint_transforms import QuantizeOutputInitJob

from ...data.common import DatasetSettings, build_test_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...default_tools import RETURNN_EXE, MINI_RETURNN_ROOT
from ...lm import get_arpa_lm_config
from ...pipeline import training

from ..ctc_phon.tune_eval import eval_model
from .memristor import run_memristor_cycle_eval, READOUT_NOISE_PIN
from .fixed_recog import (
    bpe_ls960_1015_fixed_recog,
    _wer,
    BASE_PREFIX,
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

PREFIX_NAME = BASE_PREFIX + "/quant_output"
ACTIVE_STEPS = ("scratch", "noise_ft", "retrofit")
READOUTS = [READOUT_NOISE, "legacy"]
assert READOUTS[0] == "physical"

# (body bits, output bits); output bits None = body bits
SCRATCH_ARMS = [(8, None), (4, None), (4, 8)]
RETROFIT_BITS = [8, 4]
SCRATCH_EPOCHS = 1000  # sub-epochs = 100 passes, as the float-output twins
FINETUNE_EPOCHS = 250  # sub-epochs = 25 passes, the noise study's finetune length
UNIFBIT_AMPLITUDE = 0.1
# HPC hours: b4JUc3ZKBZ4S (v10 100p 512 w8) took 104 h on c23g; TyFRwQRQDh4p ~27 h for +25p
SCRATCH_TIME_H = 130
FINETUNE_TIME_H = 36

NET = "ctc.qat_0711.claude."
GROUP_TITLES = {
    "reference": "references: float output layer (fixed_recog rows)",
    "scratch": "1. from scratch, 100p, output quantized",
    "noise_ft": "2. + unifbit 0.1 +25p finetune (output quantized throughout)",
    "retrofit": "3. float-output 100p base + unifbit 0.1 +25p finetune with quantized output",
}
REFERENCE_ROWS = [
    ("width/w8_512", "w8 100p, float output", False),
    ("width/w4_512", "w4 100p, float output", False),
    ("noise/v15_unifbit0.1_w8", "w8 100p + unifbit 0.1 +25p, float output", True),
    ("noise/v15_unifbit0.1_w4", "w4 100p + unifbit 0.1 +25p, float output", True),
]


def _qout_suffix(output_bits):
    return "qout" if output_bits is None else f"qout{output_bits}"


def _finetune_learning_rates(num_finetune_epochs):
    return (
        list(np.linspace(7e-6, 1e-4, num_finetune_epochs // 2))
        + list(np.linspace(1e-4, 1e-7, num_finetune_epochs // 2))
    )


def _flat_values(dic):
    flat = {}
    for key, value in (dic or {}).items():
        flat.update(value if isinstance(value, dict) else {key: value})
    return [w for w in (_wer(v) for k, v in flat.items() if "other" in k) if w is not None]


def _quant_output_report(rows):
    def _stats(dic):
        vals = _flat_values(dic)
        if not vals:
            return None, "pending"
        mean = float(np.mean(vals))
        return mean, f"{mean:5.2f} ({min(vals):.2f}-{max(vals):.2f}, n={len(vals)})"

    def _single(dic):
        vals = _flat_values(dic)
        return (vals[0], f"{vals[0]:5.2f}") if vals else (None, "pending")

    lines = [
        f"quantized output layer: no_outq={NO_OUTQ}, LM = lm {LM_SCALE} / prior {PRIOR_SCALE}, greedy = no LM, "
        f"batch {FORWARD_BATCH_SIZE}, {CHIPS_SMALL_DIM} chips, dev-other WER",
    ]
    header = (
        f"{'row':<52} {'readout':<9} {'train job':<14} {'dig LM':>7} {'dig gr':>7}  {'device LM':<26} "
        f"{'device greedy':<26} {'gap LM':>7}"
    )
    current_group = None
    for row in rows:
        if row["group"] != current_group:
            current_group = row["group"]
            lines += ["", f"## {GROUP_TITLES[current_group]}", header]
        dig_lm, dig_lm_s = _single(row["digital"])
        _, dig_gr_s = _single(row["digital_greedy"])
        for readout in READOUTS:
            dev_lm, dev_lm_s = _stats(row["device"].get(readout))
            _, dev_gr_s = _stats(row["device_greedy"].get(readout))
            gap = f"{dev_lm - dig_lm:7.2f}" if dev_lm is not None and dig_lm is not None else "pending"
            lines.append(
                f"{row['label']:<52} {readout:<9} {row['hash']:<14} {dig_lm_s:>7} {dig_gr_s:>7}  {dev_lm_s:<26} "
                f"{dev_gr_s:<26} {gap:>7}"
            )
    return "\n".join(lines)


def bpe_ls960_1201_quant_output(check_only: bool = False):
    """
    :param check_only: build only the trainings (no evals, no report); used by quant_output_test.py
    :return: ({row key: train job}, {row key: row dict}, {fixed_recog row key: train job})
    """
    from ...pytorch_networks.ctc.qat_0711.memristor_v11_cfg import QuantModelTrainConfigV11
    from ...pytorch_networks.ctc.qat_0711.memristor_v15_cfg import QuantModelTrainConfigV15, UniformBitNoiseConfig

    fixed_rows = {}
    fixed_jobs = bpe_ls960_1015_fixed_recog(check_only=True, rows_out=fixed_rows)

    train_settings = DatasetSettings(
        preemphasis=0.97,
        peak_normalization=True,
        train_partition_epoch=10,
        train_seq_ordering="laplace:.1000",
    )
    # dataset-build prefixes identical to fixed_recog (hash dedup); only the aliases differ
    train_data_by_prefix = {}

    def _train_data(prefix):
        if prefix not in train_data_by_prefix:
            train_data_by_prefix[prefix] = build_bpe_training_datasets(
                prefix=prefix, librispeech_key="train-other-960", bpe_size=128, settings=train_settings,
                use_postfix=False,
            )
        return train_data_by_prefix[prefix]

    label_datastream_bpe128 = cast(LabelDatastream, _train_data(BASE_PREFIX).datastreams["labels"])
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

    # ---- row builders (templates = the float-output fixed_recog rows) ----
    def _scratch_row(weight_bit, output_bits):
        """fixed_recog width/w8_512 recipe (v10 100p 12x512) with quantize_output=True"""
        template = fixed_rows["width/w8_512"]
        model_config = replace(template["model_config"], quantize_output=True, weight_bit_prec=weight_bit)
        suffix = _qout_suffix(output_bits)
        train_module, recog_module = NET + f"memristor_v10_{suffix}_v1", NET + f"memristor_v11_{suffix}_v1"
        train_args = {
            **template["train_args"],
            "network_module": train_module,
            "net_args": {"model_config_dict": asdict(model_config)},
        }
        return {
            **template,
            "name": train_module + f"_{SCRATCH_EPOCHS // 10}eps_12lay_512dim_w{weight_bit}_a8_seed_0",
            "epochs": SCRATCH_EPOCHS,
            "model_config": model_config,
            "train_args": train_args,
            "prior_module": train_module,
            "recog_module": recog_module,
            "recog_config_class": QuantModelTrainConfigV11,
        }

    def _noise_ft_row(weight_bit, output_bits, preload_checkpoint, origin):
        """fixed_recog noise/v15_unifbit0.1_w8 recipe (v15, unifbit 0.1, +25p) with quantize_output=True"""
        template = fixed_rows["noise/v15_unifbit0.1_w8"]
        recog_config = replace(template["model_config"], quantize_output=True, weight_bit_prec=weight_bit)
        assert recog_config.weight_noise is None and isinstance(recog_config, QuantModelTrainConfigV15)
        noise_cfg = UniformBitNoiseConfig(bit_amplitude=UNIFBIT_AMPLITUDE, start_epoch=1)
        train_model_config = replace(recog_config, weight_noise=noise_cfg)
        train_config = copy.deepcopy(template["train_config"])
        train_config["learning_rates"] = _finetune_learning_rates(FINETUNE_EPOCHS)
        train_config["preload_from_files"] = {
            "model": {"filename": preload_checkpoint, "init_for_train": True, "ignore_missing": False}
        }
        module = NET + f"memristor_v15_{_qout_suffix(output_bits)}_v1"
        train_args = {
            **template["train_args"],
            "config": train_config,
            "network_module": module,
            "net_args": {"model_config_dict": asdict(train_model_config)},
        }
        return {
            **template,
            "name": module + f"_{FINETUNE_EPOCHS // 10}eps_{origin}_512dim_w{weight_bit}_a8_noise_unifbit"
                             f"{UNIFBIT_AMPLITUDE}_ep1_seed_0",
            "epochs": FINETUNE_EPOCHS,
            "train_config": train_config,
            "model_config": recog_config,
            "train_args": train_args,
            "digital_train_args": {**train_args, "net_args": {"model_config_dict": asdict(recog_config)}},
            "prior_module": module,
            "recog_module": module,
            "recog_config_class": QuantModelTrainConfigV15,
        }

    def _move_to_hpc(train_job, time_h):
        if os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
            return
        train_job.rqmt["cpu"] = 12
        train_job.rqmt["time"] = time_h
        train_job.hold()  # no local submission; sis_itc_helper moves it
        train_job.move_to_hpc = True
        train_job.use_new_partition = True

    # ---- evals ----
    train_jobs = {}
    built_rows = {}
    rows = []
    flat_report = {}

    def _new_report_row(group, label, job_hash):
        report_row = dict(group=group, label=label, hash=job_hash, digital={}, digital_greedy={},
                          device={}, device_greedy={})
        rows.append(report_row)
        return report_row

    def _attach_evals(row, training_name, train_job, train_data, report_row, is_v15):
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
        )
        flat_report[training_name] = report_row["digital"]
        flat_report[training_name + "_greedy"] = report_row["digital_greedy"]
        for readout in READOUTS:
            row_report = {}
            run_memristor_cycle_eval(
                train_job=train_job,
                train_data=train_data,
                train_config=row["train_config"],
                model_config=row["model_config"],
                recog_name_prefix=training_name + f"_{readout}",
                rasr_config=device_rasr_config,
                greedy_config=device_greedy_config,
                dev_dataset_tuples=dev_dataset_tuples,
                prior_scales=[PRIOR_SCALE],
                lm_scales=[LM_SCALE],
                batch_size=FORWARD_BATCH_SIZE,
                max_runs=CHIPS_SMALL_DIM,
                report_dict=row_report,
                prior_network_module=row["prior_module"],
                recog_network_module=row["recog_module"],
                recog_model_config_class=row["recog_config_class"],
                search_gpu=SEARCH_GPU,
                search_gpu_strict=SEARCH_GPU_STRICT,
                fast_inference=FAST_INFERENCE,
                no_outq=NO_OUTQ,
                readout_noise=readout,
                # legacy constants on the same pin as physical (as size_law / device_scaling)
                synaptogen_pin=READOUT_NOISE_PIN if readout == "legacy" else None,
            )
            for key, res in row_report.items():
                target = report_row["device_greedy" if key.endswith("_greedy") else "device"]
                target.setdefault(readout, {})[key] = res
                flat_report[key] = res

    def _add_training(row_key, group, label, row, time_h, is_v15):
        training_name = PREFIX_NAME + "/" + group + "/" + row["name"]
        train_data = _train_data(row["data_prefix"])
        train_job = training(training_name, train_data, row["train_args"], num_epochs=row["epochs"],
                             returnn_exe=RETURNN_EXE, returnn_root=MINI_RETURNN_ROOT)
        _move_to_hpc(train_job, time_h)
        train_jobs[row_key] = train_job
        built_rows[row_key] = row
        report_row = _new_report_row(group, label, train_job._sis_id().split(".")[-1])
        if not check_only:
            _attach_evals(row, training_name, train_job, train_data, report_row, is_v15)
        return train_job

    # ---- references: same names + evals as fixed_recog (physical dedups; legacy dedups with size_law where run) ----
    for row_key, label, is_v15 in REFERENCE_ROWS:
        row, train_job = fixed_rows[row_key], fixed_jobs[row_key]
        report_row = _new_report_row("reference", label, train_job._sis_id().split(".")[-1])
        if not check_only:
            group = row_key.split("/")[0]
            _attach_evals(row, FIXED_RECOG_PREFIX + "/" + group + "/" + row["name"], train_job,
                          _train_data(row["data_prefix"]), report_row, is_v15)

    scratch_jobs = {}
    if "scratch" in ACTIVE_STEPS:
        for weight_bit, output_bits in SCRATCH_ARMS:
            out_label = "" if output_bits is None else f", {output_bits}-bit output"
            row = _scratch_row(weight_bit, output_bits)
            scratch_jobs[(weight_bit, output_bits)] = _add_training(
                f"scratch/w{weight_bit}_{_qout_suffix(output_bits)}", "scratch",
                f"w{weight_bit} 100p{out_label}", row, SCRATCH_TIME_H, is_v15=False,
            )

    if "noise_ft" in ACTIVE_STEPS:
        for weight_bit, output_bits in SCRATCH_ARMS:
            out_label = "" if output_bits is None else f", {output_bits}-bit output"
            base_job = scratch_jobs[(weight_bit, output_bits)]
            row = _noise_ft_row(weight_bit, output_bits, base_job.out_checkpoints[SCRATCH_EPOCHS], "from100eps_qout")
            _add_training(f"noise_ft/w{weight_bit}_{_qout_suffix(output_bits)}", "noise_ft",
                          f"w{weight_bit} 100p{out_label} + unifbit {UNIFBIT_AMPLITUDE} +25p", row,
                          FINETUNE_TIME_H, is_v15=True)

    if "retrofit" in ACTIVE_STEPS:
        for weight_bit in RETROFIT_BITS:
            base_key = f"width/w{weight_bit}_512"
            init_job = QuantizeOutputInitJob(fixed_jobs[base_key].out_checkpoints[fixed_rows[base_key]["epochs"]])
            init_job.add_alias(PREFIX_NAME + f"/retrofit/w{weight_bit}_init")
            row = _noise_ft_row(weight_bit, None, init_job.out_checkpoint, "from100eps_float")
            _add_training(f"retrofit/w{weight_bit}", "retrofit",
                          f"w{weight_bit} 100p float + unifbit {UNIFBIT_AMPLITUDE} +25p, output quantized", row,
                          FINETUNE_TIME_H, is_v15=True)

    if not check_only:
        tk.register_report(
            "reports/lbs/v2/memristor_bpe_quant_output",
            partial(_quant_output_report, rows),
            required=flat_report,
            update_frequency=400,
        )
    return train_jobs, built_rows, fixed_jobs

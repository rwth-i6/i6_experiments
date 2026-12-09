"""
Tests of the device scaling hypotheses (2026-11-09, observations/device_scaling_hypotheses.md section 4):
E1 sensitivity curves (digital greedy under device-sized weight noise, all scalar fixed_recog checkpoints),
E2 weight observers re-tightened at conversion, E3 Gaussian weight noise as device surrogate,
E5 training with weight observers that track the weights, E6 real seeds (random_seed + dataset seed offset).

Eval constants come from fixed_recog.py; reference rows keep their fixed_recog names and dedup.
Check: device_scaling_test.py (same directory). State / notes: observations/chains/device_scaling_state.md
"""
from sisyphus import tk

import json
import os
from dataclasses import asdict, replace
from functools import partial
from typing import cast

import numpy as np

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream
from i6_experiments.users.hilmes.tools.checkpoint_transforms import GaussianWeightNoiseJob, RetightenWeightObserversJob

from ...data.common import DatasetSettings, build_test_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...default_tools import RETURNN_EXE, MINI_RETURNN_ROOT
from ...default_tools_t212 import MINI_RETURNN_ROOT_C737
from ...lm import get_arpa_lm_config
from ...pipeline import training

from ..ctc_phon.tune_eval import eval_model
from .memristor import run_memristor_cycle_eval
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
from .memristor import READOUT_NOISE_PIN
from .train_step_time_job import TrainStepTimeJob

PREFIX_NAME = BASE_PREFIX + "/device_scaling"
# drop steps to run in waves; trainings: track_obs (1 x ~49 H100 h), seeds (2 x ~49 H100 h)
ACTIVE_STEPS = ("sensitivity", "retighten", "gauss", "track_obs", "seeds")

# ---- E1: sensitivity (greedy, digital), one GPU forward job per checkpoint ----
SENSITIVITY_ROWS = [
    "width/w8_384", "width/w8_512", "width/w8_768", "width/w8_1024", "width/w8_1536", "width/w4_512", "width/w4_1024",
    "depth/w8_14lay", "depth/w8_16lay",
    "length/w8_50p", "length/w8_200p", "length/w8_300p", "length/w4_200p", "length/w4_300p",
    "v17_50p/w8_512", "v17_50p/w8_1024",
    "noise/v15_unifbit0.1_w8",
] + [
    f"noise_ft/{base}_{variant}"
    for base in ["length_w8_300p", "length_w8_200p", "length_w4_300p", "width_w8_1024", "width_w8_1536", "depth_w8_16lay"]
    for variant in ["unifbit0.1_ep1", "nonoise"]
]
SENSITIVITY_SCALES = [0.5, 1.0, 1.5, 2.0]  # x device sigma (0.033 x observer range)
SENSITIVITY_DRAWS = 3
# no search_gpu: tune_eval routes any search_gpu to the 48 GB queue; default GPU rqmt + balancer instead

# ---- E2: re-tightened weight observers (digital + device) ----
RETIGHTEN_ROWS = [
    "length/w8_300p", "length/w8_200p", "length/w4_300p", "width/w8_1536", "noise_ft/length_w8_300p_unifbit0.1_ep1",
]
# memory always-legacy-and-physical-arms; legacy also runs on the untouched references (new jobs, ~3 L40S h per row)
RETIGHTEN_READOUTS = ["physical", "legacy"]

# ---- E3: Gaussian weight noise as device surrogate (digital only, w8) ----
GAUSS_ROWS = ["length/w8_50p", "length/w8_300p", "width/w8_1536"]
GAUSS_REL_SIGMA = 0.033
GAUSS_SEEDS = [0, 1, 2]

# ---- E5 / E6: 2b recipe (compiled v17, 12 layers 512 w8 100p) ----
COMPILED_EPOCHS = 1000
COMPILED_TIME_H = 72  # fast_frontend LONG_TIME_RQMT[1000]
NETWORK_MODULE_COMPILED = "ctc.compiled_1007.memristor_v17_t212_compiled_v1"
NETWORK_MODULE_TRACK = "ctc.compiled_1007.memristor_v17_t212_compiled_trackobs_v1"
# random_seed and train dataset random_seed_offset; dataset seed = epoch + offset, so offsets are far apart
SEEDS = [1, 2]
SEED_OFFSET_STEP = 1000

EXPECTED_HASHES = {"seeds/2b": "hz7QpciO3iuA"}
GROUP_TITLES = {
    "retighten": "E2: weight observers re-tightened to max |w| (orig = same checkpoint untouched)",
    "gauss": "E3: digital recognition with N(0, 0.033 x observer range) weight noise vs device",
    "trained": "E5 / E6: compiled v17 12 layers 512 w8 100p",
}


def _base_learning_rates(epochs):
    return (
        list(np.linspace(7e-6, 5e-4, (epochs // 2 - 20)))
        + list(np.linspace(5e-4, 5e-5, (epochs // 2 - 20)))
        + list(np.linspace(5e-5, 1e-7, 40))
    )


class _CheckpointTrainJob:
    """duck type of the training for eval_model / run_memristor_cycle_eval: only the final checkpoint replaced"""

    def __init__(self, train_job, epoch, checkpoint):
        assert train_job.returnn_config.post_config["num_epochs"] == epoch, (train_job, epoch)
        self.returnn_config = train_job.returnn_config
        self.out_checkpoints = {epoch: checkpoint}


def _values(dic):
    # device dicts are {cycle_0: {per-chip key: wer}} (2026-11-19 fix: they always showed pending)
    flat = {}
    for k, v in (dic or {}).items():
        flat.update(v if isinstance(v, dict) else {k: v})
    return [w for w in (_wer(v) for k, v in flat.items() if "other" in k) if w is not None]
    # return [w for w in (_wer(v) for k, v in (dic or {}).items() if "other" in k) if w is not None]


def _mean_s(dic, width=24):
    vals = _values(dic)
    if not vals:
        return f"{'pending':<{width}}", None
    mean = float(np.mean(vals))
    text = f"{mean:5.2f} ({min(vals):.2f}-{max(vals):.2f}, n={len(vals)})" if len(vals) > 1 else f"{mean:5.2f}"
    return f"{text:<{width}}", mean


def _device_scaling_report(sensitivity_rows, retighten_rows, gauss_rows, trained_rows):
    lines = [
        f"device scaling tests: device = readout {READOUT_NOISE} unless stated, no_outq={NO_OUTQ}, LM = lm {LM_SCALE} / "
        f"prior {PRIOR_SCALE}, greedy = no LM, dev-other WER; device columns = mean (min-max over chips)",
        "",
        "## E1: digital greedy under device-sized weight noise (sigma = c x 0.033 x observer range, 3 draws)",
        "greedy sclite = clean digital greedy (search_out.py); per c: own greedy WER mean over draws / KL per frame",
        "",
        f"{'row':<44} {'greedy sclite':>13} {'greedy own':>10} " + " ".join(f"{'c=' + str(c):>16}" for c in SENSITIVITY_SCALES),
    ]
    for row in sensitivity_rows:
        sclite_s, _ = _mean_s(row["clean"], width=13)
        path = row["json"]
        if path is not None and os.path.exists(path.get_path()):
            with open(path.get_path()) as f:
                result = json.load(f)
            own = f"{result['clean_wer']:10.2f}"
            cells = []
            for c in SENSITIVITY_SCALES:
                stats = result["by_scale"][str(c)]
                cells.append(f"{stats['wer']:6.2f} / {stats['kl_per_frame']:.3f}".rjust(16))
            lines.append(f"{row['label']:<44} {sclite_s:>13} {own} " + " ".join(cells))
        else:
            lines.append(f"{row['label']:<44} {sclite_s:>13} {'pending':>10} " + " ".join(f"{'pending':>16}" for _ in SENSITIVITY_SCALES))

    lines += ["", f"## {GROUP_TITLES['retighten']}",
              f"{'row':<40} {'readout':<9} {'ckpt':<6} {'digital LM':<11} {'digital greedy':<15} {'device LM':<24} "
              f"{'device greedy':<24} {'gap LM':>7}"]
    for row in retighten_rows:
        dig_lm_s, dig_lm = _mean_s(row["digital"], width=11)
        dig_gr_s, _ = _mean_s(row["digital_greedy"], width=15)
        dev_lm_s, dev_lm = _mean_s(row["device"])
        dev_gr_s, _ = _mean_s(row["device_greedy"])
        gap = f"{dev_lm - dig_lm:7.2f}" if dev_lm is not None and dig_lm is not None else f"{'pending':>7}"
        lines.append(f"{row['label']:<40} {row['readout']:<9} {row['ckpt']:<6} {dig_lm_s} {dig_gr_s} {dev_lm_s} {dev_gr_s} {gap}")

    lines += ["", f"## {GROUP_TITLES['gauss']}",
              "digital rows with noise: mean (min-max) over the 3 noise draws; prior from the noisy checkpoint",
              f"{'row':<26} {'clean LM':<9} {'gauss LM':<24} {'device LM':<24} {'clean greedy':<13} {'gauss greedy':<24} {'device greedy':<24}"]
    for row in gauss_rows:
        merged_lm = {f"{i}/dev-other": v for i, d in enumerate(row["gauss"]) for v in d.values()}
        merged_gr = {f"{i}/dev-other": v for i, d in enumerate(row["gauss_greedy"]) for v in d.values()}
        lines.append(
            f"{row['label']:<26} {_mean_s(row['digital'], 9)[0]} {_mean_s(merged_lm)[0]} {_mean_s(row['device'])[0]} "
            f"{_mean_s(row['digital_greedy'], 13)[0]} {_mean_s(merged_gr)[0]} {_mean_s(row['device_greedy'])[0]}"
        )

    lines += ["", f"## {GROUP_TITLES['trained']}",
              f"{'row':<34} {'train job':<14} {'digital LM':<11} {'digital greedy':<15} {'device LM':<24} {'device greedy':<24} "
              f"{'gap LM':>7} {'ms/step':>8}"]
    for row in trained_rows:
        dig_lm_s, dig_lm = _mean_s(row["digital"], width=11)
        dig_gr_s, _ = _mean_s(row["digital_greedy"], width=15)
        dev_lm_s, dev_lm = _mean_s(row["device"])
        dev_gr_s, _ = _mean_s(row["device_greedy"])
        gap = f"{dev_lm - dig_lm:7.2f}" if dev_lm is not None and dig_lm is not None else f"{'pending':>7}"
        ms_s = "pending"
        if row["time_stats"] is not None and os.path.exists(row["time_stats"].get_path()):
            with open(row["time_stats"].get_path()) as f:
                ms_s = f"{json.load(f)['median_total_ms']:.0f}"
        lines.append(f"{row['label']:<34} {row['hash']:<14} {dig_lm_s} {dig_gr_s} {dev_lm_s} {dev_gr_s} {gap} {ms_s:>8}")
    return "\n".join(lines)


def bpe_ls960_1109_device_scaling(check_only: bool = False):
    """
    :param check_only: build only the trainings + checkpoint transforms (no evals, no report); used by device_scaling_test.py
    :return: (train_jobs {key: job}, built_rows {key: row}, fixed_jobs, transform_jobs {key: job})
    """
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
    from ...pytorch_networks.ctc.decoder.greedy_sensitivity_v1 import DecoderConfig as SensitivityDecoderConfig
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
    sensitivity_config = SensitivityDecoderConfig(
        returnn_vocab=label_datastream_bpe128.vocab,
        reference_bliss=dev_dataset_tuples["dev-other"][1],
        noise_scales=SENSITIVITY_SCALES,
        num_draws=SENSITIVITY_DRAWS,
    )

    flat_report = {}

    def _is_v15(row_key):
        return row_key.split("/")[0] in ("noise", "noise_ft")

    def _digital_evals(row, training_name, train_job, is_v15, with_greedy=True):
        digital_args = row.get("digital_train_args", row["train_args"])
        lm = eval_model(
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
        greedy = {}
        if with_greedy:
            greedy = eval_model(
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
        flat_report[training_name] = lm
        flat_report[training_name + "_greedy"] = greedy
        return lm, greedy

    def _device_evals(row, training_name, train_job, readout):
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
            max_runs=CHIPS_SMALL_DIM if row["dim"] <= 512 else CHIPS_LARGE_DIM,
            report_dict=row_report,
            prior_network_module=row["prior_module"],
            recog_network_module=row["recog_module"],
            recog_model_config_class=row["recog_config_class"],
            search_gpu=SEARCH_GPU,
            search_gpu_strict=SEARCH_GPU_STRICT,
            fast_inference=FAST_INFERENCE,
            no_outq=NO_OUTQ,
            readout_noise=readout,
            # legacy constants on the same pin as physical (only the readout model differs)
            synaptogen_pin=READOUT_NOISE_PIN if readout == "legacy" else None,
        )
        device, device_greedy = {}, {}
        for key, res in row_report.items():
            (device_greedy if key.endswith("_greedy") else device)[key] = res
            flat_report[key] = res
        return device, device_greedy

    def _fixed_name(row_key):
        return FIXED_RECOG_PREFIX + "/" + row_key.split("/")[0] + "/" + fixed_rows[row_key]["name"]

    def _final_checkpoint(row_key):
        return fixed_jobs[row_key].out_checkpoints[fixed_rows[row_key]["epochs"]]

    def _sensitivity(row, training_name, train_job, label):
        collector = {}
        clean = eval_model(
            training_name=training_name,
            train_job=train_job,
            train_args=row.get("digital_train_args", row["train_args"]),
            train_data=train_data,
            decoder_config=sensitivity_config,
            dev_dataset_tuples=dev_dataset_tuples,
            result_dict={},
            decoder_module="ctc.decoder.greedy_sensitivity_v1",
            prior_scales=[0.0],
            lm_scales=[0.0],
            use_gpu=True,
            extra_forward_config={"batch_size": FORWARD_BATCH_SIZE},
            import_memristor=True,
            run_rasr=False,
            run_best_4=False,
            run_best=False,
            with_prior=False,
            additional_search_output_files=["sensitivity.json"],
            search_output_collector=collector,
        )
        flat_report[training_name] = clean
        flat_report[training_name + "/sensitivity.json"] = collector["sensitivity.json"]
        return dict(label=label, clean=clean, json=collector["sensitivity.json"])

    # ---- transforms (also built in check_only) ----
    transform_jobs = {}
    for row_key in RETIGHTEN_ROWS:
        job = RetightenWeightObserversJob(_final_checkpoint(row_key))
        job.add_alias(PREFIX_NAME + "/retighten/" + row_key.replace("/", "_") + "/transform")
        transform_jobs[f"retighten/{row_key}"] = job
    for row_key in GAUSS_ROWS:
        for seed in GAUSS_SEEDS:
            job = GaussianWeightNoiseJob(_final_checkpoint(row_key), rel_sigma=GAUSS_REL_SIGMA, seed=seed)
            job.add_alias(PREFIX_NAME + f"/gauss/{row_key.replace('/', '_')}_seed{seed}/transform")
            transform_jobs[f"gauss/{row_key}/{seed}"] = job

    # ---- E5 / E6 trainings ----
    train_jobs, built_rows = {}, {}

    def _compiled_v17(network_module, name_suffix, seed=None):
        """fast_frontend compiled_long recipe (row 2b) at 100p; evals on the plain v17 module"""
        template = fixed_rows["v17_50p/w8_512"]
        train_config = dict(template["train_config"])
        train_config["learning_rates"] = _base_learning_rates(COMPILED_EPOCHS)
        if seed is not None:
            train_config["random_seed"] = seed
        train_args = {
            **template["train_args"],
            "config": train_config,
            "network_module": network_module,
            "net_args": {"model_config_dict": asdict(template["model_config"])},
        }
        return {
            **template,
            "name": f"{network_module}_{COMPILED_EPOCHS // 10}eps_12lay_512dim_w8_a8_bs360_laplace1000_radam{name_suffix}_seed_0",
            "epochs": COMPILED_EPOCHS,
            "train_config": train_config,
            "train_args": train_args,
            "digital_train_args": {**train_args, "network_module": template["recog_module"]},
        }

    def _seed_train_data(seed):
        settings = replace(train_settings, train_additional_options={"random_seed_offset": SEED_OFFSET_STEP * seed})
        return build_bpe_training_datasets(
            prefix=BASE_PREFIX, librispeech_key="train-other-960", bpe_size=128, settings=settings, use_postfix=False
        )

    def _add_training(row_key, row, data):
        training_name = PREFIX_NAME + "/" + row_key.split("/")[0] + "/" + row["name"]
        train_job = training(training_name, data, row["train_args"], num_epochs=row["epochs"],
                             returnn_exe=RETURNN_EXE, returnn_root=MINI_RETURNN_ROOT_C737)
        expected = EXPECTED_HASHES.get(row_key)
        job_hash = train_job._sis_id().split(".")[-1]
        if expected is not None and job_hash != expected:
            raise AssertionError(f"device_scaling: {row_key} hash {job_hash} != expected {expected}")
        if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
            train_job.rqmt["cpu"] = 8
            train_job.rqmt["time"] = COMPILED_TIME_H
            train_job.hold()  # no local submission; sis_itc_helper moves it (2b: already in its HPC chain)
            train_job.move_to_hpc = True
            train_job.use_new_partition = True
            train_job.hpc_image = "t212"
        train_jobs[row_key] = train_job
        built_rows[row_key] = row
        return training_name, train_job

    trained_specs = []  # (row key, label, row, train data)
    if "seeds" in ACTIVE_STEPS:
        trained_specs.append(("seeds/2b", "2b (random_seed 42, offset 0)", _compiled_v17(NETWORK_MODULE_COMPILED, ""), train_data))
        for seed in SEEDS:
            trained_specs.append((
                f"seeds/rseed{seed}", f"random_seed {seed}, offset {SEED_OFFSET_STEP * seed}",
                _compiled_v17(NETWORK_MODULE_COMPILED, f"_rseed{seed}_dataoff{SEED_OFFSET_STEP * seed}", seed=seed),
                _seed_train_data(seed),
            ))
    if "track_obs" in ACTIVE_STEPS:
        trained_specs.append(("track_obs/w8_512", "tracking weight observers", _compiled_v17(NETWORK_MODULE_TRACK, ""), train_data))
    trained_names = {}
    for row_key, label, row, data in trained_specs:
        trained_names[row_key] = (label,) + _add_training(row_key, row, data)

    if check_only:
        return train_jobs, built_rows, fixed_jobs, transform_jobs

    # ---- E1 ----
    sensitivity_rows = []
    if "sensitivity" in ACTIVE_STEPS:
        for row_key in SENSITIVITY_ROWS:
            sensitivity_rows.append(_sensitivity(
                fixed_rows[row_key], PREFIX_NAME + "/sensitivity/" + row_key.replace("/", "_"), fixed_jobs[row_key], row_key,
            ))
        for row_key, (label, training_name, train_job) in trained_names.items():
            sensitivity_rows.append(_sensitivity(
                built_rows[row_key], PREFIX_NAME + "/sensitivity/" + row_key.replace("/", "_"), train_job, row_key,
            ))

    # ---- E2 ----
    retighten_rows = []
    if "retighten" in ACTIVE_STEPS:
        for row_key in RETIGHTEN_ROWS:
            row, is_v15 = fixed_rows[row_key], _is_v15(row_key)
            tight_job = _CheckpointTrainJob(fixed_jobs[row_key], row["epochs"],
                                            transform_jobs[f"retighten/{row_key}"].out_checkpoint)
            tight_name = PREFIX_NAME + "/retighten/" + row_key.replace("/", "_")
            orig_digital = _digital_evals(row, _fixed_name(row_key), fixed_jobs[row_key], is_v15)
            tight_digital = _digital_evals(row, tight_name, tight_job, is_v15)
            for readout in RETIGHTEN_READOUTS:
                for ckpt, name, job, digital in [("orig", _fixed_name(row_key), fixed_jobs[row_key], orig_digital),
                                                 ("tight", tight_name, tight_job, tight_digital)]:
                    device, device_greedy = _device_evals(row, name, job, readout)
                    retighten_rows.append(dict(label=row_key, readout=readout, ckpt=ckpt, digital=digital[0],
                                               digital_greedy=digital[1], device=device, device_greedy=device_greedy))

    # ---- E3 ----
    gauss_rows = []
    if "gauss" in ACTIVE_STEPS:
        for row_key in GAUSS_ROWS:
            row, is_v15 = fixed_rows[row_key], _is_v15(row_key)
            digital, digital_greedy = _digital_evals(row, _fixed_name(row_key), fixed_jobs[row_key], is_v15)
            device, device_greedy = _device_evals(row, _fixed_name(row_key), fixed_jobs[row_key], READOUT_NOISE)
            gauss, gauss_greedy = [], []
            for seed in GAUSS_SEEDS:
                noisy_job = _CheckpointTrainJob(fixed_jobs[row_key], row["epochs"],
                                                transform_jobs[f"gauss/{row_key}/{seed}"].out_checkpoint)
                lm, greedy = _digital_evals(row, PREFIX_NAME + f"/gauss/{row_key.replace('/', '_')}_seed{seed}", noisy_job, is_v15)
                gauss.append(lm)
                gauss_greedy.append(greedy)
            gauss_rows.append(dict(label=row_key, digital=digital, digital_greedy=digital_greedy, device=device,
                                   device_greedy=device_greedy, gauss=gauss, gauss_greedy=gauss_greedy))

    # ---- E5 / E6 evals ----
    trained_rows = []
    for row_key, (label, training_name, train_job) in trained_names.items():
        row = built_rows[row_key]
        digital, digital_greedy = _digital_evals(row, training_name, train_job, is_v15=False)
        device, device_greedy = _device_evals(row, training_name, train_job, READOUT_NOISE)
        time_stats = TrainStepTimeJob(train_job.out_learning_rates, exclude_epochs=1).out_stats
        flat_report[f"time_stats/{row_key}"] = time_stats
        trained_rows.append(dict(label=f"{row_key}: {label}", hash=train_job._sis_id().split(".")[-1], digital=digital,
                                 digital_greedy=digital_greedy, device=device, device_greedy=device_greedy,
                                 time_stats=time_stats))

    tk.register_report(
        "reports/lbs/v2/memristor_bpe_device_scaling",
        partial(_device_scaling_report, sensitivity_rows, retighten_rows, gauss_rows, trained_rows),
        required=flat_report,
        update_frequency=400,
    )
    return train_jobs, built_rows, fixed_jobs, transform_jobs

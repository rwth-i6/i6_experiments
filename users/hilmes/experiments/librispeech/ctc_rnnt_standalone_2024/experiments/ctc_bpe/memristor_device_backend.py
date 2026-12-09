"""
Device-backend comparison on LBS (2026-11-03): the same finished trainings recognised on the Synaptogen cell
model and on the measured W/WOx/PCMO and Ta/WOx/PCMO device pools (synaptogen_ml.empirical, pulse-count readout).

Recognition only. Trainings are re-used from fixed_recog.py (re-created verbatim there, rows_out), the priors stay
on their original modules; the conversions use the v18 network modules (claude/memristor_v18_device_backend*, cfg
field device_spec) on the SynaptogenML pin new_v9 (default_tools.py). Every device arm gets its own conversion
jobs; the readout arms of one device share them. Synaptogen on v18 with device_spec "synaptogen" is the v17 code
path (backend=None), so it is the reference of the measured devices on identical modules and pin.
State / notes: observations/chains/device_backend_state.md
"""
from sisyphus import tk

import copy
import os
from functools import partial
from typing import cast

import numpy as np

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream

from ...data.common import DatasetSettings, build_test_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...lm import get_arpa_lm_config
from ...report import build_qat_report_v2

from ..ctc_phon.tune_eval import eval_model
from .memristor import run_memristor_cycle_eval
from .fixed_recog import bpe_ls960_1015_fixed_recog, BASE_PREFIX

# ---- settings (one block; change before the first manager run) ----
# readout arms per device: Synaptogen both noise constants; pulse-count arrays have no legacy constants (off / physical)
READOUT_ARMS = {"synaptogen": ["legacy", "physical"], "w_pcmo": ["off", "physical"], "ta_pcmo": ["off", "physical"]}
DEVICES = ["synaptogen", "w_pcmo", "ta_pcmo"]
# READOUT_BANDWIDTHS = [1e8]  # Hz, Johnson + shot noise bandwidth of the pulse-count arrays (sweep axis)
READOUT_BANDWIDTHS = [1e8, 1e7, 1e6]  # Hz, 2026-11-09: 10 / 1 MHz added for the physical arm (recognitions only)
CONVERSION_BANDWIDTH = 1e8  # spec used by the conversion job; bandwidth is readout-only, so one conversion serves all
# MODELS = ["v17_50p/w8_512", "v17_50p/w8_1024", "best/tile_u4_aggressive"]  # fixed_recog row keys, v17 lineage
# 2026-11-12: + v10 100p rows (per-layer observer, the base lineage of the per-tile finetunes): plain w4 and its w8 sibling
# MODELS = ["v17_50p/w8_512", "v17_50p/w8_1024", "best/tile_u4_aggressive", "width/w4_512", "width/w8_512"]  # pre-2026-11-16
# 2026-11-16: + uniform-bit-noise finetunes (v15, 25p from the v10 100p 512 bases) of the plain w4 / w8 models
MODELS = ["v17_50p/w8_512", "v17_50p/w8_1024", "best/tile_u4_aggressive", "width/w4_512", "width/w8_512",
          "noise/v15_unifbit0.1_w4", "noise/v15_unifbit0.1_w8"]
# per-model device list (default DEVICES); the v10 rows run on the measured devices only
# MODEL_DEVICES = {"width/w4_512": ["w_pcmo", "ta_pcmo"], "width/w8_512": ["w_pcmo", "ta_pcmo"]}  # pre-2026-11-16
MODEL_DEVICES = {key: ["w_pcmo", "ta_pcmo"] for key in
                 ("width/w4_512", "width/w8_512", "noise/v15_unifbit0.1_w4", "noise/v15_unifbit0.1_w8")}
# 2026-11-12: extra read voltages (default -0.2 V) on READ_VOLTAGE_MODELS; own conversions per voltage (currents change)
# READ_VOLTAGE_ARMS = {"w_pcmo": [-0.3, -0.4, -0.5]}  # device -> read voltages; W SET onset is about -0.85 V
# 2026-11-16: same voltages for Ta; note Ta SET onset is about -0.5 V, so -0.4 / -0.5 V reads may disturb the state
# READ_VOLTAGE_ARMS = {"w_pcmo": [-0.3, -0.4, -0.5], "ta_pcmo": [-0.3, -0.4, -0.5]}  # 2026-11-16 a.m.
# 2026-11-16: W extended to -0.8 V (pristine current climbs from -0.6 V on = forming of the off cells; SET onset -0.85 V)
# READ_VOLTAGE_ARMS = {"w_pcmo": [-0.3, -0.4, -0.5, -0.6, -0.7, -0.8], "ta_pcmo": [-0.3, -0.4, -0.5]}  # pre-2026-11-19
# 2026-11-19: + -0.1 V (lowest disturb; half the current, W off state at the instrument floor); appended = old order kept
READ_VOLTAGE_ARMS = {"w_pcmo": [-0.3, -0.4, -0.5, -0.6, -0.7, -0.8, -0.1], "ta_pcmo": [-0.3, -0.4, -0.5, -0.1]}
READ_VOLTAGE_MODELS = ["v17_50p/w8_512"]
# READ_VOLTAGE_READOUTS = ["physical"]  # pre-2026-11-16
READ_VOLTAGE_READOUTS = ["physical", "off"]  # off = same conversion, no readout noise: separates device spread from noise
READ_VOLTAGE_BANDWIDTH = 1e8  # Hz
# 2026-11-19: physical readout at further bandwidths on the read-voltage arms (recognitions on the same conversions)
# READ_VOLTAGE_EXTRA_BANDWIDTHS = {"w_pcmo": [1e7]}  # pre-2026-11-25
READ_VOLTAGE_EXTRA_BANDWIDTHS = {"w_pcmo": [1e7], "ta_pcmo": [1e7]}  # device -> Hz; Ta appended, W order kept
# 2026-11-19: amplitude-coded inputs as for Synaptogen (shared_poly: odd cubic of the median curves below 0.25 V,
# DAC window = read voltage) instead of pulse counts; needs pin new_v10, skipped while its commit is unset
AMPLITUDE_MODELS = ["v17_50p/w8_512"]
AMPLITUDE_DEVICES = ["w_pcmo", "ta_pcmo"]
AMPLITUDE_READOUTS = ["off"]  # the bandwidth-based readout noise exists for the pulse-count arrays only
AMPLITUDE_SPEC = {"representation": "shared_poly", "poly_degree": 3, "poly_fit_window": [0.0, 0.25], "poly_odd": True}
AMPLITUDE_CHIPS = 3
AMPLITUDE_PIN = "new_v10"
# 2026-11-30: read-voltage x readout-noise grid of the 8-bit v10 model and its noise finetune (LaTeX overview Table 5b):
# LM pass only, any GPU type (no L40S pin), deadline QOS; -0.2 V is rerun as the check against the L40S arms
GRID_MODELS = ["width/w8_512", "noise/v15_unifbit0.1_w8"]
GRID_DEVICES = ["w_pcmo", "ta_pcmo"]
GRID_VOLTAGES = [-0.2, -0.1, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8]
GRID_READOUTS = [(1e8, "off"), (1e6, "physical"), (1e7, "physical")]  # (bandwidth in Hz, readout arm)
# seed 0 samples the same chips as seed None (1000 * (seed or 0) + chip) but hashes differently: own conversions / searches
GRID_SPEC = {"seed": 0}
GRID_QOS = "hlt_deadline"  # slurm QOS of the grid jobs (read by settings.py via job.slurm_qos); None = default QOS
GRID_SEARCH_GPU_MEM = 11  # GB, no strict marker: the queue balancer may move the searches to any partition
GRID_SEARCH_TIME = 48  # h; the 11 GB nodes are slower (CPU search phase)
# 2026-11-30: amplitude-coded arms (as AMPLITUDE_*, noise off, -0.2 V) on the four models of overview Table 2b:
# 10 chips, LM pass only, any GPU type and deadline QOS like the grid (user decision: as fast as possible)
AMPLITUDE_LM_MODELS = ["width/w8_512", "noise/v15_unifbit0.1_w8", "width/w4_512", "noise/v15_unifbit0.1_w4"]
NO_OUTQ = True
FAST_INFERENCE = True
LM_SCALE = 0.8
PRIOR_SCALE = 0.5
FORWARD_BATCH_SIZE = 3500000
# CHIPS_SMALL_DIM = 5  # dim <= 512
# CHIPS_LARGE_DIM = 3  # dim > 512
CHIPS_SMALL_DIM = 10  # dim <= 512; raised from 5 on 2026-11-05, chips 1-5 keep their hashes
CHIPS_LARGE_DIM = 10  # dim > 512; raised from 3 on 2026-11-05
SEARCH_GPU = 48
SEARCH_GPU_STRICT = True
WITH_DIGITAL_REFERENCE = True  # same jobs as fixed_recog (dedup), for a self-contained table
SYNAPTOGEN_PIN = "new_v9"  # has synaptogen_ml.empirical; conversions run on it too (tune_eval whitelist)
NETWORK_MODULE_V18 = "ctc.qat_0711.claude.memristor_v18_device_backend"
PREFIX_NAME = BASE_PREFIX + "/device_backend"


def _wer(value):
    from i6_core.util import instanciate_delayed
    try:
        return float(instanciate_delayed(copy.deepcopy(value)))
    except Exception:
        return None


def _device_backend_report(rows, flat_report):
    """Per model: digital LM point, then one line per device arm with device LM / greedy mean (min-max, n) and gap."""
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
        f"device backends: pin {SYNAPTOGEN_PIN}, no_outq={NO_OUTQ}, lm {LM_SCALE} / prior {PRIOR_SCALE}, batch "
        f"{FORWARD_BATCH_SIZE}, dev-other WER; pulse-count readout at -0.2 V (arms _rvX: -X V), states LRS / pristine; "
        f"arms _amp: amplitude-coded inputs (pin {AMPLITUDE_PIN}, {AMPLITUDE_CHIPS} chips); arms _grid: any GPU type, LM only",
        "disclaimers: first-loop data only, pristine branch as off state, 76 / 12 devices reused across all cells, "
        "no cycle-to-cycle data, no retention / read disturb",
        "",
    ]
    header = f"{'arm':<30} {'device LM':<26} {'device greedy':<26} {'gap LM':>6}"
    for model_row in rows:
        dig_lm, dig_lm_s = _single(model_row["digital"])
        _, dig_gr_s = _single(model_row["digital_greedy"])
        lines += ["", f"## {model_row['label']} (train job {model_row['hash']}); digital LM {dig_lm_s}, greedy {dig_gr_s}", header]
        if model_row["held"]:
            lines.append("HELD (finished.run.1 missing, hash mismatch?)")
            continue
        for arm in model_row["arms"]:
            dev_lm, dev_lm_s = _stats(arm["device"])
            _, dev_gr_s = _stats(arm["device_greedy"])
            gap = f"{dev_lm - dig_lm:6.2f}" if dev_lm is not None and dig_lm is not None else "     -"
            lines.append(f"{arm['label']:<30} {dev_lm_s:<26} {dev_gr_s:<26} {gap}")
    lines += ["", "", "build_qat_report_v2 view:", ""]
    try:
        lines.append(build_qat_report_v2(flat_report))
    except Exception as e:  # the table above stays usable
        lines.append(f"(build_qat_report_v2 failed: {type(e).__name__}: {e})")
    return "\n".join(lines)


# def _device_spec_dict(device, readout_bandwidth=1e8, seed=None, read_voltage=-0.2):  # pre-2026-11-19
def _device_spec_dict(device, readout_bandwidth=1e8, seed=None, read_voltage=-0.2, extra=None):
    """synaptogen_ml.empirical.DeviceSpec.to_dict() written out: the manager imports the old recipe/synaptogen_ml
    checkout (no empirical package), the worker (pin new_v9) rebuilds the spec with DeviceSpec.from_dict(**)."""
    spec = {
        "device": device,  # "synaptogen" | "w_pcmo" | "ta_pcmo"
        # "read_voltage": -0.2,  # pre-2026-11-12: fixed
        "read_voltage": float(read_voltage),
        "on_state": "LRS",
        "off_state": "pristine",
        "representation": "pulse_count",
        "readout_bandwidth": float(readout_bandwidth),
        "seed": seed,  # conversion seed = 1000 * (seed or 0) + chip number (num_cycles)
        "device_indices": None,
        "jitter_sigma": 0.0,
        "pulses_full_scale": None,
    }
    spec.update(extra or {})  # keys only added for the amplitude arms, so the other specs keep their hashes
    return spec


def _arms(model_key):
    """(device, bandwidth, readout, read_voltage) of one model: the bandwidth arms at -0.2 V, then the read-voltage arms."""
    for device in MODEL_DEVICES.get(model_key, DEVICES):
        for bandwidth in (READOUT_BANDWIDTHS if device != "synaptogen" else [None]):
            for readout in READOUT_ARMS[device]:
                if readout == "off" and bandwidth not in (None, READOUT_BANDWIDTHS[0]):
                    continue  # noise off does not depend on the bandwidth
                yield device, bandwidth, readout, -0.2
    if model_key in READ_VOLTAGE_MODELS:
        for device, voltages in READ_VOLTAGE_ARMS.items():
            for read_voltage in voltages:
                for readout in READ_VOLTAGE_READOUTS:
                    yield device, READ_VOLTAGE_BANDWIDTH, readout, read_voltage
        for device, bandwidths in READ_VOLTAGE_EXTRA_BANDWIDTHS.items():  # after the old arms: their order is kept
            for read_voltage in READ_VOLTAGE_ARMS.get(device, []):
                for bandwidth in bandwidths:
                    yield device, bandwidth, "physical", read_voltage


def _amplitude_arms(model_key):
    """(device, readout) of the amplitude-coded arms at -0.2 V; empty while the new_v10 commit is unset."""
    from ...default_tools import TORCH_MEMRISTOR_PATH_v10_COMMIT
    if model_key not in AMPLITUDE_MODELS:
        return []
    if not TORCH_MEMRISTOR_PATH_v10_COMMIT:
        print(f"device_backend: amplitude arms of {model_key} skipped (TORCH_MEMRISTOR_PATH_v10_COMMIT unset)")
        return []
    return [(device, readout) for device in AMPLITUDE_DEVICES for readout in AMPLITUDE_READOUTS]


def _grid_arms(model_key):
    """(device, bandwidth, readout, read_voltage) of the 2026-11-30 voltage grid; voltage-major, -0.2 V first."""
    if model_key not in GRID_MODELS:
        return []
    return [(device, bandwidth, readout, read_voltage) for read_voltage in GRID_VOLTAGES for device in GRID_DEVICES
            for bandwidth, readout in GRID_READOUTS]


# def _mark_grid_jobs(search_jobs):  # pre-2026-11-30 p.m.: always any GPU
def _mark_grid_jobs(search_jobs, any_gpu=True):
    """Unhashed routing of searches and their conversion jobs: GRID_QOS; any_gpu: any partition + longer time limit."""
    for job in search_jobs.values():
        if not hasattr(job, "rqmt"):
            continue  # the collector also holds the prior file
        if any_gpu:
            job.rqmt["gpu_mem"] = GRID_SEARCH_GPU_MEM
            job.rqmt["time"] = max(job.rqmt.get("time", 0), GRID_SEARCH_TIME)
        job.slurm_qos = GRID_QOS
        for path in job._sis_inputs:  # the conversion job (CPU) is the creator of the converted checkpoint
            creator = getattr(path, "creator", None)
            if creator is not None and "converted_model.pt" in getattr(creator, "out_files", {}):
                creator.slurm_qos = GRID_QOS


def _v18_model_config(model_config, cfg_class):
    """v10 rows train with QuantModelTrainConfigV8 (weight_noise_func/values/start_epoch, no pos-enc converter);
    the v18 recognition config needs the v16+ fields instead. v16/v17 configs pass through unchanged."""
    if hasattr(model_config, "weight_noise"):
        # if True: return model_config  # pre-2026-11-16: every v15+ config passed through
        if type(model_config).__name__ != "QuantModelTrainConfigV15":
            return model_config
        # v15 ignores module_list like v10 (block default; noise-finetune checkpoints verified 2026-11-16)
        model_config = copy.deepcopy(model_config)
        model_config.module_list = ["ff", "mhsa", "conv", "ff"]
        return model_config
    d = dict(model_config.__dict__)
    for key in ("weight_noise_func", "weight_noise_values", "weight_noise_start_epoch"):
        assert d.pop(key) is None, f"{key} set, not a plain v10 row"
    # v10 ignores module_list and builds the block default ["ff", "mhsa", "conv", "ff"] (memristor_v8_cfg); v18 honours
    # module_list, so the checkpoint order is set explicitly (verified on the w4_512 / v17 w8_512 state dicts, 2026-11-12)
    assert d["module_scales"] == [0.5, 1.0, 1.0, 0.5], d["module_scales"]
    d["module_list"] = ["ff", "mhsa", "conv", "ff"]
    return cfg_class(**d, pos_enc_converter_hardware_settings=None, weight_noise=None, weight_dropout=0.0, weight_pruning=None)


def bpe_ls960_1103_device_backend():
    from ...pytorch_networks.ctc.qat_0711.claude.memristor_v18_device_backend_cfg import QuantModelTrainConfigV18

    rows = {}
    train_jobs = bpe_ls960_1015_fixed_recog(check_only=True, rows_out=rows)

    train_settings = DatasetSettings(
        preemphasis=0.97,
        peak_normalization=True,
        train_partition_epoch=10,
        train_seq_ordering="laplace:.1000",
    )
    # dataset-build prefix identical to fixed_recog / the original studies (hash dedup); only the alias differs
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
    device_greedy_config = copy.deepcopy(digital_greedy_config)
    device_greedy_config.turn_off_quant = False

    report_rows = []
    flat_report = {}
    for model_key in MODELS:
        row = rows[model_key]
        train_job = train_jobs[model_key]
        training_name = PREFIX_NAME + "/" + model_key.replace("/", "_")
        row_data = train_data if row["data_prefix"] == BASE_PREFIX else build_bpe_training_datasets(
            prefix=row["data_prefix"], librispeech_key="train-other-960", bpe_size=128, settings=train_settings,
            use_postfix=False,
        )
        held = not os.path.exists(f"{train_job._sis_path()}/finished.run.1")
        model_row = dict(label=model_key, hash=train_job._sis_id().split(".")[-1], held=held,
                         digital={}, digital_greedy={}, arms=[])
        report_rows.append(model_row)
        if held:
            print(f"device_backend: HELD {model_key} ({train_job._sis_id()}), no evals attached")
            continue

        if WITH_DIGITAL_REFERENCE:
            model_row["digital"] = eval_model(
                training_name=training_name,
                train_job=train_job,
                train_args=row["train_args"],
                train_data=row_data,
                decoder_config=digital_rasr_configs[row["digital_nostats"]],
                dev_dataset_tuples=dev_dataset_tuples,
                result_dict={},
                decoder_module="ctc.decoder.rasr_ctc_v1",
                prior_scales=[PRIOR_SCALE],
                lm_scales=[LM_SCALE],
                import_memristor=True,
                run_rasr=True,
                run_best_4=False,
                run_best=False,
            )
            model_row["digital_greedy"] = eval_model(
                training_name=training_name + "/greedy",
                train_job=train_job,
                train_args=row["train_args"],
                train_data=row_data,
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
            flat_report[training_name] = model_row["digital"]
            flat_report[training_name + "_greedy"] = model_row["digital_greedy"]

        # pre-2026-11-12 loops, now in _arms (same arms and order, + the read-voltage arms):
        # for device in MODEL_DEVICES.get(model_key, DEVICES):
        #     for bandwidth in (READOUT_BANDWIDTHS if device != "synaptogen" else [None]):
        #         for readout in READOUT_ARMS[device]:
        #             if readout == "off" and bandwidth not in (None, READOUT_BANDWIDTHS[0]):
        #                 continue  # noise off does not depend on the bandwidth
        # for device, bandwidth, readout, read_voltage in _arms(model_key):  # pre-2026-11-19
        # all_arms = [arm + (None,) for arm in _arms(model_key)]  # pre-2026-11-30: 5-tuples without the kind
        # all_arms += [(device, None, readout, -0.2, AMPLITUDE_SPEC) for device, readout in _amplitude_arms(model_key)]
        # for device, bandwidth, readout, read_voltage, extra in all_arms:
        all_arms = [arm + (None, None) for arm in _arms(model_key)]  # (..., spec extra, kind: None / "amp" / "grid")
        all_arms += [(device, None, readout, -0.2, AMPLITUDE_SPEC, "amp") for device, readout in _amplitude_arms(model_key)]
        all_arms += [arm + (GRID_SPEC, "grid") for arm in _grid_arms(model_key)]  # appended: old arms keep their order
        if model_key in AMPLITUDE_LM_MODELS:  # kind "amp_lm": amplitude spec, all chips, LM only
            all_arms += [(device, None, readout, -0.2, AMPLITUDE_SPEC, "amp_lm")
                         for device in AMPLITUDE_DEVICES for readout in AMPLITUDE_READOUTS]
        for device, bandwidth, readout, read_voltage, extra, kind in all_arms:
            # spec = _device_spec_dict(device, readout_bandwidth=bandwidth or 1e8, read_voltage=read_voltage)
            # conversion_spec = _device_spec_dict(device, readout_bandwidth=CONVERSION_BANDWIDTH, read_voltage=read_voltage)
            spec = _device_spec_dict(device, readout_bandwidth=bandwidth or 1e8, read_voltage=read_voltage, extra=extra)
            conversion_spec = _device_spec_dict(
                device, readout_bandwidth=CONVERSION_BANDWIDTH, read_voltage=read_voltage, extra=extra
            )
            # arm_name = device + (f"_bw{bandwidth:g}" if bandwidth is not None else "") + f"_{readout}"
            arm_name = device + (f"_rv{abs(read_voltage):g}" if read_voltage != -0.2 else "")
            arm_name += (f"_bw{bandwidth:g}" if bandwidth is not None else "") + f"_{readout}"
            # if extra is not None:  # pre-2026-11-30
            if kind in ("amp", "amp_lm"):
                arm_name = device + f"_amp_{readout}"
            if kind == "grid":
                arm_name = f"{device}_grid_rv{abs(read_voltage):g}_bw{bandwidth:g}_{readout}"
            grid_jobs = {} if kind in ("grid", "amp_lm") else None
            chips = CHIPS_SMALL_DIM if row["dim"] <= 512 else CHIPS_LARGE_DIM
            arm_report = {}
            run_memristor_cycle_eval(
                train_job=train_job,
                train_data=row_data,
                train_config=row["train_config"],
                # model_config=row["model_config"],  # pre-2026-11-12: v17 rows only
                model_config=_v18_model_config(row["model_config"], QuantModelTrainConfigV18),
                prior_model_config=row["model_config"],
                recog_name_prefix=training_name + "/" + arm_name,
                rasr_config=device_rasr_config,
                # greedy_config=device_greedy_config,  # pre-2026-11-30
                greedy_config=device_greedy_config if kind not in ("grid", "amp_lm") else None,  # LM pass only
                dev_dataset_tuples=dev_dataset_tuples,
                prior_scales=[PRIOR_SCALE],
                lm_scales=[LM_SCALE],
                batch_size=FORWARD_BATCH_SIZE,
                # max_runs=CHIPS_SMALL_DIM if row["dim"] <= 512 else CHIPS_LARGE_DIM,  # pre-2026-11-19
                # max_runs=chips if extra is None else AMPLITUDE_CHIPS,  # pre-2026-11-30
                max_runs=AMPLITUDE_CHIPS if kind == "amp" else chips,
                report_dict=arm_report,
                prior_network_module=row["prior_module"],
                recog_network_module=NETWORK_MODULE_V18,
                recog_model_config_class=QuantModelTrainConfigV18,
                device_spec=spec,
                conversion_device_spec=conversion_spec,
                # synaptogen_pin=SYNAPTOGEN_PIN,  # pre-2026-11-19
                # synaptogen_pin=SYNAPTOGEN_PIN if extra is None else AMPLITUDE_PIN,  # pre-2026-11-30
                # search_gpu=SEARCH_GPU,
                # search_gpu_strict=SEARCH_GPU_STRICT,
                synaptogen_pin=AMPLITUDE_PIN if kind in ("amp", "amp_lm") else SYNAPTOGEN_PIN,
                search_gpu=SEARCH_GPU if kind not in ("grid", "amp_lm") else None,  # these: routed by _mark_grid_jobs
                search_gpu_strict=SEARCH_GPU_STRICT and kind not in ("grid", "amp_lm"),
                search_job_collector=grid_jobs,
                fast_inference=FAST_INFERENCE,
                no_outq=NO_OUTQ,
                readout_noise=readout,
            )
            if grid_jobs is not None:
                _mark_grid_jobs(grid_jobs)  # any GPU for both kinds (amp_lm had the L40S pin for a few minutes only)
            arm = dict(label=arm_name, device={}, device_greedy={})
            for key, res in arm_report.items():
                arm["device_greedy" if key.endswith("_greedy") else "device"] = res
                flat_report[key] = res
            model_row["arms"].append(arm)

    tk.register_report(
        "reports/lbs/v2/memristor_bpe_device_backend",
        partial(_device_backend_report, report_rows, flat_report),
        required=flat_report,
        update_frequency=400,
    )
    return train_jobs

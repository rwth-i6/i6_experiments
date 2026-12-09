"""
Size law for device execution (2026-11-12, observations/scaling_law_findings.md sections 9-11): device WER / gap vs
depth and width at a fixed device, next to the digital scaling.

1. new trainings on the 2b recipe (compiled v17, w8, 100p): 12 x 768, 16 x 512 + aux, 20 x 512 with / without aux,
   24 x 512 + aux, 16 x 768. Aux CTC rows are recognised with the aux heads kept and their scales set to 0
   (the model skips scale-0 heads, so it returns only the final head).
2. legacy readout arm (next to physical) for the plain w8 size rows of fixed_recog and for 2b / the E6 seeds.
3. weight / observer statistics (SNR) per checkpoint.
4. measured W / Ta PCMO device pools (device_backend wiring, v18 modules) on the length rows + 768 / 1536 / 16 layers:
   is the gap law the same across devices. Own report reports/lbs/v2/memristor_bpe_size_law_devices.

Eval constants come from fixed_recog.py; reference rows keep their fixed_recog / device_scaling names and dedup.
Check: size_law_test.py (same directory). State / notes: observations/chains/size_law_state.md
"""
from sisyphus import tk

import copy
import json
import os
from dataclasses import asdict, replace
from functools import partial
from typing import cast

import numpy as np

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream
from i6_experiments.users.hilmes.tools.checkpoint_ranges import CheckpointRangeStatsJob
# from i6_experiments.users.hilmes.tools.checkpoint_transforms import StripAuxOutputHeadsJob  # until 2026-11-12

from ...data.common import DatasetSettings, build_test_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...default_tools import RETURNN_EXE
from ...default_tools_t212 import MINI_RETURNN_ROOT_C737
from ...lm import get_arpa_lm_config
from ...pipeline import training

from ..ctc_phon.tune_eval import eval_model
from .memristor import run_memristor_cycle_eval, READOUT_NOISE_PIN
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
from .memristor_device_backend import (
    _device_spec_dict,
    _v18_model_config,
    CONVERSION_BANDWIDTH,
    NETWORK_MODULE_V18,
    SYNAPTOGEN_PIN as MEASURED_PIN,
)
from .train_step_time_job import TrainStepTimeJob

PREFIX_NAME = BASE_PREFIX + "/size_law"
DEVICE_SCALING_PREFIX = BASE_PREFIX + "/device_scaling"  # 2b / seed rows keep their device_scaling names
# drop steps to run in waves; "trainings" = 6 new HPC trainings (~535 H100 h in total, estimate)
# ACTIVE_STEPS = ("trainings", "legacy_arm", "ranges")  # until 2026-11-19
# ACTIVE_STEPS = ("trainings", "legacy_arm", "ranges", "measured_devices")  # until 2026-11-23
ACTIVE_STEPS = ("trainings", "legacy_arm", "ranges", "measured_devices", "small_models", "w4_rows")

# memory always-legacy-and-physical-arms; first entry = fixed_recog arm (dedups for the reference rows)
READOUTS = [READOUT_NOISE, "legacy"]
assert READOUTS[0] == "physical"

# ---- 1. new trainings: (layers, dim, aux CTC) ----
NETWORK_MODULE_COMPILED = "ctc.compiled_1007.memristor_v17_t212_compiled_v1"
EPOCH_LIST = [1000]  # sub-epochs = 100p
NEW_LAYOUTS = [
    (12, 768, False),
    (16, 512, True),
    (20, 512, False),
    (20, 512, True),
    (24, 512, True),
    (16, 768, False),
]
# 2026-11-23 generalization rows (user): smaller models + seeds of 12 x 384 (v10 384 row is a law outlier);
# (layers, dim, seed); seed None = recipe default (random_seed 42, no data offset)
SMALL_LAYOUTS = [
    (12, 256, None),
    (6, 512, None),
    (8, 384, None),
    (12, 384, None),
    (12, 384, 1),
    (12, 384, 2),
]
# 2026-11-23 (user): the small layouts also on W / Ta (sampled arms; seeds not, their layout is in already)
MEASURED_SMALL_ROWS = ["small/12lay_256", "small/6lay_512", "small/8lay_384", "small/12lay_384"]
SMALL_TIME_H = 60  # 2b (12 x 512) needed ~52 h; all rows here are smaller
# 0-based loss layers, last = final layer; 16 layers as the Zeyer reference (4 + 8), deeper: thirds
AUX_LAYERS = {16: [3, 7, 15], 20: [6, 13, 19], 24: [7, 15, 23]}
AUX_SCALES = [0.3, 0.3, 1.0]
# recognition: the model skips heads with scale 0.0, only the final head is computed and returned
AUX_EVAL_SCALES = [0.0, 0.0, 1.0]
# HPC hours incl. margin; 2b (12 x 512) = 157 ms/step ~ 52 h, scaled with layers (and ~1.5x for 768, estimate)
TRAIN_TIME_H = {(12, 768): 108, (16, 512): 96, (20, 512): 120, (24, 512): 144, (16, 768): 144}

# ---- 2. reference rows ----
# plain v10 w8 size rows of fixed_recog (digital + physical dedup there; legacy of 200p / 300p / 1536 dedups with E2)
# 2026-11-23: 4-bit rows (3 bit planes) = test of the SNR definition; physical dedups with fixed_recog, legacy is new
FIXED_W4_ROWS = ["width/w4_512", "width/w4_1024", "length/w4_200p", "length/w4_300p"]
FIXED_SIZE_ROWS = [
    "width/w8_384", "width/w8_512", "width/w8_768", "width/w8_1024", "width/w8_1536",
    "depth/w8_14lay", "depth/w8_16lay",
    "length/w8_50p", "length/w8_200p", "length/w8_300p",
]
SEEDS = [1, 2]  # E6 rows of device_scaling, re-created verbatim
SEED_OFFSET_STEP = 1000
EXPECTED_HASHES = {"ref/2b": "hz7QpciO3iuA", "ref/rseed1": "RC6mD8WlxAuP", "ref/rseed2": "w2tkdsHFCk3O"}

# ---- 4. measured devices: defaults of device_backend_state.md "Standard device configuration" (user, 2026-11-19) ----
MEASURED_DEVICES = ["w_pcmo", "ta_pcmo"]
MEASURED_READ_VOLTAGE = {"w_pcmo": -0.4, "ta_pcmo": -0.2}  # V
# physical = Johnson + shot noise at 10 MHz; off = programming spread only (same conversion, 1e8 spec as device_backend)
MEASURED_READOUTS = ["physical", "off"]
MEASURED_BANDWIDTH = {"physical": 1e7, "off": 1e8}  # Hz
MEASURED_ROWS = [
    "length/w8_50p", "width/w8_512", "length/w8_200p", "length/w8_300p",
    "width/w8_768", "width/w8_1536", "depth/w8_16lay",
]
assert set(MEASURED_ROWS) <= set(FIXED_SIZE_ROWS)
# 2026-11-23: ideal programming (every cell = pool median, no spread) = floor test of the cross-device gap law;
# deterministic up to readout noise -> 1 chip; 1536 left out (its sampled jobs are still pending)
MEASURED_PROGRAMMING = ["sampled", "ideal"]
MEASURED_IDEAL_ROWS = [key for key in MEASURED_ROWS if key != "width/w8_1536"]
MEASURED_IDEAL_CHIPS = 1

# SNR convention of device_scaling_hypotheses.md: weight rms / (0.033 x observer range); the measured device floor is
# 0.0284 x range (scaling_law_findings.md section 7), i.e. all SNR values x 1.16
SNR_REL_SIGMA = 0.033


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
    # device dicts are {cycle_0: {per-chip key: wer}} (2026-11-19, same fix as device_scaling.py: always pending before)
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


# def _snr_stats(path):  # pre-2026-11-23: 127 levels fixed
def _snr_stats(path, weight_bit=8):
    """(param-weighted SNR, param-weighted stale) from a CheckpointRangeStatsJob json, None while pending"""
    if path is None or not os.path.exists(path.get_path()):
        return None
    with open(path.get_path()) as f:
        stats = json.load(f)
    (single,) = stats.values()
    tensors = list(single["weights"].values())
    if not tensors or "numel" not in tensors[0]:
        return None
    total = sum(t["numel"] for t in tensors)
    rms = sum(t["numel"] * t["rms_in_lsb"] for t in tensors) / total
    stale = sum(t["numel"] * t["stale_ratio"] for t in tensors) / total
    # return rms / (SNR_REL_SIGMA * 127), stale  # pre-2026-11-23
    return rms / (SNR_REL_SIGMA * (2 ** (weight_bit - 1) - 1)), stale


def _size_law_report(rows):
    lines = [
        f"size law: device = no_outq={NO_OUTQ}, readout physical / legacy, LM = lm {LM_SCALE} / prior {PRIOR_SCALE}, "
        "greedy = no LM, dev-other WER; device columns = mean (min-max over chips); gap = device physical LM - digital LM",
        f"SNR = param-weighted weight rms / ({SNR_REL_SIGMA} x observer range), stale = observer range / max |w|; "
        "aux = aux CTC loss in training only (recognition on the final head)",
        "",
    ]
    header = (
        f"{'row':<30} {'lay':>3} {'dim':>5} {'aux':<4} {'train job':<13} {'dig LM':<7} {'dig gr':<7} "
        f"{'phys LM':<24} {'phys greedy':<24} {'legacy LM':<24} {'legacy greedy':<24} {'gap LM':>7} {'SNR':>6} {'stale':>6} {'ms/step':>8}"
    )
    group = None
    for row in rows:
        if row["group"] != group:
            group = row["group"]
            lines += ["", f"## {group}", header]
        dig_lm_s, dig_lm = _mean_s(row["digital"], width=7)
        dig_gr_s, _ = _mean_s(row["digital_greedy"], width=7)
        cells, phys_lm = [], None
        for readout in READOUTS:
            lm_s, lm = _mean_s(row["device"].get(readout))
            gr_s, _ = _mean_s(row["device_greedy"].get(readout))
            cells += [lm_s, gr_s]
            if readout == "physical":
                phys_lm = lm
        gap = f"{phys_lm - dig_lm:7.2f}" if phys_lm is not None and dig_lm is not None else f"{'pending':>7}"
        snr = _snr_stats(row["range_stats"], row.get("weight_bit", 8))
        snr_s = f"{snr[0]:6.2f} {snr[1]:6.2f}" if snr is not None else f"{'pending':>6} {'pending':>6}"
        ms_s = "-" if row["time_stats"] is None else "pending"
        if row["time_stats"] is not None and os.path.exists(row["time_stats"].get_path()):
            with open(row["time_stats"].get_path()) as f:
                ms_s = f"{json.load(f)['median_total_ms']:.0f}"
        lines.append(
            f"{row['label']:<30} {row['num_layers']:>3} {row['dim']:>5} {row['aux']:<4} {row['hash']:<13} {dig_lm_s} {dig_gr_s} "
            + " ".join(cells) + f" {gap} {snr_s} {ms_s:>8}"
        )
    return "\n".join(lines)


def _measured_report(rows):
    lines = [
        f"size law on measured devices: pin {MEASURED_PIN}, module v18, pulse-count inputs, no_outq={NO_OUTQ}, "
        f"LM = lm {LM_SCALE} / prior {PRIOR_SCALE}, greedy = no LM, dev-other WER; mean (min-max over chips)",
        "read voltage: " + ", ".join(f"{d} {MEASURED_READ_VOLTAGE[d]} V" for d in MEASURED_DEVICES)
        + "; physical = readout noise at " + f"{MEASURED_BANDWIDTH['physical']:g} Hz, off = no readout noise; "
        "gap = device LM - digital LM; synaptogen_* = the size_law arms of the same checkpoint (own cell model, 5 / 3 chips)",
        "data limits: one sweep per device, pristine branch as off state, 76 / 12 devices reused across all cells, "
        "no disturb / retention / endurance data",
        "",
    ]
    header = f"{'arm':<30} {'device LM':<26} {'device greedy':<26} {'gap LM':>7}"
    for row in rows:
        dig_lm_s, dig_lm = _mean_s(row["digital"], width=7)
        dig_gr_s, _ = _mean_s(row["digital_greedy"], width=7)
        snr = _snr_stats(row["range_stats"])
        snr_s = f"{snr[0]:.2f}" if snr is not None else "pending"
        lines += ["", f"## {row['label']} ({row['num_layers']} x {row['dim']}, train job {row['hash']}); digital LM "
                      f"{dig_lm_s.strip()}, greedy {dig_gr_s.strip()}, Synaptogen SNR {snr_s}", header]
        for label, device, device_greedy in row["measured"]:
            lm_s, lm = _mean_s(device, width=26)
            gr_s, _ = _mean_s(device_greedy, width=26)
            gap = f"{lm - dig_lm:7.2f}" if lm is not None and dig_lm is not None else f"{'pending':>7}"
            lines.append(f"{label:<30} {lm_s} {gr_s} {gap}")
    return "\n".join(lines)


def bpe_ls960_1112_size_law(check_only: bool = False):
    """
    :param check_only: build only the trainings (no evals, no report); used by size_law_test.py
    :return: (train_jobs {key: job}, built_rows {key: row}, fixed_jobs, fixed_rows)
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

    flat_report = {}
    measured_flat = {}

    def _digital_evals(row, training_name, train_job):
        digital_args = row.get("digital_train_args", row["train_args"])
        lm = eval_model(
            training_name=training_name,
            train_job=train_job,
            train_args=digital_args,
            train_data=train_data,
            decoder_config=digital_rasr_configs[row["digital_nostats"]],
            dev_dataset_tuples=dev_dataset_tuples,
            result_dict={},
            decoder_module="ctc.decoder.rasr_ctc_v1",
            prior_scales=[PRIOR_SCALE],
            lm_scales=[LM_SCALE],
            prior_args=None,
            import_memristor=True,
            run_rasr=True,
            run_best_4=False,
            run_best=False,
        )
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
            # legacy constants on the same pin as physical (only the readout model differs), as device_scaling E2
            synaptogen_pin=READOUT_NOISE_PIN if readout == "legacy" else None,
        )
        device, device_greedy = {}, {}
        for key, res in row_report.items():
            (device_greedy if key.endswith("_greedy") else device)[key] = res
            flat_report[key] = res
        return device, device_greedy

    def _measured_evals(row, row_key, train_job):
        """[(arm label, device LM dict, device greedy dict)] on the measured device pools (device_backend arm loop)"""
        from ...pytorch_networks.ctc.qat_0711.claude.memristor_v18_device_backend_cfg import QuantModelTrainConfigV18
        from synaptogen_ml.memristor_modules.config import CycleCorrectionSettings

        arms_out = []
        for device in MEASURED_DEVICES:
            for read_voltage in [MEASURED_READ_VOLTAGE[device]]:
                for programming in MEASURED_PROGRAMMING:  # 2026-11-23: ideal = floor test, 1 chip
                    if programming == "ideal" and row_key not in MEASURED_IDEAL_ROWS:
                        continue
                    for readout in MEASURED_READOUTS:
                        bandwidth = MEASURED_BANDWIDTH[readout]
                        # arm names as in device_backend (_rvX only off the -0.2 V default)
                        arm_name = device + (f"_rv{abs(read_voltage):g}" if read_voltage != -0.2 else "")
                        arm_name += f"_bw{bandwidth:g}_{readout}"
                        arm_model_config = _v18_model_config(row["model_config"], QuantModelTrainConfigV18)
                        if programming == "ideal":
                            arm_name += "_ideal"
                            arm_model_config = copy.deepcopy(arm_model_config)
                            arm_model_config.correction_settings = CycleCorrectionSettings(
                                num_cycles=None, test_input_value=None, relative_deviation=None, ideal_programming=True
                            )
                        arm_report = {}
                        run_memristor_cycle_eval(
                            train_job=train_job,
                            train_data=train_data,
                            train_config=row["train_config"],
                            # model_config=_v18_model_config(row["model_config"], QuantModelTrainConfigV18),  # pre-2026-11-23
                            model_config=arm_model_config,
                            prior_model_config=row["model_config"],
                            recog_name_prefix=PREFIX_NAME + "/measured/" + row_key.replace("/", "_") + "/" + arm_name,
                            rasr_config=device_rasr_config,
                            greedy_config=device_greedy_config,
                            dev_dataset_tuples=dev_dataset_tuples,
                            prior_scales=[PRIOR_SCALE],
                            lm_scales=[LM_SCALE],
                            batch_size=FORWARD_BATCH_SIZE,
                            # max_runs=CHIPS_SMALL_DIM if row["dim"] <= 512 else CHIPS_LARGE_DIM,  # pre-2026-11-23
                            max_runs=MEASURED_IDEAL_CHIPS if programming == "ideal"
                            else (CHIPS_SMALL_DIM if row["dim"] <= 512 else CHIPS_LARGE_DIM),
                            report_dict=arm_report,
                            prior_network_module=row["prior_module"],
                            recog_network_module=NETWORK_MODULE_V18,
                            recog_model_config_class=QuantModelTrainConfigV18,
                            device_spec=_device_spec_dict(device, readout_bandwidth=bandwidth, read_voltage=read_voltage),
                            conversion_device_spec=_device_spec_dict(
                                device, readout_bandwidth=CONVERSION_BANDWIDTH, read_voltage=read_voltage
                            ),
                            synaptogen_pin=MEASURED_PIN,
                            search_gpu=SEARCH_GPU,
                            search_gpu_strict=SEARCH_GPU_STRICT,
                            fast_inference=FAST_INFERENCE,
                            no_outq=NO_OUTQ,
                            readout_noise=readout,
                        )
                        device_res, greedy_res = {}, {}
                        for key, res in arm_report.items():
                            (greedy_res if key.endswith("_greedy") else device_res)[key] = res
                            measured_flat[key] = res
                        arms_out.append((arm_name, device_res, greedy_res))
        return arms_out

    # ---- row builder: 2b recipe with another layout ----
    def _compiled_row(num_layers, dim, aux, epochs, seed=None):
        """fast_frontend compiled_long recipe (row 2b); model_config = plain recognition config (no aux heads)"""
        template = fixed_rows["v17_50p/w8_512"]
        base_config = template["model_config"]
        eval_config = replace(
            base_config,
            num_layers=num_layers,
            conformer_size=dim,
            ff_dim=dim * 4,
            frontend_config=replace(base_config.frontend_config, out_features=dim),
        )
        train_model_config = eval_config
        if aux:
            assert AUX_LAYERS[num_layers][-1] == num_layers - 1 and len(AUX_LAYERS[num_layers]) == len(AUX_SCALES)
            train_model_config = replace(
                eval_config, aux_ctc_loss_layers=AUX_LAYERS[num_layers], aux_ctc_loss_scales=AUX_SCALES
            )
            # 2026-11-12: eval keeps the aux heads (strict load of the raw checkpoint), scale 0 = head skipped
            assert len(AUX_EVAL_SCALES) == len(AUX_SCALES) and AUX_EVAL_SCALES[-1] == 1.0 and not any(AUX_EVAL_SCALES[:-1])
            eval_config = replace(
                eval_config, aux_ctc_loss_layers=AUX_LAYERS[num_layers], aux_ctc_loss_scales=AUX_EVAL_SCALES
            )
        train_config = dict(template["train_config"])
        train_config["learning_rates"] = _base_learning_rates(epochs)
        if seed is not None:
            train_config["random_seed"] = seed
        train_args = {
            **template["train_args"],
            "config": train_config,
            "network_module": NETWORK_MODULE_COMPILED,
            "net_args": {"model_config_dict": asdict(train_model_config)},
        }
        aux_name = "_auxctc" + "-".join(str(layer + 1) for layer in AUX_LAYERS[num_layers]) if aux else ""
        seed_name = f"_rseed{seed}_dataoff{SEED_OFFSET_STEP * seed}" if seed is not None else ""
        return {
            **template,
            "name": f"{NETWORK_MODULE_COMPILED}_{epochs // 10}eps_{num_layers}lay_{dim}dim_w8_a8_bs360_laplace1000_radam"
                    f"{aux_name}{seed_name}_seed_0",
            "dim": dim,
            "num_layers": num_layers,
            "aux": aux,
            "epochs": epochs,
            "model_config": eval_config,
            "train_config": train_config,
            "train_args": train_args,
            "digital_train_args": {
                **train_args,
                "network_module": template["recog_module"],
                "net_args": {"model_config_dict": asdict(eval_config)},
            },
        }

    def _seed_train_data(seed):
        settings = replace(train_settings, train_additional_options={"random_seed_offset": SEED_OFFSET_STEP * seed})
        return build_bpe_training_datasets(
            prefix=BASE_PREFIX, librispeech_key="train-other-960", bpe_size=128, settings=settings, use_postfix=False
        )

    train_jobs, built_rows = {}, {}

    def _add_training(row_key, training_name, row, data, time_h):
        train_job = training(training_name, data, row["train_args"], num_epochs=row["epochs"],
                             returnn_exe=RETURNN_EXE, returnn_root=MINI_RETURNN_ROOT_C737)
        expected = EXPECTED_HASHES.get(row_key)
        job_hash = train_job._sis_id().split(".")[-1]
        if expected is not None and job_hash != expected:
            raise AssertionError(f"size_law: {row_key} hash {job_hash} != expected {expected}")
        if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
            train_job.rqmt["cpu"] = 8
            train_job.rqmt["time"] = time_h
            train_job.hold()  # no local submission; sis_itc_helper moves it (reference rows: already in their chains)
            train_job.move_to_hpc = True
            train_job.use_new_partition = True
            train_job.hpc_image = "t212"
        train_jobs[row_key] = train_job
        built_rows[row_key] = row
        return train_job

    # (row key, group, label, row, training name, train job, eval job)
    trained = []
    ref_time_h = 72  # device_scaling COMPILED_TIME_H
    ref_specs = [("ref/2b", "12 x 512 (2b)", None)] + [(f"ref/rseed{seed}", f"12 x 512 seed {seed}", seed) for seed in SEEDS]
    for row_key, label, seed in ref_specs:
        row = _compiled_row(12, 512, False, 1000, seed=seed)
        # same name as in device_scaling (alias dedup of the evals)
        training_name = DEVICE_SCALING_PREFIX + "/seeds/" + row["name"]
        data = train_data if seed is None else _seed_train_data(seed)
        train_job = _add_training(row_key, training_name, row, data, ref_time_h)
        trained.append((row_key, "12 layers 512, 2b recipe (device_scaling E6)", label, row, training_name, train_job, train_job))

    if "trainings" in ACTIVE_STEPS:
        for epochs in EPOCH_LIST:
            for num_layers, dim, aux in NEW_LAYOUTS:
                row = _compiled_row(num_layers, dim, aux, epochs)
                row_key = f"new/{num_layers}lay_{dim}" + ("_aux" if aux else "")
                training_name = PREFIX_NAME + "/trainings/" + row["name"]
                train_job = _add_training(row_key, training_name, row, train_data, TRAIN_TIME_H[(num_layers, dim)])
                eval_job = train_job
                # until 2026-11-12: aux rows went through a stripped checkpoint copy + plain config
                # if aux:
                #     strip_job = StripAuxOutputHeadsJob(train_job.out_checkpoints[epochs])
                #     strip_job.add_alias(training_name + "/strip_aux")
                #     eval_job = _CheckpointTrainJob(train_job, epochs, strip_job.out_checkpoint)
                label = f"{num_layers} x {dim}" + (" + aux" if aux else "")
                trained.append((row_key, "new trainings, 2b recipe", label, row, training_name, train_job, eval_job))

    if "small_models" in ACTIVE_STEPS:
        for epochs in EPOCH_LIST:
            for num_layers, dim, seed in SMALL_LAYOUTS:
                row = _compiled_row(num_layers, dim, False, epochs, seed=seed)
                row_key = f"small/{num_layers}lay_{dim}" + (f"_rseed{seed}" if seed is not None else "")
                training_name = PREFIX_NAME + "/trainings/" + row["name"]
                data = train_data if seed is None else _seed_train_data(seed)
                train_job = _add_training(row_key, training_name, row, data, SMALL_TIME_H)
                label = f"{num_layers} x {dim}" + (f" seed {seed}" if seed is not None else "")
                trained.append((row_key, "small models + 12 x 384 seeds, 2b recipe", label, row, training_name, train_job, train_job))

    if check_only:
        return train_jobs, built_rows, fixed_jobs, fixed_rows

    # def _range_stats(name, checkpoint):  # pre-2026-11-23: w8 only
    def _range_stats(name, checkpoint, weight_bit=8):
        if "ranges" not in ACTIVE_STEPS:
            return None
        job = CheckpointRangeStatsJob(checkpoints={name: checkpoint}, weight_bits={name: weight_bit})
        job.add_alias(PREFIX_NAME + "/ranges/" + name)
        flat_report["ranges/" + name] = job.out_stats
        return job.out_stats

    def _device_arms(row, training_name, eval_job, readouts):
        device, device_greedy = {}, {}
        for readout in readouts:
            device[readout], device_greedy[readout] = _device_evals(row, training_name, eval_job, readout)
        return device, device_greedy

    arms = READOUTS if "legacy_arm" in ACTIVE_STEPS else READOUTS[:1]
    rows = []
    measured_rows = []

    # ---- reference: plain v10 w8 size rows of fixed_recog (+ w4 rows, 2026-11-23) ----
    # for row_key in FIXED_SIZE_ROWS:  # pre-2026-11-23
    for row_key in FIXED_SIZE_ROWS + (FIXED_W4_ROWS if "w4_rows" in ACTIVE_STEPS else []):
        row, train_job = fixed_rows[row_key], fixed_jobs[row_key]
        weight_bit = 4 if row_key in FIXED_W4_ROWS else 8
        assert row["model_config"].weight_bit_prec == weight_bit, (row_key, row["model_config"].weight_bit_prec)
        training_name = FIXED_RECOG_PREFIX + "/" + row_key.split("/")[0] + "/" + row["name"]
        digital, digital_greedy = _digital_evals(row, training_name, train_job)
        device, device_greedy = _device_arms(row, training_name, train_job, arms)
        rows.append(dict(
            # group="fixed_recog v10 rows (100p unless stated)", label=row_key,  # pre-2026-11-23
            group="fixed_recog v10 rows (100p unless stated)" if weight_bit == 8
            else "fixed_recog v10 4-bit rows (3 bit planes; SNR = weight rms / (0.033 x range), levels 7)",
            weight_bit=weight_bit, label=row_key, num_layers=row["model_config"].num_layers,
            dim=row["dim"], aux="no", hash=train_job._sis_id().split(".")[-1], digital=digital,
            digital_greedy=digital_greedy, device=device, device_greedy=device_greedy, time_stats=None,
            # range_stats=_range_stats(row_key.replace("/", "_"), train_job.out_checkpoints[row["epochs"]]),  # pre-11-23
            range_stats=_range_stats(row_key.replace("/", "_"), train_job.out_checkpoints[row["epochs"]], weight_bit),
        ))
        if "measured_devices" in ACTIVE_STEPS and row_key in MEASURED_ROWS:
            synaptogen = [(f"synaptogen_{r}", device.get(r), device_greedy.get(r)) for r in arms]
            measured_rows.append({**rows[-1], "measured": synaptogen + _measured_evals(row, row_key, train_job)})
            measured_flat[training_name] = digital

    # ---- compiled v17 rows: references + new trainings ----
    for row_key, group, label, row, training_name, train_job, eval_job in trained:
        digital, digital_greedy = _digital_evals(row, training_name, eval_job)
        device, device_greedy = _device_arms(row, training_name, eval_job, arms)
        time_stats = TrainStepTimeJob(train_job.out_learning_rates, exclude_epochs=1).out_stats
        flat_report[f"time_stats/{row_key}"] = time_stats
        rows.append(dict(
            group=group, label=label, num_layers=row["num_layers"], dim=row["dim"], aux="yes" if row["aux"] else "no",
            hash=train_job._sis_id().split(".")[-1], digital=digital, digital_greedy=digital_greedy, device=device,
            device_greedy=device_greedy, time_stats=time_stats,
            range_stats=_range_stats(row_key.replace("/", "_"), train_job.out_checkpoints[row["epochs"]]),
        ))
        if "measured_devices" in ACTIVE_STEPS and row_key in MEASURED_SMALL_ROWS:
            synaptogen = [(f"synaptogen_{r}", device.get(r), device_greedy.get(r)) for r in arms]
            measured_rows.append({**rows[-1], "label": row_key,
                                  "measured": synaptogen + _measured_evals(row, row_key, eval_job)})
            measured_flat[training_name] = digital

    tk.register_report(
        "reports/lbs/v2/memristor_bpe_size_law",
        partial(_size_law_report, rows),
        required=flat_report,
        update_frequency=400,
    )
    if measured_rows:
        # measured_rows.sort(key=lambda r: MEASURED_ROWS.index(r["label"]))  # pre-2026-11-23
        measured_rows.sort(key=lambda r: (MEASURED_ROWS + MEASURED_SMALL_ROWS).index(r["label"]))
        tk.register_report(
            "reports/lbs/v2/memristor_bpe_size_law_devices",
            partial(_measured_report, measured_rows),
            required=measured_flat,
            update_frequency=400,
        )
    return train_jobs, built_rows, fixed_jobs, fixed_rows

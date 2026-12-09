"""
LM / prior scale-tuning check for the device-backend study (2026-11-18).

The device-backend study decodes every arm once at lm 0.8 / prior 0.5. This study takes two models and decodes their
noise-off, 1 MHz and 10 MHz arms on W and Ta (and the noise-free digital model) on a 5 x 5 scale grid, on one chip per
arm. Conversions, priors and the chip-1 recognitions at 0.8 / 0.5 are the same jobs as in memristor_device_backend
(identical configs, so identical hashes); only the other 24 grid points per arm are new.

Step 2 (after the grid has finished): enter the best (lm, prior) per arm into TUNED_SCALES; the arm is then decoded
on all CHIPS chips at that point (chip 1 is shared with the grid) and reported next to the fixed-scale result.
"""

from sisyphus import tk

import copy
import os
import re
from functools import partial
from typing import cast

import numpy as np

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream

from ...data.common import DatasetSettings, build_test_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...lm import get_arpa_lm_config

from ..ctc_phon.tune_eval import eval_model
from .memristor import run_memristor_cycle_eval
from .fixed_recog import bpe_ls960_1015_fixed_recog, BASE_PREFIX
from .memristor_device_backend import (
    _device_spec_dict, _v18_model_config, _wer,
    CONVERSION_BANDWIDTH, NO_OUTQ, FAST_INFERENCE, FORWARD_BATCH_SIZE, SEARCH_GPU, SEARCH_GPU_STRICT,
    SYNAPTOGEN_PIN, NETWORK_MODULE_V18, LM_SCALE, PRIOR_SCALE,
)

# ---- settings (one block; change before the first manager run) ----
MODELS = ["v17_50p/w8_512", "noise/v15_unifbit0.1_w8"]  # fixed_recog row keys
DEVICES = ["w_pcmo", "ta_pcmo"]
ARMS = [("off", 1e8), ("physical", 1e6), ("physical", 1e7)]  # (readout noise, bandwidth Hz); off = any bandwidth
LM_SCALES = [0.6, 0.7, 0.8, 0.9, 1.0]
PRIOR_SCALES = [0.3, 0.4, 0.5, 0.6, 0.7]
TUNE_CHIPS = 1  # grid on chip 1 only (chip std at these arms is 0.03-0.10 LM points)
CHIPS = 10  # step 2: chips decoded at the tuned point
# step 2, filled by hand from the report: {(model key, arm name): (lm scale, prior scale)}
TUNED_SCALES = {}
PREFIX_NAME = BASE_PREFIX + "/device_tuning"


def _arm_name(device, readout, bandwidth):
    return device + f"_bw{bandwidth:g}_{readout}"


def _grid(dic):
    """{(lm, prior): [WER per chip]} from an eval_model result dict (dev-other only)."""
    out = {}
    for key, value in (dic or {}).items():
        if "other" not in key:
            continue
        m = re.search(r"search_lm([0-9.]+)_prior([0-9.]+)", key)
        w = _wer(value)
        if m is None or w is None:
            continue
        out.setdefault((float(m.group(1)), float(m.group(2))), []).append(w)
    return out


def _tuning_report(rows):
    lines = [
        f"scale tuning: grid lm {LM_SCALES} x prior {PRIOR_SCALES}, chip 1 only; fixed point of the main study lm "
        f"{LM_SCALE} / prior {PRIOR_SCALE}; dev-other WER; pin {SYNAPTOGEN_PIN}, no_outq={NO_OUTQ}",
        "columns: fixed = WER at 0.8 / 0.5, best = lowest grid WER with its (lm, prior), gain = fixed - best;",
        "greedy (no LM) from the main study, chip 1; 'tuned, n chips' = step 2 at the best point (pending until wired)",
        "",
    ]

    def _fmt_grid(grid):
        """small matrix, rows lm, columns prior"""
        if not grid:
            return ["  (pending)"]
        out = ["  lm \\ prior " + " ".join(f"{p:>6.1f}" for p in PRIOR_SCALES)]
        for lm in LM_SCALES:
            cells = []
            for p in PRIOR_SCALES:
                vals = grid.get((lm, p))
                cells.append(f"{np.mean(vals):6.2f}" if vals else "  pend")
            out.append(f"  {lm:<10.1f} " + " ".join(cells))
        return out

    def _summary(grid):
        fixed = grid.get((LM_SCALE, PRIOR_SCALE))
        best = min(((np.mean(v), k) for k, v in grid.items()), default=None) if grid else None
        done = sum(1 for v in grid.values() if v)
        fixed_s = f"{np.mean(fixed):.2f}" if fixed else "pending"
        best_s = f"{best[0]:.2f} @ ({best[1][0]:.1f}, {best[1][1]:.1f})" if best else "pending"
        gain_s = f"{np.mean(fixed) - best[0]:.2f}" if fixed and best else "pending"
        return fixed_s, best_s, gain_s, done

    for row in rows:
        lines += ["", f"## {row['label']} (train job {row['hash']})"]
        if row["held"]:
            lines.append("HELD (finished.run.1 missing, hash mismatch?)")
            continue
        dig = _grid(row["digital"])
        fixed_s, best_s, gain_s, done = _summary(dig)
        gr = _grid(row["digital_greedy"])
        gr_s = f"{np.mean(list(gr.values())[0]):.2f}" if gr else "pending"
        lines += [f"digital (noise-free): LM fixed {fixed_s}, best {best_s}, gain {gain_s} ({done}/25 points); greedy {gr_s}"]
        lines += _fmt_grid(dig)
        for arm in row["arms"]:
            grid = _grid(arm["device"])
            fixed_s, best_s, gain_s, done = _summary(grid)
            gr = _grid(arm["device_greedy"])
            gr_s = f"{np.mean(list(gr.values())[0]):.2f}" if gr else "pending"
            tuned = _grid(arm.get("tuned"))
            if tuned:
                (lm, p), vals = next(iter(tuned.items()))
                tuned_s = f"{np.mean(vals):.2f} ({min(vals):.2f}-{max(vals):.2f}, n={len(vals)}) @ ({lm:.1f}, {p:.1f})"
            else:
                tuned_s = "pending" if (row["label"], arm["label"]) in TUNED_SCALES else "not wired"
            lines += ["", f"### {arm['label']}: LM fixed {fixed_s}, best {best_s}, gain {gain_s} ({done}/25 points); "
                          f"greedy {gr_s}; tuned, {CHIPS} chips: {tuned_s}"]
            lines += _fmt_grid(grid)
    return "\n".join(lines)


def bpe_ls960_1118_device_tuning():
    from ...pytorch_networks.ctc.qat_0711.claude.memristor_v18_device_backend_cfg import QuantModelTrainConfigV18

    rows = {}
    train_jobs = bpe_ls960_1015_fixed_recog(check_only=True, rows_out=rows)

    train_settings = DatasetSettings(
        preemphasis=0.97,
        peak_normalization=True,
        train_partition_epoch=10,
        train_seq_ordering="laplace:.1000",
    )
    # dataset-build prefix identical to fixed_recog / memristor_device_backend (hash dedup); only the alias differs
    train_data = build_bpe_training_datasets(
        prefix=BASE_PREFIX, librispeech_key="train-other-960", bpe_size=128, settings=train_settings, use_postfix=False
    )
    label_datastream_bpe128 = cast(LabelDatastream, train_data.datastreams["labels"])
    vocab_size_without_blank = label_datastream_bpe128.vocab_size
    dev_dataset_tuples = {"dev-other": build_test_dataset(dataset_key="dev-other", settings=train_settings)}

    # ---- decoder configs (as in memristor_device_backend) ----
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
    required = {}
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
            print(f"device_tuning: HELD {model_key} ({train_job._sis_id()}), no evals attached")
            continue

        # digital reference on the grid; noise-free config for the v15 noise rows (digital_train_args, as fixed_recog)
        digital_args = row.get("digital_train_args", row["train_args"])
        model_row["digital"] = eval_model(
            training_name=training_name + "/digital",
            train_job=train_job,
            train_args=digital_args,
            train_data=row_data,
            decoder_config=digital_rasr_configs[row["digital_nostats"]],
            dev_dataset_tuples=dev_dataset_tuples,
            result_dict={},
            decoder_module="ctc.decoder.rasr_ctc_v1",
            prior_scales=PRIOR_SCALES,
            lm_scales=LM_SCALES,
            prior_args=digital_args if "digital_train_args" in row else None,
            import_memristor=True,
            run_rasr=True,
            run_best_4=False,
            run_best=False,
        )
        model_row["digital_greedy"] = eval_model(
            training_name=training_name + "/digital/greedy",
            train_job=train_job,
            train_args=digital_args,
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
        required[training_name + "/digital"] = model_row["digital"]
        required[training_name + "/digital/greedy"] = model_row["digital_greedy"]

        for device in DEVICES:
            for readout, bandwidth in ARMS:
                arm_name = _arm_name(device, readout, bandwidth)
                spec = _device_spec_dict(device, readout_bandwidth=bandwidth)
                conversion_spec = _device_spec_dict(device, readout_bandwidth=CONVERSION_BANDWIDTH)
                common = dict(
                    train_job=train_job,
                    train_data=row_data,
                    train_config=row["train_config"],
                    model_config=_v18_model_config(row["model_config"], QuantModelTrainConfigV18),
                    prior_model_config=row["model_config"],
                    rasr_config=device_rasr_config,
                    dev_dataset_tuples=dev_dataset_tuples,
                    batch_size=FORWARD_BATCH_SIZE,
                    prior_network_module=row["prior_module"],
                    recog_network_module=NETWORK_MODULE_V18,
                    recog_model_config_class=QuantModelTrainConfigV18,
                    device_spec=spec,
                    conversion_device_spec=conversion_spec,
                    synaptogen_pin=SYNAPTOGEN_PIN,
                    search_gpu=SEARCH_GPU,
                    search_gpu_strict=SEARCH_GPU_STRICT,
                    fast_inference=FAST_INFERENCE,
                    no_outq=NO_OUTQ,
                    readout_noise=readout,
                )
                arm_report = {}
                run_memristor_cycle_eval(
                    recog_name_prefix=training_name + "/" + arm_name,
                    greedy_config=device_greedy_config,
                    prior_scales=PRIOR_SCALES,
                    lm_scales=LM_SCALES,
                    max_runs=TUNE_CHIPS,
                    report_dict=arm_report,
                    **common,
                )
                arm = dict(label=arm_name, device={}, device_greedy={}, tuned=None)
                for key, res in arm_report.items():
                    arm["device_greedy" if key.endswith("_greedy") else "device"] = res
                    required[key] = res
                tuned = TUNED_SCALES.get((model_key, arm_name))
                if tuned is not None:
                    lm, prior = tuned
                    tuned_report = {}
                    run_memristor_cycle_eval(
                        recog_name_prefix=training_name + "/" + arm_name + f"_tuned_lm{lm:.1f}_prior{prior:.1f}",
                        greedy_config=None,
                        prior_scales=[prior],
                        lm_scales=[lm],
                        max_runs=CHIPS,
                        report_dict=tuned_report,
                        **common,
                    )
                    for key, res in tuned_report.items():
                        arm["tuned"] = res
                        required[key] = res
                model_row["arms"].append(arm)

    tk.register_report(
        "reports/lbs/v2/memristor_bpe_device_tuning",
        partial(_tuning_report, report_rows),
        required=required,
        update_frequency=400,
    )
    return train_jobs

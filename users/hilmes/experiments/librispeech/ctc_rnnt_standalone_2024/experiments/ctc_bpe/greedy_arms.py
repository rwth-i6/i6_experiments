"""
Greedy degradation study (trainings re-used from fixed_recog.py via rows_out; step adc_train adds 4 finetunes).

Models: plain 12x512 w8 / w4 and their v15 unifbit0.1 finetunes. Steps (ACTIVE_STEPS):
  base          digital + device greedy / LM references (dedup with fixed_recog / size_law)
  lexicon_only  RASR tree search with the BPE lexicon and no LM (zerogram, scale 0), prior 0 and 0.5
  arms          finetuned models: ideal programming, write-verify 0.1, 12-bit ADC and combinations
  verify_long   write-verify with 100 cycles (tolerance 0.1 / 0.05) + the 10-cycle reference, all models
  adc_train     new v15 finetunes with ADC rounding in training (claude/memristor_v15_adc), with / without
                unifbit0.1, w8 / w4, same recipe as the unifbit finetunes; base + ideal-programming arms
Device setup as fixed_recog (no_outq, lm 0.8 / prior 0.5), readout arms physical + legacy on pin new_v6.
Local check without the manager: greedy_arms_check.py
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
from ...default_tools import RETURNN_EXE, MINI_RETURNN_ROOT
from ...lm import get_arpa_lm_config
from ...pipeline import training

from ..ctc_phon.tune_eval import eval_model
from .memristor import run_memristor_cycle_eval, READOUT_NOISE_PIN
from .fixed_recog import bpe_ls960_1015_fixed_recog, BASE_PREFIX
from .greedy_breakdown import wire_greedy_breakdown

# ---- settings ----
# ACTIVE_STEPS = ("base", "lexicon_only", "arms", "verify_long")  # pre adc_train
ACTIVE_STEPS = ("base", "lexicon_only", "arms", "verify_long", "adc_train")
# fixed_recog row key -> kind ("plain" / "ft"); the adc_train rows are added in the function with kind "adc"
MODELS = {
    "width/w8_512": "plain",
    "width/w4_512": "plain",
    "noise/v15_unifbit0.1_w8": "ft",
    "noise/v15_unifbit0.1_w4": "ft",
}
READOUTS = ["physical", "legacy"]  # memory always-legacy-and-physical-arms
ARM_READOUTS = READOUTS  # readout arms of the programming / ADC arms (searches only, conversions are shared)
NO_OUTQ = True
FAST_INFERENCE = True
LM_SCALE = 0.8
PRIOR_SCALE = 0.5
FORWARD_BATCH_SIZE = 3500000
BASE_CHIPS = 5  # as fixed_recog (dedup)
ARM_CHIPS = 3
LEXONLY_CHIPS = 3
LEXONLY_PRIORS = [0.0, 0.5]
SEARCH_GPU = 48
SEARCH_GPU_STRICT = True

PREFIX_NAME = BASE_PREFIX + "/greedy_arms"

# ---- step adc_train ----
ADC_TRAIN_MODULE = "ctc.qat_0711.claude.memristor_v15_adc"
# recognition ADC (precision 4 / range 4, pos-enc 1 / 7); top 3 bit planes = all of w4, 98 % of the w8 error
ADC_TRAIN_CONFIG = dict(
    input_bits=8, output_precision_bits=4, output_range_bits=4,
    posenc_output_precision_bits=1, posenc_output_range_bits=7, tile_inputs=128, top_planes=3,
)
# new row key -> (fixed_recog unifbit finetune it copies, keep the weight noise)
ADC_TRAIN_ROWS = {
    "adc_train/v15_adc_unifbit0.1_w8": ("noise/v15_unifbit0.1_w8", True),
    "adc_train/v15_adc_unifbit0.1_w4": ("noise/v15_unifbit0.1_w4", True),
    "adc_train/v15_adc_nonoise_w8": ("noise/v15_unifbit0.1_w8", False),
    "adc_train/v15_adc_nonoise_w4": ("noise/v15_unifbit0.1_w4", False),
}
ADC_TRAIN_MOVE_TO_HPC = True
ADC_TRAIN_HPC_HOURS = 120  # unifbit finetune = 36 h; ADC emulation cost not measured on GPU yet
NEW_TRAIN_JOBS = {}  # row key -> train job, read by greedy_arms_check.py

# (tag, step, programming, 12-bit ADC, chips, model kinds); programming = None / "ideal" / (tolerance, verify cycles)
ARMS = [
    # ("ideal", "arms", "ideal", False, 1, ("ft",)),  # pre adc_train
    ("ideal", "arms", "ideal", False, 1, ("ft", "adc")),
    ("ideal_adc12", "arms", "ideal", True, 1, ("ft",)),
    ("adc12", "arms", None, True, ARM_CHIPS, ("ft",)),
    ("verify0.1_c10_adc12", "arms", (0.1, 10), True, ARM_CHIPS, ("ft",)),
    ("verify0.1_c10", "verify_long", (0.1, 10), False, ARM_CHIPS, ("plain", "ft")),
    ("verify0.1_c100", "verify_long", (0.1, 100), False, ARM_CHIPS, ("plain", "ft")),
    ("verify0.05_c100", "verify_long", (0.05, 100), False, ARM_CHIPS, ("plain", "ft")),
]

NEW_SEARCH_JOBS = {}  # collector key -> search job, read by greedy_arms_check.py


def _wer(value):
    from i6_core.util import instanciate_delayed
    try:
        return float(instanciate_delayed(copy.deepcopy(value)))
    except Exception:
        return None


def _greedy_arms_report(rows):
    """One table per model: dev-other WER greedy / lexicon-only / LM, mean (min-max, n) over chips"""
    def _cell(dic):
        vals = [w for w in (_wer(v) for k, v in (dic or {}).items() if "other" in k) if w is not None]
        if not dic:
            return "-"
        if not vals:
            return "pending"
        if len(vals) == 1:
            return f"{vals[0]:5.2f}"
        return f"{float(np.mean(vals)):5.2f} ({min(vals):.2f}-{max(vals):.2f}, n={len(vals)})"

    lex_cols = [f"lexicon p{p}" for p in LEXONLY_PRIORS]
    lines = [
        f"greedy arms: no_outq={NO_OUTQ}, dev-other WER; greedy = no LM, no prior; lexicon pX = BPE lexicon search "
        f"without LM, prior X; LM = 4-gram lm {LM_SCALE} / prior {PRIOR_SCALE}; '-' = not wired",
        "",
    ]
    header = f"{'arm':<34} {'greedy':<26} " + " ".join(f"{c:<26}" for c in lex_cols) + f" {'LM':<26}"
    for row in rows:
        lines += ["", f"## {row['label']} ({row['hash']})", header]
        if row["held"]:
            lines.append("HELD (finished.run.1 missing, hash mismatch?)")
            continue
        for arm in row["arms"]:
            lex = " ".join(f"{_cell(arm['lexonly'].get(p)):<26}" for p in LEXONLY_PRIORS)
            lines.append(f"{arm['label']:<34} {_cell(arm['greedy']):<26} {lex} {_cell(arm['lm']):<26}")
    return "\n".join(lines)


def bpe_ls960_1201_greedy_arms():
    from synaptogen_ml.memristor_modules import DacAdcHardwareSettings
    from synaptogen_ml.memristor_modules.config import CycleCorrectionSettings

    rows = {}
    train_jobs = bpe_ls960_1015_fixed_recog(check_only=True, rows_out=rows)

    train_settings = DatasetSettings(
        preemphasis=0.97,
        peak_normalization=True,
        train_partition_epoch=10,
        train_seq_ordering="laplace:.1000",
    )
    datasets = {}

    def _train_data(prefix):
        # dataset-build prefix identical to the original study (hash dedup)
        if prefix not in datasets:
            datasets[prefix] = build_bpe_training_datasets(
                prefix=prefix, librispeech_key="train-other-960", bpe_size=128, settings=train_settings,
                use_postfix=False,
            )
        return datasets[prefix]

    label_datastream_bpe128 = cast(LabelDatastream, _train_data(BASE_PREFIX).datastreams["labels"])
    vocab_size_without_blank = label_datastream_bpe128.vocab_size
    dev_dataset_tuples = {"dev-other": build_test_dataset(dataset_key="dev-other", settings=train_settings)}

    # ---- decoder configs (as in fixed_recog) + lexicon-only variants ----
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
    )
    lm_config = get_arpa_lm_config("4gram", lexicon_file=bpe_lexicon, scale=0.0)

    def _rasr_decoder_config(no_stepstats, memristor, with_lm=True):
        get_config = get_tree_timesync_recog_config_no_stepstats if no_stepstats else get_tree_timesync_recog_config
        # without lm_config the builder writes an untyped LM block: RASR default = zerogram, no LM file
        rasr_config, rasr_post_config = get_config(**rasr_kwargs, lm_config=lm_config if with_lm else None)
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
    digital_lexonly_config = _rasr_decoder_config(True, False, with_lm=False)
    device_lexonly_config = _rasr_decoder_config(True, True, with_lm=False)
    digital_greedy_config = GreedyDecoderConfig(returnn_vocab=label_datastream_bpe128.vocab, turn_off_quant="leave_as_is")
    device_greedy_config = copy.deepcopy(digital_greedy_config)
    device_greedy_config.turn_off_quant = False

    def _dac(prec=4, ran=4, scaling=8020.0):
        return DacAdcHardwareSettings(input_bits=8, output_precision_bits=prec, output_range_bits=ran,
                                      hardware_input_vmax=0.6, hardware_output_current_scaling=scaling)

    # ---- step adc_train: unifbit finetune recipe (same base checkpoint, LR, 250 sub-epochs) + ADC module ----
    models = dict(MODELS)
    if "adc_train" in ACTIVE_STEPS:
        for row_key, (template_key, with_noise) in ADC_TRAIN_ROWS.items():
            template = rows[template_key]
            # digital_train_args = the same config without weight noise
            source_args = template["train_args"] if with_noise else template["digital_train_args"]
            train_args = {
                **source_args,
                "network_module": ADC_TRAIN_MODULE,
                "net_args": {**source_args["net_args"], "adc_train_config": dict(ADC_TRAIN_CONFIG)},
            }
            weight_bit = template["model_config"].weight_bit_prec
            name = (
                ADC_TRAIN_MODULE + f"_{template['epochs'] // 10}eps_from100eps_{template['dim']}dim_w{weight_bit}_a8"
                f"_adc_p{ADC_TRAIN_CONFIG['output_precision_bits']}r{ADC_TRAIN_CONFIG['output_range_bits']}"
                f"_top{ADC_TRAIN_CONFIG['top_planes']}_noise_{'unifbit0.1_ep1' if with_noise else 'nonoise'}_seed_0"
            )
            train_job = training(
                PREFIX_NAME + "/adc_train/" + name, _train_data(template["data_prefix"]), train_args,
                num_epochs=template["epochs"], returnn_exe=RETURNN_EXE, returnn_root=MINI_RETURNN_ROOT,
            )
            if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                if ADC_TRAIN_MOVE_TO_HPC:
                    train_job.rqmt["cpu"] = 12
                    train_job.rqmt["time"] = ADC_TRAIN_HPC_HOURS
                    train_job.hold()  # no local submission; sis_itc_helper moves it
                    train_job.move_to_hpc = True
                    train_job.use_new_partition = True
                else:
                    train_job.rqmt.update(gpu_mem=48, mem=36, cpu=8, time=168)
            # recognition, prior and conversion: plain v15 without noise, as the template row
            rows[row_key] = {**template, "name": name, "train_args": train_args}
            train_jobs[row_key] = train_job
            NEW_TRAIN_JOBS[row_key] = train_job
            models[row_key] = "adc"

    report_rows = []
    required = {}
    # for model_key, model_kind in MODELS.items():  # pre adc_train
    for model_key, model_kind in models.items():
        row = rows[model_key]
        train_job = train_jobs[model_key]
        training_name = PREFIX_NAME + "/" + model_key.replace("/", "_")
        train_data = _train_data(row["data_prefix"])
        # is_v15 = model_kind == "ft"  # pre adc_train
        is_v15 = model_kind in ("ft", "adc")
        # new trainings (adc) get their evals attached before they finish
        held = model_kind != "adc" and not os.path.exists(f"{train_job._sis_path()}/finished.run.1")
        model_row = dict(label=model_key, hash=train_job._sis_id().split(".")[-1], held=held, arms=[])
        report_rows.append(model_row)
        if held:
            print(f"greedy_arms: HELD {model_key} ({train_job._sis_id()}), no evals attached")
            continue
        search_jobs = {}
        epoch = row["epochs"]
        digital_args = row.get("digital_train_args", row["train_args"])

        def _digital(decoder_config, lm_scales, prior_scales):
            return eval_model(
                training_name=training_name + "/digital",
                train_job=train_job,
                train_args=digital_args,
                train_data=train_data,
                decoder_config=decoder_config,
                dev_dataset_tuples=dev_dataset_tuples,
                result_dict={},
                decoder_module="ctc.decoder.rasr_ctc_v1",
                prior_scales=prior_scales,
                lm_scales=lm_scales,
                prior_args=digital_args if is_v15 else None,
                import_memristor=True,
                run_rasr=True,
                run_best_4=False,
                run_best=False,
                search_job_collector=search_jobs,
            )

        def _device(name, model_config, readout, chips, lexonly_prior=None, **kwargs):
            """greedy + LM cycles, or (lexonly_prior set) the lexicon-only pass on the same converted models"""
            report = {}
            lexonly = lexonly_prior is not None
            run_memristor_cycle_eval(
                train_job=train_job,
                train_data=train_data,
                train_config=row["train_config"],
                model_config=model_config,
                prior_model_config=row["model_config"],  # digital prior does not depend on the programming
                recog_name_prefix=name,
                final_name=name + f"_lexonly_prior{lexonly_prior}" if lexonly else None,
                rasr_config=device_lexonly_config if lexonly else device_rasr_config,
                greedy_config=None if lexonly else device_greedy_config,
                dev_dataset_tuples=dev_dataset_tuples,
                prior_scales=[lexonly_prior] if lexonly else [PRIOR_SCALE],
                # tuple = (lm scale, search name): "lm0.0_prior0.0" is the greedy alias
                lm_scales=[(0.0, f"lexonly_prior{lexonly_prior}")] if lexonly else [LM_SCALE],
                batch_size=FORWARD_BATCH_SIZE,
                max_runs=chips,
                report_dict=report,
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
                search_job_collector=search_jobs,
                **kwargs,
            )
            greedy = next((res for key, res in report.items() if key.endswith("_greedy")), {})
            lm = next((res for key, res in report.items() if not key.endswith("_greedy")), {})
            return greedy, lm

        def _breakdown(out_name, device_prefix, chips, lm_search_name=None, digital_lm_search_name=None):
            wire_greedy_breakdown(
                search_jobs,
                out_name=out_name,
                digital_lm_name=training_name + "/digital",
                digital_greedy_name=training_name + "/digital_greedy",
                device_prefix=device_prefix + ("_no_outq" if NO_OUTQ else ""),
                epoch=epoch,
                cycles=chips,
                reference_corpus=dev_dataset_tuples["dev-other"][1],
                lm_scale=LM_SCALE,
                prior_scale=PRIOR_SCALE,
                lm_search_name=lm_search_name,
                digital_lm_search_name=digital_lm_search_name,
            )

        # ---- digital references ----
        digital = dict(label="digital", greedy={}, lm={}, lexonly={})
        model_row["arms"].append(digital)
        if "base" in ACTIVE_STEPS:
            digital["lm"] = _digital(digital_rasr_configs[row["digital_nostats"]], [LM_SCALE], [PRIOR_SCALE])
            digital["greedy"] = eval_model(
                training_name=training_name + "/digital_greedy",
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
        # lexicon-only pass: existing models only
        with_lexonly = "lexicon_only" in ACTIVE_STEPS and model_kind != "adc"
        if with_lexonly:
            for prior in LEXONLY_PRIORS:
                digital["lexonly"][prior] = _digital(digital_lexonly_config, [(0.0, f"lexonly_prior{prior}")], [prior])

        # ---- device: base + lexicon-only per readout arm ----
        for readout in READOUTS:
            base_name = training_name + f"/{readout}"
            arm = dict(label=readout, greedy={}, lm={}, lexonly={})
            model_row["arms"].append(arm)
            if "base" in ACTIVE_STEPS:
                arm["greedy"], arm["lm"] = _device(base_name, row["model_config"], readout, BASE_CHIPS)
                _breakdown(base_name + "/greedy_breakdown", base_name, BASE_CHIPS)
            if with_lexonly:
                for prior in LEXONLY_PRIORS:
                    _, arm["lexonly"][prior] = _device(
                        base_name, row["model_config"], readout, LEXONLY_CHIPS, lexonly_prior=prior
                    )
                    if "base" in ACTIVE_STEPS:
                        # which new greedy errors does the lexicon alone repair
                        _breakdown(
                            base_name + f"/greedy_breakdown_lexonly_prior{prior}", base_name, LEXONLY_CHIPS,
                            lm_search_name=f"search_lexonly_prior{prior}",
                            digital_lm_search_name=f"search_lexonly_prior{prior}",
                        )

        # ---- device: programming / ADC arms ----
        for tag, step, programming, adc12, chips, kinds in ARMS:
            if step not in ACTIVE_STEPS or model_kind not in kinds:
                continue
            model_config = copy.deepcopy(row["model_config"])
            dac_kwargs = {}
            if programming == "ideal":
                model_config.correction_settings = CycleCorrectionSettings(
                    num_cycles=None, test_input_value=None, relative_deviation=None, ideal_programming=True
                )
                # ideal cells use the 5476 current calibration (as the readout_test / noise-study ideal rows)
                dac_kwargs["recog_dac_settings"] = _dac(prec=12 if adc12 else 4, scaling=5476.0)
                dac_kwargs["posenc_dac_settings"] = _dac(prec=1, ran=7, scaling=5476.0)
            else:
                if programming is not None:
                    tolerance, verify_cycles = programming
                    model_config.correction_settings = CycleCorrectionSettings(
                        num_cycles=verify_cycles, test_input_value=0.6, relative_deviation=tolerance,
                        ideal_programming=False,
                    )
                if adc12:
                    dac_kwargs["recog_dac_settings"] = _dac(prec=12)
            for readout in ARM_READOUTS:
                arm_name = training_name + f"/{readout}_{tag}"
                arm = dict(label=f"{readout} {tag}", lexonly={})
                arm["greedy"], arm["lm"] = _device(arm_name, model_config, readout, chips, **dac_kwargs)
                model_row["arms"].append(arm)
                if "base" in ACTIVE_STEPS:
                    _breakdown(arm_name + "/greedy_breakdown", arm_name, chips)

        NEW_SEARCH_JOBS.update(search_jobs)
        for arm in model_row["arms"]:
            for name, dic in [("greedy", arm["greedy"]), ("lm", arm["lm"]), *arm["lexonly"].items()]:
                required[f"{model_key}/{arm['label']}/{name}"] = dic

    tk.register_report(
        "reports/lbs/v2/memristor_bpe_greedy_arms",
        partial(_greedy_arms_report, report_rows),
        required=required,
        update_frequency=400,
    )

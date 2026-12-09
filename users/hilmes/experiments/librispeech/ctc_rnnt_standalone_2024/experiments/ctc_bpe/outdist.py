"""
Output-distribution study ("outdist"): compare the per-frame CTC posteriors and the error patterns of
the digital QAT model with the same model on the simulated memristor device.
Rationale and results: observations/memristor_outdist_observations.md
"""
from sisyphus import tk

import copy
from dataclasses import asdict
import numpy as np
from typing import cast
import os
from functools import partial

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream
from i6_experiments.users.hilmes.tools.error_patterns import CompareErrorPatternsJob
from i6_experiments.users.hilmes.tools.greedy_error_breakdown import GreedyErrorBreakdownJob
from i6_experiments.users.hilmes.tools.posterior_compare import ComparePosteriorDumpsJob
from i6_experiments.users.hilmes.tools.posterior_corrector import TrainPosteriorCorrectorJob
from i6_experiments.users.hilmes.tools.device_corrector import TrainDeviceCorrectorJob
from i6_experiments.users.hilmes.tools.corpus_slice import SampleCorpusSegmentsJob

from ...data.common import DatasetSettings, build_test_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...default_tools import RETURNN_EXE, MINI_RETURNN_ROOT
from ...lm import get_arpa_lm_config
from ...pipeline import training
from ...report import generate_report, build_qat_report_v2

from ..ctc_phon.tune_eval import eval_model
from .memristor import run_non_memristor_eval, run_memristor_cycle_eval


def bpe_ls960_1026_outdist():
    """Small graph: w8/w4 baselines, gauss0.05 finetunes and the nonoise control (seed 0), legacy readout
    constants with out-quantizers. Trainings and recognitions are verbatim copies from bpe_ls960_0426_noise
    (same names -> same jobs); new are only the log-prob dump forwards and the analysis jobs under /outdist."""
    prefix_name = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor/noise"
    eval_prefix = prefix_name + "/outdist"

    train_settings = DatasetSettings(
        preemphasis=0.97,
        peak_normalization=True,
        train_partition_epoch=10,
        train_seq_ordering="laplace:.1000",
    )

    train_data_bpe128 = build_bpe_training_datasets(
        prefix=prefix_name,
        librispeech_key="train-other-960",
        bpe_size=128,
        settings=train_settings,
        use_postfix=False,
    )
    label_datastream_bpe128 = cast(LabelDatastream, train_data_bpe128.datastreams["labels"])
    vocab_size_without_blank = label_datastream_bpe128.vocab_size

    dev_dataset_tuples = {}
    for testset in ["dev-clean", "dev-other"]:
        dev_dataset_tuples[testset] = build_test_dataset(
            dataset_key=testset,
            settings=train_settings,
        )

    default_returnn = {
        "returnn_exe": RETURNN_EXE,
        "returnn_root": MINI_RETURNN_ROOT,
    }

    from ...pytorch_networks.ctc.decoder.rasr_ctc_v1 import DecoderConfig as RasrDecoderConfig
    from ...rasr_recog_config import get_tree_timesync_recog_config, get_no_op_label_scorer_config

    # stepwise-stats config on purpose: all RASR recognitions here already ran with it (hash reuse)
    recog_rasr_config, recog_rasr_post_config = get_tree_timesync_recog_config(
        lexicon_file=get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, librispeech_key="train-other-960"),
        collapse_repeated_labels=True,
        label_scorer_config=get_no_op_label_scorer_config(),
        blank_index=vocab_size_without_blank,
        max_beam_size=2048,
        score_threshold=18.0,
        logfile_suffix="recog",
        lm_config=get_arpa_lm_config("4gram", lexicon_file=get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, librispeech_key="train-other-960"), scale=0.0),
    )

    as_training_rasr_config = RasrDecoderConfig(
        rasr_config_file=recog_rasr_config,
        rasr_post_config=recog_rasr_post_config,
        blank_log_penalty=None,
        prior_scale=0.0,  # this will be overwritten internally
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

    network_module_mem_v10 = "ctc.qat_0711.memristor_v10"
    network_module_mem_v11 = "ctc.qat_0711.memristor_v11"
    network_module_mem_v15 = "ctc.qat_0711.memristor_v15"

    from ...pytorch_networks.ctc.qat_0711.memristor_v8_cfg import QuantModelTrainConfigV8 as MemristorModelTrainConfigV8
    from ...pytorch_networks.ctc.qat_0711.memristor_v11_cfg import QuantModelTrainConfigV11 as MemristorModelTrainConfigV11
    from ...pytorch_networks.ctc.qat_0711.memristor_v15_cfg import (
        QuantModelTrainConfigV15 as MemristorModelTrainConfigV15,
        GaussianWeightNoiseConfig,
    )
    # same fields as the torch_memristor class used in noise.py, so asdict() and the hashes are identical
    from synaptogen_ml.memristor_modules import DacAdcHardwareSettings
    from synaptogen_ml.memristor_modules.config import CycleCorrectionSettings

    from ...pytorch_networks.ctc.conformer_1023.i6modelsV1_VGG4LayerActFrontendV1_v6_cfg import (
        SpecaugConfig, VGG4LayerActFrontendV1Config_mod, LogMelFeatureExtractionV1Config,
    )
    from ...pytorch_networks.ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1_cfg import (
        ConformerPosEmbConfig,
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

    prior_train_dac_settings = DacAdcHardwareSettings(
        input_bits=0,
        output_precision_bits=0,
        output_range_bits=0,
        hardware_input_vmax=0.6,
        hardware_output_current_scaling=8020.0,
    )

    memristor_report = {}
    activation_bits = [8]
    memristor_runs = 5

    def _make_frontend_config(dim):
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
            out_features=dim,
            activation=None,
        )

    _NO_WEIGHT_NOISE = object()  # sentinel: distinguish "not passed" from an explicit None (no-noise control)

    def _make_model_config_kwargs(dim, weight_noise=_NO_WEIGHT_NOISE):
        d = dict(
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
            quantize_output=False,
            converter_hardware_settings=prior_train_dac_settings,
            quant_in_linear=True,
            num_cycles=0,
            correction_settings=None,
            pos_emb_config=pos_emb_cfg,
            module_list=["ff", "conv", "mhsa", "ff"],
            module_scales=[0.5, 1.0, 1.0, 0.5],
            aux_ctc_loss_layers=None,
            aux_ctc_loss_scales=None,
            dropout_broadcast_axes=None,
        )
        if weight_noise is not _NO_WEIGHT_NOISE:
            d["weight_noise"] = weight_noise
        return d

    # ideal-programming settings, verbatim from bpe_ls960_0426_noise
    train_dac_settings_ideal = DacAdcHardwareSettings(
        input_bits=8,
        output_precision_bits=4,
        output_range_bits=4,
        hardware_input_vmax=0.6,
        hardware_output_current_scaling=5476.0,
    )
    posenc_dac_settings_ideal = DacAdcHardwareSettings(
        input_bits=8,
        output_precision_bits=1,
        output_range_bits=7,
        hardware_input_vmax=0.6,
        hardware_output_current_scaling=5476.0,
    )

    def _ideal_config(cfg):
        cfg_ideal = copy.deepcopy(cfg)
        cfg_ideal.correction_settings = CycleCorrectionSettings(
            num_cycles=None,
            test_input_value=None,
            relative_deviation=None,
            ideal_programming=True
        )
        return cfg_ideal

    # --- dump arms: all on the readout-API pin, so the arms differ only in the noise model ---
    dump_cycles = [1, 2, 3]
    dump_readout_noises = ["legacy", "off"]
    ideal_dump_readout_noises = ["legacy", "off", "physical"]  # was dump_readout_noises before 2026-10-07
    ideal_dump_cycles = [1]
    main_readout_noise = "legacy"
    # 2026-10-07: corrected constants via readout_noise="physical" (v6 pin): own recognitions + dumps,
    # with and without output quantizers (see _wire_physical)
    physical_readout_noises = ["physical"]
    physical_no_outq = [False, True]
    # 2026-10-13: learned corrector (device -> digital log-probs) on the dumps, train chips 1-2, test chip 3
    corrector_splits = [(["cycle_1", "cycle_2"], ["cycle_3"])]
    corrector_digital_tag = "_matchedbatch"
    # 2026-10-20: longer training of the per-frame corrector on the same dumps (gauss models had nothing to gain)
    corrector_runs = {
        "": {},
        "_long": {"epochs": 100, "variants": {
            "frame_mlp_h256": {"hidden": 256, "kernel": 1, "layers": 2},
            "frame_mlp_h512": {"hidden": 512, "kernel": 1, "layers": 2},
        }},
    }
    corrector_long_skip = ["gauss"]
    # 2026-10-20: corrector trained on a train-other-500 slice (encoder dumps, chips 1/2/4/5), tested on
    # dev-other chips 1 (seen) and 3 (unseen); baselines only, both readout arms with out-q
    corr_slice_hours = 10.0
    corr_train_cycles = [1, 2, 4, 5]
    corr_test_cycles = [1, 3]
    corr_readout_noises = ["legacy", "physical"]
    corr_set = f"train-other-500-slice{int(corr_slice_hours)}h"
    from i6_experiments.common.datasets.librispeech import get_ogg_zip_dict, get_bliss_corpus_dict
    from i6_core.corpus.filter import FilterCorpusBySegmentsJob
    corr_slice_job = SampleCorpusSegmentsJob(
        ogg_zip=get_ogg_zip_dict("corpora", returnn_root=MINI_RETURNN_ROOT, returnn_python_exe=RETURNN_EXE)["train-other-960"],
        hours=corr_slice_hours,
        seed=0,
        restrict_bliss=get_bliss_corpus_dict()["train-other-500"],
    )
    corr_slice_job.add_alias(eval_prefix + "/data/" + corr_set)
    corr_set_tuple = (
        build_test_dataset(dataset_key="train-other-960", settings=train_settings, segment_file=corr_slice_job.out_segments)[0],
        FilterCorpusBySegmentsJob(get_bliss_corpus_dict()["train-other-960"], corr_slice_job.out_segments, compressed=True).out_corpus,
    )
    corr_dump_sets = {corr_set: corr_set_tuple, "dev-other": dev_dataset_tuples["dev-other"]}

    def _corr_extra_dumps(readout):
        """extra_dumps spec for run_memristor_cycle_eval: encoder dumps on the slice (train chips) and dev-other (test chips)"""
        spec = {"readout_noises": [readout], "decoder_module": "ctc.decoder.greedy_bpe_ctc_quant_v1_dump_enc",
                "output_files": ["encoder.npz"], "name_suffix": "_enc"}
        return [{**spec, "cycles": corr_train_cycles, "dataset_tuples": {corr_set: corr_set_tuple}},
                {**spec, "cycles": corr_test_cycles, "dataset_tuples": {"dev-other": dev_dataset_tuples["dev-other"]}}]

    # new recognitions: no per-frame search stats (legacy rows above keep the config they ran with)
    from ...rasr_recog_config import get_tree_timesync_recog_config_no_stepstats
    recog_rasr_config_nostats, recog_rasr_post_config_nostats = get_tree_timesync_recog_config_no_stepstats(
        lexicon_file=get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, librispeech_key="train-other-960"),
        collapse_repeated_labels=True,
        label_scorer_config=get_no_op_label_scorer_config(),
        blank_index=vocab_size_without_blank,
        max_beam_size=2048,
        score_threshold=18.0,
        logfile_suffix="recog",
        lm_config=get_arpa_lm_config("4gram", lexicon_file=get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, librispeech_key="train-other-960"), scale=0.0),
    )
    rasr_config_memristor_nostats = copy.deepcopy(rasr_config_memristor)
    rasr_config_memristor_nostats.rasr_config_file = recog_rasr_config_nostats
    rasr_config_memristor_nostats.rasr_post_config = recog_rasr_post_config_nostats

    search_jobs = {}  # filled by eval_model: {<search name>/<dataset>: job}, {<name>/<epoch>/prior: path}
    reference_corpus = dev_dataset_tuples["dev-other"][1]
    # 2026-10-07: noisefix (v4 pin) error-pattern arm replaced by the v6 physical dumps; v4 and v6 are not
    # bit-identical on the cluster (readout_test). Re-enable: noisefix_no_outq = [False, True]
    noisefix_prefix = prefix_name + "/noisefix"
    # noisefix_no_outq = [False, True]
    noisefix_no_outq = []

    def _digital_dump(name, train_job, train_args, batch_size=None, dataset_tuples=None,
                      decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1_dump", output_file="logprobs.npz",
                      name_suffix=""):
        """Greedy forward of the digital (QAT) model that also writes output_file; returns {dataset: job}
        (one dataset: the job itself). batch_size: forward batch of the device dumps -> identical
        batches/padding (last pooled frame, conv edge). dataset_tuples default: dev-other."""
        dump_name = eval_prefix + "/" + name + "/dump_digital" + name_suffix + ("_matchedbatch" if batch_size else "")
        dataset_tuples = dataset_tuples or {"dev-other": dev_dataset_tuples["dev-other"]}
        eval_model(
            extra_forward_config={"batch_size": batch_size} if batch_size else None,
            training_name=dump_name,
            train_job=train_job,
            train_args=train_args,
            train_data=train_data_bpe128,
            decoder_config=as_training_greedy_decoder_config,
            dev_dataset_tuples=dataset_tuples,
            result_dict={},
            decoder_module=decoder_module,
            prior_scales=[0.0],
            lm_scales=[0.0],
            import_memristor=True,
            run_rasr=False,
            run_best_4=False,
            run_best=False,
            with_prior=False,
            additional_search_output_files=[output_file],
            search_job_collector=search_jobs,
        )
        epoch = train_job.returnn_config.post_config["num_epochs"]
        jobs = {ds: search_jobs[dump_name + f"/{epoch}/search_lm0.0_prior0.0/{ds}"] for ds in dataset_tuples}
        return jobs["dev-other"] if list(jobs) == ["dev-other"] else jobs

    def _wire_error_patterns(name, epoch, digital_lm_name, digital_greedy_hyp, device_prefix, arm="", multi=False):
        """Error-pattern jobs (greedy, 4-gram lm0.8/prior0.5) of one device arm against the digital model.
        arm: alias tag ("" = legacy + out-q), multi: 4-gram hyps come from a run_rasr_multi sweep job."""
        analysis_prefix = eval_prefix + "/" + name

        def _device_hyp(search, cycle):
            if search != "search_lm0.0_prior0.0" and multi:
                job = search_jobs[f"{device_prefix}/cycle_0_{cycle}/{epoch}/dev-other"]
                return job.out_files["search_out_" + search[len("search_"):] + ".py"]
            return search_jobs[f"{device_prefix}/cycle_0_{cycle}/{epoch}/{search}/dev-other"].out_files["search_out.py"]

        digital_lm_job = search_jobs[f"{digital_lm_name}/{epoch}/search_lm0.8_prior0.5/dev-other"]
        hyps = {}
        for mode, search, digital_hyp in [
            ("greedy", "search_lm0.0_prior0.0", digital_greedy_hyp),
            ("lm0.8_prior0.5", "search_lm0.8_prior0.5", digital_lm_job.out_files["search_out.py"]),
        ]:
            device_hyps = {f"cycle_{c}": _device_hyp(search, c) for c in range(1, memristor_runs + 1)}
            hyps[mode] = (digital_hyp, device_hyps)
            err_job = CompareErrorPatternsJob(
                reference_corpus=reference_corpus,
                digital_hyp=digital_hyp,
                device_hyps=device_hyps,
            )
            out_name = f"{analysis_prefix}/error_patterns_{arm + '_' if arm else ''}{mode}"
            err_job.add_alias(out_name)
            tk.register_output(f"{out_name}/report.txt", err_job.out_report)
            tk.register_output(f"{out_name}/stats.json", err_job.out_stats)
            tk.register_output(f"{out_name}/per_utt.csv", err_job.out_per_utt)
            tk.register_output(f"{out_name}/plots", err_job.out_plots)

        # greedy vs LM breakdown (non-words, dropped pieces, what the LM repairs)
        breakdown_job = GreedyErrorBreakdownJob(
            reference_corpus=reference_corpus,
            lexicon_file=get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, librispeech_key="train-other-960"),
            digital_greedy_hyp=hyps["greedy"][0],
            digital_lm_hyp=hyps["lm0.8_prior0.5"][0],
            device_greedy_hyps=hyps["greedy"][1],
            device_lm_hyps=hyps["lm0.8_prior0.5"][1],
        )
        out_name = f"{analysis_prefix}/greedy_breakdown{'_' + arm if arm else ''}"
        breakdown_job.add_alias(out_name)
        tk.register_output(f"{out_name}/report.txt", breakdown_job.out_report)
        tk.register_output(f"{out_name}/stats.json", breakdown_job.out_stats)
        tk.register_output(f"{out_name}/per_word.csv", breakdown_job.out_per_word)

    def _dump_job(prefix, epoch, cycle, readout):
        return search_jobs[f"{prefix}/cycle_0_{cycle}_dump_{readout}/{epoch}/search_lm0.0_prior0.0/dev-other"]

    def _wire_posterior_compare(name, epoch, digital_lm_name, digital_dump_jobs, dump_prefix, readout,
                                ideal_dump_prefix=None, off_arm=False, arm=""):
        """Distribution comparisons of device dumps of `readout` (optionally readout-off chips and ideal dumps),
        one per digital dump variant in digital_dump_jobs ({alias suffix: dump job})."""
        for digital_tag, digital_dump_job in digital_dump_jobs.items():
            _wire_posterior_compare_single(name, epoch, digital_lm_name, digital_dump_job, dump_prefix, readout,
                                           ideal_dump_prefix, off_arm, arm, digital_tag)

    def _wire_posterior_compare_single(name, epoch, digital_lm_name, digital_dump_job, dump_prefix, readout,
                                       ideal_dump_prefix, off_arm, arm, digital_tag):
        out_name = f"{eval_prefix}/{name}/posterior_compare{'_' + arm if arm else ''}{digital_tag}"
        _dump = lambda prefix, c, r: _dump_job(prefix, epoch, c, r).out_files["logprobs.npz"]
        post_job = ComparePosteriorDumpsJob(
            digital_dump=digital_dump_job.out_files["logprobs.npz"],
            device_dumps={f"cycle_{c}": _dump(dump_prefix, c, readout) for c in dump_cycles},
            readout_off_dumps={f"cycle_{c}": _dump(dump_prefix, c, "off") for c in dump_cycles} if off_arm else None,
            ideal_dumps={r: _dump(ideal_dump_prefix, ideal_dump_cycles[0], r) for r in (readout, "off")} if ideal_dump_prefix else None,
            prior_file=search_jobs[f"{digital_lm_name}/{epoch}/prior"],
            reference_corpus=reference_corpus,
            vocab=label_datastream_bpe128.vocab,
        )
        post_job.add_alias(out_name)
        tk.register_output(f"{out_name}/report.txt", post_job.out_report)
        tk.register_output(f"{out_name}/stats.json", post_job.out_stats)
        tk.register_output(f"{out_name}/per_class.npz", post_job.out_per_class)
        tk.register_output(f"{out_name}/per_utt.csv", post_job.out_per_utt)
        tk.register_output(f"{out_name}/plots", post_job.out_plots)

    def _wire_corrector(name, epoch, digital_dump_jobs, dump_prefix, readout, arm=""):
        """Learned posterior corrector per train/test chip split (posterior_corrector.py)."""
        digital = digital_dump_jobs[corrector_digital_tag].out_files["logprobs.npz"]
        for train_cycles, test_cycles in corrector_splits:
            for run_tag, run_kwargs in corrector_runs.items():
                if run_tag and any(s in name for s in corrector_long_skip):
                    continue
                corr_job = TrainPosteriorCorrectorJob(
                    digital_dump=digital,
                    device_dumps={f"cycle_{c}": _dump_job(dump_prefix, epoch, c, readout).out_files["logprobs.npz"]
                                  for c in dump_cycles},
                    train_cycles=train_cycles,
                    test_cycles=test_cycles,
                    reference_corpus=reference_corpus,
                    vocab=label_datastream_bpe128.vocab,
                    **run_kwargs,
                )
                split = "_".join(c.split("_")[-1] for c in train_cycles) + "_to_" + "_".join(c.split("_")[-1] for c in test_cycles)
                out_name = f"{eval_prefix}/{name}/posterior_corrector{'_' + arm if arm else ''}_{split}{run_tag}"
                corr_job.add_alias(out_name)
                tk.register_output(f"{out_name}/report.txt", corr_job.out_report)
                tk.register_output(f"{out_name}/stats.json", corr_job.out_stats)

    def _wire_device_corrector(name, epoch, digital_enc_jobs, dump_prefix):
        """Corrector trained on the slice encoder dumps, one job per readout arm (device_corrector.py)."""
        for readout in corr_readout_noises:
            _enc = lambda c, ds: search_jobs[
                f"{dump_prefix}/cycle_0_{c}_dump_enc_{readout}/{epoch}/search_lm0.0_prior0.0/{ds}"].out_files["encoder.npz"]
            corr_job = TrainDeviceCorrectorJob(
                train_digital=digital_enc_jobs[corr_set].out_files["encoder.npz"],
                train_device={f"cycle_{c}": _enc(c, corr_set) for c in corr_train_cycles},
                test_digital=digital_enc_jobs["dev-other"].out_files["encoder.npz"],
                test_device={f"cycle_{c}": _enc(c, "dev-other") for c in corr_test_cycles},
                reference_corpus=reference_corpus,
                vocab=label_datastream_bpe128.vocab,
            )
            out_name = f"{eval_prefix}/{name}/device_corrector_{readout}_{corr_set}"
            corr_job.add_alias(out_name)
            tk.register_output(f"{out_name}/report.txt", corr_job.out_report)
            tk.register_output(f"{out_name}/stats.json", corr_job.out_stats)

    def _wire_analysis(name, epoch, digital_lm_name, digital_greedy_hyp, digital_dump_jobs, device_prefix,
                       dump_prefix, ideal_dump_prefix, full_arms):
        """Legacy arm (finished recognitions): error patterns (greedy, 4-gram) + distribution comparison."""
        _wire_error_patterns(name, epoch, digital_lm_name, digital_greedy_hyp, device_prefix)
        _wire_posterior_compare(name, epoch, digital_lm_name, digital_dump_jobs, dump_prefix, main_readout_noise,
                                ideal_dump_prefix=ideal_dump_prefix if full_arms else None, off_arm=full_arms)
        _wire_corrector(name, epoch, digital_dump_jobs, dump_prefix, main_readout_noise)

    def _wire_physical(name, epoch, digital_lm_name, digital_greedy_hyp, digital_dump_jobs, physical_prefix,
                       dump_prefix, ideal_dump_prefix, full_arms, corr_dumps=False, **cycle_eval_kwargs):
        """Corrected readout constants (v6 pin): new greedy + 4-gram recognitions (5 chips, same conversions as
        legacy), dumps on dump_cycles, then error patterns + distribution comparison, with and without out-q.
        corr_dumps: also the slice/dev-other encoder dumps for the device corrector (out-q only)."""
        for readout in physical_readout_noises:
            for no_outq in physical_no_outq:
                tag = readout + ("_no_outq" if no_outq else "")
                run_memristor_cycle_eval(
                    **cycle_eval_kwargs,
                    recog_name_prefix=physical_prefix.format(readout=readout),
                    rasr_config=rasr_config_memristor_nostats,
                    greedy_config=greedy_decoder_memristor,
                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                    prior_scales=[0.5],
                    lm_scales=[0.8],
                    max_runs=memristor_runs,
                    report_dict=memristor_report,
                    fast_inference=True,
                    no_outq=no_outq,
                    readout_noise=readout,
                    dump_cycles=dump_cycles,
                    dump_readout_noises=[readout],
                    dump_decoder_config=greedy_decoder_memristor,
                    dump_name_prefix=dump_prefix,
                    search_job_collector=search_jobs,
                    extra_dumps=_corr_extra_dumps(readout) if (corr_dumps and not no_outq) else None,
                )
                _wire_error_patterns(name, epoch, digital_lm_name, digital_greedy_hyp,
                                     physical_prefix.format(readout=readout) + ("_no_outq" if no_outq else ""), arm=tag)
                # readout-off chips and ideal dumps exist only with out-q
                _wire_posterior_compare(name, epoch, digital_lm_name, digital_dump_jobs,
                                        dump_prefix + ("_no_outq" if no_outq else ""), readout,
                                        ideal_dump_prefix=ideal_dump_prefix if (full_arms and not no_outq) else None,
                                        off_arm=full_arms and not no_outq, arm=tag)
                _wire_corrector(name, epoch, digital_dump_jobs, dump_prefix + ("_no_outq" if no_outq else ""),
                                readout, arm=tag)

    # --- baselines (v10 training, v11 recognition), verbatim from bpe_ls960_0426_noise ---
    FINETUNE_MODELS = {}
    for epochs in [1000]:
        for activation_bit in activation_bits:
            for dim in [512]:
                for weight_bit in [8, 4]:
                    model_config = MemristorModelTrainConfigV8(
                        **_make_model_config_kwargs(dim),
                        weight_bit_prec=weight_bit,
                        activation_bit_prec=activation_bit,
                        weight_noise_func=None,
                        weight_noise_values=None,
                        weight_noise_start_epoch=None,
                    )
                    for seed in [0]:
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
                            "batch_size": 360 * 16000,
                            "max_seq_length": {"audio_features": 35 * 16000},
                            "accum_grad_multiple_step": 1,
                            "gradient_clip_norm": 1.0,
                            "seed": seed,
                            "torch_amp_options": {"dtype": "bfloat16"},
                        }
                        train_args = {
                            "config": train_config_24gbgpu,
                            "network_module": network_module_mem_v10,
                            "net_args": {"model_config_dict": asdict(model_config)},
                            "debug": False,
                            "post_config": {"num_workers_per_gpu": 8},
                            "use_speed_perturbation": True,
                        }
                        model_name = network_module_mem_v10 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}"
                        training_name = prefix_name + "/" + model_name
                        train_job = training(training_name, train_data_bpe128, train_args, num_epochs=epochs, **default_returnn)
                        FINETUNE_MODELS[training_name] = train_job.out_checkpoints[epochs]
                        if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                            # hash guard: every training here must already exist; never train from this config
                            train_job.hold()

                        run_non_memristor_eval(
                            training_name=training_name,
                            train_job=train_job,
                            train_args=train_args,
                            train_data=train_data_bpe128,
                            rasr_config=as_training_rasr_config,
                            greedy_config=as_training_greedy_decoder_config,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            rasr_prior_scales=rasr_prior_scales,
                            rasr_lm_scales=rasr_lm_scales,
                            report_dict=memristor_report,
                            search_job_collector=search_jobs,
                        )

                        device_name = network_module_mem_v11 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}"
                        run_memristor_cycle_eval(
                            train_job=train_job,
                            train_data=train_data_bpe128,
                            train_config=train_config_24gbgpu,
                            model_config=model_config,
                            recog_name_prefix=prefix_name + "/" + device_name,
                            rasr_config=rasr_config_memristor,
                            greedy_config=greedy_decoder_memristor,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            prior_scales=[0.5],
                            lm_scales=[0.8],
                            batch_size=3500000 if weight_bit not in [8] else 2500000,
                            max_runs=memristor_runs,
                            report_dict=memristor_report,
                            prior_network_module=network_module_mem_v10,
                            recog_network_module=network_module_mem_v11,
                            recog_model_config_class=MemristorModelTrainConfigV11,
                            final_name=prefix_name + "/" + device_name + "_fixed_cycle",
                            search_gpu=11,
                            search_gpu_type="rtx_2080",
                            fast_inference=True,
                            dump_cycles=dump_cycles,
                            dump_readout_noises=dump_readout_noises,
                            dump_decoder_config=greedy_decoder_memristor,
                            dump_name_prefix=eval_prefix + "/" + device_name,
                            search_job_collector=search_jobs,
                            extra_dumps=_corr_extra_dumps("legacy") if "legacy" in corr_readout_noises else None,
                        )

                        ideal_name = network_module_mem_v11 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_ideal_seed_{seed}"
                        run_memristor_cycle_eval(
                            train_job=train_job,
                            train_data=train_data_bpe128,
                            train_config=train_config_24gbgpu,
                            model_config=_ideal_config(model_config),
                            recog_name_prefix=prefix_name + "/" + ideal_name,
                            rasr_config=rasr_config_memristor,
                            greedy_config=None,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            prior_scales=[0.5],
                            lm_scales=[0.8],
                            batch_size=3500000 if weight_bit not in [8] else 2500000,
                            max_runs=2,
                            report_dict=memristor_report,
                            prior_network_module=network_module_mem_v10,
                            recog_network_module=network_module_mem_v11,
                            recog_model_config_class=MemristorModelTrainConfigV11,
                            final_name=prefix_name + "/" + network_module_mem_v11 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}_fixed_ideal",
                            search_gpu=11,
                            search_gpu_type="rtx_2080",
                            fast_inference=True,
                            recog_dac_settings=train_dac_settings_ideal,
                            posenc_dac_settings=posenc_dac_settings_ideal,
                            dump_cycles=ideal_dump_cycles,
                            dump_readout_noises=ideal_dump_readout_noises,
                            dump_decoder_config=greedy_decoder_memristor,
                            dump_name_prefix=eval_prefix + "/" + ideal_name,
                            search_job_collector=search_jobs,
                        )

                        digital_dump_job = _digital_dump(model_name, train_job, train_args)
                        # 2026-10-08: second digital dump with the device batching (identical padding); old one kept
                        digital_dump_jobs = {"": digital_dump_job, "_matchedbatch": _digital_dump(
                            model_name, train_job, train_args, batch_size=3500000 if weight_bit not in [8] else 2500000)}
                        digital_greedy_job = search_jobs[f"{training_name}/greedy/{epochs}/search_lm0.0_prior0.0/dev-other"]
                        _wire_analysis(
                            name=model_name,
                            epoch=epochs,
                            digital_lm_name=training_name,
                            digital_greedy_hyp=digital_greedy_job.out_files["search_out.py"],
                            digital_dump_jobs=digital_dump_jobs,
                            device_prefix=prefix_name + "/" + device_name,
                            dump_prefix=eval_prefix + "/" + device_name,
                            ideal_dump_prefix=eval_prefix + "/" + ideal_name,
                            full_arms=True,
                        )
                        _wire_physical(
                            name=model_name,
                            epoch=epochs,
                            digital_lm_name=training_name,
                            digital_greedy_hyp=digital_greedy_job.out_files["search_out.py"],
                            digital_dump_jobs=digital_dump_jobs,
                            physical_prefix=eval_prefix + "/" + network_module_mem_v11 + "_v6_{readout}" + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}",
                            dump_prefix=eval_prefix + "/" + device_name,
                            ideal_dump_prefix=eval_prefix + "/" + ideal_name,
                            full_arms=True,
                            train_job=train_job,
                            train_data=train_data_bpe128,
                            train_config=train_config_24gbgpu,
                            model_config=model_config,
                            batch_size=3500000 if weight_bit not in [8] else 2500000,
                            prior_network_module=network_module_mem_v10,
                            recog_network_module=network_module_mem_v11,
                            recog_model_config_class=MemristorModelTrainConfigV11,
                            corr_dumps="physical" in corr_readout_noises,
                        )
                        # 2026-10-20: digital encoder dumps (slice + dev-other, device batching) + slice-trained corrector
                        digital_enc_jobs = _digital_dump(
                            model_name, train_job, train_args, batch_size=3500000 if weight_bit not in [8] else 2500000,
                            dataset_tuples=corr_dump_sets, decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1_dump_enc",
                            output_file="encoder.npz", name_suffix="_enc")
                        _wire_device_corrector(model_name, epochs, digital_enc_jobs, eval_prefix + "/" + device_name)

                        for no_outq in noisefix_no_outq:
                            noisefix_name = network_module_mem_v11 + f"_newsynap_noisefix_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_fixed_multi_sweep_seed_{seed}"
                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_24gbgpu,
                                model_config=model_config,
                                recog_name_prefix=noisefix_prefix + "/" + noisefix_name,
                                rasr_config=rasr_config_memristor,
                                greedy_config=greedy_decoder_memristor,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.3, 0.4, 0.5, 0.6, 0.7],
                                lm_scales=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
                                batch_size=3500000,
                                max_runs=memristor_runs,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v10,
                                recog_network_module=network_module_mem_v11,
                                recog_model_config_class=MemristorModelTrainConfigV11,
                                search_gpu=48,
                                run_rasr_multi=True,
                                num_search_workers=9,
                                fast_inference=True,
                                no_outq=no_outq,
                                search_job_collector=search_jobs,
                            )
                            _wire_error_patterns(
                                name=model_name,
                                epoch=epochs,
                                digital_lm_name=training_name,
                                digital_greedy_hyp=digital_greedy_job.out_files["search_out.py"],
                                device_prefix=noisefix_prefix + "/" + noisefix_name + ("_no_outq" if no_outq else ""),
                                arm="noisefix" + ("_no_outq" if no_outq else ""),
                                multi=True,
                            )

    # --- noise finetune + matched-passes control (v15), verbatim from bpe_ls960_0426_noise ---
    outdist_noise_configs = [
        (GaussianWeightNoiseConfig(dev=0.05, start_epoch=1), "gauss0.05_ep1"),
        (None, "nonoise"),
    ]
    full_arm_models = ["gauss0.05_ep1"]  # the control only gets the digital + device dumps
    for finetune_epochs in [250]:
        for activation_bit in activation_bits:
            for dim in [512]:
                for weight_bit in [8, 4]:
                    for dropout in [0.1]:
                        for noise_cfg, noise_name in outdist_noise_configs:
                            cfg_kwargs = _make_model_config_kwargs(dim, weight_noise=noise_cfg)
                            model_config = MemristorModelTrainConfigV15(
                                **cfg_kwargs,
                                weight_bit_prec=weight_bit,
                                activation_bit_prec=activation_bit,
                                pos_enc_converter_hardware_settings=prior_train_dac_settings,
                                weight_pruning=None,
                                weight_dropout=0.0,
                            )
                            model_config.module_list =["ff", "mhsa","conv", "ff"]
                            for seed in [0]:
                                baseline_prefix = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor/noise"
                                base_checkpoint_name = baseline_prefix + "/" + network_module_mem_v10 + f"_{1000 // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}"
                                train_config_24gbgpu = {
                                    "optimizer": {
                                        "class": "radam",
                                        "epsilon": 1e-12,
                                        "weight_decay": 1e-2,
                                        "decoupled_weight_decay": True,
                                    },
                                    "learning_rates": list(np.linspace(7e-6, 1e-4, finetune_epochs // 2)) + list(np.linspace(1e-4, 1e-7, finetune_epochs // 2)),
                                    "batch_size": 360 * 16000,
                                    "max_seq_length": {"audio_features": 35 * 16000},
                                    "accum_grad_multiple_step": 1,
                                    "gradient_clip_norm": 1.0,
                                    "seed": seed,
                                    "torch_amp_options": {"dtype": "bfloat16"},
                                    "preload_from_files": {
                                        "model": {
                                            "filename": FINETUNE_MODELS[base_checkpoint_name],
                                            "init_for_train": True,
                                            "ignore_missing": False,
                                        }
                                    },
                                }
                                train_args = {
                                    "config": train_config_24gbgpu,
                                    "network_module": network_module_mem_v15,
                                    "net_args": {"model_config_dict": asdict(model_config)},
                                    "debug": False,
                                    "post_config": {"num_workers_per_gpu": 8},
                                    "use_speed_perturbation": True,
                                }
                                model_name = network_module_mem_v15 + f"_{finetune_epochs // 10}eps_from{1000 // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_noise_{noise_name}_drop{dropout}_seed_{seed}"
                                training_name = prefix_name + "/" + model_name
                                train_job = training(training_name, train_data_bpe128, train_args,
                                                     num_epochs=finetune_epochs, **default_returnn)
                                if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                                    # hash guard: every training here must already exist; never train from this config
                                    train_job.hold()

                                prior_config = copy.deepcopy(model_config)
                                prior_config.weight_noise = None
                                prior_args = copy.deepcopy(train_args)
                                prior_args["net_args"] = {"model_config_dict": asdict(prior_config)}

                                results = {}
                                results, best_params_job = eval_model(
                                    training_name=training_name + "_without_noise",
                                    train_job=train_job,
                                    train_args=prior_args,
                                    train_data=train_data_bpe128,
                                    decoder_config=as_training_rasr_config,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    result_dict=results,
                                    decoder_module="ctc.decoder.rasr_ctc_v1",
                                    prior_scales=rasr_prior_scales,
                                    lm_scales=rasr_lm_scales,
                                    prior_args=prior_args,
                                    import_memristor=True,
                                    get_best_params=True,
                                    run_rasr=True,
                                    run_best_4=False,
                                    run_best=False,
                                    search_job_collector=search_jobs,
                                )
                                generate_report(results=results, exp_name=training_name + "/without_noise")
                                memristor_report[training_name + "/without_noise"] = results

                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_24gbgpu,
                                    model_config=prior_config,
                                    recog_name_prefix=training_name,
                                    rasr_config=rasr_config_memristor,
                                    greedy_config=greedy_decoder_memristor,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    prior_scales=[0.5],
                                    lm_scales=[0.8],
                                    batch_size=3500000 if weight_bit not in [8] else 2500000,
                                    max_runs=memristor_runs,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v15,
                                    recog_network_module=network_module_mem_v15,
                                    recog_model_config_class=MemristorModelTrainConfigV15,
                                    final_name=training_name + "_cycle",
                                    fast_inference=True,
                                    dump_cycles=dump_cycles,
                                    dump_readout_noises=dump_readout_noises if noise_name in full_arm_models else [main_readout_noise],
                                    dump_decoder_config=greedy_decoder_memristor,
                                    dump_name_prefix=eval_prefix + "/" + model_name,
                                    search_job_collector=search_jobs,
                                )

                                ideal_name = network_module_mem_v15 + f"_{finetune_epochs // 10}eps_from{1000 // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_noise_{noise_name}_drop{dropout}_ideal_seed_{seed}"
                                if noise_name in full_arm_models:
                                    run_memristor_cycle_eval(
                                        train_job=train_job,
                                        train_data=train_data_bpe128,
                                        train_config=train_config_24gbgpu,
                                        model_config=_ideal_config(prior_config),
                                        recog_name_prefix=prefix_name + "/" + ideal_name,
                                        rasr_config=rasr_config_memristor,
                                        greedy_config=greedy_decoder_memristor,
                                        dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                        prior_scales=[0.5],
                                        lm_scales=[0.8],
                                        batch_size=3500000 if weight_bit not in [8] else 2500000,
                                        max_runs=2,
                                        report_dict=memristor_report,
                                        prior_network_module=network_module_mem_v15,
                                        recog_network_module=network_module_mem_v15,
                                        recog_model_config_class=MemristorModelTrainConfigV15,
                                        final_name=training_name + "_ideal_fixed_cycle",
                                        recog_dac_settings=train_dac_settings_ideal,
                                        posenc_dac_settings=posenc_dac_settings_ideal,
                                        fast_inference=True,
                                        dump_cycles=ideal_dump_cycles,
                                        dump_readout_noises=ideal_dump_readout_noises,
                                        dump_decoder_config=greedy_decoder_memristor,
                                        dump_name_prefix=eval_prefix + "/" + ideal_name,
                                        search_job_collector=search_jobs,
                                    )

                                # digital greedy of the finetunes did not exist: the dump job provides it
                                digital_dump_job = _digital_dump(model_name, train_job, prior_args)
                                # 2026-10-08: second digital dump with the device batching (identical padding); old one kept
                                digital_dump_jobs = {"": digital_dump_job, "_matchedbatch": _digital_dump(
                                    model_name, train_job, prior_args, batch_size=3500000 if weight_bit not in [8] else 2500000)}
                                _wire_analysis(
                                    name=model_name,
                                    epoch=finetune_epochs,
                                    digital_lm_name=training_name + "_without_noise",
                                    digital_greedy_hyp=digital_dump_job.out_files["search_out.py"],
                                    digital_dump_jobs=digital_dump_jobs,
                                    device_prefix=training_name,
                                    dump_prefix=eval_prefix + "/" + model_name,
                                    ideal_dump_prefix=eval_prefix + "/" + ideal_name,
                                    full_arms=noise_name in full_arm_models,
                                )
                                _wire_physical(
                                    name=model_name,
                                    epoch=finetune_epochs,
                                    digital_lm_name=training_name + "_without_noise",
                                    digital_greedy_hyp=digital_dump_job.out_files["search_out.py"],
                                    digital_dump_jobs=digital_dump_jobs,
                                    physical_prefix=eval_prefix + "/" + network_module_mem_v15 + "_v6_{readout}" + f"_{finetune_epochs // 10}eps_from{1000 // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_noise_{noise_name}_drop{dropout}_seed_{seed}",
                                    dump_prefix=eval_prefix + "/" + model_name,
                                    ideal_dump_prefix=eval_prefix + "/" + ideal_name,
                                    full_arms=noise_name in full_arm_models,
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_24gbgpu,
                                    model_config=prior_config,
                                    batch_size=3500000 if weight_bit not in [8] else 2500000,
                                    prior_network_module=network_module_mem_v15,
                                    recog_network_module=network_module_mem_v15,
                                    recog_model_config_class=MemristorModelTrainConfigV15,
                                )

                                for no_outq in noisefix_no_outq:
                                    noisefix_name = network_module_mem_v15 + f"_newsynap_noisefix_{finetune_epochs // 10}eps_from{1000 // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_noise_{noise_name}_drop{dropout}_multi_sweep_seed_{seed}"
                                    run_memristor_cycle_eval(
                                        train_job=train_job,
                                        train_data=train_data_bpe128,
                                        train_config=train_config_24gbgpu,
                                        model_config=prior_config,
                                        recog_name_prefix=noisefix_prefix + "/" + noisefix_name,
                                        rasr_config=rasr_config_memristor,
                                        greedy_config=greedy_decoder_memristor,
                                        dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                        prior_scales=[0.2, 0.3, 0.4, 0.5, 0.6],
                                        lm_scales=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
                                        batch_size=3500000,
                                        max_runs=memristor_runs,
                                        report_dict=memristor_report,
                                        prior_network_module=network_module_mem_v15,
                                        recog_network_module=network_module_mem_v15,
                                        recog_model_config_class=MemristorModelTrainConfigV15,
                                        search_gpu=48,
                                        run_rasr_multi=True,
                                        num_search_workers=9,
                                        fast_inference=True,
                                        no_outq=no_outq,
                                        search_job_collector=search_jobs,
                                    )
                                    _wire_error_patterns(
                                        name=model_name,
                                        epoch=finetune_epochs,
                                        digital_lm_name=training_name + "_without_noise",
                                        digital_greedy_hyp=digital_dump_job.out_files["search_out.py"],
                                        device_prefix=noisefix_prefix + "/" + noisefix_name + ("_no_outq" if no_outq else ""),
                                        arm="noisefix" + ("_no_outq" if no_outq else ""),
                                        multi=True,
                                    )

    tk.register_report("reports/lbs/v2/memristor_outdist", partial(build_qat_report_v2, memristor_report),
                       required=memristor_report, update_frequency=400)

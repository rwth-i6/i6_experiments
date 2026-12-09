"""
Loquacious medium (2500 h) transfer of the MEMRISYS energy-paper methods (2026-12-01, session energy-loq):
structured / unstructured pruning (v16), per-tile uniform / clipped / tapered precision (v17), all as finetunes of
the 8-bit 40-pass v9 base. Plan, row table and decisions: observations/chains/energy-loq.state.md.

Names count FULL passes like the other Loquacious files (PARTITION_EPOCH 25): ft4eps = 100 sub-epochs = 4 passes,
ft10eps = 250 sub-epochs = 10 passes. Check: energy_transfer_test.py (CPU, no manager).
"""
from sisyphus import tk

import copy
import os
from dataclasses import asdict
from functools import partial
from typing import cast

import numpy as np

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream

from ...data.common import DatasetSettings, build_short_dev_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...default_tools import RETURNN_EXE, MINI_RETURNN_ROOT
from ...lm import get_arpa_lm_config
from ...pipeline import training, prepare_asr_model, search
from ...report import generate_report, multi_scale_cycle_report_format
from ...rasr_recog_config import get_tree_timesync_recog_config_no_stepstats, get_no_op_label_scorer_config
from ...tune_eval import eval_model

PARTITION_EPOCH = 25
BASE_EPOCHS = 1000  # 40 passes
NETWORK_MODULE_V9 = "ctc.memristor_1025.memristor_v9"
NETWORK_MODULE_V16 = "ctc.memristor_1025.claude.memristor_v16"
NETWORK_MODULE_V17 = "ctc.memristor_1025.claude.memristor_v17_dynmic_prec"
ENERGY_DECODER_MODULE = "ctc.memristor_1025.claude.rasr_ctc_v1_batched_fast_energy"
# CYCLE_LM_SCALE = 0.6  # until 2026-12-01: single device point lm 0.6 / prior 0.5 (noise.py's medium point)
# CYCLE_PRIOR_SCALE = 0.5
# fixed comparison point = digital optimum of the 8-bit base; also the scales of the energy forward
CYCLE_LM_SCALE = 0.6
CYCLE_PRIOR_SCALE = 0.3
# device cycles: one multi-scale search per cycle (user 2026-12-01); contains lm 0.6 with prior 0.3 and 0.5
MULTI_PRIOR_SCALES = [0.2, 0.3, 0.4, 0.5, 0.6]
MULTI_LM_SCALES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
RASR_PRIOR_SCALES = [0.2, 0.3, 0.4, 0.5]
RASR_LM_SCALES = [0.4, 0.5, 0.6, 0.7, 0.8]
CYCLE_BATCH_SIZE = 2500000  # one value for all rows (device WER and pos-enc energy depend on the batching)
NUM_CYCLES = 5
# hours per finetune length (sub-epochs); estimate from the LibriSpeech chains, submitted as 12 h c25g segments
TRAIN_TIME_H = {100: 18, 250: 36}
ENERGY_MEASURE_ARGS = {
    "detail": "summary",
    "raw_batches": 0,
    "raw_layers": [],
    "raw_max_rows": 0,
    "raw_dtype": "float16",
    "percell_map_layers": [],
    "enabled": True,
    "input_stats": True,
}


def ff_only_observer_excludes(num_layers: int = 12):
    """Copy of get_observer_excludes (librispeech .../ctc_bpe/memristor.py), the "newobs" preload list. Its mhsa / conv
    indices are swapped vs the checkpoint order, so only the ff blocks reset; kept so both corpora get the same treatment."""
    excludes = []
    checkpoint_prefix = "conformer.module_list"
    for layer in range(num_layers):
        excludes.extend(
            [
                f"{checkpoint_prefix}.{layer}.module_list.0.linear_ff.weight_quantizer",
                f"{checkpoint_prefix}.{layer}.module_list.0.linear_out.weight_quantizer",
                f"{checkpoint_prefix}.{layer}.module_list.0.lin_1_out_quant",
                f"{checkpoint_prefix}.{layer}.module_list.0.lin_1_in_quant",
                f"{checkpoint_prefix}.{layer}.module_list.0.lin_2_out_quant",
                f"{checkpoint_prefix}.{layer}.module_list.0.lin_2_in_quant",
                f"{checkpoint_prefix}.{layer}.module_list.1.pconv_2_out_quant",
                f"{checkpoint_prefix}.{layer}.module_list.1.dconv_1_out_quant",
                f"{checkpoint_prefix}.{layer}.module_list.1.pconv_2_in_quant",
                f"{checkpoint_prefix}.{layer}.module_list.1.pointwise_conv2.weight_quantizer",
                f"{checkpoint_prefix}.{layer}.module_list.1.depthwise_conv.weight_quantizer",
                f"{checkpoint_prefix}.{layer}.module_list.1.dconv_1_in_quant",
                f"{checkpoint_prefix}.{layer}.module_list.1.pointwise_conv1.weight_quantizer",
                f"{checkpoint_prefix}.{layer}.module_list.1.pconv_1_out_quant",
                f"{checkpoint_prefix}.{layer}.module_list.1.pconv_1_in_quant",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj_in_quant",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.linear_pos.weight_quantizer",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.qkv_proj.weight_quantizer",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj_out_quant",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj.weight_quantizer",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.learn_emb_out_quant",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.in_proj_out_quant",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.learn_emb_in_quant",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.in_proj_in_quant",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.q_quantizer",
                f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.k_quantizer",
                f"{checkpoint_prefix}.{layer}.module_list.3.lin_1_in_quant",
                f"{checkpoint_prefix}.{layer}.module_list.3.linear_ff.weight_quantizer",
                f"{checkpoint_prefix}.{layer}.module_list.3.lin_1_out_quant",
                f"{checkpoint_prefix}.{layer}.module_list.3.lin_2_out_quant",
                f"{checkpoint_prefix}.{layer}.module_list.3.linear_out.weight_quantizer",
                f"{checkpoint_prefix}.{layer}.module_list.3.lin_2_in_quant",
            ]
        )
    return excludes


def _stretch_prec_pattern(pattern, out_features, tile_size=128):
    """one precision per 128-row tile from equally sized bands (as in the LibriSpeech memristor_mixed_prec.py)"""
    num_tiles = out_features // tile_size
    assert num_tiles % len(pattern) == 0, (num_tiles, pattern)
    return [prec for prec in pattern for _ in range(num_tiles // len(pattern))]


def tile_layout(taper, qkv, pconv, scalar, dim=512):
    """per-layer precision spec, row-band variant of the LibriSpeech _tile_layout: taper = bands of the large linears,
    qkv = [q, k, v] bands, pconv = bands of the pointwise convs, scalar = learn_emb / dconv"""
    return {
        "ff": {"lin_1": _stretch_prec_pattern(taper, dim * 4), "lin_2": _stretch_prec_pattern(taper, dim)},
        "mhsa": {
            "W_i": _stretch_prec_pattern(qkv, 3 * dim),
            "W_o": _stretch_prec_pattern(taper, dim),
            "learn_emb": scalar,
        },
        "conv": {
            "pconv_1": _stretch_prec_pattern(pconv, 2 * dim),
            "pconv_2": _stretch_prec_pattern(pconv, dim),
            "dconv": scalar,
        },
    }


def _uniform_layout(bits, scalar=None):
    return tile_layout([bits], [bits] * 3, [bits], bits if scalar is None else scalar)


def _energy_summary_report(energy_stats):
    """one line per row: path of the energy_summary.json of cycle 1"""
    return "\n".join(f"{key}: {path}" for key, path in sorted(energy_stats.items()))


def _transfer_report(rows):
    """short-dev WER table: digital LM = best of its grid; device LM = mean over the cycles at the best-mean scale
    pair of the grid and at the fixed point; greedy = mean over the cycles"""
    import re
    from i6_core.util import instanciate_delayed

    def _values(dic):
        dic = copy.deepcopy(dic)
        instanciate_delayed(dic)
        return {k: float(v) for k, v in dic.items() if v is not None}

    def _stat(vals):
        return f"{np.mean(vals):.2f} ({min(vals):.2f}-{max(vals):.2f}, n={len(vals)})" if vals else "pending"

    def _device(dic):
        """(best-mean scale pair column, fixed-point column) from keys .../search_lm<lm>_prior<prior>/dev"""
        per_scale = {}
        for key, wer in _values(dic).items():
            match = re.search(r"search_lm([\d.]+)_prior([\d.]+)/", key)
            per_scale.setdefault((float(match.group(1)), float(match.group(2))), []).append(wer)
        if not per_scale:
            return "pending", "pending"
        best = min(per_scale, key=lambda scale: np.mean(per_scale[scale]))
        return (f"{_stat(per_scale[best])} @ lm {best[0]} / prior {best[1]}",
                _stat(per_scale.get((CYCLE_LM_SCALE, CYCLE_PRIOR_SCALE), [])))

    fixed = f"device LM @ lm {CYCLE_LM_SCALE} / prior {CYCLE_PRIOR_SCALE}"
    lines = [
        "Loquacious medium energy transfer, short dev, legacy readout, output quantisers on; "
        "device columns: mean (min-max, n cycles)",
        f"{'row':<52} {'passes':>6} {'digital LM (best scale)':>24} {'digital greedy':>15} "
        f"{'device LM (best-mean scale)':>52} {fixed:>36} {'device greedy':>28}",
    ]
    for key in sorted(rows):
        row = rows[key]
        digital = list(_values(row.get("digital", {})).values())
        digital_greedy = list(_values(row.get("digital_greedy", {})).values())
        device_best, device_fixed = _device(row.get("device", {}))
        lines.append(
            f"{key:<52} {row['passes']:>6} {(f'{min(digital):.2f}' if digital else 'pending'):>24} "
            f"{(f'{min(digital_greedy):.2f}' if digital_greedy else 'pending'):>15} {device_best:>52} "
            f"{device_fixed:>36} {_stat(list(_values(row.get('device_greedy', {})).values())):>28}"
        )
    return "\n".join(lines)


def bpe_loq_medium_1201_energy_transfer(check_only=False):
    """check_only: build the graph and return (train_jobs, rows) for energy_transfer_test.py, no report registered"""
    corpus = "medium"
    # dataset build keeps the baseline prefix so all data jobs and the base QAT training dedup
    baseline_prefix = f"experiments/loquacious/{corpus}/memristor_1025/bpe_ctc_bpe/128"
    prefix_name = baseline_prefix + "/energy_transfer"
    loquacious_key = f"train.{corpus}"
    train_cpu_rqmt = 12

    train_settings_4k = DatasetSettings(
        preemphasis=0.97,
        peak_normalization=True,
        # training
        train_partition_epoch=PARTITION_EPOCH,
        train_seq_ordering="laplace:.4000",
    )

    short_dev_dataset_tuples = {"dev": build_short_dev_dataset(train_settings_4k)}

    default_returnn = {
        "returnn_exe": RETURNN_EXE,
        "returnn_root": MINI_RETURNN_ROOT,
    }

    from ...pytorch_networks.ctc.decoder.rasr_ctc_v1 import DecoderConfig as RasrDecoderConfig
    from ...pytorch_networks.ctc.memristor_1025.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1_cfg import (
        SpecaugConfig,
        VGG4LayerActFrontendV1Config_mod,
        LogMelFeatureExtractionV1Config,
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

    specaug_config = SpecaugConfig(
        repeat_per_n_frames=25,
        max_dim_time=20,
        max_dim_feat=16,
        num_repeat_feat=5,
    )

    frontend_config_sub4 = VGG4LayerActFrontendV1Config_mod(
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
        out_features=512,
        activation=None,
    )

    pos_emb_cfg = ConformerPosEmbConfig(
        learnable_pos_emb=False,
        rel_pos_clip=16,
        with_linear_pos=True,
        with_pos_bias=True,
        separate_pos_emb_per_head=True,
        pos_emb_dropout=0.0,
    )

    global_train_args = {
        "debug": False,
        "use_speed_perturbation": True,
        "post_config": {"num_workers_per_gpu": 4},
    }

    train_data_bpe = build_bpe_training_datasets(
        prefix=baseline_prefix,
        bpe_size=128,
        settings=train_settings_4k,
        use_postfix=False,
        loquacious_key=loquacious_key,
    )

    label_datastream_bpe = cast(LabelDatastream, train_data_bpe.datastreams["labels"])
    vocab_size_without_blank = label_datastream_bpe.vocab_size

    # new wiring: RASR config without stepwise statistics
    recog_rasr_config, recog_rasr_post_config = get_tree_timesync_recog_config_no_stepstats(
        lexicon_file=get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, loquacious_key=loquacious_key),
        collapse_repeated_labels=True,
        label_scorer_config=get_no_op_label_scorer_config(),
        blank_index=vocab_size_without_blank,
        max_beam_size=4096,
        score_threshold=20.0,
        logfile_suffix="recog",
        lm_config=get_arpa_lm_config(
            "default", get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, loquacious_key=loquacious_key), scale=0.0
        ),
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

    from ...pytorch_networks.ctc.decoder.greedy_bpe_ctc_quant_v1 import DecoderConfig as GreedyDecoderConfig

    as_training_greedy_decoder_config = GreedyDecoderConfig(
        returnn_vocab=label_datastream_bpe.vocab,
        turn_off_quant="leave_as_is",
    )
    greedy_decoder_memristor = copy.deepcopy(as_training_greedy_decoder_config)
    greedy_decoder_memristor.turn_off_quant = False

    from ...pytorch_networks.ctc.memristor_1025.memristor_v8_cfg import (
        QuantModelTrainConfigV8 as MemristorModelTrainConfigV8,
    )
    from ...pytorch_networks.ctc.memristor_1025.claude.memristor_v16_cfg import (
        QuantModelTrainConfigV16 as MemristorModelTrainConfigV16,
        TilePruningConfig,
        PercentilePruningConfig as PercentilePruningConfigV2,
    )
    from ...pytorch_networks.ctc.memristor_1025.claude.memristor_v17_dynmic_prec_cfg import (
        QuantModelTrainConfigV16 as MemristorModelTrainConfigV17SubMatrix,
        PercentilePruningConfig as PercentilePruningConfigTile,
    )
    from ...pytorch_networks.ctc.memristor_1025.claude.energy_measure import EnergyMeasureConfig
    from synaptogen_ml.memristor_modules.memristor import DacAdcHardwareSettings

    train_dac_settings = DacAdcHardwareSettings(
        input_bits=0,
        output_precision_bits=0,
        output_range_bits=0,
        hardware_input_vmax=0.6,
        hardware_output_current_scaling=8020.0,
    )
    recog_dac_settings = DacAdcHardwareSettings(
        input_bits=8,
        output_precision_bits=4,
        output_range_bits=4,
        hardware_input_vmax=0.6,
        hardware_output_current_scaling=8020.0,
    )
    posenc_dac_settings = DacAdcHardwareSettings(
        input_bits=8,
        output_precision_bits=1,
        output_range_bits=7,
        hardware_input_vmax=0.6,
        hardware_output_current_scaling=8020.0,
    )

    # graph-time validation of the energy options; the dict is hashed as-is
    energy_args = asdict(EnergyMeasureConfig(**ENERGY_MEASURE_ARGS))

    def _model_config_kwargs(dim, activation_bit):
        return dict(
            feature_extraction_config=fe_config,
            frontend_config=frontend_config_sub4,
            specaug_config=specaug_config,
            pos_emb_config=pos_emb_cfg,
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
            activation_bit_prec=activation_bit,
            quantize_output=False,
            converter_hardware_settings=train_dac_settings,
            pos_enc_converter_hardware_settings=train_dac_settings,
            quant_in_linear=True,
            num_cycles=0,
            correction_settings=None,
            weight_noise=None,
            # v9 ignored module_list (effective order ff, mhsa, conv, ff); v16 / v17 honor it
            module_list=["ff", "mhsa", "conv", "ff"],
            module_scales=[0.5, 1.0, 1.0, 0.5],
            aux_ctc_loss_layers=None,
            aux_ctc_loss_scales=None,
            dropout_broadcast_axes=None,
            weight_dropout=0.0,
        )

    def _net_args(model_config):
        # v17 configs serialise opt-in flags (tile_clip) via to_net_args(); == asdict when no flag is set
        cfg_dict = model_config.to_net_args() if hasattr(model_config, "to_net_args") else asdict(model_config)
        return {"model_config_dict": cfg_dict}

    rows = {}
    train_jobs = {}
    energy_stats = {}

    def _energy_forward(recog_name, train_job, epoch, prior_args, train_args_recog, num_cycles):
        """one recognition with the energy decoder on the converted model of this cycle (conversion / prior shared)"""
        from i6_core.rasr.config import WriteRasrConfigJob

        name = recog_name + f"_{num_cycles}_energy"
        asr_model = prepare_asr_model(
            name + f"/{epoch}",
            train_job,
            prior_args,
            with_prior=True,
            datasets=train_data_bpe,
            get_specific_checkpoint=epoch,
            prior_config={"import_memristor": True},
            split_preparation=True,
            split_args=train_args_recog,
        )
        asr_model.net_args = train_args_recog["net_args"]
        asr_model.network_module = train_args_recog["network_module"] + "_mem_inited"
        decoder_config = copy.deepcopy(rasr_config_memristor)
        decoder_config.rasr_config_file.lib_rasr.lm.scale = CYCLE_LM_SCALE
        decoder_config.prior_scale = CYCLE_PRIOR_SCALE
        decoder_config.rasr_config_file = WriteRasrConfigJob(
            decoder_config.rasr_config_file, decoder_config.rasr_post_config
        ).out_config
        decoder_config.rasr_post_config = None
        search_jobs, _ = search(
            name + f"/{epoch}" + "/search_lm%.1f_prior%.1f" % (CYCLE_LM_SCALE, CYCLE_PRIOR_SCALE),
            forward_config={"batch_size": CYCLE_BATCH_SIZE},
            asr_model=asr_model,
            decoder_module=ENERGY_DECODER_MODULE,
            decoder_args={"config": asdict(decoder_config), "energy": energy_args},
            test_dataset_tuples=short_dev_dataset_tuples,
            use_gpu=True,
            import_memristor="new_v3",  # fast path: column currents + analytic row sums
            run_rasr=True,
            additional_outputs=["energy_report.pkl", "energy_summary.json"],
            **default_returnn,
        )
        assert len(search_jobs) == 1
        search_jobs[0].rqmt["gpu_mem"] = 48
        energy_stats[name] = search_jobs[0].out_files["energy_summary.json"]
        tk.register_output(name + "/energy_summary.json", search_jobs[0].out_files["energy_summary.json"])

    def _run_cycle_loop(train_job, epoch, prior_train_args, prior_model_config, recog_name_prefix,
                        conversion_network_module, max_runs=NUM_CYCLES, greedy=True, energy_cycles=()):
        """device cycles at the fixed point; conversion / recognition on conversion_network_module (+ "_mem_inited"),
        prior on the plain module of prior_train_args"""
        res, res_greedy = {}, {}
        for num_cycles in range(1, max_runs + 1):
            model_config_recog = copy.deepcopy(prior_model_config)
            model_config_recog.converter_hardware_settings = recog_dac_settings
            model_config_recog.num_cycles = num_cycles
            model_config_recog.pos_enc_converter_hardware_settings = posenc_dac_settings

            prior_args = copy.deepcopy(prior_train_args)
            train_args_recog = copy.deepcopy(prior_train_args)
            train_args_recog["net_args"] = _net_args(model_config_recog)
            train_args_recog["network_module"] = conversion_network_module

            recog_name = recog_name_prefix + f"/cycle_{num_cycles // 11}"
            res = eval_model(
                training_name=recog_name + f"_{num_cycles}",
                train_job=train_job,
                train_args=train_args_recog,
                train_data=train_data_bpe,
                decoder_config=rasr_config_memristor,
                dev_dataset_tuples=short_dev_dataset_tuples,
                result_dict=res,
                # decoder_module="ctc.decoder.rasr_ctc_v1_batched_fast",
                # prior_scales=[CYCLE_PRIOR_SCALE], lm_scales=[CYCLE_LM_SCALE],  # single point, before 2026-12-01
                decoder_module="ctc.decoder.rasr_ctc_v1_batched_multi_fast",
                prior_scales=MULTI_PRIOR_SCALES,
                lm_scales=MULTI_LM_SCALES,
                use_gpu=True,
                import_memristor="new_v3",
                extra_forward_config={"batch_size": CYCLE_BATCH_SIZE},
                run_best_4=False,
                run_best=False,
                prior_args=prior_args,
                run_search_on_hpc=False,
                run_rasr=True,
                split_mem_init=True,
                search_gpu=48,
                run_rasr_multi=True,
                num_search_workers=len(MULTI_LM_SCALES),
            )
            if greedy:
                res_greedy = eval_model(
                    training_name=recog_name + f"_{num_cycles}",
                    train_job=train_job,
                    train_args=train_args_recog,
                    train_data=train_data_bpe,
                    decoder_config=greedy_decoder_memristor,
                    dev_dataset_tuples=short_dev_dataset_tuples,
                    result_dict=res_greedy,
                    decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1_fast",
                    prior_scales=[0.0],
                    lm_scales=[0.0],
                    use_gpu=True,
                    import_memristor="new_v3",
                    extra_forward_config={"batch_size": CYCLE_BATCH_SIZE},
                    run_best_4=False,
                    run_best=False,
                    prior_args=None,
                    with_prior=False,
                    run_search_on_hpc=False,
                    run_rasr=False,
                    split_mem_init=True,
                    search_gpu=24,
                )
            if num_cycles in energy_cycles:
                _energy_forward(recog_name, train_job, epoch, prior_args, train_args_recog, num_cycles)
        # generate_report(results=res, exp_name=recog_name_prefix + "_cycle")
        generate_report(results=res, exp_name=recog_name_prefix + "_cycle",
                        report_template=multi_scale_cycle_report_format)
        return res, res_greedy

    def _run_row_evals(row, train_job, epoch, eval_train_args, eval_model_config, training_name, network_module, skips):
        """digital sweep + greedy, device cycles + greedy + energy forward, skip rows; same calls for every row"""
        # digital: LM scale grid + greedy
        row["digital"], _ = eval_model(
            training_name=training_name,
            train_job=train_job,
            train_args=eval_train_args,
            train_data=train_data_bpe,
            decoder_config=as_training_rasr_config,
            dev_dataset_tuples=short_dev_dataset_tuples,
            result_dict={},
            decoder_module="ctc.decoder.rasr_ctc_v1",
            prior_scales=RASR_PRIOR_SCALES,
            lm_scales=RASR_LM_SCALES,
            import_memristor=True,
            get_best_params=True,
            run_rasr=True,
            run_best_4=False,
            run_best=False,
        )
        generate_report(results=row["digital"], exp_name=training_name + "/non_memristor")
        row["digital_greedy"], _ = eval_model(
            training_name=training_name + "/greedy",
            train_job=train_job,
            train_args=eval_train_args,
            train_data=train_data_bpe,
            decoder_config=as_training_greedy_decoder_config,
            dev_dataset_tuples=short_dev_dataset_tuples,
            result_dict={},
            decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1",
            prior_scales=[0.0],
            lm_scales=[0.0],
            import_memristor=True,
            get_best_params=True,
            run_rasr=False,
            run_best_4=False,
            run_best=False,
            with_prior=False,
        )
        # device: 5 cycles on the scale grid + device greedy, energy forward on cycle 1
        row["device"], row["device_greedy"] = _run_cycle_loop(
            train_job=train_job,
            epoch=epoch,
            prior_train_args=eval_train_args,
            prior_model_config=eval_model_config,
            recog_name_prefix=training_name,
            conversion_network_module=network_module,
            energy_cycles=(1,),
        )
        # empty crossbars / arrays / bit lines not read (claude/skip_empty_readout.py), recognition only
        for granularity in skips:
            skip_key = f"{row['key']}_skip{granularity}"
            skip_row = rows[skip_key] = {"training_name": training_name + f"_skip{granularity}",
                                         "passes": row["passes"]}
            skip_row["device"], _ = _run_cycle_loop(
                train_job=train_job,
                epoch=epoch,
                prior_train_args=eval_train_args,
                prior_model_config=eval_model_config,
                recog_name_prefix=training_name + f"_skip{granularity}",
                conversion_network_module=f"{NETWORK_MODULE_V16}_skip_{granularity}",
                greedy=False,
            )

    # --- from-scratch bases (re-declaration of the baseline jobs, same hashes -> no new work) ---
    FINETUNE_MODELS = {}
    for epochs in [BASE_EPOCHS]:
        for activation_bit in [8]:
            # for weight_bit in [8]:
            for weight_bit in [8, 4]:  # 4 bit: re-evaluation row only (user 2026-12-01)
                for seed in [0]:
                    train_config_24gbgpu_amp = {
                        "optimizer": {"class": "adamw", "epsilon": 1e-16, "weight_decay": 1e-2},
                        "learning_rates": list(np.linspace(7e-6, 5e-4, (epochs - 20) // 2))
                                          + list(np.linspace(5e-4, 5e-5, (epochs - 20) // 2))
                                          + list(np.linspace(5e-5, 1e-7, 20)),
                        #############
                        "batch_size": 240 * 16000,
                        "max_seq_length": {"audio_features": 35 * 16000},
                        "accum_grad_multiple_step": 1,
                        "torch_amp_options": {"dtype": "bfloat16"},
                        "gradient_clip_norm": 1.0,
                        "seed": seed,
                    }
                    base_model_config = MemristorModelTrainConfigV8(
                        feature_extraction_config=fe_config,
                        frontend_config=frontend_config_sub4,
                        specaug_config=specaug_config,
                        pos_emb_config=pos_emb_cfg,
                        label_target_size=vocab_size_without_blank,
                        conformer_size=512,
                        num_layers=12,
                        num_heads=8,
                        ff_dim=2048,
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
                        weight_bit_prec=weight_bit,
                        activation_bit_prec=activation_bit,
                        quantize_output=False,
                        converter_hardware_settings=train_dac_settings,
                        quant_in_linear=True,
                        num_cycles=0,
                        correction_settings=None,
                        weight_noise_func=None,
                        weight_noise_values=None,
                        weight_noise_start_epoch=None,
                        module_list=["ff", "conv", "mhsa", "ff"],
                        module_scales=[0.5, 1.0, 1.0, 0.5],
                        aux_ctc_loss_layers=None,
                        aux_ctc_loss_scales=None,
                        dropout_broadcast_axes=None,
                    )
                    train_args = copy.deepcopy(global_train_args)
                    train_args["net_args"] = {"model_config_dict": asdict(base_model_config)}
                    train_args["config"] = train_config_24gbgpu_amp
                    train_args["network_module"] = NETWORK_MODULE_V9
                    training_name = (
                        baseline_prefix + "/" + NETWORK_MODULE_V9
                        + f"_{epochs // PARTITION_EPOCH}eps_{weight_bit}_{activation_bit}_seed_{seed}"
                    )
                    train_job = training(training_name, train_data_bpe, train_args, num_epochs=epochs, **default_returnn)
                    assert os.path.exists(f"{train_job._sis_path()}/finished.run.1") or check_only, (
                        "base training rehashed", train_job._sis_path())
                    FINETUNE_MODELS[training_name] = train_job.out_checkpoints[epochs]
                    # train_jobs["base/w8"] = train_job
                    train_jobs[f"base/w{weight_bit}"] = train_job
                    # re-evaluation on the settings of the finetune rows (user 2026-12-01): v16 per-tensor module,
                    # which takes the v9 state strictly; recognition only, the noise.py rows stay untouched
                    base_eval_config = MemristorModelTrainConfigV16(
                        **_model_config_kwargs(512, activation_bit), weight_bit_prec=weight_bit, weight_pruning=None,
                    )
                    base_eval_args = {
                        "network_module": NETWORK_MODULE_V16,
                        "net_args": _net_args(base_eval_config),
                        "debug": False,
                    }
                    base_eval_name = (
                        prefix_name + "/base/" + NETWORK_MODULE_V16
                        + f"_base{epochs // PARTITION_EPOCH}eps_512dim_w{weight_bit}_a{activation_bit}_seed_{seed}"
                    )
                    base_key = f"base/w{weight_bit}_base{epochs // PARTITION_EPOCH}eps"
                    rows[base_key] = {
                        "key": base_key,
                        "training_name": base_eval_name,
                        "passes": epochs // PARTITION_EPOCH,
                        "network_module": NETWORK_MODULE_V16,
                        "eval_train_args": base_eval_args,
                        "base_job": train_job,
                    }
                    _run_row_evals(rows[base_key], train_job, epochs, base_eval_args, base_eval_config,
                                   base_eval_name, NETWORK_MODULE_V16, [])

    # --- finetunes of the 8-bit base ---
    for finetune_epochs in [100, 250]:  # 4 / 10 passes; 250 = length control (uniform4 only)
        for activation_bit in [8]:
            for dim in [512]:
                for base_weight_bit in [8]:
                    for seed in [0]:
                        base_checkpoint_name = (
                            baseline_prefix + "/" + NETWORK_MODULE_V9
                            + f"_{BASE_EPOCHS // PARTITION_EPOCH}eps_{base_weight_bit}_{activation_bit}_seed_{seed}"
                        )
                        # (alias subfolder, name, module, weight_bit_prec, pruning, opt-in cfg kwargs, skip granularities)
                        variants = [
                            # per-tensor 8 bit: plain finetune (reference) and pruning before quantisation
                            ("range", "per_tensor", NETWORK_MODULE_V16, 8, None, {}, ["arrays", "bitlines"]),
                            ("structured", "tiles0.2_beforequant", NETWORK_MODULE_V16, 8,
                             TilePruningConfig(start_epoch=1, tile_fraction=0.2, prune_before_quant=True), {}, []),
                            ("structured", "tiles0.4_beforequant", NETWORK_MODULE_V16, 8,
                             TilePruningConfig(start_epoch=1, tile_fraction=0.4, prune_before_quant=True), {},
                             ["tiles", "bitlines", "arrays"]),
                            ("unstructured", "pctile0.4_beforequant", NETWORK_MODULE_V16, 8,
                             PercentilePruningConfigV2(start_epoch=1, percentile=0.4, prune_before_quant=True), {}, []),
                            ("unstructured", "pctile0.8_beforequant", NETWORK_MODULE_V16, 8,
                             PercentilePruningConfigV2(start_epoch=1, percentile=0.8, prune_before_quant=True), {},
                             ["arrays", "bitlines"]),
                        ] + [
                            # per-tile uniform precision
                            ("uniform", f"uniform{bits}", NETWORK_MODULE_V17, [_uniform_layout(bits)] * 12, None, {}, [])
                            for bits in [6, 5, 4]
                        ] + [
                            # per-tile clipped range: N bit at the step of the next precision (top plane dropped)
                            ("clip", "uniform3_clip3of7", NETWORK_MODULE_V17, [_uniform_layout(3)] * 12, None,
                             {"tile_clip": {3: 3 / 7}}, []),
                            ("clip", "uniform2_clip1of3", NETWORK_MODULE_V17, [_uniform_layout(2, scalar=3)] * 12, None,
                             {"tile_clip": {2: 1 / 3}}, []),
                            # mixed layouts: q/k = top band, v = lowest band (LibriSpeech taper_sweep / poster row)
                            ("taper", "taper4333_qk4v3", NETWORK_MODULE_V17,
                             [tile_layout([4, 3, 3, 3], [4, 4, 3], [4], 4)] * 12, None, {}, []),
                            ("taper", "taper5443_qk5v4", NETWORK_MODULE_V17,
                             [tile_layout([5, 4, 4, 3], [5, 5, 4], [5], 5)] * 12, None, {}, []),
                            ("taper", "taper8664_qk8v4", NETWORK_MODULE_V17,
                             [tile_layout([8, 6, 6, 4], [8, 8, 4], [8, 6, 6, 4], 8)] * 12, None, {}, []),
                            # combination: per-tile 4 bit + unstructured pruning
                            ("stacked", "uniform4_pctile0.4", NETWORK_MODULE_V17, [_uniform_layout(4)] * 12,
                             PercentilePruningConfigTile(start_epoch=1, percentile=0.4, prune_before_quant=True), {}, []),
                        ]
                        for subfolder, row_name, network_module, weight_bit_prec, pruning_cfg, extra_cfg, skips in variants:
                            if finetune_epochs != 100 and row_name != "uniform4":
                                continue
                            per_tile = network_module == NETWORK_MODULE_V17
                            cfg_class = MemristorModelTrainConfigV17SubMatrix if per_tile else MemristorModelTrainConfigV16
                            model_config = cfg_class(
                                **_model_config_kwargs(dim, activation_bit),
                                weight_bit_prec=weight_bit_prec,
                                weight_pruning=pruning_cfg,
                                **extra_cfg,
                            )
                            # evals without the training-only opt-ins (the clip acts in the training observers only)
                            eval_model_config = copy.deepcopy(model_config)
                            if per_tile:
                                eval_model_config.tile_clip = None
                            preload_opts = {
                                "filename": FINETUNE_MODELS[base_checkpoint_name],
                                "init_for_train": True,
                                "ignore_missing": False,
                                # "newobs" as in the LibriSpeech rows: base observers of the ff blocks are dropped
                                "ignore_params_prefixes": ff_only_observer_excludes(),
                            }
                            if per_tile:
                                # per-tile weight observers do not exist in the base and calibrate from data
                                preload_opts["allowed_missing_suffix"] = [
                                    ".observer.min_val",
                                    ".observer.max_val",
                                    ".observer.eps",
                                ]
                            train_config_finetune = {
                                "optimizer": {
                                    "class": "radam",
                                    "epsilon": 1e-12,
                                    "weight_decay": 1e-2,
                                    "decoupled_weight_decay": True,
                                },
                                "learning_rates": list(np.linspace(7e-6, 1e-4, finetune_epochs // 2))
                                                  + list(np.linspace(1e-4, 1e-7, finetune_epochs // 2)),
                                "batch_size": 240 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": seed,
                                "torch_amp_options": {"dtype": "bfloat16"},
                                "preload_from_files": {"model": preload_opts},
                            }
                            train_args = {
                                "config": train_config_finetune,
                                "network_module": network_module,
                                "net_args": _net_args(model_config),
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 4},
                                "use_speed_perturbation": True,
                            }
                            eval_train_args = copy.deepcopy(train_args)
                            eval_train_args["net_args"] = _net_args(eval_model_config)
                            passes = finetune_epochs // PARTITION_EPOCH
                            training_name = (
                                prefix_name + f"/{subfolder}/" + network_module
                                + f"_ft{passes}eps_from{BASE_EPOCHS // PARTITION_EPOCH}eps"
                                + (f"_submatrix_{row_name}_{dim}dim" if per_tile
                                   else f"_newobs_{row_name}_{dim}dim_w{weight_bit_prec}")
                                + f"_a{activation_bit}_seed_{seed}"
                            )
                            train_job = training(training_name, train_data_bpe, train_args,
                                                 num_epochs=finetune_epochs, **default_returnn)
                            row_key = f"{subfolder}/{row_name}_ft{passes}eps"
                            train_jobs[row_key] = train_job
                            row = rows[row_key] = {
                                "key": row_key,
                                "training_name": training_name,
                                "passes": passes,
                                "network_module": network_module,
                                "train_args": train_args,
                                "eval_train_args": eval_train_args,
                                "skips": skips,
                            }
                            if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):  # sync back was successful
                                train_job.rqmt["cpu"] = train_cpu_rqmt
                                train_job.rqmt["time"] = TRAIN_TIME_H[finetune_epochs]
                                train_job.hold()
                                train_job.move_to_hpc = True
                                # submit as 12h c25g dependency-chain segments
                                train_job.use_new_partition = True
                                if not check_only:
                                    continue  # no eval jobs until the training is pulled

                            _run_row_evals(row, train_job, finetune_epochs, eval_train_args, eval_model_config,
                                           training_name, network_module, skips)

    if check_only:
        return train_jobs, rows

    report_values = {key: {k: row.get(k, {}) for k in ("digital", "digital_greedy", "device", "device_greedy")}
                     for key, row in rows.items()}
    tk.register_report(
        f"reports/loquacious/v2/energy_transfer_{corpus}",
        partial(_transfer_report, rows),
        required=report_values,
        update_frequency=600,
    )
    if energy_stats:
        tk.register_report(
            f"reports/loquacious/v2/energy_transfer_{corpus}_energy",
            partial(_energy_summary_report, energy_stats),
            required=energy_stats,
            update_frequency=600,
        )

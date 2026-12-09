"""
Crossbar array-size study (2026-10-28, energy-orch, user's request): recognition-only re-evaluation of the finished
v10 per-tensor 100-pass w8 / w4 bases with the physical array edge set to 32 / 64 / 128 / 256 instead of the
hard-coded 128. Per-tensor quantisation does not depend on the array, so the checkpoint is unchanged and only the
conversion differs: new recognition module ctc.qat_0711.memristor_v18 (= v11 + ``memristor_array_size`` config
field, own files so no v11 hash moves). Prior jobs (v10 module, unchanged config) are shared with the base study.
Simulator as the chains: legacy readout noise, out-quants on, nostats decoder, 5 device cycles at the noise-study
multi-scale grid, energy forward at lm 0.8 / prior 0.5 (currents only -- more arrays also mean more ADC reads,
see the arrays column; a per-array/ADC energy term is not in the proxy).
ADC arm "fixed" keeps the default DAC/ADC (8 in, 4+4 out bits, current scaling 8020): a 32-row array fills the
ADC range 4x less (resolution loss), a 256-row one saturates earlier. Arm "matched" keeps the 4 precision bits and sets
the range bits to log2(N) - 3 (2 / 3 / 5 for 32 / 64 / 256: adc_max = N LSB steps, i.e. clip value N/16 = 2 / 4 / 16, 8 for
the default; NOT the largest possible partial sum, corrected 2026-11-11); on since 2026-11-03 (user), sizes 32/64/256 only (128 equals the fixed default), no energy
forwards (the current proxy is pre-ADC, same numbers as fixed). The first matched variant (11-03 to 11-05, current
scaling x 128/N) was wrong: that factor is the current-to-value unit conversion, not an ADC gain, so it rescaled the
layer outputs themselves (~100 % WER); its rows carry no suffix and are dead.
Follow-up 2026-11-11 (w4 only, range bits as "matched"): arm "precision" = 32 rows at 5 precision bits and 128 rows
at 3 (test: quantisation noise ~ (dim/N) / 4^precision, so both should match their 4-bit counterpart 128 / 32); arm
"readout" = 32 rows with readout noise off (other SynaptogenML pin, see READOUT_NOISE_PIN). No energy forwards.
Follow-up 2 (11-11): "readout" 128-row reference (w4, same pin); arm "posenc" = pos-enc ADC range 9 at 128 / 256, w8 + w4.
The pos-enc linear keeps its own 1+7 bit converter in every other arm (only it saturates). Mechanism analysis:
observations/chains/array_size_investigation_20261111.md
Alias: bpe_ls960_memristor/array_size/{fixed,matched}/ctc.qat_0711.memristor_v18_100eps_512dim_w{8,4}_a8_arr<N>[_adcrange<R>]_seed_0
Report: reports/lbs/v2/memristor_bpe_array_size (chainref 128 rows of the bases included as references).
State: observations/chains/energy-orch.state.md
"""
import copy
from functools import partial
from typing import cast
import numpy as np
from sisyphus import tk

from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream
from ...data.common import DatasetSettings, build_test_dataset
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon
from ...lm import get_arpa_lm_config
from ...report import build_qat_report_v2
from .memristor import (
    BASE_ENERGY_STATS,
    bpe_ls960_1225_memristor,
    multi_scale_search_kwargs,
    run_memristor_cycle_eval,
)

ARRAY_SIZES = [32, 64, 128, 256]
# ADC_ARMS = ["fixed"]  # + "matched" (output current scaling x 128/N) when the user wants the ADC range to follow N
ADC_ARMS = ["fixed", "matched"]  # "matched": output current scaling x 128/N, ADC range follows N (user 2026-11-03)
WEIGHT_BITS = [8, 4]


def bpe_ls960_1028_array_size():
    finetune_models, pretrain_report = bpe_ls960_1225_memristor(chains_only=True)  # base checkpoints + reference rows
    prefix_name = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"  # = base study (prior/dataset dedup)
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
    dev_dataset_tuples = {"dev-other": build_test_dataset(dataset_key="dev-other", settings=train_settings)}

    from ...pytorch_networks.ctc.decoder.rasr_ctc_v1 import DecoderConfig as RasrDecoderConfig
    from ...rasr_recog_config import get_tree_timesync_recog_config_no_stepstats, get_no_op_label_scorer_config
    lexicon = get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, librispeech_key="train-other-960")
    recog_rasr_config_nostats, recog_rasr_post_config_nostats = get_tree_timesync_recog_config_no_stepstats(
        lexicon_file=lexicon,
        collapse_repeated_labels=True,
        label_scorer_config=get_no_op_label_scorer_config(),
        blank_index=vocab_size_without_blank,
        max_beam_size=2048,
        score_threshold=18.0,
        logfile_suffix="recog",
        lm_config=get_arpa_lm_config("4gram", lexicon_file=lexicon, scale=0.0),
    )
    rasr_config_memristor_nostats = RasrDecoderConfig(
        rasr_config_file=recog_rasr_config_nostats,
        rasr_post_config=recog_rasr_post_config_nostats,
        blank_log_penalty=None,
        prior_scale=0.0,
        prior_file=None,
        turn_off_quant=False,
    )
    from ...pytorch_networks.ctc.decoder.greedy_bpe_ctc_quant_v1 import DecoderConfig as GreedyDecoderConfig
    greedy_decoder_memristor = GreedyDecoderConfig(returnn_vocab=label_datastream_bpe128.vocab, turn_off_quant=False)

    # model config exactly as the v10 bases in memristor.py (the recognition config is derived from it)
    from ...pytorch_networks.ctc.conformer_1023.i6modelsV1_VGG4LayerActFrontendV1_v6_cfg import (
        SpecaugConfig, VGG4LayerActFrontendV1Config_mod, LogMelFeatureExtractionV1Config,
    )
    from ...pytorch_networks.ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1_cfg import (
        ConformerPosEmbConfig,
    )
    from ...pytorch_networks.ctc.qat_0711.memristor_v8_cfg import QuantModelTrainConfigV8 as MemristorModelTrainConfigV8
    from ...pytorch_networks.ctc.qat_0711.memristor_v18_cfg import QuantModelTrainConfigV18
    from torch_memristor.memristor_modules import DacAdcHardwareSettings
    fe_config = LogMelFeatureExtractionV1Config(
        sample_rate=16000, win_size=0.025, hop_size=0.01, f_min=60, f_max=7600, min_amp=1e-10, num_filters=80,
        center=False,
    )
    specaug_config_full = SpecaugConfig(repeat_per_n_frames=25, max_dim_time=20, max_dim_feat=16, num_repeat_feat=5)
    pos_emb_cfg = ConformerPosEmbConfig(
        learnable_pos_emb=False, rel_pos_clip=16, with_linear_pos=True, with_pos_bias=True,
        separate_pos_emb_per_head=True, pos_emb_dropout=0.0,
    )
    frontend_config = VGG4LayerActFrontendV1Config_mod(
        in_features=80, conv1_channels=32, conv2_channels=64, conv3_channels=64, conv4_channels=32,
        conv_kernel_size=(3, 3), conv_padding=None, pool1_kernel_size=(2, 1), pool1_stride=(2, 1), pool1_padding=None,
        pool2_kernel_size=(2, 1), pool2_stride=(2, 1), pool2_padding=None, activation_str="ReLU", out_features=512,
        activation=None,
    )
    prior_train_dac_settings = DacAdcHardwareSettings(
        input_bits=0, output_precision_bits=0, output_range_bits=0, hardware_input_vmax=0.6,
        hardware_output_current_scaling=8020.0,
    )

    def _make_model_config(weight_bit, activation_bit=8, dim=512):
        return MemristorModelTrainConfigV8(
            feature_extraction_config=fe_config,
            frontend_config=frontend_config,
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
            activation_bit_prec=activation_bit,
            quantize_output=False,
            converter_hardware_settings=prior_train_dac_settings,
            quant_in_linear=True,
            num_cycles=0,
            correction_settings=None,
            weight_noise_func=None,
            weight_noise_values=None,
            weight_noise_start_epoch=None,
            pos_emb_config=pos_emb_cfg,
            module_list=["ff", "conv", "mhsa", "ff"],
            module_scales=[0.5, 1.0, 1.0, 0.5],
            aux_ctc_loss_layers=None,
            aux_ctc_loss_scales=None,
            dropout_broadcast_axes=None,
            weight_bit_prec=weight_bit,
        )

    epochs = 1000
    train_config_24gbgpu = {  # = base training config (seed 0, 1000 sub-epochs); part of the prior job hash
        "optimizer": {"class": "radam", "epsilon": 1e-12, "weight_decay": 1e-2, "decoupled_weight_decay": True},
        "learning_rates": list(np.linspace(7e-6, 5e-4, (epochs // 2 - 20)))
                          + list(np.linspace(5e-4, 5e-5, (epochs // 2 - 20)))
                          + list(np.linspace(5e-5, 1e-7, 40)),
        "batch_size": 360 * 16000,
        "max_seq_length": {"audio_features": 35 * 16000},
        "accum_grad_multiple_step": 1,
        "gradient_clip_norm": 1.0,
        "seed": 0,
        "torch_amp_options": {"dtype": "bfloat16"},
    }
    network_module_mem_v10 = "ctc.qat_0711.memristor_v10"
    network_module_mem_v18 = "ctc.qat_0711.memristor_v18"

    def _adc_settings(arm, size):
        if arm == "fixed":
            return None  # run_memristor_cycle_eval default: 8 input bits, 4 + 4 output bits, scaling 8020
        assert arm == "matched", arm
        # return DacAdcHardwareSettings(  # 11-03 variant, wrong: the scaling is the unit conversion, not an ADC gain
        #     input_bits=8, output_precision_bits=4, output_range_bits=4, hardware_input_vmax=0.6,
        #     hardware_output_current_scaling=8020.0 * 128 / size,
        # )
        return DacAdcHardwareSettings(
            input_bits=8, output_precision_bits=4, output_range_bits=_matched_range_bits(size), hardware_input_vmax=0.6,
            hardware_output_current_scaling=8020.0,
        )

    def _matched_range_bits(size):
        bits = int(np.log2(size)) - 3  # 128 rows <-> 4 range bits (adc_max 128 steps = clip value 8)
        assert 2 ** (bits + 3) == size and bits >= 1, size
        return bits

    # references: digital rows + chainref device/energy rows (128) of the two bases
    memristor_report = {k: v for k, v in pretrain_report.items()
                        if "chainref" in k or k.endswith(f"_100eps_512dim_w8_a8_seed_0") or k.endswith(f"_100eps_512dim_w4_a8_seed_0")}
    energy_stats = {k: v for k, v in BASE_ENERGY_STATS.items() if "chainref" in k and "_100eps_" in k}

    for weight_bit in WEIGHT_BITS:
        base_name = prefix_name + "/" + network_module_mem_v10 + f"_{epochs // 10}eps_512dim_w{weight_bit}_a8_seed_0"
        train_job = finetune_models[base_name].path.creator  # ReturnnTrainingJob of the finished base (PtCheckpoint)
        model_config = _make_model_config(weight_bit)
        for arm in ADC_ARMS:
            for size in ARRAY_SIZES:
                if arm == "matched" and size == 128:
                    continue  # scaling 8020 * 128 / 128 = the fixed default: same jobs, nothing new
                run_memristor_cycle_eval(
                    train_job=train_job,
                    train_data=train_data_bpe128,
                    train_config=train_config_24gbgpu,
                    model_config=model_config,
                    # recog_name_prefix=prefix_name + f"/array_size/{arm}/" + network_module_mem_v18
                    # + f"_{epochs // 10}eps_512dim_w{weight_bit}_a8_arr{size}_seed_0",
                    recog_name_prefix=prefix_name + f"/array_size/{arm}/" + network_module_mem_v18
                    + f"_{epochs // 10}eps_512dim_w{weight_bit}_a8_arr{size}"
                    + (f"_adcrange{_matched_range_bits(size)}" if arm == "matched" else "") + "_seed_0",
                    rasr_config=rasr_config_memristor_nostats,
                    greedy_config=greedy_decoder_memristor,
                    dev_dataset_tuples=dev_dataset_tuples,
                    **multi_scale_search_kwargs(),
                    batch_size=3500000,
                    max_runs=5,
                    report_dict=memristor_report,
                    prior_network_module=network_module_mem_v10,
                    recog_network_module=network_module_mem_v18,
                    # any callable works here: the helper calls it with the training config fields; partial adds the edge
                    recog_model_config_class=partial(QuantModelTrainConfigV18, memristor_array_size=size),
                    recog_dac_settings=_adc_settings(arm, size),
                    fast_inference=True,
                    # energy_recog_network_module=network_module_mem_v18,
                    energy_recog_network_module=network_module_mem_v18 if arm == "fixed" else None,  # proxy is pre-ADC
                    energy_cycles=[1],
                    energy_lm_scale=0.8,
                    energy_prior_scale=0.5,
                    energy_measure_args={
                        "detail": "summary", "raw_batches": 0, "raw_layers": [], "raw_max_rows": 0,
                        "raw_dtype": "float16", "percell_map_layers": [], "enabled": True, "input_stats": True,
                    },
                    energy_report_dict=energy_stats,
                )

    # follow-up 2026-11-11 (user): ADC precision vs tile size and readout noise off at 32 rows, w4 only
    for weight_bit in [4]:
        base_name = prefix_name + "/" + network_module_mem_v10 + f"_{epochs // 10}eps_512dim_w{weight_bit}_a8_seed_0"
        train_job = finetune_models[base_name].path.creator
        model_config = _make_model_config(weight_bit)
        # for arm, size, precision, readout_noise in [
        #     ("precision", 32, 5, "legacy"), ("precision", 128, 3, "legacy"), ("readout", 32, 4, "off"),
        # ]:
        for arm, size, precision, readout_noise in [
            ("precision", 32, 5, "legacy"), ("precision", 128, 3, "legacy"), ("readout", 32, 4, "off"),
            ("readout", 128, 4, "off"),  # same-pin reference of the 32-row readout-off row (= default 4+4 ADC)
        ]:
            run_memristor_cycle_eval(
                train_job=train_job,
                train_data=train_data_bpe128,
                train_config=train_config_24gbgpu,
                model_config=model_config,
                recog_name_prefix=prefix_name + f"/array_size/{arm}/" + network_module_mem_v18
                + f"_{epochs // 10}eps_512dim_w{weight_bit}_a8_arr{size}_adcprec{precision}"
                + f"_adcrange{_matched_range_bits(size)}" + ("_readoutoff" if readout_noise == "off" else "") + "_seed_0",
                rasr_config=rasr_config_memristor_nostats,
                greedy_config=greedy_decoder_memristor,
                dev_dataset_tuples=dev_dataset_tuples,
                **multi_scale_search_kwargs(),
                batch_size=3500000,
                max_runs=5,
                report_dict=memristor_report,
                prior_network_module=network_module_mem_v10,
                recog_network_module=network_module_mem_v18,
                recog_model_config_class=partial(QuantModelTrainConfigV18, memristor_array_size=size),
                recog_dac_settings=DacAdcHardwareSettings(
                    input_bits=8, output_precision_bits=precision, output_range_bits=_matched_range_bits(size),
                    hardware_input_vmax=0.6, hardware_output_current_scaling=8020.0,
                ),
                fast_inference=True,
                readout_noise=readout_noise,
            )

    # follow-up 2 2026-11-11 (user): pos-enc linear ADC range 9 instead of 7 bits (the only saturating layer), main ADC default
    for weight_bit in WEIGHT_BITS:
        base_name = prefix_name + "/" + network_module_mem_v10 + f"_{epochs // 10}eps_512dim_w{weight_bit}_a8_seed_0"
        train_job = finetune_models[base_name].path.creator
        model_config = _make_model_config(weight_bit)
        for size in [128, 256]:
            for posenc_range in [9]:
                run_memristor_cycle_eval(
                    train_job=train_job,
                    train_data=train_data_bpe128,
                    train_config=train_config_24gbgpu,
                    model_config=model_config,
                    recog_name_prefix=prefix_name + "/array_size/posenc/" + network_module_mem_v18
                    + f"_{epochs // 10}eps_512dim_w{weight_bit}_a8_arr{size}_posrange{posenc_range}_seed_0",
                    rasr_config=rasr_config_memristor_nostats,
                    greedy_config=greedy_decoder_memristor,
                    dev_dataset_tuples=dev_dataset_tuples,
                    **multi_scale_search_kwargs(),
                    batch_size=3500000,
                    max_runs=5,
                    report_dict=memristor_report,
                    prior_network_module=network_module_mem_v10,
                    recog_network_module=network_module_mem_v18,
                    recog_model_config_class=partial(QuantModelTrainConfigV18, memristor_array_size=size),
                    posenc_dac_settings=DacAdcHardwareSettings(
                        input_bits=8, output_precision_bits=1, output_range_bits=posenc_range,
                        hardware_input_vmax=0.6, hardware_output_current_scaling=8020.0,
                    ),
                    fast_inference=True,
                )

    tk.register_report(
        "reports/lbs/v2/memristor_bpe_array_size",
        partial(build_qat_report_v2, memristor_report, None, energy_info=energy_stats),
        required=memristor_report,
        update_frequency=400,
    )
    return memristor_report, energy_stats

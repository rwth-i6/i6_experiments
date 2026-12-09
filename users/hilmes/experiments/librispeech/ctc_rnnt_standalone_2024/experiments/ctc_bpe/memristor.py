from dataclasses import asdict
from typing import cast
import os


from i6_experiments.common.setups.returnn.datastreams.vocabulary import LabelDatastream

from ...data.common import DatasetSettings, build_test_dataset
from ...default_tools import RETURNN_EXE, MINI_RETURNN_ROOT
from ...lm import get_4gram_binary_lm, get_arpa_lm_config
from ...pipeline import training
from ...report import generate_report, build_qat_report_v2, multi_scale_cycle_report_format

from ..ctc_phon.tune_eval import eval_model
from functools import partial
from sisyphus import tk
import numpy as np
import copy
from ...data.bpe import build_bpe_training_datasets, get_bpe_bliss_lexicon

def get_observer_excludes(num_layers: int = 12):
    excludes = []
    checkpoint_prefix = "conformer.module_list"
    for layer in range(num_layers):
        excludes.extend(
            [
                f'{checkpoint_prefix}.{layer}.module_list.0.linear_ff.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.0.linear_out.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.0.lin_1_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.0.lin_1_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.0.lin_2_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.0.lin_2_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.1.pconv_2_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.1.dconv_1_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.1.pconv_2_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.1.pointwise_conv2.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.1.depthwise_conv.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.1.dconv_1_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.1.pointwise_conv1.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.1.pconv_1_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.1.pconv_1_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.linear_pos.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.qkv_proj.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.learn_emb_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.in_proj_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.learn_emb_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.in_proj_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.q_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.2.mhsa.k_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.3.lin_1_in_quant',
                f'{checkpoint_prefix}.{layer}.module_list.3.linear_ff.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.3.lin_1_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.3.lin_2_out_quant',
                f'{checkpoint_prefix}.{layer}.module_list.3.linear_out.weight_quantizer',
                f'{checkpoint_prefix}.{layer}.module_list.3.lin_2_in_quant',
            ]
        )
    return excludes


def get_observer_excludes_v2(num_layers: int = 12):
    """All 32 quantizers per layer of the v10 base checkpoints (block order ff, mhsa, conv, ff).
    get_observer_excludes has mhsa / conv swapped and only matches the ff blocks; it stays for the old hashes."""
    ff = ["linear_ff.weight_quantizer", "linear_out.weight_quantizer",
          "lin_1_in_quant", "lin_1_out_quant", "lin_2_in_quant", "lin_2_out_quant"]
    mhsa = ["qkv_proj.weight_quantizer", "out_proj.weight_quantizer", "linear_pos.weight_quantizer",
            "in_proj_in_quant", "in_proj_out_quant", "out_proj_in_quant", "out_proj_out_quant",
            "learn_emb_in_quant", "learn_emb_out_quant", "q_quantizer", "k_quantizer"]
    conv = ["pointwise_conv1.weight_quantizer", "depthwise_conv.weight_quantizer", "pointwise_conv2.weight_quantizer",
            "pconv_1_in_quant", "pconv_1_out_quant", "dconv_1_in_quant", "dconv_1_out_quant",
            "pconv_2_in_quant", "pconv_2_out_quant"]
    excludes = []
    for layer in range(num_layers):
        prefix = f"conformer.module_list.{layer}.module_list"
        excludes.extend([f"{prefix}.0.{name}" for name in ff])
        excludes.extend([f"{prefix}.1.mhsa.{name}" for name in mhsa])
        excludes.extend([f"{prefix}.2.{name}" for name in conv])
        excludes.extend([f"{prefix}.3.{name}" for name in ff])
    return excludes

# SynaptogenML pins with set_readout_noise_model; non-legacy readout_noise runs use READOUT_NOISE_PIN
# READOUT_NOISE_PINS = ("new_v6", "new_v7", "new_v8")  # new_v7 = v6 + TiledMemristorConv2d, new_v8 = v6 + linear I-V
# READOUT_NOISE_PINS = ("new_v6", "new_v7", "new_v8", "new_v9")  # v7 = v6 + TiledMemristorConv2d, v8 = v6 + linear I-V, v9 = device backends
READOUT_NOISE_PINS = ("new_v6", "new_v7", "new_v8", "new_v9", "new_v10")  # v10 = v9 + amplitude coding on measured devices
READOUT_NOISE_PIN = "new_v6"
# SynaptogenML pins with set_linear_iv (linear I-V oracle readout, run_memristor_cycle_eval(linear_iv=True))
LINEAR_IV_PINS = ("new_v8",)


def multi_scale_search_kwargs():
    """Device cycles as one multi-scale search per cycle: noise-study grid (9 lm x 5 prior), one worker per lm.
    For rows without any recognition yet; contains the single-scale point lm 0.8 / prior 0.5 of the older rows."""
    return {
        "prior_scales": [0.3, 0.4, 0.5, 0.6, 0.7],
        "lm_scales": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
        "run_rasr_multi": True,
        "num_search_workers": 9,
        "search_gpu": 48,
    }


def _model_config_dict(cfg):
    """2026-10-20: configs with opt-in InitVar flags serialise via to_net_args() (== asdict when no flag is set)."""
    return cfg.to_net_args() if hasattr(cfg, "to_net_args") else asdict(cfg)


def run_memristor_cycle_eval(
    train_job, train_data, train_config, model_config,
    recog_name_prefix, rasr_config, dev_dataset_tuples,
    prior_scales, lm_scales, batch_size, max_runs, report_dict,
    prior_network_module, recog_network_module,
    greedy_config=None,
    recog_model_config_class=None,
    final_name=None,
    recog_dac_settings=None,
    posenc_dac_settings=None,
    search_gpu=11,
    search_gpu_type=None,
    search_gpu_strict=False,
    prune_weights=False,
    run_rasr_multi=False,
    num_search_workers=8,
    energy_recog_network_module=None,
    energy_cycles=None,
    energy_lm_scale=None,
    energy_prior_scale=None,
    energy_measure_args=None,
    energy_dataset_tuples=None,
    energy_report_dict=None,
    energy_name_suffix="",
    energy_batch_size=None,
    energy_rasr_config=None,
    eval_recog_network_module=None,
    extra_forward_config=None,
    fast_inference=False,
    run_search_on_hpc=False,
    noise_free_inference=False,
    no_outq=False,
    readout_noise="legacy",
    synaptogen_pin=None,
    linear_iv=False,
    dump_cycles=None,
    dump_readout_noises=None,
    dump_decoder_config=None,
    dump_name_prefix=None,
    search_job_collector=None,
    extra_dumps=None,
    device_spec=None,
    conversion_device_spec=None,
    prior_model_config=None,
):
    """
    device_spec: synaptogen_ml.empirical.DeviceSpec as dict, stored in the recognition model config
        (recog_model_config_class must have the field, i.e. a v18 config); reaches the conversion job
        through net_args and selects the cell model (Synaptogen / measured device pools). None = field untouched.
    conversion_device_spec: spec dict for the conversion job only (default: device_spec). Use it when the
        recognition spec differs in readout-only fields (readout_bandwidth), so the converted model stays shared.
    prior_model_config: config of the prior job only (default: model_config). For rows whose training config
        class differs from the recognition one (v10 rows on v18), so the prior stays on its original hash.
    extra_dumps: further dump forwards, list of dicts {"cycles", "readout_noises", "dataset_tuples",
        "decoder_module" (without "_fast"), "output_files", "name_suffix"}; alias
        <dump_name_prefix>/cycle_0_<n>_dump<name_suffix>_<readout>. Uses dump_decoder_config.
    dump_cycles: cycles that additionally run one greedy forward per entry of dump_readout_noises
        ("legacy" / "physical" / "off") with the dump decoder (greedy_bpe_ctc_quant_v1_dump_fast, pin
        READOUT_NOISE_PIN), writing search_out.py + logprobs.npz (per-frame output distributions).
        Conversion jobs are shared with the eval above. dump_decoder_config: greedy decoder config
        (required); dump_name_prefix: alias prefix of the dump jobs (default: recog_name_prefix).
    search_job_collector: passed to eval_model, filled with {<search name>/<dataset>: search job}.
    eval_recog_network_module: overrides the network module for the recognition jobs only
        (e.g. "ctc.qat_0711.memristor_v11_no_outq"); "_mem_inited" is appended as usual.
        The conversion and prior jobs keep recog_network_module/prior_network_module and
        therefore stay cached, so this is for variants that only change recognition
        behavior on the same converted checkpoint.
    fast_inference: enables SynaptogenML's opt-in fast inference path by routing the
        recognition forward through a "_fast" decoder module (e.g.
        "ctc.decoder.rasr_ctc_v1_batched_fast") instead of a "_fast" network-module file
        copy. Since recog_network_module/prior_network_module/net_args are unaffected,
        the conversion and prior jobs are automatically shared with a non-fast call using
        the same arguments -- no eval_recog_network_module needed for this. The SynaptogenML
        pin is passed explicitly (new_v3, device-adaptive fast path), so recog_name_prefix
        needs no "_newsynap_*" marker; prefix-based routing in pipeline.py still overrides
        the pin for the legacy tagged runs (e.g. seeded stays v2, noisefix/noisefree v4).
    run_search_on_hpc: holds the recognition search jobs locally and flags them
        move_to_hpc, so `sis_itc_helper.py <config> sync` transfers and submits them
        on the CLAIX cluster (walltime = rqmt time; keep it < 12h for c25g).
    noise_free_inference: disables the memristor readout noise (Johnson + shot) in
        recognition via the "_fast_nonoise" decoder wrapper, which also enables the
        fast path (so fast_inference need not be set additionally). Requires a
        SynaptogenML pin with the set_readout_noise API (v4+); used to quantify the
        WER contribution of readout noise.
    energy_recog_network_module: network module to use for the energy recognition (the
        plain module, e.g. "ctc.qat_0711.claude.memristor_v16_dynmic_prec" -- fast path
        needs no dedicated per-cell-capture variant); when set, cycles listed in
        energy_cycles additionally run one recognition at (energy_lm_scale,
        energy_prior_scale) with the fast energy decoder ("new_v3" pin, column currents +
        analytic row sums), reusing the cached conversion/prior jobs, and emit
        energy_report.pkl / energy_summary.json as job outputs. Validated against the
        per-cell-capture reference (eager "energy" pin) on two configs
        (taper8664_qk8v4, taper8664_rotb_qk8v4): column-level scalars agreed to <0.03%,
        per-cell analytic estimate to ~0.34%, device counts exact -- fast path is used
        exclusively now, no eager fallback.
    energy_measure_args: COMPLETE kwargs dict for claude.energy_measure.EnergyMeasureConfig
        (no defaults on purpose - validated here at graph time and hashed verbatim, so the
        measurement behavior is always explicit in the graph)
    energy_dataset_tuples: measurement datasets, defaults to dev_dataset_tuples
    energy_report_dict: if given, filled with {<recog_name>_<cycle>_energy<suffix>:
        tk.Path to energy_summary.json} for the report's energy table
    energy_name_suffix: appended to the energy recognition name / report key, for a second
        measurement of the same converted model with different energy_measure_args (e.g.
        "_in" for the DAC input statistics); conversion, prior and WER jobs stay shared
    energy_batch_size: batch size of the energy forward only (default: batch_size). The pos-enc projection
        runs once per batch, so run totals are comparable only at equal batching (observations/chains, 2026-10-05)
    energy_rasr_config: decoder config of the energy forward only (default: rasr_config), so that a finished
        energy forward keeps its hash when the device cycles move to another RASR config
    no_outq: recognise with the activation output quantizers (*_out_quant) replaced by
        nn.Identity, like the input quantizers already are in the _mem_inited modules. Routes
        the recognition through the generic shim in pytorch_networks/ctc/qat_0711/no_outq/
        (one ~12 line file per model version, see no_outq/_strip.py) by setting
        eval_recog_network_module, so conversion and prior jobs are shared with the
        corresponding plain run. "_no_outq" is appended to recog_name_prefix/final_name,
        otherwise the new jobs would land on the plain run's alias paths and report keys.
        Improves the hardware WER (v11 w4/a8 512dim dev-other, lm 0.8 / prior 0.5:
        6.48-6.65 over 5 cycles vs 6.80-6.91 with out-quants).
    readout_noise: SynaptogenML readout-noise model, "legacy" (default, historical typo constants),
        "physical" (upstream constants) or "off". Non-default values go into the decoder args as
        {"readout_noise_model": ...} (decoder/memristor_runtime.py) and select READOUT_NOISE_PIN;
        the default adds nothing, so existing hashes are unchanged.
    synaptogen_pin: explicit import_memristor value for the recognition (e.g. "new_v6"), overrides
        the fast/noise-free pin choice; used to run "legacy" on a pin that has the readout API.
    linear_iv: linear I-V oracle readout (SynaptogenML set_linear_iv: every cell reads as an ideal
        resistor with its U0 conductance, programming/noise/DAC/ADC unchanged). Hashed decoder arg
        {"linear_iv": True} (decoder/memristor_runtime.py), needs a LINEAR_IV_PINS pin via synaptogen_pin;
        conversion and prior jobs are shared with the non-oracle run (same programmed cells).
    """
    from torch_memristor.memristor_modules import DacAdcHardwareSettings
    if no_outq:
        if eval_recog_network_module is None:
            eval_recog_network_module = "ctc.qat_0711.no_outq." + recog_network_module.split(".")[-1]
        recog_name_prefix = recog_name_prefix + "_no_outq"
        if final_name is not None:
            final_name = final_name + "_no_outq"
        if dump_name_prefix is not None:
            dump_name_prefix = dump_name_prefix + "_no_outq"
    if dump_cycles:
        assert dump_decoder_config is not None and dump_readout_noises, "dump needs a greedy config and readout arms"
        assert all(r in ("legacy", "physical", "off") for r in dump_readout_noises), dump_readout_noises
    if recog_dac_settings is None:
        recog_dac_settings = DacAdcHardwareSettings(
            input_bits=8,
            output_precision_bits=4,
            output_range_bits=4,
            hardware_input_vmax=0.6,
            hardware_output_current_scaling=8020.0,
        )
    if posenc_dac_settings is None:
        posenc_dac_settings = DacAdcHardwareSettings(
            input_bits=8,
            output_precision_bits=1,
            output_range_bits=7,
            hardware_input_vmax=0.6,
            hardware_output_current_scaling=8020.0,
        )
    prior_args = {
        "config": train_config,
        "network_module": prior_network_module,
        # "net_args": {"model_config_dict": asdict(model_config)},  # pre-2026-10-20: asdict drops InitVar flags
        # "net_args": {"model_config_dict": _model_config_dict(model_config)},  # pre-2026-11-12, see prior_model_config
        "net_args": {"model_config_dict": _model_config_dict(prior_model_config or model_config)},
        "debug": False,
        "post_config": {"num_workers_per_gpu": 8},
        "use_speed_perturbation": True,
    }
    if noise_free_inference:
        decoder_suffix = "_fast_nonoise"
    else:
        decoder_suffix = "_fast" if fast_inference else ""
    # nonoise needs the set_readout_noise API (v4+), the fast path set_fast_inference
    # (v3+, device-adaptive); a "_newsynap_*" marker in recog_name_prefix still wins
    # in pipeline.py's routing, so legacy tagged runs keep their pins/hashes.
    import_memristor = "new_v4" if noise_free_inference else ("new_v3" if fast_inference else True)
    if "_newsynap_progfast_" in recog_name_prefix:
        # programming-speedup A/B: the v5 pin must reach the CONVERSION and
        # prior configs too (their import_memristor comes from this value, not
        # from pipeline.py's prefix routing, which only covers the searches).
        # With plain new_v3 the conversion config hashes identically to the
        # baseline and re-links to it -- the fast programming would never run.
        import_memristor = "new_v5"
    # readout-noise model (SynaptogenML set_readout_noise_model), see docstring
    assert readout_noise in ("legacy", "physical", "off"), readout_noise
    readout_decoder_args = None
    if readout_noise != "legacy":
        assert not noise_free_inference, "use readout_noise='off' instead of noise_free_inference"
        import_memristor = READOUT_NOISE_PIN
        readout_decoder_args = {"readout_noise_model": readout_noise}
    if synaptogen_pin is not None:
        import_memristor = synaptogen_pin
    if readout_noise != "legacy":
        assert import_memristor in READOUT_NOISE_PINS, f"{import_memristor} has no readout-noise API"
    if linear_iv:
        assert import_memristor in LINEAR_IV_PINS, f"{import_memristor} has no linear I-V API (set synaptogen_pin)"
        readout_decoder_args = {**(readout_decoder_args or {}), "linear_iv": True}
    res_fixed, res_greedy = {}, {}
    for num_cycles in range(1, max_runs + 1):
        if recog_model_config_class is not None:
            # NOTE: copies EVERY attribute of the trained config into recog_model_config_class (e.g. v17 -> v18 cfg):
            # a new attribute on a model config must also exist in each class passed here, else TypeError (2026-11-19)
            d = dict(model_config.__dict__)
            d.pop('pos_enc_converter_hardware_settings', None)
            model_config_recog = recog_model_config_class(**d, pos_enc_converter_hardware_settings=None)
        else:
            model_config_recog = copy.deepcopy(model_config)
        model_config_recog.converter_hardware_settings = recog_dac_settings
        model_config_recog.num_cycles = num_cycles
        model_config_recog.pos_enc_converter_hardware_settings = posenc_dac_settings
        if device_spec is not None:
            assert hasattr(model_config_recog, "device_spec"), "device_spec needs a recog_model_config_class with the field (v18)"
            model_config_recog.device_spec = device_spec
        train_args_recog = {
            "config": train_config,
            "network_module": recog_network_module,
            # "net_args": {"model_config_dict": asdict(model_config_recog)},  # pre-2026-10-20, see prior_args
            "net_args": {"model_config_dict": _model_config_dict(model_config_recog)},
            "debug": False,
            "post_config": {"num_workers_per_gpu": 8},
            "use_speed_perturbation": True,
        }
        split_args_conv = None
        if conversion_device_spec is not None and conversion_device_spec != device_spec:
            model_config_conv = copy.deepcopy(model_config_recog)
            model_config_conv.device_spec = conversion_device_spec
            split_args_conv = {**train_args_recog, "net_args": {"model_config_dict": _model_config_dict(model_config_conv)}}
        recog_name = recog_name_prefix + f"/cycle_{num_cycles // 11}"
        res_fixed = eval_model(
            training_name=recog_name + f"_{num_cycles}",
            train_job=train_job,
            train_args=train_args_recog,
            train_data=train_data,
            decoder_config=rasr_config,
            dev_dataset_tuples=dev_dataset_tuples,
            result_dict=res_fixed,
            decoder_module=("ctc.decoder.rasr_ctc_v1_batched_multi" if run_rasr_multi else "ctc.decoder.rasr_ctc_v1_batched") + decoder_suffix,
            prior_scales=prior_scales,
            lm_scales=lm_scales,
            use_gpu=True,
            import_memristor=import_memristor,
            extra_forward_config={"batch_size": batch_size, **(extra_forward_config or {})},
            run_best_4=False,
            run_best=False,
            prior_args=prior_args,
            run_search_on_hpc=run_search_on_hpc,
            run_rasr=True,
            split_mem_init=True,
            search_gpu=search_gpu,
            search_gpu_type=search_gpu_type,
            search_gpu_strict=search_gpu_strict,
            prune_weights=prune_weights,
            run_rasr_multi=run_rasr_multi,
            num_search_workers=num_search_workers,
            recog_network_module=eval_recog_network_module,
            extra_decoder_args=readout_decoder_args,
            search_job_collector=search_job_collector,
            split_args=split_args_conv,
        )
        if greedy_config is not None:
            res_greedy = eval_model(
                training_name=recog_name + f"_{num_cycles}",
                train_job=train_job,
                train_args=train_args_recog,
                train_data=train_data,
                decoder_config=greedy_config,
                dev_dataset_tuples=dev_dataset_tuples,
                result_dict=res_greedy,
                decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1" + decoder_suffix,
                prior_scales=[0.0],
                lm_scales=[0.0],
                use_gpu=True,
                import_memristor=import_memristor,
                extra_forward_config={"batch_size": batch_size, **(extra_forward_config or {})},
                run_best_4=False,
                run_best=False,
                prior_args=None,
                with_prior=False,
                run_search_on_hpc=run_search_on_hpc,
                run_rasr=False,
                split_mem_init=True,
                search_gpu=search_gpu,
                search_gpu_type=search_gpu_type,
                search_gpu_strict=search_gpu_strict,
                prune_weights=prune_weights,
                recog_network_module=eval_recog_network_module,
                extra_decoder_args=readout_decoder_args,
                search_job_collector=search_job_collector,
                split_args=split_args_conv,
            )
        if num_cycles in (dump_cycles or []):
            # greedy forward that also writes the per-frame log-probs; same train_args_recog as the
            # greedy eval above, so the conversion job is shared. One job per readout-noise arm.
            for dump_readout in dump_readout_noises:
                eval_model(
                    training_name=(dump_name_prefix or recog_name_prefix) + f"/cycle_{num_cycles // 11}_{num_cycles}_dump_{dump_readout}",
                    train_job=train_job,
                    train_args=train_args_recog,
                    train_data=train_data,
                    decoder_config=dump_decoder_config,
                    dev_dataset_tuples=dev_dataset_tuples,
                    result_dict={},
                    decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1_dump_fast",
                    prior_scales=[0.0],
                    lm_scales=[0.0],
                    use_gpu=True,
                    import_memristor=READOUT_NOISE_PIN,
                    extra_forward_config={"batch_size": batch_size, **(extra_forward_config or {})},
                    run_best_4=False,
                    run_best=False,
                    prior_args=None,
                    with_prior=False,
                    run_rasr=False,
                    split_mem_init=True,
                    search_gpu=search_gpu,
                    search_gpu_type=search_gpu_type,
                    prune_weights=prune_weights,
                    recog_network_module=eval_recog_network_module,
                    extra_decoder_args={"readout_noise_model": dump_readout},
                    additional_search_output_files=["logprobs.npz"],
                    search_job_collector=search_job_collector,
                    split_args=split_args_conv,
                )
        for spec in extra_dumps or []:
            if num_cycles not in spec["cycles"]:
                continue
            assert dump_decoder_config is not None, "extra_dumps need dump_decoder_config"
            for dump_readout in spec["readout_noises"]:
                assert dump_readout in ("legacy", "physical", "off"), dump_readout
                eval_model(
                    training_name=(dump_name_prefix or recog_name_prefix)
                    + f"/cycle_{num_cycles // 11}_{num_cycles}_dump{spec['name_suffix']}_{dump_readout}",
                    train_job=train_job,
                    train_args=train_args_recog,
                    train_data=train_data,
                    decoder_config=dump_decoder_config,
                    dev_dataset_tuples=spec["dataset_tuples"],
                    result_dict={},
                    decoder_module=spec["decoder_module"] + "_fast",
                    prior_scales=[0.0],
                    lm_scales=[0.0],
                    use_gpu=True,
                    import_memristor=READOUT_NOISE_PIN,
                    extra_forward_config={"batch_size": batch_size, **(extra_forward_config or {})},
                    run_best_4=False,
                    run_best=False,
                    prior_args=None,
                    with_prior=False,
                    run_rasr=False,
                    split_mem_init=True,
                    search_gpu=search_gpu,
                    search_gpu_type=search_gpu_type,
                    prune_weights=prune_weights,
                    recog_network_module=eval_recog_network_module,
                    extra_decoder_args={"readout_noise_model": dump_readout},
                    additional_search_output_files=spec["output_files"],
                    search_job_collector=search_job_collector,
                    split_args=split_args_conv,
                )
        if energy_recog_network_module is not None and num_cycles in (energy_cycles or []):
            # one extra recognition with the energy model + decoder at fixed scales
            # (currents do not depend on lm/prior); conversion and prior jobs are shared
            # with the eval above via identical train_args_recog/prior_args
            assert energy_lm_scale is not None and energy_prior_scale is not None
            from ...pytorch_networks.ctc.qat_0711.claude.energy_measure import EnergyMeasureConfig

            # graph-time validation: the dict must be complete and valid, and is hashed as-is
            energy_args = asdict(EnergyMeasureConfig(**energy_measure_args))
            energy_outputs = {}
            eval_model(
                training_name=recog_name + f"_{num_cycles}_energy{energy_name_suffix}",
                train_job=train_job,
                train_args=train_args_recog,
                train_data=train_data,
                # decoder_config=rasr_config,
                decoder_config=energy_rasr_config or rasr_config,
                dev_dataset_tuples=energy_dataset_tuples or dev_dataset_tuples,
                result_dict={},
                decoder_module="ctc.decoder.rasr_ctc_v1_batched_fast_energy",
                prior_scales=[energy_prior_scale],
                lm_scales=[energy_lm_scale],
                use_gpu=True,
                import_memristor="new_v3",  # fast-path pin; column currents + analytic row sums
                # extra_forward_config={"batch_size": batch_size},
                extra_forward_config={"batch_size": energy_batch_size or batch_size},
                run_best_4=False,
                run_best=False,
                prior_args=prior_args,
                run_search_on_hpc=run_search_on_hpc,
                run_rasr=True,
                split_mem_init=True,
                search_gpu=search_gpu,
                prune_weights=prune_weights,
                recog_network_module=energy_recog_network_module,
                extra_decoder_args={"energy": energy_args},
                additional_search_output_files=["energy_report.pkl", "energy_summary.json"],
                search_output_collector=energy_outputs,
                split_args=split_args_conv,
            )
            if energy_report_dict is not None and "energy_summary.json" in energy_outputs:
                energy_report_dict[recog_name + f"_{num_cycles}_energy{energy_name_suffix}"] = energy_outputs["energy_summary.json"]
        if num_cycles == max_runs:
            report_name = final_name if final_name is not None else recog_name
            if run_rasr_multi:
                # per-(lm, prior) mean/std/min/max across cycles, sorted best-WER-first (dev-other)
                generate_report(
                    results=res_fixed, exp_name=report_name,
                    report_template=multi_scale_cycle_report_format,
                )
            else:
                generate_report(results=res_fixed, exp_name=report_name)
            report_dict[report_name] = copy.deepcopy(res_fixed)
            if greedy_config is not None:
                # generate_report(results=res_greedy, exp_name=report_name + "_greedy")
                report_dict[report_name + "_greedy"] = copy.deepcopy(res_greedy)


def run_non_memristor_eval(
    training_name, train_job, train_args, train_data,
    rasr_config, greedy_config, dev_dataset_tuples,
    rasr_prior_scales, rasr_lm_scales, report_dict,
    prune_weights: bool = False,
    search_job_collector=None,
):
    results, best_params_job = eval_model(
        training_name=training_name,
        train_job=train_job,
        train_args=train_args,
        train_data=train_data,
        decoder_config=rasr_config,
        dev_dataset_tuples=dev_dataset_tuples,
        result_dict={},
        decoder_module="ctc.decoder.rasr_ctc_v1",
        prior_scales=rasr_prior_scales,
        lm_scales=rasr_lm_scales,
        import_memristor=True,
        get_best_params=True,
        run_rasr=True,
        run_best_4=False,
        run_best=False,
        prune_weights=prune_weights,
        search_job_collector=search_job_collector,
    )
    generate_report(results=results, exp_name=training_name + "/non_memristor")
    report_dict[training_name] = results

    results, _ = eval_model(
        training_name=training_name + "/greedy",
        train_job=train_job,
        train_args=train_args,
        train_data=train_data,
        decoder_config=greedy_config,
        dev_dataset_tuples=dev_dataset_tuples,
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
        prune_weights=prune_weights,
        search_job_collector=search_job_collector,
    )
     # generate_report(results=results, exp_name=training_name + "/greedy/non_memristor")
    report_dict[training_name + "_greedy"] = results
    return best_params_job


_BASE_STUDY_CACHE = {}  # 2026-10-12: chains_only -> (FINETUNE_MODELS, memristor_report); prun_mix builds the base once
# 2026-10-20: energy rows of the chainref device evals of the v10 bases (chains_only); the chains merge it into their energy_stats
BASE_ENERGY_STATS = {}


def bpe_ls960_1225_memristor(chains_only=False):
    """chains_only (pruning / mixed_prec graphs): only the fp32 baseline and the v10 1000-ep 512-dim w4/w8 bases
    with their digital evals, no cycle evals, no seeds / v12 / v13 / finetune blocks, no base report."""
    if chains_only not in _BASE_STUDY_CACHE:
        _BASE_STUDY_CACHE[chains_only] = _bpe_ls960_1225_memristor_build(chains_only)
    return _BASE_STUDY_CACHE[chains_only]


# def bpe_ls960_1225_memristor():  # pre-2026-10-12: body below, rebuilt in full by every caller
def _bpe_ls960_1225_memristor_build(chains_only=False):
    prefix_name = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"

    train_settings = DatasetSettings(
        preemphasis=0.97,  # TODO: Check if this is really useful
        peak_normalization=True,  # TODO: Also check if really useful, older Attention setups did not have that
        # training
        train_partition_epoch=10,
        train_seq_ordering="laplace:.1000",
    )

    # build the training datasets object containing train, cv, dev-train and the extern_data dict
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

    test_dataset_tuples = {}
    for testset in ["test-clean", "test-other"]:
        test_dataset_tuples[testset] = build_test_dataset(
            dataset_key=testset,
            settings=train_settings,
        )

    arpa_4gram_lm = get_4gram_binary_lm(prefix_name=prefix_name)

    default_returnn = {
        "returnn_exe": RETURNN_EXE,
        "returnn_root": MINI_RETURNN_ROOT,
    }

    from ...pytorch_networks.ctc.decoder.rasr_ctc_v1 import DecoderConfig as RasrDecoderConfig
    from ...rasr_recog_config import get_tree_timesync_recog_config, get_no_op_label_scorer_config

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
        turn_off_quant="leave_as_is",  # this does not have memristor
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

    from ...pytorch_networks.ctc.conformer_1023.i6modelsV1_VGG4LayerActFrontendV1_v6_cfg import \
        SpecaugConfig, VGG4LayerActFrontendV1Config_mod, ModelConfig, LogMelFeatureExtractionV1Config

    FINETUNE_MODELS = {}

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
        max_dim_feat=16,  # Normal Style
        num_repeat_feat=5,
    )
    frontend_config = VGG4LayerActFrontendV1Config_mod(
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

    from ...pytorch_networks.ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1_cfg import (
        ModelConfig as RelPosModelConfigV1,
        ConformerPosEmbConfig,
    )

    pos_emb_cfg = ConformerPosEmbConfig(
        learnable_pos_emb=False,
        rel_pos_clip=16,
        with_linear_pos=True,
        with_pos_bias=True,
        separate_pos_emb_per_head=True,
        pos_emb_dropout=0.0,
    )

    memristor_report = {}
    baseline_network_module = "ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1"

    model_config = RelPosModelConfigV1(
        feature_extraction_config=fe_config,
        frontend_config=frontend_config,
        specaug_config=specaug_config_full,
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
        pos_emb_config=pos_emb_cfg,
        module_list=["ff", "conv", "mhsa", "ff"],
        module_scales=[0.5, 1.0, 1.0, 0.5],
        aux_ctc_loss_layers=None,
        aux_ctc_loss_scales=None,
        dropout_broadcast_axes=None,
        mhsa_with_bias=True,
    )

    # for epochs in [500, 1000, 2000, 2500, 3000]:
    # 2026-10-20: no-stepstats decoder for the chainref device evals of the v10 bases (chains_only), as in the chains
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
    rasr_config_memristor_nostats = RasrDecoderConfig(
        rasr_config_file=recog_rasr_config_nostats,
        rasr_post_config=recog_rasr_post_config_nostats,
        blank_log_penalty=None,
        prior_scale=0.0,
        prior_file=None,
        turn_off_quant=False,
    )
    # 2026-10-23: digital-sweep twin without stepwise stats for the new 125-pass per-tensor references (new recognitions)
    as_training_rasr_config_nostats = copy.deepcopy(rasr_config_memristor_nostats)
    as_training_rasr_config_nostats.turn_off_quant = "leave_as_is"

    for epochs in ([1000] if chains_only else [500, 1000, 2000, 2500, 3000]):  # chains need only the 1000-ep row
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
            #############
            "batch_size": 360 * 16000,
            "max_seq_length": {"audio_features": 35 * 16000},
            "accum_grad_multiple_step": 1,
            "gradient_clip_norm": 1.0,
        }
        train_args_base = {
            "config": train_config_24gbgpu,
            "network_module": baseline_network_module,
            "net_args": {"model_config_dict": asdict(model_config)},
            "debug": False,
            "use_speed_perturbation": True,
            "post_config": {"num_workers_per_gpu": 8}
        }
        name = f".baseline_512dim_sub4_48gbgpu_{epochs//10}eps_radam_bs360_sp"
        training_name = prefix_name + "/" + baseline_network_module + name
        train_job = training(training_name, train_data_bpe128, train_args_base, num_epochs=epochs, **default_returnn)
        FINETUNE_MODELS[training_name] = train_job.out_checkpoints[epochs]
        if not os.path.exists(
            f"{train_job._sis_path()}/finished.run.1"):  # sync back was successful
            train_job.hold()
            train_job.move_to_hpc = True
        results = {}
        results, best_params_job = eval_model(
            training_name=training_name,
            train_job=train_job,
            train_args=train_args_base,
            train_data=train_data_bpe128,
            decoder_config=as_training_rasr_config,
            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
            result_dict=results,
            decoder_module="ctc.decoder.rasr_ctc_v1",
            prior_scales=rasr_prior_scales,
            lm_scales=rasr_lm_scales,
            import_memristor=True,
            get_best_params=True,
            run_rasr=True,
            run_best_4=False,
            run_best=False,
        )
        generate_report(results=results, exp_name=training_name)
        memristor_report[training_name] = results

        # --- fast end-to-end validation of the multi-scale search (non-memristor) ---
        # The baseline conformer forward is cheap (no memristor simulation), so this
        # exercises the multi decoder + parallel ctx.Process search + report in minutes.
        # Tiny grid keeps search RTF minimal. Reuses the proven baseline train_job /
        # as_training_rasr_config, only swapping in the multi decoder.
        # if epochs == 1000:
        if epochs == 1000 and not chains_only:
            multi_results = {}
            # eval_model returns just result_dict unless get_best_params=True (tune_eval.py:197-200)
            multi_results = eval_model(
                training_name=training_name + "_multi_sweep_test",
                train_job=train_job,
                train_args=train_args_base,
                train_data=train_data_bpe128,
                decoder_config=copy.deepcopy(as_training_rasr_config),
                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                result_dict=multi_results,
                decoder_module="ctc.decoder.rasr_ctc_v1_batched_multi",
                prior_scales=[0.0, 0.3],
                lm_scales=[0.7, 0.9],
                use_gpu=False,   # baseline forward is cheap; run on CPU to dodge the GPU
                                 # quota + flaky-GPU-node crashes (search phase is CPU anyway)
                import_memristor=True,   # mirrors the proven baseline recog above
                run_rasr=True,
                run_rasr_multi=True,
                num_search_workers=2,
                run_best_4=False,
                run_best=False,
            )
            generate_report(
                results=multi_results,
                exp_name=training_name + "_multi_sweep_test",
                report_template=multi_scale_cycle_report_format,
            )
            memristor_report[training_name + "_multi_sweep_test"] = multi_results

        results = {}
        results, _ = eval_model(
            training_name=training_name + "/greedy",
            train_job=train_job,
            train_args=train_args_base,
            train_data=train_data_bpe128,
            decoder_config=as_training_greedy_decoder_config,
            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
            result_dict=results,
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
        generate_report(results=results, exp_name=training_name + "_greedy")
        memristor_report[training_name + '_greedy'] = results

    def _make_frontend_config(out_features):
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
            out_features=out_features,
            activation=None,
        )

    def _make_model_config_kwargs(frontend_config, conformer_size, activation_bit, converter_hardware_settings):
        return dict(
            feature_extraction_config=fe_config,
            frontend_config=frontend_config,
            specaug_config=specaug_config_full,
            label_target_size=vocab_size_without_blank,
            conformer_size=conformer_size,
            num_layers=12,
            num_heads=8,
            ff_dim=conformer_size * 4,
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
            converter_hardware_settings=converter_hardware_settings,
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
        )

    network_module_mem_v7 = "ctc.qat_0711.memristor_v7"
    network_module_mem_v10 = "ctc.qat_0711.memristor_v10"
    network_module_mem_v11 = "ctc.qat_0711.memristor_v11"
    network_module_mem_v12 = "ctc.qat_0711.memristor_v12"
    network_module_mem_v13 = "ctc.qat_0711.memristor_v13"
    network_module_mem_v14 = "ctc.qat_0711.memristor_v14"

    from ...pytorch_networks.ctc.qat_0711.memristor_v7_cfg import QuantModelTrainConfigV7 as MemristorModelTrainConfigV7
    from ...pytorch_networks.ctc.qat_0711.memristor_v8_cfg import QuantModelTrainConfigV8 as MemristorModelTrainConfigV8

    from torch_memristor.memristor_modules import DacAdcHardwareSettings, CycleCorrectionSettings

    for activation_bit in [8]:
        # for epochs in [1000]:
        # 2026-10-23 (user): 1250 = 125-pass per-tensor references for the 125-pass from-scratch per-tile rows (chains only)
        # for epochs in ([1000, 1250] if chains_only else [1000]):
        # 2026-11-05 (user, history b): 2000 = the native 200-pass w4 base (train_ablation's job, dedup) as the
        # matched-total-budget reference of the 4-bit history row (100 passes at 8 bit + 100 at 4 bit)
        for epochs in ([1000, 1250, 2000] if chains_only else [1000]):
            # for dim in [512, 1024]:
            for dim in ([512] if chains_only else [512, 1024]):
                for weight_bit in [4, 8]:
                    if chains_only and epochs == 2000 and weight_bit != 4:
                        continue  # the 200-pass reference is asked for w4 only
                    frontend_config_dim = _make_frontend_config(dim)
                    prior_train_dac_settings = DacAdcHardwareSettings(
                        input_bits=0,
                        output_precision_bits=0,
                        output_range_bits=0,
                        hardware_input_vmax=0.6,
                        hardware_output_current_scaling=8020.0,
                    )
                    model_config = MemristorModelTrainConfigV8(
                        **_make_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
                        weight_bit_prec=weight_bit,
                    )
                    seeds = 3 if not chains_only else 1  # chains start from seed 0 only
                    if dim not in [512]:
                        seeds = 2
                        if dim not in [1024]:
                            seeds = 1
                    elif epochs not in [1000]:
                        seeds = 2
                    if weight_bit in [6, 7]:
                        seeds = 1
                    if chains_only:  # 2026-10-23: the 1250-ep references stay seed 0 only
                        seeds = 1
                    for seed in range(seeds):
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
                            #############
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
                        training_name = prefix_name + "/" + network_module_mem_v10 + f"_{epochs//10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}"
                        train_job = training(training_name, train_data_bpe128, train_args, num_epochs=epochs, **default_returnn)
                        FINETUNE_MODELS[training_name] = train_job.out_checkpoints[epochs]
                        if not os.path.exists(
                            f"{train_job._sis_path()}/finished.run.1"):  # sync back was successful
                            train_job.rqmt['cpu'] = 8
                            train_job.hold()
                            train_job.move_to_hpc = True

                        _ = run_non_memristor_eval(
                            training_name=training_name,
                            train_job=train_job,
                            train_args=train_args,
                            train_data=train_data_bpe128,
                            # rasr_config=as_training_rasr_config,
                            # rasr_config=as_training_rasr_config if epochs == 1000 else as_training_rasr_config_nostats,
                            # 2000: same digital eval as train_ablation.py (stats on) -> shared jobs, only 1250 is new
                            rasr_config=as_training_rasr_config if epochs in (1000, 2000) else as_training_rasr_config_nostats,
                            greedy_config=as_training_greedy_decoder_config,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            rasr_prior_scales=rasr_prior_scales,
                            rasr_lm_scales=rasr_lm_scales,
                            report_dict=memristor_report,
                        )
                        if chains_only:
                            # continue  # pre-2026-10-20: the chains needed the checkpoint and the digital row only
                            # 2026-10-20 (user, 4-bit history + from-scratch per-tensor references): device + energy
                            # eval of the native v10 w4/w8 bases with the chain settings, own alias subfolder chainref
                            from ...pytorch_networks.ctc.qat_0711.memristor_v11_cfg import \
                                QuantModelTrainConfigV11 as MemristorModelTrainConfigV11
                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_24gbgpu,
                                model_config=model_config,
                                recog_name_prefix=prefix_name + "/chainref/" + network_module_mem_v11
                                + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}",
                                rasr_config=rasr_config_memristor_nostats,
                                greedy_config=greedy_decoder_memristor,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                **multi_scale_search_kwargs(),
                                batch_size=3500000,
                                max_runs=5,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v10,
                                recog_network_module=network_module_mem_v11,
                                recog_model_config_class=MemristorModelTrainConfigV11,
                                fast_inference=True,
                                energy_recog_network_module=network_module_mem_v11,
                                energy_cycles=[1],
                                energy_lm_scale=0.8,
                                energy_prior_scale=0.5,
                                energy_measure_args={
                                    "detail": "summary", "raw_batches": 0, "raw_layers": [], "raw_max_rows": 0,
                                    "raw_dtype": "float16", "percell_map_layers": [], "enabled": True, "input_stats": True,
                                },
                                energy_report_dict=BASE_ENERGY_STATS,
                            )
                            continue

                        max_runs = 10 if dim <= 512 else 3
                        from ...pytorch_networks.ctc.qat_0711.memristor_v11_cfg import \
                            QuantModelTrainConfigV11 as MemristorModelTrainConfigV11
                        run_memristor_cycle_eval(
                            train_job=train_job,
                            train_data=train_data_bpe128,
                            train_config=train_config_24gbgpu,
                            model_config=model_config,
                            recog_name_prefix=prefix_name + "/" + network_module_mem_v11 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}",
                            rasr_config=rasr_config_memristor,
                            greedy_config=greedy_decoder_memristor,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            prior_scales=[0.5],
                            lm_scales=[0.8],
                            batch_size=3500000 if weight_bit not in [8] else 2500000,
                            max_runs=max_runs,
                            report_dict=memristor_report,
                            prior_network_module=network_module_mem_v10,
                            recog_network_module=network_module_mem_v11,
                            recog_model_config_class=MemristorModelTrainConfigV11,
                            search_gpu=11 if dim < 1024 else 24,
                            # validated fast path under the original alias
                            # (replaces the former _newsynap_fast_ mirror runs)
                            fast_inference=True,
                        )
                        if dim == 512 and seed == 0:
                            seeded_batch_size = 3500000 if weight_bit not in [8] else 2500000
                            # Shot-noise-constant A/B on top of the seeded setup:
                            # both arms use the SAME seed-42 _seeded_fast model file
                            # and share the cached conversion/prior jobs, but route
                            # to the v4 SynaptogenML pin (corrected e/BW readout
                            # constants, "_newsynap_noisefix_"/"_newsynap_noisefree_"
                            # matches in pipeline.py). Baseline arm = the finished
                            # seeded_fast results (v2, old constants).
                            #   noisefix:  corrected constants, noise on
                            #   noisefree: corrected constants + readout noise OFF
                            #              (via the _fast_nonoise decoder wrapper)
                            # rasr-only: greedy adds nothing to this question.
                            for tag, arm_noise_free in [
                                ("noisefix_seeded", False),
                                ("noisefree_seeded", True),
                            ]:
                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_24gbgpu,
                                    model_config=model_config,
                                    recog_name_prefix=prefix_name + "/" + network_module_mem_v11 + f"_newsynap_{tag}_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}",
                                    rasr_config=rasr_config_memristor,
                                    greedy_config=None,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    prior_scales=[0.5],
                                    lm_scales=[0.8],
                                    batch_size=seeded_batch_size,
                                    max_runs=3,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v10,
                                    recog_network_module=network_module_mem_v11,
                                    recog_model_config_class=MemristorModelTrainConfigV11,
                                    search_gpu=24,
                                    eval_recog_network_module="ctc.qat_0711.memristor_v11_seeded_fast",
                                    noise_free_inference=arm_noise_free,
                                )
                        if weight_bit == 8 and seed == 2 and dim == 512:
                            for lm, prior in [(0.8, 0.3), (0.8, 0.4), (0.8, 0.5), (0.8, 0.6), (0.8, 0.7), (0.9, 0.5), (1.0, 0.5), (0.7, 0.5)]:
                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_24gbgpu,
                                    model_config=model_config,
                                    recog_name_prefix=prefix_name + "/" + network_module_mem_v11 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_fixed_lm{lm}_prior{prior}_seed_{seed}",
                                    rasr_config=rasr_config_memristor,
                                    greedy_config=greedy_decoder_memristor,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    prior_scales=[prior],
                                    lm_scales=[lm],
                                    batch_size=3500000 if weight_bit not in [8] else 2500000,
                                    max_runs=max_runs,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v10,
                                    recog_network_module=network_module_mem_v11,
                                    recog_model_config_class=MemristorModelTrainConfigV11,
                                    search_gpu=11,
                                    fast_inference=True,
                                )

                            # single multi-scale sweep: one forward per (cycle, dataset), all
                            # (lm, prior) combinations applied to the same posteriors
                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_24gbgpu,
                                model_config=model_config,
                                recog_name_prefix=prefix_name + "/" + network_module_mem_v11 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_fixed_multi_sweep_seed_{seed}",
                                rasr_config=rasr_config_memristor,
                                greedy_config=greedy_decoder_memristor,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                                lm_scales=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
                                batch_size=3500000,
                                max_runs=5,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v10,
                                recog_network_module=network_module_mem_v11,
                                recog_model_config_class=MemristorModelTrainConfigV11,
                                search_gpu=48,
                                run_rasr_multi=True,
                                fast_inference=True,
                            )

                            for prec, ran in [(4, 8), (8, 8)]:
                                recog_dac_settings_test = DacAdcHardwareSettings(
                                    input_bits=8,
                                    output_precision_bits=prec,
                                    output_range_bits=ran,
                                    hardware_input_vmax=0.6,
                                    hardware_output_current_scaling=8020.0,
                                )
                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_24gbgpu,
                                    model_config=model_config,
                                    recog_name_prefix=prefix_name + "/" + network_module_mem_v11 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_adc_prec{prec}_range{ran}_seed_{seed}",
                                    rasr_config=rasr_config_memristor,
                                    greedy_config=greedy_decoder_memristor,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    prior_scales=[prior],
                                    lm_scales=[lm],
                                    batch_size=3500000 if weight_bit not in [8] else 2500000,
                                    max_runs=max_runs,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v10,
                                    recog_network_module=network_module_mem_v11,
                                    recog_model_config_class=MemristorModelTrainConfigV11,
                                    search_gpu=11,
                                    recog_dac_settings=recog_dac_settings_test,
                                    fast_inference=True,
                                )


                        model_config_ideal = copy.deepcopy(model_config)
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
                        from synaptogen_ml.memristor_modules.config import CycleCorrectionSettings
                        ideal = CycleCorrectionSettings(
                            num_cycles=None,
                            test_input_value=None,
                            relative_deviation=None,
                            ideal_programming=True
                        )
                        model_config_ideal.correction_settings = ideal

                        if dim == 512:
                            run_memristor_cycle_eval(
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_24gbgpu,
                                model_config=model_config_ideal,
                                recog_name_prefix=prefix_name + "/" + network_module_mem_v11 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_ideal_seed_{seed}",
                                rasr_config=rasr_config_memristor,
                                greedy_config=greedy_decoder_memristor,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.5],
                                lm_scales=[0.8],
                                batch_size=3500000 if weight_bit not in [8] else 2500000,
                                max_runs=3,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v10,
                                recog_network_module=network_module_mem_v11,
                                recog_model_config_class=MemristorModelTrainConfigV11,
                                recog_dac_settings=train_dac_settings_ideal,
                                posenc_dac_settings=posenc_dac_settings_ideal,
                                fast_inference=True,
                            )
                            if seed == 0 and weight_bit in [4, 8]:
                                # Shot-noise-constant A/B under IDEAL programming, i.e. the
                                # same v2->v4 question as the _newsynap_noisefix_/_noisefree_
                                # seeded arms above, but with the conductance states set
                                # exactly (correction_settings.ideal_programming=True). With
                                # programming noise removed, the inference-time readout noise
                                # (Johnson + shot in MemristorArray.compute_noise) is the ONLY
                                # remaining stochastic term, so this isolates it cleanly:
                                #   baseline:  the ideal run above (v3 pin, fast path, old
                                #              constants e=exp(1)/BW=1e-8 -> Johnson zeroed,
                                #              shot sigma ~40x)
                                #   noisefix:  corrected constants, readout noise on
                                #   noisefree: corrected constants + readout noise OFF
                                # Question: how much of the residual ideal->QAT gap (w8 5.8 vs
                                # 5.3, w4 6.1 vs 5.8) is the readout-noise bug rather than
                                # ADC/DAC quantization. Both arms take the v4 pin via the
                                # "_newsynap_noisefix_"/"_newsynap_noisefree_" match in
                                # pipeline.py and share the ideal conversion/prior jobs
                                # (same model_config_ideal + dac settings). All arms run
                                # on the fast path. rasr-only, no greedy.
                                # noisefree is fully deterministic under ideal programming
                                # (no RNG left anywhere), so one cycle instead of three.
                                for tag, arm_noise_free, arm_runs in [
                                    ("noisefix", False, 3),
                                    ("noisefree", True, 1),
                                ]:
                                    run_memristor_cycle_eval(
                                        train_job=train_job,
                                        train_data=train_data_bpe128,
                                        train_config=train_config_24gbgpu,
                                        model_config=model_config_ideal,
                                        recog_name_prefix=prefix_name + "/" + network_module_mem_v11 + f"_newsynap_{tag}_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_ideal_seed_{seed}",
                                        rasr_config=rasr_config_memristor,
                                        greedy_config=None,
                                        dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                        prior_scales=[0.5],
                                        lm_scales=[0.8],
                                        batch_size=3500000 if weight_bit not in [8] else 2500000,
                                        max_runs=arm_runs,
                                        report_dict=memristor_report,
                                        prior_network_module=network_module_mem_v10,
                                        recog_network_module=network_module_mem_v11,
                                        recog_model_config_class=MemristorModelTrainConfigV11,
                                        recog_dac_settings=train_dac_settings_ideal,
                                        posenc_dac_settings=posenc_dac_settings_ideal,
                                        search_gpu=24,
                                        eval_recog_network_module="ctc.qat_0711.memristor_v11_fast",
                                        noise_free_inference=arm_noise_free,
                                    )
                            if weight_bit == 4 and seed == 0:
                                # no_outq: recognition with the activation output quantizers
                                # (*_out_quant) set to nn.Identity as well; shares the
                                # conversion/prior jobs with the ideal run above
                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_24gbgpu,
                                    model_config=model_config,
                                    recog_name_prefix=prefix_name + "/" + network_module_mem_v11 + f"_no_outq_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_ideal_seed_{seed}",
                                    rasr_config=rasr_config_memristor,
                                    greedy_config=greedy_decoder_memristor,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    prior_scales=[0.5],
                                    lm_scales=[0.8],
                                    batch_size=3500000,
                                    max_runs=5,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v10,
                                    recog_network_module=network_module_mem_v11,
                                    recog_model_config_class=MemristorModelTrainConfigV11,
                                    eval_recog_network_module="ctc.qat_0711.memristor_v11_no_outq",
                                    fast_inference=True,
                                    search_gpu=48,
                                )
                                # correctness gate for the generic no_outq shim
                                # (ctc.qat_0711.no_outq.memristor_v11 + no_outq/_strip.py):
                                # same arguments as the hand-copied run above, one cycle only.
                                # Must reproduce its cycle 1: 6.48 (lm 0.8 / prior 0.5) and
                                # 11.59 greedy on dev-other. Conversion/prior jobs are cached.
                                run_memristor_cycle_eval(
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_24gbgpu,
                                    model_config=model_config,
                                    recog_name_prefix=prefix_name + "/" + network_module_mem_v11 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_ideal_seed_{seed}",
                                    rasr_config=rasr_config_memristor,
                                    greedy_config=greedy_decoder_memristor,
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    prior_scales=[0.5],
                                    lm_scales=[0.8],
                                    batch_size=3500000,
                                    max_runs=1,
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v10,
                                    recog_network_module=network_module_mem_v11,
                                    recog_model_config_class=MemristorModelTrainConfigV11,
                                    fast_inference=True,
                                    search_gpu=48,
                                    no_outq=True,
                                )



    if chains_only:  # seeds / v12 / v13 / finetune blocks and the base report belong to base.py only
        return FINETUNE_MODELS, memristor_report

    from ...pytorch_networks.ctc.qat_0711.memristor_v12_cfg import QuantModelTrainConfigV12 as MemristorModelTrainConfigV12
    weight_bit = 4
    activation_bit = 8
    dim = 512
    epochs = 1000
    frontend_config_dim = _make_frontend_config(dim)
    prior_train_dac_settings = DacAdcHardwareSettings(
        input_bits=0,
        output_precision_bits=0,
        output_range_bits=0,
        hardware_input_vmax=0.6,
        hardware_output_current_scaling=8020.0,
    )

    model_config = MemristorModelTrainConfigV12(
        **_make_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
        weight_bit_prec=[4] * 12,
        pos_enc_converter_hardware_settings=prior_train_dac_settings,
    )
    for seed in range(3):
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
            #############
            "batch_size": 360 * 16000,
            "max_seq_length": {"audio_features": 35 * 16000},
            "accum_grad_multiple_step": 1,
            "gradient_clip_norm": 1.0,
            "seed": seed,
            "torch_amp_options": {"dtype": "bfloat16"},
        }
        train_args = {
            "config": train_config_24gbgpu,
            "network_module": network_module_mem_v12,
            "net_args": {"model_config_dict": asdict(model_config)},
            "debug": False,
            "post_config": {"num_workers_per_gpu": 8},
            "use_speed_perturbation": True,
        }
        training_name = prefix_name + "/" + network_module_mem_v12 + f"_{epochs // 10}eps_test_conv_order_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}"
        train_job = training(training_name, train_data_bpe128, train_args, num_epochs=epochs, **default_returnn)

        train_job.rqmt['gpu_mem'] = 48
        train_job.rqmt['cpu'] = 8
        train_job.rqmt['mem'] = 36

        _ = run_non_memristor_eval(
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
        )

    for weight_precisions in [
        [8] * 3 + [4] * 6 + [8] * 3,
        [8] * 6 + [4] * 6,
        [8] * 3 + [4] * 2 + [3] * 2 + [4] * 2 + [8] * 3,
        [4] * 3 + [3] * 6 + [4] * 3,
        [8] * 2 + [4] * 8 + [8] * 2,
    ]:
        model_config = MemristorModelTrainConfigV12(
            **_make_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
            weight_bit_prec=weight_precisions,
            pos_enc_converter_hardware_settings=prior_train_dac_settings,
        )
        for seed in range(2 if weight_precisions == [8] * 3 + [4] * 6 + [8] * 3 else 1):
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
                #############
                "batch_size": 360 * 16000,
                "max_seq_length": {"audio_features": 35 * 16000},
                "accum_grad_multiple_step": 1,
                "gradient_clip_norm": 1.0,
                "seed": seed,
                "torch_amp_options": {"dtype": "bfloat16"},
            }
            train_args = {
                "config": train_config_24gbgpu,
                "network_module": network_module_mem_v12,
                "net_args": {"model_config_dict": asdict(model_config)},
                "debug": False,
                "post_config": {"num_workers_per_gpu": 8},
                "use_speed_perturbation": True,
            }
            from itertools import groupby as _groupby
            w_str = "_".join(f"{v}x{sum(1 for _ in g)}" for v, g in _groupby(weight_precisions))
            training_name = prefix_name + "/" + network_module_mem_v12 + f"_{epochs // 10}eps_{dim}dim_w{w_str}_a{activation_bit}_seed_{seed}"
            train_job = training(training_name, train_data_bpe128, train_args, num_epochs=epochs, **default_returnn)


            if weight_precisions == [8] * 3 + [4] * 6 + [8] * 3:
                train_job.rqmt['gpu_mem'] = 48
                train_job.rqmt['cpu'] = 8
                train_job.rqmt['mem'] = 36
            elif not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):  # sync back was successful
                train_job.rqmt['cpu'] = 8
                train_job.hold()
                train_job.move_to_hpc = True
                if weight_precisions == [4] * 3 + [3] * 6 + [4] * 3:
                    train_job.rqmt['time'] = 24

            _ = run_non_memristor_eval(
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
            )

            run_memristor_cycle_eval(
                train_job=train_job,
                train_data=train_data_bpe128,
                train_config=train_config_24gbgpu,
                model_config=model_config,
                recog_name_prefix=prefix_name + "/" + network_module_mem_v12 +  f"_{epochs // 10}eps_{dim}dim_w{w_str}_a{activation_bit}_seed_{seed}",
                rasr_config=rasr_config_memristor,
                greedy_config=greedy_decoder_memristor,
                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                prior_scales=[0.5],
                lm_scales=[0.8],
                batch_size=3500000 if weight_bit not in [8] else 2500000,
                max_runs=5,
                report_dict=memristor_report,
                prior_network_module=network_module_mem_v12,
                recog_network_module=network_module_mem_v12,
                fast_inference=True,
            )

    # finetuning experiments
    for weight_precisions in [
        [3] * 12,
        [4] * 12,
        [8] * 12,
        [8] * 2 + [4] * 8 + [8] * 2,
        [4] * 3 + [3] * 6 + [4] * 3,
        [4] * 4 + [3] * 4 + [4] * 4,
        [4] * 5 + [3] * 2 + [4] * 5,
        [4] * 4 + [2] * 4 + [4] * 4,
        [8] * 2 + [3] * 8 + [8] * 2,
        [4] * 3 + [2] * 6 + [4] * 3,
        [8] * 2 + [2] * 8 + [8] * 2,
    ]:
        # TODO: define the baseline. Either 8 bit or 4 bit
        # TODO: finetune
        for num_finetune_epochs in [10, 50, 100, 250, 500, 750, 1000]:
            if weight_precisions not in [[3] * 12, [4] * 12, [8] * 12]:
                if num_finetune_epochs > 250:
                    continue
                if weight_precisions not in [
        [3] * 12,
        [4] * 12,
        [8] * 12,
        [8] * 2 + [4] * 8 + [8] * 2,
    ] and not num_finetune_epochs == 100:
                    continue
            model_config = MemristorModelTrainConfigV12(
                **_make_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
                weight_bit_prec=weight_precisions,
                pos_enc_converter_hardware_settings=prior_train_dac_settings,
            )
            checkpoint_prefix = "conformer.module_list"
            train_config_24gbgpu = {
                "optimizer": {
                    "class": "radam",
                    "epsilon": 1e-12,
                    "weight_decay": 1e-2,
                    "decoupled_weight_decay": True,
                },
                "learning_rates": list(np.linspace(7e-6, 5e-4, (num_finetune_epochs // 2)))
                                  + list(np.linspace(5e-4, 1e-7, (num_finetune_epochs // 2))),
                #############
                "batch_size": 360 * 16000,
                "max_seq_length": {"audio_features": 35 * 16000},
                "accum_grad_multiple_step": 1,
                "gradient_clip_norm": 1.0,
                "torch_amp_options": {"dtype": "bfloat16"},
                "preload_from_files": {
                    "conformer": {
                        "filename": FINETUNE_MODELS['experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor/ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1.baseline_512dim_sub4_48gbgpu_100eps_radam_bs360_sp'],
                        "init_for_train": True,
                        "ignore_missing": False,
                        "var_name_mapping": {
                            **{
                                new: old
                                for layer in range(12)
                                for old, new in [
                                    (f"{checkpoint_prefix}.{layer}.module_list.2.layernorm.weight",
                                     f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.layernorm.weight"),
                                    (f"{checkpoint_prefix}.{layer}.module_list.2.layernorm.bias",
                                     f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.layernorm.bias"),
                                    (f"{checkpoint_prefix}.{layer}.module_list.2.pos_bias_u",
                                     f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.pos_bias_u"),
                                    (f"{checkpoint_prefix}.{layer}.module_list.2.pos_bias_v",
                                     f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.pos_bias_v"),
                                    (f"{checkpoint_prefix}.{layer}.module_list.2.qkv_proj.weight",
                                     f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.qkv_proj.weight"),
                                    (f"{checkpoint_prefix}.{layer}.module_list.2.qkv_proj.bias",
                                     f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.qkv_proj.bias"),
                                    (f"{checkpoint_prefix}.{layer}.module_list.2.out_proj.weight",
                                     f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj.weight"),
                                    (f"{checkpoint_prefix}.{layer}.module_list.2.out_proj.bias",
                                     f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj.bias"),
                                    (f"{checkpoint_prefix}.{layer}.module_list.2.linear_pos.weight",
                                     f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.linear_pos.weight"),
                                    ("output_linears.0.weight", "final_linear.0.weight"),
                                    ("output_linears.0.bias", "final_linear.0.bias"),
                                ]
                            },
                        },
                        'allowed_missing_prefix': get_observer_excludes(),
                    }
                }
            }
            train_args = {
                "config": train_config_24gbgpu,
                "network_module": network_module_mem_v12,
                "net_args": {"model_config_dict": asdict(model_config)},
                "debug": False,
                "post_config": {"num_workers_per_gpu": 8},
                "use_speed_perturbation": True,
            }
            from itertools import groupby as _groupby
            w_str = "_".join(f"{v}x{sum(1 for _ in g)}" for v, g in _groupby(weight_precisions))
            training_name = prefix_name + "/" + network_module_mem_v12 + f"_finetune_{num_finetune_epochs // 10}eps_{512}dim_w{w_str}_a{activation_bit}"
            train_job = training(training_name, train_data_bpe128, train_args, num_epochs=num_finetune_epochs, **default_returnn)
            if weight_precisions not in [
                    [3] * 12,
                    [4] * 12,
                    [8] * 12,
                    [8] * 2 + [4] * 8 + [8] * 2,
            ] and not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                train_job.rqmt['cpu'] = 8
                train_job.hold()
                train_job.move_to_hpc = True
            else:
              train_job.rqmt['gpu_mem'] = 24
              train_job.rqmt['cpu'] = 8
              train_job.rqmt['mem'] = 36
              train_job.has_priority = True

            _ = run_non_memristor_eval(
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
            )
            if weight_precisions == [4] * 12:
                model_config = MemristorModelTrainConfigV12(
                    **_make_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
                    weight_bit_prec=weight_precisions,
                    pos_enc_converter_hardware_settings=prior_train_dac_settings,
                )
                model_config.module_list =["ff", "mhsa","conv", "ff"]

                train_config_24gbgpu = {
                    "optimizer": {
                        "class": "radam",
                        "epsilon": 1e-12,
                        "weight_decay": 1e-2,
                        "decoupled_weight_decay": True,
                    },
                    "learning_rates": list(np.linspace(7e-6, 5e-4, (num_finetune_epochs // 2)))
                                      + list(np.linspace(5e-4, 1e-7, (num_finetune_epochs // 2))),
                    #############
                    "batch_size": 360 * 16000,
                    "max_seq_length": {"audio_features": 35 * 16000},
                    "accum_grad_multiple_step": 1,
                    "gradient_clip_norm": 1.0,
                    "torch_amp_options": {"dtype": "bfloat16"},
                    "preload_from_files": {
                        "conformer": {
                            "filename": FINETUNE_MODELS[prefix_name + "/" + network_module_mem_v10 + f"_{100}eps_{dim}dim_w{8}_a{8}_seed_{0}"],
                            "init_for_train": True,
                            "ignore_missing": False,
                            'ignore_params_prefixes': get_observer_excludes(),
                            # "var_name_mapping": {
                            #     **{
                            #         new: old
                            #         for layer in range(12)
                            #         for old, new in [
                            #             (f"{checkpoint_prefix}.{layer}.module_list.2.layernorm.weight",
                            #                 f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.layernorm.weight"),
                            #             (f"{checkpoint_prefix}.{layer}.module_list.2.layernorm.bias",
                            #                 f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.layernorm.bias"),
                            #             (f"{checkpoint_prefix}.{layer}.module_list.2.pos_bias_u",
                            #                 f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.pos_bias_u"),
                            #             (f"{checkpoint_prefix}.{layer}.module_list.2.pos_bias_v",
                            #                 f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.pos_bias_v"),
                            #             (f"{checkpoint_prefix}.{layer}.module_list.2.qkv_proj.weight",
                            #                 f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.qkv_proj.weight"),
                            #             (f"{checkpoint_prefix}.{layer}.module_list.2.qkv_proj.bias",
                            #                 f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.qkv_proj.bias"),
                            #             (f"{checkpoint_prefix}.{layer}.module_list.2.out_proj.weight",
                            #                 f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj.weight"),
                            #             (f"{checkpoint_prefix}.{layer}.module_list.2.out_proj.bias",
                            #                 f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.out_proj.bias"),
                            #             (f"{checkpoint_prefix}.{layer}.module_list.2.linear_pos.weight",
                            #                 f"{checkpoint_prefix}.{layer}.module_list.2.mhsa.linear_pos.weight"),
                            #             ("output_linears.0.weight", "final_linear.0.weight"),
                            #             ("output_linears.0.bias", "final_linear.0.bias"),
                            #         ]
                            #     },
                            # },
                            # 'allowed_missing_prefix': get_observer_excludes(),
                        }
                    }
                }
                train_args = {
                    "config": train_config_24gbgpu,
                    "network_module": network_module_mem_v12,
                    "net_args": {"model_config_dict": asdict(model_config)},
                    "debug": False,
                    "post_config": {"num_workers_per_gpu": 8},
                    "use_speed_perturbation": True,
                }
                from itertools import groupby as _groupby
                w_str = "_".join(f"{v}x{sum(1 for _ in g)}" for v, g in _groupby(weight_precisions))
                # this already uses new observers
                training_name = prefix_name + "/" + network_module_mem_v12 + f"_finetune_fromw8_{num_finetune_epochs // 10}eps_{512}dim_w{w_str}_a{activation_bit}"
                train_job = training(training_name, train_data_bpe128, train_args, num_epochs=num_finetune_epochs,
                    **default_returnn)
                if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):  # sync back was successful
                    train_job.rqmt['cpu'] = 8
                    train_job.hold()
                    train_job.move_to_hpc = True
                    train_job.rqmt['time'] = 24 if num_finetune_epochs < 250 else 48

                _ = run_non_memristor_eval(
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
                )




    from ...pytorch_networks.ctc.qat_0711.memristor_v13_cfg import QuantModelTrainConfigV13 as MemristorModelTrainConfigV13
    # TODO: finetune
    for weight_bit in [4, 8]:
        for activation_bit in [8]:
            for epochs in [1000]:
                for dim in [512]:
                    for weight_dropout in [0.0, 0.1, 0.2]:
                        frontend_config_dim = _make_frontend_config(dim)
                        prior_train_dac_settings = DacAdcHardwareSettings(
                            input_bits=0,
                            output_precision_bits=0,
                            output_range_bits=0,
                            hardware_input_vmax=0.6,
                            hardware_output_current_scaling=8020.0,
                        )

                        model_config = MemristorModelTrainConfigV13(
                            **_make_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
                            weight_bit_prec=weight_bit,
                            pos_enc_converter_hardware_settings=prior_train_dac_settings,
                            weight_dropout=weight_dropout,
                        )

                        for seed in range(2):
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
                                #############
                                "batch_size": 360 * 16000,
                                "max_seq_length": {"audio_features": 35 * 16000},
                                "accum_grad_multiple_step": 1,
                                "gradient_clip_norm": 1.0,
                                "seed": seed,
                                "torch_amp_options": {"dtype": "bfloat16"},
                            }
                            train_args = {
                                "config": train_config_24gbgpu,
                                "network_module": network_module_mem_v13,
                                "net_args": {"model_config_dict": asdict(model_config)},
                                "debug": False,
                                "post_config": {"num_workers_per_gpu": 8},
                                "use_speed_perturbation": True,
                            }
                            training_name = prefix_name + "/" + network_module_mem_v13 + f"_{epochs // 10}eps_wdrop{weight_dropout}_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}"
                            train_job = training(training_name, train_data_bpe128, train_args, num_epochs=epochs,
                                **default_returnn)

                            if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):  # sync back was successful
                                train_job.rqmt['cpu'] = 8
                                train_job.hold()
                                train_job.move_to_hpc = True

                            _ = run_non_memristor_eval(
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
                            )

                            # memristor cycle eval of these wdrop trainings lives in
                            # noise.py (fast path) -- the eager base-graph copy was
                            # removed 2026-08-03


    tk.register_report("reports/lbs/v2/memristor_bpe", partial(build_qat_report_v2, memristor_report),
                       required=memristor_report, update_frequency=400)
    return FINETUNE_MODELS, memristor_report


# bpe_ls960_1225_memristor_mixed_prec -> memristor_mixed_prec.py, bpe_ls960_1225_memristor_pruning -> memristor_pruning.py
# (moved 2026-10-05, one file per chain session; old state: memristor.py.bak_20261005b)


def bpe_ls960_1225_memristor_readout_test():
    """Pre-merge test of the SynaptogenML readout-noise model API (test pin new_v6): the seeded
    v11 512dim A/B setup with arms legacy / physical / off. Expected: physical == noisefix_seeded,
    off == noisefree_seeded (v4 pin); see observations/synaptogen_readout_noise_plan.md (Phase 1b).
    Setup copied verbatim from bpe_ls960_1225_memristor so trainings/conversions/priors dedup."""
    prefix_name = "experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"

    train_settings = DatasetSettings(
        preemphasis=0.97,  # TODO: Check if this is really useful
        peak_normalization=True,  # TODO: Also check if really useful, older Attention setups did not have that
        # training
        train_partition_epoch=10,
        train_seq_ordering="laplace:.1000",
    )

    # build the training datasets object containing train, cv, dev-train and the extern_data dict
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

    test_dataset_tuples = {}
    for testset in ["test-clean", "test-other"]:
        test_dataset_tuples[testset] = build_test_dataset(
            dataset_key=testset,
            settings=train_settings,
        )

    arpa_4gram_lm = get_4gram_binary_lm(prefix_name=prefix_name)

    default_returnn = {
        "returnn_exe": RETURNN_EXE,
        "returnn_root": MINI_RETURNN_ROOT,
    }

    from ...pytorch_networks.ctc.decoder.rasr_ctc_v1 import DecoderConfig as RasrDecoderConfig
    from ...rasr_recog_config import get_tree_timesync_recog_config, get_no_op_label_scorer_config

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
        turn_off_quant="leave_as_is",  # this does not have memristor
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

    from ...pytorch_networks.ctc.conformer_1023.i6modelsV1_VGG4LayerActFrontendV1_v6_cfg import \
        SpecaugConfig, VGG4LayerActFrontendV1Config_mod, ModelConfig, LogMelFeatureExtractionV1Config

    FINETUNE_MODELS = {}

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
        max_dim_feat=16,  # Normal Style
        num_repeat_feat=5,
    )
    frontend_config = VGG4LayerActFrontendV1Config_mod(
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

    from ...pytorch_networks.ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1_cfg import (
        ModelConfig as RelPosModelConfigV1,
        ConformerPosEmbConfig,
    )

    pos_emb_cfg = ConformerPosEmbConfig(
        learnable_pos_emb=False,
        rel_pos_clip=16,
        with_linear_pos=True,
        with_pos_bias=True,
        separate_pos_emb_per_head=True,
        pos_emb_dropout=0.0,
    )

    memristor_report = {}
    baseline_network_module = "ctc.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1"

    model_config = RelPosModelConfigV1(
        feature_extraction_config=fe_config,
        frontend_config=frontend_config,
        specaug_config=specaug_config_full,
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
        pos_emb_config=pos_emb_cfg,
        module_list=["ff", "conv", "mhsa", "ff"],
        module_scales=[0.5, 1.0, 1.0, 0.5],
        aux_ctc_loss_layers=None,
        aux_ctc_loss_scales=None,
        dropout_broadcast_axes=None,
        mhsa_with_bias=True,
    )

    def _make_frontend_config(out_features):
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
            out_features=out_features,
            activation=None,
        )

    def _make_model_config_kwargs(frontend_config, conformer_size, activation_bit, converter_hardware_settings):
        return dict(
            feature_extraction_config=fe_config,
            frontend_config=frontend_config,
            specaug_config=specaug_config_full,
            label_target_size=vocab_size_without_blank,
            conformer_size=conformer_size,
            num_layers=12,
            num_heads=8,
            ff_dim=conformer_size * 4,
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
            converter_hardware_settings=converter_hardware_settings,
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
        )

    network_module_mem_v7 = "ctc.qat_0711.memristor_v7"
    network_module_mem_v10 = "ctc.qat_0711.memristor_v10"
    network_module_mem_v11 = "ctc.qat_0711.memristor_v11"
    network_module_mem_v12 = "ctc.qat_0711.memristor_v12"
    network_module_mem_v13 = "ctc.qat_0711.memristor_v13"
    network_module_mem_v14 = "ctc.qat_0711.memristor_v14"

    from ...pytorch_networks.ctc.qat_0711.memristor_v7_cfg import QuantModelTrainConfigV7 as MemristorModelTrainConfigV7
    from ...pytorch_networks.ctc.qat_0711.memristor_v8_cfg import QuantModelTrainConfigV8 as MemristorModelTrainConfigV8

    from torch_memristor.memristor_modules import DacAdcHardwareSettings, CycleCorrectionSettings

    eval_prefix = prefix_name + "/readout_test"

    # 2026-10-20: decoder without per-frame search stats for the NEW lineariv rows (flag is hashed);
    # the finished v6 rows keep rasr_config_memristor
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
    from ...pytorch_networks.ctc.qat_0711.memristor_v11_cfg import \
        QuantModelTrainConfigV11 as MemristorModelTrainConfigV11
    for activation_bit in [8]:
        for epochs in [1000]:
            for dim in [512]:
                for weight_bit in [4, 8]:
                    frontend_config_dim = _make_frontend_config(dim)
                    prior_train_dac_settings = DacAdcHardwareSettings(
                        input_bits=0,
                        output_precision_bits=0,
                        output_range_bits=0,
                        hardware_input_vmax=0.6,
                        hardware_output_current_scaling=8020.0,
                    )
                    model_config = MemristorModelTrainConfigV8(
                        **_make_model_config_kwargs(frontend_config_dim, dim, activation_bit, prior_train_dac_settings),
                        weight_bit_prec=weight_bit,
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
                            #############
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
                        training_name = prefix_name + "/" + network_module_mem_v10 + f"_{epochs//10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}"
                        train_job = training(training_name, train_data_bpe128, train_args, num_epochs=epochs, **default_returnn)
                        if not os.path.exists(f"{train_job._sis_path()}/finished.run.1"):
                            # hash guard: the training must already exist; never train from this config
                            train_job.hold()
                        # 2026-11-30: digital hypotheses for the greedy breakdown jobs; same arguments as the
                        # fixed_recog width rows, so these searches dedup with the finished ones
                        readout_search_jobs = {}
                        digital_name = eval_prefix + "/" + network_module_mem_v10 + f"_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}"
                        eval_model(
                            training_name=digital_name,
                            train_job=train_job,
                            train_args=train_args,
                            train_data=train_data_bpe128,
                            decoder_config=copy.deepcopy(as_training_rasr_config),
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            result_dict={},
                            decoder_module="ctc.decoder.rasr_ctc_v1",
                            prior_scales=[0.5],
                            lm_scales=[0.8],
                            import_memristor=True,
                            run_rasr=True,
                            run_best_4=False,
                            run_best=False,
                            search_job_collector=readout_search_jobs,
                        )
                        eval_model(
                            training_name=digital_name + "/greedy",
                            train_job=train_job,
                            train_args=train_args,
                            train_data=train_data_bpe128,
                            decoder_config=as_training_greedy_decoder_config,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            result_dict={},
                            decoder_module="ctc.decoder.greedy_bpe_ctc_quant_v1",
                            prior_scales=[0.0],
                            lm_scales=[0.0],
                            import_memristor=True,
                            run_rasr=False,
                            run_best_4=False,
                            run_best=False,
                            with_prior=False,
                            search_job_collector=readout_search_jobs,
                        )
                        seeded_batch_size = 3500000 if weight_bit not in [8] else 2500000
                        for readout_noise in ["legacy", "physical", "off"]:
                            # same arguments as the noisefix/noisefree_seeded arms, pin + model via the new API
                            run_memristor_cycle_eval(
                                search_job_collector=readout_search_jobs,
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_24gbgpu,
                                model_config=model_config,
                                recog_name_prefix=eval_prefix + "/" + network_module_mem_v11 + f"_v6_{readout_noise}_seeded_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}",
                                rasr_config=rasr_config_memristor,
                                # greedy_config=None,  # pre-2026-11-23
                                greedy_config=greedy_decoder_memristor,  # 2026-11-23: greedy column of the step table (adds searches only)
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.5],
                                lm_scales=[0.8],
                                batch_size=seeded_batch_size,
                                max_runs=3,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v10,
                                recog_network_module=network_module_mem_v11,
                                recog_model_config_class=MemristorModelTrainConfigV11,
                                search_gpu=24,
                                eval_recog_network_module="ctc.qat_0711.memristor_v11_seeded_fast",
                                readout_noise=readout_noise,
                                synaptogen_pin="new_v6",
                            )
                        for readout_noise in ["legacy", "physical", "off"]:
                            # linear I-V oracle arms (pin v8 = v6 + set_linear_iv), paired with the v6 rows above:
                            # same model file, conversions and priors; only the recognitions are new
                            run_memristor_cycle_eval(
                                search_job_collector=readout_search_jobs,
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_24gbgpu,
                                model_config=model_config,
                                recog_name_prefix=eval_prefix + "/" + network_module_mem_v11 + f"_v8_lineariv_{readout_noise}_seeded_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}",
                                rasr_config=rasr_config_memristor_nostats,
                                greedy_config=None,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.5],
                                lm_scales=[0.8],
                                batch_size=seeded_batch_size,
                                max_runs=3,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v10,
                                recog_network_module=network_module_mem_v11,
                                recog_model_config_class=MemristorModelTrainConfigV11,
                                search_gpu=24,
                                eval_recog_network_module="ctc.qat_0711.memristor_v11_seeded_fast",
                                readout_noise=readout_noise,
                                synaptogen_pin="new_v8",
                                linear_iv=True,
                            )
                        # 2026-11-16: ideal programming (r set exactly) on the v6 API, arms physical / off x out-quant / no_outq;
                        # conversions + priors dedup with the _ideal_seed_0 rows of bpe_ls960_1225_memristor, off is deterministic
                        from synaptogen_ml.memristor_modules.config import CycleCorrectionSettings as SynCycleCorrectionSettings
                        model_config_ideal = copy.deepcopy(model_config)
                        model_config_ideal.correction_settings = SynCycleCorrectionSettings(
                            num_cycles=None, test_input_value=None, relative_deviation=None, ideal_programming=True
                        )
                        dac_settings_ideal = DacAdcHardwareSettings(
                            input_bits=8, output_precision_bits=4, output_range_bits=4,
                            hardware_input_vmax=0.6, hardware_output_current_scaling=5476.0,
                        )
                        posenc_dac_settings_ideal = DacAdcHardwareSettings(
                            input_bits=8, output_precision_bits=1, output_range_bits=7,
                            hardware_input_vmax=0.6, hardware_output_current_scaling=5476.0,
                        )
                        for readout_noise in ["physical", "off"]:
                            for no_outq in [False, True]:
                                run_memristor_cycle_eval(
                                    search_job_collector=readout_search_jobs,
                                    train_job=train_job,
                                    train_data=train_data_bpe128,
                                    train_config=train_config_24gbgpu,
                                    model_config=model_config_ideal,
                                    recog_name_prefix=eval_prefix + "/" + network_module_mem_v11 + f"_v6_{readout_noise}_ideal_seeded_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}",
                                    rasr_config=rasr_config_memristor_nostats,
                                    # greedy_config=None,  # pre-2026-11-23
                                    greedy_config=greedy_decoder_memristor,  # 2026-11-23: greedy column of the step table (adds searches only)
                                    dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                    prior_scales=[0.5],
                                    lm_scales=[0.8],
                                    batch_size=seeded_batch_size,
                                    max_runs=1,  # ideal cells + seeded module: a 2nd cycle would repeat the 1st
                                    report_dict=memristor_report,
                                    prior_network_module=network_module_mem_v10,
                                    recog_network_module=network_module_mem_v11,
                                    recog_model_config_class=MemristorModelTrainConfigV11,
                                    recog_dac_settings=dac_settings_ideal,
                                    posenc_dac_settings=posenc_dac_settings_ideal,
                                    search_gpu=24,
                                    eval_recog_network_module=("ctc.qat_0711.no_outq." if no_outq else "ctc.qat_0711.") + "memristor_v11_seeded_fast",
                                    readout_noise=readout_noise,
                                    synaptogen_pin="new_v6",
                                    no_outq=no_outq,
                                    search_gpu_strict=True,  # keep on gpu_48gb (L40S only): device WER is GPU-type dependent
                                )

                        # 2026-11-16 ladder 1 (digital -> ideal device, dev-other lm0.8/p0.5 digital: w8 5.48, w4 5.84): ideal cells,
                        # readout off, no_outq, 1 cycle; DAC/ADC made transparent step by step (12 bit), pos-enc ADC is 1 bit by default
                        def _dac(input_bits=8, prec=4, ran=4, scaling=5476.0):
                            return DacAdcHardwareSettings(input_bits=input_bits, output_precision_bits=prec, output_range_bits=ran,
                                                          hardware_input_vmax=0.6, hardware_output_current_scaling=scaling)
                        ladder_cells = [  # tag, main DAC/ADC, pos-enc DAC/ADC, linear I-V oracle
                            ("adc12r4", _dac(prec=12), _dac(prec=1, ran=7), False),
                            ("adc12r8", _dac(prec=12, ran=8), _dac(prec=1, ran=7), False),
                            ("adc12r8_pe12", _dac(prec=12, ran=8), _dac(prec=12, ran=7), False),
                            ("dac12", _dac(input_bits=12), _dac(input_bits=12, prec=1, ran=7), False),
                            ("transparent", _dac(input_bits=12, prec=12, ran=8), _dac(input_bits=12, prec=12, ran=7), False),
                            # + linear I-V oracle (pin v8) with the secant-matched current scaling: residual = pure arithmetic
                            ("transparent_lineariv", _dac(input_bits=12, prec=12, ran=8, scaling=5514.0),
                             _dac(input_bits=12, prec=12, ran=7, scaling=5514.0), True),
                            # 2026-12-03: minimal ADC (the exact column sum lives on a 1/128 grid -> 7 fractional bits
                            # suffice in theory); and the 12-bit-DAC regression split into main DAC vs pos-enc DAC
                            ("adc5r4", _dac(prec=5), _dac(prec=1, ran=7), False),
                            ("adc6r4", _dac(prec=6), _dac(prec=1, ran=7), False),
                            ("adc7r4", _dac(prec=7), _dac(prec=1, ran=7), False),
                            ("adc8r4", _dac(prec=8), _dac(prec=1, ran=7), False),
                            ("dac12main_adc12", _dac(input_bits=12, prec=12, ran=8), _dac(prec=12, ran=7), False),
                            ("dac12pe_adc12", _dac(prec=12, ran=8), _dac(input_bits=12, prec=12, ran=7), False),
                        ]
                        for tag, dac_main, dac_posenc, lin in ladder_cells:
                            run_memristor_cycle_eval(
                                search_job_collector=readout_search_jobs,
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_24gbgpu,
                                model_config=model_config_ideal,
                                recog_name_prefix=eval_prefix + "/" + network_module_mem_v11 + f"_{'v8' if lin else 'v6'}_off_ideal_{tag}_seeded_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}",
                                rasr_config=rasr_config_memristor_nostats,
                                # greedy_config=None,  # pre-2026-11-23
                                greedy_config=greedy_decoder_memristor,  # 2026-11-23: greedy column of the step table (adds searches only)
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.5],
                                lm_scales=[0.8],
                                batch_size=seeded_batch_size,
                                max_runs=1,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v10,
                                recog_network_module=network_module_mem_v11,
                                recog_model_config_class=MemristorModelTrainConfigV11,
                                recog_dac_settings=dac_main,
                                posenc_dac_settings=dac_posenc,
                                search_gpu=24,
                                eval_recog_network_module="ctc.qat_0711.no_outq.memristor_v11_seeded_fast",
                                readout_noise="off",
                                synaptogen_pin="new_v8" if lin else "new_v6",
                                linear_iv=lin,
                                no_outq=True,
                                search_gpu_strict=True,
                            )

                        # 2026-11-16 ladder 2 (programming accuracy): write-verify at the read voltage 0.6 V (I * 8020 ~ bit value),
                        # readout off, out-quant, 3 cycles; endpoints are _v6_off_seeded (no verify) and _v6_off_ideal_seeded
                        for deviation in [0.2, 0.1, 0.05]:
                            model_config_verify = copy.deepcopy(model_config)
                            model_config_verify.correction_settings = SynCycleCorrectionSettings(
                                num_cycles=10, test_input_value=0.6, relative_deviation=deviation, ideal_programming=False
                            )
                            run_memristor_cycle_eval(
                                search_job_collector=readout_search_jobs,
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_24gbgpu,
                                model_config=model_config_verify,
                                prior_model_config=model_config,  # digital prior does not depend on the programming -> shared
                                recog_name_prefix=eval_prefix + "/" + network_module_mem_v11 + f"_v6_off_verify{deviation}_seeded_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}",
                                rasr_config=rasr_config_memristor_nostats,
                                # greedy_config=None,  # pre-2026-11-23
                                greedy_config=greedy_decoder_memristor,  # 2026-11-23: greedy column of the step table (adds searches only)
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.5],
                                lm_scales=[0.8],
                                batch_size=seeded_batch_size,
                                max_runs=3,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v10,
                                recog_network_module=network_module_mem_v11,
                                recog_model_config_class=MemristorModelTrainConfigV11,
                                search_gpu=24,
                                eval_recog_network_module="ctc.qat_0711.memristor_v11_seeded_fast",
                                readout_noise="off",
                                synaptogen_pin="new_v6",
                                search_gpu_strict=True,
                            )

                        # 2026-11-23 ladder 3 (does the 12-bit ADC gain survive noisy cells?): stochastic programming + physical
                        # readout noise, out-quant, 3 cycles, without / with write-verify 0.1; baselines _v6_physical_seeded, _v6_off_verify0.1
                        # 2026-12-03: + ADC precision 6 / 8 under verify 0.1 (prec 12 rows unchanged)
                        for verify, adc_prec in [(None, 12), (0.1, 12), (0.1, 6), (0.1, 8)]:
                            model_config_adc = copy.deepcopy(model_config)
                            if verify is not None:
                                model_config_adc.correction_settings = SynCycleCorrectionSettings(
                                    num_cycles=10, test_input_value=0.6, relative_deviation=verify, ideal_programming=False
                                )
                            run_memristor_cycle_eval(
                                search_job_collector=readout_search_jobs,
                                train_job=train_job,
                                train_data=train_data_bpe128,
                                train_config=train_config_24gbgpu,
                                model_config=model_config_adc,
                                prior_model_config=model_config,
                                recog_name_prefix=eval_prefix + "/" + network_module_mem_v11 + f"_v6_physical{'' if verify is None else f'_verify{verify}'}_adc{adc_prec}r4_seeded_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}",
                                rasr_config=rasr_config_memristor_nostats,
                                greedy_config=greedy_decoder_memristor,
                                dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                                prior_scales=[0.5],
                                lm_scales=[0.8],
                                batch_size=seeded_batch_size,
                                max_runs=3,
                                report_dict=memristor_report,
                                prior_network_module=network_module_mem_v10,
                                recog_network_module=network_module_mem_v11,
                                recog_model_config_class=MemristorModelTrainConfigV11,
                                recog_dac_settings=_dac(prec=adc_prec, scaling=8020.0),  # stochastic rows keep the 8020 calibration
                                search_gpu=24,
                                eval_recog_network_module="ctc.qat_0711.memristor_v11_seeded_fast",
                                readout_noise="physical",
                                synaptogen_pin="new_v6",
                                search_gpu_strict=True,
                            )

                        # 2026-11-30: greedy vs LM error breakdown per arm (CPU only): (arm tag, cycles, no_outq)
                        from .greedy_breakdown import wire_greedy_breakdown
                        for arm, arm_cycles, arm_no_outq in [
                            ("v6_legacy", 3, False), ("v6_physical", 3, False), ("v6_off", 3, False),
                            ("v6_physical_ideal", 1, False), ("v6_physical_ideal", 1, True),
                            ("v6_off_ideal", 1, True), ("v6_off_ideal_adc12r4", 1, True),
                            ("v6_off_verify0.1", 3, False),
                            ("v6_physical_adc12r4", 3, False), ("v6_physical_verify0.1_adc12r4", 3, False),
                        ]:
                            arm_prefix = eval_prefix + "/" + network_module_mem_v11 + f"_{arm}_seeded_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}" + ("_no_outq" if arm_no_outq else "")
                            wire_greedy_breakdown(
                                readout_search_jobs,
                                out_name=arm_prefix + "/greedy_breakdown",
                                digital_lm_name=digital_name,
                                digital_greedy_name=digital_name + "/greedy",
                                device_prefix=arm_prefix,
                                epoch=epochs,
                                cycles=arm_cycles,
                                reference_corpus=dev_dataset_tuples["dev-other"][1],
                            )

                        # 2026-12-03: digital reference WITHOUT output quantizers (the no_outq device rows had none);
                        # same checkpoint/prior as the digital eval, recognition module = no_outq shim of memristor_v10
                        digital_no_outq_name = eval_prefix + "/" + network_module_mem_v10 + f"_digital_no_outq_{epochs // 10}eps_{dim}dim_w{weight_bit}_a{activation_bit}_seed_{seed}"
                        res_digital_no_outq, _ = eval_model(
                            training_name=digital_no_outq_name,
                            train_job=train_job,
                            train_args=train_args,
                            train_data=train_data_bpe128,
                            decoder_config=as_training_rasr_config,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
                            result_dict={},
                            decoder_module="ctc.decoder.rasr_ctc_v1",
                            prior_scales=[0.5],
                            lm_scales=[0.8],
                            import_memristor=True,
                            get_best_params=True,
                            run_rasr=True,
                            run_best_4=False,
                            run_best=False,
                            recog_network_module="ctc.qat_0711.no_outq.memristor_v10",
                        )
                        memristor_report[digital_no_outq_name] = res_digital_no_outq
                        res_digital_no_outq_greedy, _ = eval_model(
                            training_name=digital_no_outq_name + "/greedy",
                            train_job=train_job,
                            train_args=train_args,
                            train_data=train_data_bpe128,
                            decoder_config=as_training_greedy_decoder_config,
                            dev_dataset_tuples={"dev-other": dev_dataset_tuples["dev-other"]},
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
                            recog_network_module="ctc.qat_0711.no_outq.memristor_v10",
                        )
                        memristor_report[digital_no_outq_name + "_greedy"] = res_digital_no_outq_greedy

    tk.register_report("reports/lbs/v2/memristor_bpe_readout_test", partial(build_qat_report_v2, memristor_report),
                       required=memristor_report, update_frequency=400)

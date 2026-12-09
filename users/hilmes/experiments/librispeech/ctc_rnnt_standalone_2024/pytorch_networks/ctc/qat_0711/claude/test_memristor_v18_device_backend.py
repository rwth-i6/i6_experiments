"""Local check of claude/memristor_v18_device_backend* (CPU, tiny random config, no cluster).

Run from the repo root with the SynaptogenML checkout that has synaptogen_ml.empirical first on the path:
  PYTHONPATH=<SynaptogenML>:recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/.../ctc/qat_0711/claude/test_memristor_v18_device_backend.py

Checks: (1) device_spec None / synaptogen -> the v18 recognition model has exactly the v17 state-dict keys;
(2) device_spec w_pcmo -> the conversion model programs through the EmpiricalBackend (pulse-count arrays),
its converted state dict loads strict into the v18 recognition model and a tiny forward runs;
(3) the no_outq shim strips the out-quants; (4) derived DAC/ADC settings differ from the Synaptogen ones.
"""
import importlib
import sys
from dataclasses import asdict

import torch

_pkg = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc"


def _make_config_dict(cfg_mod, dim=128, num_layers=1, device_spec=None, num_cycles=1):
    from synaptogen_ml.memristor_modules.memristor import DacAdcHardwareSettings
    fe_mod = importlib.import_module(f"{_pkg}.conformer_1023.i6modelsV1_VGG4LayerActFrontendV1_v6_cfg")
    pos_mod = importlib.import_module(f"{_pkg}.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1_cfg")
    dac = DacAdcHardwareSettings(input_bits=8, output_precision_bits=4, output_range_bits=4,
                                 hardware_input_vmax=0.6, hardware_output_current_scaling=8020.0)
    posenc_dac = DacAdcHardwareSettings(input_bits=8, output_precision_bits=1, output_range_bits=7,
                                        hardware_input_vmax=0.6, hardware_output_current_scaling=8020.0)
    kwargs = dict(
        feature_extraction_config=fe_mod.LogMelFeatureExtractionV1Config(
            sample_rate=16000, win_size=0.025, hop_size=0.01, f_min=60, f_max=7600, min_amp=1e-10,
            num_filters=80, center=False),
        frontend_config=fe_mod.VGG4LayerActFrontendV1Config_mod(
            in_features=80, conv1_channels=32, conv2_channels=64, conv3_channels=64, conv4_channels=32,
            conv_kernel_size=(3, 3), conv_padding=None, pool1_kernel_size=(2, 1), pool1_stride=(2, 1),
            pool1_padding=None, pool2_kernel_size=(2, 1), pool2_stride=(2, 1), pool2_padding=None,
            activation_str="ReLU", out_features=dim, activation=None),
        specaug_config=fe_mod.SpecaugConfig(repeat_per_n_frames=25, max_dim_time=20, max_dim_feat=16,
                                            num_repeat_feat=5),
        label_target_size=127, conformer_size=dim, num_layers=num_layers, num_heads=4, ff_dim=4 * dim,
        att_weights_dropout=0.1, conv_dropout=0.1, ff_dropout=0.1, mhsa_dropout=0.1, conv_kernel_size=31,
        final_dropout=0.1, specauc_start_epoch=11,
        weight_quant_dtype="qint8", weight_quant_method="per_tensor_symmetric",
        activation_quant_dtype="qint8", activation_quant_method="per_tensor_symmetric",
        dot_quant_dtype="qint8", dot_quant_method="per_tensor_symmetric",
        Av_quant_dtype="qint8", Av_quant_method="per_tensor_symmetric", moving_average=None,
        activation_bit_prec=8, quantize_output=False, converter_hardware_settings=dac, quant_in_linear=True,
        num_cycles=num_cycles, correction_settings=None,
        pos_emb_config=pos_mod.ConformerPosEmbConfig(
            learnable_pos_emb=False, rel_pos_clip=16, with_linear_pos=True, with_pos_bias=True,
            separate_pos_emb_per_head=True, pos_emb_dropout=0.0),
        module_list=["ff", "mhsa", "conv", "ff"], module_scales=[0.5, 1.0, 1.0, 0.5],
        aux_ctc_loss_layers=None, aux_ctc_loss_scales=None, dropout_broadcast_axes=None,
        weight_bit_prec=3, weight_noise=None, pos_enc_converter_hardware_settings=posenc_dac,
        weight_dropout=0.0, weight_pruning=None,
    )
    if device_spec is not None:
        kwargs["device_spec"] = device_spec
    return asdict(cfg_mod.QuantModelTrainConfigV18(**kwargs))


def _run_ctx():
    try:
        from returnn.torch.context import init_forward_step_run_ctx
        init_forward_step_run_ctx(device="cpu", engine=None, epoch=1)
    except Exception as e:  # noqa: BLE001
        print(f"no run ctx ({e})")


def main():
    torch.manual_seed(0)
    cfg18 = importlib.import_module(f"{_pkg}.qat_0711.claude.memristor_v18_device_backend_cfg")
    conv18 = importlib.import_module(f"{_pkg}.qat_0711.claude.memristor_v18_device_backend")
    rec18 = importlib.import_module(f"{_pkg}.qat_0711.claude.memristor_v18_device_backend_mem_inited")
    rec17 = importlib.import_module(f"{_pkg}.qat_0711.claude.memristor_v17_dynmic_prec_mem_inited")
    shim18 = importlib.import_module(f"{_pkg}.qat_0711.no_outq.memristor_v18_device_backend_mem_inited")
    from synaptogen_ml.empirical import DeviceSpec

    # (1) synaptogen path == v17 module tree
    cfg_syn = _make_config_dict(cfg18)
    assert cfg_syn["device_spec"] is None
    m17 = rec17.Model({k: v for k, v in cfg_syn.items() if k != "device_spec"}, epoch=1, step=0)
    m18 = rec18.Model(cfg_syn, epoch=1, step=0)
    assert m18.device_backend is None and m18.device_spec.is_synaptogen
    assert set(m17.state_dict()) == set(m18.state_dict()), sorted(set(m17.state_dict()) ^ set(m18.state_dict()))[:10]
    assert m18.converter_hardware_settings.hardware_input_vmax == 0.6
    print(f"(1) synaptogen spec: {len(m18.state_dict())} state-dict keys identical to v17")

    # (2) measured devices: convert, save, load into the recognition model, forward
    spec = DeviceSpec(device="w_pcmo", seed=3).to_dict()
    cfg_w = _make_config_dict(cfg18, device_spec=spec, num_cycles=2)
    conv = conv18.Model(cfg_w, epoch=1, step=0)
    assert conv.device_backend is not None and conv.device_backend.seed == 3002
    hw = conv.converter_hardware_settings
    assert abs(hw.hardware_input_vmax - 128 * 0.2) < 1e-9 and hw.hardware_output_current_scaling != 8020.0
    print(f"(4) derived DAC/ADC: vmax {hw.hardware_input_vmax} V, scaling {hw.hardware_output_current_scaling:.3g}")
    _run_ctx()
    audio = torch.randn(2, 16000, 1)
    conv.train()  # one training-mode pass initialises the quantizer observers (trained models carry them)
    with torch.no_grad():
        conv(audio, torch.tensor([16000, 12000]))
    conv.eval()
    with torch.no_grad():
        conv.prep_quant()
    sd = conv.state_dict()
    pulse_keys = [k for k in sd if k.endswith("I_pulse")]
    assert pulse_keys, "no pulse-count arrays in the converted model"
    assert not any(k.endswith(".r") for k in sd), "Synaptogen cell states found in an empirical conversion"
    print(f"(2) converted with {conv.device_spec.describe()}: {len(pulse_keys)} pulse-count arrays")
    rec = rec18.Model(cfg_w, epoch=1, step=0)
    missing, unexpected = rec.load_state_dict(sd, strict=False)
    assert not missing, missing[:10]
    assert not unexpected, unexpected[:10]
    rec.prep_quant()
    rec.eval()
    with torch.no_grad():
        log_probs, lens = rec(audio, torch.tensor([16000, 12000]))
    assert torch.isfinite(log_probs[0]).all()
    print(f"(2) strict load + forward OK: {tuple(log_probs[0].shape)}, lens {lens.tolist()}")
    # without readout noise the converted model and the loaded recognition model must agree exactly
    import synaptogen_ml
    synaptogen_ml.set_readout_noise_model("off")
    with torch.no_grad():
        ref, _ = conv(audio, torch.tensor([16000, 12000]))
        out, _ = rec(audio, torch.tensor([16000, 12000]))
    diff = (ref[0] - out[0]).abs().max().item()
    assert diff < 1e-5, diff
    print(f"    noise off: converted vs loaded model max |diff| {diff:.3g}; with noise: "
          f"{(ref[0] - log_probs[0]).abs().max().item():.3g}")
    synaptogen_ml.set_readout_noise_model("legacy")

    # (3) no_outq shim
    shim = shim18.Model(cfg_w, epoch=1, step=0)
    assert all(isinstance(m, torch.nn.Identity) for n, m in shim.named_modules() if n.split(".")[-1].endswith("_out_quant"))
    missing, unexpected = shim.load_state_dict(sd, strict=False)
    assert not missing and all("_out_quant" in k for k in unexpected), (missing[:5], unexpected[:5])
    print(f"(3) no_outq shim: {len(unexpected)} out-quant keys dropped, nothing missing")
    print("OK")


if __name__ == "__main__":
    main()

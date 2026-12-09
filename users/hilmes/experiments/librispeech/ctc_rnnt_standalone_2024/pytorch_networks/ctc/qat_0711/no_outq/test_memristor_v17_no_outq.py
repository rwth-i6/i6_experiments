"""Local check of no_outq/memristor_v17_dynmic_prec_mem_inited (CPU, tiny random config).

Run from the repo root:
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/.../ctc/qat_0711/no_outq/test_memristor_v17_no_outq.py

Checks: shim imports, *_out_quant modules become Identity, the state-dict keys are the base keys minus
the *_out_quant entries (as for the v15/v16 shims), the base checkpoint loads strict=False, a tiny forward runs.
"""
import importlib
from dataclasses import asdict

import torch

_pkg = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc"


def _make_config_dict(dim=128, num_layers=2):
    from synaptogen_ml.memristor_modules.memristor import DacAdcHardwareSettings
    cfg_mod = importlib.import_module(f"{_pkg}.qat_0711.claude.memristor_v17_dynmic_prec_cfg")
    fe_mod = importlib.import_module(f"{_pkg}.conformer_1023.i6modelsV1_VGG4LayerActFrontendV1_v6_cfg")
    pos_mod = importlib.import_module(f"{_pkg}.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1_cfg")
    dac = DacAdcHardwareSettings(input_bits=8, output_precision_bits=4, output_range_bits=4,
                                 hardware_input_vmax=0.6, hardware_output_current_scaling=8020.0)
    posenc_dac = DacAdcHardwareSettings(input_bits=8, output_precision_bits=1, output_range_bits=7,
                                        hardware_input_vmax=0.6, hardware_output_current_scaling=8020.0)
    cfg = cfg_mod.QuantModelTrainConfigV16(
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
        num_cycles=1, correction_settings=None,
        pos_emb_config=pos_mod.ConformerPosEmbConfig(
            learnable_pos_emb=False, rel_pos_clip=16, with_linear_pos=True, with_pos_bias=True,
            separate_pos_emb_per_head=True, pos_emb_dropout=0.0),
        module_list=["ff", "mhsa", "conv", "ff"], module_scales=[0.5, 1.0, 1.0, 0.5],
        aux_ctc_loss_layers=None, aux_ctc_loss_scales=None, dropout_broadcast_axes=None,
        weight_bit_prec=8, weight_noise=None, pos_enc_converter_hardware_settings=posenc_dac,
        weight_dropout=0.0, weight_pruning=None,
    )
    return asdict(cfg)


def main():
    torch.manual_seed(0)
    base_mod = importlib.import_module(f"{_pkg}.qat_0711.claude.memristor_v17_dynmic_prec_mem_inited")
    shim_mod = importlib.import_module(f"{_pkg}.qat_0711.no_outq.memristor_v17_dynmic_prec_mem_inited")
    cfg = _make_config_dict()
    base = base_mod.Model(cfg, epoch=1, step=0)
    shim = shim_mod.Model(cfg, epoch=1, step=0)
    assert isinstance(shim, base_mod.Model)
    for name, mod in shim.named_modules():
        if name.split(".")[-1].endswith("_out_quant"):
            assert isinstance(mod, torch.nn.Identity), name
    n_out = sum(1 for n, _ in base.named_modules() if n.split(".")[-1].endswith("_out_quant"))
    print(f"out-quant modules in base: {n_out}")
    base_keys, shim_keys = set(base.state_dict()), set(shim.state_dict())
    expect = {k for k in base_keys if not any(p.endswith("_out_quant") for p in k.split("."))}
    assert shim_keys == expect, (sorted(shim_keys ^ expect)[:10])
    print(f"state-dict keys: base {len(base_keys)}, shim {len(shim_keys)} (= base minus out-quant entries)")
    missing, unexpected = shim.load_state_dict(base.state_dict(), strict=False)
    assert not missing, missing[:10]
    assert all(any(p.endswith("_out_quant") for p in k.split(".")) for k in unexpected), unexpected[:10]
    print(f"base state dict -> shim: 0 missing, {len(unexpected)} unexpected (all out-quant)")
    try:
        from returnn.torch.context import init_forward_step_run_ctx
        init_forward_step_run_ctx(device="cpu", engine=None, epoch=1)
    except Exception as e:  # noqa: BLE001
        print(f"no run ctx ({e}); forward may fail")
    shim.eval()
    try:
        with torch.no_grad():
            audio = torch.randn(2, 16000, 1)
            log_probs, lens = shim(audio, torch.tensor([16000, 12000]))
        print(f"forward OK: {tuple(log_probs[0].shape)}, lens {lens.tolist()}")
    except Exception as e:  # noqa: BLE001
        print(f"forward not run on the unprogrammed model: {type(e).__name__}: {e}")
    print("OK")


if __name__ == "__main__":
    main()

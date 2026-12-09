"""Local check of claude/memristor_v15_adc (CPU, tiny random config, no cluster).

Run from the repo root:
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/.../ctc/qat_0711/claude/test_memristor_v15_adc.py [--time]

Checks: (1) linear_adc_error / conv1d_adc_error equal a slow reference written after the device forward
(TiledMemristorLinear / MemristorConv1d with ideal cells); (2) the hook leaves the gradients of the plain layer
untouched and is off in eval mode; (3) the wrapped Model has the v15 state-dict keys, 10 hooks per block, and a
train step runs; (4) --time: forward + backward of one 512 -> 2048 layer with and without the hook.
"""
import importlib
import sys
import time
from dataclasses import asdict

import torch
import torch.nn.functional as F

_pkg = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc"


def _fake_adc(s, prec, ran):
    adc_max = 2 ** (prec + ran - 1)
    return torch.fake_quantize_per_tensor_affine(s, 1 / 2**prec, 0, -adc_max, adc_max)


def _ref_linear_error(xd, w_int, wp, prec, ran, tile=128):
    """device sum (ideal cells) minus exact sum, tile by tile as TiledMemristorLinear.forward"""
    out_f, in_f = w_int.shape
    sign, mag = torch.sign(w_int), torch.abs(w_int).to(torch.int64)
    device = torch.zeros(xd.shape[:-1] + (out_f,))
    for bit in reversed(range(wp - 1)):
        plane = (mag // 2**bit) * sign
        mag = mag % 2**bit
        for start in range(0, in_f, tile):
            s = xd[..., start:start + tile] @ plane[:, start:start + tile].T
            device += _fake_adc(s, prec, ran) * 2**bit
    return device - xd @ w_int.T


def _ref_conv_error(xd, w_int, wp, prec, ran, padding):
    """depthwise only, as MemristorConv1d.forward: xd [B, F, T], w_int [F, 1, K]"""
    kernel = w_int.shape[-1]
    windows = F.pad(xd, (padding, padding)).unfold(-1, kernel, 1)  # [B, F, T, K]
    sign, mag = torch.sign(w_int[:, 0]), torch.abs(w_int[:, 0]).to(torch.int64)
    device = torch.zeros(windows.shape[:-1])
    for bit in reversed(range(wp - 1)):
        plane = (mag // 2**bit) * sign
        mag = mag % 2**bit
        device += _fake_adc(torch.einsum("bftk,fk->bft", windows, plane), prec, ran) * 2**bit
    return device - torch.einsum("bftk,fk->bft", windows, w_int[:, 0])


def _make_config_dict(dim=128, num_layers=1, weight_bit=4):
    from synaptogen_ml.memristor_modules.memristor import DacAdcHardwareSettings
    cfg_mod = importlib.import_module(f"{_pkg}.qat_0711.memristor_v15_cfg")
    fe_mod = importlib.import_module(f"{_pkg}.conformer_1023.i6modelsV1_VGG4LayerActFrontendV1_v6_cfg")
    pos_mod = importlib.import_module(f"{_pkg}.conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1_cfg")
    dac = DacAdcHardwareSettings(input_bits=0, output_precision_bits=0, output_range_bits=0,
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
        num_cycles=0, correction_settings=None,
        pos_emb_config=pos_mod.ConformerPosEmbConfig(
            learnable_pos_emb=False, rel_pos_clip=16, with_linear_pos=True, with_pos_bias=True,
            separate_pos_emb_per_head=True, pos_emb_dropout=0.0),
        module_list=["ff", "mhsa", "conv", "ff"], module_scales=[0.5, 1.0, 1.0, 0.5],
        aux_ctc_loss_layers=None, aux_ctc_loss_scales=None, dropout_broadcast_axes=None,
        weight_bit_prec=weight_bit, weight_noise=None, pos_enc_converter_hardware_settings=dac,
        weight_dropout=0.0, weight_pruning=None,
    )
    return asdict(cfg_mod.QuantModelTrainConfigV15(**kwargs))


def _layer_with_hook(adc, in_f, out_f, weight_bit, top_planes=None):
    mods = importlib.import_module(f"{_pkg}.qat_0711.memristor_v15_modules")
    act = mods.ActivationQuantizer(8, torch.qint8, "per_tensor_symmetric", channel_axis=None, moving_avrg=None)
    lin = mods.LinearQuant(in_f, out_f, weight_bit, torch.qint8, "per_tensor_symmetric", bias=True)
    handle = lin.register_forward_hook(adc._make_hook(act, adc.AdcTrainConfig(top_planes=top_planes), 4, 4))
    return act, lin, handle


def _time_layer(adc, weight_bit, top_planes, with_hook, frames=4000, repeats=3):
    act, lin, handle = _layer_with_hook(adc, 512, 2048, weight_bit, top_planes)
    if not with_hook:
        handle.remove()
    x = torch.randn(frames, 512)
    best = float("inf")
    for _ in range(repeats + 1):
        start = time.perf_counter()
        lin(act(x)).sum().backward()
        best = min(best, time.perf_counter() - start)
    return best


def main():
    torch.manual_seed(0)
    adc = importlib.import_module(f"{_pkg}.qat_0711.claude.memristor_v15_adc")
    base = importlib.import_module(f"{_pkg}.qat_0711.memristor_v15")

    # (1) error functions vs the device-shaped reference, incl. clipping (scaled inputs) and padding (in = 200)
    for wp, in_f, scale in [(8, 256, 1.0), (4, 200, 1.0), (8, 128, 6.0)]:
        xd = adc._dac(torch.randn(3, 7, in_f) * 0.3 * scale, 8)
        w_int = torch.randint(-(2 ** (wp - 1)) + 1, 2 ** (wp - 1), (40, in_f)).float()
        got = adc.linear_adc_error(xd, w_int, wp, 4, 4)
        ref = _ref_linear_error(xd, w_int, wp, 4, 4)
        assert torch.allclose(got, ref, atol=1e-3), (wp, in_f, (got - ref).abs().max())
        assert got.abs().max() > 0
        top = adc.linear_adc_error(xd, w_int, wp, 4, 4, top_planes=3)
        print(f"linear w{wp} in {in_f} scale {scale}: ok, error rms {got.pow(2).mean().sqrt():.3f}, "
              f"top-3 planes carry {1 - (got - top).pow(2).mean() / got.pow(2).mean():.3f} of it")
    for wp in [8, 4]:
        xd = adc._dac(torch.randn(2, 16, 50) * 0.3, 8)
        w_int = torch.randint(-(2 ** (wp - 1)) + 1, 2 ** (wp - 1), (16, 1, 31)).float()
        got = adc.conv1d_adc_error(xd, w_int, wp, 4, 4, 1, 15, 1, 16)
        ref = _ref_conv_error(xd, w_int, wp, 4, 4, 15)
        assert torch.allclose(got, ref, atol=1e-3), (wp, (got - ref).abs().max())
        print(f"conv w{wp}: ok")

    # (2) straight-through: same gradients as the plain layer, hook off in eval mode
    act, lin, handle = _layer_with_hook(adc, 256, 64, 8)
    x = torch.randn(5, 256)
    probe = torch.randn(5, 64)
    out_hook = lin(act(x))
    (out_hook * probe).sum().backward()
    grad_hook = lin.weight.grad.clone()
    lin.weight.grad = None
    handle.remove()
    out_plain = lin(act(x))
    (out_plain * probe).sum().backward()
    assert torch.allclose(grad_hook, lin.weight.grad), "hook changed the gradient"
    assert not torch.allclose(out_hook, out_plain), "hook had no effect in training"
    rel = ((out_hook - out_plain).pow(2).mean() / out_plain.pow(2).mean()).sqrt()
    print(f"layer hook: gradients identical, relative output change {rel:.4f}")
    act, lin, handle = _layer_with_hook(adc, 256, 64, 8)
    lin(act(x))  # sets the observers
    lin.eval(), act.eval()
    handle.remove()
    out_eval_plain = lin(act(x))
    lin.register_forward_hook(adc._make_hook(act, adc.AdcTrainConfig(), 4, 4))
    assert torch.equal(lin(act(x)), out_eval_plain), "hook active in eval mode"

    # (3) wrapped Model: v15 state dict, hooks on all crossbar layers, train step runs
    from returnn.torch.context import init_train_step_run_ctx
    init_train_step_run_ctx(device="cpu", engine=None, epoch=1)
    cfg = _make_config_dict()
    plain = base.Model(model_config_dict=cfg, epoch=1, step=0)
    model = adc.Model(model_config_dict=cfg, adc_train_config={"top_planes": None}, epoch=1, step=0)
    assert list(plain.state_dict().keys()) == list(model.state_dict().keys())
    num_hooks = sum(len(m._forward_hooks) for m in model.modules())
    assert num_hooks == 10, num_hooks
    model.load_state_dict(plain.state_dict(), strict=True)
    model.train()
    audio = torch.randn(2, 16000, 1)
    log_probs, lens = model(raw_audio=audio, raw_audio_len=torch.tensor([16000, 12000]))
    log_probs[0].sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print(f"model: state dict = v15, {num_hooks} hooks, train step ok, output {tuple(log_probs[0].shape)}")

    if "--time" in sys.argv:
        torch.set_num_threads(4)
        for weight_bit in [8, 4]:
            plain_t = _time_layer(adc, weight_bit, None, with_hook=False)
            for top_planes in [None, 3]:
                hook_t = _time_layer(adc, weight_bit, top_planes, with_hook=True)
                print(f"time w{weight_bit} top_planes {top_planes}: plain {plain_t * 1e3:.0f} ms, "
                      f"with ADC {hook_t * 1e3:.0f} ms, factor {hook_t / plain_t:.2f} (CPU float32, one layer)")
    print("all checks passed")


if __name__ == "__main__":
    main()

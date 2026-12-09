"""CPU check of claude/skip_empty_readout.py and the *_skip_* recognition shims (tiny random config).

Run from the repo root (optionally with a pinned SynaptogenML clone first on the path to test the fast path):
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn OMP_NUM_THREADS=4 python3 \
      recipe/.../ctc/qat_0711/claude/test_skip_empty_readout.py

(A) one TiledMemristorLinear: nothing empty -> cell states and output bit-identical to the stock module for
    all granularities; pruned tile / empty top slices -> exact mark counts, output equals a manual reference.
(B) tiny v16 model with tile pruning: the *_skip_* conversion marks exactly the masked tiles, its state dict
    loads with no missing / unexpected key into the recognition shims (and the plain module), forward runs;
    an unmarked conversion through the shim == base model bit by bit.
"""
import importlib
from dataclasses import asdict

import numpy as np
import torch

_pkg = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc"
skip = importlib.import_module(f"{_pkg}.qat_0711.claude.skip_empty_readout")


def _seed_cells(seed=0):
    """The cell model draws from a module-level numpy Generator; reset it for reproducible programming."""
    import synaptogen_ml.synaptogen as syn

    np.random.seed(seed)
    if hasattr(syn, "rng"):
        syn.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state


class _WQ:
    scale = torch.tensor(1.0)

    def __call__(self, t):
        return t


class _Shim:
    pass


def _program(levels, gran=None, bits=8):
    from synaptogen_ml.memristor_modules.linear import TiledMemristorLinear
    from synaptogen_ml.memristor_modules.memristor import DacAdcHardwareSettings

    hs = DacAdcHardwareSettings(8, 4, 4, 0.6, 8020.0)
    mem = TiledMemristorLinear(levels.shape[1], levels.shape[0], bits, hs, 128, 128, bias=False)
    lq, aq = _Shim(), _Shim()
    lq.weight, lq.bias, lq.weight_quantizer = levels.float(), None, _WQ()
    aq.scale, aq.quant_max = torch.tensor(0.01), 127
    _seed_cells()
    if gran is None:
        mem.init_from_linear_quant(aq, lq, num_cycles_init=1, correction_settings=None)
    else:
        with skip.mark_empty_arrays(gran):
            mem.init_from_linear_quant(aq, lq, num_cycles_init=1, correction_settings=None)
    return mem


def _manual(mem, x, read, noise_free_arrays):
    """Stock loop with a per-array read flag (noise must be off for a deterministic reference)."""
    inp = mem.converter.dac(x * mem.input_factor)
    out = torch.zeros(x.shape[0], mem.out_features)
    nb = mem.weight_precision - 1
    for i in range(nb):
        for j in range(mem.input_tiling):
            for k in range(mem.output_tiling):
                idx = mem.get_memristor_index(i, j, k)
                if not read[idx]:
                    continue
                cur = noise_free_arrays[idx](inp[:, j * 128 : (j + 1) * 128])
                out[:, k * 128 : (k + 1) * 128] += mem.converter.adc(cur) * 2 ** (nb - 1 - i)
    return out * mem.output_factor


def test_module(fast: bool):
    import synaptogen_ml
    from synaptogen_ml.memristor_modules.memristor import MemristorArray

    if fast:
        synaptogen_ml.set_fast_inference(True)
        synaptogen_ml.set_fast_compile(False)
    tag = "fast path" if fast else "legacy path"
    torch.manual_seed(0)
    x = torch.randn(6, 256) * 0.5
    # (A1) dense: every bit-slice array and bit line holds a programmed cell
    dense = torch.randint(-127, 128, (256, 256))
    plain_mem = _program(dense)
    torch.manual_seed(5)
    with torch.no_grad():
        ref = plain_mem(x)
    for gran in skip.GRANULARITIES:
        mem = _program(dense, gran)
        assert all(torch.equal(a, b) for a, b in zip(plain_mem.state_dict().values(), mem.state_dict().values()))
        states = skip.install_skip_empty(mem)
        torch.manual_seed(5)
        with torch.no_grad():
            out = mem(x)
        st = skip.skip_summary(states)
        assert st["arrays_read"] == st["arrays"] == 28 and st["bitlines_masked"] == 0, st
        assert torch.equal(ref, out), (gran, (ref - out).abs().max())
    print(f"(A1) {tag}: nothing empty -> bit-identical for {skip.GRANULARITIES}")

    # (A2) tile (out 0, in 1) pruned, tile (out 1, in 0) uses levels < 32 (two top slices empty), one row of it zero
    lv = dense.clone()
    lv[:128, 128:] = 0
    lv[128:, :128] = torch.randint(-31, 32, (128, 128))
    lv[128, :128] = 0
    expect = {"tile": 28 - 7, "array": 28 - 7 - 2, "bitline": 28 - 7 - 2}
    # no readout noise for the reference: cell states only
    orig_noise = MemristorArray.compute_noise
    for gran in skip.GRANULARITIES:
        mem = _program(lv, gran)
        plain = [pair.forward for pair in mem.memristors]
        states = skip.install_skip_empty(mem)
        st = skip.skip_summary(states)
        assert st["arrays_read"] == expect[gran], (gran, st)
        assert st["bitlines_masked"] == (5 if gran == "bitline" else 0), (gran, st)  # the zero row, 5 read slices
        if fast:
            continue  # the fast path draws noise inside the fused forward; counts checked above
        MemristorArray.compute_noise = lambda self, raw, inp: torch.zeros_like(raw)
        try:
            with torch.no_grad():
                out = mem(x)
                ref = _manual(mem, x, states[0].array_read, plain)
                full = _manual(mem, x, [True] * 28, plain)
        finally:
            MemristorArray.compute_noise = orig_noise
        # marked cells sit at r = 1 in both arrays: without noise their differential current is exactly zero
        assert torch.allclose(out, ref, atol=1e-6), (gran, (out - ref).abs().max())
        if gran != "tile":
            assert torch.allclose(out, full, atol=1e-6)
        print(f"(A2) {tag} {gran:8s}: read {st['arrays_read']}/28 arrays, {st['bitlines_masked']} bit lines masked, "
              f"output == manual reference (noise off)")
    if fast:
        print(f"(A2) {tag}: skip counts as expected")
        with torch.no_grad():
            assert torch.isfinite(mem(x)).all()
        synaptogen_ml.set_fast_inference(False)


def _make_config_dict(pruning, dim=128, num_layers=2):
    from synaptogen_ml.memristor_modules.memristor import DacAdcHardwareSettings

    cfg_mod = importlib.import_module(f"{_pkg}.qat_0711.memristor_v16_cfg")
    fe_mod = importlib.import_module(f"{_pkg}.conformer_1023.i6modelsV1_VGG4LayerActFrontendV1_v6_cfg")
    dac = DacAdcHardwareSettings(8, 4, 4, 0.6, 8020.0)
    posenc_dac = DacAdcHardwareSettings(8, 1, 7, 0.6, 8020.0)
    cfg = cfg_mod.QuantModelTrainConfigV16(
        feature_extraction_config=fe_mod.LogMelFeatureExtractionV1Config(
            sample_rate=16000, win_size=0.025, hop_size=0.01, f_min=60, f_max=7600, min_amp=1e-10,
            num_filters=80, center=False),
        frontend_config=cfg_mod.VGG4LayerActFrontendV1Config_mod(
            in_features=80, conv1_channels=32, conv2_channels=64, conv3_channels=64, conv4_channels=32,
            conv_kernel_size=(3, 3), conv_padding=None, pool1_kernel_size=(2, 1), pool1_stride=(2, 1),
            pool1_padding=None, pool2_kernel_size=(2, 1), pool2_stride=(2, 1), pool2_padding=None,
            activation_str="ReLU", out_features=dim, activation=None),
        specaug_config=cfg_mod.SpecaugConfig(repeat_per_n_frames=25, max_dim_time=20, max_dim_feat=16,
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
        pos_emb_config=cfg_mod.ConformerPosEmbConfig(
            learnable_pos_emb=False, rel_pos_clip=16, with_linear_pos=True, with_pos_bias=True,
            separate_pos_emb_per_head=True, pos_emb_dropout=0.0),
        module_list=["ff", "mhsa", "conv", "ff"], module_scales=[0.5, 1.0, 1.0, 0.5],
        aux_ctc_loss_layers=None, aux_ctc_loss_scales=None, dropout_broadcast_axes=None,
        weight_bit_prec=8, weight_noise=None, pos_enc_converter_hardware_settings=posenc_dac,
        weight_dropout=0.0, weight_pruning=pruning,
    )
    return asdict(cfg)


def _convert(cfg, audio, lens, conv_mod=None):
    conv_mod = conv_mod or importlib.import_module(f"{_pkg}.qat_0711.memristor_v16")
    torch.manual_seed(0)
    _seed_cells()
    conv = conv_mod.Model(cfg, epoch=1, step=0)
    conv.train()  # one training-mode pass initialises the observers
    with torch.no_grad():
        conv(audio, lens)
    conv.eval()
    with torch.no_grad():
        conv.prep_quant()
    return conv.state_dict(), getattr(conv, "skip_empty_counts", None)


def test_model():
    from returnn.torch.context import init_forward_step_run_ctx

    cfg_mod = importlib.import_module(f"{_pkg}.qat_0711.memristor_v16_cfg")
    base_mod = importlib.import_module(f"{_pkg}.qat_0711.memristor_v16_mem_inited")
    shims = {
        name: importlib.import_module(f"{_pkg}.qat_0711.claude.{name}_mem_inited")
        for name in ("memristor_v16_skip_tiles", "memristor_v16_skip_arrays", "memristor_v16_skip_bitlines",
                     "memristor_v16_skip_arrays_no_outq")
    }
    conv_mods = {g: importlib.import_module(f"{_pkg}.qat_0711.claude.memristor_v16_skip_{g}")
                 for g in ("tiles", "arrays", "bitlines")}
    init_forward_step_run_ctx(device="cpu", engine=None, epoch=1)
    audio, lens = torch.randn(2, 16000, 1), torch.tensor([16000, 12000])

    pruning = cfg_mod.TilePruningConfig(start_epoch=1, tile_fraction=0.4, prune_before_quant=True)
    cfg = _make_config_dict(pruning)
    sd_plain, _ = _convert(cfg, audio, lens)
    base = base_mod.Model(cfg, epoch=1, step=0)
    base_keys = {k: tuple(v.shape) for k, v in base.state_dict().items()}
    read = {}
    for gran, conv_mod in conv_mods.items():
        sd, counts = _convert(cfg, audio, lens, conv_mod)
        assert list(sd) == list(sd_plain)
        # same seeds: every cell that is not marked is identical to the plain conversion
        changed = [k for k in sd if not torch.equal(sd[k], sd_plain[k])]
        assert changed and all(k.endswith(".r") for k in changed), changed[:5]
        assert all(bool(((sd[k] == sd_plain[k]) | (sd[k] == skip.UNPROGRAMMED_R)).all()) for k in changed)
        missing, unexpected = base.load_state_dict(sd, strict=False)
        assert not missing and not unexpected  # the plain recognition module still loads a marked conversion
        for name, mod in shims.items():
            if gran.rstrip("s") not in name and not (gran == "arrays" and "no_outq" in name):
                continue
            rec = mod.Model(cfg, epoch=1, step=0)
            assert isinstance(rec, base_mod.Model)
            keys = {k: tuple(v.shape) for k, v in rec.state_dict().items()}
            if "no_outq" in name:
                assert set(keys) == {k for k in base_keys if "_out_quant" not in k}
            else:
                assert keys == base_keys, sorted(set(keys) ^ set(base_keys))[:10]
            missing, unexpected = rec.load_state_dict(sd, strict=False)
            assert not missing, missing[:10]
            assert all("_out_quant" in k for k in unexpected) and (("no_outq" in name) or not unexpected), unexpected[:10]
            rec.prep_quant()
            rec.eval()
            with torch.no_grad():
                log_probs, _ = rec(audio, lens)
            assert torch.isfinite(log_probs[0]).all()
            st = skip.skip_summary(rec.skip_empty_states)
            assert st["arrays"] == counts["arrays"] and st["arrays"] - st["arrays_read"] == counts["arrays_marked"], (st, counts)
            assert st["bitlines_masked"] >= counts["bitlines_marked"], (st, counts)
            read[gran] = st["arrays_read"]
            print(f"(B1) {name}: conversion marks {counts}, state dict loads (0 missing, {len(unexpected)} unexpected), "
                  f"forward OK, reads {st['arrays_read']}/{st['arrays']} arrays, {st['bitlines_masked']} bit lines masked")
    # tile granularity = whole tiles only (7 slices each); finer granularities never read more arrays
    assert (counts["arrays"] - read["tiles"]) % 7 == 0 and read["tiles"] >= read["arrays"] == read["bitlines"], read

    # (B2) plain (unmarked) conversion through the shim must reproduce the base model bit by bit
    base.load_state_dict(sd_plain, strict=True)
    base.prep_quant()
    base.eval()
    rec = shims["memristor_v16_skip_tiles"].Model(cfg, epoch=1, step=0)
    rec.load_state_dict(sd_plain, strict=True)
    rec.prep_quant()
    rec.eval()
    torch.manual_seed(7)
    with torch.no_grad():
        ref, _ = base(audio, lens)
    torch.manual_seed(7)
    with torch.no_grad():
        out, _ = rec(audio, lens)
    st = skip.skip_summary(rec.skip_empty_states)
    assert st["arrays_read"] == st["arrays"] and torch.equal(ref[0], out[0]), (st, (ref[0] - out[0]).abs().max())
    print("(B2) unmarked conversion through the shim == base model, bit-identical (same seed)")


if __name__ == "__main__":
    import synaptogen_ml

    test_module(fast=False)
    if hasattr(synaptogen_ml, "set_fast_inference"):
        test_module(fast=True)
    else:
        print("(A) fast path not available in this SynaptogenML copy (use a pinned clone on PYTHONPATH)")
    test_model()
    print("OK")

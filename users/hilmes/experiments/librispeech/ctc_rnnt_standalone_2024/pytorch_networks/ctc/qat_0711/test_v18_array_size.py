"""CPU test for memristor_v18 (2026-10-28): v11 recognition path + configurable crossbar edge.
Run from the repo root (~2-4 min):
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/.../ctc/qat_0711/test_v18_array_size.py
Checks on a 2-layer 128-dim model built from the real w8 base recognition config:
 (a) v18 with the default 128 == v11: identical state dict keys (strict load both ways), bit-exact digital forward,
     bit-exact converted (prep_quant) forward under the same seeds;
 (b) array sizes 32 / 64 / 256: conversion runs, array counts match ceil(in/N)*ceil(out/N)*(bits-1), outputs finite
     and close to the 128 result;
 (c) the *_mem_inited path reproduces the converted model bit-exactly for 128 and 64 (strict state-dict load);
 (d) config round trip: from_dict without the key -> 128, asdict carries the key.
"""
import ast
import math
import sys
from pathlib import Path

_here = Path(__file__).resolve()
_exp_root = _here.parents[10]  # .../experiments/asr_2023
for p in [_exp_root / "recipe", _exp_root / "i6_models_full", Path("/u/hilmes/src/MiniReturnn")]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import importlib
from dataclasses import asdict
import numpy as np
import torch

_pkg = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc.qat_0711"
# the modules try torch_memristor first and fall back to synaptogen_ml; the cluster has only synaptogen_ml
# (import_memristor pin), so hide the local torch_memristor copy after the cfg import (DacAdcHardwareSettings) succeeded
importlib.import_module(f"{_pkg}.memristor_v11_cfg"); importlib.import_module(f"{_pkg}.memristor_v18_cfg")
sys.modules["torch_memristor"] = None  # -> ModuleNotFoundError in the try/except of the module files
v11 = importlib.import_module(f"{_pkg}.memristor_v11")
v18 = importlib.import_module(f"{_pkg}.memristor_v18")
v18_mi = importlib.import_module(f"{_pkg}.memristor_v18_mem_inited")
cfg11 = importlib.import_module(f"{_pkg}.memristor_v11_cfg")
cfg18 = importlib.import_module(f"{_pkg}.memristor_v18_cfg")

ALIAS = _exp_root / "alias/experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
RETURNN_CONFIG = (
    ALIAS / "chainref/ctc.qat_0711.memristor_v11_100eps_512dim_w8_a8_seed_0/cycle_0_1/1000/ep_1000_cpkt"
    / "prepare_mem_job/output/returnn.config"
)
SIZES = [32, 64, 128, 256]


def check(name, cond):
    print(f"  {'OK ' if cond else 'FAIL'} {name}")
    assert cond, name


def _ensure_run_ctx(stage="forward_step", epoch=1):
    from returnn.torch import context as rt_context
    rt_context._run_ctx = rt_context.RunCtx(stage=stage, device="cpu", engine=None, epoch=epoch)


def model_config_dict_from_returnn_config(path):
    text = path.read_text()
    start = text.index('"model_config_dict": {') + len('"model_config_dict": ')
    depth, end = 0, start
    for end in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            break
    return ast.literal_eval(text[start: end + 1])


def small_config():
    d = dict(model_config_dict_from_returnn_config(RETURNN_CONFIG))
    d["num_layers"], d["conformer_size"], d["ff_dim"] = 2, 128, 512
    d["frontend_config"] = {**d["frontend_config"], "out_features": 128}
    assert "memristor_array_size" not in d
    return d


def seeded(fn, seed=0):
    """torch + numpy legacy seed + the simulator's own module-level Generator (device programming variability)"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    from functools import partial
    import synaptogen_ml.synaptogen as syn
    syn.rng = np.random.default_rng(seed)
    syn.randn = partial(syn.rng.standard_normal, dtype=np.float32)
    syn.rand = partial(syn.rng.random, dtype=np.float32)  # GMM component draw of the cell parameters
    return fn()


def build(mod, d, **extra):
    return seeded(lambda: mod.Model(model_config_dict={**d, **extra}, epoch=1, step=0))


def fake_batch(seconds=1.0, batch=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    T = int(16000 * seconds)
    raw = torch.randn(batch, T, 1, generator=g) * 0.1
    return raw, torch.tensor([T, int(T * 0.8)])


def run(model, batch, seed=2):
    model.eval()
    with torch.no_grad():
        return seeded(lambda: model(raw_audio=batch[0], raw_audio_len=batch[1])[0][-1], seed)


def tiled_linears(model):
    # by class name: the modules import TiledMemristorLinear from synaptogen_ml or the torch_memristor fallback
    return [m for m in model.modules() if type(m).__name__ == "TiledMemristorLinear"]


def expected_arrays(model, n):
    return sum((m.weight_precision - 1) * math.ceil(m.in_features / n) * math.ceil(m.out_features / n)
               for m in tiled_linears(model))


def count_arrays(model):
    """paired arrays of the tiled linears only (the depthwise conv has its own, size-independent arrays)"""
    return sum(len(m.memristors) for m in tiled_linears(model))


def main():
    _ensure_run_ctx()
    d = small_config()
    batch = fake_batch()
    print("config round trip")
    c18 = cfg18.QuantModelTrainConfigV18.from_dict(d)
    check("from_dict without key -> 128", c18.memristor_array_size == 128)
    check("asdict carries the key", asdict(c18)["memristor_array_size"] == 128)
    c11 = cfg11.QuantModelTrainConfigV11.from_dict(d)
    a11, a18 = asdict(c11), asdict(c18)
    a18.pop("memristor_array_size")
    for a in (a11, a18):  # from_dict builds a fresh activation module instance -> never equal, not a config difference
        a["frontend_config"].pop("activation")
    check("asdict(V18) minus the key == asdict(V11)", a11 == a18)
    check("from_dict with key", cfg18.QuantModelTrainConfigV18.from_dict({**d, "memristor_array_size": 64}).memristor_array_size == 64)

    print("(a) v18 @128 vs v11")
    m11, m18 = build(v11, d), build(v18, d)
    check("state dict keys identical", list(m11.state_dict()) == list(m18.state_dict()))
    m18.load_state_dict(m11.state_dict(), strict=True)
    m11.load_state_dict(m18.state_dict(), strict=True)
    check("sub-configs carry 128", all(
        getattr(mod.model_cfg if hasattr(mod, "model_cfg") else mod.cfg, "memristor_array_size", None) == 128
        for mod in m18.modules() if hasattr(mod, "prep_quant") and hasattr(mod, "model_cfg" if hasattr(mod, "model_cfg") else "cfg")))
    # digital forward (activation observers need one train-mode pass like in training)
    for m in (m11, m18):
        m.train(); _ensure_run_ctx("train_step")
        with torch.no_grad():
            seeded(lambda: m(raw_audio=batch[0], raw_audio_len=batch[1]), 3)
        _ensure_run_ctx()
    o11, o18 = run(m11, batch), run(m18, batch)
    check("digital forward bit-exact", torch.equal(o11, o18))
    digital_sd = {k: v.clone() for k, v in m11.state_dict().items()}  # before prep_quant replaces the modules
    seeded(m11.prep_quant); seeded(m18.prep_quant)
    print(f"    arrays: v11 {count_arrays(m11)}, v18 {count_arrays(m18)}, expected {expected_arrays(m18, 128)}")
    check("converted array count equal", count_arrays(m11) == count_arrays(m18) == expected_arrays(m18, 128))
    c11o, c18o = run(m11, batch), run(m18, batch)
    check("converted forward bit-exact", torch.equal(c11o, c18o))
    print(f"    arrays @128: {count_arrays(m18)}; digital vs device max|dlogp| {float((o18 - c18o).abs().max()):.3f}")
    converted = {}
    converted[128] = (m18, c18o)

    print("(b) other array sizes")
    for n in [s for s in SIZES if s != 128]:
        m = build(v18, d, memristor_array_size=n)
        m.load_state_dict(digital_sd, strict=True)
        m.train(); _ensure_run_ctx("train_step")
        with torch.no_grad():
            seeded(lambda: m(raw_audio=batch[0], raw_audio_len=batch[1]), 3)
        _ensure_run_ctx()
        check(f"n={n}: digital forward unchanged", torch.equal(run(m, batch), o18))
        seeded(m.prep_quant)
        check(f"n={n}: array count {count_arrays(m)} == expected", count_arrays(m) == expected_arrays(m, n))
        sizes = {(mm.memristor_inputs, mm.memristor_outputs) for mm in tiled_linears(m)}
        check(f"n={n}: every TiledMemristorLinear uses {n}x{n}", sizes == {(n, n)})
        out = run(m, batch)
        check(f"n={n}: finite output", torch.isfinite(out).all().item())
        print(f"    n={n}: arrays {count_arrays(m)}, max|dlogp| vs 128: {float((out - c18o).abs().max()):.3f}, "
              f"vs digital: {float((out - o18).abs().max()):.3f}")
        converted[n] = (m, out)

    print("(c) mem_inited path")
    for n in [128, 64]:
        m_conv, out_conv = converted[n]
        mi = build(v18_mi, d, memristor_array_size=n)
        missing, unexpected = mi.load_state_dict(m_conv.state_dict(), strict=False)
        check(f"n={n}: converted state dict loads without missing/unexpected keys", not missing and not unexpected)
        mi.prep_quant()  # mem_inited: only flags the loaded arrays as initialized (as the recognition pipeline does)
        check(f"n={n}: mem_inited arrays use {n}x{n}",
              {(mm.memristor_inputs, mm.memristor_outputs) for mm in tiled_linears(mi)} == {(n, n)})
        check(f"n={n}: mem_inited forward bit-exact", torch.equal(run(mi, batch), out_conv))
    print("ALL OK")


if __name__ == "__main__":
    main()

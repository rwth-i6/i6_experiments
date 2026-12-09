"""
Smoke test of the SPEED-ONLY INT8 RF model (int8_speed_v1.py); not an equivalence test.
Checks: quantizer set == v17's (names mapped, minus v17's dead in_proj_out_quant), padded + packed train step
(dropout + SpecAugment on) gives finite loss/grads, every observer is updated (finite, min <= max).

  cd /u/hilmes/experiments/asr_2023 && python3 <this file> [--layers 2] [--device cpu]
"""

from __future__ import annotations

import argparse
import copy
import os
import pickle
import sys

_THIS = os.path.abspath(__file__)
_RECIPE = _THIS.split("/recipe/")[0] + "/recipe"
_ROOT = os.path.dirname(_RECIPE)
sys.path[:0] = [os.path.dirname(_THIS)]
import test_equiv_v1 as te  # noqa: E402  (sets sys.path: mainline RETURNN, recipe, i6_models)

import torch  # noqa: E402

PKG = te.PKG
MCD_PKL = os.environ.get("MCD_PKL", "/work/asr4/hilmes/dev/graph_tests/mcd.pkl")


def native_quantizer_names(cfg):
    """v17 quantizer module names (ActivationQuantizer / WeightQuantizer), mapped to the RF naming"""
    import importlib
    import types

    stub = types.ModuleType("returnn.torch.context")
    ctx = types.SimpleNamespace(epoch=20)
    stub.get_run_ctx = lambda: ctx
    sys.modules["returnn.torch.context"] = stub
    v17 = importlib.import_module(f"{PKG}.qat_0711.claude.memristor_v17_dynmic_prec")
    mods = importlib.import_module(f"{PKG}.qat_0711.claude.memristor_v17_dynmic_prec_modules")
    native = v17.Model(model_config_dict=copy.deepcopy(cfg), epoch=20, step=0)
    names = set()
    for n, m in native.named_modules():
        if type(m) in (mods.ActivationQuantizer, mods.WeightQuantizer):
            if n.endswith("in_proj_out_quant"):
                continue  # dead in v17's forward
            n = n.replace(".mhsa.", ".").replace(".qkv_proj.", ".qkv.").replace(".out_proj.", ".proj.")
            names.add(n)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    te.setup_returnn()
    import importlib
    import returnn.frontend as rf
    from returnn.torch.frontend.bridge import rf_module_to_pt_module
    from returnn.torch.data.extern_data import raw_dict_to_extern_data
    from returnn.frontend import _packed_backend as packed

    q8 = importlib.import_module(f"{PKG}.rf_conformer_1007.int8_speed_v1")
    qv = importlib.import_module(f"{PKG}.rf_conformer_1007.quant_v1")
    cfg = pickle.load(open(MCD_PKL, "rb"))
    cfg["weight_bit_prec"] = 8
    cfg["num_layers"] = args.layers
    ok = True

    nat = native_quantizer_names(cfg)
    with rf.set_default_device_ctx(args.device):
        model = q8.Model(copy.deepcopy(cfg))
    pt = rf_module_to_pt_module(model).to(args.device)
    rfq = {n for n, m in model.named_modules() if isinstance(m, qv.FakeQuantPerTensorV1)}
    same = rfq == nat
    ok &= same
    print(f"quantizers: RF {len(rfq)}, v17 {len(nat)} (minus dead in_proj_out_quant) -> {'OK' if same else 'MISMATCH'}")
    if not same:
        print("  only RF:", sorted(rfq - nat)[:10])
        print("  only v17:", sorted(nat - rfq)[:10])
    print(f"params {sum(p.numel() for p in pt.parameters() if p.requires_grad) / 1e6:.2f} M")

    data = te.make_data(small=True)
    for name, popts in (("padded", None), ("packed-g0", {"gap": 0, "align": 640})):
        for m in model.modules():  # fresh observers per variant
            if isinstance(m, qv.MinMaxObserverV1):
                m.min_val.raw_tensor.fill_(float("inf"))
                m.max_val.raw_tensor.fill_(float("-inf"))
        pt.zero_grad(set_to_none=True)
        ed = raw_dict_to_extern_data(te.to_raw_dict(data, popts), extern_data_template=te.make_template(), device=args.device)
        rf.init_train_step_run_ctx(train_flag=True, step=0, epoch=20)
        with rf.set_default_device_ctx(args.device), te._autocast(args.device, args.device == "cuda"):
            q8.train_step(model=model, extern_data=ed)
            total = rf.get_run_ctx().total_loss()
        total.raw_tensor.backward()
        loss = float(total.raw_tensor.detach())
        grads_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in pt.parameters() if p.requires_grad)
        obs = [m for m in model.modules() if isinstance(m, qv.MinMaxObserverV1)]
        obs_ok = all(
            bool(torch.isfinite(o.min_val.raw_tensor)) and bool(o.min_val.raw_tensor <= o.max_val.raw_tensor) for o in obs
        )
        good = bool(torch.isfinite(torch.tensor(loss))) and grads_ok and obs_ok
        ok &= good
        print(
            f"{name}: loss {loss:.4f}, grads finite {grads_ok}, {len(obs)} observers updated {obs_ok},"
            f" attention paths {dict(packed.attention_path_counts)} -> {'OK' if good else 'FAIL'}"
        )
        packed.attention_path_counts.clear()
    print("RESULT", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""
Quantized output layer on the memristor (quant_output study, 2026-12-01). Shared helpers for the thin
memristor_v{10,11,15}_qout{,8}_v1 modules; the original modules stay untouched.

Two bugs of the never-used quantize_output device path in v10/v11/v15 are fixed here:
1. prep_quant built the output TiledMemristorLinear with out_features * 2 (the paired arrays already hold the
   differential pair) and stored it as final_linear = [mem_lin], while the _mem_inited modules expect
   lin_out.* / final_linear.0.1.* / lin_out_out_quant.* (strict missing-key check at load).
2. _mem_inited prep_quant set `initialized` on the Sequential, not on the memristor linear (assert at forward).
OUTPUT_BITS (class attribute of the thin modules) overrides the output-layer weight precision; None = body bits.
Notes: observations/chains/quant_output_state.md
"""
import torch
from torch import nn


def replace_train_output_linear(model: nn.Module, new_linear: nn.Module):
    """training modules: swap the (single) LinearQuant of the output layer, keeping its quantizers"""
    assert len(model.lin_out) == 1, "aux output heads are not supported"
    model.lin_out = [new_linear]
    model.final_linear = nn.ModuleList(
        [nn.Sequential(model.lin_out_in_quant[0], new_linear, model.lin_out_out_quant[0])]
    )


def convert_output_to_memristor(model: nn.Module):
    """training-module prep_quant part for the output layer; layout = the _mem_inited modules' state dict"""
    from synaptogen_ml.memristor_modules.linear import TiledMemristorLinear

    lin, in_quant, out_quant = model.lin_out[-1], model.lin_out_in_quant[-1], model.lin_out_out_quant[-1]
    assert getattr(lin, "pruning_config", None) is None, "output pruning is not supported"
    lin.weight_quantizer.set_scale_and_zp()
    in_quant.set_scale_and_zp()
    mem_lin = TiledMemristorLinear(
        in_features=lin.in_features,
        # out_features=lin.out_features * 2,  # original v10/v11/v15 prep_quant (bug 1)
        out_features=lin.out_features,
        weight_precision=lin.weight_bit_prec,
        converter_hardware_settings=model.converter_hardware_settings,
        memristor_inputs=128,
        memristor_outputs=128,
    )
    mem_lin.init_from_linear_quant(
        activation_quant=in_quant,
        linear_quant=lin,
        num_cycles_init=model.train_config.num_cycles,
        correction_settings=model.train_config.correction_settings,
    )
    model.lin_out_in_quant = nn.Identity()
    model.lin_out = mem_lin
    model.lin_out_out_quant = out_quant
    model.final_linear = nn.ModuleList([nn.Sequential(model.lin_out_in_quant, mem_lin, out_quant)])


def set_mem_output_bits(model: nn.Module, bits: int):
    """_mem_inited modules: rebuild the memristor output linear with another weight precision"""
    from synaptogen_ml.memristor_modules.linear import TiledMemristorLinear

    old = model.lin_out
    model.lin_out = TiledMemristorLinear(
        in_features=old.in_features,
        out_features=old.out_features,
        weight_precision=bits,
        converter_hardware_settings=model.train_config.converter_hardware_settings,
        memristor_inputs=128,
        memristor_outputs=128,
    )
    model.final_linear = nn.ModuleList([nn.Sequential(model.lin_out_in_quant, model.lin_out, model.lin_out_out_quant)])


def mark_output_initialized(model: nn.Module):
    """_mem_inited prep_quant fix (bug 2)"""
    model.lin_out.initialized = True
    assert model.final_linear[0][1] is model.lin_out

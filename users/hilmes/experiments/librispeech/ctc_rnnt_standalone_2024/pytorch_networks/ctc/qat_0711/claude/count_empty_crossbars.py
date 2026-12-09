"""Count empty crossbars of a checkpoint on CPU, without programming cells or running a recognition (2026-11-26).

Builds the conversion model from the training job's returnn.config, loads the checkpoint and runs prep_quant with
TiledMemristorLinear.init_from_linear_quant replaced by a counter (same level expression as skip_empty_readout._mark).
Usage: python3 -m <pkg>.qat_0711.claude.count_empty_crossbars <out.jsonl> tag=<training job dir>[:epoch[:retighten]] ...
"""
import ast
import importlib
import json
import sys

import torch


def model_config_from_returnn_config(path):
    tree = ast.parse(open(path).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "model_config_dict":
                    return ast.literal_eval(v)
    raise ValueError(f"no model_config_dict in {path}")


def count_levels(mem_lin, levels_abs):
    """levels_abs [out, in]; an array = one bit slice of one tile (a pos/neg crossbar pair)."""
    num_bits = mem_lin.weight_precision - 1
    n_in, n_out = mem_lin.memristor_inputs, mem_lin.memristor_outputs
    lv = torch.nn.functional.pad(
        levels_abs.t().long().cpu(),
        (0, mem_lin.output_tiling * n_out - levels_abs.shape[0], 0, mem_lin.input_tiling * n_in - levels_abs.shape[1]),
    )
    c = dict(tiles=0, tiles_empty=0, arrays=0, arrays_in_empty_tiles=0, arrays_empty=0, bitlines=0,
             bitlines_in_empty_arrays=0, bitlines_empty_in_used_arrays=0,
             weights=int(levels_abs.numel()), weights_nonzero=int((levels_abs != 0).sum()))
    for j in range(mem_lin.input_tiling):
        for k in range(mem_lin.output_tiling):
            tile = lv[j * n_in : (j + 1) * n_in, k * n_out : (k + 1) * n_out]
            tile_used = bool(tile.any())
            c["tiles"] += 1
            c["tiles_empty"] += int(not tile_used)
            for bit in range(num_bits):
                used = ((tile >> bit) & 1).any(dim=0)
                c["arrays"] += 1
                c["bitlines"] += n_out
                c["arrays_in_empty_tiles"] += int(not tile_used)
                if not bool(used.any()):
                    c["arrays_empty"] += 1
                    c["bitlines_in_empty_arrays"] += n_out
                else:
                    c["bitlines_empty_in_used_arrays"] += int((~used).sum())
    return c


def count_checkpoint(train_dir, epoch, retighten=False):
    from returnn.torch.context import init_forward_step_run_ctx
    from synaptogen_ml.memristor_modules.linear import TiledMemristorLinear

    pkg = __spec__.name.rsplit(".qat_0711", 1)[0]
    cfg = model_config_from_returnn_config(f"{train_dir}/output/returnn.config")
    cfg.pop("weight_regularizer", None)  # training-only key of the l1_base rows (same state dict)
    model = importlib.import_module(f"{pkg}.qat_0711.memristor_v16").Model(cfg, epoch=epoch, step=0)
    sd = torch.load(f"{train_dir}/output/models/epoch.{epoch:03d}.pt", map_location="cpu", weights_only=False)["model"]
    if retighten:  # weight observers := max |w|, as RetightenWeightObserversJob
        from i6_experiments.users.hilmes.tools.checkpoint_transforms import retighten_weight_observers
        retighten_weight_observers(sd)
    model.load_state_dict(sd, strict=True)
    del sd
    model.eval()
    init_forward_step_run_ctx(device="cpu", engine=None, epoch=epoch)
    total, layers = {}, 0
    original = TiledMemristorLinear.init_from_linear_quant

    def counting_init(self, activation_quant, linear_quant, num_cycles_init, correction_settings):
        nonlocal layers
        quant = linear_quant.weight_quantizer(linear_quant.weight).detach()
        levels_abs = torch.round(torch.absolute(quant / linear_quant.weight_quantizer.scale)).to(torch.int32)
        for key, val in count_levels(self, levels_abs).items():
            total[key] = total.get(key, 0) + val
        layers += 1

    TiledMemristorLinear.init_from_linear_quant = counting_init
    try:
        with torch.no_grad():
            model.prep_quant()
    finally:
        TiledMemristorLinear.init_from_linear_quant = original
    total["layers"] = layers
    # single crossbars (2 per array) that are read under each skip granularity
    total["crossbars"] = 2 * total["arrays"]
    total["crossbars_read_skiptiles"] = 2 * (total["arrays"] - total["arrays_in_empty_tiles"])
    total["crossbars_read_skiparrays"] = 2 * (total["arrays"] - total["arrays_empty"])
    used_bl = total["bitlines"] - total["bitlines_in_empty_arrays"] - total["bitlines_empty_in_used_arrays"]
    total["bitlines_read_skipbitlines"] = 2 * used_bl
    total["bitlines_all"] = 2 * total["bitlines"]
    return total


if __name__ == "__main__":
    torch.set_num_threads(4)
    out_path = sys.argv[1]
    for spec in sys.argv[2:]:
        tag, rest = spec.split("=", 1)
        # train_dir, epoch = (rest.split(":") + ["100"])[:2]
        train_dir, epoch, mode = (rest.split(":") + ["100", ""])[:3]  # mode "retighten": re-tightened observers
        res = {"tag": tag, **count_checkpoint(train_dir, int(epoch), mode == "retighten")}
        with open(out_path, "a") as f:
            f.write(json.dumps(res) + "\n")
        print(json.dumps(res), flush=True)

"""Test for TilePruningConfigV3 (tile ranking criterion l2 / l1 / inw) + claude/input_stats_forward (2026-10-24).

Run from the repo root (CPU, ~1-2 min):
  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 \
      recipe/.../ctc/qat_0711/claude/test_tile_criterion.py

Checks: from_dict keeps old tile dicts on TilePruningConfig / V2 and maps "criterion" dicts to V3 (asdict round
trip); the v10 w8 base loads strictly into the v16 model with a V3 config (= the noft recognition row); every
conformer LinearQuant got its module name as pruning_key; V3 "l2" mask == TilePruningConfig mask on the real
weights; the calibration forward writes one E|x_j| vector per conformer LinearQuant (masked frames); "inw" with
all-ones statistics == "l1", real statistics change the mask, drop count = tile_fraction, key routing via LinearQuant.
"""
import ast
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

_here = Path(__file__).resolve()
_exp_root = _here.parents[11]  # .../experiments/asr_2023
for p in [_exp_root / "recipe", _exp_root / "i6_models_full", Path("/u/hilmes/src/MiniReturnn")]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import importlib
import torch

_pkg = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc.qat_0711"
cfg_mod = importlib.import_module(f"{_pkg}.memristor_v16_cfg")
model_mod = importlib.import_module(f"{_pkg}.memristor_v16")
modules = importlib.import_module(f"{_pkg}.memristor_v16_modules")
fwd = importlib.import_module(f"{_pkg}.claude.input_stats_forward")

ALIAS = _exp_root / "alias/experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor"
CHECKPOINT = ALIAS / "ctc.qat_0711.memristor_v10_100eps_512dim_w8_a8_seed_0/training/output/models/epoch.1000.pt"
RETURNN_CONFIG = (
    ALIAS / "pruning/long_newobs/structured/ctc.qat_0711.memristor_v16_ft100eps_from100eps_newobs_tiles0.4_beforequant_512dim_w8_a8_seed_0"
    / "training/output/returnn.config"
)
PRUNED = ("linear_ff", "linear_out", "pointwise_conv1", "pointwise_conv2", "qkv_proj", "out_proj", "linear_pos")


def check(name, cond):
    print(f"  {'OK ' if cond else 'FAIL'} {name}")
    assert cond, name


def model_config_dict_from_returnn_config(path):
    text = path.read_text()
    start = text.index('"model_config_dict": {') + len('"model_config_dict": ')
    depth, end = 0, start
    for end in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            break
    return ast.literal_eval(text[start : end + 1])


class FakeRunCtx:
    pass


def main():
    base = model_config_dict_from_returnn_config(RETURNN_CONFIG)
    old_tile = base["weight_pruning"]
    check("fixture row prunes tiles", old_tile["tile_fraction"] == 0.4 and "criterion" not in old_tile)

    print("config round trip")
    cfg_old = cfg_mod.QuantModelTrainConfigV16.from_dict(base)
    check("old tile dict -> TilePruningConfig (unchanged)", type(cfg_old.weight_pruning) is cfg_mod.TilePruningConfig)
    v3 = cfg_mod.TilePruningConfigV3(start_epoch=1, tile_fraction=0.4, prune_before_quant=True, criterion="inw",
                                     input_stats_path="/x/input_stats.json")
    d3 = asdict(v3)
    check("V3 asdict has criterion + path, no cache / per_matrix", d3["criterion"] == "inw"
          and d3["input_stats_path"] == "/x/input_stats.json" and "per_matrix" not in d3 and "_input_stats_cache" not in d3)
    cfg_v3 = cfg_mod.QuantModelTrainConfigV16.from_dict({**base, "weight_pruning": d3})
    check("V3 dict -> V3 with same fields", type(cfg_v3.weight_pruning) is cfg_mod.TilePruningConfigV3
          and asdict(cfg_v3.weight_pruning) == d3)
    check("V3 has per_matrix, old classes not", v3.per_matrix is True and not getattr(cfg_old.weight_pruning, "per_matrix", False))

    print("model + strict checkpoint load (= noft recognition row)")
    l2cfg = asdict(cfg_mod.TilePruningConfigV3(start_epoch=1, tile_fraction=0.4, prune_before_quant=True, criterion="l2"))
    model = model_mod.Model({**base, "weight_pruning": l2cfg}, epoch=1, step=0)
    sd = torch.load(CHECKPOINT, map_location="cpu")["model"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    check(f"strict load: missing={len(missing)} unexpected={len(unexpected)}", not missing and not unexpected)
    model.eval()
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, modules.LinearQuant) and n.startswith("conformer.")]
    check(f"{len(linears)} conformer LinearQuants (12 blocks x (2 ff x 2 + 3 mhsa + 2 conv))", len(linears) == 108)
    check("every LinearQuant has its module name as pruning_key", all(m.pruning_key == n for n, m in linears))
    check("pruned set = the 7 matrix types", {n.split(".")[-1] for n, _ in linears} == set(PRUNED))

    print("l2 == TilePruningConfig on the real weights")
    ref = cfg_mod.TilePruningConfig(start_epoch=1, tile_fraction=0.4, prune_before_quant=True)
    same = all(torch.equal(ref.apply(m.weight.data, False), m.pruning_config.apply(m.weight.data, False, key=n)) for n, m in linears)
    check("V3 l2 mask == TilePruningConfig mask (84 matrices)", same)
    ff_key, ff_lin = next((n, m) for n, m in linears if n.endswith("linear_ff"))
    print(f"    block-0 modules: {[n for n, _ in linears[:9]]}")
    w = ff_lin.weight.data
    frac = float((m_ := ref.tile_mask(w)).numel() - m_.sum()) / m_.numel()
    check(f"drop fraction lin_1 = {frac:.3f}", abs(frac - 0.4) < 0.02)

    print("calibration forward (random audio, 2 seqs, masked frames)")
    from returnn.torch.context import init_forward_step_run_ctx
    init_forward_step_run_ctx(device="cpu", engine=None, epoch=1)
    torch.manual_seed(0)
    lens = torch.tensor([16000 * 3, 16000 * 2])
    audio = torch.randn(2, int(lens.max()), 1) * 0.1
    audio[1, int(lens[1]):] = 0.0
    run_ctx = FakeRunCtx()
    fwd.forward_init_hook(run_ctx)
    fwd.forward_step(model=model, data={"raw_audio": audio, "raw_audio:size1": lens}, run_ctx=run_ctx)
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            fwd.forward_finish_hook(run_ctx)
        finally:
            os.chdir(cwd)
        stats = json.load(open(os.path.join(tmp, fwd.STATS_FILE)))
        meta = stats.pop("__meta__")
        check("one vector per conformer LinearQuant", set(stats) == {n for n, _ in linears})
        check("vector length = in_features", all(len(stats[n]) == m.in_features for n, m in linears))
        check("positive statistics", all(min(v) >= 0 and max(v) > 0 for v in stats.values()))
        n_ff = meta["counts"][ff_key]
        pos_key = next(n for n, _ in linears if n.endswith("linear_pos"))
        check(f"ff frames = sum of masked lengths ({n_ff} = {meta['frames']}) < padded 2 x T_max", n_ff == meta["frames"] < 2 * (meta["frames"] - n_ff // 2 + 1))
        print(f"    frames {meta['frames']} seqs {meta['seqs']} pos-enc rows {meta['counts'][pos_key]} (= 2 T_max - 1)")

        print("criteria through LinearQuant (key routing)")
        ones_path = os.path.join(tmp, "ones.json")
        json.dump({n: [1.0] * m.in_features for n, m in linears}, open(ones_path, "w"))
        name, lin = linears[0]
        for crit, path in [("l1", None), ("inw", ones_path), ("inw", os.path.join(tmp, fwd.STATS_FILE))]:
            lin.pruning_config = cfg_mod.TilePruningConfigV3(start_epoch=1, tile_fraction=0.4, prune_before_quant=True,
                                                             criterion=crit, input_stats_path=path)
            lin._eval_weight_cache = None
            out = lin.quantize_and_prune(lin.weight.data, False)
            mask = (out.reshape(out.shape[0], -1) != 0).float()
            tiles = mask.reshape(out.shape[0] // 128, 128, -1, 128).amax(dim=(1, 3))
            check(f"{crit}{' real' if path and path.endswith(fwd.STATS_FILE) else ''}: dropped tiles {int(tiles.numel() - tiles.sum())}/{tiles.numel()}",
                  abs(float(tiles.numel() - tiles.sum()) / tiles.numel() - 0.4) < 0.02)
            if crit == "l1":
                m_l1 = lin.pruning_config.tile_mask(lin.weight.data, key=name)
            elif path == ones_path:
                check("inw with all-ones statistics == l1", torch.equal(lin.pruning_config.tile_mask(lin.weight.data, key=name), m_l1))
            else:
                m_inw = lin.pruning_config.tile_mask(lin.weight.data, key=name)
                check("inw with real statistics differs from l1 / l2", not torch.equal(m_inw, m_l1) and not torch.equal(m_inw, ref.tile_mask(w)))
        lin.pruning_config = cfg_mod.TilePruningConfigV3(start_epoch=1, tile_fraction=0.4, prune_before_quant=True, criterion="inw",
                                                         input_stats_path=os.path.join(tmp, fwd.STATS_FILE))
        lin.pruning_key = next(n for n, _ in linears if n.endswith("linear_out"))  # wrong key -> length mismatch must fail loudly
        try:
            lin.quantize_and_prune(lin.weight.data, False)
            check("wrong key / length mismatch raises", False)
        except AssertionError as e:
            check(f"wrong key raises: {str(e)[:60]}", "input statistics" in str(e) or "input columns" in str(e))
    print("all checks passed")


if __name__ == "__main__":
    main()

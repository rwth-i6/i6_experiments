"""Layer-level CPU decomposition of the device error under tile pruning (2026-11-18).

Usage (system python3, PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn, OMP_NUM_THREADS=4):
  extract <cache_dir> tag=ckpt[:tile_fraction] ...   one checkpoint read per tag -> <cache_dir>/<tag>.pt + stats
  sim <cache_dir> <out.jsonl> <tag> [layer-substring ...] [--bits N] [--batch B] [--cycles C]
Notes and results: observations/chains/energy-pruning.device_gap.md
"""
import json
import sys
import time

import numpy as np
import torch

TS = 128
SIM_LAYERS = [
    f"conformer.module_list.{b}.module_list.{m}"
    for b in (0, 5, 11)
    for m in ("0.linear_ff", "0.linear_out", "1.mhsa.out_proj", "1.mhsa.qkv_proj")
]
IN_QUANT = {
    "linear_ff": "lin_1_in_quant",
    "linear_out": "lin_2_in_quant",
    "mhsa.out_proj": "mhsa.out_proj_in_quant",
    "mhsa.qkv_proj": "mhsa.in_proj_in_quant",
    "mhsa.linear_pos": "mhsa.learn_emb_in_quant",
    "pointwise_conv1": "pconv_1_in_quant",
    "pointwise_conv2": "pconv_2_in_quant",
}
STATS_JSON = (
    "/u/hilmes/experiments/asr_2023/alias/experiments/librispeech/ctc_rnnt_standalone_2024/bpe_ls960_memristor/"
    "pruning/noft/calib/ctc.qat_0711.memristor_v16_100eps_noft_base_512dim_w8_a8_seed_0/input_stats/output/input_stats.json"
)


def tile_keep_mask(w2: torch.Tensor, frac: float) -> torch.Tensor:
    """[nr, nc] keep mask, same rule as TilePruningConfig.tile_mask (L2 per tile, ties dropped)."""
    nr, nc = w2.shape[0] // TS, w2.shape[1] // TS
    keep = torch.ones(nr, nc, dtype=torch.bool)
    num_drop = int(round(frac * nr * nc))
    if num_drop <= 0 or w2.shape[0] % TS or w2.shape[1] % TS:
        return keep
    norms = w2.float().reshape(nr, TS, nc, TS).pow(2).sum(dim=(1, 3))
    cutoff = torch.kthvalue(norms.flatten(), num_drop).values
    return norms > cutoff


def tiles(t: torch.Tensor) -> torch.Tensor:
    """[out, in] -> [nr, nc, TS, TS]"""
    return t.reshape(t.shape[0] // TS, TS, t.shape[1] // TS, TS).permute(0, 2, 1, 3)


def level_stats(levels: torch.Tensor, keep: torch.Tensor, qmax: int) -> dict:
    """levels [out, in] (already masked); array / bit-line occupancy per bit slice."""
    lt = tiles(levels.abs().long())  # [nr, nc, out, in]
    nb = int(np.log2(qmax + 1))
    kept = lt[keep]
    res = {
        "rms_lvl_all": levels.float().pow(2).mean().sqrt().item(),
        "rms_lvl_kept": kept.float().pow(2).mean().sqrt().item(),
        "max_lvl": int(levels.abs().max()),
        "nz_kept": (kept != 0).float().mean().item(),
        "tile_max_med": kept.amax(dim=(1, 2)).float().median().item(),
        "tiles_kept": keep.float().mean().item(),
    }
    # share of bit-slice arrays / bit lines (one output of one tile) with no programmed cell, kept tiles only
    res["empty_arrays_by_bit"] = [((kept >> b) & 1).amax(dim=(1, 2)).eq(0).float().mean().item() for b in range(nb)]
    res["empty_cols_by_bit"] = [((kept >> b) & 1).amax(dim=2).eq(0).float().mean().item() for b in range(nb)]
    return res


def extract(cache_dir, specs):
    for spec in specs:
        tag, rest = spec.split("=")
        path, frac = (rest.split(":") + ["0"])[:2]
        frac = float(frac)
        sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
        out, stats = {}, {}
        for key in sorted(k for k in sd if k.endswith(".weight_quantizer.observer.min_val") and k.startswith("conformer.")):
            name = key[: -len(".weight_quantizer.observer.min_val")]
            w = sd[name + ".weight"].float()
            w2 = w.reshape(w.shape[0], -1)
            if w2.shape[0] % TS or w2.shape[1] % TS:
                continue
            wmin, wmax = sd[key].float(), sd[name + ".weight_quantizer.observer.max_val"].float()
            lin = name.split(".", 5)[-1]
            block_mod = ".".join(name.split(".")[:5])
            inq = block_mod + "." + IN_QUANT[lin] + ".observer."
            amin, amax = sd[inq + "min_val"].float(), sd[inq + "max_val"].float()
            wrange, arange = torch.maximum(-wmin, wmax).item(), torch.maximum(-amin, amax).item()
            is_pos = lin.endswith("linear_pos")
            keep = tile_keep_mask(w2, frac)
            for qmax in (127, 7):
                wm = (tiles(w2) * keep[:, :, None, None]).permute(0, 2, 1, 3).reshape(w2.shape)
                levels = torch.clamp(torch.round(wm / (wrange / qmax)), -qmax, qmax)
                st = level_stats(levels, keep, qmax)
                st["range_fill"] = (wm.abs().max() / wrange).item()
                stats[f"{name}|q{qmax}"] = st
            if name in SIM_LAYERS:
                out[name] = {"w": w2.clone(), "wrange": wrange, "arange": arange, "keep": keep, "frac": frac}
        torch.save(out, f"{cache_dir}/{tag}.pt")
        json.dump(stats, open(f"{cache_dir}/{tag}.stats.json", "w"))
        print(f"{tag}: {len(out)} sim layers, {len(stats) // 2} tileable linears", flush=True)
        del sd


class _WQ:
    def __init__(self, scale):
        self.scale = scale

    def __call__(self, t):
        return t  # weights are handed over on the grid already


class _Shim:
    pass


def program(levels, bits, hs, cycles, ideal=False):
    """TiledMemristorLinear programmed with integer levels [out, in] (scale 1)."""
    from synaptogen_ml.memristor_modules.linear import TiledMemristorLinear
    from synaptogen_ml.memristor_modules.config import CycleCorrectionSettings

    mem = TiledMemristorLinear(levels.shape[1], levels.shape[0], bits, hs, TS, TS, bias=False)
    lq = _Shim()
    lq.weight, lq.bias, lq.weight_quantizer = levels.float(), None, _WQ(torch.tensor(1.0))
    aq = _Shim()
    aq.scale, aq.quant_max = torch.tensor(1.0 / 127), 127  # input_factor 1: inputs arrive as fractions of the range
    cs = CycleCorrectionSettings(None, None, None, True) if ideal else None
    mem.init_from_linear_quant(aq, lq, num_cycles_init=cycles, correction_settings=cs)
    return mem


def collect(mem, xn, noise: bool):
    """Analog ADC inputs (current * scaling) of every array: [nb, J, K, B, TS]."""
    from synaptogen_ml.memristor_modules.memristor import MemristorArray

    orig = MemristorArray.compute_noise
    if not noise:
        MemristorArray.compute_noise = lambda self, raw, inp: torch.zeros_like(raw)
    try:
        inp = mem.converter.dac(xn)
        nb, J, K = mem.weight_precision - 1, mem.input_tiling, mem.output_tiling
        res = torch.empty(nb, J, K, xn.shape[0], TS)
        with torch.no_grad():
            for i in range(nb):
                for j in range(J):
                    sl = inp[:, j * TS : (j + 1) * TS]
                    for k in range(K):
                        cur = mem.memristors[mem.get_memristor_index(i, j, k)].forward(sl)
                        res[i, j, k] = cur * mem.converter.hs.hardware_output_current_scaling
    finally:
        MemristorArray.compute_noise = orig
    return res


def set_r(mem, levels, mode, backup, means=(0.16, 0.84)):
    """mode: real | hrs_mean | lrs_mean | all_mean ; replaces cell states by the class mean (no cell-to-cell spread)."""
    nb, J, K = mem.weight_precision - 1, mem.input_tiling, mem.output_tiling
    lv = levels.long().t()  # [in, out]
    stat = {"lrs": [], "hrs": []}
    for i, bit in enumerate(reversed(range(nb))):
        plane = ((lv.abs() >> bit) & 1) * torch.sign(lv)
        for j in range(J):
            for k in range(K):
                idx = mem.get_memristor_index(i, j, k)
                p = plane[j * TS : (j + 1) * TS, k * TS : (k + 1) * TS]
                for arr, tgt in ((mem.memristors[idx].pos, p > 0), (mem.memristors[idx].neg, p < 0)):
                    key = (idx, arr is mem.memristors[idx].pos)
                    if key not in backup:
                        backup[key] = arr.r.data.clone()
                    r = backup[key].clone()
                    if mode == "real":
                        stat["lrs"].append(r[tgt])
                        stat["hrs"].append(r[~tgt])
                    if mode in ("hrs_mean", "all_mean"):
                        r[~tgt] = means[1]
                    if mode in ("lrs_mean", "all_mean"):
                        r[tgt] = means[0]
                    arr.r.data = r
    return {k: torch.cat(v) for k, v in stat.items() if v}


def adc(a, prec_bits, range_bits):
    if prec_bits is None:
        return a
    amax = 2 ** (prec_bits + range_bits - 1)
    return torch.clamp(torch.round(a * 2**prec_bits), -amax, amax) / 2**prec_bits


def combine(A, keep_arr, tile_scale, prec=4, rng=4):
    """A [nb, J, K, B, TS], keep_arr broadcastable bool [nb, J, K, 1|B, 1|TS], tile_scale [J, K] -> [B, K*TS]"""
    nb = A.shape[0]
    q = adc(A, prec, rng) * keep_arr
    bitw = torch.tensor([2.0 ** (nb - 1 - i) for i in range(nb)]).view(nb, 1, 1, 1, 1)
    o = (q * bitw).sum(0) * tile_scale[:, :, None, None]  # [J, K, B, TS]
    return o.sum(0).permute(1, 0, 2).reshape(A.shape[3], -1)


def metrics(dev, ref):
    e = dev - ref
    g = (dev * ref).sum() / (dev * dev).sum()
    return {
        "rel": (e.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item(),
        "rel_gain": ((g * dev - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item(),
        "gain": (1 / g).item(),
        "corr": torch.corrcoef(torch.stack([dev.flatten(), ref.flatten()]))[0, 1].item(),
    }


def make_inputs(name, arange, in_f, batch, mode):
    """Inputs as fractions of the activation range; per-channel magnitude from the base model's E|x_j|."""
    torch.manual_seed(1)
    z = torch.randn(batch, in_f)
    if mode == "gauss1":
        x = z
    else:
        g = torch.tensor(json.load(open(STATS_JSON))[name], dtype=torch.float32)
        if name.endswith("linear_out"):
            x = z.abs() * g  # post-activation input: non-negative, E|x| = g * 0.8
            x = x / 0.798
        else:
            x = z * g * 1.2533  # E|x_j| = g_j
    xq = torch.clamp(torch.round(x / arange * 127), -127, 127) / 127
    return xq


def sim(cache_dir, out_path, tag, subs, bits, batch, cycles):
    from synaptogen_ml.memristor_modules.memristor import DacAdcHardwareSettings

    hs = DacAdcHardwareSettings(8, 4, 4, 0.6, 8020.0)
    qmax = 2 ** (bits - 1) - 1
    nb = bits - 1
    data = torch.load(f"{cache_dir}/{tag}.pt")
    for name, d in data.items():
        if subs and not any(s in name for s in subs):
            continue
        t0 = time.time()
        w, keep = d["w"], d["keep"]
        nr, nc = keep.shape
        wm = (tiles(w) * keep[:, :, None, None]).permute(0, 2, 1, 3).reshape(w.shape)
        scale = d["wrange"] / qmax
        levels = torch.clamp(torch.round(wm / scale), -qmax, qmax)
        # per-tile ranges: each kept tile rescaled to its own max
        tmax = tiles(wm).abs().amax(dim=(2, 3)).clamp_min(1e-12)  # [nr, nc]
        tscale = tmax / qmax
        lt = torch.clamp(torch.round(tiles(wm) / tscale[:, :, None, None]), -qmax, qmax) * keep[:, :, None, None]
        levels_tile = lt.permute(0, 2, 1, 3).reshape(w.shape)
        w_tile = (lt * tscale[:, :, None, None]).permute(0, 2, 1, 3).reshape(w.shape)
        rec = {"tag": tag, "layer": name, "bits": bits, "cycles": cycles, "frac": d["frac"], "batch": batch}
        rec["levels"] = level_stats(levels, keep, qmax)
        rec["levels_tile"] = level_stats(levels_tile, keep, qmax)
        for in_mode in ("stats", "gauss1"):
            xq = make_inputs(name, d["arange"], w.shape[1], batch, in_mode)
            ref = xq @ (levels * scale).t()  # trained digital output / act range
            ref_tile = xq @ w_tile.t()
            r = {"in_rms": xq.pow(2).mean().sqrt().item(), "in_mean": xq.mean().item(),
                 "dig_tile_vs_dig": metrics(ref_tile, ref)["rel"]}

            def occupancy(lv):
                lvt = tiles(lv.abs().long())  # [nr(out), nc(in), o, i]
                planes = torch.stack([(lvt >> b) & 1 for b in reversed(range(nb))])  # [nb, K, J, o, i]
                col = planes.amax(dim=4).bool().permute(0, 2, 1, 3)[:, :, :, None, :]  # [nb, J, K, 1, TS]
                arr = col.any(dim=-1, keepdim=True)
                return arr, col

            keep_t = keep.t()[None, :, :, None, None]  # [1, J, K, 1, 1]
            ones = torch.ones(1, 1, 1, 1, 1, dtype=torch.bool)
            for prog_tag, lv, ref_own, ts_ in (("tensor", levels, ref, torch.full((nc, nr), scale)),
                                               ("tile", levels_tile, ref_tile, tscale.t())):
                torch.manual_seed(0)
                np.random.seed(0)
                mem = program(lv, bits, hs, cycles)
                arr, col = occupancy(lv)
                torch.manual_seed(2)
                A_on = collect(mem, xq, True)
                A_off = collect(mem, xq, False)
                pr = {}
                for skip_tag, km in (("full", ones), ("skip_pruned_tiles", keep_t), ("skip_arrays", arr), ("skip_cols", col)):
                    pr[skip_tag] = metrics(combine(A_on, km, ts_), ref)
                pr["full_vs_own_dig"] = metrics(combine(A_on, ones, ts_), ref_own)
                pr["skip_cols_vs_own_dig"] = metrics(combine(A_on, col, ts_), ref_own)
                pr["full_no_readnoise"] = metrics(combine(A_off, ones, ts_), ref)
                pr["full_no_adc"] = metrics(combine(A_on, ones, ts_, None), ref)
                pr["full_adc8p4"] = metrics(combine(A_on, ones, ts_, 8, 4), ref)
                pr["skip_cols_no_readnoise"] = metrics(combine(A_off, col, ts_), ref)
                pr["skip_cols_no_adc"] = metrics(combine(A_on, col, ts_, None), ref)
                pr["adc_clip_frac"] = (A_on.abs() >= 8.0).float().mean().item()
                # error power per bit slice and array class (no ADC), relative to the signal power
                S = combine(A_off, ones, ts_, None)
                sig = ref.pow(2).mean()
                if prog_tag == "tensor" and in_mode == "stats":
                    budget = {}
                    for i in range(nb):
                        sel = torch.zeros(nb, 1, 1, 1, 1, dtype=torch.bool)
                        sel[i] = True
                        for cls, km in (("pruned_tile", ~keep_t), ("kept_empty_col", keep_t & ~col), ("kept_occ_col", col)):
                            dev_part = combine(A_on, sel & km, ts_, None)
                            # ideal slice value of this class: only occupied columns carry signal
                            lv_bit = ((lv.abs().long() >> (nb - 1 - i)) & 1) * torch.sign(lv) * (2.0 ** (nb - 1 - i))
                            ideal_part = (xq @ (lv_bit * scale).t()) if cls == "kept_occ_col" else torch.zeros_like(dev_part)
                            budget[f"bit{nb - 1 - i}_{cls}"] = ((dev_part - ideal_part).pow(2).mean() / sig).item()
                    pr["err_power_budget"] = budget
                    # cell-to-cell spread ablations (readout noise off, no ADC rounding)
                    backup = {}
                    st = set_r(mem, lv, "real", backup)
                    means = (st["lrs"].mean().item(), st["hrs"].mean().item())
                    for mode in ("hrs_mean", "lrs_mean", "all_mean"):
                        set_r(mem, lv, mode, backup, means)
                        A_m = collect(mem, xq, False)
                        pr[f"novar_{mode}"] = metrics(combine(A_m, ones, ts_, None), ref)
                        pr[f"novar_{mode}_adc"] = metrics(combine(A_m, ones, ts_), ref)
                    pr["real_noadc_nonoise"] = metrics(combine(A_off, ones, ts_, None), ref)
                    pr["r_lrs"] = [st["lrs"].mean().item(), st["lrs"].std().item(), st["lrs"].max().item()]
                    pr["r_hrs"] = [st["hrs"].mean().item(), st["hrs"].std().item(), st["hrs"].min().item()]
                    set_r(mem, lv, "real", backup)
                    del backup
                    mem_i = program(lv, bits, hs, cycles, ideal=True)
                    A_i = collect(mem_i, xq, True)
                    pr["ideal_prog"] = metrics(combine(A_i, ones, ts_), ref)
                    pr["ideal_prog_skip_cols"] = metrics(combine(A_i, col, ts_), ref)
                    del mem_i, A_i
                r[prog_tag] = pr
                del mem, A_on, A_off
            rec[in_mode] = r
        rec["sec"] = time.time() - t0
        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        s, t = rec["stats"]["tensor"], rec["stats"]["tile"]
        print(f"{tag} {name.replace('conformer.module_list.', 'b').replace('.module_list', '')} rms_lvl {rec['levels']['rms_lvl_kept']:.1f} "
              f"full {s['full']['rel']:.3f} skipT {s['skip_pruned_tiles']['rel']:.3f} skipA {s['skip_arrays']['rel']:.3f} "
              f"skipC {s['skip_cols']['rel']:.3f} | tile full {t['full']['rel']:.3f} skipC {t['skip_cols']['rel']:.3f} "
              f"| ideal {s['ideal_prog']['rel_gain']:.3f} ({rec['sec']:.0f}s)", flush=True)


def offset(cache_dir, tag, subs, batch=64):
    """Share of the device error that is a static per-output offset (removable by a bias calibration)."""
    from synaptogen_ml.memristor_modules.memristor import DacAdcHardwareSettings

    hs = DacAdcHardwareSettings(8, 4, 4, 0.6, 8020.0)
    for name, d in torch.load(f"{cache_dir}/{tag}.pt").items():
        if subs and not any(s in name for s in subs):
            continue
        w, keep = d["w"], d["keep"]
        nr, nc = keep.shape
        scale = d["wrange"] / 127
        wm = (tiles(w) * keep[:, :, None, None]).permute(0, 2, 1, 3).reshape(w.shape)
        levels = torch.clamp(torch.round(wm / scale), -127, 127)
        xq = make_inputs(name, d["arange"], w.shape[1], batch, "stats")
        ref = xq @ (levels * scale).t()
        mem = program(levels, 8, hs, 1)
        torch.manual_seed(2)
        A = collect(mem, xq, True)
        lvt = tiles(levels.abs().long())
        planes = torch.stack([(lvt >> b) & 1 for b in reversed(range(7))])
        col = planes.amax(dim=4).bool().permute(0, 2, 1, 3)[:, :, :, None, :]
        ts_ = torch.full((nc, nr), scale)
        res = []
        for km in (torch.ones(1, 1, 1, 1, 1, dtype=torch.bool), keep.t()[None, :, :, None, None], col):
            e = combine(A, km, ts_) - ref
            half = batch // 2  # offset estimated on one half, applied to the other
            e_cal = e[half:] - e[:half].mean(0, keepdim=True)
            sig = ref.pow(2).mean().sqrt()
            res.append((e[half:].pow(2).mean().sqrt() / sig, e_cal.pow(2).mean().sqrt() / sig))
        print(f"{tag} {name}: in_mean/in_rms {xq.mean() / xq.pow(2).mean().sqrt():.2f} | rel error -> after offset calibration: "
              + " | ".join(f"{n} {a:.3f} -> {b:.3f}" for n, (a, b) in zip(("full", "skip_tiles", "skip_bitlines"), res)), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "extract":
        extract(sys.argv[2], sys.argv[3:])
    elif cmd == "offset":
        offset(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        args = sys.argv[2:]
        opt = {"--bits": 8, "--batch": 32, "--cycles": 1}
        for o in list(opt):
            if o in args:
                i = args.index(o)
                opt[o] = int(args[i + 1])
                del args[i : i + 2]
        sim(args[0], args[1], args[2], args[3:], opt["--bits"], opt["--batch"], opt["--cycles"])

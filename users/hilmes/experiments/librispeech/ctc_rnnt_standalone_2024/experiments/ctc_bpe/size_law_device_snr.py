"""
Per-weight programming error of the measured devices on the size-law checkpoints (CPU, read-only, 2026-11-23).

Run from /u/hilmes/experiments/asr_2023:
  PYTHONPATH=/work/asr4/hilmes/dev/Synaptogen_new_devices:/u/hilmes/src/sisyphus:recipe:i6_models_full:/u/hilmes/src/MiniReturnn \
      python3 recipe/i6_experiments/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/experiments/ctc_bpe/size_law_device_snr.py

Cell model (synaptogen_ml.empirical, pulse count): 7 bit planes, differential pair, every cell one iid pool draw.
Error variance of code m in LSB^2 = sum_b 4^b * (bit_b * (s_on^2 + s_off^2) + (1 - bit_b) * 2 s_off^2), s = pool std /
(mean on - mean off). SNR = param-weighted mean over tensors of weight rms / error rms (Synaptogen convention with
error = 0.033 x range). Output: observations/chains/size_law_device_snr.json; rationale in size_law_state.md.
"""
import importlib
import json
import sys

import numpy as np
import torch

_SL = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.experiments.ctc_bpe.size_law"
_OUT = "observations/chains/size_law_device_snr.json"
WEIGHT_SUFFIX = ".weight_quantizer.observer.max_val"
LEVELS, PLANES = 127, 7
SYN_REL_SIGMA = 0.033


def pool_sigmas(device, read_voltage):
    """(s_on, s_off) of the sampling distribution: device uniform, then cycle uniform"""
    from synaptogen_ml.empirical import DeviceSpec

    backend = DeviceSpec(device=device, read_voltage=read_voltage).build(seed=0)
    on, off = backend.state_names
    delta = backend.mean_current[on] - backend.mean_current[off]
    out = []
    for name in (on, off):
        per_device = [row[np.isfinite(row)] for row in backend._current[name] if np.isfinite(row).any()]
        mean = np.mean([row.mean() for row in per_device])
        second = np.mean([(row**2).mean() for row in per_device])
        assert abs(mean - backend.mean_current[name]) < 1e-3 * abs(mean), (device, name)  # scaling stays unbiased
        out.append(float(np.sqrt(second - mean**2) / delta))
    return tuple(out), backend


# def code_variance(s_on, s_off):  # pre-2026-11-23 (later): 7 planes fixed
def code_variance(s_on, s_off, planes=PLANES):
    """error variance in LSB^2 per code magnitude 0..2^planes - 1"""
    codes = np.arange(2**planes)
    var = np.zeros(2**planes)
    for bit in range(planes):
        on = (codes >> bit) & 1
        var += 4.0**bit * (on * (s_on**2 + s_off**2) + (1 - on) * 2 * s_off**2)
    return var


# def checkpoint_stats(state, tables):  # pre-2026-11-23 (later): w8 only
def checkpoint_stats(state, tables, LEVELS=LEVELS):
    """param-weighted means over all observed weight tensors: Synaptogen SNR and per device SNR / error per range"""
    total, syn, syn_tight = 0, 0.0, 0.0
    acc = {device: {"snr": 0.0, "err_per_range": 0.0, "snr_power": [0.0, 0.0]} for device in tables}
    for key in sorted(state):
        if not key.endswith(WEIGHT_SUFFIX):
            continue
        prefix = key[: -len(".max_val")]
        name = key[: -len(WEIGHT_SUFFIX)]
        obs_range = max(abs(float(state[prefix + ".min_val"])), abs(float(state[prefix + ".max_val"])))
        weight = state[name + ".weight"].float().flatten()
        lsb = obs_range / LEVELS
        numel = weight.numel()
        rms = float(torch.sqrt((weight**2).mean())) / lsb
        codes = torch.clamp(torch.round(weight.abs() / lsb), max=LEVELS).long()
        hist = torch.bincount(codes, minlength=LEVELS + 1).double().numpy() / numel
        total += numel
        syn += numel * rms / (SYN_REL_SIGMA * LEVELS)
        # observers re-tightened to max |w| (E2): the range shrinks by the stale ratio
        syn_tight += numel * rms / (SYN_REL_SIGMA * LEVELS) * obs_range / max(float(weight.abs().max()), 1e-12)
        for device, table in tables.items():
            err = float(np.sqrt((hist * table).sum()))
            acc[device]["snr"] += numel * rms / err
            acc[device]["err_per_range"] += numel * err / LEVELS
            acc[device]["snr_power"][0] += numel * rms**2
            acc[device]["snr_power"][1] += numel * err**2
    # out = {"numel": total, "synaptogen_snr": syn / total}
    out = {"numel": total, "synaptogen_snr": syn / total, "synaptogen_snr_tight": syn_tight / total}
    for device, a in acc.items():
        out[device] = {
            "snr": a["snr"] / total,
            "err_per_range": a["err_per_range"] / total,
            "snr_power": float(np.sqrt(a["snr_power"][0] / a["snr_power"][1])),
        }
    return out


def monte_carlo_check(backend, table, n=200000, seed=0):
    """real backend sampling vs the analytic table, random codes; returns max relative deviation of the error rms"""
    rng = np.random.default_rng(seed)
    on, off = backend.state_names
    delta = backend.mean_current[on] - backend.mean_current[off]
    worst = 0.0
    for code in (0, 1, 5, 13, 40, 64, 127):
        value = np.zeros(n)
        for bit in range(PLANES):
            pos = np.full(n, (code >> bit) & 1)
            cur_pos, _, _ = backend._sample_cells(pos, 0)
            cur_neg, _, _ = backend._sample_cells(np.zeros(n, dtype=np.int64), 0)
            value += 2.0**bit * (cur_pos - cur_neg) / delta
        rms = float(np.sqrt(((value - code) ** 2).mean()))
        worst = max(worst, abs(rms / np.sqrt(table[code]) - 1))
        print(f"    code {code:3d}: sampled error rms {rms:6.3f} LSB, analytic {np.sqrt(table[code]):6.3f}, bias {value.mean() - code:+.3f}")
    return worst


# 2026-11-23: rows of the device_backend report (read-voltage arms, 4-bit, v17 per-tile recipe) as extra law points
EXTRA_ROWS = {"v17_50p/w8_512": 8, "v17_50p/w8_1024": 8, "width/w4_512": 4, "width/w8_512": 8}  # row -> weight bits
EXTRA_VOLTAGES = {"w_pcmo": [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8], "ta_pcmo": [-0.1, -0.2, -0.3, -0.4, -0.5]}
_OUT_EXTRA = "observations/chains/size_law_device_snr_extra.json"


def main_extra():
    """device SNR per read voltage for the device_backend rows -> _OUT_EXTRA"""
    study = importlib.import_module(_SL)
    sigmas = {}
    for device, voltages in EXTRA_VOLTAGES.items():
        for voltage in voltages:
            (s_on, s_off), backend = pool_sigmas(device, voltage)
            sigmas[f"{device}@{voltage:g}"] = (s_on, s_off)
            print(f"{device} at {voltage:g} V: s_on {s_on:.4f}, s_off {s_off:.4f}, on current {backend.mean_current[backend.state_names[0]]:.3g} A")
    _, _, fixed_jobs, fixed_rows = study.bpe_ls960_1112_size_law(check_only=True)
    result = {"pools": {k: {"s_on": v[0], "s_off": v[1]} for k, v in sigmas.items()}, "rows": {}}
    for row_key, weight_bit in EXTRA_ROWS.items():
        row, job = fixed_rows[row_key], fixed_jobs[row_key]
        assert row["model_config"].weight_bit_prec == weight_bit, row_key
        tables = {arm: code_variance(s_on, s_off, weight_bit - 1) for arm, (s_on, s_off) in sigmas.items()}
        path = job.out_checkpoints[row["epochs"]].path.get_path()
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["model"]
        result["rows"][row_key] = stats = checkpoint_stats(state, tables, LEVELS=2 ** (weight_bit - 1) - 1)
        del state
        print(f"{row_key:<18} w{weight_bit} Synaptogen SNR {stats['synaptogen_snr']:.2f}  "
              + "  ".join(f"{arm} {stats[arm]['snr']:.2f}" for arm in tables))
    with open(_OUT_EXTRA, "w") as f:
        json.dump(result, f, indent=1)
    print("RESULT OK ->", _OUT_EXTRA)


def main():
    if "--extra" in sys.argv:
        return main_extra()
    study = importlib.import_module(_SL)
    tables, pools = {}, {}
    for device in study.MEASURED_DEVICES:
        (s_on, s_off), backend = pool_sigmas(device, study.MEASURED_READ_VOLTAGE[device])
        tables[device] = code_variance(s_on, s_off)
        pools[device] = {"read_voltage": study.MEASURED_READ_VOLTAGE[device], "s_on": s_on, "s_off": s_off}
        print(f"{device} at {study.MEASURED_READ_VOLTAGE[device]} V: s_on {s_on:.4f}, s_off {s_off:.4f}")
        worst = monte_carlo_check(backend, tables[device])
        assert worst < 0.03, (device, worst)
    _, _, fixed_jobs, fixed_rows = study.bpe_ls960_1112_size_law(check_only=True)
    result = {"pools": pools, "rows": {}}
    for row_key in study.MEASURED_ROWS:
        row, job = fixed_rows[row_key], fixed_jobs[row_key]
        path = job.out_checkpoints[row["epochs"]].path.get_path()
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["model"]
        result["rows"][row_key] = stats = checkpoint_stats(state, tables)
        del state
        cells = "  ".join(f"{d}: SNR {stats[d]['snr']:.2f} (power {stats[d]['snr_power']:.2f}), err/range {stats[d]['err_per_range']:.4f}"
                          for d in tables)
        print(f"{row_key:<16} Synaptogen SNR {stats['synaptogen_snr']:.2f} (tight {stats['synaptogen_snr_tight']:.2f})  {cells}")
    with open(_OUT, "w") as f:
        json.dump(result, f, indent=1)
    print("RESULT OK ->", _OUT)


if __name__ == "__main__":
    sys.exit(main())

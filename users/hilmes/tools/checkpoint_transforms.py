"""
Checkpoint edits for recognition-only device tests (2026-11-09, observations/device_scaling_hypotheses.md E2 / E3).

- RetightenWeightObserversJob: every weight observer is set to the actual min / max of its weight (stale ratio 1).
- GaussianWeightNoiseJob: adds N(0, rel_sigma x observer range) to every observed weight (device surrogate, w8 only:
  the float noise is re-quantized in the forward, so at w4 the rounding removes most of it).
- StripAuxOutputHeadsJob (2026-11-12): aux-CTC trainings have one final_linear per loss layer; keeps only the last
  head as final_linear.0, so recognition runs with the plain config (aux_ctc_loss_layers=None) and strict loading.
- ScaleWeightObserversJob (2026-11-18): weight observer min / max times a factor (per-tile v17 observers), weights
  untouched; with factor (2^(b'-1)-1)/(2^(b-1)-1) and the b'-bit config the step stays and the top bit plane(s) clip.
- ReroundMinSetBitsJob (2026-11-30, energy-bitlevel): per-tile weights -> code with the fewest set bits within a
  tolerance in quantiser steps (set-bit / LRS-cell test); observers untouched.
- QuantizeOutputInitJob (2026-12-01, quant_output): float final_linear.0 -> quantize_output layout (weights kept,
  fresh in / weight / out observers) for finetunes with quantize_output=True and a strict preload.
Activation observers and everything else stay untouched. Output: PtCheckpoint with the same keys.
"""
from typing import Union

from sisyphus import Job, Task, tk

WEIGHT_OBSERVER_SUFFIX = ".weight_quantizer.observer.max_val"


def _weight_names(state: dict):
    """names X with X.weight and X.weight_quantizer.observer.{min,max}_val"""
    names = [key[: -len(WEIGHT_OBSERVER_SUFFIX)] for key in sorted(state) if key.endswith(WEIGHT_OBSERVER_SUFFIX)]
    for name in names:
        assert name + ".weight" in state, name
    return names


def retighten_weight_observers(state: dict) -> dict:
    """in place; returns {name: old range / new range}"""
    stale = {}
    for name in _weight_names(state):
        weight = state[name + ".weight"]
        prefix = name + ".weight_quantizer.observer."
        old_range = max(abs(float(state[prefix + "min_val"])), abs(float(state[prefix + "max_val"])))
        min_val, max_val = weight.detach().float().aminmax()
        state[prefix + "min_val"] = min_val.to(state[prefix + "min_val"].dtype).reshape(state[prefix + "min_val"].shape)
        state[prefix + "max_val"] = max_val.to(state[prefix + "max_val"].dtype).reshape(state[prefix + "max_val"].shape)
        stale[name] = old_range / max(abs(float(min_val)), abs(float(max_val)), 1e-12)
    return stale


def add_gaussian_weight_noise(state: dict, rel_sigma: float, seed: int) -> dict:
    """in place; one generator, tensors in sorted name order; returns {name: sigma}"""
    import torch

    generator = torch.Generator().manual_seed(seed)
    sigmas = {}
    for name in _weight_names(state):
        prefix = name + ".weight_quantizer.observer."
        obs_range = max(abs(float(state[prefix + "min_val"])), abs(float(state[prefix + "max_val"])))
        weight = state[name + ".weight"]
        noise = torch.randn(weight.shape, generator=generator, dtype=torch.float32) * (rel_sigma * obs_range)
        state[name + ".weight"] = (weight.float() + noise).to(weight.dtype)
        sigmas[name] = rel_sigma * obs_range
    return sigmas


def strip_aux_output_heads(state: dict) -> dict:
    """in place; final_linear.<last>.* -> final_linear.0.*, other heads dropped; returns {"kept": index, "dropped": [..]}"""
    import re

    assert not any(key.startswith("lin_out") for key in state), "quantize_output heads are not supported"
    pattern = re.compile(r"^final_linear\.(\d+)\.(.+)$")
    heads = {}
    for key in list(state):
        match = pattern.match(key)
        if match:
            heads.setdefault(int(match.group(1)), {})[match.group(2)] = state.pop(key)
    assert heads and sorted(heads) == list(range(len(heads))), sorted(heads)
    last = max(heads)
    for suffix, tensor in heads[last].items():
        state[f"final_linear.0.{suffix}"] = tensor
    return {"kept": last, "dropped": [index for index in sorted(heads) if index != last]}


PER_TILE_OBSERVER_PATTERN = r".*\.weight_quantizer\.quantizers\.\d+\.\d+"


def scale_weight_observers(state: dict, factors) -> dict:
    """in place; factors = float (all per-tile observers) or {regex: factor}, fullmatched against the observer
    name (key without ".observer.max_val"); every observer may match one pattern at most; returns counts"""
    import re

    if not isinstance(factors, dict):
        factors = {PER_TILE_OBSERVER_PATTERN: factors}
    assert factors and all(0.0 < float(factor) for factor in factors.values()), factors
    patterns = {pattern: re.compile(pattern) for pattern in factors}
    suffix = ".observer.max_val"
    names = [key[: -len(suffix)] for key in sorted(state) if key.endswith(suffix) and ".weight_quantizer" in key]
    counts = {pattern: 0 for pattern in factors}
    for name in names:
        hits = [pattern for pattern, regex in patterns.items() if regex.fullmatch(name)]
        assert len(hits) <= 1, (name, hits)
        if not hits:
            continue
        for end in ("min_val", "max_val"):
            key = f"{name}.observer.{end}"
            state[key] = state[key] * float(factors[hits[0]])
        counts[hits[0]] += 1
    assert all(counts.values()), f"pattern without observer: {counts}"
    return {"factors": {p: float(f) for p, f in factors.items()}, "scaled": counts, "untouched": len(names) - sum(counts.values())}


def reround_min_set_bits(state: dict, bits, tolerance: float, tile_size: int = 128) -> dict:
    """in place; bits = int (all per-tile observers) or {regex: bits}, fullmatched against the observer name;
    |w| / step -> code with the fewest set bits within `tolerance` steps (ties: nearest), sign kept; returns stats"""
    import math
    import re
    import torch

    pattern_all = PER_TILE_OBSERVER_PATTERN
    if not isinstance(bits, dict):
        bits = {pattern_all: bits}
    assert bits and all(int(b) == b and b >= 2 for b in bits.values()), bits
    assert tolerance >= 0.5, tolerance
    patterns = {pattern: re.compile(pattern) for pattern in bits}
    tile_re = re.compile(r"(.*)\.weight_quantizer\.quantizers\.(\d+)\.(\d+)")
    suffix = ".observer.max_val"
    names = [key[: -len(suffix)] for key in sorted(state) if key.endswith(suffix) and tile_re.fullmatch(key[: -len(suffix)])]
    counts = {pattern: 0 for pattern in bits}
    set_before = set_after = err_before = err_after = changed = total = 0.0
    eps = float(torch.finfo(torch.float32).eps)
    reach = int(math.ceil(tolerance)) + 1
    for name in names:
        hits = [pattern for pattern, regex in patterns.items() if regex.fullmatch(name)]
        assert len(hits) <= 1, (name, hits)
        if not hits:
            continue
        counts[hits[0]] += 1
        qmax = 2 ** (int(bits[hits[0]]) - 1) - 1
        popcount = torch.tensor([bin(i).count("1") for i in range(qmax + 1)], dtype=torch.float32)
        module, row, col = tile_re.fullmatch(name).groups()
        weight = state[module + ".weight"]
        view = weight.reshape(weight.shape[0], -1)  # pointwise conv [out, in, 1] -> [out, in], shares memory
        rows = slice(int(row) * tile_size, (int(row) + 1) * tile_size)
        cols = slice(int(col) * tile_size, (int(col) + 1) * tile_size)
        tile = view[rows, cols].float()
        assert tile.shape == (tile_size, tile_size), (name, tuple(tile.shape))
        min_val, max_val = float(state[name + ".observer.min_val"]), float(state[name + ".observer.max_val"])
        step = max(max(-min_val, max_val, 0.0) / qmax, eps)  # symmetric per-tile step, as _fast_qparams
        latent = tile.abs() / step
        base = torch.clamp(torch.round(latent), 0, qmax)
        best, best_cost = base.clone(), popcount[base.long()] + 1e-3 * (base - latent).abs()
        for delta in range(-reach, reach + 1):
            cand = base + delta
            valid = (cand >= 0) & (cand <= qmax) & ((cand - latent).abs() <= tolerance)
            cost = popcount[cand.clamp(0, qmax).long()] + 1e-3 * (cand - latent).abs()
            take = valid & (cost < best_cost)
            best, best_cost = torch.where(take, cand, best), torch.where(take, cost, best_cost)
        view[rows, cols] = (torch.sign(tile) * best * step).to(weight.dtype)
        set_before += float(popcount[base.long()].sum())
        set_after += float(popcount[best.long()].sum())
        err_before += float(((base - latent) ** 2).sum())
        err_after += float(((best - latent) ** 2).sum())
        changed += float((best != base).sum())
        total += tile.numel()
    assert all(counts.values()), f"pattern without observer: {counts}"
    return {
        "bits": {p: int(b) for p, b in bits.items()}, "tolerance": float(tolerance), "tiles": counts,
        "weights": total, "set_bits_before": set_before, "set_bits_after": set_after,
        "set_bits_change": set_after / max(set_before, 1.0) - 1.0, "mse_ratio": err_after / max(err_before, 1e-30),
        "changed_fraction": changed / max(total, 1.0),
    }


def float_output_to_quant_output(state: dict) -> dict:
    """in place; final_linear.0.{weight,bias} -> final_linear.0.1.*, adds fresh MinMax observers (as a new model)"""
    import torch

    assert "final_linear.0.weight" in state and "final_linear.1.weight" not in state, "single float head expected"
    assert not any(key.startswith("final_linear.0.1.") for key in state), "already quantize_output layout"
    for name in ("weight", "bias"):
        state[f"final_linear.0.1.{name}"] = state.pop(f"final_linear.0.{name}")
    eps = torch.finfo(torch.float32).eps
    added = []
    for prefix in ("final_linear.0.0.observer.", "final_linear.0.1.weight_quantizer.observer.", "final_linear.0.2.observer."):
        state[prefix + "eps"] = torch.tensor([eps])
        state[prefix + "min_val"] = torch.tensor(float("inf"))
        state[prefix + "max_val"] = torch.tensor(float("-inf"))
        added.append(prefix)
    return {"renamed": ["final_linear.0.weight", "final_linear.0.bias"], "fresh_observers": added}


class _TransformJob(Job):
    def __init__(self, checkpoint: Union[tk.Path, "PtCheckpoint"]):
        from i6_core.returnn.training import PtCheckpoint

        self.checkpoint = checkpoint
        self.out_model = self.output_path("model.pt")
        self.out_checkpoint = PtCheckpoint(self.out_model)
        self.out_log = self.output_path("transform.json")
        # self.rqmt = {"cpu": 1, "mem": 16, "time": 1}
        self.rqmt = {"cpu": 1, "mem": 16, "time": 3}  # 2026-11-10: NFS-starved nodes, see checkpoint_ranges.py

    def tasks(self):
        # yield Task("run", rqmt=self.rqmt)
        yield Task("run", resume="run", rqmt=self.rqmt)

    def transform(self, state: dict) -> dict:
        raise NotImplementedError

    def run(self):
        import json
        import torch

        path = getattr(self.checkpoint, "path", self.checkpoint).get_path()
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        info = self.transform(checkpoint["model"])
        assert info, "no weight observers found"
        torch.save(checkpoint, self.out_model.get_path())
        with open(self.out_log.get_path(), "w") as f:
            json.dump(info, f, indent=1)


class RetightenWeightObserversJob(_TransformJob):
    """weight observer range := max |weight| of the checkpoint (E2)"""

    def transform(self, state):
        return retighten_weight_observers(state)


class GaussianWeightNoiseJob(_TransformJob):
    """weight += N(0, rel_sigma x weight observer range), fixed seed (E3)"""

    def __init__(self, checkpoint, rel_sigma: float, seed: int):
        super().__init__(checkpoint)
        self.rel_sigma = rel_sigma
        self.seed = seed

    def transform(self, state):
        return add_gaussian_weight_noise(state, self.rel_sigma, self.seed)


class StripAuxOutputHeadsJob(_TransformJob):
    """keep only the final CTC head of an aux-loss training (recognition with the plain config)"""

    def transform(self, state):
        return strip_aux_output_heads(state)



class ScaleWeightObserversJob(_TransformJob):
    """weight observer range *= factor: float = all per-tile observers, dict = {observer-name regex: factor}"""

    def __init__(self, checkpoint, factors: Union[float, dict]):
        super().__init__(checkpoint)
        self.factors = factors

    def transform(self, state):
        return scale_weight_observers(state, self.factors)


class ReroundMinSetBitsJob(_TransformJob):
    """per-tile weights -> code with the fewest set bits within `tolerance` steps; bits = int or {observer regex: bits}"""

    def __init__(self, checkpoint, bits: Union[int, dict], tolerance: float):
        super().__init__(checkpoint)
        self.bits = bits
        self.tolerance = tolerance

    def transform(self, state):
        return reround_min_set_bits(state, self.bits, self.tolerance)


class QuantizeOutputInitJob(_TransformJob):
    """float output layer -> quantize_output layout with fresh observers (finetune init, quant_output study)"""

    def transform(self, state):
        return float_output_to_quant_output(state)

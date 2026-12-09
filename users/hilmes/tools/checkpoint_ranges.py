"""
Weight and observer ranges of quantized checkpoints, to compare trainings without running them (2026-11-05).

Per checkpoint and block part (ff / mhsa / conv): how far the weight observer range is above the actual weights (stale
observers), how many quantization steps the weights span, how many round to zero, and the activation observer ranges.
"""
import json
import re
from typing import Dict

from sisyphus import Job, Task, tk

_PART_BY_INDEX = {0: "ff", 1: "mhsa", 2: "conv", 3: "ff"}  # effective order ff,mhsa,conv,ff of v10 / v15 / v17
_BLOCK_RE = re.compile(r"module_list\.\d+\.module_list\.(\d+)\.")
WEIGHT_SUFFIX = ".weight_quantizer.observer.max_val"
OBSERVER_SUFFIX = ".observer.max_val"


def _part(name: str) -> str:
    match = _BLOCK_RE.search(name)
    return _PART_BY_INDEX[int(match.group(1))] if match else "other"


def checkpoint_range_stats(state: dict, weight_bit: int) -> dict:
    """{"weights": {tensor: stats}, "activations": {observer: stats}} of one model state dict"""
    import torch

    weights, activations = {}, {}
    levels = 2 ** (weight_bit - 1) - 1
    for key in sorted(state):
        if not key.endswith(OBSERVER_SUFFIX):
            continue
        prefix = key[: -len(".max_val")]
        obs_range = max(abs(float(state[prefix + ".min_val"])), abs(float(state[prefix + ".max_val"])))
        if key.endswith(WEIGHT_SUFFIX):
            name = key[: -len(WEIGHT_SUFFIX)]
            weight = state[name + ".weight"].float()
            lsb = obs_range / levels
            abs_max = float(weight.abs().max())
            weights[name] = {
                "part": _part(name),
                "observer_range": obs_range,
                "weight_abs_max": abs_max,
                "stale_ratio": obs_range / max(abs_max, 1e-12),
                "rms_in_lsb": float(torch.sqrt((weight**2).mean())) / max(lsb, 1e-12),
                "zero_fraction": float((weight.abs() < lsb / 2).float().mean()),
                "numel": int(weight.numel()),  # 2026-11-12: for param-weighted means (size_law report)
            }
        else:
            name = prefix[: -len(".observer")]
            activations[name] = {"part": _part(name), "observer_range": obs_range}
    return {"weights": weights, "activations": activations}


def format_range_table(stats_by_name: Dict[str, dict]) -> str:
    """one line per checkpoint and block part, medians over the tensors of that part"""
    import numpy as np

    def _median(rows, key):
        return float(np.median([row[key] for row in rows])) if rows else float("nan")

    lines = [
        "medians over the tensors of one part; stale = weight observer range / actual max |weight| (1 = up to date);",
        "rms = weight rms in quantization steps; zero = fraction of weights that round to 0; act = activation observer range",
        "",
        f"{'checkpoint':<34} {'part':<5} {'stale':>7} {'rms':>7} {'zero':>7} {'act':>9}",
    ]
    for name, stats in stats_by_name.items():
        for part in ["ff", "mhsa", "conv"]:
            weight_rows = [row for row in stats["weights"].values() if row["part"] == part]
            act_rows = [row for row in stats["activations"].values() if row["part"] == part]
            lines.append(
                f"{name:<34} {part:<5} {_median(weight_rows, 'stale_ratio'):7.3f} {_median(weight_rows, 'rms_in_lsb'):7.2f} "
                f"{_median(weight_rows, 'zero_fraction'):7.3f} {_median(act_rows, 'observer_range'):9.2f}"
            )
    return "\n".join(lines) + "\n"


class CheckpointRangeStatsJob(Job):
    """Table + per-tensor JSON of checkpoint_range_stats for named checkpoints (CPU only)."""

    def __init__(self, checkpoints: Dict[str, tk.Path], weight_bits: Dict[str, int]):
        """
        :param checkpoints: {display name: checkpoint}, in table order
        :param weight_bits: {display name: weight bits of that training}
        """
        self.checkpoints = checkpoints
        self.weight_bits = weight_bits
        self.out_table = self.output_path("ranges.txt")
        self.out_stats = self.output_path("ranges.json")
        # self.rqmt = {"cpu": 2, "mem": 12, "time": 1}
        self.rqmt = {"cpu": 2, "mem": 12, "time": 4}  # 2026-11-10: 1 h timed out on NFS-starved node (I/O, not CPU)

    def tasks(self):
        # yield Task("run", rqmt=self.rqmt)
        yield Task("run", resume="run", rqmt=self.rqmt)  # idempotent, outputs written at the end

    def run(self):
        import torch

        stats_by_name = {}
        for name, checkpoint in self.checkpoints.items():
            path = getattr(checkpoint, "path", checkpoint).get_path()
            state = torch.load(path, map_location="cpu", weights_only=False)["model"]
            stats_by_name[name] = checkpoint_range_stats(state, self.weight_bits[name])
            del state
        with open(self.out_stats.get_path(), "w") as f:
            json.dump(stats_by_name, f, indent=1)
        with open(self.out_table.get_path(), "w") as f:
            f.write(format_range_table(stats_by_name))

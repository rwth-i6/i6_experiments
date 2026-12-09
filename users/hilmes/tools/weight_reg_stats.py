"""Weight statistics of a (regularised) QAT checkpoint for the pruning chain (2026-10-24, energy-pruning)."""
import re
from typing import List, Optional, Union

from sisyphus import tk, Job, Task

from i6_core.returnn.training import PtCheckpoint


class WeightRegStatsJob(Job):
    """
    Per conformer LinearQuant weight of a checkpoint: fraction of |w| below half the 8-bit and the 4-bit per-tensor
    quantisation step (step_b = max|w| / (2^(b-1) - 1), i.e. the symmetric MinMaxObserver scale of the trained weights;
    these weights quantise to zero), exact zeros, Frobenius norm, the tile_size x tile_size tile Frobenius norms
    (log10 histogram) and the fraction of tiles with norm < small_tile_rel * max tile norm of the same matrix.
    Report per matrix / per matrix type / overall (weight-weighted), summary dict in out_stats, histogram PNG.
    """

    DEFAULT_PATTERNS = [
        r"linear_ff\.weight$", r"linear_out\.weight$", r"pointwise_conv1\.weight$", r"pointwise_conv2\.weight$",
        r"qkv_proj\.weight$", r"out_proj\.weight$", r"linear_pos\.weight$",
    ]

    def __init__(
        self,
        checkpoint: Union[PtCheckpoint, tk.Path],
        weight_name_patterns: Optional[List[str]] = None,
        tile_size: int = 128,
        small_tile_rel: float = 0.01,
    ):
        self.checkpoint = checkpoint
        self.weight_name_patterns = weight_name_patterns or self.DEFAULT_PATTERNS
        self.tile_size = tile_size
        self.small_tile_rel = small_tile_rel

        self.out_report = self.output_path("weight_stats.txt")
        self.out_stats = self.output_var("stats")
        self.out_plot = self.output_path("tile_norms.png")
        self.rqmt = {"cpu": 1, "mem": 8, "time": 1}

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import math
        import torch

        state = torch.load(str(self.checkpoint), map_location=torch.device("cpu"))
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        ts = self.tile_size
        rows, per_type, overall = [], {}, {"n": 0, "zero": 0, "below8": 0, "below4": 0, "tiles": 0, "small_tiles": 0}
        tile_norms_by_type = {}
        for name, w in state.items():
            if not any(re.search(p, name) for p in self.weight_name_patterns) or w.dim() < 2:
                continue
            mtype = name.split(".")[-2]
            w2 = w.float().reshape(w.shape[0], -1)
            a = w2.abs()
            wmax = float(a.max())
            step8, step4 = wmax / 127.0, wmax / 7.0
            n = w2.numel()
            stats = {
                "n": n, "zero": int((w2 == 0).sum()), "below8": int((a < step8 / 2).sum()), "below4": int((a < step4 / 2).sum()),
                "frob": float(w2.norm()), "max": wmax, "tiles": 0, "small_tiles": 0,
            }
            if w2.shape[0] % ts == 0 and w2.shape[1] % ts == 0:
                norms = w2.reshape(w2.shape[0] // ts, ts, -1, ts).pow(2).sum(dim=(1, 3)).sqrt()
                stats["tiles"] = norms.numel()
                stats["small_tiles"] = int((norms < self.small_tile_rel * norms.max()).sum())
                stats["tile_norm_min_med_max"] = [float(norms.min()), float(norms.median()), float(norms.max())]
                tile_norms_by_type.setdefault(mtype, []).append(norms.flatten())
            rows.append((name, stats))
            agg = per_type.setdefault(mtype, {"n": 0, "zero": 0, "below8": 0, "below4": 0, "tiles": 0, "small_tiles": 0})
            for k in agg:
                agg[k] += stats[k]
                overall[k] += stats[k]

        def frac(d):
            return {
                "zero_frac": d["zero"] / d["n"], "below_half_step8_frac": d["below8"] / d["n"],
                "below_half_step4_frac": d["below4"] / d["n"],
                "small_tile_frac": (d["small_tiles"] / d["tiles"]) if d["tiles"] else None, "tiles": d["tiles"], "n": d["n"],
            }

        summary = {"overall": frac(overall), "per_type": {t: frac(d) for t, d in per_type.items()},
                   "tile_size": ts, "small_tile_rel": self.small_tile_rel}
        lines = [f"checkpoint: {self.checkpoint}", f"tile {ts}x{ts}, small tile = norm < {self.small_tile_rel:g} x max tile norm of the matrix", ""]
        lines.append(f"{'matrix':70s} {'n':>9s} {'zero%':>6s} {'<s8/2%':>7s} {'<s4/2%':>7s} {'frob':>8s} {'max':>7s} {'tiles':>5s} {'small':>5s}")
        for name, s in rows:
            lines.append(f"{name:70s} {s['n']:9d} {100 * s['zero'] / s['n']:6.2f} {100 * s['below8'] / s['n']:7.2f} "
                         f"{100 * s['below4'] / s['n']:7.2f} {s['frob']:8.2f} {s['max']:7.3f} {s['tiles']:5d} {s['small_tiles']:5d}")
        lines.append("")
        for t, d in list(per_type.items()) + [("overall", overall)]:
            f = frac(d)
            small = f"{100 * f['small_tile_frac']:.2f} %" if f["small_tile_frac"] is not None else "-"
            lines.append(f"{t:16s} zero {100 * f['zero_frac']:6.2f} %  < step8/2 {100 * f['below_half_step8_frac']:6.2f} %  "
                         f"< step4/2 {100 * f['below_half_step4_frac']:6.2f} %  small tiles {small} of {f['tiles']}")
        with open(self.out_report.get_path(), "w") as f:
            f.write("\n".join(lines) + "\n")
        self.out_stats.set(summary)

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for t, norms in sorted(tile_norms_by_type.items()):
            v = torch.cat(norms).clamp_min(1e-12).log10().numpy()
            ax.hist(v, bins=60, range=(math.floor(v.min()), math.ceil(v.max())), histtype="step", label=f"{t} ({len(v)})")
        ax.set_xlabel(f"log10 ||W_tile||_F ({ts}x{ts})")
        ax.set_ylabel("tiles")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(self.out_plot.get_path(), dpi=120)

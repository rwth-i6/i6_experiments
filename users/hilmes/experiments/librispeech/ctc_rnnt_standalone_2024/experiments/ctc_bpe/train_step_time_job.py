"""
Train-step timing of a finished ReturnnTrainingJob from its MiniReturnn logs (fast_frontend study, 2026-10-16).
Reads <job>/engine/*.1 (one file per HPC chain segment; log.run.1 is only the last one) and parses
"train epoch E, step:N, step time: X, total time: Y" lines. Sub-epochs <= exclude_epochs (compile warm-up) are dropped.
"""

import glob
import json
import os
import re

import numpy as np
from sisyphus import Job, Task, tk

_STEP_RE = re.compile(r"train epoch (\d+), step:(\d+), step time: ([\d.]+), total time: ([\d.]+)")
_GPU_RE = re.compile(r"Using gpu device \d+: (.*)")


def parse_train_logs(job_dir: str, exclude_epochs: int = 1) -> dict:
    """timing stats of one training job dir (see module docstring)"""
    files = sorted(glob.glob(os.path.join(job_dir, "engine", "*.1")))
    total, step, gpus, epochs, total_all = [], [], set(), set(), 0.0
    for fn in files:
        with open(fn, errors="replace") as f:
            for line in f:
                m = _STEP_RE.search(line)
                if m:
                    total_all += float(m.group(4))
                    if int(m.group(1)) > exclude_epochs:
                        epochs.add(int(m.group(1)))
                        step.append(float(m.group(3)))
                        total.append(float(m.group(4)))
                    continue
                g = _GPU_RE.search(line)
                if g:
                    gpus.add(g.group(1).strip())
    stats = {
        "job_dir": job_dir,
        "log_files": [os.path.basename(f) for f in files],
        "exclude_epochs": exclude_epochs,
        "num_steps": len(total),
        "num_epochs": len(epochs),
        "median_total_ms": float(np.median(total) * 1000) if total else None,
        "median_step_ms": float(np.median(step) * 1000) if step else None,
        "mean_total_ms": float(np.mean(total) * 1000) if total else None,
        "train_step_hours_all_epochs": total_all / 3600,
        "gpus": sorted(gpus),
    }
    return stats


class TrainStepTimeJob(Job):
    """out_stats: json with median ms/step (total time = step incl. data wait, and step time), steps, hours, GPUs"""

    def __init__(self, learning_rates: tk.Path, exclude_epochs: int = 1):
        """
        :param learning_rates: train_job.out_learning_rates (only used to locate the job dir + wait for the training)
        :param exclude_epochs: drop sub-epochs 1..exclude_epochs
        """
        self.learning_rates = learning_rates
        self.exclude_epochs = exclude_epochs
        self.out_stats = self.output_path("stats.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        job_dir = os.path.dirname(os.path.dirname(self.learning_rates.get_path()))
        stats = parse_train_logs(job_dir, self.exclude_epochs)
        with open(self.out_stats.get_path(), "w") as f:
            json.dump(stats, f, indent=1)

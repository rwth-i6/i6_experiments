"""A resubmitted task gets the recipe's CURRENT rqmt; its time never shrinks and doubles after a timeout.

``settings.py:update_engine_rqmt`` decides the rqmt of every task sisyphus resubmits after an interruption
(preemption, walltime, scancel). Until 2026-12-03 it overwrote the recipe's rqmt with the interrupted run's requested
resources, so an edit to mem / cpu / gpu / time never reached the resubmission, also not after a ``scancel``
(review B-6). This guard drives the real caller chain: sisyphus ``EngineBase.get_rqmt`` (merge with the submit
history) -> the real ``Task.update_rqmt`` (reads the usage file the worker writes) -> the settings hook ->
``check_engine_limits``, with the REAL settings.py loaded through ``sisyphus.global_settings``.

What would go wrong without this guard:
  * a recipe mem / cpu / gpu edit is reverted on the resubmission (the old hook fails "recipe edit applies")
  * a recipe walltime raise is reverted (old hook fails "time raise applies")
  * a run SLURM killed at its walltime (sacct TIMEOUT) whose usage file is older than the last 6 min comes back
    with the same walltime and times out again (old hook fails "sacct TIMEOUT doubles")
  * the hook renames its first parameter: every resubmission raises inside the manager's submit loop
  * a multi-node RL run (``RLFinetuneV2(nodes=2)``: sisyphus's ``multi_node_slots``, rl_distributed.md P5) is not
    submitted as 2 nodes of 4 GPUs each (the real engine's ``options``), or loses its nodes on a resubmission, or keeps
    them after the recipe went back to one node (the interrupted run's ``requested_resources`` carry the old count;
    pre-P5 hook), or its start-estimate probe asks SLURM about a 1-node job (pre-P5 ``_estimated_start``)
``--settings PATH`` loads another settings file (e.g. the pre-fix one) to show this guard can fail. ``--live`` also asks
this cluster's SLURM (``sbatch --test-only``) whether it grants the 2-node submission as composed. ``--setup DIR``: the
setup whose ``recipe/`` to import (default: the one holding this file).

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/graph_hashing/check_update_engine_rqmt.py
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--setup", type=Path)
ap.add_argument("--settings")
ap.add_argument("--live", action="store_true", help="also ask this cluster's sbatch --test-only")
ap.add_argument("--multi-node-only", action="store_true", help="only the multi-node checks (any cluster's settings)")
args = ap.parse_args()
SETUP = (args.setup or next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())).absolute()
args.settings = args.settings or str(SETUP / "settings.py")
os.environ["SIS_GLOBAL_SETTINGS_FILE"] = os.path.abspath(args.settings)
os.environ.setdefault("CUDA_HOME", "/usr")
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
# Job paths (and the usage files written below) go to a throwaway dir, never the setup's work/.
_tmp = tempfile.TemporaryDirectory(prefix="check_update_engine_rqmt_")
os.chdir(_tmp.name)

from sisyphus import global_settings as gs  # noqa: E402  (loads --settings)
from sisyphus.engine import EngineBase  # noqa: E402
from sisyphus.job import Job  # noqa: E402
from sisyphus.task import Task  # noqa: E402

gs.GPU_PARTITION_BY_START = False  # no live `sbatch --test-only` probes: routing by the static rules only
gs.GPU_PARTITION_PINS = {}
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(name)


class _Train(Job):
    def __init__(self, tag, rqmt):
        self.tag = tag
        self.rqmt_ = rqmt

    def tasks(self):
        yield Task("run", rqmt=self.rqmt_, resume="run")

    def run(self):
        pass


class _Engine(EngineBase):
    """The real ``EngineBase.get_rqmt``; only the submit history and sacct's answer are supplied."""

    def __init__(self, history, termination):
        self.history, self.termination = history, termination

    def get_default_rqmt(self, task):
        return {"cpu": 1, "mem": 4, "time": 1}

    def get_submit_history(self, task):
        return {1: list(self.history)}

    def get_task_termination_info(self, task, task_id, submit_info):
        return dict(self.termination)


_n = [0]


def resubmit(recipe, submitted, used_time, termination=None):
    """The rqmt sisyphus would submit task 1 with now. ``submitted``: earlier submissions (the last one is the
    interrupted run, whose worker wrote ``requested_resources`` = what it was submitted with)."""
    _n[0] += 1
    job = _Train(f"case{_n[0]}", dict(recipe))
    task = job._sis_tasks()[0]
    usage = task.get_process_logging_path(1)
    os.makedirs(os.path.dirname(usage), exist_ok=True)
    with open(usage, "w") as f:
        f.write(repr({"used_time": used_time, "max": {"rss": 1.0}, "out_of_memory": False,
                      "requested_resources": dict(submitted[-1])}))  # fmt: skip
    return _Engine(submitted, termination or {}).get_rqmt(task, 1, update=True)


def routed(rqmt, cpus=4, gpus=1, mem=64.0, time=8.0, extra=None):
    """A submission as check_engine_limits produced it (stale routing flags included)."""
    out = {"cpu": cpus, "gpu": gpus, "mem": mem, "time": time, **(extra or {})}
    out["sbatch_args"] = ["-p", "c25g", "-A", "p0000000", "-x", "n_old"]
    return out


def multi_node() -> None:
    """Multi-node (rl_distributed.md P5): ``RLFinetuneV2(nodes=2)`` asks sisyphus's own ``multi_node_slots``, gpu /
    cpu / mem per node. Cluster-agnostic (``--multi-node-only`` runs just these, e.g. with JSC's settings)."""
    multi = {"cpu": 8, "gpu": 4, "mem": 160, "time": 11, "gpu_mem_gb": 80, "multi_node_slots": 2}
    single = {k: v for k, v in multi.items() if k != "multi_node_slots"}
    slurm = gs.engine().engines["long"]  # this settings file's own engine: its options() are the sbatch flags
    fresh = _Engine([], {}).get_rqmt(_Train("multi_fresh", dict(multi))._sis_tasks()[0], 1, update=True)
    opts = slurm.options(fresh)
    check("2 nodes: --nodes=2 --ntasks=2 (one task per node)", "--nodes=2" in opts and "--ntasks=2" in opts, opts)
    check("2 nodes: 4 GPUs on each", "--gres=gpu:4" in opts and "--ntasks-per-node=1" not in opts, opts)
    two = routed(single, cpus=8, gpus=4, mem=160.0, time=11.0, extra={"multi_node_slots": 2})  # the interrupted run
    got = resubmit(multi, [two], used_time=2.0)
    check("2 nodes: a resubmission keeps them", got.get("multi_node_slots") == 2, got)
    got = resubmit(single, [two], used_time=2.0)
    check("recipe back to 1 node: the resubmission asks for 1", got.get("multi_node_slots", 1) == 1 and
          "--nodes=2" not in slurm.options(got), got)  # fmt: skip
    if hasattr(gs, "_estimated_start"):  # the start-estimate probe asks slurm about the job's real shape
        import subprocess

        probes, real_run = [], subprocess.run

        def fake_run(cmd, **kw):
            if cmd[:2] != ["sbatch", "--test-only"]:
                return real_run(cmd, **kw)
            probes.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "", "sbatch: Job 1 to start at 2030-01-01T00:00:00 using 1 node")

        subprocess.run = fake_run
        gs._start_cache.clear()
        try:
            part = next(iter(gs.GPU_PARTITIONS))
            gs._estimated_start(part, dict(multi))
            gs._estimated_start(part, dict(single))
        finally:
            subprocess.run = real_run
        check("start probe: the 2-node shape asks for 2 nodes, the 1-node one for 1 (own cache keys)",
              len(probes) == 2 and "--nodes=2" in probes[0] and "--nodes=2" not in probes[1], probes)  # fmt: skip
    if args.live:  # this cluster's scheduler on the composed submission (partition, account, exclusions included)
        import subprocess

        live = _Engine([], {}).get_rqmt(_Train("multi_live", dict(multi))._sis_tasks()[0], 1, update=True)
        cmd = ["sbatch", "--test-only", *slurm.options(live), "--wrap", "true"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        reply = " ".join((out.stderr + out.stdout).split())
        ok = out.returncode == 0 and "to start at" in reply
        check("live: SLURM grants the 2-node submission", ok, f"{cmd}: {reply}")
        print(f"[live] {' '.join(cmd)}\n[live] {reply}")


def finish() -> None:
    if FAILS:
        raise SystemExit(f"FAIL: {len(FAILS)} check(s): {FAILS}")
    print("\nALL CHECKS PASSED")


if args.multi_node_only:
    multi_node()
    finish()
    sys.exit(0)

R = {"cpu": 4, "gpu": 1, "mem": 64, "time": 8}
S = routed(R)

got = resubmit(dict(R, cpu=8, gpu=2, mem=128), [S], used_time=3.0)
check("recipe mem/cpu/gpu edit applies", (got["cpu"], got["gpu"], got["mem"]) == (8, 2, 128.0), got)
check("  ... time kept when not out of time", got["time"] == 8.0, got)

got = resubmit(dict(R, time=20), [S], used_time=3.0)
check("recipe time raise applies", got["time"] == 20.0, got)

got = resubmit(dict(R, time=4), [S], used_time=3.0)
check("recipe time cut: the previous request stays", got["time"] == 8.0, got)

got = resubmit(R, [S], used_time=7.95)
check("usage file near the limit doubles time", got["time"] == 16.0, got)

got = resubmit(R, [S], used_time=7.0, termination={"out_of_time": True})
check("sacct TIMEOUT doubles time", got["time"] == 16.0, got)

got = resubmit(R, [S], used_time=7.95, termination={"out_of_memory": True})
check("memory is never doubled", got["mem"] == 64.0 and got["time"] == 16.0, got)

got = resubmit(R, [S, routed(R, time=16.0)], used_time=2.0)
check("a doubled time survives the next resubmission", got["time"] == 16.0, got)

got = resubmit(dict(R, time=20), [S, routed(R, time=16.0)], used_time=15.95)
check("doubling starts from the previous request", got["time"] == 32.0, got)

got = resubmit(dict(R, time=30), [S], used_time=7.95)  # the 8 h run timed out; the recipe was raised to 30 h
check("recipe raise beats the doubled request", got["time"] == 30.0, got)

# A self-resuming RL job that runs into its walltime on purpose (Haru IWSLT RL: 23 h asked, ~30 h needed). The old hook
# doubled it too (RLFinetuneV2 submit logs 2026-12: 23 -> 46 -> 72 h); the doubling never passes the partition cap.
R23 = dict(R, time=23)
got = resubmit(R23, [routed(R23, time=23.0)], used_time=22.98)
cap = max(p["max_time_h"] for p in gs.GPU_PARTITIONS.values())
check("23 h job that timed out: 46 h, within the partition cap", got["time"] == min(46.0, cap) <= cap, got)
got = resubmit(R23, [routed(R23, time=23.0), routed(R23, time=46.0)], used_time=45.98)
check("46 h job that timed out again: capped at the longest partition walltime", got["time"] == min(92.0, cap), got)
_saved = {k: dict(v) for k, v in gs.GPU_PARTITIONS.items()}
for v in gs.GPU_PARTITIONS.values():
    v["max_time_h"] = 24  # a cluster whose partitions all stop at 24 h
try:
    got = resubmit(R23, [routed(R23, time=23.0)], used_time=22.98)
    check("doubling stops at a 24 h partition cap (not 46 h)", got["time"] == 24.0, got)
finally:
    for k, v in _saved.items():
        gs.GPU_PARTITIONS[k].update(v)
got = resubmit(dict(R23, gpu_mem_gb=90), [routed(R23, time=23.0)], used_time=22.98)
check(
    "the cap follows the partitions a requirement allows (90 GB -> c23g)",
    got["time"] == min(46.0, gs.GPU_PARTITIONS["c23g"]["max_time_h"]),
    got,
)

got = resubmit(R, [S], used_time=1.0)
check("unchanged recipe: same rqmt as the interrupted run", {k: got[k] for k in R} == {k: float(v) if k in
      ("mem", "time") else v for k, v in R.items()}, got)  # fmt: skip

# The cluster-facing keys: routing is rebuilt from the current settings, the stale flags are not kept.
args_ = got["sbatch_args"]
check("one -p / -A / -x after a resubmission", all(args_.count(f) == 1 for f in ("-p", "-A", "-x")), args_)
check("stale node exclusion replaced", args_[args_.index("-x") + 1] == ",".join(gs.BROKEN_NODES), args_)
check("stale account replaced", args_[args_.index("-A") + 1] == gs.GPU_ACCOUNT, args_)
got = resubmit(dict(R, gpu_mem_gb=90), [routed(R)], used_time=1.0)
check("a requirement key still routes (gpu_mem_gb 90 -> c23g)", got["sbatch_args"][1] == "c23g", got["sbatch_args"])

multi_node()

# The calling convention: sisyphus passes last_rqmt= by keyword; the legacy initial_rqmt= keeps working.
try:
    out = gs.update_engine_rqmt(initial_rqmt={"time": 2, "mem": 4}, last_usage={"used_time": 0.5})
    check("legacy initial_rqmt= accepted", out["time"] == 2, out)
except TypeError as e:
    check("legacy initial_rqmt= accepted", False, e)

finish()

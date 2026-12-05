"""A task routed to the "short" engine (LocalEngine on the login node) can always start there.

LocalEngine starts a task only when its free cpus reach the request. A request above the engine's total never
does: the task waits forever and holds up every job that needs its output, with no error anywhere. Hit on
2026-12-01: prefix_lm's ``BuildInstructDatasetJob`` asks for 6 cpus, the engine has 4, and the IWSLT RL run
waited on it for hours. ``settings.py``'s ``check_engine_limits`` clamps the request; this guard drives the REAL
``check_engine_limits`` and the REAL ``engine()`` (``sisyphus.global_settings`` loads the setup's settings.py):
  * a short task asking for more cpus than the engine has -> clamped, and a fresh engine has room for it
  * a short task within the limit, and a long (SLURM) task asking for many cpus -> left unchanged

``--settings PATH`` loads another settings file (e.g. a backup) to show this guard can fail.

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/job_env/check_local_engine_fit.py
"""

import argparse
import os
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(name)


class FakeTask:
    """What check_engine_limits reads from a task (it guards every lookup itself)."""

    def __init__(self):
        self._job = None

    def name(self):
        return "run"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", help="settings file to check instead of the setup's settings.py")
    a = ap.parse_args()
    if a.settings:
        os.environ["SIS_GLOBAL_SETTINGS_FILE"] = os.path.abspath(a.settings)
    from sisyphus import global_settings as gs

    local = gs.engine().engines["short"]
    max_cpu = local.max_resources["cpu"]

    def limited(**rqmt):
        return gs.check_engine_limits(dict(rqmt), FakeTask())

    big = limited(cpu=max_cpu + 2, mem=32.0, time=48, engine="short")
    check(f"short task asking {max_cpu + 2} cpus clamped to {max_cpu}", big["cpu"] <= max_cpu, big["cpu"])
    check("a fresh short engine has room for it", local.enough_free_resources(big), big)
    small = limited(cpu=1, mem=4.0, time=1, engine="short")
    check("short task within the limit unchanged", small["cpu"] == 1, small["cpu"])
    slurm = limited(cpu=max_cpu + 8, mem=64.0, time=4, engine="long")
    check("long task cpus unchanged", slurm["cpu"] == max_cpu + 8, slurm["cpu"])
    print("FAILED: " + ", ".join(FAILS) if FAILS else "all checks passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

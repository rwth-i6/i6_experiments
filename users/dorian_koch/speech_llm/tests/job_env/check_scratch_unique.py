"""Guard: ``node_local_scratch`` never hands two jobs (or two calls of one job) the same dir.

On 2026-12-26 ten FDBUpstreamScore mini_tasks failed on the login node: there ``$TMPDIR`` is ONE dir shared by every
job the manager runs locally, and ``node_local_scratch(f"fdb_upstream_score_{task}", fresh=True)`` was
``$TMPDIR/<name>``, so the jobs of one task for different models wiped each other's scratch (``FileExistsError``,
missing files, ``ZeroDivisionError``). Fix: inside SLURM a fresh ``mkdtemp`` dir under ``$TMPDIR`` per call; outside
SLURM the job-dir path (per job; ``$TMPDIR`` there is shared and never cleaned).

Drives the real ``lib.scratch.node_local_scratch`` with one shared ``$TMPDIR`` and two job work dirs as the cwd:
  1. inside SLURM: two jobs with the same ``name`` and ``fresh=True`` get disjoint, empty dirs under ``$TMPDIR``; the
     first job's file survives the second call;
  2. inside SLURM, one job calling twice with the same name: two disjoint dirs;
  3. outside SLURM (login node): each job's dir is under its own work dir, nothing under the shared ``$TMPDIR``;
  4. inside SLURM with ``$TMPDIR`` refused by ``usable_scratch`` (tmpfs / < 20 GiB free): the job's work dir, per job.
``usable_scratch`` is pinned (True for 1-2), so the result does not depend on the host's ``/tmp``.
CAN FAIL: ``--mutant fixed_name`` (``$TMPDIR/<name>``, the 2026-12-26 code) fails 1 and 2; ``--mutant login_tmpdir``
(``$TMPDIR`` also outside SLURM) fails 3.

    .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/job_env/check_scratch_unique.py
"""

import argparse
import contextlib
import os
import sys
import tempfile
from pathlib import Path

SETUP = os.getcwd()
sys.path[:0] = [f"{SETUP}/recipe", f"{SETUP}/recipe/sisyphus"]
sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib
from _guardlib import patched, source_mutant  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.lib import scratch  # noqa: E402

MUTANTS = {
    "fixed_name": (
        scratch,
        "node_local_scratch",
        'return Path(tempfile.mkdtemp(prefix=f"{name}.", dir=base))',
        "return fresh_scratch(Path(base) / name)",
    ),
    "login_tmpdir": (
        scratch,
        "node_local_scratch",
        'base = os.environ.get("TMPDIR") if os.environ.get("SLURM_JOB_ID") else None',
        'base = os.environ.get("TMPDIR")',
    ),
}
NAME = "fdb_upstream_score_candor_pause_handling"  # the name both failing jobs used


def in_job(work: Path, **kw) -> Path:
    """``node_local_scratch`` as a task with cwd ``work`` (sisyphus runs a task in its job's work dir) calls it."""
    cwd = os.getcwd()
    os.chdir(work)
    try:
        return scratch.node_local_scratch(NAME, **kw)
    finally:
        os.chdir(cwd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=sorted(MUTANTS))
    args = p.parse_args()
    fails = []
    mutation = source_mutant(*MUTANTS[args.mutant]) if args.mutant else contextlib.nullcontext()
    with mutation, tempfile.TemporaryDirectory(prefix="check_scratch_unique.") as d:
        root = Path(d)
        shared = root / "login_tmpdir"  # stands in for the one $TMPDIR every job shares
        jobs = [root / f"job{k}" / "work" for k in (1, 2)]
        for x in (shared, *jobs):
            x.mkdir(parents=True)
        env = {k: os.environ.get(k) for k in ("TMPDIR", "SLURM_JOB_ID")}
        os.environ["TMPDIR"] = str(shared)
        try:
            with patched(scratch, "usable_scratch", lambda path: True):
                # 1. two jobs, same name, fresh, inside SLURM
                os.environ["SLURM_JOB_ID"] = "4242"
                a = in_job(jobs[0], fresh=True)
                (a / "marker").write_text("job1")
                b = in_job(jobs[1], fresh=True)
                if a == b:
                    fails.append(f"1: both jobs got {a}")
                if not (a / "marker").is_file():
                    fails.append(f"1: the second job's call wiped the first job's scratch {a}")
                if any(b.iterdir()):
                    fails.append(f"1: the second job's dir is not empty: {sorted(x.name for x in b.iterdir())}")
                if not (a.is_relative_to(shared) and b.is_relative_to(shared)):
                    fails.append(f"1: inside SLURM not under $TMPDIR: {a}, {b}")
                # 2. one job, same name twice
                c = in_job(jobs[0])
                if c in (a, b):
                    fails.append(f"2: the job's second call reused {c}")
                # 3. outside SLURM: the job dir, never the shared $TMPDIR
                del os.environ["SLURM_JOB_ID"]
                left = set(shared.iterdir())
                got = [in_job(w, fresh=True) for w in jobs]
                for w, g in zip(jobs, got):
                    if not g.is_relative_to(w):
                        fails.append(f"3: outside SLURM the scratch {g} is not under the job's work dir {w}")
                if set(shared.iterdir()) != left:
                    fails.append(
                        f"3: outside SLURM it wrote into the shared $TMPDIR: {sorted(set(shared.iterdir()) - left)}"
                    )
            # 4. inside SLURM, $TMPDIR refused (tmpfs / small): the helper falls back to the job's work dir
            os.environ["SLURM_JOB_ID"] = "4242"
            with patched(scratch, "usable_scratch", lambda path: False):
                refused = [in_job(w, fresh=True) for w in jobs]
            for w, r in zip(jobs, refused):
                if not r.is_relative_to(w):
                    fails.append(f"4: with $TMPDIR refused the scratch {r} is not under the job's work dir {w}")
            if refused[0] == refused[1]:
                fails.append(f"4: both jobs got {refused[0]}")
            del os.environ["SLURM_JOB_ID"]
            print(f"slurm: {a.relative_to(root)}, {b.relative_to(root)}, {c.relative_to(root)}; login: "
                  f"{[str(g.relative_to(root)) for g in got]}")  # fmt: skip
        finally:
            for k, v in env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    if fails:
        sys.exit("FAILED:\n  " + "\n  ".join(fails))
    print("check_scratch_unique: every job and every call gets its own scratch dir")


if __name__ == "__main__":
    main()

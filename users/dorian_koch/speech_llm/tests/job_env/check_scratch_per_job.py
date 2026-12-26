"""Guard: ``lib.scratch.node_local_scratch`` is per job also outside SLURM (login node, mini_task).

There ``$TMPDIR`` is one dir for every job the manager runs locally: 7 ``FDBUpstreamScore`` jobs of the same task
wiped each other's scratch (2026-12-26). Can fail: ``--mutant shared_tmpdir`` (the old ``$TMPDIR`` lookup).

Run from the setup root: ``.venv/bin/python <this file>``; ``--mutant shared_tmpdir`` must fail.
"""

import argparse
import inspect
import os
import sys
import tempfile

sys.path[:0] = ["recipe", "recipe/sisyphus"]

from i6_experiments.users.dorian_koch.speech_llm.lib import scratch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mutant", choices=["shared_tmpdir"])
a = ap.parse_args()
fn = scratch.node_local_scratch
if a.mutant:
    src = inspect.getsource(fn).replace(
        'os.environ.get("TMPDIR") if os.environ.get("SLURM_JOB_ID") else None', 'os.environ.get("TMPDIR")'
    )
    ns = dict(vars(scratch))
    exec(src, ns)
    fn = ns["node_local_scratch"]

with tempfile.TemporaryDirectory() as tmp:
    shared, job_a, job_b = (os.path.join(tmp, n) for n in ("tmpdir", "job_a", "job_b"))
    for d in (shared, job_a, job_b):
        os.mkdir(d)
    os.environ.pop("SLURM_JOB_ID", None)
    os.environ["TMPDIR"] = shared
    got = []
    for job in (job_a, job_b):
        os.chdir(job)
        got.append(str(fn("fdb_upstream_score_x", fresh=True)))
    assert got[0] != got[1] and all(g.startswith(j) for g, j in zip(got, (job_a, job_b))), f"shared scratch: {got}"
    os.environ["SLURM_JOB_ID"] = "1"
    assert str(fn("x")).startswith(shared), "inside SLURM the node-local $TMPDIR is not used"
print("check_scratch_per_job: OK")

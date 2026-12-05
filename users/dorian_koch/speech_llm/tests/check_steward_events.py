"""The manager's job hooks write each steward event once.

``settings.py``'s ``on_job_failure`` runs for EVERY errored job on EVERY manager cycle (~10 s), so the steward's event
writer (``users/dorian_koch/misc/steward_events.py``) must deduplicate, or the steward floods the owning session.
Drives the REAL hooks (``sisyphus.global_settings`` loads the setup's settings.py) with a stand-in job whose dir is a
temp dir, the events written to a temp ``STEWARD_ROOT``. What would go wrong without this guard:
  * settings.py stops calling the writer (an edit drops the call, or the Zeyer handler raises first) -> no events,
    errored jobs sit in the manager with nobody told: the failure the steward exists for
  * the dedupe breaks -> one event per manager cycle (~360 an hour per errored job)
  * a rerun that errors again is NOT a new event (error mtime not in the key) -> the owner never hears of it
  * a writer exception reaches the manager -> the manager loop dies
  * a job rerun with --finished that finishes again is NOT a new event (finish keyed by state only) -> its owner
    never hears of the second finish; or the cleanup to finished.tar.gz (or the upgrade from the bare "finished" key)
    announces old finishes again
  * the event names the wrong log: an array job's task 10 fails and the event points at log.run.9 (a lexicographic
    sort), or at the last task's log instead of the failing task's
  * a test's stand-in job reaches the LIVE events dir: a wrapper imported ``steward_events`` before this file set
    ``STEWARD_ROOT`` (ROOT is read at import), so this guard's events went into the live setup (2026-12-05). This
    guard pins ``se.ROOT`` to its temp root after the import, and the writer refuses a job outside ``<root>/work``

Mutants (``--mutant``): ``no_dedupe`` (key changes every call), ``no_mtime`` (errors keyed by state only),
``no_finish_mtime`` (finishes keyed by state only), ``no_work_check`` (a job outside ``<root>/work`` is recorded),
``no_catch`` (a writer exception reaches the caller).

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_steward_events.py
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")
ROOT = tempfile.mkdtemp(prefix="steward_ev_")
os.environ["STEWARD_ROOT"] = ROOT

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(name)


class FakeJob:
    """What the hooks and the writer read from a Sisyphus Job."""

    def __init__(self, jid, work):
        self._id = jid
        self._dir = os.path.join(work, jid)
        os.makedirs(self._dir, exist_ok=True)

    def _sis_id(self):
        return self._id

    def _sis_path(self, path_type=None, *a, **k):
        return self._dir if path_type is None else os.path.join(self._dir, path_type)

    def get_aliases(self):
        return {"probe/steward_events"}

    def work_path(self):
        return os.path.join(self._dir, "work")


def lines():
    out = []
    for p in sorted(Path(ROOT, "steward_events").glob("????-??-??.jsonl")):
        out += [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    return out


def call(fn, job):
    try:
        fn(job)
        return None
    except Exception as e:  # noqa: BLE001 -- the stand-in job may upset the Zeyer handler; the writer must still run
        return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=["no_dedupe", "no_mtime", "no_finish_mtime", "no_work_check", "no_catch"])
    a = ap.parse_args()
    from sisyphus import global_settings as gs
    from i6_experiments.users.dorian_koch.misc import steward_events as se

    # the hooks call record() without root=, so record() uses se.ROOT; read at import, it is the live setup's if
    # something imported the module before this file set STEWARD_ROOT (a wrapper did, 2026-12-05)
    se.ROOT = ROOT
    if a.mutant == "no_dedupe":
        se._key = lambda job_dir, state: f"{state}@{time.time()}"
    elif a.mutant == "no_mtime":
        se._key = lambda job_dir, state: state
    elif a.mutant == "no_finish_mtime":
        real_key = se._key
        se._key = lambda job_dir, state: state if state == "finished" else real_key(job_dir, state)
    elif a.mutant == "no_work_check":
        se._in_work = lambda job_dir, root: True
    elif a.mutant == "no_catch":
        se.record = lambda job, state, *, root=None, log_task="run": se._record(
            job, state, root=root or se.ROOT, log_task=log_task
        )

    work = os.path.join(ROOT, "work")
    job = FakeJob("i6_experiments/users/x/Probe.abcdefABCDEF", work)
    Path(job._dir, "error.run.1").write_text("x")
    Path(job._dir, "log.run.1").write_text("boom")
    for _ in range(3):
        call(gs.on_job_failure, job)
    ev = lines()
    check("three manager cycles on one errored job -> one event", len(ev) == 1, len(ev))
    check(
        "the event names job, state, aliases and log",
        bool(ev)
        and ev[0]["job"] == job._id
        and ev[0]["state"] == "error"
        and ev[0]["aliases"] == ["probe/steward_events"]
        and ev[0]["log"].endswith("log.run.1"),
        ev[:1],
    )
    se._seen.clear()  # a new manager process: dedupe through the state file
    call(gs.on_job_failure, job)
    check("a restarted manager does not repeat it", len(lines()) == 1, len(lines()))
    time.sleep(1.1)
    Path(job._dir, "error.run.1").write_text("again")
    os.utime(Path(job._dir, "error.run.1"), (time.time() + 5, time.time() + 5))
    call(gs.on_job_failure, job)
    check("the rerun failing again is a new event", len(lines()) == 2, len(lines()))
    os.makedirs(os.path.join(job._dir, "output"), exist_ok=True)
    Path(job._dir, "finished").write_text("")
    call(gs.on_job_finished, job)
    call(gs.on_job_finished, job)
    st = [e["state"] for e in lines()]
    check("finished -> one finished event", st.count("finished") == 1, st)
    Path(job._dir, "finished.tar.gz").write_text("")
    os.utime(Path(job._dir, "finished.tar.gz"), (time.time() + 20, time.time() + 20))
    se._seen.clear()
    call(gs.on_job_finished, job)
    st = [e["state"] for e in lines()]
    check("the cleanup to finished.tar.gz is not a new finish", st.count("finished") == 1, st)
    os.utime(Path(job._dir, "finished"), (time.time() + 10, time.time() + 10))  # rerun --finished, finished again
    call(gs.on_job_finished, job)
    st = [e["state"] for e in lines()]
    check("a job rerun with --finished that finishes again -> a second finished event", st.count("finished") == 2, st)
    legacy = FakeJob("i6_experiments/users/x/Legacy.abcdefABCDEF", work)
    Path(legacy._dir, "finished").write_text("")
    sp = Path(ROOT, "steward_events", "state.json")
    stj = json.loads(sp.read_text())
    stj[legacy._id] = {"key": "finished", "t": time.time()}
    sp.write_text(json.dumps(stj))
    call(gs.on_job_finished, legacy)
    st = [e["job"] for e in lines() if e["state"] == "finished"]
    check("a finish recorded under the old bare key is not announced again", legacy._id not in st, st)
    # an array job: task 10 fails. Its log is log.run.10, not log.run.9 (a lexicographic sort), nor an older
    # attempt's log.run.10.error.01 (sisyphus renames a retried task's log so)
    arr = FakeJob("i6_experiments/users/x/Array.abcdefABCDEF", work)
    for i in range(1, 11):
        Path(arr._dir, f"log.run.{i}").write_text("ok")
    Path(arr._dir, "log.run.10.error.01").write_text("older attempt")
    Path(arr._dir, "error.run.10").write_text("x")
    call(gs.on_job_failure, arr)
    ev = [e for e in lines() if e["job"] == arr._id]
    check("an array job's failing task 10 -> the event names log.run.10", bool(ev) and ev[-1]["log"].endswith("/log.run.10"),
          ev[-1:])  # fmt: skip
    arr2 = FakeJob("i6_experiments/users/x/Array.zzzzzzABCDEF", work)
    for i in (1, 2, 3):
        Path(arr2._dir, f"log.run.{i}").write_text("ok")
    Path(arr2._dir, "error.run.2").write_text("x")
    call(gs.on_job_failure, arr2)
    ev = [e for e in lines() if e["job"] == arr2._id]
    check("task 2 of 3 fails -> the event names log.run.2 (the failing task's log)",
          bool(ev) and ev[-1]["log"].endswith("/log.run.2"), ev[-1:])  # fmt: skip
    arr3 = FakeJob("i6_experiments/users/x/Cfg.zzzzzzABCDEF", work)
    Path(arr3._dir, "log.write_config.1").write_text("boom")
    Path(arr3._dir, "error.write_config.1").write_text("x")
    call(gs.on_job_failure, arr3)
    ev = [e for e in lines() if e["job"] == arr3._id]
    check("a failure in another task (write_config) -> its log, not null",
          bool(ev) and (ev[-1]["log"] or "").endswith("/log.write_config.1"), ev[-1:])  # fmt: skip
    # the writer never raises: a root whose events dir cannot be made (a plain file in its place), the job in that
    # root's own work dir (so the write is attempted, not refused by the work-dir check)
    bad = tempfile.mkdtemp(prefix="steward_ev_bad_")
    Path(bad, "steward_events").write_text("")
    err = ok = None
    try:
        ok = se.record(
            FakeJob("i6_experiments/users/x/Probe.zzzzzzzzzzzz", os.path.join(bad, "work")), "error", root=bad
        )
    except Exception as e:  # noqa: BLE001
        err = e
    check("an unwritable events dir does not raise into the manager", err is None and ok is False, err)
    # the 2026-12-05 leak: the live root, a stand-in job in a temp work dir -> nothing written there
    live = tempfile.mkdtemp(prefix="steward_ev_live_")
    os.makedirs(os.path.join(live, "work"))
    leak = FakeJob("i6_experiments/users/x/Leak.abcdefABCDEF", work)
    Path(leak._dir, "error.run.1").write_text("x")
    ok = se.record(leak, "error", root=live)
    check("a job outside the root's work dir is not recorded there",
          ok is False and not os.path.exists(os.path.join(live, "steward_events")), (ok, os.listdir(live)))  # fmt: skip
    try:
        state = json.loads(Path(ROOT, "steward_events", "state.json").read_text())
    except OSError:
        state = {}
    check(
        "dedupe state holds one entry per job",
        # the probe job is cleaned up (finished.tar.gz), so the array jobs' writes pruned it
        sorted(state) == sorted([legacy._id, arr._id, arr2._id, arr3._id]),
        list(state),
    )
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}  (events dir {ROOT})")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

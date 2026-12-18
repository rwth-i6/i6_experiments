"""A crashed training child holds its allocation for a fix instead of failing (``lib/crash_hold.py``).

Drives the REAL ``finetune.launch_training`` with a stand-in job whose "venv python" is a fake that fails or succeeds
per attempt, the commands written to the job's control file as the steward's ``hold`` command writes them, the
``held`` event to a temp ``STEWARD_ROOT``. What would go wrong without this guard:
  * a fixed bug cannot be retried in the same allocation (``retry`` does not relaunch, or an ack does not extend)
  * nobody answers and the job holds the GPU forever instead of failing after the ack window
  * ``abort`` does not fail at once
  * a crash with too little allocation left still holds (SLURM then kills it: no error file, the error is lost)
  * a deadline runs past the allocation's end minus the margin (same loss: killed, not failed)
  * scancel / a time limit (a signal to the job's own process) is held instead of ending the job
  * the retries per allocation are not bounded
  * no ``held`` event reaches the steward (the owner is never paged)
  * a stop signal during the hold is ignored, and a later retry launches another child in a job being stopped
  * a malformed ack (``minutes="30m"``) fails the job instead of being ignored

Mutants (``--mutant``): ``no_remaining_check`` (any time left holds), ``no_remaining_cap`` (deadlines ignore the
allocation's end), ``no_signal_watch`` (a stop signal is not noticed), ``no_timeout`` (the deadline never fires),
``retry_aborts`` (retry fails like abort), ``no_retry_limit``, ``no_event``, ``hold_ignores_stop`` (a signal during
the hold is not noticed), ``strict_minutes`` (a malformed ack raises).

Run from the setup root (~15 s):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/training/check_crash_hold.py
"""

import argparse
import atexit
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Callable

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")
ROOT = tempfile.mkdtemp(prefix="crash_hold_")
atexit.register(shutil.rmtree, ROOT, ignore_errors=True)
os.environ["STEWARD_ROOT"] = ROOT

if TYPE_CHECKING:
    from i6_experiments.users.dorian_koch.speech_llm.lib.crash_hold import HoldPolicy

FAILS = []


def check(name: str, ok: bool, detail: object = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(name)


class FakeJob:
    """What launch_training, the hold and the event writer read from a training job."""

    def __init__(self, name: str, fake_py: str):
        self._id = f"crash_hold_probe/CrashHoldProbe.{name:_<12.12}"
        self._dir = os.path.join(ROOT, "work", self._id)
        os.makedirs(self._dir)
        self.venv_python_path = SimpleNamespace(get=lambda: fake_py)
        self.out_config = SimpleNamespace(get=lambda: os.path.join(self._dir, "config.yaml"))
        self.rqmt = {"gpu": 1}

    def _sis_id(self) -> str:
        return self._id

    def _sis_path(self, path_type: str | None = None, task_id: int | None = None, abspath: bool = False) -> str:
        return self._dir if path_type is None else os.path.join(self._dir, path_type)

    def get_aliases(self) -> set[str]:
        return {"probe/crash_hold"}


def hold_state(job: FakeJob) -> dict:
    try:
        return json.loads(Path(job._dir, "hold.json").read_text())
    except (OSError, ValueError):
        return {}


def send(job: FakeJob, action: str, minutes: float | str | None = None) -> None:
    """Write a command as ``steward_remote.py hold`` does (the current hold's id, a fresh command id)."""
    ctl = {"hold_id": hold_state(job)["hold_id"], "id": uuid.uuid4().hex, "action": action, "minutes": minutes}
    tmp = Path(job._dir, "hold.control.json.tmp")
    tmp.write_text(json.dumps(ctl))
    os.replace(tmp, Path(job._dir, "hold.control.json"))


def wait_state(job: FakeJob, states: set[str], timeout: float = 20) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if hold_state(job).get("state") in states:
            return True
        time.sleep(0.1)
    return False


def held_events(job: FakeJob) -> list[dict]:
    out = []
    for p in Path(ROOT, "steward_events").glob("*.jsonl"):
        out += [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    return [e for e in out if e["job"] == job._id and e["state"] == "held"]


def run_case(
    name: str, plan: list[str], policy: "HoldPolicy", driver: Callable[[FakeJob], None] | None = None
) -> tuple[int | None, float, FakeJob]:
    """(raised exit code or None, seconds, job): launch_training on a fake child following ``plan``; ``driver(job)``
    runs in a thread meanwhile (the owner's commands)."""
    # the fake child: attempt n (counted in $FAKE_DIR/count) does what line n of $FAKE_DIR/plan says
    fake_child = """#!/bin/bash
n=$(( $(cat "$FAKE_DIR/count" 2>/dev/null || echo 0) + 1 )); echo $n > "$FAKE_DIR/count"
act=$(sed -n "${n}p" "$FAKE_DIR/plan")
echo "fake child attempt $n: $act"
case "$act" in
  ok) exit 0 ;;
  killparent) kill -TERM $PPID; sleep 1; exit 1 ;;
  *) exit 3 ;;
esac
"""
    fake_dir = tempfile.mkdtemp(prefix="fake_", dir=ROOT)
    fake_py = os.path.join(fake_dir, "python")
    Path(fake_py).write_text(fake_child)
    os.chmod(fake_py, 0o755)
    Path(fake_dir, "plan").write_text("\n".join(plan) + "\n")
    os.environ["FAKE_DIR"] = fake_dir
    job = FakeJob(name, fake_py)
    th = threading.Thread(target=driver, args=(job,), daemon=True) if driver else None
    if th:
        th.start()
    t0, rc = time.time(), None
    try:
        adapter = SimpleNamespace(name="probe", launcher_module="probe.launcher", pythonpath_package="json")
        launch_training(job, adapter, hold=policy)
    except subprocess.CalledProcessError as e:
        rc = e.returncode
    if th:
        th.join(30)
    job.attempts = int(Path(fake_dir, "count").read_text())
    return rc, time.time() - t0, job


def main() -> None:
    global launch_training
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mutant",
        choices=[
            "no_remaining_check",
            "no_remaining_cap",
            "no_signal_watch",
            "no_timeout",
            "retry_aborts",
            "no_retry_limit",
            "no_event",
            "hold_ignores_stop",
            "strict_minutes",
        ],
    )
    a = ap.parse_args()

    from i6_experiments.users.dorian_koch.misc import steward_events as se
    from i6_experiments.users.dorian_koch.speech_llm import finetune
    from i6_experiments.users.dorian_koch.speech_llm.lib import crash_hold as ch

    se.ROOT = ROOT  # pinned after the import: never the live events dir
    launch_training = finetune.launch_training
    apply_mutant(a.mutant, ch, se)

    def pol(**kw: object) -> "HoldPolicy":
        base = dict(  # noqa: C408 (keyword form reads as the policy fields)
            ack_timeout_s=3,
            poll_s=0.2,
            remaining_s=lambda: 10 * 3600,
            preempted=lambda: False,
            events_root=ROOT,
            end_margin_s=300,
            min_remaining_s=1200,
        )
        return ch.HoldPolicy(**{**base, **kw})

    # 1. ack -> retry: the fixed child succeeds in the same allocation
    seen = {}

    def ack_then_retry(job: FakeJob) -> None:
        if not wait_state(job, {"holding"}):
            return
        seen["deadline0"] = hold_state(job)["deadline"]
        send(job, "ack", minutes=30)
        wait_state(job, {"acked"}, 10)
        seen["deadline1"] = hold_state(job).get("deadline")
        send(job, "retry")

    rc, secs, job = run_case("ackretry", ["fail", "ok"], pol(), ack_then_retry)
    check("ack -> retry: training succeeds after one relaunch", rc is None and job.attempts == 2, (rc, job.attempts))
    check("ack extends the deadline", seen.get("deadline1", "") > seen.get("deadline0", "~"), seen)
    check("held state resolved after the successful retry", hold_state(job).get("state") == "resolved", hold_state(job))
    ev = held_events(job)  # read after the run: the event is appended after hold.json is written
    check(
        "one held event with the hold's deadline and exit code",
        len(ev) == 1 and ev[0]["hold"]["exit_code"] == 3 and ev[0]["hold"]["deadline"] == seen.get("deadline0"),
        ev,
    )

    # 2. nobody answers: fail with the original error after the ack window
    def stopper(job: FakeJob) -> None:  # only so a mutant cannot hang the guard: abort a hold still open after 25 s
        t0 = time.time()
        while time.time() - t0 < 25:
            if hold_state(job).get("state") in ("timeout", "aborted"):
                return
            time.sleep(0.2)
        if hold_state(job).get("state") in ("holding", "acked"):
            send(job, "abort")

    rc, secs, job = run_case("timeout", ["fail"], pol(), stopper)
    check(
        "no ack: original error after the ack window",
        rc == 3 and 2.5 < secs < 12 and hold_state(job).get("state") == "timeout",
        (rc, round(secs, 1), hold_state(job).get("state")),
    )

    # 3. abort fails at once
    def abort(job: FakeJob) -> None:
        if wait_state(job, {"holding"}):
            send(job, "abort")

    rc, secs, job = run_case("abort", ["fail"], pol(ack_timeout_s=60), abort)
    check(
        "abort: fails at once",
        rc == 3 and secs < 10 and hold_state(job).get("state") == "aborted",
        (rc, round(secs, 1), hold_state(job).get("state")),
    )

    # 4. too little allocation left: fail at once, no hold
    rc, secs, job = run_case("littletime", ["fail"], pol(remaining_s=lambda: 10 * 60))
    check(
        "< 20 min left: no hold, fails at once",
        rc == 3 and secs < 10 and not hold_state(job),
        (rc, round(secs, 1), hold_state(job)),
    )

    # 5. deadlines end before the allocation does (remaining 25 min, margin 5: cap 20 min = 1200 s)
    def ack_long(job: FakeJob) -> None:
        if not wait_state(job, {"holding"}):
            return
        seen["since"], seen["dl0"] = hold_state(job)["since"], hold_state(job)["deadline"]
        send(job, "ack", minutes=600)
        wait_state(job, {"acked"}, 10)
        seen["dl1"] = hold_state(job).get("deadline")
        send(job, "abort")

    def iso_s(x: str) -> float:
        return time.mktime(time.strptime(x, "%Y-%m-%dT%H:%M:%S"))

    seen.clear()
    rc, secs, job = run_case("capped", ["fail"], pol(ack_timeout_s=3600, remaining_s=lambda: 25 * 60), ack_long)
    ok = "dl1" in seen and seen["dl1"] and iso_s(seen["dl1"]) - iso_s(seen["since"]) <= 1200 + 2
    check("ack capped at the allocation's end minus the margin", ok and rc == 3, seen)
    ok0 = "dl0" in seen and iso_s(seen["dl0"]) - iso_s(seen["since"]) <= 1200 + 2
    check("first deadline capped at the allocation's end minus the margin", ok0, seen)

    # 6. a stop signal to the job's own process (scancel, time limit): never held
    old = signal.signal(signal.SIGTERM, lambda *_: None)  # the guard survives; the job sees it was signalled
    try:
        rc, secs, job = run_case("signal", ["killparent"], pol())
    finally:
        signal.signal(signal.SIGTERM, old)
    check(
        "SIGTERM to the job: no hold, fails at once",
        rc == 1 and secs < 10 and not hold_state(job),
        (rc, round(secs, 1), hold_state(job)),
    )

    # 8. a stop signal DURING the hold fails at once; a retry sent after it never relaunches
    def signal_then_retry(job: FakeJob) -> None:
        if wait_state(job, {"holding"}):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.5)
            send(job, "retry")

    old = signal.signal(signal.SIGTERM, lambda *_: None)
    try:
        rc, secs, job = run_case("sighold", ["fail", "ok"], pol(ack_timeout_s=60), signal_then_retry)
    finally:
        signal.signal(signal.SIGTERM, old)
    check(
        "SIGTERM during the hold: fails at once, no relaunch",
        rc == 3 and job.attempts == 1 and secs < 15 and hold_state(job).get("state") == "stopped",
        (rc, job.attempts, round(secs, 1), hold_state(job).get("state")),
    )

    # 9. a malformed ack is ignored (logged), the hold goes on and takes the next command
    def bad_ack(job: FakeJob) -> None:
        if wait_state(job, {"holding"}):
            send(job, "ack", minutes="30m")
            time.sleep(1)
            seen["after_bad"] = hold_state(job).get("state")
            send(job, "abort")

    seen.clear()
    rc, secs, job = run_case("badack", ["fail"], pol(ack_timeout_s=60), bad_ack)
    check(
        "malformed ack minutes: ignored, the hold stays open for the next command",
        rc == 3 and seen.get("after_bad") == "holding" and hold_state(job).get("state") == "aborted",
        (rc, seen, hold_state(job).get("state")),
    )

    # 7. retries per allocation are bounded
    def retry_all(job: FakeJob) -> None:
        n = 0
        while n < 3 and wait_state(job, {"holding"}, 15):
            send(job, "retry")
            n += 1
            wait_state(job, {"retrying"}, 10)

    rc, secs, job = run_case("retrylimit", ["fail", "fail", "fail"], pol(max_retries=1), retry_all)
    check("max_retries=1: the second crash fails without holding", rc == 3 and job.attempts == 2, (rc, job.attempts))

    print(f"\n{'FAILED: ' + ', '.join(FAILS) if FAILS else 'all checks passed'}")
    sys.exit(1 if FAILS else 0)


def apply_mutant(m: str | None, ch: ModuleType, se: ModuleType) -> None:
    if m == "no_remaining_check":
        real = ch._no_hold_reason
        ch._no_hold_reason = lambda rc, w, p, r, h, rem: real(rc, w, p, r, h, float("inf"))
    elif m == "no_remaining_cap":
        real = ch._hold
        ch._hold = lambda job, w, d, rc, r, budget, p: real(job, w, d, rc, r, p.hold_cap_s, p)
    elif m == "no_signal_watch":
        ch._SignalWatch.__enter__ = lambda self: (setattr(self, "active", True), self)[1]
    elif m == "no_timeout":
        real = ch._hold
        ch._hold = lambda job, w, d, rc, r, b, p: real(
            job, w, d, rc, r, b, ch.dataclasses.replace(p, ack_timeout_s=1e6)
        )
    elif m == "retry_aborts":
        real = ch._hold
        ch._hold = lambda *x: (real(*x), "abort")[1]
    elif m == "no_retry_limit":
        real = ch._no_hold_reason
        ch._no_hold_reason = lambda rc, w, p, r, h, rem: real(rc, w, p, 0, h, rem)
    elif m == "hold_ignores_stop":
        real = ch._hold
        ch._hold = lambda job, w, *x: real(job, SimpleNamespace(got=None, active=True), *x)
    elif m == "strict_minutes":
        ch._ack_minutes = lambda ctl, default: float(ctl.get("minutes") or default)
    elif m == "no_event":
        se.record_hold = lambda *x, **k: False


if __name__ == "__main__":
    main()

"""Crash hold: a crash of a training child keeps the job's SLURM allocation and waits for a fix.

A GPU allocation can take days to get; a trivial bug should not give it back. When the child exits non-zero, at
least ``min_remaining_s`` of the allocation is left and nothing stopped the job from outside (a signal to this process:
scancel, time limit; a preemption), the job writes ``<job dir>/hold.json``, appends a ``held`` event for the steward
(which pages the job's owner) and waits:

- no ``ack`` within ``ack_timeout_s`` -> the original error is raised (the normal failure path);
- ``ack [minutes]`` extends the deadline, capped at ``hold_cap_s`` of holding per allocation;
- every deadline ends ``end_margin_s`` before the allocation does, so the job fails with its error (and error event)
  before SLURM kills it (a kill leaves no error file: the job would only look "interrupted");
- ``retry`` relaunches the same command in the same allocation (the child imports the recipe fresh, so merged code is
  live); at most ``max_retries`` per allocation; ``abort`` fails at once.

Commands arrive as ``<job dir>/hold.control.json`` (``{"hold_id", "id", "action", "minutes"}``), polled every
``poll_s``; a command naming another hold is ignored. Every transition is printed to the job's log.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import signal
import subprocess
import time
import uuid
from types import FrameType
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from sisyphus import Job

HOLD_FILE = "hold.json"
CONTROL_FILE = "hold.control.json"
#: a signal to the job's own process = someone stops the job (scancel, time limit): never hold then
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1, signal.SIGUSR2)


def slurm_remaining_s() -> float | None:
    """Seconds left in this allocation (inf when its limit is unlimited), from ``squeue``.

    :return: None outside SLURM or when squeue gives no answer (then the job never holds).
    """
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:
        r = subprocess.run(
            ["squeue", "-h", "-j", jid, "-o", "%M|%l"], capture_output=True, text=True, timeout=120, check=False
        )
        elapsed, limit = r.stdout.strip().splitlines()[0].split("|")
        return _slurm_seconds(limit) - _slurm_seconds(elapsed)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _slurm_seconds(s: str) -> float:
    """SLURM's ``[D-]HH:MM:SS`` / ``MM:SS`` in seconds; ``UNLIMITED`` -> inf."""
    if s.strip().upper() in ("UNLIMITED", "INFINITE"):
        return float("inf")
    days, _, hms = s.strip().rpartition("-")
    secs = 0
    for part in hms.split(":"):
        secs = secs * 60 + int(part)
    return secs + int(days or 0) * 86400


def _engine_preempted() -> bool:
    """SLURM is preempting this job: during the grace time only the child gets SIGTERM, not this process."""
    try:
        from sisyphus import global_settings as gs

        return bool(gs.active_engine.is_job_being_preempted())
    except Exception:  # no engine / not under SLURM
        return False


@dataclasses.dataclass(frozen=True)
class HoldPolicy:
    """When a crash is held and for how long. Times in seconds; the callables are replaceable for tests."""

    min_remaining_s: float = 20 * 60
    end_margin_s: float = 5 * 60
    ack_timeout_s: float = 15 * 60
    ack_default_minutes: float = 120
    hold_cap_s: float = 3 * 3600
    max_retries: int = 3
    poll_s: float = 10.0
    #: seconds left in this allocation, None = unknown (do not hold)
    remaining_s: Callable[[], float | None] = slurm_remaining_s
    preempted: Callable[[], bool] = _engine_preempted
    #: setup root whose ``steward_events/`` gets the ``held`` event; None = the writer's own (the live setup)
    events_root: str | None = None


class _SignalWatch:
    """Notes whether this process got a stop signal, then lets the previous handler act exactly as before."""

    def __init__(self):
        self.got: int | None = None
        self.active = False
        self._prev: dict = {}

    def __enter__(self) -> _SignalWatch:
        try:
            for sig in STOP_SIGNALS:
                self._prev[sig] = signal.signal(sig, self._on)
            self.active = True
        except ValueError:  # not the main thread: signals cannot be watched, so the job never holds
            self.__exit__()
        return self

    def __exit__(self, *_exc: object) -> None:
        for sig, prev in self._prev.items():
            signal.signal(sig, prev)
        self._prev = {}

    def _on(self, sig: int, frame: FrameType | None) -> None:
        self.got = sig
        prev = self._prev.get(sig, signal.SIG_DFL)
        if callable(prev):
            prev(sig, frame)
        elif prev != signal.SIG_IGN:  # SIG_DFL: die of the signal, as without the watch
            signal.signal(sig, signal.SIG_DFL)
            os.kill(os.getpid(), sig)


def run_with_hold(job: Job, command: list[str], env: dict, policy: HoldPolicy | None = None) -> None:
    """Run the training child; a crash holds the allocation for a fix (module docstring) instead of failing.

    :param job: the Sisyphus job (its dir holds the hold files; the event names it)
    :param command: the child's argv, relaunched unchanged on ``retry``
    :param policy: None = the defaults
    :raises subprocess.CalledProcessError: the child's failure, when it is not held or the hold ends without a retry
    """
    policy = policy or HoldPolicy()
    job_dir = None  # resolved at the first crash: a clean run needs nothing of the job
    retries, held_s = 0, 0.0
    with _SignalWatch() as watch:
        while True:
            rc = subprocess.run(command, env=env, check=False).returncode
            if rc == 0:
                if retries:
                    hold_path = os.path.join(job_dir, HOLD_FILE)
                    with contextlib.suppress(OSError):
                        _set(hold_path, {**(_read_json(hold_path) or {}), "retries": retries}, "resolved")
                    _say(f"training succeeded after {retries} retry(s)")
                return
            err = subprocess.CalledProcessError(rc, command)

            time.sleep(min(2.0, policy.poll_s))  # a stop signal racing the child's death lands here first
            remaining = policy.remaining_s()
            why = _no_hold_reason(rc, watch, policy, retries, held_s, remaining)
            if why:
                _say(f"child exited {rc}; not holding: {why}")
                raise err

            t0 = time.time()
            try:
                job_dir = job_dir or os.path.realpath(job._sis_path(abspath=True))
                budget = min(policy.hold_cap_s - held_s, remaining - policy.end_margin_s)
                verdict = _hold(job, watch, job_dir, rc, retries, budget, policy)
            except Exception as e:  # a broken hold must never hide the real failure
                _say(f"hold failed ({type(e).__name__}: {e}): failing with the original error")
                raise err from e
            held_s += time.time() - t0
            if verdict != "retry":
                raise err
            retries += 1


def _no_hold_reason(
    rc: int, watch: _SignalWatch, policy: HoldPolicy, retries: int, held_s: float, remaining: float | None
) -> str | None:
    """Why this crash must fail normally, or None to hold it."""
    if not watch.active:
        return "signals cannot be watched (not the main thread)"
    if rc < 0 and -rc in STOP_SIGNALS:
        return f"the child was stopped by signal {-rc}"
    stop = _stopped(watch, policy)
    if stop:
        return stop
    if retries >= policy.max_retries:
        return f"{retries} retries used (max {policy.max_retries} per allocation)"
    if policy.hold_cap_s - held_s <= 0:
        return f"hold time used up ({policy.hold_cap_s / 3600:.1f} h per allocation)"
    if remaining is None:
        return "allocation time left unknown (not under SLURM?)"
    if remaining < policy.min_remaining_s:
        return f"only {remaining / 60:.0f} min of the allocation left (< {policy.min_remaining_s / 60:.0f})"
    return None


def _stopped(watch: _SignalWatch, policy: HoldPolicy, ask_slurm: bool = True) -> str | None:
    """Why the job is being stopped from outside (a stop signal to this process, a preemption), or None.

    :param ask_slurm: also ask SLURM about a preemption (an squeue call)
    """
    if watch.got is not None:
        return f"this process got signal {watch.got} (scancel / time limit)"
    if ask_slurm and policy.preempted():
        return "SLURM is preempting the job"
    return None


def _ack_minutes(ctl: dict, default: float) -> float | None:
    """The minutes an ``ack`` asks for (``default`` when none), or None when malformed."""
    m = ctl.get("minutes")
    if m is None:
        return default
    try:
        m = float(m)
    except (TypeError, ValueError):
        return None
    return m if m > 0 else None


def _hold(
    job: Job, watch: _SignalWatch, job_dir: str, rc: int, retries: int, budget_s: float, policy: HoldPolicy
) -> str:
    """Hold until a ``retry`` / ``abort`` command or the deadline.

    :param watch: the job's signal watch: a stop signal (or a preemption) during the hold fails it at once
    :param budget_s: the longest this hold may last (hold cap left, and the allocation's time left minus the margin)
    :return: "retry", "abort", "timeout" or "stopped"
    """
    start = time.time()
    cap_at = start + budget_s
    deadline = min(start + policy.ack_timeout_s, cap_at)
    hold_id = f"{os.environ.get('SLURM_JOB_ID', 'local')}-{retries}-{uuid.uuid4().hex[:6]}"
    log = _own_log(job_dir)
    state = {
        "hold_id": hold_id,
        "state": "holding",
        "exit_code": rc,
        "attempt": retries + 1,
        "max_retries": policy.max_retries,
        "since": _iso(start),
        "deadline": _iso(deadline),
        "cap_at": _iso(cap_at),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "host": os.uname().nodename,
        "log": log,
        "log_tail": _tail(log, 80),
    }

    # announce: the hold file first (the steward's command reads its hold_id), then the event
    hold_path, ctl_path = os.path.join(job_dir, HOLD_FILE), os.path.join(job_dir, CONTROL_FILE)
    if os.path.exists(ctl_path):
        os.replace(ctl_path, ctl_path + ".old")  # a command of an earlier hold never acts on this one
    _write_json(hold_path, state)
    from i6_experiments.users.dorian_koch.misc import steward_events

    event = steward_events.HoldEvent(
        hold_id=hold_id,
        exit_code=rc,
        attempt=retries + 1,
        max_retries=policy.max_retries,
        deadline=state["deadline"],
        cap_at=state["cap_at"],
    )
    if not steward_events.record_hold(job, job_dir, event, log=log, root=policy.events_root):
        _say("the held event could not be written (no steward page); the deadline still applies")
    _say(
        f"child exited {rc}: HOLDING allocation (attempt {retries + 1}, hold {hold_id}) until {state['deadline']} "
        f"unless acked; control file {ctl_path}"
    )

    # wait for commands
    seen, asked_slurm = None, 0.0
    while True:
        now = time.time()
        ask = now - asked_slurm >= 60  # squeue at most once a minute
        asked_slurm = now if ask else asked_slurm
        stop = _stopped(watch, policy, ask)
        if stop:
            _set(hold_path, state, "stopped")
            _say(f"hold {hold_id}: {stop}: failing at once")
            return "stopped"
        if now >= deadline:
            _set(hold_path, state, "timeout")
            _say(f"hold {hold_id}: no ack/retry by {state['deadline']}: failing with the original error")
            return "timeout"
        ctl = _read_json(ctl_path)
        if ctl and ctl.get("hold_id") == hold_id and ctl.get("id") != seen:
            seen, action = ctl.get("id"), ctl.get("action")
            minutes = _ack_minutes(ctl, policy.ack_default_minutes) if action == "ack" else None
            if action == "ack" and minutes is None:
                _say(f"hold {hold_id}: ignoring ack with malformed minutes {ctl.get('minutes')!r}")
            elif action == "ack":
                deadline = min(cap_at, max(deadline, now + minutes * 60))
                state["deadline"] = _iso(deadline)
                _set(hold_path, state, "acked")
                _say(f"hold {hold_id}: ack ({minutes:g} min): deadline now {state['deadline']}")
            elif action in ("retry", "abort"):
                _set(hold_path, state, "retrying" if action == "retry" else "aborted")
                _say(f"hold {hold_id}: {action}")
                return action
            else:
                _say(f"hold {hold_id}: ignoring unknown command {action!r}")
        time.sleep(policy.poll_s)


def _own_log(job_dir: str) -> str | None:
    """This task's log: the file Sisyphus redirected our stdout to, else the job's newest ``log.run.*``."""
    try:
        out = os.readlink("/proc/self/fd/1")
        if out.startswith(job_dir + os.sep):
            return out
    except OSError:
        pass
    logs = [os.path.join(job_dir, f) for f in os.listdir(job_dir) if f.startswith("log.run.")]
    return max(logs, key=os.path.getmtime) if logs else None


def _tail(path: str | None, n: int) -> list[str]:
    """The last ``n`` lines of ``path`` (each cut to 400 characters); [] when unreadable."""
    if not path:
        return []
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 256 * 1024))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []
    return [ln[:400] for ln in lines[-n:]]


def _set(path: str, state: dict, new: str) -> None:
    state["state"] = new
    state["changed"] = _iso(time.time())
    _write_json(path, state)


def _write_json(path: str, obj: dict) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _read_json(path: str) -> dict | None:
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t))


def _say(msg: str) -> None:
    print(f"[crash-hold {time.strftime('%H:%M:%S')}] {msg}", flush=True)

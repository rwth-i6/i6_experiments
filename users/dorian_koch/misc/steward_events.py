"""Job state-change events for the Sisyphus steward (read by the operator's local steward tooling).

``settings.py``'s ``on_job_failure`` / ``on_job_finished`` call :func:`record` after their own work. Each
(job, state, error mtime) is appended ONCE to ``<root>/steward_events/<YYYY-MM-DD>.jsonl``; the steward session reads
those files and routes each event to the job's owning session. The manager calls ``on_job_failure`` for every errored
job on every cycle (~10 s), so deduplication is the point: an in-process cache first, then a small state file
(``steward_events/state.json``, shared by every process that loads the graph) under an exclusive lock. At least once:
the event is appended before the state is saved, so a crash in between repeats it once (the other order would lose it).

Never raises: a broken event writer must not stop the manager. A job outside ``<root>/work`` is never recorded (a
test's stand-in job reaching the live root, see :func:`_in_work`). The root is the MAIN setup's realpath, also when the
graph is loaded from a worktree view (its ``settings.py`` is a symlink to the main one).
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import fcntl
import glob
import json
import os
import re
import socket
import time
from typing import TypedDict


def _setup_root() -> str:
    """The setup whose ``settings.py`` this process loaded, resolved (a worktree view's ``settings.py`` is a symlink to
    the main one)."""
    from sisyphus import global_settings as gs

    return os.path.dirname(os.path.realpath(os.path.join(gs.BASE_DIR, gs.GLOBAL_SETTINGS_FILE.split(":")[0])))


ROOT = os.environ.get("STEWARD_ROOT") or _setup_root()
#: state entries older than this are dropped at the next write (a job errored and was never touched again)
STATE_MAX_AGE_S = 30 * 86400

_seen: dict[str, str] = {}  # job id -> last key written by this process


def _events_dir(root: str) -> str:
    return os.path.join(root, "steward_events")


def _key(job_dir: str, state: str) -> str:
    """What makes an event new: the state plus the mtime of its marker: the newest error file for an error (a rerun
    that fails again is a new event), the ``finished`` file for a finish (a job rerun with --finished that finishes
    again is a new event; a later cleanup to finished.tar.gz is not)."""
    if state == "error":
        errs = glob.glob(os.path.join(job_dir, "error.*"))
        mt_ns = max(
            (os.stat(e).st_mtime_ns for e in errs), default=0
        )  # full precision: two failures in one second differ
        return f"error@{mt_ns}"
    if state == "finished":
        try:
            mt = os.path.getmtime(os.path.join(job_dir, "finished"))
        except OSError:
            mt = 0.0
        return f"finished@{mt:.0f}"
    return state


def _task_ids(job_dir: str, prefix: str) -> dict[int, str]:
    """{task id: path} of ``<prefix>.<int>`` files (``log.run.10``; not a retried attempt's ``log.run.10.error.01``)."""
    out = {}
    for p in glob.glob(os.path.join(job_dir, f"{prefix}.*")):
        tail = os.path.basename(p)[len(prefix) + 1 :]
        if tail.isdigit():
            out[int(tail)] = p
    return out


def _log_of(job_dir: str, state: str, log_task: str) -> str | None:
    """The log to point the owner at: for an error, the log of the task whose error file is newest, of any task name
    (``error.write_config.1`` -> ``log.write_config.1``), or None if that task wrote no log (another task's log would
    point the owner at the wrong failure); else (a finish, or an error with no ``error.<task>.<id>`` file) the highest
    ``log_task`` id's. Task ids compare as numbers (log.run.10 after log.run.9)."""
    if state == "error":
        errs = []
        for p in glob.glob(os.path.join(job_dir, "error.*.*")):
            task, _, tid = os.path.basename(p)[len("error.") :].rpartition(".")
            if task and tid.isdigit():
                errs.append((os.path.getmtime(p), int(tid), task))
        if errs:
            _, tid, task = max(errs)
            log = os.path.join(job_dir, f"log.{task}.{tid}")
            return log if os.path.isfile(log) else None
    logs = _task_ids(job_dir, f"log.{log_task}")
    return logs[max(logs)] if logs else None


def _cleaned(key: str) -> bool:
    """A finish key without a marker mtime: the dir was cleaned up (``finished`` gone, ``finished.tar.gz`` there). Its
    finish was announced while the marker existed; another event's :func:`_prune` may have dropped the stored key since,
    so it is never recorded again (a restart would re-fire it)."""
    return key == "finished@0"


def _same(old: str | None, key: str) -> bool:
    """``old`` (the stored key) already covers ``key``. A bare "finished" is a key from before finish keys carried
    the marker's mtime: the same finish, not a new one (else every finished job would be announced once again)."""
    if old == key or (old == "finished" and key.startswith("finished@")):
        return True
    # an error key stored before the mtime was kept in nanoseconds (``error@<whole seconds>``): the same failure if it
    # rounds to those seconds (else every stored error would be announced once again)
    if old and key.startswith("error@") and re.fullmatch(r"error@\d{1,12}", old):
        return abs(int(old[6:]) * 10**9 - int(key[6:])) <= 5 * 10**8
    return False


def _prune(state: dict, work_dir: str, now: float) -> dict:
    """Drop entries whose job is cleaned up (``finished.tar.gz``) or gone, and entries older than STATE_MAX_AGE_S."""
    out = {}
    for jid, ent in state.items():
        d = os.path.join(work_dir, jid)
        if now - ent.get("t", now) > STATE_MAX_AGE_S:
            continue
        if not os.path.isdir(d) or os.path.exists(os.path.join(d, "finished.tar.gz")):
            continue
        out[jid] = ent
    return out


def record(job, state: str, *, root: str | None = None, log_task: str = "run") -> bool:
    """Append one event for ``job`` in ``state`` ("error" | "finished") unless already recorded; True if written.
    (``held`` events come from the job itself: :func:`record_hold`.)"""
    try:
        return _record(job, state, root=root or ROOT, log_task=log_task)
    except Exception:  # never break the manager
        return False


def _record(job, state: str, *, root: str, log_task: str) -> bool:
    """:func:`record` without the exception guard. Under the state lock: skip a key already stored, else append the
    event line whole (a failed write is cut back to where it began), then save the key; the line before the state, so
    a crash in between repeats the event once instead of losing it."""
    jid = job._sis_id()
    job_dir = job._sis_path()
    key = _key(job_dir, state)
    if _seen.get(jid) == key or _cleaned(key):
        return False
    if not _in_work(job_dir, root):
        return False
    ev_dir = _events_dir(root)
    os.makedirs(ev_dir, exist_ok=True)
    state_path = os.path.join(ev_dir, "state.json")
    now = time.time()
    with open(state_path + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with open(state_path) as f:
                st = json.load(f)
        except (OSError, ValueError):
            st = {}
        old = st.get(jid, {}).get("key")
        if _same(old, key):
            if _upgrade(old, key):
                st[jid] = {"key": key, "t": st[jid].get("t", now)}
                _write_state(state_path, st)
            _seen[jid] = key
            return False
        log = _log_of(job_dir, state, log_task)
        ev = {
            "at": _dt.datetime.now().isoformat(timespec="seconds"),
            "job": jid,
            "aliases": sorted(job.get_aliases() or []),
            "state": state,
            "dir": os.path.realpath(job_dir),
            "log": log,
            "host": socket.gethostname(),
        }
        _append_line(ev_dir, ev)
        st = _prune(st, _work_dir(job_dir, jid), now)
        st[jid] = {"key": key, "t": now}
        _write_state(state_path, st)
        _seen[jid] = key
        return True


def _upgrade(old: str | None, key: str) -> bool:
    """Whether a stored ``old`` that :func:`_same` matched is rewritten as ``key``: a legacy key (the bare "finished",
    a whole-second error key) is, so that a later new finish or error of the job (its marker's new mtime) no longer
    matches it (a bare "finished" matches every finish key: kept, it would hide every later finish)."""
    return old != key


def _write_state(state_path: str, st: dict) -> None:
    tmp = state_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, state_path)


class HoldEvent(TypedDict):
    """The ``hold`` part of a ``held`` event (the steward's STEWARD HOLD page shows it)."""

    hold_id: str
    exit_code: int
    attempt: int
    max_retries: int
    deadline: str
    cap_at: str


def record_hold(job, job_dir: str, hold: HoldEvent, *, log: str | None = None, root: str | None = None) -> bool:
    """Append a ``held`` event: a training job holds its allocation after a crash (``speech_llm/lib/crash_hold.py``)
    and waits for its owner. Every hold is a new event (no dedupe). Called from the job itself, whose cwd is not the
    setup root, hence ``job_dir``. :return: True if written; never raises."""
    try:
        root = root or ROOT
        if not _in_work(job_dir, root):
            return False
        ev_dir = _events_dir(root)
        os.makedirs(ev_dir, exist_ok=True)
        ev = {
            "at": _dt.datetime.now().isoformat(timespec="seconds"),
            "job": job._sis_id(),
            "aliases": sorted(job.get_aliases() or []),
            "state": "held",
            "dir": os.path.realpath(job_dir),
            "log": log,
            "host": socket.gethostname(),
            "hold": hold,
        }
        with open(os.path.join(ev_dir, "state.json.lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _append_line(ev_dir, ev)
        return True
    except Exception:
        return False


def _append_line(ev_dir: str, ev: dict) -> None:
    """Append ``ev`` as one whole line to today's events file, or raise. The caller holds the state lock, so a write
    cut short by the kernel is continued, never interleaved with another process's line; a write that fails midway is
    cut back to where the line began, so a retry never appends after a partial line."""
    day = _dt.date.today().isoformat()
    line = (json.dumps(ev) + "\n").encode()
    fd = os.open(os.path.join(ev_dir, f"{day}.jsonl"), os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o640)
    try:
        start = os.fstat(fd).st_size
        if start and os.pread(fd, 1, start - 1) != b"\n":
            # a fragment left by a writer killed mid-line (no rollback ran): cut it, so this event starts a line
            start = _last_line_end(fd, start)
            os.ftruncate(fd, start)
        rest = memoryview(line)
        try:
            while rest:
                n = os.write(fd, rest)
                if n <= 0:
                    raise OSError(f"short write to the steward events file ({len(rest)} bytes left)")
                rest = rest[n:]
        except BaseException:
            with contextlib.suppress(OSError):
                os.ftruncate(fd, start)
            raise
    finally:
        os.close(fd)


def _in_work(job_dir: str, root: str) -> bool:
    """``job_dir`` lies in ``<root>/work`` (both resolved): a root takes events of its own setup's jobs only. A test
    that fires the hooks for a stand-in job in a temp dir while ROOT is still the live setup (this module imported
    before the test set STEWARD_ROOT) writes nothing there, and the live state file is never pruned against the temp
    work dir. Both happened on 2026-12-05."""
    work = os.path.realpath(os.path.join(root, "work"))
    return os.path.realpath(job_dir).startswith(work + os.sep)


def _last_line_end(fd: int, size: int) -> int:
    """The offset just after the last newline before ``size`` in ``fd`` (0 if none)."""
    pos = size
    while pos > 0:
        n = min(65536, pos)
        chunk = os.pread(fd, n, pos - n)
        k = chunk.rfind(b"\n")
        if k >= 0:
            return pos - n + k + 1
        pos -= n
    return 0


def _work_dir(job_dir: str, jid: str) -> str:
    """The ``work/`` dir that ``jid`` (``<module path>/<Class>.<hash>``) lives in."""
    jd = job_dir.rstrip("/")
    return jd[: -len(jid)].rstrip("/") if jd.endswith(jid) else os.path.dirname(jd)

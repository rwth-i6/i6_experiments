"""Two users' Sisyphus managers on one shared ``work/`` dir: each job is submitted, run and cleaned up by one of them.

Protocol (``PROTOCOL``):
- A job's owner is named by ``<job dir>/claim``, a symlink whose target string (not a path) is
  ``v1|<user>|<setup dir>|<UTC time>|<recipe commits>``.
  ``os.symlink`` fails for everyone but the first, so exactly one user wins; a claim is never stale or taken over.
- A manager claims a job right before submitting it (``ClaimingEngine.submit``),
  and backfills a claim for a task its own engine already shows queued or running (jobs from before this protocol).
  A task claimed by another user reads as queued: SLURM hides the other user's jobs, so this manager just waits.
- The worker prefix (``start_checked``) exits 0 without running a task claimed by another user: no log, no marker.
- Only the owner cleans a job up (an unclaimed finished job is claimed first) and runs the finish / failure hooks.
- ``job.save`` and ``info`` are written to a temp file and renamed into place
  (the manager rewrites them after each restart; a task starting meanwhile read a half-written ``job.save``).
- ``work/.shared_protocol`` holds the newest protocol any manager ran; a manager with an older one refuses to start.

Release (owner only): ``python3 <this file> release <job dir>...`` renames the claim to ``claim.released.<unix time>``.
Stdlib only at import: ``settings.py`` loads it by path, and the worker prefix runs it as a script.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import functools
import getpass
import logging
import os
import subprocess
import sys
import threading
import time
from typing import IO, TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from sisyphus.engine import EngineBase
    from sisyphus.job import Job
    from sisyphus.task import Task

__all__ = ["PROTOCOL", "ClaimingEngine", "claim", "claim_owner", "claimed_by_other", "start_checked"]

PROTOCOL = 1
CLAIM = "claim"
_CACHE_S = 60  # a claim read is reused this long (a release or a new claim shows up after at most this)
_cache: dict[str, tuple[float, str | None]] = {}
_logged: set[str] = set()
_commits: str | None = None


def _claim_target(user: str) -> str:
    """The claim's target string: who claimed it, from which setup, when, with which recipe code."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    return f"v1|{user}|{os.getcwd()}|{now}|{_recipe_commits()}"


def _recipe_commits() -> str:
    """Short HEADs of the two recipe repos (once per process), e.g. ``i6e:ab12cd3+sl:ef45678``."""
    global _commits
    if _commits is None:
        heads = []
        for name, repo in (("i6e", "recipe/i6_experiments"), ("sl", "recipe/speech_llm")):
            try:
                out = subprocess.run(
                    ["git", "-C", repo, "rev-parse", "--short", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                heads.append(f"{name}:{out.stdout.strip() or '?'}")
            except (OSError, subprocess.SubprocessError):
                heads.append(f"{name}:?")
        _commits = "+".join(heads)
    return _commits


def _parse_owner(target: str) -> str:
    """The user named in a claim target; an unreadable format counts as someone else's (never run it twice)."""
    fields = target.split("|")
    return fields[1] if len(fields) >= 2 and fields[0] == "v1" and fields[1] else f"?{target}"


def _read(job_dir: str) -> str | None:
    """The claim's owner from disk, None if unclaimed (a ``claim`` that is no symlink counts as someone else's)."""
    try:
        owner = _parse_owner(os.readlink(os.path.join(job_dir, CLAIM)))
    except FileNotFoundError:
        owner = None
    except OSError as exc:
        owner = f"?{exc}"
    _cache[job_dir] = (time.monotonic(), owner)
    return owner


def claim_owner(job_dir: str) -> str | None:
    """The claim's owner (cached ``_CACHE_S``), None if the job is unclaimed."""
    hit = _cache.get(job_dir)
    if hit is not None and time.monotonic() - hit[0] < _CACHE_S:
        return hit[1]
    return _read(job_dir)


def claim(job_dir: str, user: str | None = None) -> str | None:
    """Claim ``job_dir`` for ``user`` (default: this user) unless claimed already; always asks the filesystem.

    :return: the owner after the attempt (this user if it won), None if no claim could be made (no job dir yet)
    """
    user = user or getpass.getuser()
    try:
        os.symlink(_claim_target(user), os.path.join(job_dir, CLAIM))
    except FileExistsError:
        return _read(job_dir)
    except OSError as exc:
        logging.warning(f"[shared-work] cannot claim {job_dir}: {exc}")
        return None
    _cache[job_dir] = (time.monotonic(), user)
    return user


def claimed_by_other(job_dir: str) -> str | None:
    """The other user who claimed ``job_dir``, None if it is ours or unclaimed.

    Read from disk, never the cache: it authorizes the finish / failure side effects, and a job claimed and finished
    by the other manager within ``_CACHE_S`` would still read unclaimed from the cache."""
    owner = _read(job_dir)
    return owner if owner is not None and owner != getpass.getuser() else None


def _log_once(job_dir: str, owner: str) -> None:
    if job_dir not in _logged:
        _logged.add(job_dir)
        logging.info(f"[shared-work] {job_dir} claimed by {owner}: not submitted here, shown as queued")


class ClaimingEngine:
    """The manager's engine with the claim protocol in front of ``task_state`` and ``submit``; the rest is ``inner``."""

    def __init__(self, inner: EngineBase):
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def task_state(self, task: Task, task_id: int) -> str:
        """Queued if another user claimed the job; else the engine's state, backfilling our claim for a live task."""
        import sisyphus.global_settings as gs

        job_dir = task._job._sis_path()
        owner = claim_owner(job_dir)
        if owner is not None and owner != getpass.getuser():
            _log_once(job_dir, owner)
            return gs.STATE_QUEUE
        state = self._inner.task_state(task, task_id)
        if owner is None and state in (gs.STATE_QUEUE, gs.STATE_RUNNING):
            claim(job_dir)  # submitted before claims existed: ours
        return state

    def submit(self, task: Task) -> None:
        """Submit only a task whose job this user claims (claiming it now if unclaimed).

        A claim that cannot be made (``claim`` logs why) skips the submit: the task stays runnable, retried later.
        """
        job_dir = task._job._sis_path()
        owner = claim(job_dir)
        if owner != getpass.getuser():
            if owner is not None:
                _log_once(job_dir, owner)
            task.reset_cache()
            return
        self._inner.submit(task)


def start_checked(job_dir: str, call: list[str]) -> list[str]:
    """``call`` behind this module's ``start`` check (the worker exits 0 unrun when another user claimed the job)."""
    return [sys.executable, os.path.abspath(__file__), "start", os.path.abspath(job_dir), "--", *call]


#: job.py's two in-place writes this module makes atomic; settings.py's startup assertion fails if job.py changes them
_JOB_WRITES = (
    'with gzip.open(self._sis_path(gs.JOB_SAVE), "w") as f:',
    'with open(self._sis_path(gs.JOB_INFO), "w", encoding="utf-8") as f:',
)


def assert_job_writes(source: str) -> None:
    """Fail loudly when sisyphus/job.py no longer writes job.save / info the way ``patch_sisyphus`` expects."""
    missing = [line for line in _JOB_WRITES if line not in source]
    if missing:
        raise RuntimeError(f"sisyphus/job.py changed, the atomic job.save/info patch no longer applies: {missing}")


class _ReplaceOnClose:
    """A file written under a temp name in the same dir and renamed onto ``path`` on a clean close."""

    def __init__(self, opener: Callable[..., IO], path: str, mode: str, kwargs: dict[str, Any]):
        head, base = os.path.split(path)
        self._path = path
        self._tmp = os.path.join(head, f".{base}.{os.getpid()}.{threading.get_ident()}.tmp")
        self._f = opener(self._tmp, mode, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._f, name)

    def __enter__(self) -> _ReplaceOnClose:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, *_exc: object) -> None:
        self._f.close()
        if exc_type is None:
            os.replace(self._tmp, self._path)
        else:
            with contextlib.suppress(OSError):
                os.unlink(self._tmp)


class _GzipAtomicSave:
    """``gzip`` for sisyphus.job: writing ``<...>/job.save`` replaces the file atomically, the rest passes through."""

    def __init__(self, gzip_module: Any, name: str):
        self._gzip, self._name = gzip_module, name

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._gzip, attr)

    def open(self, filename: Any, mode: str = "rb", *args: Any, **kwargs: Any) -> IO | _ReplaceOnClose:
        if isinstance(filename, str) and os.path.basename(filename) == self._name and mode in ("w", "wb") and not args:
            return _ReplaceOnClose(self._gzip.open, filename, mode, kwargs)
        return self._gzip.open(filename, mode, *args, **kwargs)


def _open_atomic_info(name: str) -> Callable[..., IO | _ReplaceOnClose]:
    """``open`` for sisyphus.job: writing ``<...>/info`` (mode "w") replaces it atomically, all else is builtin open."""
    import builtins

    def open_(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> IO | _ReplaceOnClose:
        if isinstance(file, str) and os.path.basename(file) == name and mode == "w" and not args:
            return _ReplaceOnClose(builtins.open, file, mode, kwargs)
        return builtins.open(file, mode, *args, **kwargs)

    return open_


def patch_sisyphus() -> None:
    """Patch sisyphus.job (call once sisyphus.job is imported): atomic job.save / info, owner-only cleanup.

    Monkeypatched, not edited, on purpose: the vendored sisyphus checkout stays untouched."""
    import gzip

    import sisyphus.global_settings as gs
    import sisyphus.job as sjob

    if getattr(sjob, "_shared_work_patched", False):
        return
    with open(sjob.__file__, encoding="utf-8") as f:
        assert_job_writes(f.read())
    sjob.gzip = _GzipAtomicSave(gzip, gs.JOB_SAVE)
    sjob.open = _open_atomic_info(gs.JOB_INFO)

    cleanable = sjob.Job._sis_cleanable

    @functools.wraps(cleanable)
    def _sis_cleanable(job: Job) -> bool:
        if not cleanable(job):
            return False
        # an unclaimed finished job is claimed first, so two managers never tar the same dir; no claim, no cleanup
        job_dir = job._sis_path()
        owner = claim_owner(job_dir)
        if owner is None:
            if os.path.isfile(job._sis_path(gs.JOB_FINISHED_ARCHIVE)):
                return True  # cleaned up already (the claim went into the archive): _sis_cleanup does nothing
            owner = claim(job_dir)
        return owner == getpass.getuser()

    sjob.Job._sis_cleanable = _sis_cleanable
    sjob._shared_work_patched = True


def check_protocol(work_dir: str) -> None:
    """Refuse to start a manager older than the newest protocol run on ``work_dir``; record ours if newer."""
    path = os.path.join(work_dir, ".shared_protocol")
    try:
        with open(path) as f:
            seen = int(f.read().strip() or 0)
    except FileNotFoundError:
        seen = 0
    if seen > PROTOCOL:
        raise RuntimeError(
            f"{path} says protocol {seen}, this code speaks {PROTOCOL}: restart with current code (update the recipe)"
        )
    if seen < PROTOCOL:
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(f"{PROTOCOL}\n")
        os.replace(tmp, path)


def _start(job_dir: str, call: list[str]) -> None:
    """Worker prefix: exit 0 if another user claimed ``job_dir``, else exec ``call``."""
    owner = _read(job_dir)
    if owner is not None and owner != getpass.getuser():
        print(f"[shared-work] {job_dir} is claimed by {owner}: not starting this task", file=sys.stderr, flush=True)
        sys.exit(0)
    os.execvp(call[0], call)


def _release(job_dirs: list[str]) -> int:
    """Owner only: rename each job's claim to ``claim.released.<unix time>``; 1 if any was refused."""
    rc = 0
    for job_dir in job_dirs:
        owner = _read(job_dir)
        if owner != getpass.getuser():
            print(f"refused: {job_dir} is {'unclaimed' if owner is None else 'claimed by ' + owner}", file=sys.stderr)
            rc = 1
            continue
        path = os.path.join(job_dir, CLAIM)
        os.rename(path, f"{path}.released.{int(time.time())}")
        print(f"released {job_dir}")
    return rc


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_start = sub.add_parser("start", help="worker prefix (settings.py): <job dir> -- <worker call...>")
    p_start.add_argument("job_dir")
    p_start.add_argument("call", nargs=argparse.REMAINDER)
    sub.add_parser("release", help="give up your claim on job dirs").add_argument("job_dirs", nargs="+")
    sub.add_parser("show", help="print the claim of job dirs").add_argument("job_dirs", nargs="+")
    args = parser.parse_args(argv)

    if args.cmd == "start":
        call = args.call[1:] if args.call[:1] == ["--"] else args.call
        _start(args.job_dir, call)
    if args.cmd == "release":
        return _release(args.job_dirs)
    for job_dir in args.job_dirs:
        try:
            print(f"{job_dir}: {os.readlink(os.path.join(job_dir, CLAIM))}")
        except OSError as exc:
            print(f"{job_dir}: unclaimed ({exc.strerror})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

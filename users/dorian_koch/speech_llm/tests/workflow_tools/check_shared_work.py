"""Two users' managers on one shared work/ dir: the claim protocol of ``users/dorian_koch/misc/sis_shared_work.py``.

What would go wrong without it (each check names the mutant that shows it can fail):
  * race: two managers submit the same job -> both run it into one dir. Two real processes claim the same dirs at
    the same instant, on Lustre (``/hpcwork``, not ``/tmp``): exactly one wins each; ``--mutant replace_claim``
    (temp link + ``os.replace``, last writer wins) lets both believe they won
  * start check: a task another user claimed starts anyway, rewrites its log (init_worker unlinks log.run.N) and
    leaves error/finished markers in their dir. Drives settings.py's real ``worker_wrapper`` on a stand-in job;
    ``--mutant no_start_check`` (the call without the prefix) runs the task
  * engine: another user's task is submitted, or not shown as queued; a legacy queued task gets no claim;
    ``--mutant no_engine`` (the bare engine) submits it
  * owner-only hooks / cleanup: our finish hook or the cleaner acts on another user's job; ``--mutant no_owner_hooks``
  * atomic write: a task starting while the manager rewrites job.save reads a cut pickle. A reader process unpickles
    job.save while job.py's real ``_sis_setup_directory`` rewrites it; ``--mutant in_place`` (unpatched) must show a
    failed read (or at least the in-place write path)
  * source assertion: a sisyphus update changes job.py's two writes and the patch silently stops applying

Run from the setup root (or a worktree view):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/workflow_tools/check_shared_work.py
``--settings PATH`` loads another settings.py (e.g. a prepared edit before it goes live).
"""

import argparse
import getpass
import gzip
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")
os.environ["STEWARD_ROOT"] = tempfile.mkdtemp(prefix="shared_work_ev_")  # never the live events dir
LUSTRE_SCRATCH = f"/hpcwork/{getpass.getuser()}/tmp_guards"
MUTANTS = ["replace_claim", "no_start_check", "no_engine", "no_owner_hooks", "cached_hook_owner", "in_place"]
ROUNDS = 300

FAILS = []


def check(name: str, ok: bool, detail: object = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(name)


_SW = None  # the module instance settings.py loaded (set in main, inherited by the forked race workers)


def _replace_claim(job_dir: str, user: str | None = None) -> str | None:
    """Mutant: claim by temp link + os.replace (atomic per write, but the last writer wins)."""
    path = os.path.join(job_dir, _SW.CLAIM)
    if not os.path.lexists(path):
        tmp = f"{path}.{os.getpid()}"
        os.symlink(_SW._claim_target(user), tmp)
        os.replace(tmp, path)
        return user
    return _SW._read(job_dir)


def _race_worker(user: str, base: str, start_at: float, mutant: str | None, out: multiprocessing.Queue) -> None:
    fn = _replace_claim if mutant == "replace_claim" else _SW.claim
    won = []
    for i in range(ROUNDS):
        while time.time() < start_at + i * 0.02:  # both processes hit round i at the same instant
            pass
        won.append(fn(os.path.join(base, str(i)), user=user) == user)
    out.put((user, won))


def check_race(mutant: str | None) -> None:
    base = tempfile.mkdtemp(prefix="claim_race_", dir=LUSTRE_SCRATCH)
    for i in range(ROUNDS):
        os.mkdir(os.path.join(base, str(i)))
    ctx = multiprocessing.get_context("fork")
    out = ctx.Queue()
    start_at = time.time() + 1.0
    procs = [ctx.Process(target=_race_worker, args=(u, base, start_at, mutant, out)) for u in ("alice", "bob")]
    for p in procs:
        p.start()
    results = dict(out.get(timeout=120) for _ in procs)
    for p in procs:
        p.join()
    pairs = list(zip(results["alice"], results["bob"]))
    both = sum(a and b for a, b in pairs)
    neither = sum(not a and not b for a, b in pairs)
    named = [_SW._parse_owner(os.readlink(os.path.join(base, str(i), _SW.CLAIM))) for i in range(ROUNDS)]
    owners_ok = all(n == ("alice" if a else "bob") for n, (a, _b) in zip(named, pairs))
    check(
        f"race: exactly one of two processes wins each of {ROUNDS} claims (Lustre)",
        both == 0 and neither == 0 and owners_ok,
        f"both won {both}, neither {neither}, claim names the winner: {owners_ok}",
    )
    shutil.rmtree(base)  # the guard's own scratch dir


class _Job:
    """Stand-in for a sisyphus Job: a dir, ``_sis_path`` and what job.py's setup / cleanup read."""

    def __init__(self, job_dir: str):
        self.dir = job_dir
        self.tags, self._sis_kwargs, self._sis_aliases, self._sis_stacktrace = set(), {}, None, []
        self._sis_inputs, self._sis_output_dirs, self._sis_setup_since_restart = set(), set(), False
        self._sis_cleaned_or_not_cleanable, self._sis_cleanable_cache = False, False

    def _sis_path(self, path_type: str | None = None, task_id: int | None = None) -> str:
        path = self.dir if path_type is None else os.path.join(self.dir, path_type)
        return path if task_id is None else f"{path}.{task_id}"

    def _sis_setup(self) -> bool:
        return True

    def _sis_finished(self) -> bool:
        return True


def _fresh_job(owner: str | None = None, base: str | None = None) -> _Job:
    job_dir = tempfile.mkdtemp(prefix="shared_work_job_", dir=base)
    os.makedirs(os.path.join(job_dir, "engine"))
    if owner:
        _SW.claim(job_dir, user=owner)
    return _Job(job_dir)


def check_start(gs: ModuleType, mutant: str | None) -> None:
    task_call = [sys.executable, "-c", "open('log.run.1', 'w').write('ran'); open('finished.run.1', 'w')"]
    for owner, should_run in (("someone_else", False), (getpass.getuser(), True), (None, True)):
        job = _fresh_job(owner)
        before = set(os.listdir(job.dir))
        call = task_call if mutant == "no_start_check" else gs.worker_wrapper(job, "run", task_call)
        rc = subprocess.run(call, cwd=job.dir, capture_output=True, text=True, timeout=120, check=False).returncode
        new = set(os.listdir(job.dir)) - before
        if should_run:
            check(f"start check: a task claimed by {owner or 'nobody'} runs", rc == 0 and "log.run.1" in new, new)
        else:
            check("start check: another user's task does not run, leaves nothing, exits 0", rc == 0 and not new, new)


class _Task:
    def __init__(self, job: _Job):
        self._job = job

    def reset_cache(self) -> None:
        pass


class _Inner:
    """The wrapped engine: a fixed SLURM-side state, records submissions."""

    def __init__(self, state: str):
        self.state, self.submitted = state, []

    def task_state(self, task: _Task, task_id: int) -> str:
        return self.state

    def submit(self, task: _Task) -> None:
        self.submitted.append(task)


def check_engine(gs: ModuleType, mutant: str | None) -> None:
    me = getpass.getuser()
    check("engine: settings.engine() returns the ClaimingEngine", isinstance(gs.engine(), _SW.ClaimingEngine))

    def wrap(inner: _Inner) -> object:
        return inner if mutant == "no_engine" else _SW.ClaimingEngine(inner)

    other, inner = _Task(_fresh_job("someone_else")), _Inner(gs.STATE_UNKNOWN)
    wrap(inner).submit(other)
    state = wrap(inner).task_state(other, 1)
    check("engine: another user's task is not submitted", not inner.submitted, inner.submitted)
    check("engine: another user's task reads as queued", state == gs.STATE_QUEUE, state)

    fresh = _Task(_fresh_job())
    wrap(inner).submit(fresh)
    owner = _SW.claim_owner(fresh._job.dir)
    check(
        "engine: an unclaimed task is claimed by us, then submitted", inner.submitted == [fresh] and owner == me, owner
    )

    legacy = _Task(_fresh_job())
    state = wrap(_Inner(gs.STATE_RUNNING)).task_state(legacy, 1)
    owner = _SW.claim_owner(legacy._job.dir)
    check("engine: a running unclaimed task gets our claim, state unchanged", state == gs.STATE_RUNNING and owner == me)

    # a claim that cannot be made (here: read-only job dir; on the cluster e.g. a quota) blocks the submit
    blocked, inner = _Task(_fresh_job()), _Inner(gs.STATE_UNKNOWN)
    os.chmod(blocked._job.dir, 0o555)
    try:
        wrap(inner).submit(blocked)
    finally:
        os.chmod(blocked._job.dir, 0o755)
    check("engine: a task whose claim cannot be made is not submitted", not inner.submitted, inner.submitted)


def check_owner_hooks(gs: ModuleType, mutant: str | None) -> None:
    import sisyphus.job as sjob

    job, calls = _fresh_job("someone_else"), []
    real = gs._on_job_finished_impl, gs._shared_work
    gs._on_job_finished_impl = calls.append
    if mutant == "no_owner_hooks":
        gs._shared_work = type("_NoClaims", (), {"claimed_by_other": staticmethod(lambda d: None)})
    try:
        gs.on_job_finished(job)
    finally:
        gs._on_job_finished_impl, gs._shared_work = real
    check("hooks: our finish side effects skip another user's job", not calls, calls)

    # the other manager claims (and finishes) a job this process cached as unclaimed: the hook re-reads the claim
    late, calls = _fresh_job(), []
    _SW.claim_owner(late.dir)  # cached: unclaimed
    os.symlink(_SW._claim_target("someone_else"), os.path.join(late.dir, _SW.CLAIM))
    real_check = _SW.claimed_by_other
    if mutant == "cached_hook_owner":
        _SW.claimed_by_other = lambda d: o if (o := _SW.claim_owner(d)) not in (None, getpass.getuser()) else None
    gs._on_job_finished_impl = calls.append
    try:
        gs.on_job_finished(late)
    finally:
        gs._on_job_finished_impl, _SW.claimed_by_other = real[0], real_check
    check("hooks: a claim made after this process cached the job as unclaimed still skips our side effects", not calls)

    cleanable = sjob.Job._sis_cleanable
    if mutant == "no_owner_hooks":
        cleanable = cleanable.__wrapped__
    theirs, unclaimed = _fresh_job("someone_else"), _fresh_job()
    check("cleanup: another user's finished job is not cleanable here", cleanable(theirs) is False)
    ok = cleanable(unclaimed) is True and _SW.claim_owner(unclaimed.dir) == getpass.getuser()
    check("cleanup: an unclaimed finished job is claimed by us, then cleanable", ok)
    blocked = _fresh_job()
    os.chmod(blocked.dir, 0o555)
    try:
        ok = cleanable(blocked) is False
    finally:
        os.chmod(blocked.dir, 0o755)
    check("cleanup: a finished job whose claim cannot be made is not cleanable", ok)


_READER = """
import gzip, pickle, sys, time
class _U(pickle.Unpickler):
    def find_class(self, module, name):
        return type(name, (), {}) if module == "__main__" else super().find_class(module, name)
path, stop = sys.argv[1], time.time() + float(sys.argv[2])
bad = n = 0
while time.time() < stop:
    try:
        with gzip.open(path) as f:
            _U(f).load()
    except FileNotFoundError:
        continue
    except Exception:
        bad += 1
    n += 1
print(n, bad)
"""


def check_atomic(gs: ModuleType, mutant: str | None) -> None:
    import sisyphus.job as sjob

    patched = sjob.gzip, sjob.open
    if mutant == "in_place":
        sjob.gzip, sjob.open = gzip, open
    try:
        job = _fresh_job(base=LUSTRE_SCRATCH)
        job.blob = os.urandom(4 << 20)  # a few MB, so a write takes long enough to be caught midway
        setup = sjob.Job._sis_setup_directory  # job.py's real writer of job.save and info
        setup(job, force=True)
        save, info = job._sis_path(gs.JOB_SAVE), job._sis_path(gs.JOB_INFO)
        reader = subprocess.Popen([sys.executable, "-c", _READER, save, "8"], stdout=subprocess.PIPE, text=True)
        replaced, writes, stop = True, 0, time.time() + 8
        while time.time() < stop:
            inodes = os.stat(save).st_ino, os.stat(info).st_ino
            setup(job, force=True)
            replaced &= inodes[0] != os.stat(save).st_ino and inodes[1] != os.stat(info).st_ino
            writes += 1
        reads, bad = map(int, reader.communicate()[0].split())
        check(
            f"atomic write: {reads} reads during {writes} rewrites of job.save, none cut; each write a new file",
            bad == 0 and replaced and reads > 0,
            f"cut reads {bad}, job.save + info replaced on every write: {replaced}",
        )
        left = [n for n in os.listdir(job.dir) if n.endswith(".tmp")]
        check("atomic write: no temp file left behind", not left, left)
        shutil.rmtree(job.dir)  # the guard's own scratch dir
    finally:
        sjob.gzip, sjob.open = patched


def check_source_assert() -> None:
    with open(sys.modules["sisyphus.job"].__file__, encoding="utf-8") as f:
        source = f.read()
    _SW.assert_job_writes(source)
    changed = source.replace(
        'gzip.open(self._sis_path(gs.JOB_SAVE), "w")', 'gzip.open(self._sis_path(gs.JOB_SAVE), "wb")'
    )
    try:
        _SW.assert_job_writes(changed)
        fired = False
    except RuntimeError:
        fired = True
    check("source assertion: fires on a job.py whose job.save write changed", fired)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=MUTANTS)
    ap.add_argument("--settings", help="settings.py to load (default: the setup's)")
    args = ap.parse_args()
    if args.settings:
        os.environ["SIS_GLOBAL_SETTINGS_FILE"] = os.path.abspath(args.settings)

    import sisyphus.job  # noqa: F401  (fully imported first, as in the manager)
    import sisyphus.global_settings as gs

    global _SW
    gs.engine()  # what the manager does first: patches sisyphus.job
    _SW = gs._shared_work
    os.makedirs(LUSTRE_SCRATCH, exist_ok=True)
    tempfile.tempdir = tempfile.mkdtemp(prefix="check_shared_work_")  # stand-in job dirs, removed at the end
    check_race(args.mutant)
    check_start(gs, args.mutant)
    check_engine(gs, args.mutant)
    check_owner_hooks(gs, args.mutant)
    check_atomic(gs, args.mutant)
    check_source_assert()
    shutil.rmtree(tempfile.tempdir)
    shutil.rmtree(os.environ["STEWARD_ROOT"])
    print(f"{len(FAILS)} failed: {FAILS}" if FAILS else "all passed", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

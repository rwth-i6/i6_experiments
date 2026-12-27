"""Backfill: a SLURM job whose Sisyphus task has finished runs our own *pending* Sisyphus jobs in its leftover walltime.

``settings.py:worker_wrapper`` puts ``run`` in front of every worker call: the task runs as a child; after a clean
finish the allocation (the slot) takes a pending job that fits by its declared limit (``_misfit``), locks and
``scontrol hold``s it, runs its own batch script here and cancels the held copy once the task's usage file is fresh
(the manager reads QUEUE, then RUNNING: never RUNNABLE). The copy is cancelled if the task wrote anything, else
released (``_resolve_copy``); a lock whose copy is not confirmed resolved stays for ``sweep``. CLI: ``sweep``,
``active``, ``cancel <job dir>``. Stdlib only (the worker prefix runs this file as a script).
Protocol, failure cases and operation: ``docs/sisyphus.md`` -> Backfill.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import getpass
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any

__all__ = ["active_steals", "sweep", "wrap"]

MIN_SLOT_S = 20 * 60  # less left than this: no squeue at all
MARGIN_S = 10 * 60  # a stolen job's declared limit must end this long before the slot's
GPU_FREE_WAIT_S = 30  # leftover processes on our GPUs this long: no backfill (never killed)
CANDIDATES_CHECKED = 8  # full checks (scontrol) per pass, oldest first
POLL_S = 10  # cancel request / deadline / usage file check period while a stolen job runs
KILL_AFTER_S = 60  # SIGTERM -> SIGKILL for a stolen job past its limit or cancelled
SWEEP_MIN_AGE_S = 120  # a lock younger than this is never swept
SWEEP_CLAIM_EXPIRY_S = 15 * 60  # a ``.sweeping`` claim older than this belongs to a sweeper that died
SCANCEL_RETRY_S = (0, 5, 20)  # waits before each scancel attempt of a held copy
ACTIVE_ENV = "SIS_BACKFILL_ACTIVE"

#: submit-line options the Sisyphus SLURM engine plus settings.check_engine_limits emit; anything else -> no steal
_OPT_WITH_VALUE = {"-J", "-p", "-A", "-x", "-a", "-o"}
_OPT_EXACT = {
    "--export=NONE",
    "--export=all",
    "--mail-type=None",
    "--open-mode=append",
    "--ntasks-per-node=1",
    "--no-requeue",
}
_OPT_PREFIX = ("--mem=", "--gres=gpu:", "--cpus-per-task=", "--time=")
_OK_REASONS = {"Priority", "Resources", "None"}


# ---------------------------------------------------------------------------------------------- small helpers


def _state_dir() -> str:
    """``<setup>/work/.backfill`` (the worker's cwd is the setup root)."""
    return os.path.join(os.getcwd(), "work", ".backfill")


def _sh(cmd: list[str], timeout: float = 60) -> tuple[int, str]:
    """Run ``cmd``; (rc, stdout). Never raises (a missing binary or timeout is rc 127 / 124)."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return 124, ""
    except OSError:
        return 127, ""
    return p.returncode, p.stdout


def _log(msg: str) -> None:
    """A line on stderr (the slot's own engine log while its task runs; nowhere useful after: use ``_ledger``)."""
    print(f"[backfill] {datetime.datetime.now():%F %T} {msg}", file=sys.stderr, flush=True)


def _ledger(event: str, **fields: Any) -> None:
    """One JSON line in ``ledger.jsonl`` (the record of every steal; sacct shows a stolen copy as CANCELLED)."""
    rec = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "event": event, "user": getpass.getuser()}
    rec.update(fields)
    try:
        os.makedirs(_state_dir(), exist_ok=True)
        fd = os.open(os.path.join(_state_dir(), "ledger.jsonl"), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o660)
        try:
            os.write(fd, (json.dumps(rec) + "\n").encode())
        finally:
            os.close(fd)
    except OSError as exc:
        _log(f"ledger write failed: {exc}")


def _parse_duration(s: str) -> int | None:
    """SLURM ``[D-]HH:MM:SS`` / ``MM:SS`` / ``MM`` -> seconds; None for UNLIMITED / unparsable."""
    s = s.strip()
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", s)
    if m:
        d, h, mi, se = (int(x) if x else 0 for x in m.groups())
        if m.group(2) is None and m.group(1) is None:  # MM:SS
            return mi * 60 + se
        return ((d * 24 + h) * 60 + mi) * 60 + se
    if s.isdigit():
        return int(s) * 60
    return None


def _parse_mem_mb(s: str) -> int | None:
    """SLURM memory (``64G``, ``120000M``) -> MiB; None if unparsable."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)", s.strip())
    if not m:
        return None
    return int(float(m.group(1)) * {"K": 1 / 1024, "": 1, "M": 1, "G": 1024, "T": 1024 * 1024}[m.group(2)])


def _parse_gres(s: str) -> tuple[int, str]:
    """``gres/gpu:4`` / ``gres/gpu:hopper:2`` / ``gpu:hopper:4(S:0-1)`` / ``N/A`` -> (count, type or "")."""
    m = re.search(r"gpu(?::([A-Za-z]\w*))?:(\d+)", s or "")
    return (int(m.group(2)), m.group(1) or "") if m else (0, "")


def _scontrol_job(job_id: str) -> dict[str, str] | None:
    """``scontrol show job -o`` as a dict; ``SubmitLine`` taken whole (it contains spaces)."""
    rc, out = _sh(["scontrol", "show", "job", "-o", job_id])
    if rc != 0 or not out.strip():
        return None
    line = out.strip().splitlines()[0]
    fields: dict[str, str] = {}
    m = re.search(r" SubmitLine=(.*?) WorkDir=", line)
    if m:
        fields["SubmitLine"] = m.group(1)
        line = line[: m.start()] + " WorkDir=" + line[m.end() :]
    key = None
    for tok in line.split(" "):
        km = re.match(r"([A-Z][A-Za-z/:_]*)=(.*)", tok)
        if km:
            key = km.group(1)
            fields[key] = km.group(2)
        elif key is not None:
            fields[key] += " " + tok
    return fields


def _hostnames(hostlist: str) -> set[str] | None:
    """``n23g[0015,0018]`` -> node names (empty for none); None if ``scontrol`` fails (then treat as excluded)."""
    if not hostlist or hostlist == "(null)":
        return set()
    rc, out = _sh(["scontrol", "show", "hostnames", hostlist])
    return set(out.split()) if rc == 0 else None


def _task_files(job_dir: str, task: str, task_id: int) -> dict[str, str]:
    """Sisyphus' per-task state files ``<kind>.<task>.<id>`` of a job dir."""
    return {k: os.path.join(job_dir, f"{k}.{task}.{task_id}") for k in ("log", "usage", "error", "finished")}


def _task_finished(job_dir: str, task: str, task_id: int) -> bool:
    """Finished marker, loose or already archived into ``finished.tar.gz`` by the manager's cleanup."""
    return os.path.isfile(_task_files(job_dir, task, task_id)["finished"]) or os.path.isfile(
        os.path.join(job_dir, "finished.tar.gz")
    )


def _wrote_since(job_dir: str, task: str, task_id: int, since: float) -> bool:
    """Did the task write any state file since ``since`` (the steal's start)?"""
    paths = [*_task_files(job_dir, task, task_id).values(), os.path.join(job_dir, "finished.tar.gz")]
    for p in paths:
        try:
            if os.path.getmtime(p) >= since - 2:
                return True
        except OSError:
            pass
    return False


# ---------------------------------------------------------------------------------------------- slot + candidates


@dataclass
class Slot:
    job_id: str
    node: str
    partition: str
    account: str
    cpus: int
    mem_mb: int
    gpus: int
    gpu_type: str
    features: set[str]
    end: float


def _slot() -> Slot | None:
    """This allocation (``SLURM_JOB_ID``) and its node; None if it is not one node or ``scontrol`` fails."""
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    f = _scontrol_job(jid)
    if f is None or f.get("NumNodes") != "1":
        return None
    node = os.environ.get("SLURMD_NODENAME") or f.get("NodeList", "")
    rc, out = _sh(["scontrol", "show", "node", "-o", node])
    nf = {}
    for tok in out.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            nf[k] = v
    end_s = f.get("EndTime", "")
    try:
        end = datetime.datetime.fromisoformat(end_s).timestamp()
    except ValueError:
        return None
    gpus, _ = _parse_gres(f.get("TresPerNode", ""))
    _, node_gpu_type = _parse_gres(nf.get("Gres", ""))
    mem = _parse_mem_mb(f.get("MinMemoryNode", ""))
    if rc != 0 or mem is None or not f.get("NumCPUs", "").isdigit():
        return None
    return Slot(
        job_id=jid,
        node=node,
        partition=f.get("Partition", ""),
        account=f.get("Account", ""),
        cpus=int(f["NumCPUs"]),
        mem_mb=mem,
        gpus=gpus,
        gpu_type=node_gpu_type,
        features=set(nf.get("AvailableFeatures", "").split(",")) - {""},
        end=end,
    )


@dataclass
class Candidate:
    job_id: str  # "<array job id>_<task id>"
    array_job_id: str
    array_task_id: int
    name: str
    limit_s: int
    cpus: int
    mem_mb: int
    work_dir: str
    stdout: str
    script: str
    job_dir: str  # absolute
    task: str


def _submit_line_ok(line: str) -> str | None:
    """None if every option before ``--wrap=`` is one the Sisyphus engine emits, else the first other one."""
    head, sep, _ = line.partition(" --wrap=")
    if not sep:
        return "no --wrap"
    toks = head.split()[1:]  # [0] is the sbatch binary
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in _OPT_WITH_VALUE:
            i += 2
            continue
        if t in _OPT_EXACT or t.startswith(_OPT_PREFIX):
            i += 1
            continue
        return t
    return None


def _parse_worker(script: str, work_dir: str) -> tuple[str, str] | None:
    """(absolute job dir, task) of a ``sbatch --wrap`` script running ``sis worker [--engine E] <dir> <task>``."""
    lines = script.splitlines()
    if len(lines) < 3 or not lines[1].startswith("# This script was created by sbatch --wrap"):
        return None
    try:
        toks = shlex.split(" ".join(lines[2:]))
    except ValueError:
        return None
    for i in range(1, len(toks)):
        if toks[i] == "worker" and os.path.basename(toks[i - 1]) == "sis":
            rest = toks[i + 1 :]
            if rest[:1] == ["--engine"]:
                rest = rest[2:]
            if len(rest) < 2 or rest[0].startswith("-") or rest[1].startswith("-"):
                return None
            return os.path.normpath(os.path.join(work_dir, rest[0])), rest[1]
    return None


def _size_misfit(slot: Slot, f: dict[str, str], remaining: float) -> str | None:
    """The fit both the cheap ``squeue`` pass and the full check apply: waiting reason, account, partition, one node,
    GPUs, cpus/mem, declared time; ``f`` has ``scontrol`` keys. Why not, None if it fits."""
    if f.get("Reason") not in _OK_REASONS:
        return f"reason {f.get('Reason')}"
    if f.get("Account") != slot.account:
        return f"account {f.get('Account')}"
    if slot.partition not in f.get("Partition", "").split(",") or f.get("NumNodes") != "1":
        return f"partition {f.get('Partition')} / nodes {f.get('NumNodes')}"
    gpus, gtype = _parse_gres(f.get("TresPerNode", ""))
    if gpus != slot.gpus or (gtype and gtype != slot.gpu_type):
        return f"gres {f.get('TresPerNode')}"
    cpus, mem = f.get("NumCPUs", ""), _parse_mem_mb(f.get("MinMemoryNode", ""))
    if not cpus.isdigit() or int(cpus) > slot.cpus or mem is None or mem > slot.mem_mb:
        return f"cpus {cpus} mem {f.get('MinMemoryNode')}"
    limit = _parse_duration(f.get("TimeLimit", ""))
    if limit is None or limit > remaining - MARGIN_S:
        return f"time {f.get('TimeLimit')}"
    return None


def _misfit(slot: Slot, f: dict[str, str], remaining: float) -> str | None:
    """Why the pending job ``f`` (``scontrol show job``) can't run in this slot, None if it can."""
    if f.get("JobState") != "PENDING":
        return f"state {f.get('JobState')}"
    why = _size_misfit(slot, f, remaining)
    if why is not None:
        return why
    for k, ok in (("Dependency", "(null)"), ("ReqNodeList", "(null)"), ("Licenses", "(null)"), ("Exclusive", "NO")):
        if f.get(k, ok) != ok:
            return f"{k}={f.get(k)}"
    if f.get("Reservation") not in (None, "", "(null)"):
        return "reservation"
    feats = f.get("Features", "(null)")
    if feats not in ("(null)", "") and (re.search(r"[|\[\]*,]", feats) or not set(feats.split("&")) <= slot.features):
        return f"features {feats}"
    exc = _hostnames(f.get("ExcNodeList", ""))
    if exc is None or slot.node in exc:
        return "node excluded"
    return None


def _in_task_ids(tid: int, f: dict[str, str]) -> bool:
    """Is ``tid`` among the record's ``ArrayTaskId`` (``4``, ``1-10``, ``1-9:2``, ``1,3,5-7``, with a ``%N`` limit)?"""
    for part in f.get("ArrayTaskId", "").split("%")[0].split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+)(?::(\d+))?)?", part)
        if m:
            lo, hi, step = int(m.group(1)), int(m.group(2) or m.group(1)), int(m.group(3) or 1)
            if lo <= tid <= hi and (tid - lo) % step == 0:
                return True
    return False


def _check(slot: Slot, job_id: str, remaining: float) -> tuple[Candidate | None, str]:
    """Full check of one pending job against the slot; (candidate, "") or (None, why not)."""
    f = _scontrol_job(job_id)
    if f is None:
        return None, "scontrol failed"
    why = _misfit(slot, f, remaining)
    if why is not None:
        return None, why
    bad = _submit_line_ok(f.get("SubmitLine", ""))
    if bad is not None:
        return None, f"option {bad}"
    aid, _, tid = job_id.partition("_")  # a pending array keeps one record: ArrayTaskId may be "1-10" or "2,5%4"
    if not (aid.isdigit() and tid.isdigit()) or f.get("ArrayJobId") != aid or not _in_task_ids(int(tid), f):
        return None, "not an array element"
    rc, script = _sh(["scontrol", "write", "batch_script", job_id, "-"])
    work_dir = f.get("WorkDir", "")
    parsed = _parse_worker(script, work_dir) if rc == 0 else None
    if parsed is None or not os.path.isdir(parsed[0]):
        return None, "not a sis worker script"
    if not _in_setup(parsed[0]):
        return None, "another setup's job"  # its own slots, locks and DISABLED switch live there
    if _task_finished(parsed[0], parsed[1], int(tid)):
        return None, "task already finished"  # a stale copy: running it would run the task twice
    return (
        Candidate(
            job_id=f"{aid}_{tid}",
            array_job_id=aid,
            array_task_id=int(tid),
            name=f.get("JobName", ""),
            limit_s=_parse_duration(f["TimeLimit"]) or 0,
            cpus=int(f["NumCPUs"]),
            mem_mb=_parse_mem_mb(f["MinMemoryNode"]) or 0,
            work_dir=work_dir,
            stdout=os.path.join(parsed[0], "engine", f"{f.get('JobName', '')}.{aid}.{tid}"),  # init_worker's link
            script=script,
            job_dir=parsed[0],
            task=parsed[1],
        ),
        "",
    )


def _pending(slot: Slot, remaining: float) -> list[str]:
    """Our pending job ids that pass the cheap squeue-level fit, oldest submit first."""
    fmt = "%i|%P|%l|%D|%C|%m|%b|%r|%V|%a"
    rc, out = _sh(["squeue", "--me", "-t", "PD", "--array", "-h", "-o", fmt])
    if rc != 0:
        return []
    rows = []
    keys = ("Partition", "TimeLimit", "NumNodes", "NumCPUs", "MinMemoryNode", "TresPerNode", "Reason")
    for line in out.splitlines():
        p = [x.strip() for x in line.split("|")]
        if len(p) != 10:
            continue
        jid, submit, account = p[0], p[8], p[9]
        if _size_misfit(slot, dict(zip(keys, p[1:8]), Account=account), remaining) is not None:
            continue
        rows.append((submit, jid))
    return [jid for _, jid in sorted(rows)]


# ---------------------------------------------------------------------------------------------- locks


def _steal_dir() -> str:
    return os.path.join(_state_dir(), "steal")


def _lock_target(slot_id: str, c: Candidate) -> str:
    """The lock symlink's target string: ``v1|user|slot job id|host|unix time|job dir|task|task id``."""
    now = int(time.time())
    return f"v1|{getpass.getuser()}|{slot_id}|{socket.gethostname()}|{now}|{c.job_dir}|{c.task}|{c.array_task_id}"


@dataclass
class Lock:
    path: str
    stolen: str
    user: str
    slot: str
    host: str
    since: float
    job_dir: str
    task: str
    task_id: int


def _read_lock(path: str) -> Lock | None:
    """A lock symlink parsed; None if gone or not in this format."""
    try:
        f = os.readlink(path).split("|")
    except OSError:
        return None
    if len(f) != 8 or f[0] != "v1":
        return None
    return Lock(path, os.path.basename(path), f[1], f[2], f[3], float(f[4]), f[5], f[6], int(f[7]))


def active_steals() -> list[Lock]:
    """Every lock in ``work/.backfill/steal`` (running or not yet swept)."""
    try:
        names = os.listdir(_steal_dir())
    except FileNotFoundError:
        return []
    locks = [_read_lock(os.path.join(_steal_dir(), n)) for n in sorted(names)]
    return [lock for lock in locks if lock is not None]


def _unlock(lock_path: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(lock_path)


def _copy_state(job_id: str) -> str | None:
    """SLURM state of the (held) copy: PENDING / RUNNING / ..., "" if not in the queue, None if squeue failed."""
    rc, out = _sh(["squeue", "-h", "-j", job_id, "-o", "%T"])
    if rc == 0 and out.strip():
        return out.strip().splitlines()[0]
    # squeue -j exits 1 for a job id it no longer knows: gone only if our full listing lacks it
    rc2, listing = _sh(["squeue", "--me", "-h", "--array", "-o", "%i"])
    if rc2 != 0 or job_id in listing.split():
        return None
    return ""


def _resolve_copy(stolen: str, job_dir: str, task: str, task_id: int, since: float) -> str:
    """Cancel or release the held copy (module docstring); returns what was done."""
    state = _copy_state(stolen)
    if state is None:
        return "squeue failed"
    if not state:
        return "copy gone"
    if state != "PENDING":  # started before our hold (SLURM accepts that): only our hold to undo, never run it here
        return f"copy {state}" if _sh(["scontrol", "release", stolen])[0] == 0 else "release failed"
    if _wrote_since(job_dir, task, task_id, since):
        for delay in SCANCEL_RETRY_S:
            time.sleep(delay)
            if _sh(["scancel", stolen])[0] == 0:
                return "cancelled copy"
        return "scancel failed"
    rc, _ = _sh(["scontrol", "release", stolen])
    return "released copy" if rc == 0 else "release failed"


_FAILED = ("squeue failed", "scancel failed", "release failed")  # _resolve_copy results that leave the copy as it was


def sweep() -> int:
    """Resolve locks whose slot job is gone (our own user's locks only); number resolved."""
    me = getpass.getuser()
    locks = [lock for lock in active_steals() if lock.user == me and time.time() - lock.since > SWEEP_MIN_AGE_S]
    if not locks:
        return 0
    rc, out = _sh(["squeue", "--me", "-h", "-o", "%i %A"], timeout=20)
    if rc != 0:
        return 0
    alive = set(out.split())
    return sum(_sweep_one(lock) for lock in locks if lock.slot not in alive)


def _sweep_one(lock: Lock) -> bool:
    """Resolve one orphan lock. Sweepers exclude each other with ``<lock>.sweeping`` (a symlink: one wins; the lock
    itself stays, so no slot can take the job meanwhile) and act only if the lock is still the one they listed
    (another sweeper may have resolved it and a slot locked the job anew)."""
    claim = lock.path + ".sweeping"
    try:
        os.symlink(f"sweep|{socket.gethostname()}|{os.getpid()}|{int(time.time())}", claim)
    except FileExistsError:
        with contextlib.suppress(OSError):  # a sweeper that died: its claim expires
            if time.time() - os.lstat(claim).st_mtime > SWEEP_CLAIM_EXPIRY_S:
                os.unlink(claim)
        return False
    try:
        if _read_lock(lock.path) != lock:
            return False
        what = _resolve_copy(lock.stolen, lock.job_dir, lock.task, lock.task_id, lock.since)
        if what in _FAILED or _read_lock(lock.path) != lock:
            return False
        _unlock(lock.path)
        _ledger("sweep", stolen=lock.stolen, slot=lock.slot, job_dir=lock.job_dir, task=lock.task, result=what)
        return True
    finally:
        _unlock(claim)


# ---------------------------------------------------------------------------------------------- the slot


_stop_requested = False  # SIGTERM / SIGINT / SIGUSR1/2 reached the slot: stop backfilling


def _on_signal(signum: int, _frame: Any) -> None:
    """Stop backfilling (the task itself gets SLURM's signal directly: same cgroup)."""
    global _stop_requested
    _stop_requested = True


def _gpus_free() -> bool:
    """No compute process on our GPUs (leftovers of the finished task), waiting at most ``GPU_FREE_WAIT_S``. Only the
    allocation's GPUs (``-i $CUDA_VISIBLE_DEVICES``): another job on another GPU of a shared node is not ours."""
    query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    ours = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not ours or ours == "NoDevFiles":
        return False  # a GPU slot whose GPUs we can't name: no backfill
    query += ["-i", ours]
    deadline = time.time() + GPU_FREE_WAIT_S
    while True:
        rc, out = _sh(query, timeout=30)
        if rc == 0 and not out.strip():
            return True
        if time.time() >= deadline:
            return False
        time.sleep(5)


def _in_setup(job_dir: str) -> bool:
    """The job dir lies in the cwd's ``work/``: a real Sisyphus worker (not, say, a guard driving worker_wrapper)."""
    work = os.path.realpath(os.path.join(os.getcwd(), "work"))
    return os.path.isdir(work) and os.path.realpath(job_dir).startswith(work + os.sep)


def _disabled() -> bool:
    return os.path.exists(os.path.join(_state_dir(), "DISABLED"))


def _cancel_requested(stolen: str) -> bool:
    return os.path.exists(os.path.join(_state_dir(), "cancel", stolen))


def _child_env(c: Candidate, slot: Slot, tmp: str) -> dict[str, str]:
    """The slot's env with the stolen job's identity: Sisyphus reads task id and engine log name from these."""
    env = dict(os.environ)
    env.update(
        {
            ACTIVE_ENV: slot.job_id,
            "SLURM_JOB_NAME": c.name,
            "SLURM_ARRAY_JOB_ID": c.array_job_id,
            "SLURM_ARRAY_TASK_ID": str(c.array_task_id),
            "SLURM_CPUS_PER_TASK": str(c.cpus),
            "SLURM_MEM_PER_NODE": str(c.mem_mb),
            "TMPDIR": tmp,
        }
    )
    return env


def _group_alive(pgid: int) -> bool:
    """Is any process of the process group ``pgid`` left?"""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill(p: subprocess.Popen, term_wait: float) -> bool:
    """End the stolen job's whole process group (its shell leader may exit before a child that handles SIGTERM):
    SIGTERM, ``term_wait`` s, then SIGKILL; True once no process of the group is left. Polls, never spins."""
    for sig, wait in ((signal.SIGTERM, term_wait), (signal.SIGKILL, 30)):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, sig)
        end = time.time() + wait
        while time.time() < end:
            p.poll()
            if p.returncode is not None and not _group_alive(p.pid):
                return True
            time.sleep(0.5)
    return not _group_alive(p.pid)


def _settle(c: Candidate, since: float) -> tuple[bool, str]:
    """``_resolve_copy`` for ``c``: (copy confirmed resolved, what was done)."""
    what = _resolve_copy(c.job_id, c.job_dir, c.task, c.array_task_id, since)
    return what not in _FAILED, what


def _launch(slot: Slot, c: Candidate, tmp: str) -> subprocess.Popen:
    """Start ``c``'s own batch script in its WorkDir, output appended to its engine log, in its own process group."""
    script = os.path.join(tmp, "batch_script.sh")
    with open(script, "w") as fh:
        fh.write(c.script)
    os.makedirs(os.path.dirname(c.stdout), exist_ok=True)
    with open(c.stdout, "a") as out:
        out.write(f"[backfill] {datetime.datetime.now():%F %T} running in SLURM job {slot.job_id} on {slot.node}\n")
        out.flush()
        return subprocess.Popen(
            ["/bin/sh", script],
            cwd=c.work_dir,
            env=_child_env(c, slot, tmp),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def _kill_reason(c: Candidate, deadline: float) -> str:
    """Why the running stolen job must stop now ("" = it may go on)."""
    if time.time() > deadline:
        return "time limit"
    if _cancel_requested(c.job_id):
        return "cancel request"
    return "slot stopping" if _stop_requested else ""


def _usage_fresh(c: Candidate, since: float) -> bool:
    """The stolen task's usage file was written since the steal and its log exists: the manager reads RUNNING."""
    files = _task_files(c.job_dir, c.task, c.array_task_id)
    try:
        return os.path.getmtime(files["usage"]) >= since - 2 and os.path.isfile(files["log"])
    except OSError:
        return False


def _watch(p: subprocess.Popen, c: Candidate, since: float) -> tuple[int, str, bool, str]:
    """Wait for the stolen job; cancel the held copy once its usage file is fresh; kill it on ``_kill_reason``.
    Returns (rc, kill reason or "", copy resolved, what ``_settle`` did or "")."""
    deadline, copy_done, what = time.time() + c.limit_s, False, ""
    while True:
        try:
            return p.wait(timeout=POLL_S), "", copy_done, what
        except subprocess.TimeoutExpired:
            pass
        if not copy_done and _usage_fresh(c, since):
            copy_done, what = _settle(c, since)
        reason = _kill_reason(c, deadline)
        if reason:
            _kill(p, KILL_AFTER_S)
            return p.wait(), reason, copy_done, what


def _run_stolen(slot: Slot, c: Candidate, lock_path: str, since: float) -> int:
    """Hold is in place: run the job, cancel the held copy once it runs, return its rc (1 if killed)."""
    tmp = tempfile.mkdtemp(prefix="backfill_", dir=os.environ.get("TMPDIR") or "/tmp")
    copy_done = False
    try:
        p = _launch(slot, c, tmp)
        _ledger("start", stolen=c.job_id, slot=slot.job_id, node=slot.node, job_dir=c.job_dir, task=c.task)
        rc, killed, copy_done, what = _watch(p, c, since)
        if _group_alive(p.pid) and not _kill(p, 5):  # leftovers of a finished job too, as SLURM would at job end
            killed = killed or "leftover processes"
        if not copy_done:
            copy_done, what = _settle(c, since)
        _ledger("end", stolen=c.job_id, slot=slot.job_id, job_dir=c.job_dir, task=c.task, rc=rc, killed=killed,
                seconds=int(time.time() - since), copy=what)  # fmt: skip
        return 1 if killed else rc
    finally:
        if not copy_done:
            copy_done = _settle(c, since)[0]
        if copy_done:
            _unlock(lock_path)  # else the lock stays: sweep resolves the copy once this slot is gone
        with contextlib.suppress(OSError):
            os.unlink(os.path.join(_state_dir(), "cancel", c.job_id))
        shutil.rmtree(tmp, ignore_errors=True)


def _steal(slot: Slot, c: Candidate) -> int | None:
    """Lock + hold + run ``c``; None if it could not be taken (try the next one), else its rc."""
    os.makedirs(_steal_dir(), exist_ok=True)
    lock_path = os.path.join(_steal_dir(), c.job_id)
    since = time.time()
    try:
        os.symlink(_lock_target(slot.job_id, c), lock_path)
    except FileExistsError:
        return None
    rc, _ = _sh(["scontrol", "hold", c.job_id])
    if rc != 0:  # refused, or applied with the reply lost: undo whatever happened; the lock goes once confirmed
        if _settle(c, since)[0]:
            _unlock(lock_path)
        return None
    rc_q, out = _sh(["squeue", "-h", "-j", c.job_id, "-o", "%T|%r"])
    if rc_q == 0 and out.startswith("PENDING|JobHeld") and not _stop_requested:
        return _run_stolen(slot, c, lock_path, since)
    # started before the hold (SLURM says rc 0 anyway), gone, unknown, or stopping: nothing ran here, so undo our
    # hold; the lock goes only once that is confirmed, else ``sweep`` finishes it after this slot
    if _settle(c, since)[0]:
        _unlock(lock_path)
    return None


def backfill(job_dir: str, task: str) -> None:
    """The slot loop (module docstring), after the slot's own task finished cleanly."""
    task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "1"))
    if not _in_setup(job_dir) or _disabled() or not _task_finished(job_dir, task, task_id):
        return
    slot = _slot()
    if slot is None or slot.gpus == 0:  # GPU jobs only: that is where the queue wait is
        return
    for _ in range(1000):
        if _stop_requested or _disabled():
            return
        remaining = slot.end - time.time()
        if remaining < MIN_SLOT_S:
            return
        if not _gpus_free():
            _ledger("pass", slot=slot.job_id, result="gpus busy")
            return
        tried = []
        stolen_rc = None
        for jid in _pending(slot, remaining)[:CANDIDATES_CHECKED]:
            c, why = _check(slot, jid, remaining)
            if c is None:
                tried.append(f"{jid}: {why}")
                continue
            stolen_rc = _steal(slot, c)
            if stolen_rc is not None:
                break
            tried.append(f"{jid}: lost race")
        if stolen_rc is None:
            _ledger("pass", slot=slot.job_id, remaining_min=int(remaining / 60), result="nothing fits", tried=tried)
            return
        if stolen_rc != 0:
            return


def run(job_dir: str, task: str, call: list[str]) -> int:
    """Worker prefix: the task as a child (same process group: SLURM signals reach it as before), then backfill."""
    if os.environ.get(ACTIVE_ENV) or not os.environ.get("SLURM_JOB_ID"):
        os.execvp(call[0], call)
    try:
        if _in_setup(job_dir):
            sweep()
    except Exception as exc:  # noqa: BLE001 - a sweep problem must never stop the task from starting
        _log(f"sweep failed: {exc!r}")
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1, signal.SIGUSR2):
        signal.signal(sig, _on_signal)
    p = subprocess.Popen(call)
    while True:
        try:
            rc = p.wait()
            break
        except InterruptedError:
            continue
    if rc == 0 and not _stop_requested:
        try:
            backfill(job_dir, task)
        except Exception as exc:  # noqa: BLE001 - the task's own result must stand whatever backfill does
            _log(f"backfill failed: {exc!r}")
            _ledger("error", slot=os.environ.get("SLURM_JOB_ID"), error=repr(exc))
    return rc if rc >= 0 else 128 - rc


def wrap(job_dir: str, task_name: str, call: list[str]) -> list[str]:
    """``call`` behind ``run`` (for ``settings.py:worker_wrapper``)."""
    return [sys.executable, os.path.abspath(__file__), "run", os.path.abspath(job_dir), task_name, "--", *call]


def main(argv: list[str]) -> int:
    """CLI: ``run`` (worker prefix), ``sweep``, ``active [--json]``, ``cancel <job dir>...``."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("job_dir")
    r.add_argument("task")
    r.add_argument("call", nargs=argparse.REMAINDER)
    sub.add_parser("sweep")
    a = sub.add_parser("active")
    a.add_argument("--json", action="store_true")
    c = sub.add_parser("cancel")
    c.add_argument("job_dirs", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        call = args.call[1:] if args.call[:1] == ["--"] else args.call
        return run(args.job_dir, args.task, call)
    if args.cmd == "sweep":
        print(f"resolved {sweep()} stale lock(s)")
        return 0
    if args.cmd == "active":
        locks = active_steals()
        if args.json:
            print(json.dumps([lock.__dict__ for lock in locks]))
            return 0
        for lock in locks:
            age = int((time.time() - lock.since) / 60)
            print(f"{lock.stolen}  slot {lock.slot} on {lock.host}  {age} min  {lock.job_dir} {lock.task}")
        return 0
    if args.cmd == "cancel":
        wanted = {os.path.abspath(d) for d in args.job_dirs}
        os.makedirs(os.path.join(_state_dir(), "cancel"), exist_ok=True)
        hits = [lock for lock in active_steals() if os.path.abspath(lock.job_dir) in wanted]
        for lock in hits:
            open(os.path.join(_state_dir(), "cancel", lock.stolen), "w").close()
            print(f"cancel requested: {lock.stolen} ({lock.job_dir}) in slot {lock.slot}")
        return 0 if hits else 1
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

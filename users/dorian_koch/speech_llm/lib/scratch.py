"""Per-job scratch dirs: node-local when the batch system gives one, the job dir otherwise."""

import os
import shutil
import tempfile
from pathlib import Path

#: A staging dir must be real disk with room. Both halves are load-bearing:
#:
#: * **tmpfs/ramfs pages count against the job's cgroup memory limit.** Staging B6's 12,000 clips
#:   (~5.7 GB) on a RAM-backed $TMPDIR turns a disk problem into an OOM kill -- and a confusing one,
#:   because psutil's RSS does NOT include those pages, so the log shows ~9.6 GB against a 16 G
#:   limit right up to the moment the kernel kills the step. Suspected cause of the 46-minute OOM
#:   of SpeechInference.uziPMiwrfY8G on c25g (2026-09-11); c23ms hands out a 1.5 TB NVMe instead, so
#:   probing one partition says nothing about another.
#: * **Free space**, because a node-local disk is shared with every other job on that node.
MIN_SCRATCH_BYTES = 20 * 1024**3


def usable_scratch(path: str) -> bool:
    """True if ``path`` is disk-backed (not tmpfs/ramfs) and has room to stage a corpus."""
    try:
        best, fstype = "", ""
        real = os.path.realpath(path)
        with open("/proc/mounts") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp = parts[1]
                if (real == mp or real.startswith(mp.rstrip("/") + "/")) and len(mp) > len(best):
                    best, fstype = mp, parts[2]
        if fstype in ("tmpfs", "ramfs"):
            print(f"[clips] {path} is {fstype} (RAM-backed) -- staging on the job dir instead", flush=True)
            return False
        st = os.statvfs(path)
        free = st.f_bavail * st.f_frsize
        if free < MIN_SCRATCH_BYTES:
            print(f"[clips] {path} has only {free / 1024**3:.1f} GB free -- staging on the job dir", flush=True)
            return False
        return True
    except OSError:
        return False


def fresh_scratch(p: Path) -> Path:
    """``p`` emptied: off the batch system ``node_local_scratch`` falls back to the job dir, where a failed attempt's
    files stay (the torch_home copy, the ASR shard dirs) and the retry would trip over them."""
    shutil.rmtree(p, ignore_errors=True)
    p.mkdir(parents=True)
    return p


def node_local_scratch(name: str, *, fresh: bool = False) -> Path:
    """Per-job scratch dir for loose wavs; ``fresh``: emptied first.

    Inside a SLURM job with a usable ``$TMPDIR`` (node-local disk, see ``usable_scratch``): a NEW ``mkdtemp`` dir per
    call (``name`` only its prefix), always empty, never shared; SLURM removes it with the job. Otherwise (login node,
    mini_task, unusable ``$TMPDIR``): the job-dir path ``name`` (``$TMPDIR`` there is shared by all local jobs).
    Single-node jobs only: a multi-node job needs shared storage.
    """
    base = os.environ.get("TMPDIR") if os.environ.get("SLURM_JOB_ID") else None
    if base and os.path.isdir(base) and usable_scratch(base):
        return Path(tempfile.mkdtemp(prefix=f"{name}.", dir=base))
    p = Path(name).absolute()
    if fresh:
        return fresh_scratch(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

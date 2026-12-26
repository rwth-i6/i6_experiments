"""Per-job scratch dirs: node-local when the batch system gives one, the job dir otherwise."""

import os
import shutil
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
    """Per-job NODE-LOCAL scratch for loose wavs, falling back to the job work dir; ``fresh``: emptied first.

    SLURM sets ``$TMPDIR`` to ``/w0/tmp/slurm_<user>.<jobid>`` -- a 1.5 TB node-local NVMe with
    ~1.4 TB free, created and cleaned per job (measured 2026-09-11, probe job 3984135).

    This exists because ``storage="hf"`` saved inodes at WRITE time and spent them straight back
    at READ time. ``materialise_clips`` unpacks an arrow corpus to one wav per clip for the
    offline drivers, and the same is true of the reply scratch before it is packed; on B6's
    12,000-clip corpus that is ~24,000 project inodes per job. Four evals ran at once on
    2026-09-11, exhausted ``/hpcwork/p0023999``'s inode quota, and stalled the whole graph with
    ``[Errno 122]``. Node-local costs ZERO project inodes and is faster for many small files.

    ⚠ Node-local only works because these jobs are single-node -- the per-GPU fan-out
    puts every worker on the same node. A multi-node job would need shared storage
    and should not use this.

    Outside a SLURM job (login node, mini_task) it is the job-dir path: there ``$TMPDIR`` is shared by every local job.
    """
    base = os.environ.get("TMPDIR") if os.environ.get("SLURM_JOB_ID") else None
    p = Path(base) / name if base and os.path.isdir(base) and usable_scratch(base) else Path(name).absolute()
    if fresh:
        return fresh_scratch(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

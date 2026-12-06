"""Checksummed job outputs: ``SHA256SUMS`` beside the files, hashed BEFORE they reach /hpcwork, verified after.

Why: on 2026-11-26..28 /hpcwork (Lustre) stored right-size files holding zeros or foreign bytes while every write
returned success (BayLing/Lychee SpeechInference arrows, Haru listening wavs); the producing jobs finished and only a
later job failed, or nothing failed at all. ``file_tree_store.verify_tree`` re-read the packed tree right after
writing and passed, because that read is served from the client's page cache, not the storage server.

So a dataset is written node-local first (``$TMPDIR``), every file is hashed there, copied to the target, and read
back with ``O_DIRECT`` (bypassing the page cache; fallback: fsync + ``POSIX_FADV_DONTNEED`` + read) and compared. A
mismatch is retried, then raises. The hashes go into ``SHA256SUMS`` in ``sha256sum`` format (``<hex>  <relpath>``), so
``cd <dir> && sha256sum -c SHA256SUMS`` checks a copy by hand. Readers do not check it (a later decision); it records
what the job meant to write.
"""

from __future__ import annotations

import hashlib
import mmap
import os
import shutil
import tempfile

SUMS_NAME = "SHA256SUMS"
_CHUNK = 8 * 1024 * 1024  # multiple of every block size O_DIRECT may require
_ATTEMPTS = 3


def sha256_file(path) -> str:
    """Plain (cached) sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(_CHUNK):
            h.update(b)
    return h.hexdigest()


def _sha256_direct(path) -> str | None:
    """sha256 read with O_DIRECT (from the storage server, not the page cache); None if O_DIRECT is unavailable."""
    flag = getattr(os, "O_DIRECT", None)
    if flag is None:
        return None
    try:
        fd = os.open(path, os.O_RDONLY | flag)
    except OSError:
        return None
    buf = mmap.mmap(-1, _CHUNK)  # page-aligned, as O_DIRECT needs
    h = hashlib.sha256()
    try:
        while True:
            n = os.readv(fd, [buf])
            if n <= 0:
                break
            h.update(memoryview(buf)[:n])
            if n < _CHUNK:
                break  # EOF: a further read would start at an unaligned offset
    except OSError:
        return None
    finally:
        os.close(fd)
        buf.close()
    return h.hexdigest()


def sha256_uncached(path) -> tuple[str, str]:
    """(sha256, mode) of ``path`` as stored: O_DIRECT, else fsync + drop the cached pages + read."""
    d = _sha256_direct(path)
    if d is not None:
        return d, "o_direct"
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return sha256_file(path), "fadvise"


def _copy_once(src, dst) -> None:
    shutil.copyfile(src, dst)
    fd = os.open(dst, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _relfiles(root) -> list[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        out.extend(os.path.relpath(os.path.join(dirpath, n), root) for n in sorted(filenames))
    return [r for r in out if r != SUMS_NAME]


def copy_tree_checksummed(stage_dir, out_dir) -> dict[str, str]:
    """Copy every file of ``stage_dir`` (trusted, node-local) into ``out_dir``, verify each copy uncached, then write
    ``out_dir/SHA256SUMS``. Raises ``RuntimeError`` if a copy still differs after ``_ATTEMPTS`` tries."""
    want = {r: sha256_file(os.path.join(stage_dir, r)) for r in _relfiles(stage_dir)}
    os.makedirs(out_dir, exist_ok=True)
    stale = os.path.join(out_dir, SUMS_NAME)
    if os.path.lexists(stale):
        os.remove(stale)  # a rerun into the same dir: never leave sums that describe the previous write
    modes = set()
    for rel, digest in want.items():
        dst = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        got = None
        for _ in range(_ATTEMPTS):
            _copy_once(os.path.join(stage_dir, rel), dst)
            got, mode = sha256_uncached(dst)
            modes.add(mode)
            if got == digest:
                break
            print(f"[checksum] {dst}: stored sha256 {got[:12]} != written {digest[:12]}, copying again", flush=True)
        if got != digest:
            raise RuntimeError(
                f"{dst}: the stored copy differs from what was written after {_ATTEMPTS} attempts "
                f"(sha256 {got} != {digest}); the storage is corrupting writes"
            )
    tmp = stale + ".tmp"
    with open(tmp, "w") as f:
        f.writelines(f"{d}  {r}\n" for r, d in sorted(want.items()))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, stale)
    print(
        f"[checksum] {out_dir}: {len(want)} files verified ({'/'.join(sorted(modes)) or '-'}), {SUMS_NAME} written",
        flush=True,
    )
    return want


def save_to_disk_checksummed(dataset, out_path) -> dict[str, str]:
    """``dataset.save_to_disk(out_path)``, written node-local first and copied with ``copy_tree_checksummed``."""
    stage = tempfile.mkdtemp(prefix="save_checksummed.")
    try:
        dataset.save_to_disk(os.path.join(stage, "ds"))
        return copy_tree_checksummed(os.path.join(stage, "ds"), str(out_path))
    finally:
        shutil.rmtree(stage, ignore_errors=True)

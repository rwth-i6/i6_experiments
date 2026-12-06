"""A directory tree stored as ONE arrow dataset: the MFDB (Moshified FDB) output store.

The MFDB inference output is a tree ``<item>/{output.wav, output.json, transcription.json, pause.json, ...}``: the
benchmark's own NeMo ASR (``asr.py``) and evaluators (``evaluate.py``) walk it by file name, and we run both
unmodified. As files it costs ~6 inodes per item, ~1,300 per task -- 306K inodes over 433 finished jobs on
2026-10-14, the largest consumer on the inode-bound ``/hpcwork/p0023999``. Stored here it costs
~3, and every reader gets a real directory back for the duration of its run (``tree_root``).

Layout: one row per regular file, ``relpath`` (POSIX, relative to the tree root) and ``data`` (the file's bytes,
verbatim). Since 2026-12-06 a PCM_16 ``.wav`` is stored as exact FLAC instead (``data`` = the FLAC, ``wav_head`` /
``wav_tail`` = the WAV bytes around its sample data; null on verbatim rows and absent in older trees), only when it
rebuilds byte for byte. Either way unpacking reproduces every file byte for byte, so the benchmark code sees exactly
what it would have seen on the original tree. Directories are implied by the paths (an empty directory is not
representable; ``pack_tree`` refuses one rather than dropping it silently).

Both layouts are supported forever, told apart by looking at the path (``is_tree_dataset``), like ``clip_store``:

    with tree_root(path) as root:     # an arrow tree OR a plain dir -- the caller does not care
        run_evaluator(root)

``pack_tree`` validates every ``.json`` it packs: a quota-killed write left ``output.json`` files padded with NUL
bytes on 2026-10-13, and the MFDB eval only failed much later, in another job. Packing is where that is caught.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

try:
    from ..workers.clip_codec import wav_to_flac
except ImportError:  # run as a script (``python file_tree_store.py unpack``: evalstats, guards): no package
    sys.path.append(str(Path(__file__).resolve().parent.parent / "workers"))
    from clip_codec import wav_to_flac

COL_RELPATH = "relpath"
COL_DATA = "data"
#: Set only on a ``.wav`` row stored as FLAC: the file is ``wav_head`` + the FLAC's int16 frames + ``wav_tail``.
COL_WAV_HEAD = "wav_head"
COL_WAV_TAIL = "wav_tail"

#: Bytes per staged part. Arrow's binary offsets are int32, so one chunk may not exceed 2 GiB; parts are flushed far
#: below that, which also bounds the memory a pack holds (one part's file bytes).
_MAX_BYTES_PER_PART = 256 * 1024 * 1024


def is_tree_dataset(path: str | os.PathLike) -> bool:
    """True if ``path`` is a tree packed by ``pack_tree`` (not a plain dir, and not a ``clip_store`` dataset)."""
    p = Path(path)
    info = p / "dataset_info.json"
    if not ((p / "state.json").is_file() and info.is_file()):
        return False
    try:
        features = json.loads(info.read_text()).get("features", {})
    except (OSError, ValueError):
        return False
    return COL_RELPATH in features and COL_DATA in features


def _walk(src: Path) -> list[str]:
    """Sorted POSIX relpaths of every regular file under ``src``; raises on symlinks and empty dirs."""
    out = []
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames.sort()
        d = Path(dirpath)
        if d != src and not dirnames and not filenames:
            raise ValueError(f"empty directory {d} cannot be represented in a packed tree")
        for name in sorted(filenames):
            f = d / name
            if f.is_symlink() or not f.is_file():
                raise ValueError(f"{f} is not a regular file; pack_tree stores regular files only")
            out.append(f.relative_to(src).as_posix())
    return out


def _wav_data_offset(raw: bytes) -> int | None:
    """Offset of the sample bytes in a RIFF/WAVE file (the ``data`` chunk's payload), else None."""
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return None
    pos = 12
    while pos + 8 <= len(raw):
        size = int.from_bytes(raw[pos + 4 : pos + 8], "little")
        if raw[pos : pos + 4] == b"data":
            return pos + 8
        pos += 8 + size + (size & 1)
    return None


def _flac_frames(flac: bytes) -> bytes:
    """The interleaved little-endian int16 frames a PCM_16 FLAC holds (a PCM_16 WAV's sample bytes)."""
    import numpy as np
    import soundfile as sf

    x, _ = sf.read(io.BytesIO(flac), dtype="int16", always_2d=True)
    return x.astype(np.dtype("<i2"), copy=False).tobytes()


def wav_as_flac(raw: bytes) -> tuple[bytes, bytes, bytes] | None:
    """``(flac, head, tail)`` with ``head + frames(flac) + tail == raw`` for a PCM_16 WAV, else None (kept verbatim)."""
    off = _wav_data_offset(raw)
    flac = wav_to_flac(raw) if off is not None else None
    if flac is None:
        return None
    frames = _flac_frames(flac)
    head, tail = raw[:off], raw[off + len(frames) :]
    return (flac, head, tail) if head + frames + tail == raw else None


def _file_bytes(row) -> bytes:
    """A row's file bytes: ``data`` verbatim, or the WAV rebuilt from its FLAC row."""
    head = row.get(COL_WAV_HEAD)
    if head is None:
        return row[COL_DATA]
    return head + _flac_frames(row[COL_DATA]) + row[COL_WAV_TAIL]


def pack_tree(src_dir, out_path, *, validate_json: bool = True) -> int:
    """Pack every regular file under ``src_dir`` into an arrow dataset at ``out_path``; returns the file count.

    ``validate_json``: ``json.loads`` every ``*.json`` first and raise naming the file (NUL holes, truncation).
    A PCM_16 ``.wav`` is stored as exact FLAC (``wav_as_flac``), anything else verbatim.
    The dataset is re-read and compared byte for byte against the source before this returns.
    That re-read is served from the page cache, so it is not a storage check; the copy to ``out_path`` is verified
    uncached and recorded in ``SHA256SUMS`` (``output_checksums``).
    """
    from datasets import Dataset, Features, Value, concatenate_datasets, load_from_disk

    from .output_checksums import save_to_disk_checksummed

    src = Path(src_dir)
    rels = _walk(src)
    if not rels:
        raise ValueError(f"no files under {src} -- refusing to write an empty tree")
    if validate_json:
        bad = []
        for r in rels:
            if r.endswith(".json"):
                try:
                    json.loads((src / r).read_bytes())
                except ValueError as exc:
                    bad.append(f"{r}: {exc}")
        if bad:
            raise ValueError(f"{len(bad)} invalid json file(s) under {src}: {bad[:5]}")

    features = Features(
        {
            COL_RELPATH: Value("string"),
            COL_DATA: Value("binary"),
            COL_WAV_HEAD: Value("binary"),
            COL_WAV_TAIL: Value("binary"),
        }
    )
    out_path = str(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    # Staging honours $TMPDIR (node-local on SLURM): the parts never land on the volume being written to.
    tmpdir = tempfile.mkdtemp(prefix="pack_tree.")
    loaded = []
    try:
        parts, rows, used = [], {c: [] for c in features}, 0

        def flush():
            nonlocal rows, used
            if rows[COL_RELPATH]:
                part = os.path.join(tmpdir, f"part{len(parts):05d}")
                Dataset.from_dict(rows, features=features).save_to_disk(part)
                parts.append(part)
            rows, used = {c: [] for c in features}, 0

        for r in rels:
            data = (src / r).read_bytes()
            flac = wav_as_flac(data) if r.endswith(".wav") else None
            data, head, tail = flac if flac is not None else (data, None, None)
            if used and used + len(data) > _MAX_BYTES_PER_PART:
                flush()
            rows[COL_RELPATH].append(r)
            rows[COL_DATA].append(data)
            rows[COL_WAV_HEAD].append(head)
            rows[COL_WAV_TAIL].append(tail)
            used += len(data)
        if not parts:
            save_to_disk_checksummed(Dataset.from_dict(rows, features=features), out_path)
        else:
            flush()
            loaded = [load_from_disk(p) for p in parts]
            save_to_disk_checksummed(concatenate_datasets(loaded), out_path)
    finally:
        del loaded
        shutil.rmtree(tmpdir, ignore_errors=True)

    bad = verify_tree(out_path, src)
    if bad:
        raise RuntimeError(f"packed tree {out_path} differs from {src}: {bad}")
    return len(rels)


def iter_tree(path):
    """Yield ``(relpath, bytes)`` for every file of a packed tree, sequentially (one row live at a time); a FLAC row
    yields its original WAV bytes."""
    from datasets import load_from_disk

    ds = load_from_disk(str(path))
    for row in ds:
        yield row[COL_RELPATH], _file_bytes(row)


def verify_tree(path, src_dir) -> str | None:
    """None if the packed tree at ``path`` holds exactly the regular files of ``src_dir``, byte for byte."""
    src = Path(src_dir)
    want = set(_walk(src))
    seen = set()
    for rel, data in iter_tree(path):
        if rel in seen:
            return f"{rel} packed twice"
        if rel not in want:
            return f"{rel} not in the source"
        seen.add(rel)
        if (src / rel).read_bytes() != data:
            return f"{rel} differs"
    return None if seen == want else f"{len(want - seen)} source file(s) missing, e.g. {sorted(want - seen)[:3]}"


def materialise_tree(path, out_dir) -> Path:
    """Write a packed tree back out as files under ``out_dir`` (created); returns ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = out.resolve()
    for rel, data in iter_tree(path):
        f = (out / rel).resolve()
        if root not in f.parents:
            raise ValueError(f"packed path {rel!r} escapes the tree root")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    return out


@contextlib.contextmanager
def tree_root(path, *, name: str = "speech_output", writable: bool = False):
    """A real directory with the tree at ``path``: ``path`` itself if it is a plain dir, else a temporary unpack.

    The unpack goes to ``$TMPDIR/<tmp>/<name>`` (node-local on SLURM, local disk on the login node) and is deleted on
    exit, so anything a reader writes into it (``eval_user_interruption`` writes ``rating.json`` per item) never
    touches the stored output. ``name`` keeps the root's last component equal to the original
    (``.../speech_output``), so per-item paths in evaluator logs parse the same (``evalstats._mfdb_item_of``).

    A plain dir is yielded in place unless ``writable``: then it is copied too, because a caller that writes into it
    (older, pre-2026-10-14 SpeechInference outputs are plain) would otherwise modify the stored output.
    """
    if not is_tree_dataset(path) and not writable:
        yield str(path)
        return
    tmp = tempfile.mkdtemp(prefix="tree_root.")
    try:
        if is_tree_dataset(path):
            yield str(materialise_tree(path, os.path.join(tmp, name)))
        else:
            yield shutil.copytree(str(path), os.path.join(tmp, name))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    # ``python file_tree_store.py unpack <packed> <out_dir>``: for readers in a venv without ``datasets`` (the analysis
    # scripts under the fdb_eval venv go through ``analysis/evalstats.fdb_tree_dir``, which calls this).
    import sys

    assert len(sys.argv) == 4 and sys.argv[1] == "unpack", "usage: file_tree_store.py unpack <packed> <out_dir>"
    assert is_tree_dataset(sys.argv[2]), f"{sys.argv[2]} is not a packed tree"
    print(materialise_tree(sys.argv[2], sys.argv[3]))

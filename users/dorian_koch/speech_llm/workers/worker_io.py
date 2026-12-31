"""I/O helpers shared by the standalone i6 worker scripts (progress marker, clip-store reader, audio load, and the
pipe protocol of ``speech_annotate_worker`` / ``ru_stress_worker`` / ``qwen3_tts_worker``: ``read_msg`` /
``write_msg``).

The workers (``whisper_/parakeet_benchmark_inference.py``, ``voicebench_responses.py``, ``chatterbox_inference.py``,
``moshi_annotate_inference.py``) run as ``python <script>`` under a job venv with neither sisyphus nor i6_experiments
importable, so this module imports neither (``common.py``'s first line imports sisyphus). It sits next to
them like ``clip_codec`` and is imported the same way: ``from .worker_io import ...`` as part of the package, else
``from worker_io import ...`` (the script's directory is ``sys.path[0]``). numpy, soundfile, torch and ``datasets``
are imported inside the functions that need them: the voicebench venv has no ``datasets``, the chatterbox/annotate
workers need none of the audio helpers. ``common.write_progress`` re-exports :func:`write_progress`.
"""

import contextlib
import json
import os
import pickle
import struct

try:  # imported as part of the package (tests)
    from .clip_codec import decode_row
except ImportError:  # run as a script under the job venv: the sibling file
    from clip_codec import decode_row

TARGET_SR = 16000


def read_msg(f):
    """One message of the workers' pipe protocol (8-byte little-endian length + pickle); None at end of stream."""
    head = f.read(8)
    if len(head) < 8:
        return None
    (n,) = struct.unpack("<Q", head)
    return pickle.loads(f.read(n))


def write_msg(f, obj) -> None:
    b = pickle.dumps(obj, protocol=5)
    f.write(struct.pack("<Q", len(b)))
    f.write(b)
    f.flush()


def write_json_atomic(path: str, data, **dump_kw) -> None:
    """``data`` as JSON at ``path`` through a unique temp name and ``os.replace``: a reader never sees a cut file.

    The file, and any directory this creates, gets its directory's permissions whatever the writer's umask (never
    world-writable): teammates sharing the work dir read what either one's manager or job writes. Also the fused-job
    records' writer (``misc/fused_jobs.py``)."""
    import uuid

    d = os.path.dirname(os.path.abspath(path))
    _makedirs_like_parent(d)
    tmp = os.path.join(d, f".{os.path.basename(path)}.{uuid.uuid4().hex}")
    try:
        with open(tmp, "x", encoding="utf-8") as f:
            json.dump(data, f, **dump_kw)
        os.chmod(tmp, os.stat(d).st_mode & 0o664)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _makedirs_like_parent(d: str) -> None:
    """``os.makedirs(d, exist_ok=True)``, each new directory with its parent's permissions instead of the umask's."""
    if os.path.isdir(d):
        return
    parent = os.path.dirname(d)
    _makedirs_like_parent(parent)
    try:
        os.mkdir(d)
    except FileExistsError:
        return
    os.chmod(d, os.stat(parent).st_mode & 0o7775)


def write_progress(done: float, total: float, path: str = "progress.json", **extra) -> None:
    """The ``{done, total}`` marker (plus ``extra`` fields) that ``Job.completed_fraction`` reads; a relative ``path``
    lands in the cwd, the job work dir. Progress is a display, never a reason to fail the job: a failed write is
    swallowed. ``speech_llm.full_duplex.common.progress_marker`` is its copy for the drivers that cannot import this
    module; ``check_group_readable_writes.py`` keeps the two byte-identical."""
    with contextlib.suppress(OSError):
        write_json_atomic(path, {"done": int(done), "total": int(total), **extra})


class LazyArrowClips:
    """Arrow clip store decoded ONE clip per lookup (``index -> (samples, sample_rate)``).

    The eager ``{index: samples}`` dict this replaced held every reply in RAM before the first
    transcription: 1,000 clips of a 60 s-lead-in knowledge run is ~9 GB of float32, which OOM-killed
    ``WhisperTranscription`` (8 GB) for personaplex_family_postport_d60 on 2026-10-01. Only the
    ``index`` column is read up front. ``keys()`` (not iteration: the store has no ``__iter__``, so
    ``set(clips)`` would decode every clip by ``__getitem__(0), (1), ...``) lists the stored indices.
    """

    def __init__(self, ds):
        self._ds = ds
        self._row = {int(i): k for k, i in enumerate(ds["index"])}

    def __contains__(self, i):
        return i in self._row

    def keys(self):
        return self._row.keys()

    def __getitem__(self, i):
        r = self._ds[self._row[i]]
        return decode_row(r), int(r["sampling_rate"])  # clip_codec: ``audio`` floats or exact ``audio_flac``


def last_speech(y, sr, hop=0.02) -> float:
    """End (s) of the last ``hop`` frame within 30 dB of the clip's loud level (95th percentile, at least -45 dBFS);
    0.0 for a silent clip or one shorter than a ``hop`` (no whole frame: the percentile of nothing raised)."""
    import numpy as np

    n = int(sr * hop)
    m = len(y) // n
    if m == 0:
        return 0.0
    db = 20 * np.log10(np.sqrt(np.mean(y[: m * n].reshape(m, n) ** 2, axis=1) + 1e-12))
    act = np.flatnonzero(db > max(-45.0, np.percentile(db, 95) - 30.0))
    return (act[-1] + 1) * hop if len(act) else 0.0


def open_clips(path: str):
    """Return an int-keyed {index: (samples, sample_rate) | wav path} view of a clip store.

    Mirrors speech_llm/lib/clip_store.py (which this worker cannot import: no sisyphus / i6_experiments under the job
    venv). Accepts BOTH layouts: a dir of <i>.wav (original) and a single arrow dataset (storage="hf"). Column names
    must match clip_store."""
    p = str(path)
    if os.path.isfile(os.path.join(p, "dataset_info.json")) or os.path.isfile(os.path.join(p, "state.json")):
        from datasets import load_from_disk

        return LazyArrowClips(load_from_disk(p))
    out = {}
    for name in os.listdir(p) if os.path.isdir(p) else []:
        if name.endswith(".wav") and name[:-4].isdigit():
            out[int(name[:-4])] = os.path.join(p, name)
    return out


def to_mono_16k(audio, sr):
    """``audio`` (float32, any channel layout) as mono float32 at 16 kHz."""
    import numpy as np
    import torch
    import torchaudio

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.size == 0:
        # An empty reply wav (0 samples) is a legitimate model outcome (e.g. a cascaded
        # backend that stayed silent). Resample chokes on a 0-element tensor, so short-circuit.
        return np.zeros(0, dtype=np.float32)
    if sr != TARGET_SR:
        audio = torchaudio.functional.resample(torch.from_numpy(audio), sr, TARGET_SR).numpy()
    return audio.astype(np.float32)


def load_audio(entry):
    """Accept either a wav path (legacy layout) or a decoded (samples, sr) pair (arrow layout); mono 16 kHz float32."""
    import numpy as np
    import soundfile as sf

    if isinstance(entry, tuple):
        audio, sr = entry
    else:
        audio, sr = sf.read(entry, dtype="float32")
    return to_mono_16k(np.asarray(audio, dtype=np.float32), int(sr))

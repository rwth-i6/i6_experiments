"""I/O helpers shared by the standalone i6 worker scripts (progress marker, clip-store reader, audio load).

The workers (``whisper_/parakeet_benchmark_inference.py``, ``voicebench_responses.py``, ``chatterbox_inference.py``,
``moshi_annotate_inference.py``) run as ``python <script>`` under a job venv with neither sisyphus nor i6_experiments
importable, so this module imports neither (``common.py``'s first line is ``from sisyphus import tk``). It sits next to
them like ``clip_codec`` and is imported the same way: ``from .worker_io import ...`` as part of the package, else
``from worker_io import ...`` (the script's directory is ``sys.path[0]``). numpy, soundfile, torch and ``datasets``
are imported inside the functions that need them: the voicebench venv has no ``datasets``, the chatterbox/annotate
workers need none of the audio helpers. ``common.write_progress`` re-exports :func:`write_progress`.
"""

import contextlib
import json
import os

try:  # imported as part of the package (tests)
    from .clip_codec import decode_row
except ImportError:  # run as a script under the job venv: the sibling file
    from clip_codec import decode_row

TARGET_SR = 16000


def write_progress(done, total, path="progress.json"):
    """Write a tiny {done,total} marker so Sisyphus Job.completed_fraction can report progress.

    Atomic (tempfile + replace). Lands in cwd, which is the job work dir."""
    import tempfile

    d = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".progress-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"done": int(done), "total": int(total)}, f)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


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


def open_clips(path: str):
    """Return an int-keyed {index: (samples, sample_rate) | wav path} view of a clip store.

    Mirrors speech_llm/clip_store.py (which this worker cannot import: no sisyphus / i6_experiments under the job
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

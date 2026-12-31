"""Guard: the standalone i6 workers share ONE progress writer / clip reader / audio loader (``worker_io.py``) and it
behaves byte-for-byte like the per-script copies it replaced (external-review refactor #3, 2026-12-01).

* PARITY: the verbatim pre-refactor copies (``OLD_*`` below: whisper/parakeet ``open_clips`` + ``_LazyArrowClips`` +
  ``load_audio``, voicebench ``load_audio``, the ``_write_progress`` of chatterbox/moshi_annotate/common) against the
  shared module on an arrow store (floats and exact FLAC rows) and a ``<i>.wav`` dir: mono, stereo, 8/16/24/44.1 kHz,
  empty. Arrays must be ``np.array_equal`` with equal dtype; the progress file's bytes equal, no temp file left behind,
  and the failure path cleans up (a progress write never raises).
* SINGLE: none of the workers (nor ``common.py``) defines those functions any more; each imports ``worker_io`` (AST).
  CAN FAIL: a copy re-added to a worker source is caught (mutants below).
* WIRING: whisper / voicebench / parakeet run as a script file with only ``lib/import_root`` on PYTHONPATH, as in a job
  (stubbed ``faster_whisper``), and resolve to the shared functions. CAN FAIL: without that path the script does not
  import.
* LAST SPEECH: ``last_speech`` (the audio judge's reply cut) == its verbatim pre-fix copy on clips of one hop and
  longer, and 0.0 (not an IndexError from the percentile of no frames) on a clip shorter than one 20 ms hop (empty
  included). CAN FAIL: the old copy raises on those.

    ./hpc-venv.py --cluster i6-rz moshi_family --sh 'cd <setup root> && python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/ingest/check_worker_io.py'
"""

import ast
import contextlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from datasets import Dataset

HERE = Path(os.path.abspath(__file__)).parent  # not resolved: recipe/ is a symlink tree
SPEECH = HERE.parent.parent
sys.path.insert(0, str(SPEECH.parents[3]))  # recipe/
from i6_experiments.users.dorian_koch.speech_llm.lib.import_root import worker_pythonpath  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.workers import clip_codec, worker_io  # noqa: E402

FAILURES: list[str] = []


def check(cond, msg, extra=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {msg} {extra}".rstrip())
    if not cond:
        FAILURES.append(msg)


# ---- the verbatim pre-refactor copies ---------------------------------------------------------------------------
TARGET_SR = 16000


class OLD_LazyArrowClips:  # whisper_benchmark_inference / parakeet_benchmark_inference
    def __init__(self, ds):
        self._ds = ds
        self._row = {int(i): k for k, i in enumerate(ds["index"])}

    def __contains__(self, i):
        return i in self._row

    def __getitem__(self, i):
        r = self._ds[self._row[i]]
        return clip_codec.decode_row(r), int(r["sampling_rate"])


def OLD_open_clips(path):
    p = str(path)
    if os.path.isfile(os.path.join(p, "dataset_info.json")) or os.path.isfile(os.path.join(p, "state.json")):
        from datasets import load_from_disk

        return OLD_LazyArrowClips(load_from_disk(p))
    out = {}
    for name in os.listdir(p) if os.path.isdir(p) else []:
        if name.endswith(".wav") and name[:-4].isdigit():
            out[int(name[:-4])] = os.path.join(p, name)
    return out


def OLD_to_mono_16k(audio, sr):  # whisper
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    if sr != TARGET_SR:
        audio = torchaudio.functional.resample(torch.from_numpy(audio), sr, TARGET_SR).numpy()
    return audio.astype(np.float32)


def OLD_whisper_load_audio(entry):
    if isinstance(entry, tuple):
        audio, sr = entry
    else:
        audio, sr = sf.read(entry, dtype="float32")
    return OLD_to_mono_16k(np.asarray(audio, dtype=np.float32), int(sr))


def OLD_parakeet_load_audio(entry):
    if isinstance(entry, tuple):
        audio, sr = entry
    else:
        audio, sr = sf.read(entry, dtype="float32")
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    if int(sr) != TARGET_SR:
        audio = torchaudio.functional.resample(torch.from_numpy(audio), int(sr), TARGET_SR).numpy()
    return audio.astype(np.float32)


def OLD_voicebench_load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    if sr != TARGET_SR:
        audio = torchaudio.functional.resample(torch.from_numpy(audio), sr, TARGET_SR).numpy()
    return audio


def OLD_write_progress(done, total, path="progress.json"):  # chatterbox / moshi_annotate / common
    import tempfile as _tf

    d = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = _tf.mkstemp(dir=d, prefix=".progress-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"done": int(done), "total": int(total)}, f)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


# ---- fixtures ---------------------------------------------------------------------------------------------------
def make_clips(tmp):
    """index -> (samples, sr): mono/stereo, 4 rates, one empty clip, one near-silent."""
    rng = np.random.default_rng(0)
    return {
        0: (rng.standard_normal(16000).astype(np.float32) * 0.1, 16000),
        1: (rng.standard_normal((8000, 2)).astype(np.float32) * 0.1, 8000),
        2: (rng.standard_normal(24000).astype(np.float32) * 0.1, 24000),
        3: (np.zeros(0, dtype=np.float32), 16000),
        5: (rng.standard_normal((44100, 2)).astype(np.float32) * 0.1, 44100),
        6: ((rng.integers(-3000, 3000, 12000) / 32768.0).astype(np.float32), 24000),  # exact-FLAC-able int16 grid
    }


def write_stores(tmp, clips):
    wav_dir = os.path.join(tmp, "wav")
    os.makedirs(wav_dir)
    for i, (x, sr) in clips.items():
        sf.write(os.path.join(wav_dir, f"{i}.wav"), x, sr, subtype="FLOAT")
    # arrow store: mono floats only (the store holds one channel stream per clip); stereo -> its channel mean is
    # checked through the wav dir. FLAC rows for the int16-grid clip.
    arrow_dir = os.path.join(tmp, "arrow")
    idx, aud, flac, srs = [], [], [], []
    for i, (x, sr) in clips.items():
        if x.ndim > 1:
            continue
        idx.append(i)
        srs.append(sr)
        raw = clip_codec.encode_exact(x, sr)
        if raw is not None:
            aud.append(None)
            flac.append(raw)
        else:
            aud.append(x.tolist())
            flac.append(None)
    cols = {"index": idx, "audio": aud, "sampling_rate": srs}
    if any(f is not None for f in flac):
        cols[clip_codec.COL_AUDIO_FLAC] = flac
    Dataset.from_dict(cols).save_to_disk(arrow_dir)
    return wav_dir, arrow_dir


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def parity(tmp):
    clips = make_clips(tmp)
    wav_dir, arrow_dir = write_stores(tmp, clips)
    print("[1] clip stores + audio loaders: shared == the old copies, bitwise")
    # the expected indices come from the FIXTURE (written above), never from a reader: the arrow store holds the mono
    # clips only (a stereo clip is covered through the wav dir)
    expected = {"wav": sorted(clips), "arrow": sorted(i for i, (x, _) in clips.items() if x.ndim == 1)}
    for name, d in (("wav", wav_dir), ("arrow", arrow_dir)):
        old, new = OLD_open_clips(d), worker_io.open_clips(d)
        keys = expected[name]
        # (the old whisper arrow store has no keys(): probe it by membership)
        check(
            len(keys) > 0 and all(i in old for i in keys) and 99 not in old,
            f"{name}: the old reader holds the fixture's indices",
        )
        check(len(keys) > 0 and sorted(new.keys()) == keys, f"{name}: the shared reader returns exactly {keys}")
        for i in keys:
            check(i in new and 99 not in new, f"{name}: clip {i} membership")
            o_ent, n_ent = old[i], new[i]
            for old_fn, label in ((OLD_whisper_load_audio, "whisper"), (OLD_parakeet_load_audio, "parakeet")):
                check(same(old_fn(o_ent), worker_io.load_audio(n_ent)), f"{name}/{i}: load_audio == old {label}")
            if isinstance(o_ent, tuple):
                check(same(o_ent[0], n_ent[0]) and o_ent[1] == n_ent[1], f"{name}/{i}: decoded (samples, sr) identical")
    for i in clips:
        p = os.path.join(wav_dir, f"{i}.wav")
        check(same(OLD_voicebench_load_audio(p), worker_io.load_audio(p)), f"voicebench path {i}: == old (bitwise)")
    check(worker_io.open_clips(os.path.join(tmp, "nonexistent")) == {}, "missing dir -> {}")
    print("[1a] CAN FAIL: a reader returning {} for a nonempty store fails the index check")
    real_open = worker_io.open_clips
    worker_io.open_clips = lambda p: {}
    try:
        got = worker_io.open_clips(arrow_dir)
        check(sorted(got.keys()) != expected["arrow"], "the real check expression fails on the patched reader")
    finally:
        worker_io.open_clips = real_open
    print("[1b] CAN FAIL: a wrong target rate in the shared loader is caught by the parity compare")
    worker_io.TARGET_SR = 22050
    try:
        wav0 = os.path.join(wav_dir, "0.wav")
        check(not same(OLD_voicebench_load_audio(wav0), worker_io.load_audio(wav0)), "mutant TARGET_SR=22050 differs")
    finally:
        worker_io.TARGET_SR = 16000


def progress_parity(tmp):
    print("[2] write_progress: same bytes, no temp file left, failure path cleans up")
    a, b = os.path.join(tmp, "a", "progress.json"), os.path.join(tmp, "b", "progress.json")
    os.makedirs(os.path.dirname(a))
    os.makedirs(os.path.dirname(b))
    OLD_write_progress(3, 10.0, a)
    worker_io.write_progress(3, 10.0, b)
    with open(a, "rb") as fa, open(b, "rb") as fb:
        check(fa.read() == fb.read() == b'{"done": 3, "total": 10}', "file bytes identical")
    check(os.listdir(os.path.dirname(a)) == os.listdir(os.path.dirname(b)) == ["progress.json"], "no temp file left")
    cwd = os.getcwd()
    os.chdir(os.path.dirname(b))
    try:
        worker_io.write_progress(1, 2)  # default path: cwd
        with open("progress.json") as f:
            check(json.load(f) == {"done": 1, "total": 2}, "default path = cwd/progress.json")
    finally:
        os.chdir(cwd)
    real = os.replace
    os.replace = lambda *x: (_ for _ in ()).throw(OSError("boom"))
    try:
        try:
            worker_io.write_progress(1, 2, b)
            check(True, "failure swallowed (progress is a display)")
        except OSError:
            check(False, "failure swallowed (progress is a display)")
    finally:
        os.replace = real
    check(sorted(os.listdir(os.path.dirname(b))) == ["progress.json"], "failure leaves no temp file")


# ---- single definition ------------------------------------------------------------------------------------------
GONE = {
    "write_progress",
    "_write_progress",
    "_LazyArrowClips",
    "LazyArrowClips",
    "open_clips",
    "load_audio",
    "_to_mono_16k",
}
WORKERS = (
    "workers/eval/whisper_benchmark_inference.py",
    "workers/eval/parakeet_benchmark_inference.py",
    "workers/eval/voicebench_responses.py",
    "workers/tts/chatterbox_inference.py",
    "workers/eval/moshi_annotate_inference.py",
    "common.py",
)


def defined(src):
    return {n.name for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))} & GONE


def imports_worker_io(src):
    return any(
        isinstance(n, ast.ImportFrom) and (n.module or "").endswith("worker_io") for n in ast.walk(ast.parse(src))
    )


def single():
    print("[3] one definition: no worker re-defines the shared I/O; each imports worker_io")
    for w in WORKERS:
        src = (SPEECH / w).read_text()
        check(not defined(src), f"{w}: defines none of {sorted(GONE)}", str(defined(src)) if defined(src) else "")
        check(imports_worker_io(src), f"{w}: imports worker_io")
    check(
        defined((SPEECH / "workers/worker_io.py").read_text()) >= {"write_progress", "open_clips", "load_audio"},
        "worker_io defines them",
    )
    print("[4] CAN FAIL: a re-added copy is caught")
    for w, copy in (
        ("workers/eval/whisper_benchmark_inference.py", "\n\ndef load_audio(entry):\n    return entry\n"),
        ("workers/eval/parakeet_benchmark_inference.py", "\n\nclass _LazyArrowClips:\n    pass\n"),
        (
            "workers/tts/chatterbox_inference.py",
            "\n\ndef _write_progress(done, total, path='progress.json'):\n    pass\n",
        ),
        ("common.py", "\n\ndef write_progress(done, total, path='progress.json'):\n    pass\n"),
    ):
        mutant = (SPEECH / w).read_text() + copy
        check(bool(defined(mutant)), f"mutant {w} + copy is caught")
    check(not imports_worker_io("import json\n"), "mutant: a worker without the import is caught")


#: run in a fresh interpreter: the script file argv[1] as a module, then what it shares with ``worker_io``
WIRING_PROBE = """
import runpy, sys, types
stub = types.ModuleType("faster_whisper")
stub.WhisperModel = stub.BatchedInferencePipeline = object
sys.modules["faster_whisper"] = stub
g = runpy.run_path(sys.argv[1], run_name="_wiring")
from i6_experiments.users.dorian_koch.speech_llm.workers import worker_io
print(g["load_audio"] is worker_io.load_audio, g["open_clips"] is worker_io.open_clips, g.get("TARGET_SR"))
"""


def wiring():
    print("[5] the scripts run as files with the import root on PYTHONPATH (the job mode) and use the shared functions")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    with tempfile.TemporaryDirectory() as cwd:

        def probe(mod, pythonpath):
            cmd = [sys.executable, "-c", WIRING_PROBE, str(SPEECH / "workers" / "eval" / f"{mod}.py")]
            e = {**env, "PYTHONPATH": pythonpath} if pythonpath else env
            return subprocess.run(cmd, env=e, cwd=cwd, capture_output=True, text=True, check=False)

        for mod in ("whisper_benchmark_inference", "voicebench_responses", "parakeet_benchmark_inference"):
            p = probe(mod, worker_pythonpath())
            got = p.stdout.split()
            check(got[:2] == ["True", "True"], f"{mod}: load_audio / open_clips are worker_io's", p.stderr[-600:])
            check(got[2:] == ["16000"], f"{mod}: TARGET_SR == 16000")
        p = probe("whisper_benchmark_inference", None)
        check(
            p.returncode != 0 and "No module named 'i6_experiments'" in p.stderr,
            "mutant: without the import root on PYTHONPATH the script does not import",
        )


def OLD_last_speech(y, sr, hop=0.02):  # worker_io before 2026-12-05 (moved verbatim from audio_judge)
    n = int(sr * hop)
    m = len(y) // n
    db = 20 * np.log10(np.sqrt(np.mean(y[: m * n].reshape(m, n) ** 2, axis=1) + 1e-12))
    act = np.flatnonzero(db > max(-45.0, np.percentile(db, 95) - 30.0))
    return (act[-1] + 1) * hop if len(act) else 0.0


def last_speech_short_clips():
    print("[6] last_speech: unchanged on clips of >= one hop, 0.0 on a shorter one")
    rng = np.random.default_rng(5)
    for sr in (16000, 24000):
        n = int(sr * 0.02)
        for length in (n, n + 7, 3 * n, sr):
            y = np.zeros(length, dtype=np.float32)
            y[: length // 2] = 0.3 * rng.standard_normal(length // 2)
            check(worker_io.last_speech(y, sr) == OLD_last_speech(y, sr), f"sr {sr} len {length}: == the old copy")
        check(worker_io.last_speech(np.zeros(sr, np.float32), sr) == 0.0, f"sr {sr}: silent clip -> 0.0")
        for length in (0, 1, n - 1):
            y = (0.3 * rng.standard_normal(length)).astype(np.float32)
            try:
                got = worker_io.last_speech(y, sr)
            except Exception as e:  # the old behaviour: IndexError from np.percentile([])
                got = e
            check(got == 0.0, f"sr {sr}: a {length}-sample clip (< one hop) -> 0.0", f"(got {got!r})")
        try:
            OLD_last_speech(np.zeros(n - 1, np.float32), sr)
            check(False, "mutant: the old copy should raise on a clip < one hop")
        except IndexError:
            check(True, "mutant: the old copy raises on a clip < one hop (the case above can fail)")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        parity(tmp)
        progress_parity(tmp)
    single()
    wiring()
    last_speech_short_clips()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {FAILURES[:5]}")
        sys.exit(1)
    print("check_worker_io: all passed")

"""The client side of the ``asr_worker`` protocol (8-byte little-endian length + pickle on stdin / stdout, first message
``{"ready": True}``): a worker process (``common/rl/asr/parakeet_worker.py`` in the NeMo venv,
``speech_annotate_worker.py`` in the annotate venv, ...) driven from another interpreter, and the call slicing that
keeps every forward batch the same however a clip list is cut into calls.

Stdlib only: imported by ``chatterbox_v2_inference.py`` (run as a script in the Chatterbox venv) and by jobs
(``mcif_duplex``). Moved here from ``chatterbox_v2_inference`` unchanged.
"""

import os
import pickle
import struct
import subprocess

from i6_experiments.users.dorian_koch.speech_llm.lib.import_root import worker_pythonpath


class WorkerProc:
    """A worker process speaking the ``asr_worker`` protocol (8-byte length + pickle; first message ready)."""

    def __init__(self, argv: list[str], name: str):
        self.name = name
        env = {
            **os.environ,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",  # less fragmentation on a shared card
            "PYTHONPATH": worker_pythonpath(inherited=os.environ.get("PYTHONPATH")),  # also from a Sisyphus task
        }
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        try:
            ready = self._read()
        except BaseException:
            self.close(timeout=10)
            raise
        if ready != {"ready": True}:
            self.close(timeout=10)  # a half-started worker must not keep its GPU memory
            raise RuntimeError(f"{name}: the worker did not start")

    def _read(self):
        head = self.p.stdout.read(8)
        if len(head) < 8:
            raise RuntimeError(f"{self.name}: the worker exited (code {self.p.poll()})")
        (n,) = struct.unpack("<Q", head)
        return pickle.loads(self.p.stdout.read(n))

    def close(self, timeout: float = 300) -> None:
        """End the worker: EOF on its stdin (it exits its request loop), then wait; killed if it does not exit."""
        try:
            self.p.stdin.close()
            self.p.wait(timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()
            self.p.wait()

    def call(self, method: str, **kw):
        b = pickle.dumps({"method": method, **kw}, protocol=5)
        self.p.stdin.write(struct.pack("<Q", len(b)) + b)
        self.p.stdin.flush()
        r = self._read()
        if "error" in r:
            raise RuntimeError(f"{self.name}.{method}: {r['error']}")
        return r["result"]

    def call_split(self, method: str, lists: tuple[str, ...], **kw):
        """``call`` over list arguments ``lists`` (same length); on a CUDA out-of-memory error in the worker, the two
        halves one after the other (down to one clip), so a long batch slows down instead of failing the job."""
        try:
            return self.call(method, **kw)
        except RuntimeError as e:
            n = len(kw[lists[0]])
            if ("OutOfMemory" not in str(e) and "out of memory" not in str(e)) or n <= 1:
                raise
            print(f"[v2] {self.name}.{method}: out of memory on {n} clips, splitting", flush=True)
            h = n // 2
            a = self.call_split(method, lists, **{**kw, **{k: kw[k][:h] for k in lists}})
            return a + self.call_split(method, lists, **{**kw, **{k: kw[k][h:] for k in lists}})


#: clips per ASR / aligner forward: small, so the annotators stay at a few GB beside the TTS (at 32 Parakeet alone held
#: 28 GB on long LLM-written turns, 2026-11-17)
ASR_BATCH = 8
#: transcribable clips per annotator call (a multiple of ``ASR_BATCH``): a call's host memory grows with its clips
#: (Parakeet keeps every hypothesis' timestamps of a call), so a chunk is sent in calls of at most this many; the
#: SFT trial's English TTS job sent ~2,600 clips in one call and was OOM-killed at 32 GB (2026-11-19)
ANN_CALL = 256
#: the Parakeet worker's sample rate and shortest transcribed clip (``parakeet_worker._prepare``)
PARAKEET_SR, MIN_CLIP_S = 16000, 0.1


def call_slices(valid: list[bool], per_call: int = ANN_CALL) -> list[tuple[int, int]]:
    """``[start, end)`` slices of a clip list, each holding ``per_call`` clips the worker transcribes (``valid``; the
    last one fewer): the worker batches only its transcribable clips, ``ASR_BATCH`` at a time, so with slice
    boundaries every ``per_call`` (a multiple of ``ASR_BATCH``) such clips, every forward batch holds the same clips as
    in one call, and the results are the same."""
    assert per_call % ASR_BATCH == 0, per_call
    out, a, k = [], 0, 0
    for i, v in enumerate(valid):
        k += bool(v)
        if k == per_call:
            out.append((a, i + 1))
            a, k = i + 1, 0
    if a < len(valid):
        out.append((a, len(valid)))
    return out


def call_sliced(proc: "WorkerProc", method: str, lists: tuple[str, ...], valid: list[bool], **kw) -> list:
    """``proc.call_split`` over :func:`call_slices` of the list arguments ``lists``, results concatenated in order."""
    out = []
    for a, b in call_slices(valid):
        out += proc.call_split(method, lists, **{**kw, **{k: kw[k][a:b] for k in lists}})
    return out


def parakeet_valid(pcms, sr: int) -> list[bool]:
    """Which clips the Parakeet worker transcribes: at least ``MIN_CLIP_S`` after its resampling to ``PARAKEET_SR``
    (torchaudio's output length: ceil(n * new / old))."""
    return [-(-len(p) * PARAKEET_SR // sr) >= int(MIN_CLIP_S * PARAKEET_SR) for p in pcms]


def annotate_valid(pcms, sr: int, texts=None) -> list[bool]:
    """Which clips the annotate worker transcribes / aligns (``speech_annotate_worker``: >= ``MIN_CLIP_S``, a text)."""
    return [len(p) >= int(MIN_CLIP_S * sr) and (texts is None or bool(texts[i].strip())) for i, p in enumerate(pcms)]

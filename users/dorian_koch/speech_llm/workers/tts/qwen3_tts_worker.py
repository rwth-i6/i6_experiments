"""Qwen3-TTS worker of ``ChatterboxInferenceV2`` (``tts_model: "qwen3"``): voice-clone synthesis through
``qwen3_tts_fast`` in the Qwen3-TTS venv, as a separate process beside the job's own (Chatterbox) venv.

Protocol as ``ru_stress_worker``: 8-byte little-endian length + pickle on stdin / stdout, first message
``{"ready": True}``, request ``{"method", ...}`` -> ``{"result"}`` or ``{"error"}``. Method ``synth_many(texts,
languages, voices, seeds, modes=None)`` -> ``list[bytes]``: raw little-endian float32 mono at ``SR`` (bytes, not numpy
arrays: this venv's numpy 2 pickles arrays the caller's numpy 1 cannot load). ``voices``: voice prompt wav paths; each
needs its transcript beside it (``<name>.txt``: the ICL clone prompt is the clip plus its text). ``languages``: ISO
codes (``en``, ``de``, ``zh``, ``ru``, ...). ``modes``: per item ``"clone"`` (default; ICL) or ``"timbre"`` (speaker
embedding only: for text in another language than the voice prompt's, which ICL would speak with the prompt's
accent; ``qwen3_tts_fast.prompt``). Argument: JSON ``{"model", "device", "slots"}``.

Memory: a CUDA out of memory retries the same request at half the slots, which then stay halved for the worker's
later requests; each call collects garbage and empties the cache first. (The full SFT run's TTS jobs held ~64 GB of
live tensors after a call and failed every retry, 2026-11-21: ``qwen3_tts_fast`` captured its step graphs with
autograd on, so each call's KV cache stayed allocated; fixed there.)
"""

import gc
import json
import os
import sys

try:  # imported as part of the package (tests)
    from ..worker_io import read_msg as read, write_msg as write
except ImportError:  # run as a script under the job venv: the shared helpers sit one level up, in workers/
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from worker_io import read_msg as read, write_msg as write

SR = 24000  # the rate the inference script renders at (``Tts.sr``)
LANG = {"en": "English", "de": "German", "zh": "Chinese", "ru": "Russian", "fr": "French", "es": "Spanish",
        "it": "Italian", "pt": "Portuguese", "ja": "Japanese", "ko": "Korean", "auto": "Auto"}  # fmt: skip


def ref_text(voice: str) -> str:
    p = os.path.splitext(voice)[0] + ".txt"
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p}: a Qwen3-TTS voice prompt needs its transcript")
    with open(p) as f:
        return f.read().strip()


def serve() -> None:
    """Answer ``synth_many`` requests from stdin with float32 wave bytes, or an ``error`` entry per failed request.

    The real stdout is the protocol channel. After a CUDA OOM the slot count is halved and the call retried.
    """
    out = os.fdopen(os.dup(1), "wb")  # the protocol channel; anything else printed goes to stderr
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    spec = json.loads(sys.argv[1])
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    import torch

    import qwen3_tts_fast as q3

    torch.set_float32_matmul_precision("high")
    model = q3.load(spec.get("device", "cuda"), spec.get("model") or q3.MODEL)
    prompts = {}
    slots = int(spec.get("slots", 64))

    def synth(items):
        nonlocal slots
        while True:
            gc.collect()
            torch.cuda.empty_cache()
            try:
                return q3.synthesize(model, items, slots=slots)
            except torch.OutOfMemoryError:
                if slots <= 4:
                    raise
            slots //= 2  # outside the except block: its traceback (the failed call's tensors) is released by now
            print(f"[qwen3_tts_worker] CUDA out of memory on {len(items)} items; now {slots} slots", flush=True)

    write(out, {"ready": True})
    inp = sys.stdin.buffer
    while (req := read(inp)) is not None:
        try:
            if req["method"] != "synth_many":
                raise ValueError(f"unknown method {req['method']!r}")
            modes = req.get("modes") or ["clone"] * len(req["voices"])
            for v, md in zip(req["voices"], modes, strict=True):
                if md not in ("clone", "timbre"):
                    raise ValueError(f"unknown voice mode {md!r}")
                if (v, md) not in prompts:
                    prompts[v, md] = (q3.prompt(model, v, None, timbre_only=True) if md == "timbre"
                                      else q3.prompt(model, v, ref_text(v)))  # fmt: skip
            items = [
                {"text": t, "language": LANG[lg], "prompt": prompts[v, md], "seed": int(s)}
                for t, lg, v, s, md in zip(req["texts"], req["languages"], req["voices"], req["seeds"], modes)
            ]
            wavs, sr = synth(items)
            if sr != SR:
                import torchaudio.functional as AF

                wavs = [AF.resample(torch.from_numpy(w), sr, SR).numpy() for w in wavs]
            write(out, {"result": [np.asarray(w, "<f4").tobytes() for w in wavs], "id": req.get("id")})
        except Exception as e:  # reported to the caller, which raises (CUDA OOM: the caller splits the batch)
            write(out, {"error": f"{type(e).__name__}: {e}", "id": req.get("id")})


if __name__ == "__main__":
    serve()

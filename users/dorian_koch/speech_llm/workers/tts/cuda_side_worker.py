"""The CUDA side thread both fast TTS workers (``chatterbox_fast_mtl``, ``qwen3_tts_fast``) run their 2nd stage on."""

from __future__ import annotations

from collections.abc import Callable
from queue import Queue
from typing import Any

import torch


def submit(q: Queue, batch: Any, device: torch.device) -> None:
    """Hand ``batch`` to the side thread: an event recorded on ``device``'s current stream (the producer's work so far)
    goes with it."""
    ev = torch.cuda.Event()
    ev.record(torch.cuda.current_stream(device))
    q.put((ev, batch))


def side_stream_worker(q: Queue, run: Callable[[Any], None], err: list[Exception], device: torch.device) -> None:
    """Side thread: ``run(batch)`` for each ``(event, batch)`` from ``q`` (:func:`submit`) on its own CUDA stream on
    ``device`` until None.

    The thread's current device is ``device`` too (a new thread starts on cuda:0, so ``torch.cuda.Stream()`` alone
    would put the stream there). Each batch waits for its event; exceptions land in ``err`` for the caller.
    """
    with torch.cuda.device(device):
        side = torch.cuda.Stream(device)
        with torch.inference_mode(), torch.cuda.stream(side):
            while (job := q.get()) is not None:
                ev, batch = job
                side.wait_event(ev)
                try:
                    run(batch)
                except Exception as e:  # re-raised by the caller
                    err.append(e)

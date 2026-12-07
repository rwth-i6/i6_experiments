"""The CUDA side thread both fast TTS workers (``chatterbox_fast_mtl``, ``qwen3_tts_fast``) run their 2nd stage on."""

from __future__ import annotations

from collections.abc import Callable
from queue import Queue
from typing import Any

import torch


def side_stream_worker(q: Queue, run: Callable[[Any], None], err: list[Exception]) -> None:
    """Side thread: ``run(batch)`` for each ``(event, batch)`` from ``q`` on its own CUDA stream until None.

    Each batch waits for its event (recorded on the producer's stream); exceptions land in ``err`` for the caller.
    """
    side = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(side):
        while (job := q.get()) is not None:
            ev, batch = job
            side.wait_event(ev)
            try:
                run(batch)
            except Exception as e:  # re-raised by the caller
                err.append(e)

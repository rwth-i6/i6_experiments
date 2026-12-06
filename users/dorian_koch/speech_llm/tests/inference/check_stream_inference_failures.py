"""Guard: streaming inference never shrinks n silently (audit I6JOBS-02).

``inference_harness.stream_inference`` used to print three RETRY lines for a clip whose server was dead and move on,
and a clip cut mid-write kept its partial wav, which a resumed (FDB) run then skipped as done.

  [1] a client that always fails makes stream_inference raise (above max_failed_frac) and leaves no output file;
  [2] a client killed mid-write leaves no ``out`` file (it writes a ``.partial`` name, renamed only on success);
  [3] a client that succeeds writes ``out`` and no ``.partial`` file remains.
CAN FAIL: with max_failed_frac=1.0 the dead-server run returns normally (shows [1] is what raises).

Run from the setup root, no GPU, ~1 s:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/inference/check_stream_inference_failures.py
"""

import contextlib
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")

from i6_experiments.users.dorian_koch.speech_llm.lib.inference_harness import StreamOptions, stream_inference

FAILS = []


def check(cond, msg):
    print(("[ok] " if cond else "[FAIL] ") + msg)
    if not cond:
        FAILS.append(msg)


@contextlib.contextmanager
def server(**_):
    yield "handle"


class Dead:
    def __init__(self, url, inp, out, **_):
        self.out = out

    def run(self):
        raise ConnectionError("server is dead")


class KilledMidWrite(Dead):
    def run(self):
        Path(self.out).write_bytes(b"RIFF partial")
        raise TimeoutError("killed mid-write")


class Good(Dead):
    def run(self):
        Path(self.out).write_bytes(b"RIFF ok")


def run(client, opts, n=3):
    tmp = Path(tempfile.mkdtemp())
    items = [(tmp / f"in{i}.wav", tmp / "out" / f"{i}.wav") for i in range(n)]
    try:
        stream_inference(
            server=server, file_client=client, ws_url=lambda h: "ws://x", items=items, server_kwargs={}, opts=opts
        )
        raised = False
    except RuntimeError:
        raised = True
    return raised, sorted(p.name for p in (tmp / "out").glob("*"))


raised, files = run(Dead, StreamOptions(progress_every=0))
check(raised and files == [], f"[1] a dead server raises and writes nothing (raised={raised}, files={files})")
raised, files = run(KilledMidWrite, StreamOptions(progress_every=0, max_failed_frac=1.0))
check(not raised and files == [], f"[2] a clip killed mid-write leaves no output (files={files})")
raised, files = run(Good, StreamOptions(progress_every=0))
check(not raised and files == ["0.wav", "1.wav", "2.wav"], f"[3] successful clips land under their own names ({files})")
raised, _ = run(Dead, StreamOptions(progress_every=0, max_failed_frac=1.0))
check(not raised, "CAN FAIL: with the failure budget at 100% the dead-server run returns normally")


# [4] the REAL served file clients against a websocket server that drops the connection abnormally (close code 1011 =
# ConnectionClosedError on the client) once the input has arrived (code review 2026-12-03). Default (strict_close
# False, every job before the knob): the cut reply is kept as the clip's output, as before. strict_close: the client
# raises, the clip is retried and finally counted as failed.
_LAST_ERRORS = []


def _abort_server_run(client_cls, strict: bool, record: bool = False):
    import asyncio
    import threading

    import numpy as np
    import soundfile as sf
    import websockets

    async def handler(ws):
        if client_cls.__name__ == "MoshiFileClient":
            await ws.send(bytes([0]))  # Moshi's handshake frame
        try:
            while True:  # read the client's input until it goes quiet, then crash
                await asyncio.wait_for(ws.recv(), timeout=1.5)
        except asyncio.TimeoutError:
            pass
        await ws.close(code=1011, reason="server crashed")

    loop = asyncio.new_event_loop()
    started, stop = threading.Event(), None
    port = {}

    def serve():
        nonlocal stop

        async def main():
            nonlocal stop
            stop = asyncio.Event()
            async with websockets.serve(handler, "127.0.0.1", 0) as srv:
                port["p"] = srv.sockets[0].getsockname()[1]
                started.set()
                await stop.wait()

        loop.run_until_complete(main())

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    started.wait(10)
    tmp = Path(tempfile.mkdtemp())
    inp = tmp / "q.wav"
    sf.write(inp, np.zeros(24000, dtype=np.int16), 24000)
    items = [(inp, tmp / "out" / "0.wav")]
    if record:  # the exception of every attempt: the strict failure must be the close, not e.g. an unknown kwarg
        _LAST_ERRORS.clear()

        class _Rec(client_cls):
            def run(self):
                try:
                    return super().run()
                except Exception as e:
                    _LAST_ERRORS.append(type(e).__name__)
                    raise

        client_cls = _Rec
    opts = StreamOptions(progress_every=0, capture_s=1.0, retries=2, strict_close=strict)
    try:
        stream_inference(server=server, file_client=client_cls, ws_url=lambda h: f"ws://127.0.0.1:{port['p']}",
                         items=items, server_kwargs={}, opts=opts)  # fmt: skip
        raised = False
    except RuntimeError:
        raised = True
    finally:
        loop.call_soon_threadsafe(stop.set)
        th.join(10)
    return raised, sorted(p.name for p in (tmp / "out").glob("*"))


from i6_experiments.users.dorian_koch.speech_llm.moshi_client import MoshiFileClient  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.unmute_backend import UnmuteFileClient  # noqa: E402

for cls in (MoshiFileClient, UnmuteFileClient):
    raised, files = _abort_server_run(cls, strict=False)
    check(
        not raised and files == ["0.wav"],
        f"[4] {cls.__name__} default: an abnormal close keeps the cut reply ({files})",
    )
    raised, files = _abort_server_run(cls, strict=True, record=True)
    check(
        _LAST_ERRORS and all("ConnectionClosedError" in e for e in _LAST_ERRORS),
        f"[4] {cls.__name__} strict_close: every attempt failed on the abnormal close itself ({_LAST_ERRORS})",
    )
    raised, files = _abort_server_run(cls, strict=True)
    check(
        raised and files == [], f"[4] {cls.__name__} strict_close: an abnormal close fails the clip ({raised}, {files})"
    )

# [5] SpeechInference carries the knob, hash-excluded at the old behaviour
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.speech_inference import SpeechInference  # noqa: E402

_si = {"mode": "knowledge", "in_dir": tk.Path("/tmp/stream_guard_in")}
_j = SpeechInference(**_si)
_pre = {k: v for k, v in _j._sis_kwargs.items() if k != "strict_close"}  # the arguments before the knob existed
check(SpeechInference.hash(_j._sis_kwargs) == SpeechInference.hash(_pre), "[5] strict_close=False: the pre-knob hash")
check(SpeechInference(**_si, strict_close=True)._sis_id() != _j._sis_id(), "[5] strict_close=True is a new job")

print("FAILED" if FAILS else "ALL CHECKS PASSED")
sys.exit(1 if FAILS else 0)

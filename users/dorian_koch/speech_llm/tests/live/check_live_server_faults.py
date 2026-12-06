"""Guard: live-server faults found in the 2026-12-03 code review (``moshi_family/live/server.py`` + ``live/cores.py``).

Each check drives the real code (fake model core, aiohttp test client, Opus via sphn) and fails on the pre-fix code:

  1. A conversation task that RAISES (the model step, a GPU or Opus error) is logged with its traceback and recorded as
     ``ended_by: error: ...``; before, ``gather(return_exceptions=True)`` swallowed it and the client saw a normal
     close.
  2. The 30-min cap on the recorded input is a running count: ``prep_input`` costs the same with 20000 recorded chunks
     as with none (it summed every chunk's length per frame), and the cap still holds.
  3. An unknown ``clip:`` voice is refused before the prompts with a close reason (like an unknown ``jre:``); before,
     the core's KeyError surfaced only as an abnormal close with no reason.
  4. ``SessionCore.session_info`` is the session's CURRENT info: what a session adds while it runs (BayLing / Lychee
     audio underflow, Lychee's needed delay and position limit) reaches the record; before, a snapshot at the start.
  5. The patched web client's per-start temp copy (``/tmp/ppx_client_*``, 3 MB, never cleaned on a login node) is
     removed when the server exits.
  6. The recorded OUTPUT is capped like the recorded input (30 min): both lists hold the same number of samples, so
     the stereo recording has two channels of one length (out_pcm was uncapped: a long browser session grew it
     without bound and the left channel went silent after 30 min while the right ran on). --mutant out_uncapped
     (the cap removed from the real send_outs) fails 6a, 6b, 6c, 6d.

moshi_family venv, CPU, ~10 s (``PYTHONPATH=recipe/speech_llm/full_duplex:recipe``; check 5 reads NVIDIA's ``dist.tgz``
from the HF cache)::

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && \\
        PYTHONPATH=recipe/speech_llm/full_duplex:recipe \\
        python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/live/check_live_server_faults.py'
"""

import argparse
import asyncio
import contextlib
import glob
import inspect
import io
import os
import sys
import tempfile
import textwrap
import time
import types

import numpy as np

from moshi_family.live import cores
from moshi_family.live import server as ls

FAILS: list[str] = []
SR = 24000


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


class FailingCore:
    """Steps fine for ``ok_steps`` frames, then raises (a model / GPU failure mid-conversation)."""

    frame_size = 1920

    def __init__(self, ok_steps: int = 3):
        self.ok_steps, self.n = ok_steps, 0

    def begin_sync(self, voice, text_prompt):
        self.n = 0

    def step_pcm(self, chunk):
        self.n += 1
        if self.n > self.ok_steps:
            raise RuntimeError("boom: CUDA error in the model step")
        return [(np.zeros(1920, np.float32), "hi")]


async def failing_conversation() -> tuple[ls.LiveServer, str]:
    import sphn
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    server = ls.LiveServer(FailingCore(), idle_min=5, max_hours=1, label="fail@1")
    app = web.Application()
    app.router.add_get("/api/chat", server.handle_chat)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        async with TestClient(TestServer(app)) as cl:
            ws = await cl.ws_connect("/api/chat?voice_prompt=x&text_prompt=hello")
            msg = await ws.receive()
            assert msg.data == b"\x00", msg
            w = sphn.OpusStreamWriter(SR)
            pcm = np.zeros(SR * 2, np.float32)
            for i in range(0, pcm.size, 1920):
                pkt = w.append_pcm(pcm[i : i + 1920])
                if pkt and not ws.closed:
                    with contextlib.suppress(ConnectionError):
                        await ws.send_bytes(b"\x01" + pkt)
                await asyncio.sleep(0.01)
            for _ in range(50):
                if server.sessions:
                    break
                await asyncio.sleep(0.1)
            if not ws.closed:
                await ws.close()
    return server, out.getvalue()


def check_task_errors() -> None:
    server, log = asyncio.run(failing_conversation())
    rec = server.sessions[-1] if server.sessions else {}
    check(bool(server.sessions), "1a the failed conversation still has its record")
    check(
        str(rec.get("ended_by", "")).startswith("error: RuntimeError") and "boom" in rec.get("ended_by", ""),
        f"1b CAN FAIL: the record says how it ended ({rec.get('ended_by')!r}; pre-fix: none)",
    )
    check("Traceback" in log and "boom" in log, "1c CAN FAIL: the traceback is in the server log")


class OkCore:
    frame_size = 1920

    def begin_sync(self, voice, text_prompt):
        pass

    def step_pcm(self, chunk):
        return []


def check_fed_cap() -> None:
    with tempfile.TemporaryDirectory() as td:
        server = ls.LiveServer(OkCore(), idle_min=5, max_hours=1, label="x", record_dir=td)
        chat = ls._Chat(server, ws=None)
        chat.fed_cap = 3 * 1920
        x = np.full(1920, 0.1, np.float32)
        for _ in range(10):
            chat.prep_input(x, True)
        check(len(chat.fed) == 3, f"2a the recorded input stops at the cap ({len(chat.fed)} chunks of 1920, cap 3)")
        chat = ls._Chat(server, ws=None)

        def cost(n: int = 300) -> float:
            t0 = time.perf_counter()
            for _ in range(n):
                chat.prep_input(x, False)
            return (time.perf_counter() - t0) / n

        early = min(cost() for _ in range(3))
        for _ in range(20000):  # ~27 min of 80 ms frames: under the 30-min cap, everything is recorded
            chat.prep_input(x, False)
        late = min(cost() for _ in range(3))
        check(
            late < 4 * early + 50e-6,
            f"2b CAN FAIL: a frame costs the same after 20000 recorded chunks ({early * 1e6:.0f} -> {late * 1e6:.0f} "
            "us)",
        )


class FakeWS:
    def __init__(self):
        self.closed_with = None

    async def close(self, message=b""):
        self.closed_with = message


def check_clip_voice() -> None:
    from moshi_family.live.voice_index import VoiceIndex

    core = types.SimpleNamespace(frame_size=1920, voice_index=VoiceIndex(None), jre_voices={})
    server = ls.LiveServer(core, idle_min=5, max_hours=1, label="x")
    ws = FakeWS()
    got = asyncio.run(server._resolve_voice(ws, "clip:jre/nope/SPEAKER_00"))
    check(
        got is None and b"unknown voice clip" in (ws.closed_with or b""),
        f"3a CAN FAIL: an unknown clip: voice is refused with a reason ({got!r}, {ws.closed_with!r})",
    )
    core2 = types.SimpleNamespace(frame_size=1920)  # a core without a voice index (base Moshi) ignores voices
    got = asyncio.run(ls.LiveServer(core2, idle_min=5, max_hours=1, label="x")._resolve_voice(FakeWS(), "clip:a/b/c"))
    check(got is not None and got[0] == "clip:a/b/c", "3b a core without a voice index still accepts (ignores) it")


class InfoSession:
    """A session that adds to its info while it runs (as BayLing's and Lychee's do)."""

    def __init__(self):
        self.info, self.n = {"voice": "default_female.wav"}, 0

    def start(self, voice, role):
        return None

    def step(self, user_pcm):
        from moshi_family.duplex import Frames

        self.n += 1
        self.info["audio_underflow_frames"] = self.n
        return Frames(audio=np.zeros((1, 8), np.float32), text_ids=np.zeros((1, 1), np.int64))


def check_session_info() -> None:
    adapter = types.SimpleNamespace(
        spec=types.SimpleNamespace(frame_samples=8, frame_s=8 / SR, sample_rate=SR),
        open=lambda batch=1: InfoSession(),
        piece=lambda t: "",
    )
    core = cores.SessionCore(adapter)
    core.begin_sync(None, None)
    for _ in range(5):
        core.step_pcm(np.zeros(8, np.float32))
    check(
        core.session_info == {"voice": "default_female.wav", "audio_underflow_frames": 5},
        f"4 CAN FAIL: session_info is the session's info after the last step ({core.session_info})",
    )


def check_temp_client() -> None:
    import tarfile

    hub = os.environ.get("HF_HUB_CACHE", "/hpcwork/p0023999/common_hf_home/hub")
    tgz = sorted(glob.glob(f"{hub}/models--nvidia--personaplex-7b-v1/snapshots/*/dist.tgz"))
    check(bool(tgz), f"5a NVIDIA dist.tgz in the HF cache ({hub})")
    if not tgz:
        return
    with tempfile.TemporaryDirectory() as td:
        with tarfile.open(tgz[-1]) as t:
            t.extractall(td)
        out = ls._patched_client(os.path.join(td, "dist"), 80, 600, 20, default_text_prompt="hello")
        tmp = os.path.dirname(out)
        check(
            os.path.basename(tmp).startswith("ppx_client_") and os.path.isdir(out), f"5b a per-start temp copy ({out})"
        )

        class Exited(Exception):
            pass

        real_exit = os._exit

        def fake_exit(code):
            raise Exited(code)

        os._exit = fake_exit
        try:  # the real stop path (SIGTERM, --stop, --max_hours): LiveServer.shutdown
            asyncio.run(ls.LiveServer(OkCore(), idle_min=5, max_hours=1, label="x").shutdown("check", grace_s=0))
        except Exited:
            pass
        finally:
            os._exit = real_exit
        gone = not os.path.exists(tmp)
        check(gone, "5c CAN FAIL: the server's shutdown removes its temp client copy")
        if not gone:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)


class SendWS:
    async def send_bytes(self, data):
        pass


class NullWriter:
    def append_pcm(self, pcm):
        return b""


def check_out_cap() -> None:
    """The real send_outs + prep_input for far more audio than the cap: both recordings stop at it, together."""
    with tempfile.TemporaryDirectory() as td:
        server = ls.LiveServer(OkCore(), idle_min=5, max_hours=1, label="x", record_dir=td)
        chat = ls._Chat(server, ws=SendWS())
        chat.writer = NullWriter()
        chat.frame_ms.append(0.0)
        chat.fed_cap = 3 * 1920
        x = np.full(1920, 0.1, np.float32)

        async def go():
            for _ in range(10):
                chat.prep_input(x, True)
                await chat.send_outs([(x, "t")])

        asyncio.run(go())
        n_fed, n_out = sum(len(a) for a in chat.fed), sum(len(a) for a in chat.out_pcm)
        check(n_out == 3 * 1920, f"6a CAN FAIL: the recorded output stops at the cap ({n_out} samples, cap {3 * 1920})")
        check(n_out == n_fed, f"6b CAN FAIL: output and input recordings are equally long ({n_out} vs {n_fed} samples)")
        check(len(chat.out_text) == 3, f"6c CAN FAIL: no text piece past the recorded audio ({len(chat.out_text)} of "
                                       "10 kept, cap 3)")
        paths = ls._write_recording(td, time.time(), chat.fed, chat.out_pcm, chat.out_text, {}, SR, None)
        import soundfile as sf

        st, _sr = sf.read(paths["stereo"], dtype="int16")
        check(
            st.shape == (n_fed, 2) and bool((st[:, 0] != 0).all()) and bool((st[:, 1] != 0).all()),
            f"6d the stereo file has both channels filled over its whole length ({st.shape})",
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=["out_uncapped"])
    if ap.parse_args().mutant:  # the real send_outs without the output cap
        src = textwrap.dedent(inspect.getsource(ls._Chat.send_outs))
        old = "and self.out_n < self.fed_cap:"
        assert src.count(old) == 1, old
        ns = dict(ls.__dict__)
        exec(compile(src.replace(old, "and True:"), "<mutant>", "exec"), ns)
        ls._Chat.send_outs = ns["send_outs"]
    check_out_cap()
    check_task_errors()
    check_fed_cap()
    check_clip_voice()
    check_session_info()
    check_temp_client()
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

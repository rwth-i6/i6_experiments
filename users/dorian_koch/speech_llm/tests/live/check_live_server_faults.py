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
  7. The paced loop resyncs its clock only past ``max(3 * frame, chunk + frame)`` behind: a 0.4-s-chunk core (Lychee:
     40 ms frames, one heavy step per chunk) is not resynced after a chunk's compute (the old ``3 * frame`` = 120 ms
     resynced on every chunk); an 80 ms core behaves as before. Driven on a fake clock (``_Chat.clock`` / ``wait``),
     so the lags are exact and machine load cannot flip a case (wall-clock sleeps once failed 7a on a loaded login
     node). --mutant c2_old fails 7a and 7e.
  8. A queued client that disconnected while waiting is skipped: ``begin_sync`` (the prompts) does not run for it
     (``ws.closed`` does not flip without a read; the transport is checked). --mutant c7_no_transport fails 8a.
  9. A ``.pt`` voice the core does not have is refused with a close reason before the prompts (cores that list their
     ``nat_voices``); a page without the ``.pt`` voices preselects its first offered voice, not ``NATF0.pt``.
     --mutant c8a_no_nat fails 9a; --mutant c8b_nat_default fails 9d.
  10. ``--doerg_manifest`` given a bare filename (``doerg.jsonl``) gets its line in the cwd; before, ``makedirs("")``
     raised, the append only warned and every conversation's line was lost. A nested path still creates its
     directories. --mutant manifest_bare fails 10a. 10c: the line is on disk (the file's size on the fd) when the
     lock is released, so two servers appending at once cannot interleave a line (it was flushed only by
     ``close()``, after the unlock). --mutant manifest_no_flush fails 10c.
  11. ``--drop_cap_ms`` below the jitter ceiling is refused at start (the cap is the last resort past the jitter
      buffer; below it, ``_next_paced_chunk``'s drop count went negative: ``pending[n:]`` kept the TAIL and
      ``dropped_s`` fell). At a cap equal to the ceiling, with the target there, the real ``_next_paced_chunk``
      drops whole frames of the oldest audio and counts them. --mutant dropcap_unchecked fails 11a and 11b.

moshi_family venv, CPU, ~10 s (``PYTHONPATH=recipe``; check 5 reads NVIDIA's ``dist.tgz``
from the HF cache)::

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && \\
        PYTHONPATH=recipe \\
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
from pathlib import Path

import numpy as np

from speech_llm.full_duplex.moshi_family.live import cores
from speech_llm.full_duplex.moshi_family.live import server as ls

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
    from speech_llm.full_duplex.moshi_family.live.voice_index import VoiceIndex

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
        from speech_llm.full_duplex.moshi_family.duplex import Frames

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

    hub = os.environ.get("HF_HUB_CACHE") or os.environ["SPEECH_LLM_HF_HOME"] + "/hub"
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
        paths = ls._write_recording(td, time.time(), chat.fed, chat.out_pcm, chat.out_text, {}, SR)
        import soundfile as sf

        st, _sr = sf.read(paths["stereo"], dtype="int16")
        check(
            st.shape == (n_fed, 2) and bool((st[:, 0] != 0).all()) and bool((st[:, 1] != 0).all()),
            f"6d the stereo file has both channels filled over its whole length ({st.shape})",
        )


class FakeClock:
    """The paced loop's clock and wait (``_Chat.clock`` / ``_Chat.wait``): time moves only when the loop waits or a
    step computes, so every lag is an exact number, whatever the machine's load."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    async def wait(self, delay: float) -> None:
        self.t += delay
        await asyncio.sleep(0)


class PacedCore:
    """Records the clock when each step starts; step ``slow_at`` computes for ``slow_s`` (a chunk's compute), the
    others take no time; the conversation ends after ``n`` steps."""

    def __init__(self, clock, frame_size: int, slow_s: float, chunk_s: float | None = None, slow_at=4, n=14):
        self.clock, self.frame_size, self.slow_s, self.slow_at, self.n = clock, frame_size, slow_s, slow_at, n
        if chunk_s is not None:
            self.chunk_s = chunk_s
        self.t: list[float] = []
        self.chat = None

    def begin_sync(self, voice, text_prompt):
        pass

    def step_pcm(self, chunk):
        self.t.append(self.clock())
        if len(self.t) - 1 == self.slow_at:
            self.clock.t += self.slow_s
        if len(self.t) >= self.n:
            self.chat.close = True
        return []


def resynced(frame_size: int, slow_s: float, chunk_s: float | None = None) -> bool:
    """Drive the real ``paced_loop`` on a fake clock; True when the clock was reset after the slow step (the steps
    after it are one frame apart: exactly ``frame_s``), False when it catches up (back to back: exactly 0)."""
    clock = FakeClock()
    core = PacedCore(clock, frame_size, slow_s, chunk_s)
    server = ls.LiveServer(core, idle_min=5, max_hours=1, label="x")
    chat = core.chat = ls._Chat(server, ws=SendWS())
    chat.clock, chat.wait = clock, clock.wait
    chat.writer = NullWriter()
    chat.pending = np.full(30 * frame_size, 0.1, np.float32)
    asyncio.run(asyncio.wait_for(chat.paced_loop(), 30))
    gap = core.t[core.slow_at + 2] - core.t[core.slow_at + 1]  # the step after the immediate one
    assert abs(gap) < 1e-9 or abs(gap - chat.frame_s) < 1e-9, f"neither caught up nor resynced: gap {gap}"
    return gap > 0.5 * chat.frame_s


def check_resync() -> None:
    """Lag after the slow step = ``slow_s`` - one frame; the loop resyncs past ``max(3 * frame, chunk + frame)``."""
    check(
        not resynced(960, 0.3, chunk_s=0.4),
        "7a CAN FAIL: a 0.4-s-chunk core (40 ms frames) after a 0.3 s chunk step catches up, no resync (3*frame = "
        "120 ms resynced here)",
    )
    check(resynced(960, 0.6, chunk_s=0.4), "7b a stall past chunk + frame (0.6 s) still resyncs a 0.4-s-chunk core")
    check(not resynced(1920, 0.25), "7c an 80 ms core 0.17 s behind (under 3 frames = 240 ms) catches up, as before")
    check(resynced(1920, 0.4), "7d an 80 ms core 0.32 s behind (over 3 frames) resyncs, as before")
    check(
        not resynced(960, 0.48 - 1e-6, chunk_s=0.4) and resynced(960, 0.48 + 1e-6, chunk_s=0.4),
        "7e CAN FAIL: the 0.4-s-chunk threshold is chunk + frame exactly (a step of 0.48 s = 0.44 s behind)",
    )


class CountCore:
    frame_size = 1920

    def __init__(self):
        self.begun = 0

    def begin_sync(self, voice, text_prompt):
        self.begun += 1

    def step_pcm(self, chunk):
        return []


async def queued_client_left() -> int:
    import aiohttp
    from aiohttp import web

    core = CountCore()
    server = ls.LiveServer(core, idle_min=5, max_hours=1, label="q")
    app = web.Application()
    app.router.add_get("/api/chat", server.handle_chat)
    runner = web.AppRunner(app)  # as the real server (aiohttp's TestServer cancels a handler on disconnect)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            url = f"http://127.0.0.1:{port}/api/chat?voice_prompt=x&text_prompt=hi"
            async with aiohttp.ClientSession() as first:
                ws1 = await first.ws_connect(url)
                assert (await ws1.receive()).data == b"\x00"  # the first client holds the lock
                second = aiohttp.ClientSession()
                await second.ws_connect(url)  # queued behind it
                await asyncio.sleep(0.3)
                await second.close()  # the TCP connection drops; the queued handler never reads
                await asyncio.sleep(0.3)
                await ws1.close()
                for _ in range(100):
                    if len(server.sessions) == 1 and not server.lock.locked():
                        break
                    await asyncio.sleep(0.05)
                await asyncio.sleep(0.5)
        finally:
            await runner.cleanup()
    return core.begun


def check_queued_disconnect() -> None:
    n = asyncio.run(queued_client_left())
    check(n == 1, f"8a CAN FAIL: begin_sync ran only for the client that stayed ({n} runs, 2 pre-fix)")


def check_pt_voice() -> None:
    from speech_llm.full_duplex.moshi_family.live.voice_index import VoiceIndex

    core = types.SimpleNamespace(frame_size=1920, voice_index=VoiceIndex(None), nat_voices=["NATF0.pt", "NATM1.pt"])
    server = ls.LiveServer(core, idle_min=5, max_hours=1, label="x")
    ws = FakeWS()
    got = asyncio.run(server._resolve_voice(ws, "NATX9.pt"))
    check(
        got is None and b"unknown .pt voice" in (ws.closed_with or b""),
        f"9a CAN FAIL: an unknown .pt voice is refused with a reason ({got!r}, {ws.closed_with!r})",
    )
    got = asyncio.run(server._resolve_voice(FakeWS(), "NATM1.pt"))
    check(got is not None and got[0] == "NATM1.pt", "9b a .pt voice the core has is accepted")
    core2 = types.SimpleNamespace(frame_size=1920)  # a core without a nat list (base Moshi) ignores voices
    got = asyncio.run(ls.LiveServer(core2, idle_min=5, max_hours=1, label="x")._resolve_voice(FakeWS(), "NATX9.pt"))
    check(got is not None and got[0] == "NATX9.pt", "9c a core without a nat list still accepts (ignores) it")
    jre = [{"id": "a/b", "name": "A"}]
    _tag, reps = ls._ui_extras(jre, None, pt_voices=False)
    pre = [new for old, new, _n in reps if old.startswith("DEFAULT_VOICE_PROMPT")]
    check(
        pre == ['DEFAULT_VOICE_PROMPT = "jre:a/b"'],
        f"9d CAN FAIL: a page without .pt voices preselects its first offered voice ({pre}; pre-fix: NATF0.pt)",
    )
    _tag, reps = ls._ui_extras(jre, None, pt_voices=True)
    check(not [r for r in reps if r[0].startswith("DEFAULT_VOICE_PROMPT")], "9e a page with .pt voices keeps NATF0.pt")
    _tag, reps = ls._ui_extras(jre, None, default_voice="jre:z", pt_voices=False)
    pre = [new for old, new, _n in reps if old.startswith("DEFAULT_VOICE_PROMPT")]
    check(pre == ['DEFAULT_VOICE_PROMPT = "jre:z"'], f"9f an explicit default voice wins ({pre})")


def check_manifest_paths() -> None:
    rec = {"start_iso": "2026-12-08T06:00:00", "seconds": 1.0, "voice": "v", "recording": "r.wav"}
    with tempfile.TemporaryDirectory() as td:
        cwd = os.getcwd()
        os.chdir(td)
        try:
            with contextlib.redirect_stdout(io.StringIO()) as log:
                ls._append_manifest("doerg.jsonl", "bare", {"run": "x"}, rec)
                ls._append_manifest(os.path.join("a", "b", "m.jsonl"), "nested", {}, rec)
        finally:
            os.chdir(cwd)
        bare = os.path.join(td, "doerg.jsonl")
        lines = Path(bare).read_text().splitlines() if os.path.exists(bare) else []
        check(
            len(lines) == 1 and '"label": "bare"' in lines[0],
            f"10a CAN FAIL: a bare-filename manifest gets its line in the cwd ({len(lines)} lines; log "
            f"{log.getvalue().strip()!r})",
        )
        nested = os.path.join(td, "a", "b", "m.jsonl")
        ok = os.path.exists(nested) and len(Path(nested).read_text().splitlines()) == 1
        check(ok, "10b a nested path creates its dirs")

    import fcntl

    real_flock, at_unlock = fcntl.flock, []

    def spy_flock(f, op):  # the real lock; at the unlock, how many bytes the fd already holds
        if op == fcntl.LOCK_UN:
            at_unlock.append(os.fstat(f.fileno()).st_size)
        real_flock(f, op)

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "m.jsonl")
        fcntl.flock = spy_flock
        try:
            ls._append_manifest(path, "lock", {}, rec)
        finally:
            fcntl.flock = real_flock
        size = os.path.getsize(path)
        check(
            at_unlock == [size] and size > 0,
            f"10c CAN FAIL: the whole line is on disk when the lock is released ({at_unlock} bytes at unlock, {size} "
            "after close)",
        )


def paced_drop(server: "ls.LiveServer", target_s: float, n_pending: int) -> tuple[float, int, bool]:
    """One real ``_next_paced_chunk`` on a queue of ``n_pending`` loud samples at jitter target ``target_s`` ->
    (seconds counted dropped, samples dropped, what is left is the newest audio in order)."""
    chat = ls._Chat(server, ws=SendWS())
    chat.ctrl.target_s = target_s
    queue = np.linspace(0.1, 0.2, n_pending, dtype=np.float32)
    chat.pending = queue.copy()
    chat.prep_input = lambda x, real: x  # the chunk as taken from the queue
    chunk = chat._next_paced_chunk()
    left = np.concatenate([chunk, chat.pending])
    dropped = n_pending - left.size
    return chat.dropped_s, dropped, bool(np.array_equal(left, queue[dropped:]))


def check_drop_cap() -> None:
    fs = 1920
    try:
        low = ls.LiveServer(OkCore(), idle_min=5, max_hours=1, label="x", drop_cap_ms=400, jitter_ceil_ms=600)
    except ValueError as e:
        low = None
        check("--drop_cap_ms 400" in str(e), f"11a CAN FAIL: a cap below the jitter ceiling is refused at start ({e})")
    else:
        check(False, "11a CAN FAIL: a cap below the jitter ceiling is refused at start (accepted)")
        s, n, order = paced_drop(low, 0.5, 10000)  # what that server then does with the target above its cap
        check(s >= 0 and n >= 0 and n % fs == 0 and order,
              f"11b CAN FAIL: the drop under that cap is whole frames of the oldest audio ({s:.3f} s counted, {n} "
              "samples gone)")  # fmt: skip
    off = ls.LiveServer(OkCore(), idle_min=5, max_hours=1, label="x", drop_cap_ms=400, jitter="off")
    check(off.drop_cap_s == 0.4, "11c --jitter off (no cap in use) accepts any cap")
    at = ls.LiveServer(OkCore(), idle_min=5, max_hours=1, label="x", drop_cap_ms=600, jitter_ceil_ms=600)
    s, n, order = paced_drop(at, 0.6, 14400 + 5000)  # 5000 past the target: 2 whole frames
    check(
        n == 2 * fs and abs(s - n / 24000) < 1e-12 and order,
        f"11d a cap at the ceiling: the oldest whole frames past the target go, counted ({n} samples, {s:.3f} s)",
    )


MUTANTS = {  # name -> (owner, attribute, old text, new text): the real code with one fix undone
    "out_uncapped": (ls._Chat, "send_outs", "and self.out_n < self.fed_cap:", "and True:"),
    "c2_old": (ls._Chat, "paced_loop", "max(3 * frame_s, self.chunk_s + frame_s)", "3 * frame_s"),
    "c7_no_transport": (ls.LiveServer, "handle_chat", "or _client_gone(request)", ""),
    "c8a_no_nat": (ls.LiveServer, "_resolve_voice", "and voice not in nat", "and False"),
    "c8b_nat_default": (ls, "_ui_extras", "not default_voice and not pt_voices and offered", "False"),
    "manifest_bare": (ls, "_append_manifest", "if os.path.dirname(path):", "if True:"),
    "manifest_no_flush": (ls, "_append_manifest", "f.flush()", "pass"),
    "dropcap_unchecked": (ls.LiveServer, "__init__", 'jitter == "adaptive" and self.drop_cap_s < ceil_s', "False"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    if ap.parse_args().mutant:
        owner, attr, old, new = MUTANTS[ap.parse_args().mutant]
        src = textwrap.dedent(inspect.getsource(getattr(owner, attr)))
        assert src.count(old) == 1, old
        ns = dict(ls.__dict__)
        exec(compile(src.replace(old, new), "<mutant>", "exec"), ns)
        setattr(owner, attr, ns[attr])
    check_out_cap()
    check_task_errors()
    check_fed_cap()
    check_clip_voice()
    check_session_info()
    check_temp_client()
    check_resync()
    check_queued_disconnect()
    check_pt_voice()
    check_manifest_paths()
    check_drop_cap()
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

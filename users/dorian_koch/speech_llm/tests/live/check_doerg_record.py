"""Guard: the live server's Doerg benchmark recording (2026-09-25).

The Doerg benchmark is a team member's own conversations with our models, recorded by the live server
(``hpc-talk.py --record``, always on under ``hpc-talk-discord.py``) and listed one line per conversation
in an append-only manifest. A conversation lost at the end of a session (``--stop``, ``--max_hours``) or
a manifest line pointing at missing files would silently shrink it. Checks, on the REAL
``LiveServer.handle_chat`` (fake model core, aiohttp test client, Opus via sphn):

  1. a finished conversation writes: the stereo file (input as fed | model), the mono raw input (as
     received) with ~ the audio sent, the json (session record, recv_log, per-frame arrays of one length
     == frames, kind string of r/u), and ONE manifest line carrying ``--session_meta`` + those paths;
  2. a server stop while a conversation is OPEN (the stop hooks ``shutdown`` calls, the client still
     connected) ends it cleanly: recorded, ``ended_by == "server stop"``, manifest line written;
  3. CAN FAIL: with the stop hooks removed (the pre-2026-09-25 behaviour, ``os._exit`` straight away),
     the open conversation is NOT recorded within the same wait;
  4. without ``doerg_manifest`` nothing is appended (hpc-talk without ``--record`` stays manifest-free);
  5. (2026-09-28) a scripted client's ``POST /api/client_info`` lands in ITS conversation's record as
     ``client`` and its ``via`` replaces the session's in the manifest line; a report posted during an
     earlier conversation does not leak into the next one.
  6. (2026-12-11) a client that hangs up while a model step is in flight: that frame is recorded whole (frames ==
     the core's steps == per-frame kind / compute_ms == text pieces), no error. The server cancelled the step and
     recorded its input but not its output: 33 of the 55 Doerg recordings to then had ``kind`` one longer than
     ``frames`` (a GPU step fills most of a frame), and under load (a slow first step) this guard failed 1h.
     CAN FAIL: ``_Chat.step_grace_s = 0`` (the step cancelled at once, the pre-fix behaviour) loses that frame.
  7. (2026-12-11) the handler cancelled while a step is in flight (aiohttp's shutdown): when it has ended no
     conversation loop is alive and the core takes no step after the record. CAN FAIL: the pre-fix ``_Chat.run``
     (its clean-up only on a normal return): its stepper outlives the record, the step in flight is not in it, and
     the stepper then dies writing to the closed socket (``Task exception was never retrieved``).
  8. (2026-12-11) the handler cancelled AGAIN while ``run`` waits for the step in flight (the client hung up, then
     aiohttp's shutdown): no conversation loop is alive when the record is saved (the lock is released right
     after). CAN FAIL: the grace wait without its own clean-up (the first version of this fix) let the
     CancelledError out with the stepper still running.
  9. (2026-12-13) two conversations that start in the same second (one shorter than 1 s then the next, or two
     servers on one ``record_dir``) keep BOTH recordings (``<stamp>``, ``<stamp>-2``: wav, raw input, json). CAN FAIL:
     the pre-fix name (``<stamp>`` only) makes the second overwrite the first.
 10. (2026-12-13) the audio write fails after the name is claimed: no empty ``.json`` or partial file stays and
     ``recording_error`` is in the session record.
 11. (2026-12-13) the recording as ``hpc-talk.py --record`` starts the server (its command line through the real
     ``_parse_args`` / ``_live_server``): stereo and raw input are 16-bit PCM WAV, lossless, the format of every Doerg
     recording (the input-chain analysis reads them). CAN FAIL: the server must refuse ``--ffmpeg``. hpc-talk.py
     passed our InstallFFmpeg binary, which has no rpath to its ``lib/``: every recording printed ``libavdevice.so.62:
     cannot open shared object file`` twice and kept the WAV (41 of the session logs, 2026-09-28 to 12-10); with a
     working FFmpeg the old path would have replaced the WAV with lossy AAC ``.mp4``.

The client and the core are synchronised by events (the core blocks in step ``block_at`` until released; the
release waits for the server to have seen the end), so 6 and 7 do not depend on machine load.

moshi_family venv (torch, sphn, aiohttp, soundfile), CPU, a few seconds::

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && \\
        PYTHONPATH=recipe \\
        python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/live/check_doerg_record.py'
"""

import asyncio
import contextlib
import glob
import inspect
import json
import os
import sys
import tempfile
import textwrap
import threading
from collections.abc import Iterator

import numpy as np

from speech_llm.full_duplex.common.live import server as ls

FAILS: list[str] = []
SR = 24000


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


class FakeCore:
    """Counts its steps; step ``block_at`` signals ``started`` and blocks until ``release`` (a step in flight)."""

    frame_size = 1920

    def __init__(self, block_at: int | None = None):
        self.steps, self.block_at = 0, block_at
        self.started, self.release = threading.Event(), threading.Event()

    def begin_sync(self, voice, text_prompt):
        pass

    def step_pcm(self, chunk):
        self.steps += 1
        if self.steps == self.block_at:
            self.started.set()
            self.release.wait(30)
        return [(np.full(1920, 0.1, np.float32), "hi")]


def tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


async def conversation(
    td: str, manifest: str | None, stop_mid: str | None, client_info: dict | None = None, server=None
) -> tuple[ls.LiveServer, bool]:
    """One conversation of 3 s of audio. ``stop_mid``: None = the client closes; "hooks" = server stop
    while open; "mutant" = the same with the stop hooks removed. Returns (server, recorded within 5 s)."""
    import sphn
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    server = server or ls.LiveServer(
        FakeCore(),
        idle_min=5,
        max_hours=1,
        label="fake@1",
        record_dir=os.path.join(td, "rec"),
        doerg_manifest=manifest,
        session_meta={"run": "fake", "step": 1, "via": "check"},
    )
    app = web.Application()
    app.router.add_get("/api/chat", server.handle_chat)
    app.router.add_post("/api/client_info", server.handle_client_info)
    n_before = len(server.sessions)
    async with TestClient(TestServer(app)) as cl:
        ws = await cl.ws_connect("/api/chat?voice_prompt=NATF2.pt&text_prompt=hello")
        msg = await ws.receive()
        assert msg.data == b"\x00", msg
        w = sphn.OpusStreamWriter(SR)

        async def drain():  # a browser keeps reading (and so answers the server's close)
            async for _ in ws:
                pass

        reader = asyncio.create_task(drain())
        pcm = tone(3.0)
        for i in range(0, pcm.size, 480):
            pkt = w.append_pcm(pcm[i : i + 480])
            if pkt:
                await ws.send_bytes(b"\x01" + pkt)
            await asyncio.sleep(0.004)
        await asyncio.sleep(0.5)
        if client_info is not None:
            r = await cl.post("/api/client_info", data=json.dumps(client_info))
            assert r.status == 200, r.status
        if stop_mid is None:
            await ws.close()
        else:
            server.stopping = True
            if stop_mid == "mutant":
                server.stop_hooks.clear()
            for hook in list(server.stop_hooks):
                hook()
        recorded = False
        for _ in range(50):
            if len(server.sessions) > n_before:
                recorded = True
                break
            await asyncio.sleep(0.1)
        if not ws.closed:
            await ws.close()
        reader.cancel()
        for _ in range(50):  # let the handler finish before the test server goes away
            if server.active == 0:
                break
            await asyncio.sleep(0.1)
    return server, recorded


async def end_mid_step(td: str, how: str, release_after_record: bool = False) -> dict:
    """A conversation that ends while the core's step 10 is in flight: ``how`` = "client" (the client closes),
    "cancel" (the handler task is cancelled) or "client+cancel" (the client closes, then the handler is cancelled in
    the grace wait). Returns the record, the core's steps 0.5 s after it, the conversation loops still alive then and
    at the moment the record was saved. ``release_after_record``: the step is released after the record is saved."""
    import sphn
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    core = FakeCore(block_at=10)
    server = ls.LiveServer(core, idle_min=5, max_hours=1, label="fake@1", record_dir=td)
    handlers, at_save = [], []
    save = server._save_recording

    def save_seen(chat, rec, t_start):  # the loops alive when the record is saved (the lock goes right after)
        at_save.extend(chat_loops())
        save(chat, rec, t_start)

    server._save_recording = save_seen  # this test's own server instance

    async def chat_route(request):
        handlers.append(asyncio.current_task())
        return await server.handle_chat(request)

    app = web.Application()
    app.router.add_get("/api/chat", chat_route)
    async with TestClient(TestServer(app)) as cl:
        ws = await cl.ws_connect("/api/chat?voice_prompt=NATF2.pt&text_prompt=hello")
        assert (await ws.receive()).data == b"\x00"

        async def drain():
            async for _ in ws:
                pass

        reader = asyncio.create_task(drain())
        w, pcm = sphn.OpusStreamWriter(SR), tone(3.0)
        for i in range(0, pcm.size, 480):
            pkt = w.append_pcm(pcm[i : i + 480])
            if pkt:
                await ws.send_bytes(b"\x01" + pkt)
            await asyncio.sleep(0.004)
        for _ in range(3000):  # the step is in flight
            if core.started.is_set():
                break
            await asyncio.sleep(0.01)
        chat = next(iter(server.stop_hooks)).__self__
        if how.startswith("client"):
            await ws.close()
        else:
            handlers[0].cancel()
        for _ in range(300):  # the server has seen the end (the pre-fix run never sets it on "cancel": 3 s, then on)
            if chat.close:
                break
            await asyncio.sleep(0.01)
        if how == "client+cancel":  # run() is in its grace wait, the step still blocked: cancel the handler there
            await asyncio.sleep(0.1)
            handlers[0].cancel()
            for _ in range(300):  # the record is saved (the first-version fix: at once, the stepper still running)
                if server.sessions:
                    break
                await asyncio.sleep(0.01)
        for _ in range(1000 if release_after_record else 0):
            if server.sessions:
                break
            await asyncio.sleep(0.01)
        core.release.set()
        for _ in range(100):
            if server.sessions:
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.5)  # a loop that outlived the conversation steps on meanwhile
        steps = core.steps
        alive = chat_loops()
        chat.close = True  # stops a pre-fix orphan before the test server goes
        if not ws.closed:
            await ws.close()
        reader.cancel()
    recs = sorted(glob.glob(os.path.join(td, "*.json")))
    if not recs:
        return {"doc": {"session": {}, "per_frame": {}, "text": []}, "steps": steps, "alive": alive, "at_save": at_save}
    with open(recs[-1]) as f:
        doc = json.load(f)
    return {"doc": doc, "steps": steps, "alive": alive, "at_save": at_save}


def chat_loops() -> list[str]:
    """The conversation loops (``_Chat.*`` tasks) not yet done."""
    return [
        t.get_coro().__qualname__
        for t in asyncio.all_tasks()
        if not t.done() and getattr(t.get_coro(), "__qualname__", "").startswith("_Chat.")
    ]


def whole(r: dict) -> tuple[bool, str]:
    """The record has the frame in flight whole: frames == core steps == kind == compute_ms == text, no error."""
    doc = r["doc"]
    n, pf = doc["session"].get("frames"), doc.get("per_frame", {})
    lens = (n, r["steps"], len(pf.get("kind", "")), len(pf.get("compute_ms", [])), len(doc.get("text", [])))
    ended = doc["session"].get("ended_by", "")
    ok = len(set(lens)) == 1 and not str(ended).startswith("error")
    return ok, f"frames, core steps, kind, compute_ms, text = {lens}; ended_by {ended!r}"


def mutant_run(old: str, new: str, name: str):
    """``_Chat.run`` with ``old`` (once in its source) replaced by ``new``."""
    src = textwrap.dedent(inspect.getsource(ls._Chat.run))
    assert src.count(old) == 1, f"run() changed: update the {name} mutant"
    ns = dict(ls.__dict__)
    exec(compile(src.replace(old, new), f"<{name} run>", "exec"), ns)
    return ns["run"]


def pre_fix_run():
    """``_Chat.run`` with its clean-up only on a normal return (the code before 2026-12-11)."""
    old = "    try:\n        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)\n    finally:"
    new = "    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)\n    if True:"
    return mutant_run(old, new, "pre-fix")


def unguarded_grace_run():
    """``_Chat.run`` whose grace wait has no clean-up of its own (the first version of the 2026-12-11 fix)."""
    old = (
        "        try:\n            if not stepper.done():\n"
        "                await asyncio.wait([stepper], timeout=self.step_grace_s)\n        finally:"
    )
    new = (
        "        if not stepper.done():\n"
        "            await asyncio.wait([stepper], timeout=self.step_grace_s)\n        if True:"
    )
    return mutant_run(old, new, "unguarded-grace")


def check_end_mid_step(td: str) -> None:
    ok, what = whole(asyncio.run(end_mid_step(os.path.join(td, "6"), "client")))
    check(ok, f"6a a hang-up during a step: that frame is recorded whole ({what})")
    grace = ls._Chat.step_grace_s
    ls._Chat.step_grace_s = 0
    try:
        ok, what = whole(asyncio.run(end_mid_step(os.path.join(td, "6m"), "client", release_after_record=True)))
    finally:
        ls._Chat.step_grace_s = grace
    check(not ok, f"6b CAN FAIL: the step cancelled at once loses that frame ({what})")

    r = asyncio.run(end_mid_step(os.path.join(td, "7"), "cancel"))
    ok, what = whole(r)
    check(ok and not r["alive"], f"7a the handler cancelled mid-step: no loop outlives it ({what}; alive {r['alive']})")
    run = ls._Chat.run
    ls._Chat.run = pre_fix_run()
    try:
        r = asyncio.run(end_mid_step(os.path.join(td, "7m"), "cancel"))
    finally:
        ls._Chat.run = run
    ok, what = whole(r)
    check(not ok, f"7b CAN FAIL: the pre-fix run steps the model past its record ({what})")

    r = asyncio.run(end_mid_step(os.path.join(td, "8"), "client+cancel"))
    check(
        bool(r["doc"]["session"]) and not r["at_save"] and not r["alive"],
        f"8a cancelled again in the grace wait: no loop alive when the record is saved (alive {r['at_save']})",
    )
    ls._Chat.run = unguarded_grace_run()
    try:
        r = asyncio.run(end_mid_step(os.path.join(td, "8m"), "client+cancel"))
    finally:
        ls._Chat.run = run
    check(bool(r["at_save"]), f"8b CAN FAIL: the grace wait without its own clean-up (alive {r['at_save']})")


@contextlib.contextmanager
def fd2_text() -> Iterator[list[str]]:
    """What is written to fd 2 inside the block, child processes included: ``out[0]`` after it."""
    out = [""]
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile("w+") as f:
        os.dup2(f.fileno(), 2)
        try:
            yield out
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            f.seek(0)
            out[0] = f.read()


def check_record_wav(td: str) -> None:
    """11: the recording of a server started with ``hpc-talk.py --record``'s command line."""
    import soundfile as sf

    man = os.path.join(td, "11", "sessions.jsonl")
    meta = json.dumps({"run": "fake", "step": 1, "via": "check"})
    argv = ["--record_dir", os.path.join(td, "11", "rec"), "--doerg_manifest", man, "--session_meta", meta]
    family, _, args = ls._parse_args(argv)
    with fd2_text() as err:
        _, rec_ok = asyncio.run(conversation(td, None, None, server=ls._live_server(FakeCore(), args, family, "f@1")))
    e = (lines(man) or [{}])[-1]
    files = [e.get("recording"), e.get("recording_raw_input")]
    kinds = [sf.info(p).subtype if p and p.endswith(".wav") and os.path.exists(p) else p for p in files]
    check(
        rec_ok and kinds == ["PCM_16", "PCM_16"] and "shared libraries" not in err[0],
        f"11a hpc-talk's command line: stereo and raw input are PCM_16 WAV ({kinds}; stderr {err[0][-300:]!r})",
    )
    ffmpeg = os.path.join(os.path.realpath("output/ffmpeg"), "bin", "ffmpeg")  # the InstallFFmpeg build it passed
    try:
        with fd2_text():  # argparse's usage error
            family, _, args = ls._parse_args([*argv, "--ffmpeg", ffmpeg])
    except SystemExit:
        check(True, "11b CAN FAIL: --ffmpeg (hpc-talk.py's FFmpeg until 2026-12-13) is refused")
        return
    with fd2_text() as err:
        asyncio.run(conversation(td, None, None, server=ls._live_server(FakeCore(), args, family, "f@1")))
    e = (lines(man) or [{}])[-1]
    check(False, f"11b CAN FAIL: the server takes --ffmpeg {ffmpeg}: {e.get('recording')}; stderr {err[0][-300:]!r}")


def lines(path: str) -> list[dict]:
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def check_same_second(td: str) -> None:
    """Check 9: two sequential conversations on one server, both saved with the SAME start time."""
    server = ls.LiveServer(FakeCore(), idle_min=5, max_hours=1, label="fake@1", record_dir=os.path.join(td, "same"))
    save = server._save_recording
    server._save_recording = lambda chat, rec, t_start: save(chat, rec, 1_700_000_000.0)
    for _ in range(2):
        asyncio.run(conversation(td, None, None, server=server))
    rec = os.path.join(td, "same")
    files = sorted(os.listdir(rec))
    jsons = [f for f in files if f.endswith(".json")]
    check(len(jsons) == 2 and len(files) == 6, f"9a both same-second conversations keep their files ({files})")
    paths = [s.get("recording") for s in server.sessions]
    check(
        len(set(paths)) == 2 and all(p and os.path.exists(p) for p in paths),
        f"9b the two records name distinct existing files ({paths})",
    )
    check(all(os.path.getsize(os.path.join(rec, j)) != 0 for j in jsons), "9c no claim file is left empty")

    # 10: the audio write fails after the claim: no empty .json / partial file stays, recording_error is recorded
    bad = ls.LiveServer(FakeCore(), idle_min=5, max_hours=1, label="fake@1", record_dir=os.path.join(td, "bad"))
    real = ls._write_audio

    def failing(base, pcm, sr):
        real(base, pcm, sr)  # a partial file exists, then the disk is "full"
        raise OSError("disk full")

    ls._write_audio = failing
    try:
        asyncio.run(conversation(td, None, None, server=bad))
    finally:
        ls._write_audio = real
    left = os.listdir(os.path.join(td, "bad"))
    check(not left, f"10a a failed write leaves no empty .json or partial file ({left})")
    check(
        bool(bad.sessions) and "disk full" in bad.sessions[-1].get("recording_error", ""),
        "10b recording_error is recorded",
    )


def main() -> int:
    import soundfile as sf

    with tempfile.TemporaryDirectory() as td:
        man = os.path.join(td, "doerg", "sessions.jsonl")
        server, rec_ok = asyncio.run(conversation(td, man, None))
        check(rec_ok, "1a a closed conversation is recorded")
        L = lines(man)
        check(len(L) == 1, f"1b one manifest line ({len(L)})")
        if L:
            e = L[0]
            check(
                e.get("benchmark") == "doerg"
                and e.get("run") == "fake"
                and e.get("step") == 1
                and e.get("via") == "check",
                "1c the line carries --session_meta",
            )
            check(
                e.get("label") == "fake@1" and e.get("voice") == "NATF2.pt" and e.get("text_prompt") == "hello",
                "1d label, voice and prompt",
            )
            paths = [e.get("recording"), e.get("recording_raw_input"), e.get("recording_json")]
            check(all(p and os.path.exists(p) for p in paths), f"1e the recording paths exist: {paths}")
            if all(p and os.path.exists(p) for p in paths):
                st, sr = sf.read(e["recording"])
                raw, _ = sf.read(e["recording_raw_input"])
                check(st.ndim == 2 and st.shape[1] == 2 and sr == SR, "1f stereo at 24 kHz")
                check(abs(raw.size / SR - 3.0) < 0.2, f"1g raw input ~ the 3.0 s sent ({raw.size / SR:.2f} s)")
                with open(e["recording_json"]) as f_rec:
                    doc = json.load(f_rec)
                pf = doc.get("per_frame", {})
                n = doc["session"]["frames"]
                check(
                    n > 0
                    and len(pf.get("kind", "")) == n
                    and len(pf.get("compute_ms", [])) == n
                    and set(pf.get("kind", "")) <= {"r", "u"}
                    and server.core.steps == n,
                    f"1h per-frame arrays have one entry per frame ({n} frames, {len(pf.get('kind', ''))} kind, "
                    f"{len(pf.get('compute_ms', []))} compute_ms, {server.core.steps} core steps)",
                )
                check(len(doc.get("recv_log", {}).get("rows", [])) > 10, "1i packet arrival log present")
                check(len(doc.get("text", [])) == n, "1j text pieces by frame")

        man2 = os.path.join(td, "doerg2", "sessions.jsonl")
        server, rec_ok = asyncio.run(conversation(td, man2, "hooks"))
        L = lines(man2)
        check(rec_ok and len(L) == 1, "2a a server stop during an open conversation records it + manifest line")
        check(bool(L) and L[0]["record"].get("ended_by") == "server stop", "2b marked ended_by = server stop")

        man3 = os.path.join(td, "doerg3", "sessions.jsonl")
        server, rec_ok = asyncio.run(conversation(td, man3, "mutant"))
        check(not rec_ok, "3 CAN FAIL: without the stop hooks the open conversation is not recorded in time")

        server, rec_ok = asyncio.run(conversation(os.path.join(td, "x"), None, None))
        check(rec_ok and not os.path.exists(os.path.join(td, "x", "doerg")), "4 no manifest without doerg_manifest")

        man5 = os.path.join(td, "doerg5", "sessions.jsonl")
        info = {"via": "discord-voice", "discord_user_id": "123", "bridge": {"added_latency_ms": 250.0}}
        server, rec_ok = asyncio.run(conversation(td, man5, None, client_info=info))
        server, rec_ok2 = asyncio.run(conversation(td, man5, None, server=server))
        L = lines(man5)
        check(rec_ok and rec_ok2 and len(L) == 2, f"5a two conversations, two lines ({len(L)})")
        if len(L) == 2:
            check(L[0]["record"].get("client") == info, "5b client_info lands in its conversation's record")
            check(L[0].get("via") == "discord-voice", "5c its via replaces the session's in the manifest line")
            check(
                "client" not in L[1]["record"] and L[1].get("via") == "check",
                "5d the next conversation carries no stale client_info",
            )
        check_end_mid_step(td)
        check_same_second(td)
        check_record_wav(td)
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

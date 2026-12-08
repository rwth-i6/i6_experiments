"""Guard: the fast TTS workers' CUDA side thread (``workers/tts/cuda_side_worker.py``) runs on the worker's GPU.

``side_stream_worker`` used to create its stream with ``torch.cuda.Stream()`` in a fresh thread, whose current device
is cuda:0, and the producer recorded its event with ``ev.record()`` on the current device's stream: with the model on
another card (``load(device="cuda:1")``) the 2nd stage ran on a cuda:0 stream and waited on a cuda:0 event, so it
never waited for the producer's work on cuda:1. Now the thread enters the model's device, creates its stream there,
and ``submit`` records the event on that device's current stream.

  [1] CPU (torch.cuda faked): for cuda:1 and cuda:0, the stream is created on the given device, inside that device's
      context, every batch runs under that stream after waiting for its event, and ``submit`` records on
      ``current_stream(device)``; an exception in ``run`` lands in ``err``.
  [2] both callers (``chatterbox_fast_mtl.synthesize``, ``qwen3_tts_fast.synthesize``) hand the model's device to the
      thread and to ``submit``, and record no event of their own (AST).
  [3] real CUDA (skipped without a GPU): on cuda:0 and, with 2+ GPUs, the last card, a batch run on the side thread
      sees the stream's device and current device == the worker's device, and its result equals the producer's
      value computed before ``submit`` (the event orders them).

CAN FAIL: ``--mutant old`` (the previous body: ``torch.cuda.Stream()``, no device context, ``ev.record()``) fails
[1] for cuda:1 (stream device None, recorded on the default stream). CPU, setup venv, seconds ([3] on a GPU node):
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/tts_sft_data/check_cuda_side_worker.py
"""

import ast
import contextlib
import queue
import sys
import threading
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))

import torch  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.workers.tts import cuda_side_worker as W  # noqa: E402

MUTANT = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv else ""
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name}{'' if ok or not detail else f'  ({detail})'}", flush=True)
    if not ok:
        FAILS.append(name)


def _old_submit(q, batch, device):
    ev = torch.cuda.Event()
    ev.record()
    q.put((ev, batch))


def _old_worker(q, run, err, device):
    side = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(side):
        while (job := q.get()) is not None:
            ev, batch = job
            side.wait_event(ev)
            try:
                run(batch)
            except Exception as e:
                err.append(e)


class FakeCuda:
    """``torch.cuda`` stand-ins that log what the side thread does: device contexts, streams, events."""

    def __init__(self):
        self.log, self.ctx = [], threading.local()
        fake = self

        class Stream:
            def __init__(self, device=None):
                self.device = None if device is None else torch.device(device)
                self.ctx_device = getattr(fake.ctx, "device", None)
                fake.log.append(("stream", self.device, self.ctx_device))

            def wait_event(self, ev):
                fake.log.append(("wait", ev.stream))

        class Event:
            def __init__(self):
                self.stream = None

            def record(self, stream=None):
                self.stream = stream if stream is not None else "default"

        @contextlib.contextmanager
        def device(d):
            prev, fake.ctx.device = getattr(fake.ctx, "device", None), torch.device(d)
            try:
                yield
            finally:
                fake.ctx.device = prev

        @contextlib.contextmanager
        def stream(s):
            prev, fake.ctx.stream = getattr(fake.ctx, "stream", None), s
            try:
                yield
            finally:
                fake.ctx.stream = prev

        self.Stream, self.Event, self.device, self.stream = Stream, Event, device, stream
        self.current_stream = lambda d=None: ("current", None if d is None else torch.device(d))

    @contextlib.contextmanager
    def installed(self):
        names = ("Stream", "Event", "device", "stream", "current_stream")
        saved = {n: getattr(torch.cuda, n) for n in names}
        for n in names:
            setattr(torch.cuda, n, getattr(self, n))
        try:
            yield
        finally:
            for n, v in saved.items():
                setattr(torch.cuda, n, v)


def fake_cuda(worker, submit):
    """[1] the side thread on cuda:1 and cuda:0 with torch.cuda faked."""
    for dev in (torch.device("cuda:1"), torch.device("cuda:0")):
        fake, q, err, seen = FakeCuda(), queue.Queue(), [], []

        def run(batch, fake=fake):
            if batch == "boom":
                raise ValueError("boom")
            seen.append((batch, getattr(fake.ctx, "stream", None)))

        with fake.installed():
            th = threading.Thread(target=worker, args=(q, run, err, dev))
            th.start()
            for b in ("a", "b", "boom"):
                submit(q, b, dev)
            q.put(None)
            th.join()
        streams = [e for e in fake.log if e[0] == "stream"]
        waits = [e[1] for e in fake.log if e[0] == "wait"]
        side = seen[0][1] if seen else None
        check(f"[1] {dev}: one stream, created on {dev} inside its device context",
              len(streams) == 1 and streams[0][1:] == (dev, dev), streams)  # fmt: skip
        check(f"[1] {dev}: every batch runs under that stream, after waiting for an event on {dev}'s current stream",
              [b for b, _ in seen] == ["a", "b"] and all(s is side and s.device == dev for _, s in seen)
              and waits == [("current", dev)] * 3, (seen, waits))  # fmt: skip
        check(f"[1] {dev}: an exception in run lands in err", [str(e) for e in err] == ["boom"], err)


def callers():
    """[2] both workers pass the model's device to the thread and to submit, and record no event themselves."""
    tts = Path(W.__file__).parent
    for name, dev in (("chatterbox_fast_mtl.py", "model.t3.device"), ("qwen3_tts_fast.py", "dec.K.device")):
        tree = ast.parse((tts / name).read_text())
        syn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "synthesize")
        calls = [n for n in ast.walk(syn) if isinstance(n, ast.Call)]
        threads = [c for c in calls if any(getattr(k.value, "id", "") == "side_stream_worker" for k in c.keywords)]
        targs = [ast.unparse(k.value) for c in threads for k in c.keywords if k.arg == "args"]
        subs = [ast.unparse(c) for c in calls if getattr(c.func, "id", "") == "submit"]
        own = [ast.unparse(c) for c in calls if ast.unparse(c.func).endswith(("cuda.Event", ".record"))]
        check(f"[2] {name}: the side thread gets {dev}", len(targs) == 1 and targs[0].endswith(f", {dev})"), targs)
        check(f"[2] {name}: submit(..., {dev}) and no event of its own",
              len(subs) == 1 and subs[0].endswith(f", {dev})") and not own, (subs, own))  # fmt: skip


def real_cuda(worker, submit):
    """[3] the real thing on cuda:0 and the last card."""
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n == 0:
        print("[skip] [3] no CUDA device")
        return
    for dev in sorted({torch.device("cuda:0"), torch.device(f"cuda:{n - 1}")}, key=str):
        q, err, got = queue.Queue(), [], {}
        x = torch.full((4096, 4096), 2.0, device=dev)

        def run(batch, dev=dev):
            got["stream_dev"], got["cur"] = torch.cuda.current_stream().device, torch.cuda.current_device()
            got["sum"] = float(batch.sum())

        th = threading.Thread(target=worker, args=(q, run, err, dev))
        th.start()
        y = x @ x  # the producer's work on dev's current stream; the side thread must wait for it
        submit(q, y, dev)
        q.put(None)
        th.join()
        want = float((x @ x).sum())
        check(f"[3] {dev}: the side thread's stream and current device are {dev}; its result follows the event",
              not err and got.get("stream_dev") == dev and got.get("cur") == dev.index and got.get("sum") == want,
              (got, want, err))  # fmt: skip


def main():
    worker, submit = (_old_worker, _old_submit) if MUTANT == "old" else (W.side_stream_worker, W.submit)
    fake_cuda(worker, submit)
    callers()
    real_cuda(worker, submit)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

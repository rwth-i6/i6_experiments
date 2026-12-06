"""Guard: the podcast episode worker's (``moshi_family/ingest/podcast_episode_main.py``) download wait, reference-clip
cleanup and encode timing.

  [1] ``next_download``: a queue read that times out just before the last download queues its result, with every
      download then finished, returns that result (until 2026-11-30 it raised ``SystemExit``, "results never arrived",
      with a valid result queued).
  [2] ``speaker_ref_clips``: when a later clip's write fails, the clips already written are deleted (the caller only
      learns the paths on success; until 2026-11-30 they stayed in the scratch dir).
  [3] ``encode_part`` returns the encoder's wall time only: the manifest write is not ``encode_sec`` (as before the
      2026-11-30 split; the split briefly counted it).

Each fails on the code before the 2026-11-30 fix. Setup ``.venv``, CPU, seconds, from the setup root::

    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/ingest/check_podcast_episode_worker.py
"""

import os
import queue
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

SETUP = next((p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir()), Path.cwd())
sys.path.insert(0, str(SETUP / "recipe" / "speech_llm" / "full_duplex"))

from moshi_family.ingest import podcast_episode_main as pem  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{'' if cond else ' ' + str(detail)}")
    if not cond:
        fails.append(name)


class _RacyQueue:
    """Empty at the timed read; the last result lands right after it (the producer's put racing the timeout)."""

    def __init__(self, late):
        self.late, self.q = late, queue.Queue()

    def get(self, timeout=None):
        if self.late is not None:
            self.q.put(self.late)
            self.late = None
            raise queue.Empty
        return self.q.get(timeout=timeout)

    def get_nowait(self):
        return self.q.get_nowait()


class _Done:
    def done(self):
        return True


print("[1] next_download: a result queued as the last download finishes is not lost")
item = ({"item_id": "ep1"}, "/tmp/x.bin", 3, None)
args = types.SimpleNamespace(queue_timeout_sec=0.01)
try:
    got = pem.next_download(_RacyQueue(item), args, [_Done()], {"q_wait": 0.0}, 1)
except SystemExit as e:
    got = f"SystemExit: {e}"
check("the late result is returned", got == item, got)

print("[2] speaker_ref_clips: a failed write leaves no clip behind")
sr = 16000
mono = np.random.default_rng(0).uniform(-0.1, 0.1, 240 * sr).astype(np.float32)
turns = [{"speaker": "A", "start": 0.0, "end": 100.0}, {"speaker": "B", "start": 120.0, "end": 220.0}]
import soundfile  # noqa: E402

real_write, n_writes = soundfile.write, [0]


def write_then_fail(path, *a, **kw):
    n_writes[0] += 1
    if n_writes[0] == 2:
        raise OSError("disk full")
    return real_write(path, *a, **kw)


with tempfile.TemporaryDirectory() as td:
    ok_paths, _meta = pem.speaker_ref_clips(mono, sr, turns, td, "ep")
    check("both speakers get a clip (the test drives the real loop)", len(ok_paths) == 2, ok_paths)
with tempfile.TemporaryDirectory() as td:
    soundfile.write = write_then_fail
    try:
        pem.speaker_ref_clips(mono, sr, turns, td, "ep")
        raised = False
    except OSError:
        raised = True
    finally:
        soundfile.write = real_write
    left = sorted(os.listdir(td))
    check("the failure propagates and no clip is left", raised and not left, f"raised {raised}, left {left}")

print("[3] encode_part: encode_sec is the encoder only")
real_run, real_dumps = pem.subprocess.run, pem.json.dumps
pem.subprocess.run = lambda *a, **kw: time.sleep(0.2)
pem.json.dumps = lambda x, **kw: (time.sleep(0.5) if isinstance(x, dict) else None, real_dumps(x, **kw))[1]  # slow row
try:
    with tempfile.TemporaryDirectory() as td:
        a = types.SimpleNamespace(moshi_lib_parent="", mimi_python="py", mimi_encoder="enc", hf_repo="r",
                                  loudness_norm="", encode_mode="m", user_augment="", encode_timeout_sec=1)  # fmt: skip
        t_enc = pem.encode_part(a, {"x": 1}, os.path.join(td, "m.jsonl"), os.path.join(td, "part"), "ep")
finally:
    pem.subprocess.run, pem.json.dumps = real_run, real_dumps
check(
    "returns the encoder's seconds (~0.2), not the manifest write's",
    isinstance(t_enc, float) and 0.15 < t_enc < 0.45,
    t_enc,
)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

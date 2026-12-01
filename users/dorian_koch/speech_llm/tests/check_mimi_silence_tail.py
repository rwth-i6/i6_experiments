"""Guard: a codes-path segment's silence tail is encoded WITH its user span (``--silence_tail_s``).

WHY. ``RolloutGenerator._silence_tail_codes`` encodes the reply window's silence from a FRESH Mimi state, while the PCM
path encodes user audio + zeros as one stream, so its first silence frames still carry the speech's encoder state:
only ~39% of codebook-0 frames agree. ``seamless_encode_main.encode_span_with_tail`` stores the one-stream tail with
the span; ``CodesSegmentSource`` hands it over as ``Segment.tail_codes``; ``RolloutGenerator._segment_tail_codes`` uses it.
Real Mimi, real speech (JRE rows), CPU, ~1 min. Reference = the PCM path (per-frame streaming encode of span + zeros).
  [1] stored tail vs the PCM path's tail: codebook-0 agreement >= 0.9; the fresh-state tail is < 0.6 (the residual).
  [2] the span part is the old offline encode (frame count identical, codes equal), so tail_frames=0 users are unchanged.
  [3] CodesSegmentSource splits the stored array into user_codes / tail_codes; no tail_frames key = tail_codes None.
  [4] the generator feeds the stored tail (first capture_s worth of frames), falls back to the fresh tail without one,
      and raises when the stored tail is shorter than capture_s.
  [5] CAN FAIL: the tail encoded separately (fresh state) fails [1]; a generator that ignores tail_codes fails [4].
  [6] SeamlessSegmentEncodeJob: silence_tail_s=0 keeps the old hash (hash-excluded), > 0 is a different job.

    CUDA_HOME=/usr PYTHONPATH=recipe/speech_llm/full_duplex:recipe .venv/bin/python <this file>   (setup root, CPU)
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.getcwd(), "recipe", "speech_llm", "full_duplex"))
sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(
    0, os.path.join(os.getcwd(), "recipe", "sisyphus")
)  # the real package, not recipe/sisyphus as a namespace

import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets import load_from_disk  # noqa: E402

from moshi.models import loaders as ml  # noqa: E402
from moshi_family.rl.generator import RolloutGenerator  # noqa: E402
from moshi_family.rl.seamless_encode_main import encode_span_with_tail  # noqa: E402
from moshi_family.rl.segments import CodesSegmentSource  # noqa: E402

FS = 1920
TAIL_S = 12.0
TAIL = round(TAIL_S * 12.5)

mimi = ml.CheckpointInfo.from_hf_repo("kyutai/moshiko-pytorch-bf16").get_mimi(device="cpu")
mimi.set_num_codebooks(8)

# 7.3 s of real speech (not a whole number of frames: the partial last frame is part of the contract)
ds = load_from_disk("output/persona/p0_data")
pieces, total = [], 0
for i in range(50):
    r = ds[i]
    k, f = int(r["n_codebooks"]), int(r["n_frames"])
    with torch.no_grad():
        pieces.append(
            mimi.decode(torch.from_numpy(np.asarray(r["codes_assistant"], np.int64).reshape(k, f))[None])[0, 0].numpy()
        )
    total += pieces[-1].shape[0]
    if total >= round(7.3 * 24000):
        break
user = np.concatenate(pieces)[: round(7.3 * 24000)].astype(np.float32)
assert user.size % FS != 0
n_user = -(-user.size // FS)

with torch.no_grad():
    # PCM path: user + zeros, one frame per call from a fresh streaming state (RolloutGenerator.generate)
    pcm = np.concatenate([user, np.zeros(n_user * FS - user.size + TAIL * FS, np.float32)])
    with mimi.streaming(1):
        ref = torch.cat(
            [mimi.encode(torch.from_numpy(pcm[s : s + FS])[None, None]) for s in range(0, pcm.size, FS)], -1
        )[0]
    ref_tail = ref[:, n_user:]

    stored = torch.from_numpy(encode_span_with_tail(mimi, user, TAIL).astype(np.int64))
    old = mimi.encode(torch.from_numpy(user)[None, None])[0]  # what tail_frames=0 stores today
    assert stored.shape[1] == n_user + TAIL, stored.shape
    tail = stored[:, n_user:]

    def agree(t):
        return float((t[0] == ref_tail[0]).float().mean())

    # [5] mutant: the span encoded alone, the tail encoded separately from a fresh state
    sep = mimi.encode(torch.zeros(1, 1, TAIL * FS))[0]
    mutant = torch.cat([old, sep], 1)[:, n_user:]
    g = 2
    mimi_g = ml.CheckpointInfo.from_hf_repo("kyutai/moshiko-pytorch-bf16").get_mimi(device="cpu")
    mimi_g.set_num_codebooks(8)
    mimi_g.streaming_forever(g)
    state = SimpleNamespace(mimi=mimi_g, frame_size=FS)
    gen = RolloutGenerator(SimpleNamespace(device="cpu", state=state), None, num_samples=g, capture_s=TAIL_S)
    fresh = gen._silence_tail_codes(state).cpu()

a_new, a_fresh, a_mut = agree(tail), agree(fresh), agree(mutant)
assert a_new >= 0.9, a_new
assert a_fresh < 0.6 and a_mut < 0.6, (a_fresh, a_mut)
print(f"[1] stored tail vs PCM path: {a_new:.1%} of codebook-0 frames equal; fresh-state tail {a_fresh:.1%}")
print(f"[5] CAN FAIL: the separately encoded tail (the mutant) agrees on {a_mut:.1%} < 60%")

assert old.shape[1] == n_user, (old.shape, n_user)
head_eq = float((stored[:, : n_user - 1] == old[:, : n_user - 1]).float().mean())
assert head_eq >= 0.999, head_eq
print(
    f"[2] span part: {n_user} frames as the old offline encode, {head_eq:.2%} of the tokens equal (the partial last frame aside)"
)

# [3] CodesSegmentSource
with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    (root / "codes" / "pause").mkdir(parents=True)
    np.save(root / "codes/pause/a.npy", stored.numpy().astype(np.int16))
    np.save(root / "codes/pause/b.npy", old.numpy().astype(np.int16))
    rows = [
        {"axis": "pause", "codes": "codes/pause/a.npy", "frame_rate": 12.5, "response_origin_s": 1.0, "focal_start_s": 0.0, "tail_frames": TAIL},
        {"axis": "pause", "codes": "codes/pause/b.npy", "frame_rate": 12.5, "response_origin_s": 1.0, "focal_start_s": 0.0},
    ]  # fmt: skip
    (root / "index.jsonl").write_text("\n".join(json.dumps(x) for x in rows))
    src = CodesSegmentSource(str(root), seed=0)
    segs = {}
    for _ in range(40):
        s = src.sample("pause", 0.0)
        segs[s.tail_codes is not None] = s
assert set(segs) == {True, False}, "both index rows should be drawn"
with_tail, without = segs[True], segs[False]
assert with_tail.user_codes.shape[1] == n_user and with_tail.tail_codes.shape[1] == TAIL
assert np.array_equal(with_tail.tail_codes, tail.numpy()) and np.array_equal(
    with_tail.user_codes, stored[:, :n_user].numpy()
)
assert without.user_codes.shape[1] == n_user and without.tail_codes is None
print(
    "[3] CodesSegmentSource: tail_frames splits the array into user_codes + tail_codes; none stored = tail_codes None"
)

# [4] generator
got = gen._segment_tail_codes(with_tail, state).cpu()
assert torch.equal(got, tail[:, :TAIL]) and not torch.equal(got, fresh), "generator did not use the stored tail"
assert torch.equal(gen._segment_tail_codes(without, state).cpu(), fresh), (
    "no stored tail must give the fresh-state tail"
)
short = RolloutGenerator(SimpleNamespace(device="cpu", state=state), None, num_samples=g, capture_s=TAIL_S + 4)
try:
    short._segment_tail_codes(with_tail, state)
    raise AssertionError("a stored tail shorter than capture_s must raise")
except RuntimeError as e:
    assert "silence_tail_s" in str(e), e
half = RolloutGenerator(SimpleNamespace(device="cpu", state=state), None, num_samples=g, capture_s=TAIL_S / 2)
assert torch.equal(half._segment_tail_codes(with_tail, state).cpu(), tail[:, : TAIL // 2])
print("[4] generator: stored tail used (truncated to capture_s), fresh tail without one, raises when too short")
real = RolloutGenerator._segment_tail_codes
RolloutGenerator._segment_tail_codes = lambda self, seg, st: self._silence_tail_codes(st)  # mutant: ignores tail_codes
try:
    mut_got = gen._segment_tail_codes(with_tail, state).cpu()
finally:
    RolloutGenerator._segment_tail_codes = real
assert not torch.equal(mut_got, tail[:, :TAIL]), "mutant passed the [4] check"
print("[5] CAN FAIL: a generator that ignores tail_codes returns the fresh tail, so [4]'s first assert fails")

# [6] hash
from i6_experiments.users.dorian_koch.speech_llm import seamless_jobs as sj  # noqa: E402

assert sj.SeamlessSegmentEncodeJob.__sis_hash_exclude__["silence_tail_s"] == 0.0
import inspect  # noqa: E402

assert inspect.signature(sj.SeamlessSegmentEncodeJob.__init__).parameters["silence_tail_s"].default == 0.0
base = dict(venv_python_path="/x/python", audio_dir="/x/audio", hf_repo="r", per_axis_cap=2000, both_directions=True)
h = sj.SeamlessSegmentEncodeJob.hash
assert h(base) == h({**base, "silence_tail_s": 0.0}) and h(base) != h({**base, "silence_tail_s": 12.0})
print("[6] SeamlessSegmentEncodeJob: silence_tail_s=0 keeps the hash, 12.0 is a new job")
print("OK")

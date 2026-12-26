"""Guard: a codes-path segment's silence tail is encoded WITH its user span (``--silence_tail_s``).

WHY. ``RolloutGenerator._silence_tail_codes`` encodes the reply window's silence from a FRESH Mimi state, while the PCM
path encodes user audio + zeros as one stream, so its first silence frames still carry the speech's encoder state:
only a fraction of codebook-0 frames agree. ``seamless_encode_main.encode_span_with_tail`` stores the one-stream tail
with the span; ``CodesSegmentSource`` hands it over as ``Segment.tail_codes``; ``RolloutGenerator.generate`` uses it.
Real Mimi, real speech (JRE rows), CPU, ~1 min. The reference is the REAL PCM path: ``generate()`` on a ``user_pcm``
segment with a recording stub for ``lm_gen`` (the frames it feeds the LM are the reference codes).
  [1] generate() on stored-tail codes feeds the same number of frames as on the PCM segment (7.3 s clip, 12 s capture:
      241 whole frames) and its tail agrees with the PCM path's on >= 90% of codebook-0; the fresh-state tail < 60%.
  [2] the span part is the old offline encode (codes equal up to the partial last frame).
  [3] CodesSegmentSource splits the stored array into user_codes / tail_codes; no tail_frames key = tail_codes None.
  [4] _segment_tail_codes: stored tail truncated to capture_s, fresh fallback, raises when too short.
  [5] CAN FAIL: tail encoded separately; user span padded to a whole frame first (242 frames); a generate() whose
      tail comes from _silence_tail_codes(state) (bypassing the stored tail).
  [6] SeamlessSegmentEncodeJob: silence_tail_s=0 keeps the hash, > 0 is a new job; two seamless_codes_data_dir calls
      (legacy / stored tail) register two distinct output aliases; negative silence_tail_s is refused.
  [6b] graph-time validation (job and seamless_codes_data_dir): values that would round to (almost) no samples
      (1e-5, 0.04 < one Mimi frame), inf, nan raise ValueError (the old code gave 1e-5 a new hash + alias for the
      legacy output); 12, 12.0, np.float64(12) are ONE job hash, with np.int64(12) ONE alias (the old code made
      ``np.float64(12.0)`` part of the alias).
  [7] seamless_encode_main.main(): negative, sub-frame, inf, nan --silence_tail_s raise RuntimeError; a run where
      every interaction fails raises instead of writing an empty index.jsonl (the mutant without the check writes one).

    CUDA_HOME=/usr PYTHONPATH=recipe .venv/bin/python <this file>   (setup root, CPU)
"""

import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
# the real package, not recipe/sisyphus as a namespace
sys.path.insert(0, os.path.join(os.getcwd(), "recipe", "sisyphus"))

import numpy as np
import torch
from datasets import load_from_disk

from moshi.models import loaders as ml
from speech_llm.full_duplex.moshi_family.rl.legacy.data import seamless_encode_main
from speech_llm.full_duplex.moshi_family.rl.rollouts.generator import RolloutGenerator
from speech_llm.full_duplex.moshi_family.rl.rollout import Segment
from speech_llm.full_duplex.moshi_family.rl.legacy.data.seamless_encode_main import encode_span_with_tail
from speech_llm.full_duplex.moshi_family.rl.data.segments import CodesSegmentSource

FS = 1920
TAIL_S = 12.0
TAIL = round(TAIL_S * 12.5)
G = 2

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
REM = user.size % FS  # span samples beyond the last whole frame
n_full = user.size // FS  # whole frames of the span
n_total = (user.size + round(TAIL_S * 24000)) // FS  # what the PCM path feeds (it drops the partial frame)
assert n_total == n_full + TAIL == 241, (n_total, n_full)

mimi_g = ml.CheckpointInfo.from_hf_repo("kyutai/moshiko-pytorch-bf16").get_mimi(device="cpu")
mimi_g.set_num_codebooks(8)
mimi_g.streaming_forever(G)  # as InferenceState


class RecordingLm:
    """lm_gen stub: records every frame generate() feeds, returns no tokens (generate then fails on an empty stack)."""

    lm_model = SimpleNamespace(dep_q=8)

    def __init__(self):
        self.fed = []

    def reset_streaming(self):
        pass

    def step(self, codes_in):
        self.fed.append(codes_in[0, :, 0].clone())


state = SimpleNamespace(mimi=mimi_g, frame_size=FS, lm_gen=RecordingLm())
model = SimpleNamespace(device="cpu", state=state, sample_rate=24000)
gen = RolloutGenerator(model, None, num_samples=G, capture_s=TAIL_S)


def fed_frames(segment, generator=gen) -> torch.Tensor:
    """The codes ``generate`` feeds the LM, [ncb, T] (the first frame is stepped twice: delay warmup)."""
    state.lm_gen.fed = []
    with contextlib.suppress(RuntimeError, ValueError, IndexError):  # torch.stack of the empty token list
        generator.generate(segment)
    return torch.stack(state.lm_gen.fed[1:], dim=1)


def seg_codes(codes, tail=None, remainder=0):
    return Segment(
        segment_id="s",
        axis="pause",
        user_codes=codes.numpy(),
        tail_codes=None if tail is None else tail.numpy(),
        span_remainder=remainder,
    )


with torch.no_grad():
    pcm_fed = fed_frames(Segment(segment_id="p", axis="pause", user_pcm=user, sample_rate=24000))
    stored = torch.from_numpy(encode_span_with_tail(mimi, user, TAIL * FS).astype(np.int64))
    old = mimi.encode(torch.from_numpy(user)[None, None])[0]  # what tail_frames=0 stores today (partial frame padded)
    assert stored.shape[1] == n_full + TAIL, stored.shape
    stored_fed = fed_frames(seg_codes(stored[:, :n_full], stored[:, n_full:], REM))
    fresh_fed = fed_frames(seg_codes(old))  # legacy: no stored tail -> fresh-state tail

    def tail_agree(fed):
        return float((fed[0, -TAIL:] == pcm_fed[0, -TAIL:]).float().mean())

    assert pcm_fed.shape[1] == n_total, pcm_fed.shape
    assert stored_fed.shape[1] == n_total, (stored_fed.shape, n_total)
    a_new, a_fresh = tail_agree(stored_fed), tail_agree(fresh_fed)
    assert a_new >= 0.9, a_new
    assert a_fresh < 0.6, a_fresh
    print(
        f"[1] generate(): stored tail feeds {stored_fed.shape[1]} frames as the PCM path; tail {a_new:.1%} of cb0 "
        f"equal, fresh-state {a_fresh:.1%}"
    )

    head_eq = float((stored[:, : n_full - 1] == old[:, : n_full - 1]).float().mean())
    assert head_eq >= 0.999, head_eq
    print(f"[2] span part: {head_eq:.2%} of the tokens equal the old offline encode")

    # [5] mutants
    sep = mimi.encode(torch.zeros(1, 1, TAIL * FS))[0]  # tail encoded separately, from a fresh state
    sep_fed = fed_frames(seg_codes(old[:, :n_full], sep))
    a_sep = tail_agree(sep_fed)
    assert a_sep < 0.6, a_sep
    wav = np.zeros(-(-user.size // FS) * FS + TAIL * FS, np.float32)  # span padded to a whole frame first
    wav[: user.size] = user
    padded = mimi.encode(torch.from_numpy(wav)[None, None])[0]
    assert padded.shape[1] == n_total + 1, padded.shape
    real = RolloutGenerator._segment_tail_codes
    RolloutGenerator._segment_tail_codes = lambda self, seg, st: self._silence_tail_codes(st)  # ignores tail_codes
    try:
        bypass_fed = fed_frames(seg_codes(stored[:, :n_full], stored[:, n_full:], REM))
    finally:
        RolloutGenerator._segment_tail_codes = real
    a_bypass = tail_agree(bypass_fed)
    assert a_bypass < 0.6, a_bypass
    print(
        f"[5] CAN FAIL: separate tail encode {a_sep:.1%}; pad-then-append makes {padded.shape[1]} frames, not "
        f"{n_total}; "
        f"generate() bypassing the stored tail {a_bypass:.1%} (all fail [1])"
    )

# [1b] a capture window that is not a whole number of frames: the PCM path concatenates span and silence before
# splitting, so the frame count depends on the span's remainder; compare real generate() on both paths
CAP = 12.07
gen_cap = RolloutGenerator(model, None, num_samples=G, capture_s=CAP)
with torch.no_grad():
    pcm_cap = fed_frames(Segment(segment_id="p", axis="pause", user_pcm=user, sample_rate=24000), gen_cap)
    stored_cap = torch.from_numpy(encode_span_with_tail(mimi, user, round(CAP * 24000)).astype(np.int64))
    seg_cap = seg_codes(stored_cap[:, :n_full], stored_cap[:, n_full:], REM)
    cap_fed = fed_frames(seg_cap, gen_cap)
    assert pcm_cap.shape[1] == (user.size + round(CAP * 24000)) // FS == 242
    assert stored_cap.shape[1] - n_full == 151 and cap_fed.shape[1] == pcm_cap.shape[1], (cap_fed.shape, pcm_cap.shape)
    a_cap = float((cap_fed[0, n_full:] == pcm_cap[0, n_full:]).float().mean())
    assert a_cap >= 0.9, a_cap
    # mutant: the capture rounded separately from the span (151 stored frames, 150 taken -> 241 fed)
    real = RolloutGenerator._segment_tail_codes
    RolloutGenerator._segment_tail_codes = lambda self, seg, st: torch.from_numpy(
        seg.tail_codes[:, : round(CAP * 24000) // FS]
    ).long()
    try:
        mut_cap = fed_frames(seg_cap, gen_cap)
    finally:
        RolloutGenerator._segment_tail_codes = real
    assert mut_cap.shape[1] == 241 != pcm_cap.shape[1]
# a capture window longer than the stored tail still raises
for cap_s in (CAP + 0.1, 13.0):
    try:
        RolloutGenerator(model, None, num_samples=G, capture_s=cap_s)._segment_tail_codes(seg_cap, state)
        raise AssertionError(f"capture_s={cap_s} longer than the stored tail did not raise")
    except RuntimeError:
        pass
print(
    f"[1b] capture_s={CAP}: generate() feeds {cap_fed.shape[1]} frames on the stored-tail path and {pcm_cap.shape[1]} "
    f"on the PCM path; the separately rounded window feeds {mut_cap.shape[1]}; a longer capture raises"
)

# [1c] a stored tail with ZERO whole frames: span frame-aligned, 960 tail samples, capture_s=0.04. The jobs refuse a
# silence_tail_s below one frame ([6b]), so they never write one; the reader still handles it. The index key marks the
# stored-tail format (value 0 is not "legacy"); both paths feed all 91 span frames.
user0 = user[: n_full * FS]
gen_tiny = RolloutGenerator(model, None, num_samples=G, capture_s=0.04)
with torch.no_grad():
    pcm_tiny = fed_frames(Segment(segment_id="p", axis="pause", user_pcm=user0, sample_rate=24000), gen_tiny)
    stored_tiny = torch.from_numpy(encode_span_with_tail(mimi, user0, round(0.04 * 24000)).astype(np.int64))
    assert stored_tiny.shape[1] == n_full == 91 and pcm_tiny.shape[1] == 91, (stored_tiny.shape, pcm_tiny.shape)
    with tempfile.TemporaryDirectory() as d0:
        root0 = Path(d0)
        (root0 / "codes" / "pause").mkdir(parents=True)
        np.save(root0 / "codes/pause/a.npy", stored_tiny.numpy().astype(np.int16))
        row = {
            "axis": "pause",
            "codes": "codes/pause/a.npy",
            "frame_rate": 12.5,
            "response_origin_s": 1.0,
            "focal_start_s": 0.0,
        }
        (root0 / "index.jsonl").write_text(json.dumps({**row, "tail_frames": 0, "span_remainder": 0}))
        seg_tiny = CodesSegmentSource(str(root0), seed=0).sample("pause", 0.0)
        (root0 / "index.jsonl").write_text(json.dumps(row))  # legacy row: no tail keys
        seg_legacy_row = CodesSegmentSource(str(root0), seed=0).sample("pause", 0.0)
    assert seg_tiny.tail_codes is not None and seg_tiny.tail_codes.shape[1] == 0, "zero-frame tail read as legacy"
    assert seg_legacy_row.tail_codes is None
    tiny_fed = fed_frames(seg_tiny, gen_tiny)
    assert tiny_fed.shape[1] == pcm_tiny.shape[1] == 91, tiny_fed.shape
    # mutant: the zero-frame tail treated as legacy -> the fresh-tail fallback has no frames to concatenate
    try:
        gen_tiny._segment_tail_codes(seg_legacy_row, state)
        raise AssertionError("the legacy fallback should fail for a sub-frame capture window")
    except ValueError:  # torch.cat of an empty list
        pass
print(
    "[1c] zero-frame stored tail (frame-aligned span, silence_tail_s=capture_s=0.04): both paths feed 91 frames; "
    "read as legacy it fails"
)

# [3] CodesSegmentSource
with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    (root / "codes" / "pause").mkdir(parents=True)
    np.save(root / "codes/pause/a.npy", stored.numpy().astype(np.int16))
    np.save(root / "codes/pause/b.npy", old.numpy().astype(np.int16))
    rows = [
        {
            "axis": "pause",
            "codes": "codes/pause/a.npy",
            "frame_rate": 12.5,
            "response_origin_s": 1.0,
            "focal_start_s": 0.0,
            "tail_frames": TAIL,
            "span_remainder": REM,
        },
        {
            "axis": "pause",
            "codes": "codes/pause/b.npy",
            "frame_rate": 12.5,
            "response_origin_s": 1.0,
            "focal_start_s": 0.0,
        },
    ]
    (root / "index.jsonl").write_text("\n".join(json.dumps(x) for x in rows))
    src = CodesSegmentSource(str(root), seed=0)
    segs = {}
    for _ in range(40):
        s = src.sample("pause", 0.0)
        segs[s.tail_codes is not None] = s
assert set(segs) == {True, False}, "both index rows should be drawn"
with_tail, without = segs[True], segs[False]
assert with_tail.user_codes.shape[1] == n_full and with_tail.tail_codes.shape[1] == TAIL
assert np.array_equal(with_tail.tail_codes, stored[:, n_full:].numpy())
assert np.array_equal(with_tail.user_codes, stored[:, :n_full].numpy())
assert without.tail_codes is None and with_tail.span_remainder == REM
print(
    "[3] CodesSegmentSource: tail_frames splits the array into user_codes + tail_codes; none stored = tail_codes None"
)

# [4] _segment_tail_codes
fresh = gen._silence_tail_codes(state).cpu()
got = gen._segment_tail_codes(with_tail, state).cpu()
assert torch.equal(got, stored[:, n_full:]) and not torch.equal(got, fresh), "generator did not use the stored tail"
assert torch.equal(gen._segment_tail_codes(without, state).cpu(), fresh), (
    "no stored tail must give the fresh-state tail"
)
short = RolloutGenerator(model, None, num_samples=G, capture_s=TAIL_S + 4)
try:
    short._segment_tail_codes(with_tail, state)
    raise AssertionError("a stored tail shorter than capture_s must raise")
except RuntimeError as e:
    assert "silence_tail_s" in str(e), e
half = RolloutGenerator(model, None, num_samples=G, capture_s=TAIL_S / 2)
assert torch.equal(half._segment_tail_codes(with_tail, state).cpu(), stored[:, n_full : n_full + TAIL // 2])
print(
    "[4] _segment_tail_codes: stored tail used (truncated to capture_s), fresh tail without one, raises when too short"
)

# [6] hash, aliases
import inspect  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import seamless_jobs as sj  # noqa: E402

assert inspect.signature(sj.SeamlessSegmentEncodeJob.__init__).parameters["silence_tail_s"].default == 0.0
base = {
    "venv_python_path": "/x/python",
    "audio_dir": "/x/audio",
    "hf_repo": "r",
    "per_axis_cap": 2000,
    "both_directions": True,
}
h = sj.SeamlessSegmentEncodeJob.hash
assert h(base) == h({**base, "silence_tail_s": 0.0}) and h(base) != h({**base, "silence_tail_s": 12.0})
orig_register = sj.tk.register_output


def codes_aliases(silence_tail_s):
    got = []
    sj.tk.register_output = lambda alias, path, *a, **k: got.append(alias)
    try:
        kw = {"silence_tail_s": silence_tail_s} if silence_tail_s else {}
        sj.seamless_codes_data_dir(venv_python_path=sj.tk.Path("/x/python"), **kw)
    finally:
        sj.tk.register_output = orig_register
    (alias,) = [a for a in got if "/codes" in a]
    return alias


a_legacy = codes_aliases(0.0)
assert a_legacy == "seamless/improvised_dev/codes", a_legacy  # the legacy alias is unchanged
# every stored-tail duration is its own alias, also 12.07997 vs 12.08 (same under :g, 150 vs 151 stored frames)
stored_aliases = {s_: codes_aliases(s_) for s_ in (12.0, 16.0, 12.07997, 12.08)}
assert len({a_legacy, *stored_aliases.values()}) == 5, stored_aliases
a_new = [stored_aliases[12.0]]
# a job unpickled from before the arg has no silence_tail_s: run() must still build its command
cmds = []
real_run_worker, real_fd = sj.run_worker_script, sj.full_duplex_dir
sj.run_worker_script = lambda py, script, args, **k: cmds.append(list(args))
sj.full_duplex_dir = lambda: "/x/lib"
try:
    for tail_s, expect in ((0.0, False), (12.0, True)):
        job = sj.SeamlessSegmentEncodeJob(
            venv_python_path=sj.tk.Path("/x/python"), audio_dir=sj.tk.Path("/x/audio"), silence_tail_s=tail_s
        )
        job.run()
        assert ("--silence_tail_s" in cmds[-1]) == expect, cmds[-1]
    del job.__dict__["silence_tail_s"]  # as an old job.save
    job.run()
    assert "--silence_tail_s" not in cmds[-1], cmds[-1]
finally:
    sj.run_worker_script, sj.full_duplex_dir = real_run_worker, real_fd
try:
    sj.SeamlessSegmentEncodeJob(venv_python_path="/x", audio_dir=None, silence_tail_s=-1.0)
    raise AssertionError("negative silence_tail_s accepted by the job")
except ValueError:
    pass
# [6b] graph-time validation and normalisation
for bad in (1e-5, 0.04, -1.0, float("inf"), float("nan")):
    for build in (
        lambda v: sj.SeamlessSegmentEncodeJob(venv_python_path="/x", audio_dir=None, silence_tail_s=v),
        lambda v: sj.seamless_codes_data_dir(venv_python_path=sj.tk.Path("/x/python"), silence_tail_s=v),
    ):
        try:
            build(bad)
            raise AssertionError(f"silence_tail_s={bad} accepted at graph time")
        except ValueError:
            pass
ids = {
    sj.SeamlessSegmentEncodeJob(venv_python_path="/x", audio_dir=None, silence_tail_s=v)._sis_id()
    for v in (12, 12.0, np.float64(12.0))  # np.int64 fails in sisyphus' own path extraction: helper only
}
assert len(ids) == 1, ids
twelve = {codes_aliases(v) for v in (12, 12.0, np.float64(12.0), np.int64(12))}
assert twelve == {"seamless/improvised_dev/codes_one_stream_tail_12.0s"}, twelve
legacy_ids = {
    sj.SeamlessSegmentEncodeJob(venv_python_path="/x", audio_dir=None, **kw)._sis_id()
    for kw in ({}, {"silence_tail_s": 0}, {"silence_tail_s": 0.0}, {"silence_tail_s": np.float64(0)})
}
assert len(legacy_ids) == 1, legacy_ids
assert sj.normalize_silence_tail_s(sj.MIMI_FRAME_S) == 0.08
print(
    "[6b] 1e-5 / 0.04 / -1 / inf / nan refused by job and helper; 12, 12.0, np.float64 -> one hash; with np.int64 one "
    f"alias {twelve.pop()!r}"
)
print(
    f"[6] job hash unchanged at silence_tail_s=0; aliases {a_legacy!r} vs {a_new[0]!r} (4 distinct stored-tail "
    "aliases); old-pickle run() ok; negative refused"
)

# [7] main()
SRC = Path(seamless_encode_main.__file__).read_text()


def run_main(main_fn, *argv):
    old_argv = sys.argv
    sys.argv = ["seamless_encode_main", *argv]
    try:
        main_fn()
    finally:
        sys.argv = old_argv


def fresh_dirs(d, name):
    audio, out = Path(d) / name / "audio", Path(d) / name / "out"
    audio.mkdir(parents=True)
    out.mkdir()
    (audio / "manifest.jsonl").write_text(json.dumps({"key": "k", "files": ["a", "b"]}) + "\n")  # no transcripts: fails
    return ["--audio_dir", str(audio), "--out_dir", str(out), "--both_directions"], out


with tempfile.TemporaryDirectory() as d:
    args, out = fresh_dirs(d, "neg")
    for bad in ("-1", "1e-5", "0.04", "inf", "nan"):
        try:
            run_main(seamless_encode_main.main, *args, "--silence_tail_s", bad)
            raise AssertionError(f"--silence_tail_s {bad} accepted")
        except RuntimeError as e:
            assert "silence_tail_s" in str(e), e
    # default path: every interaction failed, and main() still finishes with an empty index (as before the opt-in)
    args, out = fresh_dirs(d, "default")
    run_main(seamless_encode_main.main, *args)
    assert (out / "index.jsonl").read_text() == ""
    # opt-in path: raises, no empty index
    args, out = fresh_dirs(d, "optin")
    try:
        run_main(seamless_encode_main.main, *args, "--silence_tail_s", "12")
        raise AssertionError("opt-in: every interaction failed but main() succeeded")
    except RuntimeError as e:
        assert "no segment encoded" in str(e), e
    assert not (out / "index.jsonl").exists(), "an empty index.jsonl was written"
    # mutant: without the check the opt-in run ends successfully with an empty index
    args, out = fresh_dirs(d, "mutant")
    ns = {"__name__": "mutant"}
    exec(compile(SRC.replace("    if not index and tail_samples:", "    if False:"), "mutant", "exec"), ns)
    run_main(ns["main"], *args, "--silence_tail_s", "12")
    assert (out / "index.jsonl").exists() and (out / "index.jsonl").read_text() == ""
print(
    "[7] main(): negative / sub-frame / inf / nan --silence_tail_s raise; "
    "all-failed: the default path still writes its empty index, the opt-in raises; "
    "CAN FAIL: the mutant without the check writes one"
)
print("OK")

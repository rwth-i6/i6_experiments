"""Guard: dialogues split at REAL silence (``PodcastDialogueSlice(true_gap=)``), not at DuplexChat's start-order gap.

WHY. DuplexChat's ``split_into_dialogues`` tests ``seg["start"] - current[-1]["end"]`` (the previous segment in START
order). pyannote segments overlap, so a short segment ending early hides a long one still running: on 4 JRE shards
59.8% of rows started while someone was talking and 1.1% after >= 5 s of silence. ``podcast_slice_main.true_gap_groups``
uses the latest end of any earlier segment; their extractor stays unchanged (called per group, own split off).
Checked:
  1. Overlap fixture (A 0-60 spanning B's 1-3 / 10-40 / 41-60): their extractor splits after B 1-3 (start-order gap 7 s,
     real gap < 0) and loses the dialogue; ``extract_dialogues(true_gap=True)`` keeps one (0, 60); a real 15 s silence
     still splits in both; a gap of exactly ``gap_seconds`` splits; ``true_gap=False`` is their call unchanged.
  2. THE REAL SLICER on a one-episode part: without ``--true_gap`` 1 row (the late dialogue), with it 2 rows, and
     summary.json records ``filters.true_gap``.
  3. Wiring: the Job knob (default True, hash-excluded only at False, forwarded as ``--true_gap``); a pinned legacy
     slicing keeps its id, a new one does not; the true_gap pin lists the clamp pin's jobs.
  4. Shown able to fail: ``--mutant start_order`` makes the grouping use the previous segment's end (the DuplexChat
     bug) and [1] must fail; ``--mutant always_key`` writes ``filters.true_gap`` into summary.json even when off
     (a legacy rerun's output would differ) and [2] must fail.

Setup root, setup .venv, CPU, ~20 s:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/data_rows/check_true_gap_split.py
    [--mutant start_order|always_key]
"""

import glob
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
sys.path.insert(0, os.path.join(os.getcwd(), "recipe", "speech_llm", "full_duplex"))
os.environ.setdefault("CUDA_HOME", "/usr")

import numpy as np
from datasets import Dataset, Sequence, load_from_disk
from sisyphus import tk

from i6_experiments.users.dorian_koch.speech_llm import podcast_ingest as pi
from i6_experiments.users.dorian_koch.speech_llm.hashing.legacy_pins import LEGACY_PINS, pinned_or_default
from moshi_family.ingest import podcast_slice_main as psm
from moshi_family.ingest.podcast_mimi_encode import part_features

(DUPLEXCHAT,) = sorted(glob.glob("work/i6_core/tools/git/CloneGitRepositoryJob.*/output/DuplexChat/src"))[:1]
sys.path.insert(0, DUPLEXCHAT)
from duplexchat_pipe.dialogue import extract_valid_dialogues  # noqa: E402

MUTANT = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv else None
assert MUTANT in (None, "start_order", "always_key"), MUTANT

if MUTANT == "start_order":  # the DuplexChat bug: gap to the previous segment in start order

    def _start_order_groups(segments, gap_seconds):
        groups = [[segments[0]]]
        for s in segments[1:]:
            if s["start"] - groups[-1][-1]["end"] >= gap_seconds:
                groups.append([])
            groups[-1].append(s)
        return groups

    psm.true_gap_groups = _start_order_groups


def seg(spk, a, b):
    return {"speaker": spk, "start": float(a), "end": float(b)}


# A talks 0-60 while B interjects 1-3, then speaks 10-40 and 41-60; real silence 60-75; a second dialogue 75-100.
OVERLAP = [
    seg("A", 0, 60),
    seg("B", 1, 3),
    seg("B", 10, 40),
    seg("B", 41, 60),
    seg("A", 75, 100),
    seg("B", 76, 99),
]


def spans(dlgs):
    return [(round(d.start, 2), round(d.end, 2)) for d in dlgs]


old = spans(extract_valid_dialogues(OVERLAP, gap_seconds=5.0))
assert old == [(75.0, 99.0)], f"fixture: their extractor must lose the overlapped dialogue, got {old}"
assert spans(psm.extract_dialogues(extract_valid_dialogues, OVERLAP, False, gap_seconds=5.0)) == old
new = spans(psm.extract_dialogues(extract_valid_dialogues, OVERLAP, True, gap_seconds=5.0))
assert new == [(0.0, 60.0), (75.0, 99.0)], f"true gap: the overlap must not split, the 15 s silence must: {new}"
edge = [seg("A", 0, 10), seg("B", 5, 10), seg("A", 15, 30), seg("B", 16, 30)]
assert [len(g) for g in psm.true_gap_groups(edge, 5.0)] == [2, 2], "a gap of exactly gap_seconds must split"
assert [len(g) for g in psm.true_gap_groups(edge, 5.01)] == [4]
assert psm.true_gap_groups([], 5.0) == []
print(f"[1] overlap fixture: DuplexChat {old}, true gap {new}; exact-gap splits; true_gap=False is their call")

# ---- 2. the real slicer -----------------------------------------------------------------------
FR, K, DUR = 12.5, 8, 120.0
F = int(DUR * FR)


def words_in(sps):
    out = []
    for a, b in sps:
        t = a + 0.1
        while t + 0.3 <= b:
            out.append({"text": "w", "start": round(t, 3), "end": round(t + 0.3, 3)})
            t += 0.5
    return out


asr = {
    "backend": "test",
    "model": "test",
    "channels": [
        {
            "channel": c,
            "speaker": spk,
            "words": words_in([(s["start"], s["end"]) for s in OVERLAP if s["speaker"] == spk]),
        }
        for c, spk in enumerate("AB")
    ],
}
_defaults = {"string": "", "binary": b"", "float32": 0.0, "int32": 0, "int64": 0, "int16": 0}
feats = part_features("episode")
ep = {n: ([] if isinstance(t, Sequence) else _defaults[t.dtype]) for n, t in feats.items()}
codes = np.random.default_rng(0).integers(0, 2048, (2, K, F)).astype(np.int16)
ep.update(
    item_id="ep", episode_id="ep", source="rss", feed="feed", span_start_sec=0.0, duration_sec=DUR, n_codebooks=K,
    n_frames=F, frame_rate=FR, sample_rate=24000, asr_json=json.dumps(asr), codes_a=codes[0].reshape(-1),
    codes_b=codes[1].reshape(-1), diar_turns_json=json.dumps(OVERLAP),
)  # fmt: skip
tmp = tempfile.mkdtemp(prefix="check_true_gap_")
ep_dir = os.path.join(tmp, "episodes")
Dataset.from_dict({n: [v] for n, v in ep.items()}, features=feats).save_to_disk(
    os.path.join(ep_dir, "parts", "part_00000")
)


SLICER = os.path.abspath("recipe/speech_llm/full_duplex/moshi_family/ingest/podcast_slice_main.py")
if MUTANT == "always_key":  # a slicer that writes filters.true_gap even when off (a legacy rerun's summary differs)
    _src = Path(SLICER).read_text()
    _key = '**({"true_gap": True} if args.true_gap else {})'
    assert _key in _src
    SLICER = os.path.join(tmp, "slicer_always_key.py")
    Path(SLICER).write_text(_src.replace(_key, '"true_gap": bool(args.true_gap)'))


def run_slicer(tag, *extra):
    out = os.path.join(tmp, tag)
    os.makedirs(out)
    subprocess.run(
        [sys.executable, SLICER,
         "--in_dir", ep_dir, "--out_dir", out, "--repo_src", os.path.abspath(DUPLEXCHAT),
         "--min_dialogues_per_episode", "0", *extra],
        check=True, cwd=out, stdout=subprocess.DEVNULL,
        env={**os.environ, "PYTHONPATH": os.path.abspath("recipe/speech_llm/full_duplex")},
    )  # fmt: skip
    rows = [r for p in sorted(glob.glob(os.path.join(out, "parts", "part_*"))) for r in load_from_disk(p)]
    return rows, json.load(open(os.path.join(out, "summary.json")))


rows_off, sum_off = run_slicer("off")
rows_on, sum_on = run_slicer("on", "--true_gap")
assert len(rows_off) == 1 and len(rows_on) == 2, (len(rows_off), len(rows_on))
assert "true_gap" not in sum_off["filters"] and sum_on["filters"]["true_gap"] is True
# a legacy rerun (hash unchanged) writes the summary keys it always wrote: only the new key differs
assert set(sum_on["filters"]) - set(sum_off["filters"]) == {"true_gap"} and set(sum_off) == set(sum_on)
print("[2] real slicer: without --true_gap 1 row (the overlapped dialogue lost), with it 2 rows; summary records it")

# ---- 3. wiring ------------------------------------------------------------------------------
p = tk.Path("/dev/null/_true_gap_probe")
sk = {"mimi_venv_python": p, "repo_dir": p, "in_dir": p}
assert pi.PodcastDialogueSlice(**sk).true_gap is True
assert pi.PodcastDialogueSlice(**sk, true_gap=False)._sis_id() != pi.PodcastDialogueSlice(**sk)._sis_id()
assert "true_gap" in pi.PodcastDialogueSlice.__sis_hash_exclude__
assert pi.PodcastDialogueSlice.__sis_hash_exclude__["true_gap"] is False
import inspect  # noqa: E402

assert '"--true_gap"' in inspect.getsource(pi.PodcastDialogueSlice.run), "the knob is not forwarded"
tg, cl = (
    LEGACY_PINS[("PodcastDialogueSlice", "true_gap", False)],
    LEGACY_PINS[("PodcastDialogueSlice", "clamp_row_start", False)],
)
assert tg[1] == cl[1] and len(tg[1]) > 0
new = pinned_or_default(pi.PodcastDialogueSlice, "clamp_row_start", False, legacy_only={"true_gap": False}, **sk)
assert new.clamp_row_start is True and new.true_gap is True  # not pinned: the default job, built once more only here
print("[3] wiring: default True, hash-excluded at False, forwarded; true_gap pin = the clamp pin's jobs")
print("check_true_gap_split: OK")

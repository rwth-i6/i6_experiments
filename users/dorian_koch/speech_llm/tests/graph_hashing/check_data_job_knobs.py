"""Guard: data-job knobs that are hashed but did not reach the worker (2026-10-29 audit) stay harmless.

  [1] ``HfToDialogue.seed_offset`` is hashed but unused unless ``seed_offset_effective``: that flag is not hashed at
      its default (every existing corpus keeps its id), moves the hash when set, and ``run`` then passes the offset to
      the generator (source check on the ``map`` call);
  [2] (removed with ``PodcastMimiIngest``, 2026-12-03);
  [3] ``SeamlessSegmentEncodeJob`` refuses a ``sample_rate`` its encoder never receives.
  [5] ``podcast_sliced_codes`` refuses ``clamp_row_start`` without ``true_gap`` (or the reverse) when the slicing with
      the missing knob False is a pinned job (the default would re-hash it).
Can fail: [5] without the refusal, [1] with the flag always hashed or never forwarded, [3] without the assert.

Run from the setup root: ``CUDA_HOME=/usr .venv/bin/python
recipe/i6_experiments/users/dorian_koch/speech_llm/tests/graph_hashing/check_data_job_knobs.py``
"""

import inspect
import os
import sys

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")

from sisyphus import tk

from i6_experiments.users.dorian_koch.speech_llm.hf_to_dialogue import HfToDialogue
from i6_experiments.users.dorian_koch.speech_llm.seamless_jobs import SeamlessSegmentEncodeJob

p = tk.Path("/dev/null/knob_guard", hash_overwrite="knob_guard")
kw = {"dataset_split_path": p, "llm_name": "m", "shard": 1, "num_shards": 4, "seed_offset": 1}
a, b, c = (
    HfToDialogue(**kw),
    HfToDialogue(**kw, seed_offset_effective=False),
    HfToDialogue(**kw, seed_offset_effective=True),
)
assert a._sis_id() == b._sis_id(), "seed_offset_effective=False moved the hash"
assert a._sis_id() != c._sis_id(), "seed_offset_effective=True kept the hash"
src = inspect.getsource(HfToDialogue.run)
assert 'fn_kwargs = {"seed_offset": self.seed_offset} if self.seed_offset_effective else None' in src, src[:200]
assert "dataset.map(gen_fn, num_proc=32, fn_kwargs=fn_kwargs)" in src
print("[1] seed_offset: hashed only when effective, then forwarded to the generator")

try:
    SeamlessSegmentEncodeJob(venv_python_path=p, audio_dir=p, sample_rate=16000)
    raise SystemExit("SeamlessSegmentEncodeJob accepted sample_rate=16000")
except AssertionError:
    pass
SeamlessSegmentEncodeJob(venv_python_path=p, audio_dir=p)
print("[3] SeamlessSegmentEncodeJob refuses a sample_rate it never forwards")

import json  # noqa: E402

sys.path.insert(0, "recipe/speech_llm/full_duplex")
from moshi_family.ingest.podcast_slice_main import slice_words  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import podcast_ingest as pi  # noqa: E402

asr = json.dumps({"channels": [{"channel": 0, "words": [{"text": "so", "start": 9.9, "end": 10.3}]}]})
assert json.loads(slice_words(asr, 0, 10.0, 20.0))[0]["start"] < 0, "CAN FAIL: the old rule keeps a negative start"
assert json.loads(slice_words(asr, 0, 10.0, 20.0, True))[0]["start"] == 0.0, "clamped start is not 0"
sk = {"mimi_venv_python": p, "repo_dir": p, "in_dir": p}
assert pi.PodcastDialogueSlice(**sk, clamp_row_start=False)._sis_id() != pi.PodcastDialogueSlice(**sk)._sis_id()
from i6_experiments.users.dorian_koch.speech_llm.hashing.legacy_pins import pinned_or_default  # noqa: E402

new = pinned_or_default(pi.PodcastDialogueSlice, "clamp_row_start", False, **sk)
assert new.clamp_row_start is True, "a slicing that is not a pinned legacy job clamps"
src = inspect.getsource(pi.podcast_sliced_codes)
assert 'PodcastDialogueSlice, "clamp_row_start", False, legacy_only={"true_gap": False}' in " ".join(src.split())
print("[4] slicer: a row-start-straddling word starts at 0 for new slicings; the pinned ones (legacy_pins) keep their "
      "hash")

# [5] a caller that states one legacy knob but not the other must not re-hash a pinned slicing: the default of the
# missing one would build another job, so it is refused (both given, or neither = the pinned path)
from i6_experiments.users.dorian_koch.speech_llm.hashing import legacy_pins as lp  # noqa: E402

pin = ("PodcastDialogueSlice", "true_gap", False)
saved = lp.LEGACY_PINS[pin]
kw5 = {"tag": "knob_guard", "mimi_venv_python": p, "episode_shard_dirs": [p], "register": False}
legacy5 = pi.PodcastDialogueSlice(
    mimi_venv_python=p, repo_dir=pi.duplexchat_repo(), in_dir=p, clamp_row_start=False, true_gap=False
)
lp.LEGACY_PINS[pin] = (saved[0], frozenset(saved[1]) | {legacy5._sis_id().rsplit("/", 1)[-1].split(".", 1)[1]})
try:
    for given in ({"clamp_row_start": False}, {"true_gap": False}):
        try:
            pi.podcast_sliced_codes(**kw5, **given)
        except RuntimeError as e:
            assert "pinned legacy job" in str(e), e
        else:
            raise SystemExit(f"CAN FAIL: podcast_sliced_codes({given}) built a slicing that re-hashes a pinned one")
    pi.podcast_sliced_codes(**kw5, clamp_row_start=False, true_gap=False)
    pi.podcast_sliced_codes(**kw5)
    pi.podcast_sliced_codes(**kw5, clamp_row_start=True)  # its legacy twin (clamp True) is no pinned job
finally:
    lp.LEGACY_PINS[pin] = saved
print("[5] podcast_sliced_codes refuses one legacy knob without the other when that is a pinned slicing")
print("check_data_job_knobs: OK")

"""Guard: every benchmark tag that reaches a provenance lookup has an entry in ``FDB_MODEL_ORIGIN``.

``_origin_map`` is fed FDB eval-log labels (the tags passed to ``fdb_benchmark_py``) when a latency histogram is
declared, and raises on an unknown one. Two views:

  [1] SOURCE: the literal ``tag="..."`` arguments of every ``fdb_benchmark_py`` call in the recipe are mapped (the
      scan cannot see ``tag=fdb_tag`` or f-strings);
  [2] GRAPH: ``fdb._origin_map`` is wrapped before the real config load; every label it is given there (variables and
      f-string tags included) is recorded and must be in the map. CAN FAIL: a label built like the f-string tags
      (``f"{base}_s{seed}"``), absent from the map, is reported unmapped;
  [3] the map is well-formed and ``_origin_map`` rejects an unknown tag.

Not every tag the graph passes to ``fdb_benchmark_py`` reaches a lookup (``fdb._FDB_REGISTRY`` holds ~170 tags, most
of them benchmarks that no histogram plots), so those need no entry: only the labels a histogram declares do.

Run from the setup root (~2 min, one config load):
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/graph_hashing/check_model_provenance.py
"""

import glob
import logging
import os
import pathlib
import re
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe" / "sisyphus")]
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

from i6_experiments.users.dorian_koch.speech_llm import fdb  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.fdb import FDB_MODEL_ORIGIN, _origin_map  # noqa: E402

SEEN: set[str] = set()  # every label the real graph hands to the provenance lookup
_real_origin_map = fdb._origin_map


def _recording_origin_map(labels):
    labels = list(labels)
    SEEN.update(labels)
    return _real_origin_map(labels)


fdb._origin_map = _recording_origin_map

from sisyphus.loader import config_manager  # noqa: E402

config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])


def unmapped(tags) -> list[str]:
    """The tags without a ``FDB_MODEL_ORIGIN`` entry."""
    return sorted(set(tags) - set(FDB_MODEL_ORIGIN))


# [1] the literal tags in the recipe source (the calls live across the stage modules)
src = "\n".join(
    pathlib.Path(f).read_text()
    for f in sorted(glob.glob("recipe/speech_llm/full_duplex/sis_recipe/doriank/**/*.py", recursive=True))
)
fdb_tags = set(re.findall(r'fdb_benchmark_py\((?:[^()]|\([^()]*\))*?tag="([^"]+)"', src))
assert len(fdb_tags) >= 10, f"the scan found only {sorted(fdb_tags)}: it no longer sees the recipe's FDB calls"
missing = unmapped(fdb_tags)
print("fdb tags in recipe source:", sorted(fdb_tags))
assert not missing, f"unmapped FDB tags: {missing}"
print("[ok] all literal FDB tags mapped;", len(FDB_MODEL_ORIGIN), "entries total")

# [2] the labels the real graph looked up
assert len(SEEN) >= 1, "the graph load did not reach the provenance lookup: the wrapper no longer sees it"
print(f"labels looked up by the graph ({len(SEEN)}):", sorted(SEEN))
missing = unmapped(SEEN)
assert not missing, f"unmapped FDB labels in the graph: {missing}"
print("[ok] every label the graph looks up is mapped")
fake = f"{sorted(SEEN)[0]}_zz_unmapped_s7"  # like track_persona_batchcheck's f"{base}_s{seed}"
assert fake not in FDB_MODEL_ORIGIN
assert unmapped(SEEN | {fake}) == [fake], "the unmapped-tag check missed an f-string tag"
try:
    fdb._origin_map([fake])
except AssertionError:
    assert fake in SEEN, "the recording wrapper did not see the unmapped label"
else:
    raise SystemExit("FAIL: an unmapped f-string tag was accepted by the lookup")
print("[ok] an unmapped f-string tag is recorded and reported")

# [3] the map itself must be well-formed
for tag, val in FDB_MODEL_ORIGIN.items():
    assert isinstance(val, tuple) and len(val) == 2, (tag, val)
    assert val[0] in ("ours", "hf"), (tag, val)
print("[ok] map well-formed")

# and an unknown tag must FAIL rather than silently render unmarked
try:
    _origin_map(["moshi_base", "some_new_model_we_forgot"])
except AssertionError as e:
    print("[ok] unknown tag rejected:", str(e)[:80], "...")
else:
    raise SystemExit("FAIL: unknown tag was silently accepted")
print("\nALL CHECKS PASSED")

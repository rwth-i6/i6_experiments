"""Guard: no job hash depends on where a data file lives (creator-less path or path string hashed by an absolute path).

A creator-less ``tk.Path("/abs/file")`` or an absolute path string in a hashed job argument hashes by that path: when
the data moves, on another cluster, or for another user, every reader re-hashes and re-runs, and so does everything
downstream (2026-11-17: InteractionBench's absolute file lists, 30 jobs migrated by copying). A data file is named
by a root of ``data_files.DATA_ROOTS`` and a relative path (``data_path`` / ``data_str``, hashed by ``"data:<rel>"``);
the 7 files hashed by an absolute path before 2026-11-30 keep it as a frozen key (``data_files.LEGACY_DATA_KEYS``), so
no finished job moved.
Job outputs are not data files: ``check_no_raw_job_paths`` / ``check_legacy_path_hash``.

Checks, on the real graph (only arguments the job's hash depends on: a CreateVenv with ``hash_overwrite`` hashes no
argument, so its constraint-file paths are fine):
  [1] every hashed creator-less path whose key is absolute, and every hashed absolute data-path string, is a frozen
      legacy key reached through the ``data_files`` helpers (a plain string equal to one fails too); ``PENDING``
      (empty since 2026-11-30) would list ones still to convert; anything else fails
  [2] a frozen ``data_str`` / ``data_path`` hashes byte for byte as the absolute path it replaced (no job moved)
  [3] with a root moved, ``data_str`` / ``data_path`` hash the same (location never enters the hash)
  [4] each frozen key is used by the jobs it was frozen for (the guard is not vacuous)
  [5] ``LEGACY_DATA_KEYS`` is exactly ``FROZEN`` (the list is closed: a new entry fails)
``--mutant abs_str``: ``data_str`` returns the plain absolute path (= the code before 2026-11-30) -> [1] fails.
``--mutant no_legacy``: ``LEGACY_DATA_KEYS`` emptied (re-keyed to ``data:``) -> [2] and [5] fail (and the graph no longer loads).
``--mutant extra_key``: one more frozen key -> [5] fails.
``--strict``: ``PENDING`` fails too (run_guards runs it so).

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_portable_hashes.py
"""

import collections
import logging
import os
import sys

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

from sisyphus import tk  # noqa: E402
from sisyphus.hash import sis_hash_helper  # noqa: E402
from sisyphus.job_path import AbstractPath  # noqa: E402
from sisyphus.loader import config_manager  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import data_files as df  # noqa: E402

#: strings under these roots are data paths (a str elsewhere, e.g. ``/usr/bin/…``, is not checked)
DATA_PATH_ROOTS = ("/rwthfs/", "/home/", "/hpcwork/", "/work/", "/p/", "/net/")
#: hashed absolute data paths still to convert. Empty since 2026-11-30 (its six entries became frozen keys, the user's
#: decision): never add one, convert it.
PENDING = {}
#: the frozen keys, as the guard's own copy: rel -> (root, absolute path it hashes as)
P, Q = "/hpcwork/p0023999/tt201262", "/hpcwork/tt201262"
FROZEN = {
    "talk/voice_bank/previews/jre00.wav": ("project", f"{P}/talk/voice_bank/previews/jre00.wav"),
    "corpora/fisher/LDC2004S13": ("personal", f"{Q}/corpora/fisher/LDC2004S13"),
    "corpora/fisher/LDC2005S13": ("personal", f"{Q}/corpora/fisher/LDC2005S13"),
    "corpora/fisher/LDC2004T19/fe_03_p1_tran/data/trans": (
        "personal",
        f"{Q}/corpora/fisher/LDC2004T19/fe_03_p1_tran/data/trans",
    ),
    "corpora/fisher/LDC2005T19/fe_03_p2_tran/data/trans": (
        "personal",
        f"{Q}/corpora/fisher/LDC2005T19/fe_03_p2_tran/data/trans",
    ),
    "podcast_feeds/jre_GLT1412515089_2026-09-19.xml": (
        "personal",
        f"{Q}/podcast_feeds/jre_GLT1412515089_2026-09-19.xml",
    ),
    "user_text_probe/head_eval_ctc/per_unit.jsonl": ("project", f"{P}/user_text_probe/head_eval_ctc/per_unit.jsonl"),
}
#: frozen key -> job classes that must hash it ([4])
LEGACY_USERS = {
    f"{P}/talk/voice_bank/previews/jre00.wav": {"SpeechInference", "RLFinetuneV2", "PersonaPlexVoiceEmbeddings"},
    f"{Q}/corpora/fisher/LDC2004S13": {"FisherSphToWav"},
    f"{Q}/corpora/fisher/LDC2005S13": {"FisherSphToWav"},
    f"{Q}/corpora/fisher/LDC2004T19/fe_03_p1_tran/data/trans": {"PrepareFisherDatasetJob"},
    f"{Q}/corpora/fisher/LDC2005T19/fe_03_p2_tran/data/trans": {"PrepareFisherDatasetJob"},
    f"{Q}/podcast_feeds/jre_GLT1412515089_2026-09-19.xml": {"PodcastWorkIndex"},
    f"{P}/user_text_probe/head_eval_ctc/per_unit.jsonl": {"HeadTranscriptQuestions"},
}

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def abs_keys(x, seen, out):
    """(how, key) of every creator-less path / data-path string inside ``x`` that hashes by an absolute path; ``how`` =
    ``data`` for a ``data_files`` helper (``DataStr``, a path with ``hash_overwrite``), ``raw`` otherwise."""
    if id(x) in seen:
        return
    seen.add(id(x))
    if isinstance(x, AbstractPath):
        if x.creator is None:
            how, key = ("data", x.hash_overwrite[1]) if x.hash_overwrite else ("raw", x.path)
            if isinstance(key, df.DataStr):  # tk.Path(data_str(...)) hashes its path's key
                how, key = "data", key.hash_key
            if isinstance(key, str) and key.startswith("/"):
                out.append((how, key))
        return
    if isinstance(x, df.DataStr):
        if x.hash_key.startswith("/"):
            out.append(("data", x.hash_key))
        return
    if isinstance(x, str):
        if x.startswith(DATA_PATH_ROOTS):
            out.append(("raw", x))
        return
    if isinstance(x, dict):
        for k, v in x.items():
            abs_keys(k, seen, out)
            abs_keys(v, seen, out)
    elif isinstance(x, (list, tuple, set, frozenset)):
        for v in x:
            abs_keys(v, seen, out)
    elif hasattr(x, "__dict__") and not isinstance(x, type) and not hasattr(x, "_sis_id"):
        for v in vars(x).values():
            abs_keys(v, seen, out)


def hashed_abs_keys(job):
    """``abs_keys`` of the job's arguments, only those its hash depends on (that top-level argument changed -> id)."""
    kw = getattr(job, "_sis_kwargs", {})
    out = []
    for name, v in kw.items():
        found = []
        abs_keys(v, set(), found)
        if found and type(job).hash({**kw, name: ("__probe__", v)}) != type(job).hash(kw):
            out += found
    return out


def main():
    mutant = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv else None
    strict = "--strict" in sys.argv
    if mutant == "abs_str":
        df.data_str = lambda rel, root="project": f"{df.DATA_ROOTS[root]}/{rel}"
        df.data_path = lambda rel, root="project": tk.Path(f"{df.DATA_ROOTS[root]}/{rel}")
    elif mutant == "no_legacy":
        df.LEGACY_DATA_KEYS = {}
    elif mutant == "extra_key":
        df.LEGACY_DATA_KEYS = {**df.LEGACY_DATA_KEYS, "some/new/file.wav": "/hpcwork/x/some/new/file.wav"}
    elif mutant:
        raise SystemExit(f"unknown mutant {mutant}")
    legacy = dict(df.LEGACY_DATA_KEYS)
    check(
        "[5] LEGACY_DATA_KEYS == FROZEN (closed list)",
        legacy == {rel: key for rel, (_, key) in FROZEN.items()},
        sorted(set(legacy.items()) ^ {(r, k) for r, (_, k) in FROZEN.items()})[:3],
    )

    # [2] / [3] on the helpers (before the graph load, so a broken helper is named directly)
    bad2 = [
        rel
        for rel, (root, key) in FROZEN.items()
        if sis_hash_helper(df.data_str(rel, root)) != sis_hash_helper(key)
        or sis_hash_helper(df.data_path(rel, root)) != sis_hash_helper(tk.Path(key))
        or str(df.data_str(rel, root)) != key  # still where it was (today's location == the key)
    ]
    check("[2] frozen data files hash as their old absolute path (str and tk.Path)", not bad2, bad2)
    bad3 = []
    for rel, (root, _) in [*FROZEN.items(), ("some/new/file.wav", (None, None))]:
        for r in [root] if root else list(df.DATA_ROOTS):
            h = (sis_hash_helper(df.data_str(rel, r)), sis_hash_helper(df.data_path(rel, r)))
            real = df.DATA_ROOTS[r]
            df.DATA_ROOTS[r] = "/somewhere/else"
            try:
                moved = df.data_str(rel, r)
                h2 = (sis_hash_helper(moved), sis_hash_helper(df.data_path(rel, r)))
                if h2 != h or not str(moved).startswith("/somewhere/else/"):
                    bad3.append((rel, r))
            finally:
                df.DATA_ROOTS[r] = real
    check("[3] a root moved: same hashes, new location", not bad3, bad3)

    try:
        config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])
    except Exception as e:  # moved hashes break the graph's own pinned-id assertions (e.g. --mutant no_legacy)
        check("[1] graph loads", False, f"{type(e).__name__}: {str(e)[:200]}")
        print(f"\n{len(FAILS)} FAILED: {FAILS}")
        return 1
    bad, pending, users = collections.defaultdict(set), collections.defaultdict(set), collections.defaultdict(set)
    for job in tk.sis_graph.jobs():
        cls = type(job).__name__
        for kind, key in hashed_abs_keys(job):
            if kind == "data" and key in legacy.values():
                users[key].add(cls)
            elif key in PENDING and not strict:
                pending[key].add(cls)
            else:
                bad[(cls, kind, key)].add(job._sis_id())
    for (cls, kind, key), ids in sorted(bad.items()):
        print(f"  NEW   {cls} {kind} {key}  ({len(ids)} job(s), e.g. {sorted(ids)[0]})")
    for key, cls in sorted(pending.items()):
        print(f"  pending {key}  ({PENDING[key]}; {sorted(cls)})")
    check(
        f"[1] no hashed absolute data path outside the frozen keys ({len(pending)} pending)",
        not bad,
        f"{sum(len(v) for v in bad.values())} job(s)",
    )
    missing = {k: sorted(v - users.get(k, set())) for k, v in LEGACY_USERS.items() if v - users.get(k, set())}
    check("[4] every frozen key hashed by the jobs it was frozen for", not missing and legacy, missing)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

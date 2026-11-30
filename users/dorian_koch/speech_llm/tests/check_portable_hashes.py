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
  [5] ``LEGACY_DATA_KEYS`` is exactly ``FROZEN`` (the list is closed: a new entry fails); [1] reads the guard's own
      ``FROZEN``, so a key added to the module fails [1] as well
  [6] every data file the graph hashes by a frozen or ``data:`` key is located through its root: the whole guard runs
      with every root of ``DATA_ROOTS`` relocated to ``<root>/.`` (the same directory, a different string), and such a
      path or string not under a relocated root was written by hand (``tk.Path(old_abs, hash_overwrite=old_abs)``
      hashes as the helper does but never follows a moved root)
  [7] one location per key: no two data files share a key (the same ``rel`` read under two roots would be two files
      hashed as one; a key names one file, whichever root holds it). Every ``data_str`` / ``data_path`` made during the
      graph load is recorded, not only what the graph keeps: such two jobs hash alike, so the graph holds one
The relocation also makes [2] and the graph's own pinned ids check a valid root move (2026-11-30: [2] compared the
location to the frozen key, so it failed after any root move).
``--mutant abs_str``: ``data_str`` returns the plain absolute path (= the code before 2026-11-30) -> [1] fails.
``--mutant no_legacy``: ``LEGACY_DATA_KEYS`` emptied (re-keyed to ``data:``) -> [2] and [5] fail (and the graph no longer loads).
``--mutant extra_key``: one more frozen key -> [5] fails.
``--mutant hand_path``: the Fisher transcripts become ``tk.Path(old_abs, hash_overwrite=old_abs)`` -> [6] fails.
``--mutant two_roots``: the jre00 prompt read under both roots -> [7] fails.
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
    """(how, key, location) of every creator-less path / data-path string inside ``x`` that hashes by an absolute path
    or a ``data:`` key; ``how`` = ``data`` for a ``data_files`` helper (``DataStr``, a path with ``hash_overwrite``),
    ``raw`` otherwise."""
    if id(x) in seen:
        return
    seen.add(id(x))
    if isinstance(x, AbstractPath):
        if x.creator is None:
            how, key = ("data", x.hash_overwrite[1]) if x.hash_overwrite else ("raw", x.path)
            if isinstance(key, df.DataStr):  # tk.Path(data_str(...)) hashes its path's key
                how, key = "data", key.hash_key
            if isinstance(key, str) and key.startswith(("/", "data:")):
                out.append((how, key, str(x.path)))
        return
    if isinstance(x, df.DataStr):
        if x.hash_key.startswith(("/", "data:")):
            out.append(("data", x.hash_key, str(x)))
        return
    if isinstance(x, str):
        if x.startswith(DATA_PATH_ROOTS):
            out.append(("raw", x, x))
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
    elif mutant == "hand_path":
        real_path = df.data_path

        def hand_path(rel, root="project"):
            if rel.endswith("/trans"):  # what a hand-written path with the frozen key would be
                key = df.LEGACY_DATA_KEYS[rel]
                return tk.Path(key, hash_overwrite=key)
            return real_path(rel, root)

        df.data_path = hand_path
    elif mutant and mutant != "two_roots":  # two_roots: installed for the graph load below
        raise SystemExit(f"unknown mutant {mutant}")
    legacy = dict(df.LEGACY_DATA_KEYS)
    frozen_keys = {key for _, key in FROZEN.values()}
    # [6]: every root relocated to the same directory under another name (a valid root move), for the whole run
    reloc = {name: f"{root.rstrip('/')}/." for name, root in df.DATA_ROOTS.items()}
    df.DATA_ROOTS.update(reloc)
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
        or str(df.data_str(rel, root)) != f"{df.DATA_ROOTS[root]}/{rel}"  # located through its (moved) root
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

    if mutant == "two_roots":
        real_str, calls = df.data_str, collections.Counter()
        # a second root (here: the same directory, so graph-time reads still work) holding the same rel
        df.DATA_ROOTS["second"] = f"{df.DATA_ROOTS['project']}/."

        def two_roots(rel, root="project"):  # the jre00 prompt read under the second root after its first read
            calls[rel] += 1
            if rel.endswith("jre00.wav") and calls[rel] > 1:
                root = "second"
            return real_str(rel, root)

        df.data_str = two_roots
    # [7] records every data file as it is made, not from the graph: two jobs that differ only in the root of a
    # shared rel hash alike, so Sisyphus keeps one of them and the graph shows one location
    made, real_made = collections.defaultdict(set), df.data_str

    def recording(rel, root="project"):
        s = real_made(rel, root)
        made[s.hash_key].add(str(s))
        return s

    df.data_str = recording
    try:
        config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])
    except Exception as e:  # moved hashes break the graph's own pinned-id assertions (e.g. --mutant no_legacy)
        check("[1] graph loads", False, f"{type(e).__name__}: {str(e)[:200]}")
        print(f"\n{len(FAILS)} FAILED: {FAILS}")
        return 1
    bad, pending, users = collections.defaultdict(set), collections.defaultdict(set), collections.defaultdict(set)
    hand, where = collections.defaultdict(set), collections.defaultdict(set)
    roots = tuple(f"{r}/" for r in reloc.values())
    for job in tk.sis_graph.jobs():
        cls = type(job).__name__
        for kind, key, loc in hashed_abs_keys(job):
            if kind == "data" and (key in frozen_keys or key.startswith("data:")):
                where[key].add(loc)
                if not loc.startswith(roots):
                    hand[(cls, key, loc)].add(job._sis_id())
            if not key.startswith("/"):
                continue
            if kind == "data" and key in frozen_keys:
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
    for (cls, key, loc), ids in sorted(hand.items()):
        print(f"  HAND  {cls} {key} at {loc}  ({len(ids)} job(s), e.g. {sorted(ids)[0]})")
    check("[6] every data file located through its root (no hand-written path with a data key)", not hand,
          f"{sum(len(v) for v in hand.values())} job(s)")  # fmt: skip
    for key, locs in made.items():
        where[key] |= locs
    shared = {k: sorted(v) for k, v in where.items() if len(v) > 1}
    check("[7] one location per data key", not shared, shared)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

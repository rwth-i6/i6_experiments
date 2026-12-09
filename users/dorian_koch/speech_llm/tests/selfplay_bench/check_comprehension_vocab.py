"""Guard: the word relay's filtered word list (``selfplay_bench.VOCAB_FILTERS``, ``ComprehensionScenarioPool``
``vocab_filter``), 2026-12-04.

WHY. MT v9's word relay draws 3-5 words per scenario from wordfreq's English ranks 300-6000; the raw list carries first
names, places, religion, politics and sexual words (filtered by rule, not a hand list). A
filter that silently stops applying (a refactor drops the argument, another WordNet, a broken hypernym walk) still
writes a plausible pool. Each item drives the real job:

  1. POOL. ``ComprehensionScenarioPool(kind="word_relay", n=400, vocab_filter="common_words_v1").run()`` (MT v9's
     declaration): no word the filter removed appears in any task spec, prompt or grader note; sentinel words of each
     category (first name, place, proper-only, religion, politics, ethnic group, explicit) are in the raw list and
     removed with their reason; common words stay; ``stats.json`` records the filter, its digest and the counts.
  2. DETERMINISM. a second run writes byte-identical files.
  3. HASH. unfiltered pools keep their pre-filter job ids (pinned literals from main before the argument existed:
     MT v9's two pools); a filter moves the id, and an edited rule moves the FILTERED job's id (not only the digest);
     a ``job.save`` without ``vocab_filter`` (older object) still runs. Another wordfreq release is refused.
  4. PINNING. a corpus whose sha256 differs from the pin is refused; the corpora are read from ``NLTK_DATA_DIR``
     (project data), never NLTK's search path (a home dir): with ``nltk.data.path`` an empty dir the filter still runs.
  5. MT v9. ``track_rl_v2.comprehension_scenarios_v9`` declares the word relay with ``RL_MT_V9_VOCAB_FILTER``.
  CAN FAIL: ``--mutant`` runs item 1 with ``filter_vocab`` as the identity (the unfiltered list); ``--mutant
  no_exclude`` drops the ``vocab_filter=None`` hash exclusion, ``--mutant no_digest`` the digest in ``hash()``: each
  must fail.

Setup venv, login node, ~30 s (NLTK wordnet + names zips in ``selfplay_bench.NLTK_DATA_DIR``, sha256-pinned):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/selfplay_bench/check_comprehension_vocab.py
"""

import json
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
sys.path.insert(0, "recipe/speech_llm/full_duplex")
os.environ.setdefault("CUDA_HOME", "/usr")

from sisyphus import tk

import i6_experiments.users.dorian_koch.speech_llm.selfplay_bench as b

FAILURES = []
FILTER = "common_words_v1"
#: per category, words of the raw list the rule must drop (and the reason's prefix)
SENTINELS = {
    "david": "no_common_sense", "london": "no_common_sense", "muslim": "no_common_sense", "obama": "no_common_sense",
    "bill": "first_name", "christian": "first_name", "church": "noun_under:religion", "priest": "noun_under:religion",
    "party": "noun_under:politics", "senator": "noun_under:politics", "ethnic": "noun_under:ethnic_group",
    "sexy": "lexicon:sexual", "fucking": "lexicon:profanity",
}  # fmt: skip
#: MT v9's pools (word_relay / number_dictation, n=400) as main declared them before ``vocab_filter`` existed
PRE_FILTER_IDS = {"word_relay": "GJ4v2R8p1Kfe", "number_dictation": "d9WTblcvdXp5"}
#: common words the rule must keep (a rare religious / political sense must not drop them)
KEEP = ("order", "service", "office", "mother", "control", "china", "genre", "rural", "breathe")


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
    if not cond:
        FAILURES.append(msg)


def run_pool(tmp, **kw):
    job = b.ComprehensionScenarioPool(kind="word_relay", n=400, **kw)
    os.makedirs(tmp, exist_ok=True)
    job.out_dir = tk.Path(tmp)
    job.run()
    return job, {fn: open(os.path.join(tmp, fn)).read() for fn in sorted(os.listdir(tmp))}


def check_pool(tmp, real_removed: dict) -> None:
    """``real_removed``: the rule's removals over the raw list, computed before any mutant patches the job."""
    print("[1] pool", flush=True)
    job, files = run_pool(tmp, vocab_filter=FILTER)
    raw = job.raw_vocab()
    kept, removed = job.vocab()
    check(len(raw) == len(kept) + len(removed) and set(kept).isdisjoint(removed), f"{len(raw)} = {len(kept)} kept "
          f"+ {len(removed)} removed")  # fmt: skip
    drawn = {w for spec in json.loads(files["tasks.json"]).values() for w in json.loads(spec)["words"]}
    check(drawn <= set(kept), f"every drawn word is a kept word ({len(drawn)} distinct drawn)")
    leaked = sorted(set(real_removed) & drawn)
    check(not leaked, f"no removed word drawn into any task ({len(leaked)} leaked: {leaked[:10]})")
    said = set(re.findall(r"[a-z]+", " ".join(files[f] for f in ("scenarios.json", "grader_info.json")).lower()))
    check(not set(SENTINELS) & said, f"no sentinel in any prompt / grader note ({sorted(set(SENTINELS) & said)})")
    for w, why in SENTINELS.items():
        check(w in raw and removed.get(w, "").startswith(why), f"{w!r} in the raw list, removed as {why} "
              f"({removed.get(w, 'KEPT' if w in raw else 'not in raw')})")  # fmt: skip
    check(all(w in kept for w in KEEP), f"kept: {[w for w in KEEP if w not in kept]} missing of {KEEP}")
    st = json.loads(files["stats.json"])
    check(st.get("vocab_filter") == FILTER and st.get("vocab_filter_digest") == b.vocab_filter_digest(FILTER)
          and st.get("vocab_raw") == len(raw) and st.get("vocab") == len(kept)
          and sum(st.get("vocab_removed", {}).values()) == len(removed), f"stats record the filter: {st}")  # fmt: skip
    check(json.loads(files["vocab_removed.json"]) == removed, "vocab_removed.json = the removals")


def real_removals() -> dict:
    job = b.ComprehensionScenarioPool(kind="word_relay", n=400, vocab_filter=FILTER)
    return b.filter_vocab(job.raw_vocab(), FILTER)[1]


def main() -> None:
    tmp = tempfile.mkdtemp(prefix="comprehension_vocab_guard_")
    try:
        checks(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def checks(tmp) -> None:
    check_pool(os.path.join(tmp, "a"), real_removals())

    print("[2] determinism", flush=True)
    _, f1 = run_pool(os.path.join(tmp, "b"), vocab_filter=FILTER)
    _, f2 = run_pool(os.path.join(tmp, "c"), vocab_filter=FILTER)
    check(f1 == f2, "two runs write identical files")

    print("[3] hash", flush=True)

    def h(kind="word_relay", **kw):
        return b.ComprehensionScenarioPool(kind=kind, n=400, **kw).job_id().split(".")[-1]

    for kind, want in PRE_FILTER_IDS.items():
        check(h(kind) == want and h(kind, vocab_filter=None) == want, f"{kind}: unfiltered id = pre-filter {want}")
    f0 = h(vocab_filter=FILTER)
    check(f0 not in PRE_FILTER_IDS.values(), "the filter moves the id")
    queued = b.ComprehensionScenarioPool(kind="word_relay", n=400, vocab_filter=FILTER)  # declared with the old rule
    saved = b.VOCAB_FILTERS[FILTER]
    b.VOCAB_FILTERS[FILTER] = {**saved, "hypernyms": {**saved["hypernyms"], "politics": ()}}
    try:
        check(h(vocab_filter=FILTER) != f0, "an edited rule moves the filtered job's id")
        try:
            queued.vocab()
            check(False, "a job hashed under the old rule refuses the edited one")
        except RuntimeError as e:
            check("changed since" in str(e), f"a job hashed under the old rule refuses the edited one ({e})")
    finally:
        b.VOCAB_FILTERS[FILTER] = saved
    old = b.ComprehensionScenarioPool(kind="number_dictation", n=3)
    del old.vocab_filter  # a job.save pickled before the argument existed
    old_dir = os.path.join(tmp, "old")
    os.makedirs(old_dir)
    old.out_dir = tk.Path(old_dir)
    try:
        old.run()
        check(old.vocab() == (old.raw_vocab(), {}), "an older job object (no vocab_filter) runs unfiltered")
    except AttributeError as e:
        check(False, f"an older job object (no vocab_filter) runs ({e})")

    print("[4] pinning", flush=True)
    b.VOCAB_FILTERS[FILTER] = {**saved, "wordfreq": "0.0"}
    try:
        b.filter_vocab(["water"], FILTER)
        check(False, "another wordfreq release is refused")
    except RuntimeError as e:
        check("pinned" in str(e), f"another wordfreq release is refused ({e})")
    finally:
        b.VOCAB_FILTERS[FILTER] = saved
    b.VOCAB_FILTERS[FILTER] = {**saved, "corpora": {**saved["corpora"], "corpora/names.zip": "0" * 64}}
    try:
        b.filter_vocab(["water"], FILTER)
        check(False, "a corpus with another sha256 is refused")
    except RuntimeError as e:
        check("pinned" in str(e), f"a corpus with another sha256 is refused ({e})")
    finally:
        b.VOCAB_FILTERS[FILTER] = saved

    import nltk

    empty = os.path.join(tmp, "empty_nltk")
    os.makedirs(empty)
    saved_path = list(nltk.data.path)
    nltk.data.path[:] = [empty]
    try:
        kept_off, _ = b.filter_vocab(["water", "london", "church"], FILTER)
        nltk_dir = os.path.realpath(os.environ[b.NLTK_DATA_ENV])
        home = os.path.realpath(os.path.expanduser("~"))
        check(kept_off == ["water"] and os.path.isdir(nltk_dir) and not nltk_dir.startswith(home + os.sep),
              f"filter independent of NLTK's search path, reads {os.environ[b.NLTK_DATA_ENV]}")  # fmt: skip
    finally:
        nltk.data.path[:] = saved_path

    print("[5] MT v9 declaration", flush=True)
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_v2 as m

    made = []
    orig = b.ComprehensionScenarioPool
    b.ComprehensionScenarioPool = lambda **kw: (made.append(kw), orig(**kw))[1]
    try:
        m.comprehension_scenarios_v9(tk.Path(os.path.join(tmp, "base")))
    finally:
        b.ComprehensionScenarioPool = orig
    by_kind = {kw["kind"]: kw for kw in made}
    check(m.RL_MT_V9_VOCAB_FILTER == FILTER and by_kind.get("word_relay", {}).get("vocab_filter") == FILTER,
          f"v9's word relay uses {FILTER} ({made})")  # fmt: skip
    check("vocab_filter" not in by_kind.get("number_dictation", {"vocab_filter": 1}),
          "number dictation has no word list: no filter argument")  # fmt: skip


if __name__ == "__main__":
    POOL = b.ComprehensionScenarioPool  # item 5 swaps the module attribute for a spy
    MUTANTS = {
        "no_exclude": lambda: setattr(POOL, "__sis_hash_exclude__", {}),
        "no_digest": lambda: setattr(POOL, "hash", classmethod(lambda cls, a: super(POOL, cls).hash(a))),
    }
    name = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv[:-1] else None
    if name in MUTANTS:  # a broken hash: item 3 must fail
        MUTANTS[name]()
        main()
        want = {"no_exclude": "unfiltered id = pre-filter", "no_digest": "an edited rule moves the filtered job's id"}
        caught = any(want[name] in f for f in FAILURES)
        print(f"[{'ok' if caught else 'FAIL'}] mutant {name!r} {'caught' if caught else 'NOT caught'}: {FAILURES}")
        sys.exit(0 if caught else 1)
    if "--mutant" in sys.argv:  # the unfiltered list through the real job: item 1 must fail
        removals = real_removals()
        b.filter_vocab = lambda words, name: (list(words), {})
        mtmp = tempfile.mkdtemp(prefix="comprehension_vocab_mutant_")
        try:
            check_pool(mtmp, removals)
        finally:
            shutil.rmtree(mtmp, ignore_errors=True)
        if FAILURES:
            print(f"[ok] mutant 'unfiltered list' caught ({len(FAILURES)} failures)")
            sys.exit(0)
        print("[FAIL] mutant 'unfiltered list' NOT caught")
        sys.exit(1)
    main()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}):", *FAILURES, sep="\n  ")
        sys.exit(1)
    print("ALL PASS")

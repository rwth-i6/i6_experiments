"""Guard: the base-Moshi mixed-corpus loader shards every pass of every corpus across DDP ranks (bug triage 2026-12-07).

The bug (``moshi_train_data._row_stream``, ``mix_stream="shared"``, every run before ``POLICY_2026_12_07``): one
generator drew the corpus choice and each corpus's reshuffle. A rank's shard of a corpus whose size is not divisible by
the world size is one row shorter, so that rank reshuffled one choice earlier or later than the others; from there on
its choices and permutations differed for good (rows duplicated across ranks, others never seen).
``mix_stream="per_corpus"`` draws the choice from its own generator and each corpus's pass ``e`` from
``(seed, corpus, e)``.

The real ``build_mixed_data_loader`` runs on 2, 3 and 4 simulated ranks (``RANK`` / ``WORLD_SIZE``) over corpora of 37
and 22 rows (the table read and the decode stubbed by an item that records its corpus and row):

  [1] per_corpus: every rank draws the same corpus sequence; each rank's rows of a corpus, cut into its passes, make
      every pass a partition of the corpus across the ranks (no row twice, none missing); passes differ in order.
  [2] shared: the drift reproduces (some pass duplicates rows across ranks); one corpus alone is unchanged by the knob.
  [3] wiring: the launcher reads ``mix_stream`` (absent = shared), the train and held-out loader factories pass it;
      ``launcher_fix_hparams`` gives ``per_corpus`` from POLICY_2026_12_07 to the base-Moshi families only, and the
      base-Moshi renderer writes it.
  [4] CAN FAIL: source mutants of the real loader each fail [1]: the pass key with the rank in it, the pass key without
      the pass (no reshuffle), the corpus choice drawn per rank.

Run from the setup root (CPU, seconds):
    CUDA_HOME=/usr .venv/bin/python \
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/data_rows/check_mix_rank_partition.py
"""

import contextlib
import os
import sys
import types
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
for _p in (SETUP / "recipe", SETUP / "recipe" / "sisyphus", SETUP / "recipe" / "speech_llm" / "full_duplex"):
    sys.path.insert(0, str(_p))
sys.path.insert(0, str(Path(__file__).absolute().parents[1]))  # the tests/ root: _guardlib
os.environ.setdefault("CUDA_HOME", "/usr")

import numpy as np  # noqa: E402

import speech_llm.full_duplex.moshi_family.training.moshi_train_data as mtd  # noqa: E402
from _guardlib import source_mutant  # noqa: E402

REAL_CORPUS = mtd._Corpus
SIZES = {"a": 37, "b": 22}
SEED, ITEMS = 3, 700
FAILS: list[str] = []


def check(ok, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


@contextlib.contextmanager
def patched(module, **attrs):
    old = {k: getattr(module, k) for k in attrs}
    try:
        for k, v in attrs.items():
            setattr(module, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


@contextlib.contextmanager
def rank(r: int, world: int):
    old = {k: os.environ.get(k) for k in ("RANK", "WORLD_SIZE")}
    os.environ["RANK"], os.environ["WORLD_SIZE"] = str(r), str(world)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class Corpus:
    """``_Corpus`` without a table: its real ``index_stream``, ``rows`` = range(n)."""

    def index_stream(self, *a, **kw):  # looked up per call: a source mutant of the real one applies
        return REAL_CORPUS.index_stream(self, *a, **kw)

    def __init__(self, path, weight, wsec, **_):
        self.path, self.weight, self.label, self.is_codes = path, weight, path, True
        self.n = SIZES[path]
        self.rows = np.arange(self.n)


def stream(world: int, mode: str, specs=(("a", 2.0), ("b", 1.0))) -> list[list[tuple[str, int]]]:
    """Per rank the first ITEMS ``(corpus, row)`` of the real loader (batch 1)."""
    out = []
    with patched(mtd, _Corpus=Corpus, _codes_item=lambda c, row, tok, rng: (c.path, int(row)),
                 _refuse_unsupported_options=lambda *a: None, collate_codes=lambda b: b[0]):  # fmt: skip
        for r in range(world):
            with rank(r, world):
                it = mtd.build_mixed_data_loader(list(specs), None, batch_size=1, seed=SEED, mix_stream=mode)
                out.append([next(it) for _ in range(ITEMS)])
    return out


def partitioned(per_rank, world: int) -> tuple[bool, str, bool]:
    """-> (every complete pass of every corpus is a partition across the ranks, detail, passes differ in order)."""
    bad, n_pass, orders = [], 0, set()
    for name, n in SIZES.items():
        lens = [len(range(r, n, world)) for r in range(world)]
        rows = [[row for c, row in seq if c == name] for seq in per_rank]
        passes = min(len(rows[r]) // lens[r] for r in range(world))
        for e in range(passes):
            got = [x for r in range(world) for x in rows[r][e * lens[r] : (e + 1) * lens[r]]]
            if sorted(got) != list(range(n)):
                bad.append(f"{name} pass {e}: {len(got) - len(set(got))} duplicated, {n - len(set(got))} missing")
            orders.add((name, tuple(rows[0][e * lens[0] : (e + 1) * lens[0]])))
            n_pass += 1
    reshuffled = len(orders) > len(SIZES)
    return not bad and n_pass > 0, f"{n_pass} passes; {bad[:3]}", reshuffled


def per_corpus_ok(world: int) -> tuple[bool, str]:
    s = stream(world, "per_corpus")
    same_choice = all([c for c, _ in seq] == [c for c, _ in s[0]] for seq in s)
    ok, detail, reshuffled = partitioned(s, world)
    return same_choice and ok and reshuffled, f"choices equal {same_choice}, reshuffled {reshuffled}, {detail}"


def check_loader() -> None:
    for world in (2, 3, 4):
        ok, detail = per_corpus_ok(world)
        check(ok, f"[1] per_corpus, {world} ranks: same corpus choices, every pass a partition ({detail})")
        old_ok, old_detail, _ = partitioned(stream(world, "shared"), world)
        check(not old_ok, f"[2] shared, {world} ranks: the drift reproduces ({old_detail})")
    one = [stream(3, m, specs=(("a", 1.0),)) for m in ("shared", "per_corpus")]
    check(one[0] == one[1], "[2] one corpus: mix_stream changes nothing")


def check_wiring() -> None:
    import speech_llm.full_duplex.internal_models.moshi.finetune_launcher as ml

    from i6_experiments.users.dorian_koch.speech_llm.lib import finetune_adapters as fa
    from speech_llm.full_duplex.sis_recipe.doriank import policies as P

    knobs = (ml._read_schedule_knobs({}, False)["mix_stream"],
             ml._read_schedule_knobs({"mix_stream": "per_corpus"}, False)["mix_stream"])  # fmt: skip
    got = {}
    kn = types.SimpleNamespace(
        data_mix=[{"path": "a", "weight": 1.0}, {"path": "b", "weight": 1.0}], data_path="a", window_sec=None,
        per_gpu_batch=2, seed=1, holdout_every=4, pack_to_window=False, pack_gap_min=0.5, pack_gap_max=3.0,
        item_rng="stream", mix_stream="per_corpus", prefetch_batches_depth=0, max_steps=10, grad_accum=1,
        eval_freq=10, eval_batches=2, do_eval=False, eval_data=None, eval_fixed_batches=False,
    )  # fmt: skip
    f, _ = ml._make_loader_factory(kn, None, world=1, log=lambda *a: None)
    with patched(mtd, build_mixed_data_loader=lambda *a, **kw: got.update(kw) or iter(())):
        ml._build_eval_source(kn, None, [("a", 1.0, None), ("b", 1.0, None)], log=lambda *a: None)
    check(knobs == ("shared", "per_corpus") and f.keywords.get("mix_stream") == "per_corpus"
          and got.get("mix_stream") == "per_corpus" and got.get("holdout_side") == "eval",
          f"[3] the launcher reads mix_stream {knobs}; train factory {f.keywords.get('mix_stream')!r}, held-out "
          f"loader {got.get('mix_stream')!r}")  # fmt: skip
    fams = ("moshi_lib", "moshi_lib_full", "personaplex_lib_lora", "personaplex_lib_full", "moshirag_lib")
    new = {fam: P.launcher_fix_hparams(P.POLICY_2026_12_07, fam).get("mix_stream") for fam in fams}
    old = {fam: P.launcher_fix_hparams(P.POLICY_2026_12_05, fam).get("mix_stream") for fam in fams}
    want = {fam: ("per_corpus" if fam.startswith("moshi_lib") else None) for fam in fams}
    check(new == want and set(old.values()) == {None}, f"[3] policy: {new} at 12-07, none at 12-05")
    check(fa.LAUNCHER_FIX_KEYS.get("mix_stream") is str and '"mix_stream"' in Path(fa.__file__).read_text(),
          "[3] mix_stream is a launcher-fix key the base-Moshi renderer writes")  # fmt: skip


def check_mutants() -> None:
    mutants = [
        (mtd, "_row_stream", "(int(seed), corpus_tag, i)", "(int(seed), corpus_tag, i, rank)", "rank in key"),
        (REAL_CORPUS, "index_stream", "[*pass_key, e])).permutation", "[*pass_key])).permutation", "no pass in key"),
        (mtd, "_row_stream", "[int(seed), choice_tag]", "[int(seed), choice_tag, rank]", "choice per rank"),
    ]
    for owner, name, old, new, what in mutants:
        with source_mutant(owner, name, old, new):
            ok = all(per_corpus_ok(w)[0] for w in (2, 3, 4))
        check(not ok, f"[4] CAN FAIL: mutant {what} -> [1] fails")


if __name__ == "__main__":
    check_loader()
    check_wiring()
    check_mutants()
    if FAILS:
        print(f"\nFAILED ({len(FAILS)}):\n  " + "\n  ".join(FAILS))
        sys.exit(1)
    print("\nALL CHECKS PASSED")

"""Guard: ``evalstats.py pair`` / ``spj2`` print the paired numbers of the shared statistics, from any python.

Drives the real CLI as a subprocess in a sandbox setup root (``settings.py``, ``recipe/``, ``analysis/evalstats.py``
and ``recipe/speech_llm/full_duplex/common/scoring/spj2_stats.py`` copied from the real files, fixture ``output/``),
with no ``CUDA_HOME``, no ``PYTHONPATH`` and no sisyphus on the path (``python -I``):

  1. PAIR: n, both accuracies, delta (later - first, points), b/c and the exact McNemar p equal an independent count
     over the fixture (A right on 0..9, B on 3..15 of 20: b/c 3/6, +15 points, p from ``math.comb``).
  2. RELEASED: the tag ``released`` is ``evalstats.RELEASED["knowledge"]``; the label ``released`` reads the spj2 rows
     labelled ``base``.
  3. SHORT ARM: an arm that lost a row is refused (nonzero exit, "different items"); ``--common`` pairs the rest (n=19).
  4. SPJ2 (reference first, delta = label - reference): per metric the means and the paired delta;
     scores chosen so the formula shows: adherence 4 and 2 -> 3,
     coherence 4, responsiveness 5 vs all 3 -> overall 4.00 (+1.00), adherence +0.00, coherence +1.00, responsiveness
     +2.00. A failed row and a row of another label do not count.
  5. ONE IMPLEMENTATION: ``evalstats.spj2_paired_delta`` returns ``spj2_stats.paired_nested_bootstrap``'s numbers on
     noisy scores; no second definition of the spj2 statistics in ``evalstats`` or ``selfplay_bench``, which imports
     them from ``spj2_stats`` (the table keeps the same intervals).

``--mutant M`` (exits nonzero when the mutant is caught): ``delta_sign``, ``bc_swap``, ``mcnemar_one_sided``,
``released_spj2``, ``spj2_sign``, ``unweighted_means``, ``common_rekey``, ``repeated_question``,
``own_overall``, ``selfplay_import``, ``failed_rows_counted``.

Setup venv (numpy), CPU, ~10 s, from the setup root or a worktree view::

    .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/benchmarks/check_evalstats_cli.py \\
        [--mutant M]
"""

import argparse
import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SETUP = Path(os.getcwd())
FD = SETUP / "recipe" / "speech_llm" / "full_duplex"
ES_SRC = (FD / "analysis" / "evalstats.py").read_text()
ST_SRC = (FD / "common" / "scoring" / "spj2_stats.py").read_text()
SB_SRC = (SETUP / "recipe/i6_experiments/users/dorian_koch/speech_llm/selfplay_bench.py").read_text()
sys.path.insert(0, str(FD / "analysis"))
sys.path.insert(0, str(FD.parents[1]))  # speech_llm's parent

#: (file, old, new): the source of one mutant, ``old`` exactly once
MUTANTS = {
    "delta_sign": ("es", "d = paired_boot(o, a, n=4000, seed=0)", "d = paired_boot(a, o, n=4000, seed=0)"),
    "bc_swap": ("es", "b, c, n = discordant(a, o)", "c, b, n = discordant(a, o)"),
    "mcnemar_one_sided": ("es", "return min(1.0, 2 * tail)", "return min(1.0, tail)"),
    "unweighted_means": ("es", "paired_means(sl[m], sr[m], args.stats_version)", "paired_means(sl[m], sr[m], 1)"),
    "common_rekey": ("es", "if positional(rows_first) == positional(rows_other):", "if True:"),
    "repeated_question": ("es", "if len(keyed) != len(rows):", "if False:"),
    "spj2_sign": ("es", "spj2_paired_delta(sl[m], sr[m],", "spj2_paired_delta(sr[m], sl[m],"),
    "released_spj2": ("es", '"spj2": "base"', '"spj2": "base_x"'),
    "own_overall": ("st", 'adh + scores["coherence"]', 'scores["adherence_a"] + scores["coherence"]'),
    "selfplay_import": (
        "es",
        "    from speech_llm.full_duplex.common.scoring import spj2_stats\n",
        "    from speech_llm.full_duplex import selfplay_bench as spj2_stats\n",
    ),
    "failed_rows_counted": ("st", 'if r.get("judged"):', "if True:"),
}

FAILS = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def knowledge_rows(right: set, skip: set = frozenset(), indexed: bool = True, same_question: set = frozenset()) -> list:
    """Benchmark rows 0..19 (``right`` correct, ``skip`` lost); ``indexed=False`` drops the ``index`` field (old files);
    the rows of ``same_question`` share one question text."""
    rows = []
    for i in range(20):
        if i in skip:
            continue
        row = {"question": "same" if i in same_question else f"q{i}", "reference": "a", "transcription": "words"}
        rows.append({**({"index": i} if indexed else {}), **row, "binary_correct": int(i in right)})
    return rows


def spj2_row(label: str, scen: str, rep: int, a: int, b: int, coh: int, resp: int, judged: bool = True) -> dict:
    j = {
        m: {"score": s}
        for m, s in zip(("adherence_a", "adherence_b", "coherence", "responsiveness"), (a, b, coh, resp))
    }
    return {"label": label, "id": f"spj2:topic:{scen}#r{rep}", "scenario": scen, "replicate": rep,
            "judged": j if judged else None, "error": None if judged else "judge failed"}  # fmt: skip


def build_sandbox(root: Path, mutant: str | None) -> None:
    sources = {"es": ES_SRC, "st": ST_SRC}
    if mutant:
        which, old, new = MUTANTS[mutant]
        assert sources[which].count(old) == 1, f"mutant {mutant}: anchor not unique"
        sources[which] = sources[which].replace(old, new)
    (root / "settings.py").write_text("")
    (root / "analysis").mkdir()
    (root / "analysis" / "evalstats.py").write_text(sources["es"])
    (root / "recipe" / "speech_llm" / "full_duplex" / "common" / "scoring").mkdir(parents=True)
    (root / "recipe" / "speech_llm" / "full_duplex" / "common" / "scoring" / "spj2_stats.py").write_text(sources["st"])
    import evalstats as real

    bench = root / "output" / "benchmark" / "llm_judge-parakeet_v3" / "n20"
    write_jsonl(bench / "arm_a" / "eval_results", knowledge_rows(set(range(10))))
    write_jsonl(bench / "arm_b" / "eval_results", knowledge_rows(set(range(3, 16))))
    write_jsonl(bench / "arm_short" / "eval_results", knowledge_rows(set(range(3, 16)), skip={5}))
    # old files without ``index``: complete arm keyed by position, the short one by question text
    write_jsonl(bench / "old_full" / "eval_results", knowledge_rows(set(range(10)), indexed=False))
    write_jsonl(bench / "old_short" / "eval_results", knowledge_rows(set(range(3, 16)), skip={5}, indexed=False))
    dup = {3, 7}
    write_jsonl(bench / "dup_full" / "eval_results", knowledge_rows(set(range(10)), indexed=False, same_question=dup))
    write_jsonl(bench / "dup_short" / "eval_results", knowledge_rows(set(), skip={5}, indexed=False, same_question=dup))
    write_jsonl(bench / real.RELEASED["knowledge"] / "eval_results", knowledge_rows(set(range(10))))
    judge = root / "output" / "persona" / "spj2" / "judge"
    scen = [f"s{i}" for i in range(6)]
    base = [spj2_row("base", s, r, 3, 3, 3, 3) for s in scen for r in range(2)]
    x = [spj2_row("arm_x", s, r, 4, 2, 4, 5) for s in scen for r in range(2)]
    x += [spj2_row("arm_x", "s0", 2, 1, 1, 1, 1, judged=False), spj2_row("other", "s0", 3, 1, 1, 1, 1)]
    # unequal replicate counts: ref s0 x1, s1 x1 (score 3); label s0 x1 (score 1), s1 x3 (score 5)
    ref_w = [spj2_row("ref_w", s, 0, 3, 3, 3, 3) for s in ("s0", "s1")]
    lab_w = [spj2_row("lab_w", "s0", 0, 1, 1, 1, 1)] + [spj2_row("lab_w", "s1", r, 5, 5, 5, 5) for r in range(3)]
    write_jsonl(judge / "ref_w_rows.jsonl", ref_w)
    write_jsonl(judge / "lab_w_rows.jsonl", lab_w)
    write_jsonl(judge / "base_rows.jsonl", base)
    write_jsonl(judge / "arm_x_rows.jsonl", x)


def cli(root: Path, *args: str) -> tuple[int, str, str]:
    """The CLI's (exit code, stdout, stderr) with no CUDA_HOME / PYTHONPATH, isolated mode."""
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(root)}
    r = subprocess.run(
        [sys.executable, "-I", str(root / "analysis" / "evalstats.py"), *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    return r.returncode, r.stdout, r.stderr


NUM = r"([+-]?[\d.]+)"
PAIR = re.compile(
    rf"n=(\d+)\s+acc {NUM} vs {NUM}\s+delta {NUM} \[{NUM}, {NUM}\]\*?\s+b/c (\d+)/(\d+)\s+p ([\d.e+-]+)\s+(\S+)"
)
SPJ2 = re.compile(rf"(\w+)\s+ref {NUM}\s+label {NUM}\s+delta {NUM} \[{NUM}, {NUM}\]")


def binom_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p, counted here (not by evalstats)."""
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def run_checks(root: Path) -> None:
    import evalstats as real

    A, B = set(range(10)), set(range(3, 16))
    exp_b, exp_c = len(A - B), len(B - A)
    rc, out, err = cli(root, "pair", "arm_a", "arm_b", "--n", "20")
    m = PAIR.search(out)
    ok = rc == 0 and m is not None
    if ok:
        n, acc_a, acc_b, delta, lo, hi, b, c, p, tag = m.groups()
        got = (int(n), float(acc_a), float(acc_b), float(delta), int(b), int(c), tag)
        ok = got == (20, 50.0, 65.0, 15.0, exp_b, exp_c, "arm_b")
        ok = ok and abs(float(p) - binom_p(exp_b, exp_c)) < 5e-4 and float(lo) < 15.0 < float(hi)
    check(
        ok,
        f"1 pair: 50.0 vs 65.0, +15.0, b/c {exp_b}/{exp_c}, p {binom_p(exp_b, exp_c):.3f} (rc {rc}: {out[-120:]!r})",
    )

    rc, out, err = cli(root, "pair", "released", "arm_b", "--n", "20")
    m = PAIR.search(out)
    check(rc == 0 and m is not None and m.group(10) == "arm_b" and m.group(2) == "50.0", "2a pair: `released` tag")
    rc, out, err = cli(root, "spj2", "released", "arm_x")
    check(
        rc == 0 and "overall" in out, f"2b spj2: the label `released` reads the `base` rows (rc {rc}: {err[-300:]!r})"
    )

    rc, out, err = cli(root, "pair", "arm_a", "arm_short", "--n", "20")
    check(rc != 0 and "different items" in err, "3a an arm that lost a row is refused")
    rc, out, err = cli(root, "pair", "arm_a", "arm_short", "--n", "20", "--common")
    m = PAIR.search(out)
    check(rc == 0 and m is not None and m.group(1) == "19", "3b --common pairs the 19 shared items")
    rc, out, err = cli(root, "pair", "old_full", "old_short", "--n", "20", "--common")
    m = PAIR.search(out)
    check(
        rc == 0 and m is not None and m.group(1) == "19" and "Traceback" not in err,
        f"3c --common on index-less files (position vs question keys) pairs the 19 (rc {rc}: {err[-200:]!r})",
    )
    rc, out, err = cli(root, "pair", "dup_full", "dup_short", "--n", "20", "--common")
    check(
        rc != 0 and "repeated question" in err and "Traceback" not in err,
        f"3d a repeated question text is refused, never mispaired (rc {rc}: {err[-160:]!r})",
    )

    rc, out, err = cli(root, "spj2", "base", "arm_x")
    got = {m.group(1): tuple(float(v) for v in m.groups()[1:]) for m in SPJ2.finditer(out)}
    want = {"overall": (3, 4, 1), "adherence": (3, 3, 0), "coherence": (3, 4, 1), "responsiveness": (3, 5, 2)}
    ok = rc == 0 and set(got) == set(want)
    ok = ok and all(got[k][:3] == tuple(map(float, want[k])) and got[k][2] == got[k][3] == got[k][4] for k in want)
    ok = ok and all(abs((v[1] - v[0]) - v[2]) < 0.006 for v in got.values())  # label - ref == delta
    check(
        ok, f"4 spj2: overall +1.00, adherence +0.00, coherence +1.00, responsiveness +2.00 (rc {rc}: {out[-250:]!r})"
    )

    # replicate-weighted (stats_version 2): label mean (1 + 3 * 5) / 4 = 4.00, not the mean of scenario means 3.00
    rc, out, err = cli(root, "spj2", "ref_w", "lab_w", "--stats-version", "2")
    got = {m.group(1): tuple(float(v) for v in m.groups()[1:4]) for m in SPJ2.finditer(out)}
    ok = rc == 0 and bool(got) and all(v == (3.0, 4.0, 1.0) for v in got.values())
    check(
        ok, f"4b spj2 --stats-version 2: means 3.00 / 4.00 (replicate-weighted), delta +1.00 (rc {rc}: {out[-200:]!r})"
    )

    import speech_llm.full_duplex.common.scoring.spj2_stats as st

    noisy_a = {f"s{i}": [1.0 + (i * 7) % 5, 2.0 + (i * 3) % 4] for i in range(8)}
    noisy_b = {f"s{i}": [2.0 + (i * 5) % 3, 1.0 + i % 4] for i in range(8)}
    same = real.spj2_paired_delta(noisy_a, noisy_b, n_boot=500) == st.paired_nested_bootstrap(
        noisy_a, noisy_b, n_boot=500
    )
    names = {
        "derived_scores",
        "by_prompt_scores",
        "nested_bootstrap",
        "paired_nested_bootstrap",
        "paired_means",
        "_draw_means",
    }
    tree = ast.parse(SB_SRC)
    defined = {n.name for t in (ES_SRC, SB_SRC) for n in ast.walk(ast.parse(t)) if isinstance(n, ast.FunctionDef)}
    froms = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and (n.module or "").endswith("spj2_stats")]
    imported = {a.name for n in froms for a in n.names}
    one = same and not (defined & names) and names - {"_draw_means", "paired_means"} <= imported
    check(one, "5 one implementation: evalstats delegates, selfplay_bench imports, no second definition")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    mutant = ap.parse_args().mutant
    with tempfile.TemporaryDirectory(prefix="check_evalstats_cli_") as tmp:
        build_sandbox(Path(tmp), mutant)
        run_checks(Path(tmp))
    print(f"{'MUTANT ' + mutant + ' ' if mutant else ''}{len(FAILS)} failed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

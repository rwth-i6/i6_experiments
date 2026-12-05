"""Guard: knowledge comparisons pair the same reference rows, or refuse.

A missing clip used to vanish silently: the ASR workers leave it out, the grader dropped the row ``index``, and
evalstats paired arms by ``"<question>#<k>"`` (k-th occurrence of the text). An arm that lost the first of two
identical question texts then paired its second one with the other arm's first: a different reference answer.
Drives the real grader row builder (``knowledge_benchmark.eval_result_row``, both graders) and the real
``evalstats`` (``normalise_rows`` / ``discordant`` / ``paired_boot``) on a fixture with a duplicated question:

  1. graded rows carry the reference ``index``;
  2. the arm that lost row 3 is reported short on stderr;
  3. ``discordant`` / ``paired_boot(strict=True)`` refuse the two arms (different items);
  4. paired over the common items knowingly (``strict=False``), every pair has the same reference;
  5. an old complete index-less file (position qids) pairs with a new complete one, item for item.

Before the fix (no ``eval_result_row``: the old grader's row literal is used) 1-4 fail.

Run from the setup root:
    .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/knowledge/check_knowledge_pairing.py
"""

import contextlib
import io
import os
import sys

SETUP = os.getcwd()
sys.path[:0] = [f"{SETUP}/recipe", f"{SETUP}/recipe/sisyphus", f"{SETUP}/recipe/speech_llm/full_duplex/analysis_tools"]

import evalstats as es  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import knowledge_benchmark as kb  # noqa: E402


def old_grader_row(r, *, binary, quality, reasoning):
    """The grader's row before 2026-11-27 (no index): what this guard must catch."""
    return {"question": r["question"], "reference": r["answer"], "transcription": r["transcription"],
            "category": "x", "binary_correct": binary, "quality_score": quality, "reasoning": reasoning}  # fmt: skip


row_of = getattr(kb, "eval_result_row", old_grader_row)
N = 10
REF = [{"index": i, "question": f"q{i}", "answer": f"a{i}", "aliases": []} for i in range(N)]
REF[3]["question"] = REF[7]["question"] = "Which river?"  # same text, different answers
REF[3]["answer"], REF[7]["answer"] = "Rhine", "Danube"


def graded(keep, correct):
    """An arm's eval rows: the ASR rows it kept (workers write ``index``), graded ``correct(i)``."""
    return [row_of({**REF[i], "transcription": "x"}, binary=int(correct(i)), quality=1, reasoning="")
            for i in range(N) if i in keep]  # fmt: skip


FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


a = graded(set(range(N)), lambda i: i % 2)
b = graded(set(range(N)) - {3}, lambda i: i % 3 == 0)
check(all("index" in r for r in a + b), "1 graded rows carry the reference index")

err = io.StringIO()
with contextlib.redirect_stderr(err):
    kw = {"expected_n": N} if "expected_n" in es.normalise_rows.__code__.co_varnames else {}
    ra, rb = es.normalise_rows(a, label="arm_a", **kw), es.normalise_rows(b, label="arm_b", **kw)
check("arm_b" in err.getvalue() and "expected" in err.getvalue(), "2 the arm that lost a row is reported short")

ca, cb = {r["qid"]: r["correct"] for r in ra}, {r["qid"]: r["correct"] for r in rb}
for name, fn in (("discordant", lambda: es.discordant(ca, cb)),
                 ("paired_boot(strict=True)", lambda: es.paired_boot(ca, cb, strict=True))):  # fmt: skip
    try:
        fn()
        refused = False
    except ValueError:
        refused = True
    except TypeError:  # the old paired_boot has no strict
        refused = False
    check(refused, f"3 {name} refuses arms over different items")

ref_a, ref_b = {r["qid"]: r["reference"] for r in ra}, {r["qid"]: r["reference"] for r in rb}
common = set(ref_a) & set(ref_b)
bad = sorted(q for q in common if ref_a[q] != ref_b[q])
check(
    len(common) == N - 1 and not bad,
    f"4 the common items pair the same reference ({len(common)} common, mispaired {bad})",
)

if "expected_n" in es.normalise_rows.__code__.co_varnames:
    old = [{k: v for k, v in r.items() if k != "index"} for r in a]
    ro = es.normalise_rows(old, label="old_complete", expected_n=N)
    same = [r["qid"] for r in ro] == [r["qid"] for r in ra] and [r["reference"] for r in ro] == [
        r["reference"] for r in ra
    ]
    check(same, "5 an old complete index-less file pairs item for item with a new one (position = index)")
    b0, c0, n0 = es.discordant({r["qid"]: r["correct"] for r in ro}, ca)
    check((b0, c0, n0) == (0, 0, N), f"5b and its McNemar runs over all {N} items")
else:
    check(False, "5 old index-less files: no expected_n in normalise_rows")

if FAILS:
    sys.exit(f"{len(FAILS)} FAIL")
print("ALL PASS")

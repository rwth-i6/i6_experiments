"""Guard: ONE Seamless-transcript parser (``full_duplex/data/transcript_util.py``) for
``moshi_family/rl/data/seamless_corpus.py`` and ``separation/benchmark_main.py`` (external-review refactor #10,
2026-12-01).

  [1] PARITY: the verbatim pre-refactor ``utterances_from_transcript`` (the OLD copy below) against the shared one, on
      4,000 seeded random transcript objects: missing / non-numeric / None / string-number / reversed / equal times,
      non-string text, a ``None`` or empty list, extra keys. Output lists must be equal.
  [2] SINGLE: neither ``seamless_corpus.py`` nor ``benchmark_main.py`` defines it; both import ``transcript_util``
      (AST); ``seamless_corpus.utterances_from_transcript`` IS the shared function. CAN FAIL: a re-added copy, and a
      parser that stops skipping ``end <= start`` lines, are caught.

    ./hpc-venv.py --cluster i6-rz moshi_family --sh 'cd <setup root> && PYTHONPATH=recipe python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/benchmarks/check_transcript_util.py'
"""

import ast
import random
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
FD = SETUP / "recipe" / "speech_llm" / "full_duplex"
sys.path.insert(0, str(FD.parents[1]))  # speech_llm's parent
from speech_llm.full_duplex.data import transcript_util  # noqa: E402

FAILURES: list[str] = []


def check(cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        FAILURES.append(msg)


KEY = "metadata:transcript"


def OLD(obj):  # verbatim: seamless_corpus.py / evaluations/separation/benchmark_main.py before the refactor
    out = []
    for utt in obj.get(KEY, []) or []:
        try:
            s = float(utt["start"])
            e = float(utt["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if e <= s:
            continue
        out.append((s, e, str(utt.get("transcript", "") or "")))
    return out


def random_obj(rng):
    junk = [None, "x", "1.5", 3, 2.5, [], {}, float("nan"), "", True]
    utts = []
    for _ in range(rng.randint(0, 8)):
        u = {}
        for k in ("start", "end", "transcript", "words"):
            if rng.random() < 0.85:
                u[k] = (
                    rng.choice(junk)
                    if rng.random() < 0.25
                    else (round(rng.uniform(0, 30), 1) if k != "transcript" else rng.choice(["hi", "", None, 7]))
                )
        utts.append(u)
    r = rng.random()
    if r < 0.05:
        return {KEY: None}
    if r < 0.1:
        return {}
    return {KEY: utts}


def new_ok(fn, objs):
    return all(fn(o) == OLD(o) or (repr(fn(o)) == repr(OLD(o))) for o in objs)  # repr: nan != nan


def function_defs(path):
    return {n.name for n in ast.walk(ast.parse(Path(path).read_text())) if isinstance(n, ast.FunctionDef)}


def imports_util(src):
    return any(
        isinstance(n, ast.ImportFrom) and (n.module or "").endswith("transcript_util") for n in ast.walk(ast.parse(src))
    )


rng = random.Random(0)
objs = [random_obj(rng) for _ in range(4000)]
print("[1] parity with the pre-refactor copy")
check(new_ok(transcript_util.utterances_from_transcript, objs), "4000 random objects: identical")
check(sum(bool(OLD(o)) for o in objs) > 1500, "...and most are non-trivial")


def mutant(obj):  # no longer skips end <= start
    return [
        (s, e, t)
        for s, e, t in [
            (float(u["start"]), float(u["end"]), str(u.get("transcript", "") or ""))
            for u in obj.get(KEY, []) or []
            if isinstance(u, dict)
            and "start" in u
            and "end" in u
            and isinstance(u["start"], (int, float))
            and isinstance(u["end"], (int, float))
        ]
    ]


check(not new_ok(mutant, objs), "CAN FAIL: a parser that keeps end <= start differs")

print("[2] one definition")
for rel in ("moshi_family/rl/legacy/data/seamless_corpus.py", "evaluations/separation/benchmark_main.py"):
    src = (FD / rel).read_text()
    check("utterances_from_transcript" not in function_defs(FD / rel), f"{rel}: does not define it")
    check(imports_util(src), f"{rel}: imports transcript_util")
check("utterances_from_transcript" in function_defs(FD / "data" / "transcript_util.py"), "transcript_util defines it")
copy = "def utterances_from_transcript(obj):\n    return []\n"
check(
    "utterances_from_transcript" in {n.name for n in ast.parse(copy).body if isinstance(n, ast.FunctionDef)},
    "CAN FAIL: the detector flags a re-added copy",
)
try:
    import speech_llm.full_duplex.moshi_family.rl.legacy.data.seamless_corpus as SC

    check(
        SC.utterances_from_transcript is transcript_util.utterances_from_transcript,
        "seamless_corpus uses the shared function",
    )
    check(SC.TRANSCRIPT_KEY == KEY, "TRANSCRIPT_KEY re-exported")
except ImportError as e:  # the real caller needs the moshi_family venv
    check(False, f"import seamless_corpus: {e!r}")

if FAILURES:
    print(f"\nFAILED ({len(FAILURES)})")
    sys.exit(1)
print("\ncheck_transcript_util: all passed")

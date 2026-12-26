"""Guard: the self-play benchmark judge and the RL self-play reward share ONE two-channel transcript builder and ONE
judge-reply parser (``common/scoring/dialogue_text.py``; external-review refactor #6, exact copies only, 2026-12-01).

  [1] PARITY with the verbatim pre-refactor copies (``OLD_*`` below: ``selfplay_judge.two_sided_transcript`` and
      ``selfplay_bench.parse_judge_reply``; the RL copies were identical to them): 3,000 seeded random word lists for
      the transcript (ties, out-of-window onsets, int/str/float fields, empty channels, several gaps) and 3,000
      random judge replies (valid, wrapped in prose, wrong score types, bool, float, string, missing metric, empty or
      long reason, no braces, broken JSON, non-dict top level): equal output or the same exception type and message.
  [2] SINGLE: none of ``selfplay_judge.py``, ``selfplay_bench.py``, the RL reward's
      ``selfplay/{transcript,reward}.py`` defines
      ``two_sided_transcript`` / ``EMPTY_TRANSCRIPT`` / a reply-parser body; each imports ``dialogue_text`` (AST).
      CAN FAIL: a mutant parser (accepts a float score) and a mutant transcript (orders by ``who`` first) differ
      from the old copies on the random inputs, and re-added copies are flagged.

    ./hpc-venv.py --cluster i6-rz moshi_family --sh 'cd <setup root> && python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/selfplay_bench/check_dialogue_text.py'
"""

import ast
import json
import random
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
FD = SETUP / "recipe" / "speech_llm" / "full_duplex"
I6 = SETUP / "recipe" / "i6_experiments" / "users" / "dorian_koch" / "speech_llm"
sys.path.insert(0, str(FD.parents[1]))  # speech_llm's parent
from speech_llm.full_duplex.common.scoring import dialogue_text  # noqa: E402

FAILURES: list[str] = []
METRICS = ["adherence_a", "adherence_b", "coherence", "responsiveness"]
REASON_CHARS = 40
OLD_EMPTY = "(no words were recognised on either channel)"


def check(cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        FAILURES.append(msg)


# ---- verbatim pre-refactor copies ---------------------------------------------------------------------------------
def OLD_two_sided_transcript(words_a, words_b, dur, gap=1.5):
    utts = []
    for who, ws in (("A", words_a), ("B", words_b)):
        cur = None
        for w in sorted((w for w in ws if 0 <= float(w["start"]) < dur), key=lambda w: float(w["start"])):
            s, e = float(w["start"]), float(w["end"])
            if cur and s - cur["end"] < gap:
                cur["words"].append(str(w["text"]))
                cur["end"] = e
            else:
                cur = {"who": who, "start": s, "end": e, "words": [str(w["text"])]}
                utts.append(cur)
    utts.sort(key=lambda u: (u["start"], u["who"]))
    if not utts:
        return OLD_EMPTY
    return "\n".join(f"[{u['start']:.1f}] {u['who']}: {' '.join(u['words'])}" for u in utts)


def OLD_parse(raw, metrics, reason_chars):
    raw = (raw or "").strip()
    i, j = raw.find("{"), raw.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("no JSON object in the reply")
    d = json.loads(raw[i : j + 1])
    out = {}
    for m in metrics:
        item = d.get(m) if isinstance(d, dict) else None
        if not isinstance(item, dict):
            raise ValueError(f"{m}: missing")
        s = item.get("score")
        if isinstance(s, bool) or not isinstance(s, int) or s not in (1, 2, 3, 4, 5):
            raise ValueError(f"{m}: score {s!r}")
        reason = " ".join(str(item.get("reason") or "").split())
        if not reason:
            raise ValueError(f"{m}: empty reason")
        out[m] = {"score": s, "reason": reason[:reason_chars]}
    return out


# ---- mutants ---------------------------------------------------------------------------------------------------
def MUT_parse(raw, metrics, reason_chars):  # accepts a float score
    return OLD_parse(raw.replace(".0,", ","), metrics, reason_chars)


def MUT_transcript(words_a, words_b, dur, gap=1.5):  # ties broken by channel B first
    txt = OLD_two_sided_transcript(words_a, words_b, dur, gap)
    return "\n".join(sorted(txt.split("\n"), key=lambda ln: (ln[: ln.index("]")], -ord(ln[ln.index("] ") + 2]))))


# ---- random inputs ---------------------------------------------------------------------------------------------
def rand_words(rng):
    out = []
    for _ in range(rng.randint(0, 12)):
        s = rng.choice([round(rng.uniform(-1, 70), 1), rng.randint(0, 60), str(round(rng.uniform(0, 60), 1))])
        e = float(s) + rng.uniform(0.05, 1.0)
        out.append({"start": s, "end": rng.choice([e, str(e)]), "text": rng.choice(["hi", "{x}", 7, "a b", ""])})
    return out


def rand_reply(rng):
    ok = {m: {"score": rng.randint(1, 5), "reason": rng.choice(["fine", "  a   b\n c ", "x" * 80])} for m in METRICS}
    if rng.random() < 0.15:
        ok[rng.choice(METRICS)]["reason"] = rng.choice(["", None, "   "])
    bad = {"score": rng.choice([0, 6, 2.0, "3", True, None, 3.5]), "reason": "r"}
    d = dict(ok)
    if rng.random() < 0.25:
        d[rng.choice(METRICS)] = rng.choice([bad, "x", None, {"reason": "r"}])
    if rng.random() < 0.1:
        d.pop(rng.choice(METRICS))
    txt = json.dumps(d if rng.random() > 0.05 else [d])
    return rng.choice([txt] * 6 + ["think... " + txt + " done", txt[:-1], "no braces", "", None, "{" + "}", "x{}y"])


def outcome(fn, *a):
    try:
        return ("ok", fn(*a))
    except Exception as e:
        return (type(e).__name__, str(e))


rng = random.Random(0)
print("[1] parity with the pre-refactor copies")
cases = [
    (rand_words(rng), rand_words(rng), rng.choice([20.0, 60.0, 1e9]), rng.choice([0.5, 1.5, 3.0])) for _ in range(3000)
]
check(
    all(dialogue_text.two_sided_transcript(*c) == OLD_two_sided_transcript(*c) for c in cases),
    "two_sided_transcript: 3000 random cases identical",
)
check(sum(OLD_two_sided_transcript(*c) != OLD_EMPTY for c in cases) > 2000, "...and most are non-empty")
check(dialogue_text.EMPTY_TRANSCRIPT == OLD_EMPTY, "EMPTY_TRANSCRIPT unchanged")
replies = [rand_reply(rng) for _ in range(3000)]
new = [outcome(dialogue_text.parse_judge_reply, r, METRICS, REASON_CHARS) for r in replies]
old = [outcome(OLD_parse, r, METRICS, REASON_CHARS) for r in replies]
check(new == old, "parse_judge_reply: 3000 random replies: same result / same exception type and message")
check(
    sum(o[0] == "ok" for o in old) > 600 and sum(o[0] != "ok" for o in old) > 600,
    "...with both accepted and rejected replies",
)
mut = [outcome(MUT_parse, r, METRICS, REASON_CHARS) for r in replies]
check(mut != old, "CAN FAIL: a parser accepting float scores differs")
check(
    any(MUT_transcript(*c) != OLD_two_sided_transcript(*c) for c in cases),
    "CAN FAIL: a transcript with another tie order differs",
)

print("[2] one definition")
BANNED = {"two_sided_transcript", "parse_reply", "parse_judge_reply"}


def defs(src):
    return {n.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef)}


def parser_body(src):
    return "isinstance(s, bool) or not isinstance(s, int)" in src


for rel, allowed in (
    ("selfplay_judge.py", set()),
    ("selfplay_bench.py", {"parse_judge_reply"}),
    ("moshi_family/rl/rewards/selfplay/transcript.py", set()),
    ("moshi_family/rl/rewards/selfplay/reward.py", set()),
):
    p = (I6 if rel.startswith("selfplay_") and "/" not in rel else FD) / rel
    src = p.read_text()
    check(
        not (defs(src) & BANNED - allowed) and "EMPTY_TRANSCRIPT =" not in src,
        f"{rel}: no own transcript builder / EMPTY_TRANSCRIPT",
    )
    check(not parser_body(src), f"{rel}: no reply-parser body")
    check("dialogue_text" in src, f"{rel}: imports dialogue_text")
check(parser_body((FD / "common" / "scoring" / "dialogue_text.py").read_text()), "dialogue_text holds the parser body")
check(
    parser_body("if isinstance(s, bool) or not isinstance(s, int) or s not in (1,):\n    pass\n"),
    "CAN FAIL: a re-added parser body is flagged",
)
check(
    "two_sided_transcript" in defs("def two_sided_transcript(a):\n    return 1\n"),
    "CAN FAIL: a re-added transcript def is flagged",
)

if FAILURES:
    print(f"\nFAILED ({len(FAILURES)})")
    sys.exit(1)
print("\ncheck_dialogue_text: all passed")

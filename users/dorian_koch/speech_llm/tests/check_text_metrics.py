"""Guard: ONE word rule, WER, token-soup flag and Wilson core (``full_duplex/text_scoring.py``) behind the RL reward,
the evals and the analysis, with each caller's own conventions kept (external-review refactor #5, 2026-12-01).

  [1] PARITY with the verbatim pre-refactor copies (``OLD_*`` below), on seeded random inputs, through the REAL callers:
      ``aux_tasks.words`` / ``wer``, ``ppx_policy.is_garbled``, ``knowledge_reward.count_words``,
      ``eval_voice_codes.candidates`` (the inline regex), ``evalstats`` ``n_words`` / ``spoke`` / ``words`` / ``wer`` /
      ``is_garbled`` / ``wilson`` / ``wilson_hw``, ``forced_choice.wilson``, and the two sisyphus-bound ones
      (``moshirag_qa_bench._wilson``, ``instruct_prompts.n_words``) by AST. Wilson at n == 0: evalstats ``(nan, nan)``,
      forced_choice ``(0.0, 0.0)``, MRQA ``None``; evalstats clips to [0, 1], MRQA rounds to 4 decimals as a list.
      Floats compare by ``==`` (bit-identical), not by tolerance.
  [2] SINGLE: nobody but ``text_scoring`` defines ``count_words`` / ``words`` / ``wer`` / ``is_garbled`` /
      ``wilson_bounds`` or compiles the ``[A-Za-z0-9']+`` word pattern (AST over the callers and the recipe trees); the
      named wrappers only delegate. CAN FAIL: mutants of the shared functions differ from the old copies, and
      re-added copies are flagged.

    ./hpc-venv.py --cluster i6-rz moshi_family --sh 'cd <setup root> && python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_text_metrics.py'
"""

import ast
import glob
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
FD = SETUP / "recipe" / "speech_llm" / "full_duplex"
I6 = SETUP / "recipe" / "i6_experiments" / "users" / "dorian_koch" / "speech_llm"
sys.path[:0] = [str(FD), str(SETUP / "recipe")]
import text_scoring as TS  # noqa: E402

FAILURES: list[str] = []


def check(cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        FAILURES.append(msg)


# ---- verbatim pre-refactor copies ----------------------------------------------------------------------------------
OLD_WORD = re.compile(r"[A-Za-z0-9']+")
OLD_GARBLE = re.compile(r"[\\_{}|]{3,}")


def OLD_count_words(text):
    return len(OLD_WORD.findall(text or ""))


def OLD_words(text):
    return re.sub(r"[^a-z0-9' ]+", " ", (text or "").lower()).split()


def OLD_wer(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)] / max(1, len(ref))


def OLD_is_garbled(text):
    t = text or ""
    return "<0x" in t or any(len(w) > 22 for w in t.split()) or bool(OLD_GARBLE.search(t))


Z95 = 1.959963984540054


def OLD_wilson_evalstats(k, n, z=Z95):
    if not n:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def OLD_wilson_fc(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def OLD_wilson_mrqa(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


# ---- random inputs ---------------------------------------------------------------------------------------------
rng = random.Random(0)
ALPHA = [*"abcXYZ019 '.,-_{}|\\\n\t", "é", "я", "ご", "<0x9F>", "...", "--"]


def rand_text():
    if rng.random() < 0.08:
        return rng.choice([None, ""])
    t = "".join(rng.choice(ALPHA) for _ in range(rng.randint(0, 60)))
    if rng.random() < 0.1:
        t += "x" * rng.randint(20, 30)
    if rng.random() < 0.1:
        t += rng.choice(["___", "{}|", "\\\\\\"])
    return t


TEXTS = [rand_text() for _ in range(4000)]
LISTS = [(OLD_words(rand_text()), OLD_words(rand_text())) for _ in range(1500)]
KN = [(k, n) for n in [0, 1, 2, 3, 7, 10, 50, 100, 999, 1000] for k in sorted({0, 1, n // 2, max(n - 1, 0), n})] + [
    (rng.randint(0, 200), 200) for _ in range(200)
]
ZS = [None, 1.0, 1.96, 2.576]


def same(a, b):
    """== with nan == nan (bit-for-bit floats otherwise)."""
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


def load_by_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ast_fn(path, fname, ns):
    for n in ast.parse(Path(path).read_text()).body:
        if isinstance(n, ast.FunctionDef) and n.name == fname:
            exec(compile(ast.Module([n], []), str(path), "exec"), ns)
            return ns[fname]
    raise AssertionError(f"{path}: no def {fname}")


print("[1] parity with the pre-refactor copies, through the real callers")
check(
    all(TS.count_words(t) == OLD_count_words(t) for t in TEXTS) and sum(OLD_count_words(t) > 0 for t in TEXTS) > 3000,
    "text_scoring.count_words",
)
check(all(TS.words(t) == OLD_words(t) for t in TEXTS), "text_scoring.words")
check(
    all(TS.is_garbled(t) == OLD_is_garbled(t) for t in TEXTS) and 100 < sum(OLD_is_garbled(t) for t in TEXTS) < 3000,
    "text_scoring.is_garbled (both outcomes)",
)
check(all(TS.wer(a, b) == OLD_wer(a, b) for a, b in LISTS), "text_scoring.wer")

from moshi_family.rl import aux_tasks, forced_choice, knowledge_reward, ppx_policy  # noqa: E402

check(
    all(aux_tasks.words(t) == OLD_words(t) for t in TEXTS)
    and all(aux_tasks.wer(a, b) == OLD_wer(a, b) for a, b in LISTS),
    "aux_tasks.words / wer",
)
check(all(ppx_policy.is_garbled(t) == OLD_is_garbled(t) for t in TEXTS), "ppx_policy.is_garbled")
check(
    all(knowledge_reward.count_words(t) == OLD_count_words(t) for t in TEXTS)
    and knowledge_reward._WORD.pattern == OLD_WORD.pattern,
    "knowledge_reward.count_words / _WORD",
)
check(
    all(same(forced_choice.wilson(k, n), OLD_wilson_fc(k, n)) for k, n in KN)
    and forced_choice.wilson(0, 0) == (0.0, 0.0),
    "forced_choice.wilson (n == 0 -> (0.0, 0.0))",
)
check(
    all(same(forced_choice.wilson(k, n, z), OLD_wilson_fc(k, n, z)) for k, n in KN for z in ZS[1:]),
    "forced_choice.wilson, other z",
)

ES = load_by_path(
    SETUP / "recipe" / "speech_llm" / "full_duplex" / "analysis_tools" / "evalstats.py", "evalstats_under_test"
)
check(
    all(ES.n_words(t) == OLD_count_words(t) and ES.spoke(t) == (OLD_count_words(t) >= 1) for t in TEXTS),
    "evalstats.n_words / spoke",
)
check(
    all(ES.words(t) == OLD_words(t) and ES.is_garbled(t) == OLD_is_garbled(t) for t in TEXTS),
    "evalstats.words / is_garbled",
)
check(all(ES.wer(a, b) == OLD_wer(a, b) for a, b in LISTS), "evalstats.wer")
check(
    all(same(ES.wilson(k, n), OLD_wilson_evalstats(k, n)) for k, n in KN)
    and all(same(ES.wilson(k, n, z), OLD_wilson_evalstats(k, n, z)) for k, n in KN for z in ZS[1:]),
    "evalstats.wilson (clipped; n == 0 -> (nan, nan))",
)
check(
    math.isnan(ES.wilson(0, 0)[0])
    and all(
        same((ES.wilson_hw(k, n),), ((lambda lo_hi: (lo_hi[1] - lo_hi[0]) / 2)(OLD_wilson_evalstats(k, n)),))
        for k, n in KN
    ),
    "evalstats.wilson_hw",
)
try:
    ES.wer("ab", "ac")
    check(False, "evalstats.wer still refuses strings")
except AssertionError:
    check(True, "evalstats.wer still refuses strings")

ns = {"wilson_bounds": TS.wilson_bounds, "round": round}
mrqa = ast_fn(I6 / "moshirag_qa_bench.py", "_wilson", ns)
check(
    all(mrqa(k, n) == OLD_wilson_mrqa(k, n) for k, n in KN) and mrqa(3, 0) is None,
    "moshirag_qa_bench._wilson (n == 0 -> None; 4-decimal list)",
)

src = (I6 / "instruct_prompts.py").read_text()
check(
    "n_words = count_words" in src and "import count_words" in src,
    "instruct_prompts.n_words is text_scoring.count_words",
)
meta = [{"audio_length_s": 5.0, "text": t or "", "id": f"s_{i}"} for i, t in enumerate(TEXTS[:300])]
evc = load_by_path(FD / "moshi_family" / "eval_voice_codes.py", "evc_under_test")


def OLD_candidates(meta, *, min_sec, max_sec, min_wps):
    out = {}
    for r in meta:
        dur = float(r["audio_length_s"])
        words = len(re.findall(r"[A-Za-z0-9']+", str(r["text"])))
        if min_sec <= dur <= max_sec and words / dur >= min_wps:
            out.setdefault(str(r["id"]).split("_", 1)[0], []).append(str(r["id"]))
    return {s: sorted(v) for s, v in sorted(out.items())}


kw = dict(min_sec=1.0, max_sec=10.0, min_wps=1.0)
check(
    evc.candidates(meta, **kw) == OLD_candidates(meta, **kw) and evc.candidates(meta, **kw),
    "eval_voice_codes.candidates",
)

print("[1b] CAN FAIL: mutants of the shared functions differ from the old copies")
mut_wilson = lambda k, n, z=1.96: tuple(x + 1e-9 for x in TS.wilson_bounds(k, n, z))  # noqa: E731
check(any(not same(mut_wilson(k, n), OLD_wilson_fc(k, n)) for k, n in KN if n), "wilson_bounds off by 1e-9")
check(
    any(re.findall(r"[A-Za-z0-9]+", t or "") != OLD_WORD.findall(t or "") for t in TEXTS),
    "word regex without the apostrophe",
)
check(
    any(len(re.sub(r"[^a-z0-9 ]+", " ", (t or "").lower()).split()) != len(OLD_words(t)) for t in TEXTS),
    "words without the apostrophe",
)
check(
    any(("<0x" in (t or "") or any(len(w) > 23 for w in (t or "").split())) != OLD_is_garbled(t) for t in TEXTS),
    "is_garbled with a 23-char cut / no run rule",
)

print("[2] one definition")
OWN = {"count_words", "words", "wer", "is_garbled", "wilson_bounds", "n_words"}
WRAPPERS = {  # file -> the thin wrappers it may define (they delegate to text_scoring)
    "analysis_tools/evalstats.py": {"n_words", "words", "wer", "is_garbled"},
}


def defs(path):
    return {n.name for n in ast.walk(ast.parse(Path(path).read_text())) if isinstance(n, ast.FunctionDef)} & OWN


bad = []
for rel in (
    "moshi_family/rl/aux_tasks.py",
    "moshi_family/rl/ppx_policy.py",
    "moshi_family/rl/knowledge_reward.py",
    "moshi_family/rl/forced_choice.py",
    "moshi_family/eval_voice_codes.py",
    "analysis_tools/evalstats.py",
):
    extra = defs(FD / rel) - WRAPPERS.get(rel, set())
    bad += [f"{rel}: def {x}" for x in sorted(extra)]
for rel in ("instruct_prompts.py", "moshirag_qa_bench.py"):
    bad += [f"{rel}: def {x}" for x in sorted(defs(I6 / rel))]
check(not bad, f"no second definition of the shared functions ({bad})")
for rel in sorted(WRAPPERS):
    body = (FD / rel).read_text()
    check(body.count("_text_scoring().") >= 5, f"{rel}: its wrappers delegate to text_scoring")
LIT = "[A-Za-z0-9']+"


def compiles_word_pattern(src):
    """A call (``re.compile`` / ``re.findall`` / ...) whose first argument is the word-pattern literal."""
    return any(
        isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == LIT
        for n in ast.walk(ast.parse(src))
    )


pat_files = []
for root in (FD, I6):
    for p in glob.glob(str(root / "**" / "*.py"), recursive=True):
        if "/tests/" in p or "/old/" in p or Path(p).name == "text_scoring.py":
            continue
        try:
            if LIT in Path(p).read_text(errors="replace") and compiles_word_pattern(
                Path(p).read_text(errors="replace")
            ):
                pat_files.append(p)
        except SyntaxError:
            pass
check(not pat_files, f"nobody else compiles the word pattern ({[Path(p).name for p in pat_files]})")
check(
    compiles_word_pattern('import re\nW = re.compile(r"[A-Za-z0-9\']+")\n'),
    "CAN FAIL: a re-added word pattern is detected",
)
check(
    "_GARBLE_RUN" not in (FD / "moshi_family/rl/ppx_policy.py").read_text()
    and "_GARBLE_RUN" not in (FD / "analysis_tools/evalstats.py").read_text(),
    "no private garble pattern",
)
with tempfile.TemporaryDirectory() as _td:
    _tmp = Path(_td) / "copy.py"
    _tmp.write_text("def count_words(t):\n    return 0\n")
    check(defs(_tmp) == {"count_words"}, "CAN FAIL: a re-added def is detected by the scan")

print("[3] evalstats imported as a package, no setup tree (only the checkout's src/ on PYTHONPATH, cwd a scratch dir)")
PROBE = (
    "import json, math\n"
    "import speech_llm.full_duplex.analysis_tools.evalstats as es\n"
    "def j(x):\n"
    "    return [None if isinstance(v, float) and math.isnan(v) else v for v in x] if isinstance(x, tuple) else x\n"
    "print(json.dumps({'spoke': [es.spoke('hello'), es.spoke('...'), es.n_words(\"it's a 9-5\")],\n"
    "  'wilson': [j(es.wilson(1, 1)), j(es.wilson(3, 10)), j(es.wilson(0, 0))],\n"
    "  'wer': es.wer(['a', 'b', 'c'], ['a', 'x', 'c', 'd']), 'words': es.words('Hi, there! it\\'s 9'),\n"
    "  'garbled': [es.is_garbled('x' * 30), es.is_garbled('fine')]}))\n"
)
WANT = {
    "spoke": [True, False, OLD_count_words("it's a 9-5")],
    "wilson": [list(OLD_wilson_evalstats(1, 1)), list(OLD_wilson_evalstats(3, 10)), [None, None]],
    "wer": OLD_wer(["a", "b", "c"], ["a", "x", "c", "d"]),
    "words": OLD_words("Hi, there! it's 9"),
    "garbled": [OLD_is_garbled("x" * 30), OLD_is_garbled("fine")],
}


def run_probe(src_dir):
    with tempfile.TemporaryDirectory() as scratch:
        r = subprocess.run(
            [sys.executable, "-c", PROBE],
            cwd=scratch,
            env={"PYTHONPATH": str(src_dir), "PATH": os.environ.get("PATH", ""), "HOME": scratch},
            capture_output=True,
            text=True,
            check=False,
        )
    return (json.loads(r.stdout), "") if r.returncode == 0 else (None, r.stderr[-300:])


SRC = (SETUP / "recipe" / "speech_llm").resolve().parent  # the checkout's src/ (recipe/speech_llm links into it)
got, err = run_probe(SRC)
check(got == WANT, f"spoke / wilson / wer / words / is_garbled equal the old copies: {err or got}")
with tempfile.TemporaryDirectory() as td:  # a package tree whose evalstats lost the in-package fallback
    pkg = Path(td) / "speech_llm" / "full_duplex"
    (pkg / "analysis_tools").mkdir(parents=True)
    (Path(td) / "speech_llm" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    shutil.copy(FD / "text_scoring.py", pkg / "text_scoring.py")
    es_src = (FD / "analysis_tools" / "evalstats.py").read_text()
    anchor = "    from speech_llm.full_duplex import text_scoring\n"
    check(es_src.count(anchor) == 1, "the fallback line is where the mutant expects it")
    (pkg / "analysis_tools" / "evalstats.py").write_text(es_src)
    ok_copy, err_copy = run_probe(td)
    check(ok_copy == WANT, f"the same layout with the real evalstats works: {err_copy or ok_copy}")
    (pkg / "analysis_tools" / "evalstats.py").write_text(
        es_src.replace(anchor, "    raise ModuleNotFoundError('text_scoring')\n")
    )
    mut, err_mut = run_probe(td)
    check(
        mut is None and "ModuleNotFoundError" in err_mut,
        "CAN FAIL: without the in-package fallback the import chain breaks",
    )

if FAILURES:
    print(f"\nFAILED ({len(FAILURES)}): {FAILURES[:6]}")
    sys.exit(1)
print("\ncheck_text_metrics: all passed")

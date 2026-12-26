"""Guard: ONE word rule, WER, token-soup flag and Wilson core (``common/scoring/text_scoring.py``) behind the RL reward,
the evals and the analysis, with each caller's own conventions kept (external-review refactor #5, 2026-12-01).

  [1] PARITY with the verbatim pre-refactor copies (``OLD_*`` below), on seeded random inputs, through the REAL callers:
      ``aux_tasks.words`` / ``wer``, ``ppx_policy.is_garbled``, Haru's ``garbled`` (``byte_marker`` U+FFFD, the
      pre-2026-12-07 ``haru/rl.py`` copy), ``knowledge_reward.count_words``,
      ``eval_voice_codes.candidates`` (the inline regex), ``evalstats`` ``n_words`` / ``spoke`` / ``words`` / ``wer`` /
      ``is_garbled`` / ``wilson`` / ``wilson_hw``, ``forced_choice.wilson``, and the two sisyphus-bound ones
      (``moshirag_qa_bench._wilson``, ``instruct_prompts.n_words``) by AST. Wilson at n == 0: evalstats ``(nan, nan)``,
      forced_choice ``(0.0, 0.0)``, MRQA ``None``; evalstats clips to [0, 1], MRQA rounds to 4 decimals as a list.
      Floats compare by ``==`` (bit-identical), not by tolerance.
  [2b] evalstats (a single file synced next to ``read_benchmarks.py``, no recipe import at module level) carries its OWN
      copies of ``words`` / ``wer`` / ``n_words`` / ``wilson``, pinned to ``text_scoring`` by AST (wrapper differences
      excepted); its ``is_garbled`` loads ``text_scoring`` when called (as ``normalize``); [3] a copy of it runs alone
      in an empty dir with an empty PYTHONPATH and equals the old values; a module-level ``text_scoring`` import in it
      fails ([2b] and [3]).
  [2] SINGLE: nobody but ``text_scoring`` defines ``count_words`` / ``words`` / ``wer`` / ``is_garbled`` /
      ``wilson_bounds`` or compiles the ``[A-Za-z0-9']+`` word pattern (AST over the callers and the recipe trees); the
      ``evalstats.py`` is the one standalone exception ([2b]), without ``is_garbled``.
      CAN FAIL: mutants of the shared functions differ from the old copies, and re-added copies are flagged.

    ./hpc-venv.py --cluster i6-rz moshi_family --sh 'cd <setup root> && python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/benchmarks/check_text_metrics.py'
"""

import ast
import copy
import glob
import importlib.util
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
FD = SETUP / "recipe" / "speech_llm" / "full_duplex"
I6 = SETUP / "recipe" / "i6_experiments" / "users" / "dorian_koch" / "speech_llm"
sys.path[:0] = [str(FD), str(SETUP / "recipe")]
import speech_llm.full_duplex.common.scoring.text_scoring as TS  # noqa: E402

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


def OLD_haru_is_garbled(text):
    t = text or ""
    return "\ufffd" in t or any(len(w) > 22 for w in t.split()) or bool(OLD_GARBLE.search(t))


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

from speech_llm.full_duplex.moshi_family.rl.data import aux_tasks  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl import forced_choice  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rewards import knowledge_reward  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts import ppx_policy  # noqa: E402

check(
    all(aux_tasks.words(t) == OLD_words(t) for t in TEXTS)
    and all(aux_tasks.wer(a, b) == OLD_wer(a, b) for a, b in LISTS),
    "aux_tasks.words / wer",
)
check(all(ppx_policy.is_garbled(t) == OLD_is_garbled(t) for t in TEXTS), "ppx_policy.is_garbled")
check(
    all(ppx_policy.PpxRolloutGenerator.garbled(t) == OLD_is_garbled(t) for t in TEXTS),
    "PpxRolloutGenerator.garbled (the engine's flag)",
)
from speech_llm.full_duplex.internal_models.haru.rl import HaruRolloutGenerator, HaruSelfPlayGenerator  # noqa: E402

HARU_TEXTS = TEXTS + [t.replace("<0x9F>", "\ufffd") for t in TEXTS if t]
check(
    all(
        HaruRolloutGenerator.garbled(t) == HaruSelfPlayGenerator.garbled(t) == OLD_haru_is_garbled(t)
        for t in HARU_TEXTS
    )
    and 100 < sum(OLD_haru_is_garbled(t) for t in HARU_TEXTS) < 6000
    and any(OLD_haru_is_garbled(t) != OLD_is_garbled(t) for t in HARU_TEXTS),
    "Haru generators' garbled = the old Haru copy (U+FFFD marker; differs from the <0x marker on some texts)",
)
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

ES = load_by_path(SETUP / "recipe" / "speech_llm" / "full_duplex" / "analysis" / "evalstats.py", "evalstats_under_test")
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
evc = load_by_path(FD / "moshi_family" / "corpora" / "eval_voice_codes.py", "evc_under_test")


def OLD_candidates(meta, *, min_sec, max_sec, min_wps):
    out = {}
    for r in meta:
        dur = float(r["audio_length_s"])
        words = len(re.findall(r"[A-Za-z0-9']+", str(r["text"])))
        if min_sec <= dur <= max_sec and words / dur >= min_wps:
            out.setdefault(str(r["id"]).split("_", 1)[0], []).append(str(r["id"]))
    return {s: sorted(v) for s, v in sorted(out.items())}


kw = {"min_sec": 1.0, "max_sec": 10.0, "min_wps": 1.0}
check(
    evc.candidates(meta, **kw) == OLD_candidates(meta, **kw) and evc.candidates(meta, **kw),
    "eval_voice_codes.candidates",
)

print("[1b] CAN FAIL: mutants of the shared functions differ from the old copies")


def mut_wilson(k, n, z=1.96):
    return tuple(x + 1e-9 for x in TS.wilson_bounds(k, n, z))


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


def defs(path):
    return {n.name for n in ast.walk(ast.parse(Path(path).read_text())) if isinstance(n, ast.FunctionDef)} & OWN


bad = []
for rel in (
    "moshi_family/rl/data/aux_tasks.py",
    "moshi_family/rl/rollouts/ppx_policy.py",
    "moshi_family/rl/rollouts/ppx_selfplay.py",
    "internal_models/haru/rl.py",
    "moshi_family/rl/rewards/knowledge_reward.py",
    "moshi_family/rl/forced_choice.py",
    "moshi_family/corpora/eval_voice_codes.py",
):
    extra = defs(FD / rel)
    bad += [f"{rel}: def {x}" for x in sorted(extra)]
for rel in ("instruct_prompts.py", "moshirag_qa_bench.py"):
    bad += [f"{rel}: def {x}" for x in sorted(defs(I6 / rel))]
check(not bad, f"no second definition of the shared functions ({bad})")


def evalstats_own_garble(src):
    """evalstats' ``is_garbled`` does anything but return ``_text_scoring().is_garbled(text)``."""
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "is_garbled")
    body = fn.body[1:]  # docstring dropped
    want = ast.parse("return _text_scoring().is_garbled(text)").body
    return [ast.dump(x) for x in body] != [ast.dump(x) for x in want]


_es_src = (FD / "analysis" / "evalstats.py").read_text()
check(not evalstats_own_garble(_es_src), "evalstats.is_garbled is text_scoring's (no garble rule of its own)")
check(
    evalstats_own_garble(_es_src.replace("return _text_scoring().is_garbled(text)", 'return "<0x" in (text or "")')),
    "CAN FAIL: an own garble rule in evalstats is caught",
)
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
        # evalstats.py is a standalone file with its own pinned copy ([2b])
        if "/tests/" in p or "/old/" in p or Path(p).name in ("text_scoring.py", "evalstats.py"):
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
    "_GARBLE_RUN" not in (FD / "moshi_family/rl/rollouts/ppx_policy.py").read_text(),
    "no private garble pattern in ppx_policy",
)
with tempfile.TemporaryDirectory() as _td:
    _tmp = Path(_td) / "copy.py"
    _tmp.write_text("def count_words(t):\n    return 0\n")
    check(defs(_tmp) == {"count_words"}, "CAN FAIL: a re-added def is detected by the scan")

print(
    "[2b] evalstats carries its OWN copies (a standalone file: no recipe import); "
    "they are pinned to text_scoring by AST"
)


def _fn(tree, name):
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


def _norm(fn_node, rename, keep_asserts=False):
    """Signature + body of a function with the docstring, ``assert`` statements and names (``rename``) normalised."""
    fn_node = copy.deepcopy(fn_node)
    body = fn_node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
        body = body[1:]
    fn_node.body = [s for s in body if keep_asserts or not isinstance(s, ast.Assert)]
    for n in ast.walk(fn_node):
        if isinstance(n, ast.Name) and n.id in rename:
            n.id = rename[n.id]
        if isinstance(n, ast.arg):
            n.annotation = None  # type hints are not behaviour
            n.arg = rename.get(n.arg, n.arg)
    return ast.dump(ast.Module(body=fn_node.body, type_ignores=[])) + ast.dump(fn_node.args)


def _assign(tree, name):
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return ast.dump(n.value)
    return None


def _wilson_core(fn_node, rename):
    return [ast.dump(s.value) for s in map(lambda s: _renamed(s, rename), fn_node.body) if isinstance(s, ast.Assign)]


def _renamed(stmt, rename):
    stmt = copy.deepcopy(stmt)
    for n in ast.walk(stmt):
        if isinstance(n, ast.Name) and n.id in rename:
            n.id = rename[n.id]
    return stmt


def evalstats_pins(es_src):
    """What differs between evalstats' own copies and ``text_scoring``'s functions (the per-caller wrapper parts
    excepted: ``wer``'s string assert, ``wilson``'s n == 0 return and [0, 1] clip)."""
    es, ts = ast.parse(es_src), ast.parse((FD / "common" / "scoring" / "text_scoring.py").read_text())
    bad = []
    pairs = [("words", "words", {}), ("wer", "wer", {}),
             ("n_words", "count_words", {"reply": "text", "_WORD": "SPOKE_WORD"})]  # fmt: skip
    for e, t, rn in pairs:
        if _norm(_fn(es, e), rn) != _norm(_fn(ts, t), {}):
            bad.append(f"evalstats.{e} != text_scoring.{t}")
    if _assign(es, "_WORD") != _assign(ts, "SPOKE_WORD"):
        bad.append("evalstats._WORD != text_scoring.SPOKE_WORD")
    if _wilson_core(_fn(es, "wilson"), {"den": "d"}) != _wilson_core(_fn(ts, "wilson_bounds"), {}):
        bad.append("evalstats.wilson core != text_scoring.wilson_bounds")
    if any(
        (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[-1] == "text_scoring")
        or (isinstance(n, ast.Import) and any(a.name.split(".")[-1] == "text_scoring" for a in n.names))
        for n in es.body
    ):
        bad.append("evalstats imports text_scoring at module level")
    return bad


es_text = (FD / "analysis" / "evalstats.py").read_text()
check(not evalstats_pins(es_text), f"evalstats' copies equal text_scoring's functions ({evalstats_pins(es_text)})")
for label, old, new in (
    ("word regex", '_WORD = re.compile(r"[A-Za-z0-9\']+")', '_WORD = re.compile(r"[A-Za-z0-9]+")'),
    ("wer cost", "prev + (r != h)", "prev + 2 * (r != h)"),
    ("wilson term", "z * z / (4 * n * n)", "z * z / (4 * n)"),
):
    check(
        es_text.count(old) >= 1 and evalstats_pins(es_text.replace(old, new, 1)),
        f"CAN FAIL: a drifted copy ({label}) is caught",
    )
check(evalstats_pins("import text_scoring\n" + es_text), "CAN FAIL: a module-level text_scoring import is caught")

print("[3] evalstats runs ALONE: a copy in an empty scratch dir, empty PYTHONPATH, no recipe, no package")
PROBE = (
    "import json, math, sys\n"
    "sys.path.insert(0, '.')\n"
    "import evalstats as es\n"
    "def j(x):\n"
    "    return [None if isinstance(v, float) and math.isnan(v) else v for v in x] if isinstance(x, tuple) else x\n"
    "print(json.dumps({'spoke': [es.spoke('hello'), es.spoke('...'), es.n_words(\"it's a 9-5\")],\n"
    "  'wilson': [j(es.wilson(1, 1)), j(es.wilson(3, 10)), j(es.wilson(0, 0))],\n"
    "  'wer': es.wer(['a', 'b', 'c'], ['a', 'x', 'c', 'd']), 'words': es.words('Hi, there! it\\'s 9')}))\n"
)
WANT = {
    "spoke": [True, False, OLD_count_words("it's a 9-5")],
    "wilson": [list(OLD_wilson_evalstats(1, 1)), list(OLD_wilson_evalstats(3, 10)), [None, None]],
    "wer": OLD_wer(["a", "b", "c"], ["a", "x", "c", "d"]),
    "words": OLD_words("Hi, there! it's 9"),
}


def run_alone(src_text):
    with tempfile.TemporaryDirectory() as scratch:
        (Path(scratch) / "evalstats.py").write_text(src_text)
        r = subprocess.run(
            [sys.executable, "-c", PROBE],
            cwd=scratch,
            env={"PATH": os.environ.get("PATH", ""), "HOME": scratch},  # no PYTHONPATH
            capture_output=True,
            text=True,
            check=False,
        )
    return (json.loads(r.stdout), "") if r.returncode == 0 else (None, r.stderr[-300:])


got, err = run_alone(es_text)
check(got == WANT, f"spoke / wilson / wer / words equal the old values: {err or got}")
mut, err_mut = run_alone("import text_scoring\n" + es_text)
check(mut is None and "ModuleNotFoundError" in err_mut, "CAN FAIL: a text_scoring import in the copy breaks it")

if FAILURES:
    print(f"\nFAILED ({len(FAILURES)}): {FAILURES[:6]}")
    sys.exit(1)
print("\ncheck_text_metrics: all passed")

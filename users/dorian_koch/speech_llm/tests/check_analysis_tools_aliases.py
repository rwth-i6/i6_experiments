"""Guard: analysis tools name a job's output by its registered ``output/...`` alias, never by ``work/<Job>.<hash>``.

A hash in a tool's path string goes stale on any re-hash of that job (a ``__sis_version__`` bump, a code change) and keeps
the old job alive for cleanup (``prune_orphan_jobs`` keeps whatever ``analysis/*.py`` names): code audit 2026-10-29,
SCRIPTS-15. Scans every string constant (docstrings excepted: prose may name a job) in
``recipe/speech_llm/full_duplex/analysis_tools/**/*.py`` for ``<ClassName>.<12 alphanumerics>``; the class name may end in
a digit (``RLFinetuneV2.4NCmW1RjdKhL``). A file that deliberately keeps a hash is an ``ALLOWED`` entry (whole string
constant, with the reason).
``--mutant``: the pre-fix path string is injected into a scanned source -> must fail.
``--mutant old_regex``: the old pattern (a LETTER before the dot) -> the digit-ending canary goes unseen -> must fail.

Run from the setup root: ``.venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_analysis_tools_aliases.py [--mutant [old_regex]]``
"""

import ast
import glob
import re
import sys

ROOT = "recipe/speech_llm/full_duplex/analysis_tools"
HASHED = re.compile(r"[A-Z][A-Za-z0-9]*\.[A-Za-z0-9]{12}\b")
OLD_HASHED = re.compile(r"[A-Za-z]\.[A-Za-z0-9]{12}\b")
MUTANT = '"../work/x/ChatterboxSingleSpeakerInference.Gr2uW9IUdZwT/output/tts_output"'
CANARY = 'X = "RLFinetuneV2.4NCmW1RjdKhL"'
#: (file basename, whole string constant) -> why a hash is right there
ALLOWED = {
    ("bench_audio_export.py", "ChatterboxSingleSpeakerInference.Gr2uW9IUdZwT"): (
        "the replies of the judged runs were recorded against this TTS store and are paired with its questions by "
        "index; the alias can be re-pointed, so the exporter pins the store and refuses when the alias differs"
    ),
}


def offenders(source, name, pattern):
    tree = ast.parse(source)
    base = name.rsplit("/", 1)[-1]
    docs = {
        id(n.body[0].value)
        for n in ast.walk(tree)
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and n.body
        and isinstance(n.body[0], ast.Expr)
        and isinstance(n.body[0].value, ast.Constant)
    }
    return [
        f"{name}:{n.lineno}: {n.value[:90]!r}"
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and id(n) not in docs
        and pattern.search(n.value)
        and (base, n.value) not in ALLOWED
    ]


def main():
    mutant = "--mutant" in sys.argv
    old_regex = mutant and "old_regex" in sys.argv
    pattern = OLD_HASHED if old_regex else HASHED
    files = sorted(glob.glob(f"{ROOT}/**/*.py", recursive=True))
    assert files, f"no files under {ROOT}"
    bad = []
    for f in files:
        with open(f) as fh:
            src = fh.read()
        if mutant and not old_regex and f.endswith("bench_audio_export.py"):
            src += f"\nTTS = {MUTANT}\n"
        bad += offenders(src, f, pattern)
    # the scanner sees a hash in a plain string (also after a digit), ignores a docstring, and honours the allowlist
    for case in (f"X = {MUTANT}", CANARY):
        if not offenders(case, "canary.py", pattern):
            bad.append(f"scanner misses a hash string: {case}")
    assert not offenders('"""doc Foo.Gr2uW9IUdZwT"""\nX = 1', "d.py", pattern), "scanner flags a docstring"
    assert not offenders('X = "ChatterboxSingleSpeakerInference.Gr2uW9IUdZwT"', "bench_audio_export.py", pattern)
    for b in bad:
        print("FAIL", b)
    print(f"check_analysis_tools_aliases: {len(files)} files, {len(bad)} problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

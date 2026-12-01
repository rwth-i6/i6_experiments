"""Guard: analysis tools name a job's output by its registered ``output/...`` alias, never by ``work/<Job>.<hash>``.

A hash in a tool's path string goes stale on any re-hash of that job (a ``__sis_version__`` bump, a code change) and keeps
the old job alive for cleanup (``prune_orphan_jobs`` keeps whatever ``analysis/*.py`` names): code audit 2026-10-29,
SCRIPTS-15 (``bench_audio_export.py`` named ``ChatterboxSingleSpeakerInference.Gr2uW9IUdZwT``; the alias is
``output/benchmark/tts_output``). Scans every string constant (docstrings excepted: prose may name a job) in
``recipe/speech_llm/full_duplex/analysis_tools/**/*.py`` for ``<Name>.<12 alphanumerics>``.
``--mutant``: the pre-fix string is injected into a scanned source -> must fail.

Run from the setup root: ``.venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_analysis_tools_aliases.py [--mutant]``
"""

import ast
import glob
import re
import sys

ROOT = "recipe/speech_llm/full_duplex/analysis_tools"
HASHED = re.compile(r"[A-Za-z]\.[A-Za-z0-9]{12}\b")
MUTANT = '"../work/x/ChatterboxSingleSpeakerInference.Gr2uW9IUdZwT/output/tts_output"'


def offenders(source, name):
    tree = ast.parse(source)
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
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and HASHED.search(n.value)
    ]


def main():
    files = sorted(glob.glob(f"{ROOT}/**/*.py", recursive=True))
    assert files, f"no files under {ROOT}"
    bad = []
    for f in files:
        with open(f) as fh:
            src = fh.read()
        if "--mutant" in sys.argv and f.endswith("bench_audio_export.py"):
            src += f"\nTTS = {MUTANT}\n"
        bad += offenders(src, f)
    # the scanner itself can see a hash in a plain string and ignores a docstring
    assert offenders(f"X = {MUTANT}", "m"), "scanner misses a hash string"
    assert not offenders('"""doc Foo.Gr2uW9IUdZwT"""\nX = 1', "d"), "scanner flags a docstring"
    for b in bad:
        print("FAIL", b)
    print(f"check_analysis_tools_aliases: {len(files)} files, {len(bad)} hash paths")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

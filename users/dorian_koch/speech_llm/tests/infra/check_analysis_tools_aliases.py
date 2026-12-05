"""Guard: analysis tools name a job's output by its registered ``output/...`` alias, never by ``work/<Job>.<hash>``.

A hash in a tool's path string goes stale on any re-hash of that job (a ``__sis_version__`` bump, a code change) and keeps
the old job alive for cleanup (``prune_orphan_jobs`` keeps whatever ``analysis/*.py`` names): code audit 2026-10-29,
SCRIPTS-15. Scans every string constant (docstrings excepted: prose may name a job) in
``recipe/speech_llm/full_duplex/analysis_tools/**/*.py`` for ``<ClassName>.<12 alphanumerics>``; the class name may end in
a digit (``RLFinetuneV2.4NCmW1RjdKhL``) or hold underscores / lowercase (``Export_tts.4NCmW1RjdKhL``). A file that deliberately keeps a hash is an ``ALLOWED`` entry (whole string
constant, with the reason).
``--mutant``: the pre-fix path string is injected into a scanned source -> must fail.
``--mutant letter_regex`` (a LETTER before the dot: misses a digit-ending class) and ``--mutant old_regex`` (capital start,
letters and digits only: misses ``Export_tts.<hash>``): the canary goes unseen -> must fail.

Run from the setup root: ``.venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_analysis_tools_aliases.py [--mutant [letter_regex|old_regex]]``
"""

import ast
import glob
import re
import sys

ROOT = "recipe/speech_llm/full_duplex/analysis_tools"
HASHED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z0-9]{12}\b")
#: earlier versions of the pattern, for the mutants: a LETTER before the dot (misses `...V2.<hash>`), a capital-start class
#: of letters and digits (misses `Export_tts.<hash>`)
OLD_PATTERNS = {
    "letter_regex": re.compile(r"[A-Za-z]\.[A-Za-z0-9]{12}\b"),
    "old_regex": re.compile(r"[A-Z][A-Za-z0-9]*\.[A-Za-z0-9]{12}\b"),
}
MUTANT = '"../work/x/ChatterboxSingleSpeakerInference.Gr2uW9IUdZwT/output/tts_output"'
CANARIES = ('X = "RLFinetuneV2.4NCmW1RjdKhL"', 'X = "../work/x/Export_tts.4NCmW1RjdKhL/output/tts_output"')
#: (file basename, whole string constant) -> why a hash is right there
ALLOWED = {
    (
        "bench_audio_export.py",
        "../work/i6_experiments/users/dorian_koch/speech_llm/knowledge_benchmark/"
        "ChatterboxSingleSpeakerInference.Gr2uW9IUdZwT/output/tts_output",
    ): (
        "the replies of the judged runs were recorded against this TTS store and are paired with its questions by "
        "index; the alias can be re-pointed, the job dir is immutable, so the exporter reads the pinned dir directly"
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
    old = next((k for k in OLD_PATTERNS if k in sys.argv), None)
    pattern = OLD_PATTERNS[old] if old else HASHED
    files = sorted(glob.glob(f"{ROOT}/**/*.py", recursive=True))
    assert files, f"no files under {ROOT}"
    bad = []
    for f in files:
        with open(f) as fh:
            src = fh.read()
        if mutant and not old and f.endswith("bench_audio_export.py"):
            src += f"\nTTS = {MUTANT}\n"
        bad += offenders(src, f, pattern)
    # the scanner sees a hash in a plain string (also after a digit), ignores a docstring, and honours the allowlist
    for case in (f"X = {MUTANT}", *CANARIES):
        if not offenders(case, "canary.py", pattern):
            bad.append(f"scanner misses a hash string: {case}")
    assert not offenders('"""doc Foo.Gr2uW9IUdZwT"""\nX = 1', "d.py", pattern), "scanner flags a docstring"
    allowed = next(iter(ALLOWED))
    assert not offenders(f"X = {allowed[1]!r}", allowed[0], pattern), "allowlist entry not honoured"
    for b in bad:
        print("FAIL", b)
    print(f"check_analysis_tools_aliases: {len(files)} files, {len(bad)} problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

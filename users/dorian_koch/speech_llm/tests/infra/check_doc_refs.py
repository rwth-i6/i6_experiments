"""Guard: the run lines and file paths in our guards' module docstrings point at files that exist.

A move leaves them behind silently: old dotted names still import (``legacy_names``), and nothing reads a docstring.
Scans ``full_duplex/tests`` and i6's ``speech_llm/tests``: every ``-m <module>`` of ours must be a module file or
package below ``recipe/``, every ``recipe/…`` or ``full_duplex/…`` path to a ``.py`` file must exist. A path abbreviated
with an ellipsis is skipped; a statement about where a file once was goes into :data:`HISTORICAL`.

Login node, CPU, standard library only; from the setup root:
``python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_doc_refs.py``.
``--mutant stale_run_line|stale_path`` plants one stale reference in a scanned docstring and must FAIL.
"""

import argparse
import ast
import re
import sys
from pathlib import Path

SETUP = next((p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir()), Path.cwd())
RECIPE = SETUP / "recipe"
TREES = ("speech_llm/full_duplex/tests", "i6_experiments/users/dorian_koch/speech_llm/tests")
NOT_OURS = ("speech_llm/full_duplex/tests/sis_recipe/davydn/",)
#: ``python -m`` targets that are not recipe modules
EXTERNAL = frozenset({"coverage", "http", "moshi", "pip", "pytest", "unittest", "venv", "vllm"})
#: (file below recipe/, reference) -> why the old location is right as written
HISTORICAL = {
    (
        "i6_experiments/users/dorian_koch/speech_llm/tests/graph_hashing/check_moved_module_aliases.py",
        "-m speech_llm.moshi_finetune_launcher",
    ): "the command a job pickled before the move runs; the guard is about that old name",
}
MUTANTS = {
    "stale_run_line": "Run: python -m moshi_family.rl.tests.test_gone",
    "stale_path": "See recipe/speech_llm/full_duplex/moshi_family/gone.py.",
}

RUN_LINE = re.compile(r"(?<![\w-])-m[\s\\]+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)")
PATH = re.compile(r"(?<![\w.\-…])(?:recipe|full_duplex)/(?:[\w.\-…]+/)*[\w\-]+\.py(?!\w)")


def docstrings() -> dict:
    """``{file below recipe/: module docstring}`` of the scanned trees."""
    out = {}
    for tree in TREES:
        found = 0
        for path in sorted((RECIPE / tree).rglob("*.py")):
            rel = path.relative_to(RECIPE).as_posix()
            if not rel.startswith(NOT_OURS):
                out[rel] = ast.get_docstring(ast.parse(path.read_text()), clean=False) or ""
                found += 1
        assert found > 20, f"only {found} files below {tree}: wrong setup root {SETUP}?"
    return out


def references(doc: str):
    """``(reference, exists)`` of every run line and path in ``doc``."""
    for m in RUN_LINE.finditer(doc):
        name = m.group(1)
        if name.split(".")[0] not in EXTERNAL:
            target = RECIPE / name.replace(".", "/")
            yield f"-m {name}", target.with_suffix(".py").is_file() or (target / "__init__.py").is_file()
    for m in PATH.finditer(doc):
        ref = m.group(0)
        if "..." not in ref and "…" not in ref:
            base = SETUP if ref.startswith("recipe/") else RECIPE / "speech_llm"
            yield ref, (base / ref).is_file()


def stale(docs: dict) -> list:
    """``(file, reference)`` of every reference to nothing that :data:`HISTORICAL` does not list."""
    return [(f, ref) for f, doc in docs.items() for ref, ok in references(doc) if not ok and (f, ref) not in HISTORICAL]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    args = ap.parse_args()
    docs = docstrings()
    refs = [(f, ref) for f, doc in docs.items() for ref, _ in references(doc)]
    assert sum(r.startswith("-m ") for _, r in refs) > 10 and sum(r.endswith(".py") for _, r in refs) > 5, (
        f"the patterns find almost nothing ({len(refs)} references)"
    )
    assert set(HISTORICAL) <= set(refs), f"HISTORICAL lists references that are gone: {set(HISTORICAL) - set(refs)}"
    if args.mutant:
        victim = next(iter(docs))
        docs[victim] += "\n" + MUTANTS[args.mutant]
    bad = stale(docs)
    for f, ref in bad:
        print(f"  FAIL recipe/{f}: {ref!r} does not exist")
    print(f"{len(docs)} files, {len(refs)} references, {len(bad)} stale")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

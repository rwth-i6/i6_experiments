"""Guard: no guard hardcodes the setup root for its code; each derives it from its own path.

A guard that puts ``/home/tt201262/setups/2026-01-speech-llm/recipe`` on ``sys.path`` (or ``chdir``s there) imports the
MAIN setup's code even when it runs from a worktree view, so a worker's branch run tests main and stays green until the
merge breaks it (2026-12-03: ``check_loader_item_meta`` passed on the row-read branch and failed after its merge; four
more guards had the same trap). The root is ``os.path.abspath(__file__).rsplit("/recipe/", 1)[0]`` (abspath, never
``resolve()``: ``recipe/*`` are symlinks into ``projects/``).

Scans every ``.py`` under the guard directories (``run_guards.ROOTS``' directories) for a string literal, outside
docstrings, that is the setup root itself or points into its ``recipe/`` or ``.venv`` (``/home/...`` or the
``/rwthfs/rz/cluster/home/...`` spelling). Data paths (``work/``, ``output/``, ``projects/`` checkouts) are shared with
every view and allowed. CAN FAIL: ``--mutant`` puts the old hardcoded line back into ``check_loader_item_meta.py``.

Login node, stdlib, seconds::

    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_guard_setup_root.py [--mutant]
"""

import ast
import glob
import os
import re
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SETUP = os.path.abspath(__file__).rsplit("/recipe/", 1)[0]
sys.path.insert(0, HERE)
from run_guards import ROOTS  # noqa: E402

CODE_ROOT = re.compile(r"^(/rwthfs/rz/cluster)?/home/tt201262/setups/[^/]+/?($|recipe(/|$)|\.venv(/|$))")


def docstring_ids(tree) -> set:
    out = set()
    for n in ast.walk(tree):
        body = getattr(n, "body", None)
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body:
            first = body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                out.add(id(first.value))
    return out


def hits(src: str) -> list:
    """``(line, literal)`` of every code-root literal in ``src`` outside docstrings."""
    tree = ast.parse(src)
    docs = docstring_ids(tree)
    return [
        (n.lineno, n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and CODE_ROOT.match(n.value)
    ]


def guard_files() -> list:
    dirs = sorted({p.split("/**")[0] if "/**" in p else os.path.dirname(p) for p in ROOTS})
    return sorted({f for d in dirs for f in glob.glob(os.path.join(SETUP, d, "**", "*.py"), recursive=True)})


def main() -> int:
    files = guard_files()
    srcs = {os.path.relpath(f, SETUP): Path(f).read_text() for f in files}
    if "--mutant" in sys.argv:
        k = "recipe/speech_llm/full_duplex/tests/internal_models/personaplex/train_data/check_loader_item_meta.py"
        new = 'SETUP = os.path.abspath(__file__).rsplit("/recipe/", 1)[0]'
        assert new in srcs[k], "mutant anchor not found"
        srcs[k] = srcs[k].replace(new, 'SETUP = "/home/tt201262/setups/2026-01-speech-llm"', 1)
    bad = {f: h for f, src in srcs.items() if (h := hits(src))}
    ok = len(files) > 100 and not bad
    print(f"[{'ok' if ok else 'FAIL'}] {len(files)} guard files, none hardcodes the setup root for its code")
    for f, h in sorted(bad.items()):
        for line, lit in h:
            print(f"    {f}:{line}: {lit!r}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

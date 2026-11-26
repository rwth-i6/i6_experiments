"""Functions that need a docstring and have none: our docstring rule, made checkable.

A function or method needs a docstring when it is complicated (McCabe complexity >= ``--min_complexity``, default 10,
the same count ruff's C901 uses) or long (>= ``--min_statements``, default 40). Easy-to-misuse functions below these
limits are the reviewer's call. Tests, ``main()`` of a CLI driver and Sisyphus ``tasks`` are skipped.

    python docstring_audit.py PATH... [--min_complexity 10] [--min_statements 40] [--fail]

Prints ``complexity statements path:line name``, worst first; ``--fail`` exits 1 if any is found.
"""

from __future__ import annotations

import argparse
import ast
import os
import sys
from pathlib import Path

SKIP_NAMES = {"main", "tasks"}
SKIP_DIRS = ("/tests/", "/models/", "/runtime/", "/upstream/", "/quantization/", "__pycache__")


def _own_nodes(fn: ast.AST):
    """The nodes of fn's body, without the bodies of functions nested in it (they count on their own)."""
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(node))


def complexity(fn: ast.AST) -> int:
    """McCabe complexity as ruff's C901 counts it, approximately: 1 + decision points."""
    n = 1
    for node in _own_nodes(fn):
        if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.IfExp, ast.ExceptHandler, ast.match_case)):
            n += 1
        elif isinstance(node, ast.BoolOp):
            n += len(node.values) - 1
        elif isinstance(node, ast.comprehension):
            n += 1 + len(node.ifs)
    return n


def statements(fn: ast.AST) -> int:
    """Statements in the body (nested blocks included, nested functions' bodies not)."""
    return sum(isinstance(n, ast.stmt) for n in _own_nodes(fn))


def audit(path: str, min_cx: int, min_st: int) -> list[tuple[int, int, str, int, str]]:
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return []
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name in SKIP_NAMES:
            continue
        if node.name.startswith("test") or ast.get_docstring(node):
            continue
        cx, st = complexity(node), statements(node)
        if cx >= min_cx or st >= min_st:
            out.append((cx, st, path, node.lineno, node.name))
    return out


def files(paths: list[str]):
    for p in paths:
        if os.path.isfile(p):
            yield p
            continue
        for root, _, names in os.walk(p, followlinks=True):
            if any(s in root + "/" for s in SKIP_DIRS):
                continue
            yield from (os.path.join(root, n) for n in names if n.endswith(".py"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--min_complexity", type=int, default=10)
    ap.add_argument("--min_statements", type=int, default=40)
    ap.add_argument("--fail", action="store_true")
    a = ap.parse_args()
    rows = sorted((r for f in files(a.paths) for r in audit(f, a.min_complexity, a.min_statements)), reverse=True)
    for cx, st, path, line, name in rows:
        print(f"{cx:4d} {st:4d}  {path}:{line}  {name}")
    print(f"{len(rows)} function(s) need a docstring", file=sys.stderr)
    sys.exit(1 if a.fail and rows else 0)


if __name__ == "__main__":
    main()

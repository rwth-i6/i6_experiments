"""Functions that need a docstring and have none: our docstring rule, made checkable.

A function or method needs a docstring when it is complicated (McCabe complexity >= ``--min_complexity``, default 10,
the same count ruff's C901 uses) or long (>= ``--min_statements``, default 40). Easy-to-misuse functions below these
limits are the reviewer's call. Tests, ``main()`` of a CLI driver and Sisyphus ``tasks`` are skipped.

    python docstring_audit.py PATH... [--min_complexity 10] [--min_statements 40] [--fail]

Prints ``complexity statements path:line name``, worst first; ``--fail`` exits 1 if any is found
or a file cannot be parsed.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import os
import re
import subprocess
import sys
from pathlib import Path

SKIP_NAMES = {"main", "tasks"}
# what ruff.toml excludes (untouched upstream snapshots, other users) + guards
SKIP_DIRS = (
    "/tests/", "/haru/models/", "/codec_triton/", "/bayling/runtime/", "/lychee/upstream/", "/flmaudio/",
    "/sis_recipe/schmitt/", "/sis_recipe/datasets/", "/sis_recipe/train/", "__pycache__",
    "/openaudiobench/upstream.py",  # OpenAudioBench's grading code, verbatim
)  # fmt: skip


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
        if isinstance(
            node,
            (ast.If, ast.For, ast.AsyncFor, ast.While, ast.IfExp, ast.ExceptHandler, getattr(ast, "match_case", ())),
        ):
            n += 1
        elif isinstance(node, ast.BoolOp):
            n += len(node.values) - 1
        elif isinstance(node, ast.comprehension):
            n += 1 + len(node.ifs)
    return n


def statements(fn: ast.AST) -> int:
    """Statements in the body (nested blocks included, nested functions' bodies not)."""
    return sum(isinstance(n, ast.stmt) for n in _own_nodes(fn))


def staged_lines(paths: list[str]) -> dict[str, set[int]]:
    """Per file, the line numbers git diff --cached adds or changes (new-file numbering). Renames are detected, so a
    moved file counts only its changed lines (the whole diff is read: a pathspec of new paths alone hides renames)."""
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
    root = os.path.realpath(top.stdout.strip())
    asked = {os.path.relpath(os.path.realpath(p), root): p for p in paths}  # git's repo-root names -> the caller's
    cmd = ["git", "-C", root, "diff", "--cached", "-M", "-U0", "--no-color"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines: dict[str, set[int]] = {}
    cur = None
    for row in out.stdout.splitlines():
        if row.startswith("+++ "):
            name = row[6:] if row.startswith("+++ b/") else row[4:]
            cur = lines.setdefault(asked[name], set()) if name in asked else None
        elif row.startswith("@@") and cur is not None:
            m = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", row)
            start, n = int(m.group(1)), int(m.group(2) or 1)
            cur.update(range(start, start + n))
    return lines


def audit(path: str, min_cx: int, min_st: int, touched: set[int] | None = None) -> list | None:
    """Undocumented functions of path over a limit (touched: only spanning these lines); None if unparsable."""
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        print(f"{path}: not audited, Python {sys.version.split()[0]} cannot parse it", file=sys.stderr)
        return None
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name in SKIP_NAMES:
            continue
        if node.name.startswith("test") or ast.get_docstring(node):
            continue
        if touched is not None and not touched.intersection(range(node.lineno, node.end_lineno + 1)):
            continue
        cx, st = complexity(node), statements(node)
        if cx >= min_cx or st >= min_st:
            out.append((cx, st, path, node.lineno, node.name))
    return out


def files(paths: list[str]):
    """The .py files under paths (explicit files always; directories without vendored / test dirs)."""
    for p in paths:
        if os.path.isfile(p):
            yield p
            continue
        for root, _, names in os.walk(p, followlinks=True):
            if any(s in root + "/" for s in SKIP_DIRS):
                continue
            yield from (os.path.join(root, n) for n in names if n.endswith(".py"))


def _audit_job(job):
    return audit(*job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--min_complexity", type=int, default=10)
    ap.add_argument("--min_statements", type=int, default=40)
    ap.add_argument("--fail", action="store_true")
    ap.add_argument("--staged", action="store_true", help="only functions touched by the staged diff")
    a = ap.parse_args()
    fs = list(files(a.paths))
    if a.staged:  # only files with staged lines get parsed
        touched = staged_lines(fs)
        jobs = [(f, a.min_complexity, a.min_statements, touched[f]) for f in fs if touched.get(f)]
    else:
        jobs = [(f, a.min_complexity, a.min_statements, None) for f in fs]
    if len(jobs) > 64:  # a whole-tree audit: parse in parallel (~4x on the login node)
        with concurrent.futures.ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
            found = list(ex.map(_audit_job, jobs, chunksize=16))
    else:
        found = [_audit_job(j) for j in jobs]
    rows = sorted((r for rs in found for r in rs or ()), reverse=True)
    for cx, st, path, line, name in rows:
        print(f"{cx:4d} {st:4d}  {path}:{line}  {name}")
    print(f"{len(rows)} function(s) need a docstring", file=sys.stderr)
    sys.exit(1 if a.fail and (rows or None in found) else 0)


if __name__ == "__main__":
    main()

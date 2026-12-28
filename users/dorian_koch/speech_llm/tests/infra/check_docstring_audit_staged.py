"""Guard: ``docstring_audit.py --staged`` (the pre-commit gate) audits exactly the functions a staged diff touches.

A file renamed with ``git mv`` counts only its edited lines (its untouched functions are not "touched"), and the
caller's path form does not matter (``./x.py``, an absolute path, a directory: git names files from the repo root).
Each case runs the real script on a scratch git repo; the CAN FAIL ones must flag the new function.
Also: the same result without ``ast.match_case`` (the login node's Python 3.9),
and a file that does not parse fails the gate instead of passing unaudited.

    .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_docstring_audit_staged.py
"""

import os
import subprocess
import sys
import tempfile

#: run the script as under Python 3.9, whose ast has no match_case
NO_MATCH_CASE = (
    "import ast, runpy, sys; vars(ast).pop('match_case', None); sys.argv = sys.argv[1:]; "
    "runpy.run_path(sys.argv[0], run_name='__main__')"
)
AUDIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "docstring_audit.py")
BODY = "\n".join(f"    x{i} = {i}" for i in range(45))  # over the 40-statement limit


def git(repo, *args):
    subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True)


def gate(repo, *paths, pre=()):
    """The gate's call, run from ``repo``; ``pre``: interpreter arguments before the script."""
    cmd = [sys.executable, *pre, AUDIT, "--staged", "--fail", *paths]
    return subprocess.run(cmd, cwd=repo, capture_output=True, text=True, check=False)


def audit(repo, *paths, pre=()):
    """Functions flagged by the gate."""
    return [ln.split()[-1] for ln in gate(repo, *paths, pre=pre).stdout.splitlines() if ".py:" in ln]


def main():
    fails = []
    with tempfile.TemporaryDirectory() as repo:
        git(repo, "init", "-q")
        git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "0")
        os.makedirs(os.path.join(repo, "pkg"))
        with open(os.path.join(repo, "pkg", "a.py"), "w") as f:
            f.write(f"def old_fn():\n{BODY}\n    return 0\n")
        git(repo, "add", "pkg/a.py")
        git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "a")
        git(repo, "mv", "pkg/a.py", "pkg/b.py")
        got = audit(repo, "pkg/b.py")
        fails += [] if got == [] else [f"a pure rename flags nothing: got {got}"]
        with open(os.path.join(repo, "pkg", "b.py"), "a") as f:
            f.write(f"def new_fn():\n{BODY}\n    return 1\n")
        git(repo, "add", "pkg/b.py")
        for label, paths in (
            ("CAN FAIL: rename + a new function (repo-root path)", ["pkg/b.py"]),
            ("CAN FAIL: the same with ./ paths", ["./pkg/b.py"]),
            ("CAN FAIL: the same with a directory", ["."]),
            ("CAN FAIL: the same with an absolute path", [os.path.join(repo, "pkg", "b.py")]),
        ):
            got = audit(repo, *paths)
            fails += [] if got == ["new_fn"] else [f"{label}: got {got}"]
        got = audit(repo, "pkg/b.py", pre=("-c", NO_MATCH_CASE))
        fails += [] if got == ["new_fn"] else [f"CAN FAIL: without ast.match_case: got {got}"]
        with open(os.path.join(repo, "pkg", "c.py"), "w") as f:
            f.write("def broken(:\n")
        git(repo, "add", "pkg/c.py")
        r = gate(repo, "pkg/c.py")
        if r.returncode != 1 or "not audited" not in r.stderr:
            fails.append(f"CAN FAIL: an unparsable file fails the gate: rc {r.returncode}, {r.stderr!r}")
    for f in fails:
        print("FAIL", f)
    print("check_docstring_audit_staged:", "FAILED" if fails else "OK (renames count only edited lines; any path form)")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())

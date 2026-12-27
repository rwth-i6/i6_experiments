"""Directory-size ratchet for our two code roots.

Rule: at most ``MAX_FILES`` ``.py`` files directly in one directory (``__init__.py`` not counted);
a bigger directory is split into topic subpackages.
Directories over the limit when the rule came in sit in ``dir_size_baseline.json`` with their count,
which may only go down (checked against the file at the merge base with ``main``:
no raised or new entry). Vendored upstream trees and other users' dirs (``ROOTS``) and ``__pycache__`` are not counted.

    python3 recipe/i6_experiments/users/dorian_koch/dir_size.py check     # exit 1 on a failure
    python3 recipe/i6_experiments/users/dorian_koch/dir_size.py baseline  # lower shrunk baseline entries

Run from anywhere inside the setup root or a worktree view. Stdlib only. Guard: ``speech_llm/tests/check_dir_size.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

__all__ = ["MAX_FILES", "ROOTS", "base_baseline", "check_sizes", "dir_sizes", "lower_baseline"]

MAX_FILES = 20
HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE = os.path.join(HERE, "dir_size_baseline.json")
#: Code roots (relative to the setup root) -> exempt subtrees (relative to the root): vendored upstream code and
#: other users' directories. Each must exist (a stale entry fails the check).
ROOTS = {
    "recipe/speech_llm/full_duplex": (
        "common/moshi_lib/models",
        "common/moshi_lib/modules",
        "common/moshi_lib/quantization",
        "common/moshi_lib/utils",
        "common/moshi_lib/conditioners",
        "external_models/moshirag",
        "internal_models/personaplex/models",
        "internal_models/personaplex/modules",
        "internal_models/personaplex/quantization",
        "internal_models/personaplex/utils",
        "internal_models/haru/models",
        "internal_models/haru/codec_triton",
        "external_models/bayling/runtime",
        "external_models/lychee/upstream",
        "external_models/flmaudio",
        # other users' directories
        "sis_recipe/schmitt",
        "sis_recipe/datasets",
        "sis_recipe/train",
    ),
    "recipe/i6_experiments/users/dorian_koch": (),
}


def _exempt(rel: str, exempt: tuple) -> bool:
    return any(rel == e or rel.startswith(e + "/") for e in exempt)


def dir_sizes(root: str, exempt: tuple) -> dict:
    """Relative dir -> number of .py files directly in it (``__init__.py`` excluded), non-exempt dirs only."""
    # caches and environments, not code; every other directory, dot-prefixed or not, is counted
    skip = {"__pycache__", ".git", ".venv", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
    out = {}

    def fail(err: OSError) -> None:  # os.walk skips unreadable dirs silently: they would count as absent
        raise RuntimeError(f"dir_size: cannot read {err.filename}: {err.strerror}")

    for d, dirs, files in os.walk(root, onerror=fail):
        rel = os.path.relpath(d, root).replace(os.sep, "/")
        rel = "" if rel == "." else rel
        # exempt subtrees are not entered: their contents (readable or not) are not ours
        dirs[:] = sorted(x for x in dirs if x not in skip and not _exempt(f"{rel}/{x}".lstrip("/"), exempt))
        if not _exempt(rel, exempt):
            out[rel] = sum(f.endswith(".py") and f != "__init__.py" for f in files)
    return out


def _key(root: str, rel: str) -> str:
    return f"{root}/{rel}".rstrip("/")


def check_sizes(setup_root: str, roots: dict, baseline: dict, base: dict | None = None) -> list:
    """Failure messages of the size ratchet (empty = pass).

    ``baseline`` maps "<root>/<dir>" to the count allowed; a dir may only shrink, and a shrunk entry must be lowered
    (else the slack is refilled unnoticed). ``base`` is the baseline at the merge base (``base_baseline``): when given,
    no entry may be new or higher than there, so editing the baseline file cannot make a growing dir pass."""
    fails = []
    for k, v in sorted(baseline.items()):
        if base is None:
            break
        if k not in base:
            fails.append(f"baseline entry {k}: new (not in the merge base's baseline): group the dir instead")
        elif v > base[k]:
            fails.append(f"baseline entry {k}: raised to {v} (merge base {base[k]}): entries may only go down")
    seen = set()
    for root, exempt in roots.items():
        absroot = os.path.join(setup_root, root)
        fails += [
            f"exempt dir {root}/{e} does not exist: remove it from ROOTS in dir_size.py"
            for e in exempt
            if not os.path.isdir(os.path.join(absroot, e))
        ]
        for rel, n in sorted(dir_sizes(absroot, exempt).items()):
            key = _key(root, rel)
            allowed = baseline.get(key)
            if allowed is not None:
                seen.add(key)
            if n <= MAX_FILES:
                if allowed is not None:
                    fails.append(f"{key}: {n} files, within the limit now: drop it from the baseline (`baseline`)")
                continue
            if allowed is None:
                fails.append(
                    f"{key}: {n} .py files > {MAX_FILES}: group them into topic subpackages "
                    "(docs/code.md -> Directory size and moves)"
                )
            elif n > allowed:
                fails.append(f"{key}: grew to {n} files (baseline {allowed}): over-limit dirs may only shrink")
            elif n < allowed:
                fails.append(f"{key}: shrank to {n} files (baseline {allowed}): lower its baseline (`baseline`)")
    fails += [f"baseline entry {k}: no such dir (or exempt): remove it" for k in sorted(set(baseline) - seen)]
    return fails


def lower_baseline(setup_root: str, roots: dict, baseline: dict) -> dict:
    """The baseline with shrunk entries lowered and vanished / within-limit ones dropped; never raised."""
    current = {
        _key(root, rel): n
        for root, exempt in roots.items()
        for rel, n in dir_sizes(os.path.join(setup_root, root), exempt).items()
    }
    return {k: min(v, current[k]) for k, v in baseline.items() if current.get(k, 0) > MAX_FILES}


def load_baseline(path: str = BASELINE) -> dict:
    if not os.path.exists(path):
        raise RuntimeError(f"{path} missing: it is committed beside dir_size.py")
    with open(path) as f:
        return json.load(f)["dirs"]


def base_baseline(path: str = BASELINE, ref: str = "main") -> dict:
    """The committed baseline at the merge base of HEAD and ``ref`` (the file's own repo)."""
    cwd = os.path.dirname(os.path.abspath(path))

    def git(*args: str) -> str:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
        if r.returncode:
            raise RuntimeError(f"dir_size: `git {' '.join(args)}` failed: {r.stderr.strip()}")
        return r.stdout

    base = git("merge-base", "HEAD", ref).strip()
    if base == git("rev-parse", "HEAD").strip():  # HEAD is on ``ref``: its parent is what a new commit changed
        base = "HEAD~1"
    return json.loads(git("show", f"{base}:./{os.path.basename(path)}"))["dirs"]


def save_baseline(dirs: dict, path: str = BASELINE) -> None:
    note = (
        "Directories over the size limit (dir_size.py) and the count each may not exceed; only ever lowered "
        "(`dir_size.py baseline`), never raised or extended."
    )
    # write beside, then replace: a failed write must not destroy the old baseline (unique name: concurrent writers)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"note": note, "dirs": dict(sorted(dirs.items()))}, f, indent=1)
            f.write("\n")
        # mkstemp is 0600: keep the old file's mode (a fresh baseline is world-readable like the rest of the repo)
        os.chmod(tmp, os.stat(path).st_mode & 0o7777 if os.path.exists(path) else 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def find_setup_root(start: str = HERE) -> str:
    d = os.path.abspath(start)
    while d != "/":
        if os.path.isdir(os.path.join(d, "recipe")) and os.path.exists(os.path.join(d, "settings.py")):
            return d
        d = os.path.dirname(d)
    raise RuntimeError("dir_size: no setup root above " + start)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["check", "baseline"])
    args = ap.parse_args(argv)
    setup = find_setup_root()
    if args.cmd == "baseline":
        old = load_baseline()
        new = lower_baseline(setup, ROOTS, old)
        save_baseline(new)
        for k in sorted(old):
            if old[k] != new.get(k):
                print(f"{k}: {old[k]} -> {new.get(k, 'dropped')}")
        return 0
    fails = check_sizes(setup, ROOTS, load_baseline(), base_baseline())
    for f in fails:
        print("FAIL", f)
    if not fails:
        print("directory sizes OK")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

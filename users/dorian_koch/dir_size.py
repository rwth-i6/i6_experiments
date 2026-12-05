"""Directory-size ratchet for our two code roots.

Rule: at most ``MAX_FILES`` ``.py`` files directly in one directory (``__init__.py`` not counted);
a bigger directory is split into topic subpackages.
Directories over the limit when the rule came in sit in ``dir_size_baseline.json`` with their count,
which may only go down. Vendored upstream trees and other users' dirs (``ROOTS``) and ``__pycache__`` are not counted.

    python3 recipe/i6_experiments/users/dorian_koch/dir_size.py check     # exit 1 on a failure
    python3 recipe/i6_experiments/users/dorian_koch/dir_size.py baseline  # lower shrunk baseline entries

Run from anywhere inside the setup root or a worktree view. Stdlib only. Guard: ``speech_llm/tests/check_dir_size.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

__all__ = ["MAX_FILES", "ROOTS", "check_sizes", "dir_sizes", "lower_baseline"]

MAX_FILES = 20
HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE = os.path.join(HERE, "dir_size_baseline.json")
#: Code roots (relative to the setup root) -> exempt subtrees (relative to the root): vendored upstream code and
#: other users' directories. Each must exist (a stale entry fails the check).
ROOTS = {
    "recipe/speech_llm/full_duplex": (
        "moshi_family/models",
        "moshi_family/modules",
        "moshi_family/quantization",
        "moshi_family/utils",
        "moshi_family/conditioners",
        "moshi_family/moshirag",
        "moshi_family/personaplex/models",
        "moshi_family/personaplex/modules",
        "moshi_family/personaplex/quantization",
        "moshi_family/personaplex/utils",
        "moshi_family/haru/models",
        "moshi_family/haru/codec_triton",
        "moshi_family/bayling/runtime",
        "moshi_family/lychee/upstream",
        "flmaudio",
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
    out = {}
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__" and not x.startswith("."))
        rel = os.path.relpath(d, root).replace(os.sep, "/")
        rel = "" if rel == "." else rel
        if not _exempt(rel, exempt):
            out[rel] = sum(f.endswith(".py") and f != "__init__.py" for f in files)
    return out


def _key(root: str, rel: str) -> str:
    return f"{root}/{rel}".rstrip("/")


def check_sizes(setup_root: str, roots: dict, baseline: dict) -> list:
    """Failure messages of the size ratchet (empty = pass).

    ``baseline`` maps "<root>/<dir>" to the count allowed; a dir may only shrink, and a shrunk entry must be lowered
    (else the slack is refilled unnoticed)."""
    fails = []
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


def save_baseline(dirs: dict, path: str = BASELINE) -> None:
    note = (
        "Directories over the size limit (dir_size.py) and the count each may not exceed; only ever lowered "
        "(`dir_size.py baseline`), never raised or extended."
    )
    with open(path, "w") as f:
        json.dump({"note": note, "dirs": dict(sorted(dirs.items()))}, f, indent=1)
        f.write("\n")


def find_setup_root(start: str = HERE) -> str:
    d = start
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
    fails = check_sizes(setup, ROOTS, load_baseline())
    for f in fails:
        print("FAIL", f)
    if not fails:
        print("directory sizes OK")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

"""The import root: the one PYTHONPATH entry that makes ``i6_experiments`` and ``speech_llm`` importable anywhere.

``recipe/`` itself cannot go on a worker's path: its ``moshi`` (a fork), ``sisyphus`` and ``i6_core`` would shadow a
job venv's own. ``recipe/.import_root`` holds only two relative symlinks, so a worktree view gets its own code.
Stdlib only, py3.9 (the login node's ``python3``): job venvs without sisyphus import this module.
"""

from __future__ import annotations

import contextlib
import functools
import os
import uuid
from pathlib import Path

__all__ = ["IMPORT_ROOT_NAME", "PACKAGES", "import_root", "recipe_root", "worker_pythonpath"]

IMPORT_ROOT_NAME = ".import_root"
PACKAGES = ("i6_experiments", "speech_llm")


def recipe_root() -> str:
    """The recipe root (the dir holding ``i6_experiments``, ``speech_llm``, ``moshi``).

    Found by walking UP the UNRESOLVED path of this file (``recipe/`` is a symlink tree; resolving would land in
    ``projects/``) to the first dir holding ``i6_experiments``, the import root skipped (it holds it too).
    ``speech_llm`` need not exist: in a setup without that repo only the code that imports it fails.
    """
    for p in Path(__file__).parents:
        if p.name != IMPORT_ROOT_NAME and (p / "i6_experiments").exists():
            return str(p)
    raise RuntimeError(f"could not locate the recipe root from {__file__}")


def _is_import_root(path: str) -> bool:
    if os.path.islink(path) or not os.path.isdir(path) or sorted(os.listdir(path)) != sorted(PACKAGES):
        return False
    return all(os.readlink(os.path.join(path, n)) == os.path.join(os.pardir, n) for n in PACKAGES)


@functools.cache
def import_root() -> str:
    """``<recipe root>/.import_root`` (absolute), made on first use.

    Race-safe: a filled temp dir is renamed into place, so a concurrent job never sees it half-made. A symlink there
    (a worktree view's link to the main setup's, which would import main's code) is replaced.
    """
    rec = recipe_root()
    root = os.path.join(rec, IMPORT_ROOT_NAME)
    if _is_import_root(root):
        return root

    tmp = os.path.join(rec, f"{IMPORT_ROOT_NAME}.tmp-{uuid.uuid4().hex}")
    os.mkdir(tmp)
    for n in PACKAGES:
        os.symlink(os.path.join(os.pardir, n), os.path.join(tmp, n))
    if os.path.islink(root):
        with contextlib.suppress(FileNotFoundError, IsADirectoryError):  # a racing process replaced it first
            os.unlink(root)
    try:
        os.rename(tmp, root)
    except OSError:  # another process made it first
        for n in PACKAGES:
            os.unlink(os.path.join(tmp, n))
        os.rmdir(tmp)

    if not _is_import_root(root):
        raise RuntimeError(f"{root} is not an import root (only the symlinks {PACKAGES} -> ../<name>): fix it by hand")
    return root


def worker_pythonpath(*entries: str, inherited: str | None = None) -> str:
    """A worker subprocess's PYTHONPATH: ``entries`` (each may be ``os.pathsep``-joined), the import root, then the
    ``inherited`` value (None: none); each path once, first occurrence kept."""
    parts = [p for e in (*entries, import_root(), inherited or "") for p in e.split(os.pathsep)]
    return os.pathsep.join(dict.fromkeys(p for p in parts if p))

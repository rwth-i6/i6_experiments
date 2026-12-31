"""Guard: the JSON writers (``worker_io.write_json_atomic`` / ``write_progress``) give a file its directory's mode
whatever the writer's umask and leave no temp, and ``worker_io`` holds the one progress writer: every runtime (job,
worker, driver in any venv) imports it by package name through the import root.
Mutants: ``private_shared``, ``leak_shared``, ``raw_progress``, ``copy_writer``, ``no_import_root``. History:
``guards.md``. Run via run_guards.py.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

from i6_experiments.users.dorian_koch.misc import fused_jobs
from i6_experiments.users.dorian_koch.speech_llm.lib.import_root import worker_pythonpath
from i6_experiments.users.dorian_koch.speech_llm.tests._guardlib import patched, run_selftest, source_mutant
from i6_experiments.users.dorian_koch.speech_llm.workers import worker_io

CALLS = {  # label: call(dir) -> written path
    "fused_jobs._atomic_write_json (capture records, in directories it creates)": lambda d: (
        fused_jobs._atomic_write_json(f"{d}/captures/b/rec", {"a": 1}),
        f"{d}/captures/b/rec",
    )[1],
    "worker_io.write_progress (progress.json of jobs, workers and drivers)": lambda d: (
        worker_io.write_progress(1, 2, f"{d}/progress.json"),
        f"{d}/progress.json",
    )[1],
}
RECIPE = Path(__file__).parents[6]  # unresolved: recipe/ is a symlink tree
INGEST = RECIPE / "speech_llm/full_duplex/data/ingest"
DRIVERS = {  # a driver started by path in a venv without the recipe tree -> a call that writes its progress
    INGEST / "podcast_episode_main.py": "g['EpisodeRun'].write_progress(types.SimpleNamespace(n_done=1, "
    "n_done_before=0, n_items=2, n_ok=1, n_failures=0, sec_episode=0.0, out_dir=d))",
    INGEST / "fisher_twosided_main.py": "g['stage_progress'](os.path.join(d, 'progress.json'), 0, 1, 2)",
}
CHILD = """
import json, os, sys, tempfile, types
path, call = sys.argv[1:3]
with tempfile.TemporaryDirectory() as d:
    os.chdir(d)
    g = {"__file__": path, "__name__": "by_path"}
    exec(compile(open(path).read(), path, "exec"), g)
    eval(call)
    assert g["write_progress"].__module__.endswith("speech_llm.workers.worker_io"), g["write_progress"].__module__
    print(json.load(open(os.path.join(d, "progress.json"))))
    os.chdir("/")
"""
MUTANTS = ["private_shared", "leak_shared", "raw_progress", "copy_writer", "no_import_root"]
SCANNED = (RECIPE / "speech_llm/full_duplex", RECIPE / "i6_experiments/users/dorian_koch")
WRITER = "workers/worker_io.py"
RAW = re.compile(r"""open\(.*progress.*["']w|json\.dump\(\s*\{\s*["']done""")  # a progress.json written by hand


def _disk_full(*_a, **_k):
    raise OSError(122, "Disk quota exceeded")


def modes(mutant) -> int:
    """[1] each writer, under umask 077 into a 0770 directory: 0660, no temp, none after a failed replace, no raise
    from a progress write."""
    bad = 0
    for label, call in CALLS.items():
        with contextlib.ExitStack() as st, tempfile.TemporaryDirectory() as d:
            os.chmod(d, 0o770)
            if mutant == "private_shared":
                st.enter_context(
                    source_mutant(worker_io, "write_json_atomic", "os.chmod(tmp, os.stat(d).st_mode & 0o664)", "pass")
                )
            if mutant == "leak_shared":
                st.enter_context(source_mutant(worker_io, "write_json_atomic", "os.unlink(tmp)", "pass"))
            raised = False
            with patched(os, "replace", _disk_full):
                try:
                    call(d)  # the final replace fails: no temp may stay behind
                except OSError:
                    raised = True
            failed_left = [x for _, _, fs in os.walk(d) for x in fs]
            path = call(d)
            mode = stat.S_IMODE(os.stat(path).st_mode)
            with open(path) as f:
                json.load(f)
            left = [x for _, _, fs in os.walk(d) for x in fs if x not in ("rec", "progress.json")]
            swallowed = "progress" not in label or not raised
            ok = mode == 0o660 and not left and not failed_left and swallowed
            bad += not ok
            print(
                f"  {'ok  ' if ok else 'FAIL'} {label}: mode {mode:o}, temps left {left}, after a failed replace "
                f"{failed_left}{'' if swallowed else ', a progress write raised'}"
            )
    return bad


def _sources(mutant) -> list[tuple[Path, str]]:
    sources = [(p, p.read_text()) for root in SCANNED for p in root.rglob("*.py") if "/tests/" not in str(p)]
    if mutant == "raw_progress":
        sources.append((Path("mutant.py"), 'with open(_path, "w") as f:\n    json.dump(\n        {"done": 0}, f)\n'))
    if mutant == "copy_writer":  # the old driver-side copy, back
        sources.append(
            (Path("common/progress_marker.py"), "def write_progress(done, total, path='progress.json'):\n    pass\n")
        )
    return sources


def single(mutant) -> int:
    """[2] one writer: no hand-written progress.json, and no ``write_progress`` defined, outside ``worker_io``."""
    empty = [str(r) for r in SCANNED if not any(r.rglob("*.py"))]
    if empty:
        print(f"  FAIL nothing to scan in {empty}")
        return 1
    raw, copies = [], []
    for p, text in _sources(mutant):
        if str(p).endswith(WRITER):
            continue
        raw += [f"{p}:{text.count(chr(10), 0, m.start()) + 1}" for m in RAW.finditer(text)]
        tree = ast.parse(text)
        copies += [f"{p}:{n.lineno}" for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                   and n.name == "write_progress" and n.col_offset == 0]  # fmt: skip
    print(f"  {'ok  ' if not raw else 'FAIL'} progress only through write_progress: {raw or 'no other writer'}")
    print(f"  {'ok  ' if not copies else 'FAIL'} one write_progress (worker_io): {copies or 'no copy'}")
    return len(raw) + len(copies)


def drivers(mutant) -> int:
    """[3] the drivers started by path, in a fresh interpreter whose only path is the import root (as their jobs
    start them), write progress through ``worker_io``'s writer."""
    bad = 0
    env = {"PATH": os.environ.get("PATH", ""), "CUDA_HOME": "/usr", "HOME": os.environ.get("HOME", "/")}
    if mutant != "no_import_root":
        env["PYTHONPATH"] = worker_pythonpath()
    for path, call in DRIVERS.items():
        argv = [sys.executable, "-s", "-P", "-c", CHILD, str(path), call]
        r = subprocess.run(argv, capture_output=True, text=True, timeout=300, env=env, cwd="/", check=False)
        ok = r.returncode == 0
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {path.name} by path, import root only: "
              f"{(r.stdout + r.stderr).strip()[-300:]}")  # fmt: skip
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return run_selftest(__file__, sorted(MUTANTS))
    old_umask = os.umask(0o077)  # a teammate's restrictive umask: the directory's mode must still win
    try:
        bad = modes(a.mutant) + single(a.mutant)
    finally:
        os.umask(old_umask)
    bad += drivers(a.mutant)
    if bad:
        print("check_group_readable_writes: FAIL")
        return 1
    print("check_group_readable_writes: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

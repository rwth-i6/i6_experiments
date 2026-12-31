"""Guard: the JSON writers (``worker_io.write_json_atomic`` / ``write_progress``, its copy ``progress_marker``) give a
file its directory's mode whatever the writer's umask, leave no temp, agree byte for byte and are the only progress
writers.
Mutants: ``private_*``, ``leak_*``, ``drift_marker``, ``raw_progress``. History: ``guards.md``. Run via run_guards.py.
"""

from __future__ import annotations

import argparse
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
from i6_experiments.users.dorian_koch.speech_llm.tests._guardlib import patched, run_selftest, source_mutant
from i6_experiments.users.dorian_koch.speech_llm.workers import worker_io
from speech_llm.full_duplex.common import progress_marker

WRITERS = {  # mutant -> (module, function, its chmod line the mutant drops, {label: call(dir) -> written path})
    "private_shared": (
        worker_io,
        "write_json_atomic",
        "os.chmod(tmp, os.stat(d).st_mode & 0o664)",
        {
            "fused_jobs._atomic_write_json (capture records, in directories it creates)": lambda d: (
                fused_jobs._atomic_write_json(f"{d}/captures/b/rec", {"a": 1}),
                f"{d}/captures/b/rec",
            )[1],
            "worker_io.write_progress (workers' progress.json)": lambda d: (
                worker_io.write_progress(1, 2, f"{d}/progress.json"),
                f"{d}/progress.json",
            )[1],
        },
    ),
    "private_marker": (
        progress_marker,
        "write_progress",
        "os.chmod(tmp, os.stat(os.path.dirname(path)).st_mode & 0o664)",
        {
            "progress_marker.write_progress (drivers' progress.json)": lambda d: (
                progress_marker.write_progress(1, 2, f"{d}/progress.json"),
                f"{d}/progress.json",
            )[1],
        },
    ),
}
LEAKS = {m.replace("private_", "leak_"): m for m in WRITERS}
INGEST = Path(__file__).parents[6] / "speech_llm/full_duplex/data/ingest"
BY_PATH = {  # mutant -> (a driver run by path without speech_llm, its by-path load, the package import, a call)
    "package_import_episode": (
        INGEST / "podcast_episode_main.py",
        '_sibling(os.path.join("..", "..", "common", "progress_marker"))',
        '__import__("speech_llm.full_duplex.common.progress_marker", fromlist=["_"])',
        "g['EpisodeRun'].write_progress(types.SimpleNamespace(n_done=1, n_done_before=0, n_items=2, n_ok=1, "
        "n_failures=0, sec_episode=0.0, out_dir=d))",
    ),
    "package_import_fisher": (
        INGEST / "fisher_twosided_main.py",
        "write_progress = _progress_marker.write_progress",
        "from speech_llm.full_duplex.common.progress_marker import write_progress",
        "g['stage_progress'](os.path.join(d, 'progress.json'), 0, 1, 2)",
    ),
}
CHILD = """
import json, os, sys, tempfile, types
try:
    import speech_llm
    sys.exit("speech_llm is importable here: the check would prove nothing")
except ImportError:
    pass
path, old, new, call = sys.argv[1:5]
src = open(path).read()
assert src.count(old) == 1, old
with tempfile.TemporaryDirectory() as d:
    os.chdir(d)
    g = {"__file__": path, "__name__": "by_path"}
    exec(compile(src.replace(old, new), path, "exec"), g)
    eval(call)
    print(json.load(open(os.path.join(d, "progress.json"))))
    os.chdir("/")
"""
MUTANTS = [*WRITERS, *LEAKS, *BY_PATH, "drift_marker", "raw_progress"]
RECIPE = Path(__file__).parents[6]  # unresolved: recipe/ is a symlink tree
SCANNED = (RECIPE / "speech_llm/full_duplex", RECIPE / "i6_experiments/users/dorian_koch")
WRITER_FILES = ("common/progress_marker.py", "workers/worker_io.py")
RAW = re.compile(r"""open\(.*progress.*["']w|json\.dump\(\s*\{\s*["']done""")  # a progress.json written by hand


def _disk_full(*_a, **_k):
    raise OSError(122, "Disk quota exceeded")


def modes(mutant) -> int:
    """[1] each writer, under umask 077 into a 0770 directory: 0660, no temp, none after a failed replace, no raise
    from a progress write."""
    bad = 0
    for name, (mod, fn, chmod, calls) in WRITERS.items():
        for label, call in calls.items():
            with contextlib.ExitStack() as st, tempfile.TemporaryDirectory() as d:
                os.chmod(d, 0o770)
                if mutant == name:
                    st.enter_context(source_mutant(mod, fn, chmod, "pass"))
                if LEAKS.get(mutant) == name:
                    st.enter_context(source_mutant(mod, fn, "os.unlink(tmp)", "pass"))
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


def parity(mutant) -> int:
    """[2] the copy writes the same bytes as worker_io.write_progress, extra fields included."""
    with contextlib.ExitStack() as st, tempfile.TemporaryDirectory() as d:
        if mutant == "drift_marker":
            st.enter_context(source_mutant(progress_marker, "write_progress", ", **extra}", "}"))
        worker_io.write_progress(3, 10.0, f"{d}/a.json", ok=2)
        progress_marker.write_progress(3, 10.0, f"{d}/b.json", ok=2)
        a, b = Path(f"{d}/a.json").read_bytes(), Path(f"{d}/b.json").read_bytes()
    ok = a == b == b'{"done": 3, "total": 10, "ok": 2}'
    print(f"  {'ok  ' if ok else 'FAIL'} the two write_progress agree: {a!r} vs {b!r}")
    return not ok


def single(mutant) -> int:
    """[3] no hand-written progress.json outside the two writers."""
    hits = []
    sources = [(p, p.read_text()) for root in SCANNED for p in root.rglob("*.py")]
    empty = [str(r) for r in SCANNED if not any(r.rglob("*.py"))]
    if empty:
        print(f"  FAIL nothing to scan in {empty}")
        return 1
    if mutant == "raw_progress":
        sources.append(
            (Path("mutant.py"), '    with open(_path, "w") as f:\n        json.dump(\n            {"done": 0}, f)\n')
        )
    for p, text in sources:
        if "/tests/" in str(p) or str(p).endswith(WRITER_FILES):
            continue
        hits += [f"{p}:{text.count(chr(10), 0, m.start()) + 1}" for m in RAW.finditer(text)]
    print(f"  {'ok  ' if not hits else 'FAIL'} progress only through write_progress: {hits or 'no other writer'}")
    return len(hits)


def by_path(mutant) -> int:
    """[4] the drivers run by path in a venv without speech_llm load the copy by path, never by package name."""
    bad = 0
    for name, (path, load, package, call) in BY_PATH.items():
        argv = [sys.executable, "-I", "-c", CHILD, str(path), load, package if mutant == name else load, call]
        r = subprocess.run(argv, capture_output=True, text=True, timeout=120, check=False)
        ok = r.returncode == 0
        bad += not ok
        print(
            f"  {'ok  ' if ok else 'FAIL'} {path.name} by path, no speech_llm: {(r.stdout + r.stderr).strip()[-300:]}"
        )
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
        bad = modes(a.mutant) + parity(a.mutant) + single(a.mutant) + by_path(a.mutant)
    finally:
        os.umask(old_umask)
    if bad:
        print("check_group_readable_writes: FAIL")
        return 1
    print("check_group_readable_writes: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

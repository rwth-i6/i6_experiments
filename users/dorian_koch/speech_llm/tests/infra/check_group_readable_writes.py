"""Guard: temp-name + ``os.replace`` writers keep the umask's mode (never mkstemp's 0600), so the group can read them.

Under umask 007 each writer must leave a 0660 file and no temp, and a failed write no temp either; ``--mutant
private_<writer>`` puts 0600 back in one, ``leak_<writer>`` drops its temp cleanup. History: ``guards.md``.
Run from the setup root: ``python3
recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_group_readable_writes.py``
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import stat
import sys
import tempfile

from i6_experiments.users.dorian_koch.misc import fused_jobs
from i6_experiments.users.dorian_koch.speech_llm.tests._guardlib import patched, run_selftest, source_mutant
from i6_experiments.users.dorian_koch.speech_llm.workers import worker_io
from speech_llm.full_duplex.common import progress_marker

PRIVATE = 'os.fdopen(os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"'
WRITERS = {  # mutant -> (label, module, function, call(dir) -> written path, the open() the mutant replaces)
    "private_fused": (
        "fused_jobs._atomic_write_json (capture records, fused_status.json)",
        fused_jobs,
        "_atomic_write_json",
        lambda d: (fused_jobs._atomic_write_json(f"{d}/captures/b/rec", {"a": 1}), f"{d}/captures/b/rec")[1],
        'open(tmp, "x", encoding="utf-8"',
    ),
    "private_worker": (
        "worker_io.write_progress (workers' progress.json)",
        worker_io,
        "write_progress",
        lambda d: (worker_io.write_progress(1, 2, f"{d}/progress.json"), f"{d}/progress.json")[1],
        'open(tmp, "x"',
    ),
    "private_marker": (
        "progress_marker.write_progress (GPU drivers' progress.json)",
        progress_marker,
        "write_progress",
        lambda d: (progress_marker.write_progress(1, 2, f"{d}/progress.json"), f"{d}/progress.json")[1],
        'open(tmp, "x"',
    ),
}


MUTANTS = [*WRITERS, *(m.replace("private_", "leak_") for m in WRITERS)]


def _disk_full(*_a, **_k):
    raise OSError(122, "Disk quota exceeded")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return run_selftest(__file__, sorted(MUTANTS))
    old_umask = os.umask(0o007)
    bad = 0
    try:
        for name, (label, mod, fn, call, opener) in WRITERS.items():
            with contextlib.ExitStack() as st, tempfile.TemporaryDirectory() as d:
                if a.mutant == name:
                    st.enter_context(source_mutant(mod, fn, opener, PRIVATE))
                if a.mutant == name.replace("private_", "leak_"):
                    st.enter_context(source_mutant(mod, fn, "os.unlink(tmp)", "pass"))
                with patched(os, "replace", _disk_full), contextlib.suppress(OSError):
                    call(d)  # the final replace fails: no temp may stay behind
                failed_left = [x for _, _, fs in os.walk(d) for x in fs]
                path = call(d)
                mode = stat.S_IMODE(os.stat(path).st_mode)
                with open(path) as f:
                    json.load(f)
                left = [x for _, _, fs in os.walk(d) for x in fs if x not in ("rec", "progress.json")]
                ok = mode == 0o660 and not left and not failed_left
                bad += not ok
                print(
                    f"  {'ok  ' if ok else 'FAIL'} {label}: mode {mode:o}, temps left {left}, "
                    f"after a failed replace {failed_left}"
                )
    finally:
        os.umask(old_umask)
    if bad:
        print("check_group_readable_writes: FAIL (a writer hides its file from the group)")
        return 1
    print("check_group_readable_writes: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

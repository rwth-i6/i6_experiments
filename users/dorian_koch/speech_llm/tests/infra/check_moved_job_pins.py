"""Guard: a moved Job module whose classes pin their old ``__module__`` keeps their sis hashes, and a pickle of them
(a ``job.save``) loads in a fresh process the way a Sisyphus worker loads it: the old name resolves through
``legacy_names`` to the moved module, never to the comment-only stub left at the old path.

CAN FAIL: the hash of an unpinned copy differs; with the old-name finder removed, the old name hits the stub.

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_moved_job_pins.py
"""

import importlib
import os
import pickle
import subprocess
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe" / "sisyphus")]
from sisyphus import tk  # noqa: E402
from sisyphus.tools import sis_hash  # noqa: E402

#: (moved module, old module, class, sis hash on main before the move)
PINS = [
    ("speech_llm.full_duplex.evaluations.openaudiobench.score", "speech_llm.full_duplex.openaudiobench.score",
     "OABReplies", "clxFFtSZQ2vs"),
    ("speech_llm.full_duplex.evaluations.openaudiobench.score", "speech_llm.full_duplex.openaudiobench.score",
     "OABScore", "jXwRAtkBuK1L"),
]  # fmt: skip
#: a frozen OABReplies value (hash-overwritten paths: the same in every setup) and its hash on main
REPLIES_HASH = "p3NYowDzj9NF"

#: a fresh interpreter, as a worker: recipe on sys.path, then unpickle; argv[1] = "strip" removes the old-name finder
CHILD = r"""
import pickle, sys
sys.path[:0] = [sys.argv[2], sys.argv[2] + "/sisyphus"]
if sys.argv[1] == "strip":
    import speech_llm.full_duplex.legacy_names as L
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, L._OldNameFinder)]
obj = pickle.loads(sys.stdin.buffer.read())
print("LOADED", type(obj).__module__, sys.modules[type(obj).__module__].__file__)
"""

FAILS = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def child(data: bytes, mode: str) -> str:
    env = {**os.environ, "PYTHONPATH": ""}
    r = subprocess.run([sys.executable, "-c", CHILD, mode, str(SETUP / "recipe")], input=data, capture_output=True,
                       cwd=SETUP, env=env, check=False)  # fmt: skip
    out = r.stdout.decode() + r.stderr.decode()
    return next((ln for ln in out.splitlines() if ln.startswith("LOADED")), out.strip().splitlines()[-1])


def main():
    for new, old, name, want in PINS:
        cls = getattr(importlib.import_module(new), name)
        check(cls.__module__ == old and sis_hash(cls) == want, f"{name}: pinned to {old}, sis hash {want} as on main")
    R = importlib.import_module(PINS[0][0]).OABReplies
    inst = R(*(tk.Path(f"/{k}", hash_overwrite=k) for k in ("r", "s", "a")))
    check(sis_hash(inst) == REPLIES_HASH, f"an OABReplies value hashes {REPLIES_HASH} as on main")
    unpinned = type("OABReplies", (), {"__module__": PINS[0][0], "__qualname__": "OABReplies"})
    check(sis_hash(unpinned) != PINS[0][3], "CAN FAIL: the same class under its new module hashes differently")
    data = pickle.dumps(inst)
    got = child(data, "keep")
    new_file = importlib.import_module(PINS[0][0]).__file__
    check(got == f"LOADED {PINS[0][1]} {new_file}", f"a fresh process unpickles it from the moved module ({got})")
    got = child(data, "strip")
    check(not got.startswith("LOADED"), f"CAN FAIL: without the old-name finder the stub is hit ({got[-90:]})")
    print("check_moved_job_pins:", "FAILED" if FAILS else "OK")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())

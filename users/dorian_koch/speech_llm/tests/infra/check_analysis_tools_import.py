"""Guard: an analysis tool that is run from ``<setup>/analysis/`` imports there.

The bug this exists for (2026-12-05 review): ``bench_audio_export.py`` is documented to run from ``analysis/`` (its data
paths are all ``../``) but put ``"recipe"`` on ``sys.path``, i.e. ``analysis/recipe``, which does not exist, so its
``i6_experiments`` import failed (``ModuleNotFoundError``) before it did anything.

Every ``recipe/speech_llm/full_duplex/analysis_tools/*.py`` that both edits ``sys.path`` and names ``../`` paths (the
run-from-``analysis/`` tools that import recipe code) has its module level executed (imports, constants; not
``main()``) in a fresh setup-venv process whose cwd is ``analysis/``, with no ``PYTHONPATH``. CAN FAIL: the pre-fix
``sys.path.insert(0, "recipe")`` (``mutant``) must fail.

Run from the setup root (or a worktree view), seconds:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_analysis_tools_import.py
"""

import glob
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = "recipe/speech_llm/full_duplex/analysis_tools"
#: execs the tool's source as a module (``__name__`` is not ``__main__``: ``main()`` does not run)
#: and prints where its ``i6_experiments`` came from (the tree under test, not another checkout)
RUNNER = (
    "import sys; src = sys.stdin.read(); exec(compile(src, sys.argv[1], 'exec'), {'__name__': 'guard_import'}); "
    "import i6_experiments; print('I6_FROM', i6_experiments.__path__[0])"
)
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name}{'' if ok or not detail else f'  ({detail})'}", flush=True)
    if not ok:
        FAILS.append(name)


def imports_from_analysis(path, src):
    """Run ``src`` (as ``path``) from an ``analysis/``-like dir of THIS tree -> (ok, the last stderr line). Not the
    setup's own ``analysis/``: in a worktree view that is a symlink into the main setup, whose recipe would be the one
    imported (2026-12-05 review). A fresh dir next to ``recipe/`` stands in for it (the tool reads ``../recipe``)."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.setdefault("CUDA_HOME", "/usr")
    here = tempfile.mkdtemp(prefix=".check_analysis_import_", dir=os.getcwd())
    try:
        r = subprocess.run(
            [os.path.abspath(".venv/bin/python"), "-c", RUNNER, os.path.basename(path)],
            input=src,
            text=True,
            capture_output=True,
            cwd=here,
            env=env,
            timeout=300,
            check=False,
        )
    finally:
        shutil.rmtree(here, ignore_errors=True)  # this run's own temp dir
    last = (r.stderr.strip().splitlines() or [""])[-1]
    origin = next((ln.split(None, 1)[1] for ln in r.stdout.splitlines() if ln.startswith("I6_FROM ")), "")
    ours = os.path.realpath("recipe/i6_experiments")
    if r.returncode == 0 and os.path.realpath(origin) != ours:
        return False, f"imported i6_experiments from {origin}, not this tree's {ours}"
    return r.returncode == 0, last


def main():
    assert os.path.isdir("analysis") and os.path.isdir(TOOLS), "run from the setup root (or a worktree view)"
    tools = []
    for p in sorted(glob.glob(f"{TOOLS}/*.py")):
        src = Path(p).read_text()
        if "sys.path.insert" in src and '"../' in src:
            tools.append((p, src))
    check("the run-from-analysis/ tools that import recipe code are found", any(
        p.endswith("/bench_audio_export.py") for p, _ in tools), [p for p, _ in tools])  # fmt: skip
    for p, src in tools:
        ok, last = imports_from_analysis(p, src)
        check(f"{os.path.basename(p)} imports from analysis/", ok, last)
    p, src = next(((p, s) for p, s in tools if p.endswith("/bench_audio_export.py")), (None, None))
    if src is not None:
        anchor = 'sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), "recipe"))'
        check("mutant anchor present", anchor in src)
        ok, last = imports_from_analysis(p, src.replace(anchor, 'sys.path.insert(0, "recipe")'))
        check("mutant: the pre-fix sys.path.insert(0, \"recipe\") fails to import", not ok and "i6_experiments" in last,
              last)  # fmt: skip
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

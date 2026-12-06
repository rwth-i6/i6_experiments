"""Guard: no recipe assert does the work, so ``python -O`` builds the same graph.

2026-12-06 (post-hoc review of the track_rl_v2 restructure): ``track_persona_ab2h`` wrote a judge group's baseline
inside an assert (``assert _GROUP_BASE.setdefault(group, baseline) == baseline``); under ``-O`` the group kept no
baseline and ``ab2h_finalize`` rated it against ``AB2H_BASELINE``.
  [1] no assert under ``sis_recipe/`` calls a mutating method (``setdefault``, ``pop``, ``append``, ``update``, ...) or
      a ``register*`` function in its test (AST). CAN FAIL: the pre-fix line is flagged.
  [2] the real ``ab2h_group_baseline`` under ``python -O`` (a subprocess, ``__debug__`` False) records the group's
      baseline. CAN FAIL: the pre-fix body under ``-O`` leaves the table empty.

Run from the setup root: ``CUDA_HOME=/usr .venv/bin/python
recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_recipe_assert_side_effects.py``.
"""

import ast
import pathlib
import subprocess
import sys

RECIPE = pathlib.Path("recipe/speech_llm/full_duplex/sis_recipe")
MUTATORS = {"setdefault", "pop", "popitem", "append", "extend", "insert", "remove", "update", "add", "clear",
            "discard", "write", "write_text", "mkdir", "unlink"}  # fmt: skip
PRE_FIX = "assert _GROUP_BASE.setdefault(group, baseline) == baseline, f'judge group {group} mixes baselines'"
FAIL = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAIL.append(what)


def side_effect_asserts(src: str, where: str) -> list[str]:
    """``where:line`` of every assert in ``src`` whose test calls a mutator or a ``register*`` function."""
    out = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Assert):
            continue
        for call in (c for c in ast.walk(node.test) if isinstance(c, ast.Call)):
            f = call.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if name in MUTATORS or name.startswith("register"):
                out.append(f"{where}:{node.lineno} {name}")
    return out


# [1]
hits = [h for p in sorted(RECIPE.rglob("*.py")) for h in side_effect_asserts(p.read_text(), str(p))]
check(len(list(RECIPE.rglob("*.py"))) > 50, f"[1] scanned {RECIPE} ({len(list(RECIPE.rglob('*.py')))} files)")
check(not hits, f"[1] no assert with a side effect in the recipe ({hits})")
check(bool(side_effect_asserts(PRE_FIX, "pre-fix")), "[1] can fail: the pre-fix ab2h line is flagged")

# [2]
DRIVER = """
import os, sys, textwrap
os.environ.setdefault("CUDA_HOME", "/usr")
sys.path[:0] = ["recipe", "recipe/sisyphus"]
import sisyphus.job
from speech_llm.full_duplex.sis_recipe.doriank.tracks.persona import track_persona_ab2h as A
assert False, "unreachable under -O"
if sys.argv[1] == "pre_fix":
    src = '''
def ab2h_group_baseline(group, baseline):
    assert not _STATE.get("finalized"), group
    PRE_FIX
'''.replace("PRE_FIX", sys.argv[2])
    exec(textwrap.dedent(src), vars(A))
A.ab2h_group_baseline("guard_group", A.AB2H_BASELINE_0929)
print(f"debug={__debug__} base={A._GROUP_BASE.get('guard_group')}")
"""


def driven(case: str) -> str:
    """The driver's last line under ``python -O`` (``case`` real or pre_fix)."""
    r = subprocess.run([sys.executable, "-O", "-c", DRIVER, case, PRE_FIX], capture_output=True, text=True, check=False)
    lines = r.stdout.strip().splitlines()
    return lines[-1] if r.returncode == 0 and lines else f"exit {r.returncode}: {r.stderr[-300:]}"


got = driven("real")
check(got == "debug=False base=ab2_base_0929", f"[2] the real ab2h_group_baseline under -O records it ({got})")
got = driven("pre_fix")
check(got == "debug=False base=None", f"[2] can fail: the pre-fix body under -O records nothing ({got})")
print("FAIL" if FAIL else "ALL CHECKS PASSED")
sys.exit(1 if FAIL else 0)

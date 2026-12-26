"""Guard: the old dotted name of a moved module (``full_duplex/legacy_names.py``: ``MOVED``, ``RENAMED``) is the moved
module itself.

The old-name finder keeps old names importable for jobs set up before a move. For every entry, imported
old-name-first and new-name-first (each in a fresh process):
the old name gives the same object as the new one, and that module keeps its canonical identity (``__name__``,
``__spec__.name``, ``sys.modules[__name__]``, ``inspect.getmodule`` of what it defines), so loggers, pickles and
tracebacks name the new module. ``-m <old name>`` runs the new module.
CAN FAIL: a finder whose ``exec_module`` leaves the alias name in ``__name__`` (Gemini review, 2026-12-06).

Run from the setup root (setup venv, CPU, ~1 min):
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_moshi_family_aliases.py
"""

import os
import subprocess
import sys

FD = os.path.join(os.getcwd(), "recipe", "speech_llm", "full_duplex")
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join([FD, os.path.join(os.getcwd(), "recipe")]), "CUDA_HOME": "/usr"}

#: run in a fresh process: argv[1] = old | new | mutant; prints one line per broken alias, then "N checked"
CHILD = r"""
import importlib, inspect, sys
import speech_llm.full_duplex.legacy_names as ln

mode = sys.argv[1]
if mode == "mutant":  # the bug the guard exists for: the alias name left in __name__
    def exec_module(self, module):
        alias = module.__spec__.name
        module.__spec__ = module.__spec__.loader_state
        module.__name__ = alias
    ln._OldNameFinder.exec_module = exec_module
bad = []
names = {ln.PREFIX + o: ln.full_name(ln.PREFIX + o) for o in ln._NAMES}
for old, new in sorted(names.items()):
    first, second = (new, old) if mode == "new" else (old, new)
    a = importlib.import_module(first)
    b = importlib.import_module(second)
    mod = sys.modules[new]
    own = [v for v in vars(mod).values() if (inspect.isfunction(v) or inspect.isclass(v)) and v.__module__ == new]
    why = [w for w, ok in (
        ("old is not new", a is b is mod),
        (f"__name__ {mod.__name__!r}", mod.__name__ == new),
        (f"__spec__.name {mod.__spec__.name!r}", mod.__spec__.name == new),
        ("sys.modules[__name__] is not it", sys.modules.get(mod.__name__) is mod),
        ("inspect.getmodule of its own definitions", all(inspect.getmodule(v) is mod for v in own[:3])),
    ) if not ok]
    if why:
        bad.append(f"{old} -> {new}: {'; '.join(why)}")
print("\n".join(bad))
print(len(names), "checked")
"""


def run(mode):
    r = subprocess.run(
        [sys.executable, "-c", CHILD, mode], env=ENV, capture_output=True, check=False, text=True, timeout=600
    )
    assert r.returncode == 0, f"{mode}: exit {r.returncode}\n{r.stderr[-3000:]}"
    lines = [ln for ln in r.stdout.strip().split("\n") if ln]
    return lines[:-1], lines[-1]


def main() -> int:
    failures = []
    for mode in ("old", "new"):
        bad, summary = run(mode)
        print(f"{'ok  ' if not bad else 'FAIL'} {mode}-name first: {summary}, {len(bad)} broken", *bad[:5], sep="\n  ")
        failures += bad
    bad, summary = run("mutant")
    print(f"{'ok  ' if bad else 'FAIL'} CAN FAIL: alias name left in __name__ -> {len(bad)} of {summary} flagged")
    if not bad:
        failures.append("mutant not flagged")
    cmd = [sys.executable, "-m", "speech_llm.full_duplex.moshi_family.knowledge_voices", "--help"]
    r = subprocess.run(cmd, env=ENV, capture_output=True, check=False, text=True, timeout=300)
    ok = r.returncode == 0 and "knowledge_voices" in r.stdout
    print(f"{'ok  ' if ok else 'FAIL'} -m moshi_family.knowledge_voices (old name) runs the moved module")
    if not ok:
        failures.append(f"-m old name: exit {r.returncode} {r.stderr[-500:]}")
    print("FAILURES:", failures if failures else "none")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

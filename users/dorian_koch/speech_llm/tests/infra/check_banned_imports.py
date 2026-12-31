"""Guard: no import hacks in our code (ruff TID251, ``users/dorian_koch/ruff.toml``): ``sys.path``,
``importlib.util.spec_from_file_location``, ``importlib.machinery.SourceFileLoader`` and ``runpy.run_path`` are banned
outside the guards; our packages come from the import root (``speech_llm/lib/import_root.py``).

  [1] ruff with TID251 over both trees (``users/dorian_koch``, ``full_duplex``) finds nothing unmarked.
  [2] ratchet: the ``# noqa: TID251`` lines (legitimate sites: third-party checkouts, RETURNN, a Sisyphus task after
      its chdir, scripts run by hand) number exactly ``CAP``; more fails, fewer fails until ``CAP`` is lowered.
  [3] each banned API, in a probe file placed in each tree (``--stdin-filename``), is flagged; in ``tests/`` not.
Mutants: ``injected_hack`` (an unmarked hack in the scan), ``extra_noqa`` (one more marked site), ``ban_off`` (the
rule switched off). Run from the setup root via run_guards.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

RECIPE = Path("recipe")
CONFIG = RECIPE / "i6_experiments/users/dorian_koch/ruff.toml"
TREES = (RECIPE / "i6_experiments/users/dorian_koch", RECIPE / "speech_llm/full_duplex")
#: the noqa-marked TID251 lines outside the guards on 2026-12-31; may only go down
CAP = 67
NOQA = re.compile(r"#\s*noqa:[^#\n]*\bTID251\b")
PROBES = {
    "sys.path": "import sys\n\nsys.path.insert(0, '/x')\n",
    "spec_from_file_location": "import importlib.util\n\nimportlib.util.spec_from_file_location('m', '/x.py')\n",
    "SourceFileLoader": "from importlib.machinery import SourceFileLoader\n\nSourceFileLoader('m', '/x.py')\n",
    "runpy.run_path": "import runpy\n\nrunpy.run_path('/x.py')\n",
}
MUTANTS = ["injected_hack", "extra_noqa", "ban_off"]


def _ruff(args: list[str], mutant: str | None, stdin: str | None = None) -> list[dict]:
    extra = ["--extend-ignore", "TID251"] if mutant == "ban_off" else []
    cmd = [".venv/bin/ruff", "check", "--config", str(CONFIG), "--select", "TID251", *extra, "--output-format",
           "json", "--no-cache", *args]  # fmt: skip
    r = subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=False)
    assert r.returncode in (0, 1), r.stderr[-500:]
    return json.loads(r.stdout or "[]")


def unmarked(mutant: str | None) -> list[str]:
    """[1]"""
    hits = _ruff([str(t) for t in TREES], mutant)
    if mutant == "injected_hack":
        probe = TREES[0] / "speech_llm/lib/_probe.py"
        hits += _ruff(["--stdin-filename", str(probe), "-"], None, PROBES["sys.path"])
    return [f"{h['filename']}:{h['location']['row']}: {h['message']}" for h in hits]


def noqa_lines(mutant: str | None) -> list[str]:
    """[2] every ``# noqa: TID251`` line outside the guards."""
    lines = [f"{p}:{i}" for t in TREES for p in sorted(t.rglob("*.py")) if "tests" not in p.relative_to(t).parts
             for i, line in enumerate(p.read_text().splitlines(), 1) if NOQA.search(line)]  # fmt: skip
    return [*lines, "mutant.py:1"] if mutant == "extra_noqa" else lines


def probes(mutant: str | None) -> list[str]:
    """[3]"""
    bad = []
    for tree in TREES:
        for name, src in PROBES.items():
            flagged = _ruff(["--stdin-filename", str(tree / "_probe.py"), "-"], mutant, src)
            if not flagged:
                bad.append(f"{name} not flagged in {tree}")
        if _ruff(["--stdin-filename", str(tree / "tests/_probe.py"), "-"], mutant, PROBES["sys.path"]):
            bad.append(f"{tree}/tests/ flagged: the guards are exempt (ruff.toml per-file-ignores)")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    a = ap.parse_args()
    if not CONFIG.is_file():
        print(f"FAIL run from the setup root ({CONFIG} missing)")
        return 1
    bad = 0
    hits = unmarked(a.mutant)
    bad += bool(hits)
    print(f"[{'ok' if not hits else 'FAIL'}] [1] no unmarked import hack" + "".join(f"\n   - {h}" for h in hits))
    marked = noqa_lines(a.mutant)
    ok = len(marked) == CAP
    bad += not ok
    why = "" if ok else (" (more than the cap)" if len(marked) > CAP else f" (fewer: lower CAP to {len(marked)})")
    print(f"[{'ok' if ok else 'FAIL'}] [2] {len(marked)} '# noqa: TID251' lines, cap {CAP}{why}")
    missed = probes(a.mutant)
    bad += bool(missed)
    print(f"[{'ok' if not missed else 'FAIL'}] [3] every banned API flagged in both trees, not in tests/"
          + "".join(f"\n   - {m}" for m in missed))  # fmt: skip
    print("check_banned_imports: " + ("FAIL" if bad else "OK"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

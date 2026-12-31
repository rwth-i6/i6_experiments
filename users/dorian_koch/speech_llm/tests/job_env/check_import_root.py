"""Guard: the import root (``lib/import_root.py``) makes ``i6_experiments`` and ``speech_llm`` importable in every
worker env our job code builds, and nothing else of ``recipe/``.

  [1] ``import_root()`` on a throwaway recipe tree (the real source file, copied): 8 processes at once all get the
      same dir, holding exactly the two RELATIVE symlinks, no temp dir left; ``recipe_root()`` imported THROUGH the
      import root still names the recipe dir; a symlink there (a worktree view's link to the main setup's) is
      replaced by a real dir, also by 8 processes at once (the losers' unlink of the winner's dir is tolerated; the
      race window is too small for a mutant to hit reliably); a foreign dir is refused; imported through a RELATIVE
      path (``PYTHONPATH=recipe``), ``import_root()`` is still absolute and ``worker_pythonpath()`` imports both
      packages in a child started from another cwd; a tree without ``speech_llm`` (a setup without that repo) still
      gets its import root.
  [2] the real env builders (``worker_env`` in its modes, ``run_worker_script`` with and without a replacing
      ``extra_env`` PYTHONPATH, ``run_offline_driver``, ``WorkerProc``), with the guard's own PYTHONPATH removed: a
      fresh interpreter (``-s -P``, cwd a temp dir) with that env imports
      ``i6_experiments.users.dorian_koch.speech_llm.workers.worker_io`` and ``speech_llm.full_duplex.common``, and
      finds neither ``sisyphus`` nor ``i6_core``, nor ``moshi`` in ``recipe/moshi`` (``pythonpath="moshi"`` asks for
      the recipe root and so its moshi).
  [3] a driver run by path from ``users/dorian_koch/`` (``personaplex_offline_inference.py --help``; its dir is
      ``sys.path[0]``, where ``speech_llm`` is the i6 package itself), with the job's PYTHONPATH from cwd ``/``: exits
      0, ``speech_llm`` unbound or the recipe's, one ``_MovedFinder`` (review 2026-12-31: the i6 ``__init__`` bound
      itself a second time as top-level ``speech_llm``).
Mutants: ``no_root`` (the builder drops the import root), ``recipe_root_on_path`` (``recipe/`` instead of the import
root), ``absolute_links``, ``no_view_repair``, ``walker_stops_at_root``, ``needs_speech_llm`` (source mutants of the
copied file), ``bind_shadowed`` (the i6 ``__init__`` binds whatever ``speech_llm`` it finds). The
relative-path case has no mutant: CPython makes an imported module's ``__file__`` absolute even from a relative
``sys.path`` entry (3.9 and 3.12), so a ``Path(__file__)`` walk cannot go relative; the case pins that. Run via
run_guards.py.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import i6_experiments.users.dorian_koch.speech_llm.common as common
from i6_experiments.users.dorian_koch.speech_llm.lib import import_root as ir
from i6_experiments.users.dorian_koch.speech_llm.lib import inference_harness
from i6_experiments.users.dorian_koch.speech_llm.tests._guardlib import patched, run_selftest
from i6_experiments.users.dorian_koch.speech_llm.workers import asr_worker_client

SOURCE_MUTANTS = {  # mutant -> (old, new) in the copied import_root.py
    "absolute_links": ("os.symlink(os.path.join(os.pardir, n),", "os.symlink(os.path.join(rec, n),"),
    "no_view_repair": ("    if os.path.islink(root):\n", "    if False:\n"),
    "walker_stops_at_root": ("if p.name != IMPORT_ROOT_NAME and (p", "if (p"),
    "needs_speech_llm": (
        '/ "i6_experiments").exists():',
        '/ "i6_experiments").exists() and (p / "speech_llm").exists():',
    ),
}
DRIVERS = ["personaplex_offline_inference.py"]
DRIVER_PKG = "i6_experiments.users.dorian_koch.speech_llm"
DRIVER_MUTANTS = {"bind_shadowed": ("if _spec is not None and os.path.realpath(", "if True or (")}
MUTANTS = ["no_root", "recipe_root_on_path", *SOURCE_MUTANTS, *DRIVER_MUTANTS]
DRIVER_CHILD = r"""
import importlib.util, json, os, runpy, sys
script, init, old, new = sys.argv[1:5]
sys.path.insert(0, os.path.dirname(os.path.realpath(script)))  # as `python <script>` does
if old:  # the mutant: the package __init__ from mutated source
    spec = importlib.util.spec_from_file_location(sys.argv[5], init, submodule_search_locations=[os.path.dirname(init)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    src = open(init).read()
    assert src.count(old) == 1, "mutant anchor not in the __init__ once"
    exec(compile(src.replace(old, new), init, "exec"), mod.__dict__)
sys.argv = [script, "--help"]
code = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as e:
    code = e.code or 0
sl = sys.modules.get("speech_llm")
finders = [f for f in sys.meta_path if type(f).__name__ == "_MovedFinder"]
print(json.dumps({"exit": code, "speech_llm": getattr(sl, "__file__", None), "finders": len(finders)}))
"""


TREE_CHILD = """
import json, sys
sys.path.insert(0, sys.argv[1])
from i6_experiments.users.dorian_koch.speech_llm.lib import import_root as ir
try:
    print(json.dumps({"root": ir.import_root(), "recipe": ir.recipe_root(), "pythonpath": ir.worker_pythonpath()}))
except RuntimeError as e:
    print(json.dumps({"error": str(e)}))
"""
ENV_CHILD = """
import importlib, importlib.util, json
out = {}
for name in ("i6_experiments.users.dorian_koch.speech_llm.workers.worker_io", "speech_llm.full_duplex.common"):
    try:
        importlib.import_module(name)
        out[name] = "ok"
    except Exception as e:
        out[name] = f"{type(e).__name__}: {e}"
for name in ("sisyphus", "i6_core", "moshi"):
    spec = importlib.util.find_spec(name)
    out[name] = spec.origin if spec else None
print(json.dumps(out))
"""


def _tree(tmp: str, mutant: str | None, speech_llm: bool = True) -> Path:
    """``tmp/recipe`` with the two packages, the real ``import_root.py`` (or its source mutant) at its real path."""
    rec = Path(tmp) / "recipe"
    lib = rec / "i6_experiments/users/dorian_koch/speech_llm/lib"
    lib.mkdir(parents=True)
    for d in (rec / "i6_experiments", rec / "i6_experiments/users", lib.parent, lib):
        (d / "__init__.py").write_text("")
    if speech_llm:
        (rec / "speech_llm").mkdir()
        (rec / "speech_llm/__init__.py").write_text("")
    src = Path(ir.__file__).read_text()
    if mutant in SOURCE_MUTANTS:
        old, new = SOURCE_MUTANTS[mutant]
        assert src.count(old) == 1, f"mutant {mutant}: {old!r} not in import_root.py once"
        src = src.replace(old, new)
    (lib / "import_root.py").write_text(src)
    return rec


def _child(path: str, py: str = sys.executable) -> list[str]:
    return [py, "-s", *(["-P"] if py == sys.executable else []), "-c", TREE_CHILD, path]


def _race(rec: Path, n: int = 8) -> tuple[set, list[int]]:
    """``n`` processes calling ``import_root()`` at once: the roots they print, their exit codes."""
    env = {"PATH": os.environ["PATH"]}
    procs = [subprocess.Popen(_child(str(rec)), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd="/",
                              env=env) for _ in range(n)]  # fmt: skip
    outs = [p.communicate()[0] for p in procs]
    return {json.loads(o).get("root") if o.strip() else None for o in outs}, [p.returncode for p in procs]


def _call(path: str, cwd: str = "/", py: str = sys.executable) -> dict:
    r = subprocess.run(_child(path, py), capture_output=True, text=True, cwd=cwd, env={"PATH": os.environ["PATH"]},
                       check=False)  # fmt: skip
    assert r.returncode == 0, r.stderr[-500:]
    return json.loads(r.stdout)


def _is_import_root(root: Path) -> bool:
    names = sorted(os.listdir(root)) if root.is_dir() and not root.is_symlink() else []
    return names == sorted(ir.PACKAGES) and all(os.readlink(root / n) == os.path.join("..", n) for n in names)


def check_tree(mutant: str | None) -> list[str]:
    """[1]"""
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        rec = _tree(tmp, mutant)
        root = rec / ir.IMPORT_ROOT_NAME
        got, rcs = _race(rec)
        left = [n for n in os.listdir(rec) if n.startswith(ir.IMPORT_ROOT_NAME + ".")]
        if got != {str(root)} or any(rcs) or not _is_import_root(root) or left:
            bad.append(f"8 racing creators: roots {got}, rcs {rcs}, links ok {_is_import_root(root)}, temps {left}")
        via = _call(str(root))  # the module imported through the import root
        if via.get("recipe") != str(rec):
            bad.append(f"recipe_root() through the import root: {via}, want {rec}")
        for py in [sys.executable] + (["/usr/bin/python3"] if os.path.exists("/usr/bin/python3") else []):
            rel = _call("recipe", cwd=tmp, py=py)  # sys.path gets the RELATIVE "recipe", as PYTHONPATH=recipe would
            probe = "import i6_experiments.users.dorian_koch, speech_llm"
            r = subprocess.run([sys.executable, "-s", "-P", "-c", probe],
                               env={"PATH": os.environ["PATH"], "PYTHONPATH": rel.get("pythonpath", "")}, cwd="/",
                               capture_output=True, text=True, check=False)  # fmt: skip
            if rel.get("root") != str(root) or r.returncode:
                bad.append(f"{py} via a relative path: {rel}; a child at cwd / with its worker_pythonpath: "
                           f"rc {r.returncode} {r.stderr[-200:]}")  # fmt: skip

    with tempfile.TemporaryDirectory() as tmp:  # a worktree view's link to the main setup's import root
        rec = _tree(tmp, mutant)
        root = rec / ir.IMPORT_ROOT_NAME
        other = Path(tmp) / "main_import_root"
        other.mkdir()
        root.symlink_to(other)
        got, rcs = _race(rec)  # every job of a fresh view starts at once
        left = [n for n in os.listdir(rec) if n.startswith(ir.IMPORT_ROOT_NAME + ".")]
        if got != {str(root)} or any(rcs) or not _is_import_root(root) or left:
            bad.append(f"a symlinked import root (a view linked to main's), 8 racing repairs: roots {got}, rcs {rcs}, "
                       f"links ok {_is_import_root(root)}, temps {left}")  # fmt: skip

    with tempfile.TemporaryDirectory() as tmp:
        rec = _tree(tmp, mutant)
        root = rec / ir.IMPORT_ROOT_NAME
        root.mkdir()
        (root / "stray").write_text("")
        if "error" not in _call(str(rec)):
            bad.append("a foreign dir at the import root was accepted")

    with tempfile.TemporaryDirectory() as tmp:  # a setup without the speech_llm repo
        rec = _tree(tmp, mutant, speech_llm=False)
        got = _call(str(rec))
        if got.get("root") != str(rec / ir.IMPORT_ROOT_NAME):
            bad.append(f"a tree without speech_llm: {got}")
    return bad


def _builders(tmp: str) -> dict:
    """{name: (wants the recipe's moshi, fn() -> env)}: the real builders, nothing spawned."""

    def script_env(extra_env=None) -> dict:
        envs = []
        with patched(common.subprocess, "run", lambda cmd, env=None, **kw: envs.append(env)):
            common.run_worker_script("/venv/python", "/w.py", [], log_label="t", extra_env=extra_env)
        return envs[0]

    def offline_env() -> dict:
        collect = []
        inference_harness.run_offline_driver(python_exe="/venv/python", module="speech_llm.x", collect=collect)
        return collect[0][1]

    def workerproc_env() -> dict:
        class Stop(Exception):
            pass

        envs = []

        def popen(argv, env=None, **kw):
            envs.append(env)
            raise Stop

        with patched(asr_worker_client.subprocess, "Popen", popen), contextlib.suppress(Stop):
            asr_worker_client.WorkerProc(["/venv/python", "/w.py"], "t")
        return envs[0]

    return {
        "worker_env(pythonpath=None)": (False, lambda: common.worker_env(offline=False, pythonpath=None)),
        "worker_env(pythonpath='lib')": (False, lambda: common.worker_env(offline=False, pythonpath="lib")),
        "worker_env(pythonpath='moshi')": (True, lambda: common.worker_env(offline=False, pythonpath="moshi")),
        "run_worker_script": (False, script_env),
        "run_worker_script(extra_env PYTHONPATH)": (False, lambda: script_env({"PYTHONPATH": tmp})),
        "run_offline_driver": (False, offline_env),
        "WorkerProc": (False, workerproc_env),
    }


def _builder_impl(mutant: str | None):
    """``worker_pythonpath``, or the mutant's broken one."""
    if mutant == "no_root":
        return lambda *e, inherited=None: os.pathsep.join(filter(None, [*e, inherited]))
    if mutant == "recipe_root_on_path":
        return lambda *e, inherited=None: os.pathsep.join(filter(None, [*e, common.recipe_root(), inherited]))
    return ir.worker_pythonpath


def _verdict(out: dict, wants_moshi: bool, recipe_moshi: str) -> list[str]:
    why = [f"{k}: {v}" for k, v in out.items() if "." in k and v != "ok"]
    why += [f"{k} found at {out[k]}" for k in ("sisyphus", "i6_core") if out[k] and not wants_moshi]
    from_recipe = bool(out["moshi"]) and os.path.realpath(out["moshi"]).startswith(recipe_moshi + os.sep)
    if from_recipe != wants_moshi:
        why.append(f"moshi from {out['moshi']} (want the recipe's: {wants_moshi})")
    return why


def check_envs(mutant: str | None) -> list[str]:
    """[2]"""
    bad = []
    recipe_moshi = os.path.realpath(os.path.join(common.recipe_root(), "moshi"))
    impl = _builder_impl(mutant)
    saved = os.environ.pop("PYTHONPATH", None)  # run_guards' recipe/ must not leak into the built envs
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for name, (wants_moshi, fn) in _builders(tmp).items():
                with patched(common, "worker_pythonpath", impl), patched(asr_worker_client, "worker_pythonpath", impl):
                    env = fn()
                r = subprocess.run([sys.executable, "-s", "-P", "-c", ENV_CHILD], env=env, cwd=tmp,
                                   capture_output=True, text=True, timeout=300, check=False)  # fmt: skip
                why = [f"child failed: {r.stderr[-300:]}"] if r.returncode else []
                if not why:
                    why = _verdict(json.loads(r.stdout.strip().splitlines()[-1]), wants_moshi, recipe_moshi)
                print(f"  {'ok  ' if not why else 'FAIL'} {name}: {why or 'our two packages, nothing else'}")
                bad += [f"{name}: {w}" for w in why]
    finally:
        if saved is not None:
            os.environ["PYTHONPATH"] = saved
    return bad


def _run_driver(driver: str, mutant: str | None) -> dict:
    rec = ir.recipe_root()
    script = os.path.join(rec, "i6_experiments/users/dorian_koch", driver)
    init = os.path.join(rec, "i6_experiments/users/dorian_koch/speech_llm/__init__.py")
    old, new = DRIVER_MUTANTS.get(mutant, ("", ""))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=ir.worker_pythonpath(), CUDA_HOME=env.get("CUDA_HOME", "/usr"))
    py = os.path.join(os.path.dirname(rec), ".venv", "bin", "python")
    argv = [py, "-s", "-c", DRIVER_CHILD, script, init, old, new, DRIVER_PKG]
    r = subprocess.run(argv, env=env, cwd="/", capture_output=True, text=True, timeout=300, check=False)
    if r.returncode:
        return {"error": r.stderr.strip()[-400:]}
    return json.loads(r.stdout.strip().splitlines()[-1])


def check_drivers(mutant: str | None) -> list[str]:
    """[3]"""
    real = os.path.realpath(os.path.join(common.recipe_root(), "speech_llm", "__init__.py"))
    bad = []
    for d in DRIVERS:
        out = _run_driver(d, mutant)
        sl = out.get("speech_llm")
        if not (out.get("exit") == 0 and out.get("finders") == 1 and (sl is None or os.path.realpath(sl) == real)):
            bad.append(f"{d} --help by path: {out}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return run_selftest(__file__, sorted(MUTANTS))
    bad1 = check_tree(a.mutant)
    print(f"[{'ok' if not bad1 else 'FAIL'}] [1] import_root() race-safe, relative, repairs a view's link"
          + "".join(f"\n   - {b}" for b in bad1))  # fmt: skip
    bad2 = check_envs(a.mutant)
    print(f"[{'ok' if not bad2 else 'FAIL'}] [2] every builder's env imports our packages, no recipe shadowing")
    bad3 = check_drivers(a.mutant)
    print(f"[{'ok' if not bad3 else 'FAIL'}] [3] a driver run by path binds no wrong speech_llm"
          + "".join(f"\n   - {b}" for b in bad3))  # fmt: skip
    if bad1 or bad2 or bad3:
        print("check_import_root: FAIL")
        return 1
    print("check_import_root: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

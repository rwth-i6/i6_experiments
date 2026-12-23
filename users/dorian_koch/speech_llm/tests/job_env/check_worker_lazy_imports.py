"""Guard: a Job's function-local imports still resolve inside the Sisyphus worker, i.e. after it chdirs into the job
dir.

The worker finds recipe packages via ``sisyphus.loader.RecipeFinder``, which resolves the RELATIVE ``gs.IMPORT_PATHS``
(``"recipe"``) with ``os.path.abspath`` at import time. Before the chdir that is the setup's ``recipe/``; after it, it
is ``<job dir>/recipe``, so a top-level recipe package (``i6_core``, ``speech_llm``, ...) that the job's module did not
already import at unpickle time is gone. Subpackages of an already imported package still load (their parent's
``__path__`` is absolute), which is why this only bites lazily. 2026-10-23: ``AudioJudgeAgreement.run`` did
``from . import knowledge_benchmark`` -> tts -> jobs/__init__ -> ``i6_core`` and died 10 s in with ``No module named
'i6_core'`` after its 3-hour prep had finished.

For every module under ``speech_llm/``, ``jobs/`` and ``full_duplex/`` (teammate code under ``schmitt/`` skipped)
that defines a Job, this imports it the way the worker does (only ``recipe/sisyphus`` on sys.path, RecipeFinder for
the rest), chdirs to an empty temp dir, then runs each first-party import inside the worker-side methods (the
``Task`` methods, the ``self.<m>()`` they call and the same-module module-level functions they call by bare name;
manager-side code such as ``__init__`` is not checked). One fresh interpreter per module, so nothing is preloaded by
another module.

Run from the setup root, no GPU needed (~2 min):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/job_env/check_worker_lazy_imports.py [module ...]
"""

import ast
import concurrent.futures
import importlib.util
import json
import os
import subprocess
import sys

SETUP = os.getcwd()
RECIPE = os.path.join(SETUP, "recipe")
PKG = "i6_experiments.users.dorian_koch"
DIRS = ["speech_llm", "jobs"]
# Our full-duplex Jobs live in the speech_llm repo (2026-12-07: iwslt/sft_jobs.py escaped this guard and died).
ROOTS = [(PKG, d) for d in DIRS] + [("speech_llm", "full_duplex")]

CHILD = r"""
import importlib, json, os, sys, tempfile
sys.path.insert(0, "recipe/sisyphus")
import sisyphus  # installs RecipeFinder, as in the worker
mod, lazy = sys.argv[1], json.loads(sys.argv[2])
importlib.import_module(mod)
os.chdir(tempfile.mkdtemp())
bad = []
for name, package in lazy:
    try:
        importlib.import_module(name, package)
    except ImportError as e:
        bad.append(f"{name}: {type(e).__name__}: {e}")
print(json.dumps(bad))
"""


def recipe_tops():
    return {n for n in os.listdir(RECIPE) if os.path.isdir(os.path.join(RECIPE, n)) and not n.startswith((".", "_"))}


def task_methods(cls, funcs):
    """Functions the worker runs for a Job class: every ``Task("name")`` / ``Task(..., resume="name")`` in it, plus the
    ``self.<m>()`` methods and the module-level ``funcs`` (name -> def) those call by bare name, transitively."""
    meths = {n.name: n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    todo = []
    for n in ast.walk(cls):
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == "Task":
            consts = [a for a in n.args[:1] if isinstance(a, ast.Constant)]
            consts += [k.value for k in n.keywords if k.arg == "resume" and isinstance(k.value, ast.Constant)]
            todo += [c.value for c in consts if isinstance(c.value, str)]
    seen, seen_funcs = set(), set()
    while todo:
        m = todo.pop()
        if isinstance(m, tuple):  # a module-level helper, reached by bare name
            if m[1] in seen_funcs:
                continue
            seen_funcs.add(m[1])
            fn = funcs[m[1]]
        else:
            if m in seen or m not in meths:
                continue
            seen.add(m)
            fn = meths[m]
        for n in ast.walk(fn):
            f = getattr(n, "func", None)
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "self":
                todo.append(f.attr)
            elif isinstance(f, ast.Name) and f.id in funcs:
                todo.append(("func", f.id))
    return [meths[m] for m in sorted(seen)] + [funcs[m] for m in sorted(seen_funcs)]


def is_module_file(name):
    """Whether the absolute dotted ``name`` is a module (``.py``) or package (dir) under ``recipe/``."""
    p = os.path.join(RECIPE, *name.split("."))
    return os.path.isfile(p + ".py") or os.path.isdir(p)


def lazy_imports(path, mod, tops):
    """(name, package) of every first-party import inside the worker-side methods of the module's Job classes."""
    with open(path) as f:
        tree = ast.parse(f.read())
    package = mod if path.endswith("__init__.py") else mod.rsplit(".", 1)[0]
    jobs = [n for n in tree.body if isinstance(n, ast.ClassDef) and any("Job" in ast.unparse(b) for b in n.bases)]
    funcs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    out = set()
    for fn in [m for c in jobs for m in task_methods(c, funcs)]:
        if "sys.path.insert" in ast.unparse(fn) or "sys.path.append" in ast.unparse(fn):
            continue  # pins recipe/ itself before importing (moshi.py, speech_inference.py)
        for n in ast.walk(fn):
            if isinstance(n, ast.ImportFrom):
                if n.level:
                    base = "." * n.level + (n.module or "")
                    names = [base] if n.module else [base + a.name for a in n.names]
                    if n.module:  # ``from .x import sub``: sub may be a submodule with its own imports
                        absolute = importlib.util.resolve_name(base, package)
                        names += [f"{base}.{a.name}" for a in n.names if is_module_file(f"{absolute}.{a.name}")]
                    out.update((x, package) for x in names)
                elif n.module.split(".")[0] in tops:
                    out.add((n.module, None))
                    subs = [f"{n.module}.{a.name}" for a in n.names]
                    out.update((s, None) for s in subs if is_module_file(s))
            elif isinstance(n, ast.Import):
                out.update((a.name, None) for a in n.names if a.name.split(".")[0] in tops)
    return sorted(out, key=str)


def modules(only):
    for pkg, d in ROOTS:
        root = os.path.join(RECIPE, *pkg.split("."), d)
        for dp, dns, fns in os.walk(root):
            dns[:] = [x for x in dns if x not in ("tests", "__pycache__", "schmitt")]  # schmitt: teammate code
            for f in sorted(fns):
                if f.endswith(".py"):
                    p = os.path.join(dp, f)
                    rel = os.path.relpath(p, RECIPE)[:-3].replace(os.sep, ".")
                    mod = rel[: -len(".__init__")] if rel.endswith(".__init__") else rel
                    if not only or any(o in mod for o in only):
                        yield p, mod


def check(mod, lazy):
    env = {**os.environ, "CUDA_HOME": os.environ.get("CUDA_HOME", "/usr"), "PYTHONPATH": ""}
    r = subprocess.run(
        [sys.executable, "-c", CHILD, mod, json.dumps(lazy)], capture_output=True, text=True, env=env, check=False
    )
    if r.returncode:
        return [
            f"(module import itself failed: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode})"
        ]
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    """Check every Job module (or those matching the CLI filters), then the jobs.* import probe."""
    tops = recipe_tops()
    todo = []
    matched = 0
    for p, mod in modules(sys.argv[1:]):
        matched += 1
        lazy = lazy_imports(p, mod, tops)
        if lazy:
            todo.append((mod, lazy))
    if sys.argv[1:] and not matched:  # a typo'd filter must not pass having checked nothing
        raise SystemExit(f"check_worker_lazy_imports: FAIL no Job module matches {sys.argv[1:]}")
    if sys.argv[1:] and not todo:
        print(f"check_worker_lazy_imports: OK (no worker-side first-party imports in modules matching {sys.argv[1:]})")
        return
    assert todo, "no Job with worker-side first-party imports found -- wrong cwd?"
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        res = dict(zip([m for m, _ in todo], ex.map(lambda t: check(*t), todo)))
    bad = {m: b for m, b in res.items() if b}
    for m, b in sorted(bad.items()):
        print(f"FAIL {m}:\n  " + "\n  ".join(b))
    assert not bad, (
        f"{len(bad)} Job module(s) import a recipe package lazily that the worker cannot find after its chdir: "
        "import it at module level"
    )
    # The speech-LLM job modules must not need the RETURNN stack: jobs/__init__ once imported five RETURNN-era
    # modules eagerly, so `jobs.hf` pulled in i6_core and killed a job whose venv lacks it.
    probe = (
        "import sys\n"
        "sys.path[:0] = ['recipe', 'recipe/sisyphus']\n"
        "for m in ('returnn', 'i6_core'):\n"
        "    sys.modules[m] = None\n"
        "import i6_experiments.users.dorian_koch.jobs.sqsh_venv, i6_experiments.users.dorian_koch.jobs.venv\n"
        "import i6_experiments.users.dorian_koch.jobs.hf, i6_experiments.users.dorian_koch.jobs.io\n"
    )
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"jobs.* needs returnn/i6_core:\n{r.stderr[-1500:]}"
    print(f"check_worker_lazy_imports: OK ({len(todo)} Job modules, their lazy imports resolve after the worker chdir)")


if __name__ == "__main__":
    main()

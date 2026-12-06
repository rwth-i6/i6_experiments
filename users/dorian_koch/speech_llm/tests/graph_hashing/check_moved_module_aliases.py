"""Guard: the old ``speech_llm.<name>`` module paths still work after the non-Job modules moved into subpackages.

``speech_llm/__init__.py`` maps every old name (``_MOVED``) to the moved module. Live jobs depend on it until every job
started before the move has finished: a pickled ``job.save`` names ``speech_llm.legacy_path_hash`` (a
``LegacyStrHashedPath``) or ``speech_llm.finetune_adapters`` (a ``FinetuneAdapter``'s functions), and a running
``SpeechFinetune`` starts ``python -m speech_llm.moshi_finetune_launcher``. Checks: every old name finds a spec and
the new module exists; light modules import under the old name as the same object; pickles naming the old modules
load; ``-m <old name>`` runs the moved module; and the alias never renames the module: after an old-name import (the
module's first import, in a fresh interpreter, or after a canonical one) ``__name__``, ``sys.modules[__name__]``,
``inspect.getmodule`` and every class's / function's ``__module__`` stay canonical, and an old-name pickle loaded first
hashes (sisyphus) exactly as the canonical object (a renamed module would re-hash every job holding its functions).
Fails once the alias is gone (then delete this guard with it).

  .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/graph_hashing/check_moved_module_aliases.py
"""

import importlib
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

from sisyphus import tk  # noqa: E402

import i6_experiments.users.dorian_koch.speech_llm as sl  # noqa: E402

PKG = sl.__name__
fails = []

# 1. every old name resolves (spec only: workers need their job venv to import) and its new module exists
for old, sub in sorted(sl._MOVED.items()):
    if importlib.util.find_spec(f"{PKG}.{old}") is None:
        fails.append(f"{PKG}.{old}: no spec under the old name")
    if not (Path(sl.__file__).parent / sub.replace(".", "/") / f"{old}.py").is_file():
        fails.append(f"{PKG}.{sub}.{old}: the moved file is missing")

# 2. the old name imports as the moved module itself (one object, so isinstance and pickles agree)
for old in ("legacy_path_hash", "label_free_hash", "legacy_pins", "finetune_adapters", "experiment_card",
            "moshi_arrow_config", "worker_io", "clip_codec", "read_results"):  # fmt: skip
    new = importlib.import_module(f"{PKG}.{sl._MOVED[old]}.{old}")
    try:
        if importlib.import_module(f"{PKG}.{old}") is not new:
            fails.append(f"{PKG}.{old} is not {new.__name__}")
    except ImportError as e:
        fails.append(f"{PKG}.{old}: {e}")


# 3. pickles written before the move (they name the old module) load
def old_pickle(obj, new_mod, old_mod):
    data = pickle.dumps(obj, protocol=2)  # protocol 2: module names as plain GLOBAL text
    assert new_mod.encode() in data, f"{new_mod} not in the pickle"
    return data.replace(new_mod.encode() + b"\n", old_mod.encode() + b"\n")


from i6_experiments.users.dorian_koch.speech_llm.hashing.legacy_path_hash import legacy_str_hashed  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib.finetune_adapters import MOSHI_ADAPTER  # noqa: E402

for obj, sub, name in ((legacy_str_hashed(tk.Path("/tmp/x.wav")), "hashing", "legacy_path_hash"),
                       (MOSHI_ADAPTER, "lib", "finetune_adapters")):  # fmt: skip
    data = old_pickle(obj, f"{PKG}.{sub}.{name}", f"{PKG}.{name}")
    try:
        back = pickle.loads(data)
    except Exception as e:  # noqa: BLE001 -- the failure is the finding
        fails.append(f"a pickle naming {PKG}.{name} does not load: {type(e).__name__}: {e}")
        continue
    if type(back) is not type(obj):
        fails.append(f"a pickle naming {PKG}.{name} loads as {type(back)}, not {type(obj)}")
    elif name == "finetune_adapters" and back.render_config.func is not obj.render_config.func:
        fails.append(f"a pickled FinetuneAdapter naming {PKG}.{name} loads other functions")

# 4. ``python -m <old name>`` runs the moved module as __main__ (a running SpeechFinetune starts its launcher this way)
env = {**os.environ, "PYTHONPATH": str(SETUP / "recipe")}
out = subprocess.run([sys.executable, "-m", f"{PKG}.awaited", "--help"], capture_output=True, text=True, env=env,
                     cwd=SETUP, timeout=120, check=False)  # fmt: skip
if out.returncode != 0 or "usage" not in out.stdout:
    fails.append(f"-m {PKG}.awaited --help: rc {out.returncode}\n{out.stdout[-400:]}{out.stderr[-800:]}")

# 5. the alias never renames the module (fresh interpreters: the old-name import is the module's first import)
CHILD = r"""
import importlib, inspect, json, os, pickle, sys
sys.path[:0] = [os.path.join(os.environ["SETUP"], "recipe"), os.path.join(os.environ["SETUP"], "recipe", "sisyphus")]
from sisyphus.hash import sis_hash_helper
mode, arg, new = sys.argv[1:4]
if mode == "canon-then-old":
    importlib.import_module(new)
if mode in ("first-old", "canon-then-old"):
    m = importlib.import_module(arg)
    obj = None
else:  # "unpickle" (old-name pickle, the module's first import) or "canon" (canonical import first)
    if mode == "canon":
        importlib.import_module(new)
    obj = pickle.loads(open(arg, "rb").read())
    m = sys.modules[type(obj).__module__]
own = [v for v in vars(m).values() if (inspect.isclass(v) or inspect.isfunction(v)) and v.__module__ in (new, arg)]
print(json.dumps({"name": m.__name__, "spec": m.__spec__.name, "sys_modules": sys.modules.get(m.__name__) is m,
                  "getmodule": all(inspect.getmodule(v) is m for v in own),
                  "defs_module": sorted({v.__module__ for v in own}),
                  "obj_type_module": type(obj).__module__ if obj is not None else None,
                  "hash": sis_hash_helper(obj).hex() if obj is not None else None}))
"""  # fmt: skip
child_env = {**os.environ, "SETUP": str(SETUP)}


def child(*args):
    out = subprocess.run([sys.executable, "-c", CHILD, *args], capture_output=True, text=True, env=child_env,
                         cwd=SETUP, timeout=300, check=False)  # fmt: skip
    if out.returncode != 0:
        fails.append(f"child {args[:1]} {args[2]}: rc {out.returncode}\n{out.stderr[-800:]}")
        return None
    return json.loads(out.stdout.strip().splitlines()[-1])


def canonical(rep, new, what):
    if rep is None:
        return
    bad = {k: rep[k] for k in ("name", "spec") if rep[k] != new}
    bad.update({k: rep[k] for k in ("sys_modules", "getmodule") if not rep[k]})
    if rep["defs_module"] != [new]:
        bad["defs_module"] = rep["defs_module"]
    if rep["obj_type_module"] not in (None, new):
        bad["obj_type_module"] = rep["obj_type_module"]
    if bad:
        fails.append(f"{what}: {new} renamed: {bad}")


for name in ("legacy_path_hash", "finetune_adapters", "experiment_card", "worker_io"):
    new, old = f"{PKG}.{sl._MOVED[name]}.{name}", f"{PKG}.{name}"
    canonical(child("first-old", old, new), new, f"first import by the old name {old}")
    canonical(child("canon-then-old", old, new), new, f"old-name import after the canonical one ({old})")

with tempfile.TemporaryDirectory() as tmp:
    for obj, sub, name in ((legacy_str_hashed(tk.Path("/tmp/x.wav")), "hashing", "legacy_path_hash"),
                           (MOSHI_ADAPTER, "lib", "finetune_adapters")):  # fmt: skip
        new, old = f"{PKG}.{sub}.{name}", f"{PKG}.{name}"
        Path(tmp, "old.pkl").write_bytes(old_pickle(obj, new, old))
        Path(tmp, "new.pkl").write_bytes(pickle.dumps(obj, protocol=2))
        got, want = child("unpickle", str(Path(tmp, "old.pkl")), new), child("canon", str(Path(tmp, "new.pkl")), new)
        canonical(got, new, f"an old-name pickle loaded first ({old})")
        if got and want and got["hash"] != want["hash"]:
            fails.append(f"an old-name {type(obj).__name__} pickle hashes differently from the canonical object")

if fails:
    print("FAIL\n  " + "\n  ".join(fails))
    sys.exit(1)
print(f"ok: {len(sl._MOVED)} old module names alias the moved modules (imports, pickles, -m, canonical names, hashes)")

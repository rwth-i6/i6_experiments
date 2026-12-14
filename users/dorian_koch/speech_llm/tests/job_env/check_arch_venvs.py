"""Guard: the aarch64 (JUPITER) package variants of the job venvs (``jobs/venv.py`` ``arch_packages``) re-hash nothing.

A venv built on JSC must land in the same job dir as on RZ (the copied ``work/`` and every consumer address it by that
path), and its package list differs there (source-built ``+cu130`` wheels, ``--find-links`` to the wheelhouse). That
is safe only for a ``hash_overwrite``-pinned ``CreateVenv``. In a fresh interpreter per machine (``platform.machine``
patched to x86_64 and to aarch64, so the host does not matter) this builds each venv that uses ``arch_packages`` from
its real definition and checks:

  1. Same job id on x86_64 and aarch64; x86_64 packages carry no wheelhouse token (RZ builds unchanged).
  2. aarch64: every pip group has one ``-c`` (or, ``exact``, ``-r`` with ``--no-deps``) = an existing
     ``*.aarch64.constraints.txt`` and ``--find-links $SPEECH_LLM_WHEELHOUSE``.
  3. ``CreateVenv.run``'s expansion: the token becomes the variable's value; unset -> RuntimeError naming it.
  4. CAN FAIL: a ``CreateVenv`` without ``hash_overwrite`` given ``arch_packages`` gets another job id on aarch64
     (what 1 would report for a venv that lost its pin).

Run from the setup root (login node, seconds):
    CUDA_HOME=/usr .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/job_env/check_arch_venvs.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe" / "sisyphus")]
os.environ.setdefault("CUDA_HOME", "/usr")

#: every venv definition that goes through arch_packages: (module, function)
VENVS = [
    ("speech_llm.full_duplex.sis_recipe.doriank.venvs", f)
    for f in ("moshi_family_venv", "whisper_venv", "speech_annotate_venv", "chatterbox_venv", "mcif_eval_venv",
              "vllm_venv")
] + [("i6_experiments.users.dorian_koch.speech_llm.fdb", f) for f in ("fdb_asr_venv", "fdb_eval_venv")]  # fmt: skip

_PROBE = """
import importlib, json, platform, sys
platform.machine = lambda: {machine!r}
sys.path[:0] = [{recipe!r}, {sisyphus!r}]
from sisyphus import gs
from i6_experiments.users.dorian_koch.jobs.venv import CreateVenv, arch_packages
out = {{}}
for mod, fn in {venvs!r}:
    job = getattr(importlib.import_module(mod), fn)().creator
    out[fn] = [job._sis_id(), job.packages]
unpinned = CreateVenv(packages=arch_packages([["numpy"]], "x.aarch64.constraints.txt"))
out["_unpinned"] = [unpinned._sis_id(), unpinned.packages]
print("PROBE " + json.dumps(out))
"""

FAILS = []


def check(ok: bool, what: str, detail: object = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {what}{': ' + str(detail) if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(what)


def probe(machine: str) -> dict:
    code = _PROBE.format(machine=machine, recipe=str(SETUP / "recipe"), sisyphus=str(SETUP / "recipe" / "sisyphus"),
                         venvs=VENVS)  # fmt: skip
    res = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    out = res.stdout.decode("utf8", "replace")
    line = next((x for x in out.splitlines() if x.startswith("PROBE ")), None)
    assert res.returncode == 0 and line, f"probe failed (rc {res.returncode}):\n{out[-3000:]}"
    return json.loads(line[len("PROBE ") :])


def main() -> None:
    from i6_experiments.users.dorian_koch.jobs import venv

    token = "$" + venv.WHEELHOUSE_ENV
    x86, arm = probe("x86_64"), probe("aarch64")
    for _, fn in VENVS:
        (id_x, pk_x), (id_a, pk_a) = x86[fn], arm[fn]
        check(id_x == id_a, f"{fn}: same job id on x86_64 and aarch64", f"{id_x} != {id_a}")
        check(not any(token in g for g in pk_x), f"{fn}: x86_64 packages unchanged (no wheelhouse)", pk_x)
        for g in pk_a:
            cs = [g[i + 1] for i, a in enumerate(g) if a == "-c" or (a == "-r" and "--no-deps" in g)]
            ok = len(cs) == 1 and cs[0].endswith(".aarch64.constraints.txt") and os.path.isfile(cs[0])
            check(ok, f"{fn}: aarch64 group has its existing aarch64 constraints file", cs)
            ok = token in g and g[g.index(token) - 1] == "--find-links"
            check(ok, f"{fn}: aarch64 group finds the wheelhouse", g)
    check(x86["_unpinned"][0] != arm["_unpinned"][0], "an unpinned CreateVenv re-hashes on aarch64 (guard can fail)")
    saved = os.environ.pop(venv.WHEELHOUSE_ENV, None)
    try:
        try:
            venv._expand_wheelhouse(["x", "--find-links", token])
            check(False, "unset wheelhouse variable raises")
        except RuntimeError as e:
            check(venv.WHEELHOUSE_ENV in str(e), "unset wheelhouse variable raises, naming it", e)
        os.environ[venv.WHEELHOUSE_ENV] = "/some/wheels"
        got = venv._expand_wheelhouse(["x", "--find-links", token])
        check(got == ["x", "--find-links", "/some/wheels"], "wheelhouse token expanded at run time", got)
    finally:
        os.environ.pop(venv.WHEELHOUSE_ENV, None)
        if saved is not None:
            os.environ[venv.WHEELHOUSE_ENV] = saved
    print("FAILED: " + ", ".join(FAILS) if FAILS else "all checks passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

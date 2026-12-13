"""Every environment variable a graph job asserts at run time reaches the job's process.

``settings.py`` is not in git, so a variable a shared job module starts to require (e.g. prefix_lm's
``raw_download`` scratch dir) is missing on this setup until someone adds it, and every job using it dies in its
first second. Where to add it is a trap: with ``CLEANUP_ENVIRONMENT = False`` sisyphus never applies
``DEFAULT_ENVIRONMENT_SET`` (``sisyphus/job.py``); a job inherits the process env of the manager / worker, and
``settings.py`` runs in both. So this guard drives the worker's path in a fresh interpreter with the variable
removed: load the real settings (``sisyphus.global_settings``), build a Job, apply its environment the way
``sisyphus/worker.py`` does (``job._sis_environment.modify_environment()``), then read ``os.environ``.
What would go wrong without this guard:
  * ``SPEECH_LLM_RAW_SCRATCH_DIR`` unset -> EuroParl-ST / CoVoST2 / GigaST / LibriSQA data jobs fail with
    "env var not set" (2026-12-01, the first EuroParl-ST build: twice, the second time because the fix went into
    ``DEFAULT_ENVIRONMENT_SET``, which the first version of this guard read and wrongly passed)
  * the variable set but its directory missing or unwritable -> the same jobs fail at ``makedirs``

Guards run by hand (``run_guards.py``) get ``settings.py``'s ``CLUSTER_PATHS`` from ``run_guards.command``: checked
too, with the variables removed from this process (2026-12-11: every guard reading ``SPEECH_LLM_VOICE_BANK`` failed
with a KeyError outside Sisyphus).

The variable names are imported from the modules that read them, so a rename there is followed here.
``--settings PATH`` loads another settings file (e.g. a backup) to show this guard can fail.

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/job_env/check_settings_env.py
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

FAILS = []

# Runs in a fresh interpreter: what a sisyphus worker sees before and while running a task.
_PROBE = """
import json, os, sys
sys.path[:0] = [{recipe!r}, {sisyphus!r}]
from sisyphus import global_settings as gs
from sisyphus.job import Job

class _Probe(Job):
    def tasks(self):
        return []

job = _Probe()
if getattr(job, "_sis_environment", None):
    job._sis_environment.modify_environment()
print("PROBE_ENV " + json.dumps({{v: os.environ.get(v) for v in {names!r}}}))
"""


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def required_paths():
    """env var set by settings.py -> (who reads it, what it must name: "writable_dir" | "dir" | "executable")."""
    from speech_llm.prefix_lm.sis_recipe.data import raw_download

    return {
        raw_download.ENV_VAR: ("prefix_lm raw_download (EuroParl-ST, CoVoST2, GigaST, LibriSQA data jobs)",
                               "writable_dir"),
        "SPEECH_LLM_HF_HOME": ("common.HF_HOME_DIR / HF_CACHE_DIR", "dir"),
        "SPEECH_LLM_NLTK_DATA": ("selfplay_bench vocab filters", "dir"),
        "SPEECH_LLM_VOICE_BANK": ("live server, haru offline, personaplex live", "dir"),
        "SPEECH_LLM_FISHER_ROOT": ("training_corpora.fisher_path", "dir"),
        "SPEECH_LLM_FFMPEG": ("track_mcif.use_cluster_ffmpeg", "executable"),
        "SPEECH_LLM_UNMUTE": ("unmute_backend.unmute_dir (the Unmute cascade backend)", "dir"),
        "SPEECH_LLM_USER_DATA": ("legacy_path_hash.real_location (pinned /hpcwork/tt201262 strings), guards", "dir"),
        "SPEECH_LLM_PROJECT_DATA": ("legacy_path_hash.real_location (pinned project-space strings), guards", "dir"),
    }  # fmt: skip


def job_env(names, settings):
    env = {k: v for k, v in os.environ.items() if k not in names}
    if settings:
        env["SIS_GLOBAL_SETTINGS_FILE"] = os.path.abspath(settings)
    code = _PROBE.format(recipe=str(SETUP / "recipe"), sisyphus=str(SETUP / "recipe" / "sisyphus"), names=list(names))
    res = subprocess.run(
        [sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False
    )
    out = res.stdout.decode("utf8", "replace")
    line = next((x for x in out.splitlines() if x.startswith("PROBE_ENV ")), None)
    assert res.returncode == 0 and line, f"probe failed (rc {res.returncode}):\n{out[-3000:]}"
    return json.loads(line[len("PROBE_ENV ") :])


def run_guards_env(names) -> dict:
    """The env ``run_guards.py`` gives a job-venv guard, with ``names`` absent from this process."""
    sys.path.insert(0, str(SETUP / "recipe/i6_experiments/users/dorian_koch/speech_llm/tests"))
    import run_guards

    keep = {k: os.environ.pop(k) for k in names if k in os.environ}
    try:
        return run_guards.command("x.py", {"env": "venv:moshi_family_venv_v1"}, str(SETUP))[1]
    finally:
        os.environ.update(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", help="settings file to check instead of the setup's settings.py")
    a = ap.parse_args()
    need = required_paths()
    got = job_env(list(need), a.settings)
    for var, (who, kind) in need.items():
        val = got.get(var)
        check(f"{var} reaches the job ({who})", bool(val), "unset in the worker after the job env is applied")
        if not val:
            continue
        ok = os.access(val, os.X_OK) if kind == "executable" else os.path.isdir(val)
        check(f"{var} exists ({kind})", ok, val)
        if ok and kind == "writable_dir":
            try:
                with tempfile.NamedTemporaryFile(dir=val):
                    pass
                check(f"{var} dir writable", True)
            except OSError as e:
                check(f"{var} dir writable", False, e)
    guard_env = run_guards_env(list(need))
    for var in need:
        if var != "SPEECH_LLM_RAW_SCRATCH_DIR":  # set by settings.py outside CLUSTER_PATHS: jobs only
            check(f"{var} reaches a guard run by run_guards.py", bool(guard_env.get(var)), "unset in its env")
    print("FAILED: " + ", ".join(FAILS) if FAILS else "all checks passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

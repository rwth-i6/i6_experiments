"""Every environment variable a graph job asserts at run time is set by the setup's ``settings.py``.

Jobs read these from ``DEFAULT_ENVIRONMENT_SET``; ``settings.py`` is not in git, so a variable a shared job module
starts to require (e.g. prefix_lm's ``raw_download`` scratch dir) is missing on this setup until someone adds it, and
every job using it dies in its first second. What would go wrong without this guard:
  * ``SPEECH_LLM_RAW_SCRATCH_DIR`` unset -> EuroParl-ST / CoVoST2 / GigaST / LibriSQA data jobs fail with
    "env var not set" (happened 2026-12-01 on the first EuroParl-ST build)
  * the variable set but its directory missing or unwritable -> the same jobs fail at ``makedirs``

The variable names are imported from the modules that read them, so a rename there is followed here.
``--settings PATH`` loads another settings file (e.g. a backup) to show this guard can fail.

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_settings_env.py
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def required_dirs():
    """env var -> who reads it; each must name a writable directory."""
    from speech_llm.prefix_lm.sis_recipe.data import raw_download

    return {raw_download.ENV_VAR: "prefix_lm raw_download (EuroParl-ST, CoVoST2, GigaST, LibriSQA data jobs)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", help="settings file to check instead of the setup's settings.py")
    a = ap.parse_args()
    if a.settings:
        os.environ["SIS_GLOBAL_SETTINGS_FILE"] = os.path.abspath(a.settings)
    from sisyphus import global_settings as gs

    env = gs.DEFAULT_ENVIRONMENT_SET
    for var, who in required_dirs().items():
        val = env.get(var)
        check(f"{var} set ({who})", bool(val), f"not in DEFAULT_ENVIRONMENT_SET of {gs.GLOBAL_SETTINGS_FILE}")
        if not val:
            continue
        ok = os.path.isdir(val)
        check(f"{var} dir exists", ok, val)
        if ok:
            try:
                with tempfile.NamedTemporaryFile(dir=val):
                    pass
                check(f"{var} dir writable", True)
            except OSError as e:
                check(f"{var} dir writable", False, e)
    print("FAILED: " + ", ".join(FAILS) if FAILS else "all checks passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

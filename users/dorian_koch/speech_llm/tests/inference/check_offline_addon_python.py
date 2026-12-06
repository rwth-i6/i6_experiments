"""Guard: a backend's ``--addon_python`` reaches its offline driver as a runnable interpreter.

BayLing-Duplex and Lychee-FD load their speech decoders from an add-on venv whose interpreter path is a
``CreateVenv`` output *variable* (a file that holds the path). Passing ``addon.get_path()`` in
``offline_extra_args`` sent the variable file itself, so every job died with ``PermissionError`` when the driver
tried to run it. Checks the real specs through the real ``inference_harness.resolve_args`` that
``SpeechInference`` uses; the negative control (the variable file) must not count as runnable.

Run from the setup root (needs the add-on venv built):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/inference/check_offline_addon_python.py
"""

import os
import sys

SETUP = os.getcwd()
sys.path[:0] = [f"{SETUP}/recipe", f"{SETUP}/recipe/sisyphus"]

from i6_experiments.users.dorian_koch.speech_llm import speech_backends as SB  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib.inference_harness import resolve_args  # noqa: E402
from speech_llm.full_duplex.sis_recipe.doriank.venvs import duplex_vocoder_addon_venv  # noqa: E402

SPECS = {
    "bayling stream": SB.bayling_family_backend_spec(user_tokens="stream"),
    "bayling window": SB.bayling_family_backend_spec(user_tokens="window"),
    "lychee app": SB.lychee_family_backend_spec(),
    "lychee greedy": SB.lychee_family_backend_spec(greedy=True),
}


def runnable(p: str) -> bool:
    """An interpreter the driver can exec (a regular executable file)."""
    return os.path.isfile(p) and os.access(p, os.X_OK)


fails = []
control = duplex_vocoder_addon_venv().get_path()
if runnable(control):
    fails.append(f"negative control: the variable file {control} counts as runnable, so this check can't fail")
for name, spec in SPECS.items():
    args = resolve_args(spec.offline_extra_args)
    py = args[args.index("--addon_python") + 1]
    ok = runnable(py)
    print(f"{'ok  ' if ok else 'FAIL'} {name}: --addon_python {py}")
    if not ok:
        fails.append(f"{name}: --addon_python {py} is not a runnable interpreter")
if fails:
    sys.exit("FAILED:\n  " + "\n  ".join(fails))
print("all add-on backends pass a runnable --addon_python")

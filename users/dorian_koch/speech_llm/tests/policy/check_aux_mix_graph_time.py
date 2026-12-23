"""Guard: the three-way mix's batch-size room check runs at GRAPH time (rendering the config), not at training start.

WHY. ``_ppx_aux_yaml`` checked ``aux_share > 0`` and ``knowledge_share + aux_share < 1`` only. Whether a batch keeps a
primary item also depends on ``per_gpu_batch`` (batch 2, shares 0.5 + 0.002: batch 249 holds 1 + 1 items of 2), so such
a config rendered fine and the loader refused it only at training start (``check_primary_item_room``, the loader's own
rule, shared with ``personaplex.train_data._check_aux_mix``). On the REAL graph:
  1. AUDIT: every declared PersonaPlex arm with ``aux_data`` renders (none is a bad config).
  2. REFUSED: the same arm with ``per_gpu_batch`` 2, ``knowledge_share`` 0.5, ``aux_share`` 0.002 raises at render,
     naming "no primary item".
  3. BATCH SIZE MATTERS: the arm's own shares at ``per_gpu_batch`` 1 (default) are refused, at its own batch render.
CAN FAIL: with the batch-size check removed from ``_ppx_aux_yaml`` check 2 and 3 fail.

Run from the setup root (~2 min, one config load, no GPU):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/policy/check_aux_mix_graph_time.py
"""

import logging
import os
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

from sisyphus.loader import config_manager  # noqa: E402

config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])


def mod(suffix):
    (m,) = [v for k, v in sys.modules.items() if k.endswith(suffix) and "sis_recipe.doriank" in k]
    return m


tp = mod(".track_persona")
FAILURES = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILURES.append(what)


def render(run, **hp_override):
    """``run.adapter.render_config`` with ``hp_override`` on a temporary hparams copy (the run is untouched)."""
    saved = run.hparams
    run.hparams = {**saved, **hp_override}
    try:
        return run.adapter.render_config(run, run.adapter.batch_size, 1000)
    finally:
        run.hparams = saved


def refusal(run, **hp_override):
    try:
        render(run, **hp_override)
    except ValueError as e:
        return str(e)
    return None


aux_arms = {n: r for n, r in tp.PPX_ARMS.items() if r.hparams.get("aux_data") is not None}
print(f"[1] audit: {len(aux_arms)} declared arms with aux_data")
check(bool(aux_arms), "the graph declares at least one aux_data arm")
for name, run in aux_arms.items():
    check(refusal(run) is None, f"{name} renders (per_gpu_batch {run.hparams.get('per_gpu_batch', 1)})")

name, run = next(iter(aux_arms.items()))
print("[2] a bad config is refused at render")
msg = refusal(run, per_gpu_batch=2, knowledge_share=0.5, aux_share=0.002)
check(msg is not None and "no primary item" in msg, f"batch 2, 0.5 + 0.002: {msg!r}")
print("[3] the batch size decides")
msg = refusal(run, per_gpu_batch=1)
check(msg is not None and "no primary item" in msg, f"{name}'s shares at batch 1: {msg!r}")

print("FAILED: " + "; ".join(FAILURES) if FAILURES else "ALL PASS")
sys.exit(1 if FAILURES else 0)

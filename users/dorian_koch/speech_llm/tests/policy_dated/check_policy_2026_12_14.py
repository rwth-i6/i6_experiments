"""Guard: the POLICY_2026_12_14 default (``lr_schedule="constant"``: linear warmup, then the LR stays at its peak, no
decay at the end) reaches new SFT arms and no existing one.

``lr_schedule`` is a hashed hparam, so it is dated (``policies.py`` ``RULE_SFT_CONSTANT_LR``):

  [1] epochs: 2026-12-07 < 2026-12-14 <= POLICY_LATEST, both known.
  [2] ``sft_lr_schedule_hparams``: constant at 12-14, {} at every earlier epoch; ``launcher_fix_hparams`` gives the
      PersonaPlex families the key from 12-14 only, and base Moshi (no such launcher key) never.
  [3] the real ``track_haru_isft._arm`` (whose recipe states cosine): at 2026-12-07 the rendered config says
      ``lr_schedule: "cosine"``, at POLICY_LATEST ``"constant"`` (what the launcher reads), and a different job.
  [4] CAN FAIL: with the track's ``sft_lr_schedule_hparams`` mutated to ``{}``, [3]'s new arm keeps cosine.

Run from the setup root (setup venv, ~1 min: builds the corpus jobs, no manager, no GPU):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/policy_dated/check_policy_2026_12_14.py
"""

import logging
import os
import re
import sys
from pathlib import Path
from unittest import mock

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

from speech_llm.full_duplex.sis_recipe.doriank import policies as P  # noqa: E402
from speech_llm.full_duplex.sis_recipe.doriank.tracks.models import track_haru_isft as T  # noqa: E402

fails = []


def check(ok: bool, msg: str) -> None:
    print(("ok   " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        fails.append(msg)


OLD, NEW = P.POLICY_2026_12_07, P.POLICY_2026_12_14
check(OLD < NEW <= P.POLICY_LATEST and {OLD, NEW} <= P.KNOWN_POLICIES, "[1] 12-07 < 12-14 <= POLICY_LATEST, known")
check(
    P.sft_lr_schedule_hparams(NEW) == {"lr_schedule": "constant"}
    and all(P.sft_lr_schedule_hparams(p) == {} for p in P.KNOWN_POLICIES if p < NEW)
    and P.launcher_fix_hparams(NEW, "personaplex_lib_lora").get("lr_schedule") == "constant"
    and "lr_schedule" not in P.launcher_fix_hparams(OLD, "personaplex_lib_lora")
    and "lr_schedule" not in P.launcher_fix_hparams(NEW, "moshi_lib"),
    "[2] sft_lr_schedule_hparams / launcher_fix_hparams: constant from 12-14, PersonaPlex only among launcher families",
)


def schedule(policy: str) -> tuple[str, str | None]:
    """(job id, rendered ``lr_schedule``) of the v1 full-pass arm declared at ``policy``."""
    run = T._arm(
        T.HARU_ISFT_V1_ARM,
        T.HARU_ISFT_V1_CORPUS,
        short="guard",
        policy=policy,
        steps=T.HARU_ISFT_V1_STEPS,
        gpus=4,
        save_every=250,
        eval_every=500,
        heldout_max=512,
        card=dict(T.COMMON_CARD, change=T.CHANGE, why="guard"),
    )
    cfg = run.adapter.render_config(run, run.adapter.batch_size, T.HARU_ISFT_V1_STEPS)
    m = re.search(r'^lr_schedule:\s*"?(\w+)"?', cfg, re.M)
    return run._sis_id().split(".")[-1], m.group(1) if m else None


def arms_ok() -> tuple[bool, str]:
    """(12-07 renders cosine and POLICY_LATEST constant as another job, a one-line account)."""
    old_id, old_s = schedule(OLD)
    new_id, new_s = schedule(NEW)
    ok = old_s == "cosine" and new_s == "constant" and old_id != new_id
    return ok, f"12-07 {old_s} {old_id}, LATEST {new_s} {new_id}"


# the guard builds the same arm at several epochs: no run names
no_names = mock.patch.object(T, "register_run", lambda *a, **k: None)
with no_names:
    ok, why = arms_ok()
check(ok, f"[3] _arm: 12-07 renders cosine, LATEST renders constant as a new job ({why})")
with no_names, mock.patch.object(T, "sft_lr_schedule_hparams", lambda policy: {}):
    bad, why = arms_ok()
check(not bad, f"[4] CAN FAIL: sft_lr_schedule_hparams -> {{}} breaks [3] ({why})")

print("FAILED: " + "; ".join(fails) if fails else "check_policy_2026_12_14 OK")
sys.exit(1 if fails else 0)

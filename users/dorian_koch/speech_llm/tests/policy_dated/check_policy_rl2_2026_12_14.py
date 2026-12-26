"""Guard: the RL2_POLICY_2026_12_14 default (``decode_skip_user_depformer``) reaches new RL V2 arms and no existing one.

``FastTrainPerf.decode_skip_user_depformer`` hashes when non-default, so it is dated (``common/rl_spec/policy.py``):

  [1] epochs: rl2-2026-12-11 < rl2-2026-12-14 = RL2_POLICY_LATEST, both known.
  [2] ``policy.train_perf`` at rl2-2026-12-14 has it on (an explicit ``perf.replace(...=False)`` keeps it off), and
      ``presets.personaplex`` takes its perf from there.
  [3] every earlier epoch has it off (the field default), so no declared arm's hash moves.
  [4] CAN FAIL: the pre-12-14 ``train_perf`` body, passed to [2]'s check, fails it.

Run from the setup root (seconds, no config load, no GPU):
    .venv/bin/python \
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/policy_dated/check_policy_rl2_2026_12_14.py
"""

import sys
from collections.abc import Callable
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))

from speech_llm.full_duplex.common.rl_spec import policy as P  # noqa: E402
from speech_llm.full_duplex.common.rl_spec import presets  # noqa: E402
from speech_llm.full_duplex.common.rl_spec.components import FastTrainPerf  # noqa: E402

fails = []


def check(ok: bool, msg: str) -> None:
    print(("ok   " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


OLD, NEW = P.RL2_POLICY_2026_12_11, P.RL2_POLICY_2026_12_14
check(
    OLD < NEW <= P.RL2_POLICY_LATEST and {OLD, NEW} <= set(P.KNOWN_POLICIES),
    "[1] rl2-12-11 < rl2-12-14 <= LATEST, known",
)


def new_case(train_perf: Callable[[str], FastTrainPerf]) -> bool:
    perf = train_perf(NEW)
    kept = perf.replace(decode_skip_user_depformer=False)
    return perf.decode_skip_user_depformer is True and kept.decode_skip_user_depformer is False


def pre_12_14_train_perf(policy: str) -> FastTrainPerf:
    return FastTrainPerf(decode_attention=P._known(policy) >= P.RL2_POLICY_2026_11_03)


check(
    new_case(P.train_perf) and presets.personaplex(NEW).perf == P.train_perf(NEW),
    "[2] train_perf at rl2-12-14: skip user depformer on, explicit False kept; presets.personaplex uses it",
)
check(
    all(not presets.personaplex(p).perf.decode_skip_user_depformer for p in P.KNOWN_POLICIES if p < NEW),
    "[3] every earlier epoch: off (field default)",
)
check(not new_case(pre_12_14_train_perf), "[4] CAN FAIL: the pre-12-14 train_perf body fails [2]'s check")

print("FAILED: " + "; ".join(fails) if fails else "check_policy_rl2_2026_12_14 OK")
sys.exit(1 if fails else 0)

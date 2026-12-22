"""Guard: every NEW training arm declares in its card which current policy it inherits, or why not
(``sis_recipe/doriank/arm_policy.py``; rules.md "New runs start from the latest policy").

Asserted:
  [1] ``declaration_errors``: the current ids and an opt-out with a reason pass; a missing aspect, an unknown aspect,
      a free-text / stale id and an opt-out without a reason fail; ``check_card`` keeps the dict and refuses a
      non-str value in it;
  [2] ``arm_policy.check_graph`` on stand-in runs registered through the real ``run_names.register_run``: a new arm
      without ``card["inherits"]`` is refused, with a valid one passes; a grandfathered name passes without one and
      is checked when it has one;
  [3] with ``--graph`` (one config load, ~1 min; the config itself runs ``check_graph``): no arm fails; the frozen
      allow-list has its 134 names, each one an arm of the graph; ``observed`` on the real "MT v10 episodes 1-4"
      sees all four policies, on "MT v9" no episodes, and a claim of every current policy on MT v9's job is refused.

CAN FAIL: ``--mutant any_text`` (any non-empty text counts as a declaration: [1] fails), ``--mutant no_check``
(``undeclared_arms`` finds nothing: [2] fails), ``--mutant new_arm`` (with ``--graph``: "MT v10" is dropped from
the allow-list, i.e. declared after the check without ``inherits``: the config load refuses it).

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/policy/check_new_arm_policy.py [--graph] [--mutant M]
"""

import argparse
import logging
import os
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
os.environ.setdefault("CUDA_HOME", "/usr")
sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe" / "sisyphus")]
logging.disable(logging.WARNING)

from unittest import mock  # noqa: E402

from sisyphus import Job, tk  # noqa: E402

import speech_llm.full_duplex.sis_recipe.doriank.arm_policy as ap  # noqa: E402
import speech_llm.full_duplex.sis_recipe.doriank.run_names as rn  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib.experiment_card import check_card  # noqa: E402

MUTANTS = ("any_text", "no_check", "new_arm")
GOOD = dict(ap.CURRENT, voices="opt-out: a codes-only family, no voice prompt to draw")


class RLFinetuneV2(Job):
    """A stand-in training run (``out_rundir`` and ``card`` like the real one's)."""

    def __init__(self, i: int, card: dict | None) -> None:
        self.i = i
        self.card = card
        self.out_rundir = self.output_path("run_dir", directory=True)


def refused(fn) -> str | None:
    try:
        fn()
    except AssertionError as e:
        return str(e) or "AssertionError"
    return None


def apply_mutant(name: str | None) -> None:
    if name == "any_text":
        ap.declaration_errors = lambda inherits: [] if inherits else ["none"]
    elif name == "no_check":
        ap.undeclared_arms = lambda: {}
    elif name == "new_arm":
        ap.GRANDFATHERED = {k: v for k, v in ap.GRANDFATHERED.items() if k != "MT v10"}


def check_unit() -> None:
    assert ap.declaration_errors(dict(ap.CURRENT)) == [], "the current ids"
    assert ap.declaration_errors(GOOD) == [], "an opt-out with a reason"
    for bad, why in [
        (None, "no declaration"),
        ({k: v for k, v in GOOD.items() if k != "knowledge"}, "a missing aspect"),
        ({**GOOD, "lr": "1e-5"}, "an unknown aspect"),
        ({**GOOD, "audio": "the usual augmentation"}, "free text"),
        ({**GOOD, "audio": "p6_augmentation"}, "a stale id"),
        ({**GOOD, "voices": "opt-out: n/a"}, "an opt-out without a reason"),
    ]:
        assert ap.declaration_errors(bad), f"{why} must fail"
    card = check_card({"why": "w", "change": "c", "inherits": GOOD})
    assert card["inherits"] == GOOD and card["inherits"] is not GOOD, "check_card keeps a copy of the dict"
    assert refused(lambda: check_card({"why": "w", "change": "c", "inherits": {"audio": 1}})), "a non-str value"
    print("[1] ok declaration_errors: ids / opt-out with reason pass; missing, unknown, free text, stale, bare opt-out "
          "fail; check_card keeps the dict")  # fmt: skip


def check_registry() -> None:
    saved_runs, saved_jobs = dict(rn._RUNS), dict(rn._JOBS)
    no_links = mock.patch.object(tk, "register_output", lambda *a, **k: None)  # stand-ins stay out of the graph
    no_links.start()
    saved_legacy = ap.GRANDFATHERED
    rn._RUNS.clear()
    rn._JOBS.clear()
    try:
        old = "Historical test"
        original = RLFinetuneV2(0, None)
        ap.GRANDFATHERED = {old: original.job_id().rsplit("/", 1)[-1]}
        rn.register_run("guard/old", original, short=old, category=rn.PPX_RL_MT)
        rn.register_run("guard/ok", RLFinetuneV2(1, {"why": "w", "change": "c", "inherits": GOOD}), short="Guard ok",
                        category=rn.PPX_RL_MT)  # fmt: skip
        assert refused(ap.check_graph) is None, "a grandfathered arm without, a new arm with a declaration"
        rn.register_run("guard/new", RLFinetuneV2(2, {"why": "w", "change": "c"}), short="Guard new",
                        category=rn.PPX_RL_MT)  # fmt: skip
        msg = refused(ap.check_graph)
        assert msg and "Guard new" in msg and "Guard ok" not in msg, f"a new arm without inherits: {msg}"
        rn._RUNS.clear()
        rn._JOBS.clear()
        rn.register_run("guard/old", RLFinetuneV2(3, {"why": "w", "change": "c", "inherits": {"audio": "x"}}),
                        short=old, category=rn.PPX_RL_MT)  # fmt: skip
        assert refused(ap.check_graph), "a grandfathered arm's declaration is checked when it has one"
    finally:
        ap.GRANDFATHERED = saved_legacy
        no_links.stop()
        rn._RUNS.clear()
        rn._JOBS.clear()
        rn._RUNS.update(saved_runs)
        rn._JOBS.update(saved_jobs)
    print(
        "[2] ok check_graph: a new arm without inherits refused, with passes; grandfathered passes, checked if declared"
    )


def check_graph() -> None:
    from sisyphus.loader import config_manager

    from i6_experiments.users.dorian_koch.speech_llm import result_notify

    with (
        mock.patch.object(ap, "check_graph", wraps=ap.check_graph) as validate,
        mock.patch.object(result_notify, "write_sink_manifest") as publish,
    ):
        order = mock.Mock()
        order.attach_mock(validate, "validate")
        order.attach_mock(publish, "publish")
        config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])
        assert order.mock_calls == [mock.call.validate(), mock.call.publish()], order.mock_calls
    jobs = rn.named_jobs()
    assert ap.undeclared_arms() == {}, ap.undeclared_arms()
    target = jobs["Know DrGRPO+DAPO+EnSFT 2k"]
    control = jobs["MT v9 knowledge-only no KL"]
    reference = rn.run_names()[control.job_id()]["output"].split("/")[-1]
    assert control.train.kl_beta == 0 and reference in target.card["baseline"].split()
    assert "s250..s1000" in target.card["baseline"] and "s250..s2000" not in str(target.card["compare"])
    assert "self-play" in target.card["inherits"]["knowledge"]
    assert len(ap.GRANDFATHERED) == 134, f"the allow-list is frozen at 134 names, has {len(ap.GRANDFATHERED)}"
    stale = sorted(ap.GRANDFATHERED.keys() - set(jobs))
    assert not stale, f"allow-listed names that are no arm of the graph: {stale}"
    ep, v9 = ap.observed(jobs["MT v10 episodes 1-4"]), ap.observed(jobs["MT v9"])
    assert ep == dict.fromkeys(ap.CURRENT, True), f"MT v10 episodes 1-4 observed {ep}"
    assert v9 is not None and not v9["knowledge"], f"MT v9 observed {v9}"
    job = jobs["MT v9"]
    saved = job.card
    try:
        job.card = {**saved, "inherits": dict(ap.CURRENT)}
        errs = ap.arm_errors("Guard MT v9 claim", job)
    finally:
        job.card = saved
    assert any(e.startswith("knowledge: claims") for e in errs), f"a false claim on MT v9: {errs}"
    print(
        f"[3] ok graph: {len(jobs)} arms pass, 134 grandfathered all present; MT v10 episodes observed {ep}; "
        f"MT v9 knowledge {v9['knowledge']}, its false claim refused ({errs})"
    )


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--graph", action="store_true")
    a.add_argument("--mutant", choices=MUTANTS)
    args = a.parse_args()
    apply_mutant(args.mutant)
    check_unit()
    check_registry()
    if args.graph:
        check_graph()
    print("check_new_arm_policy OK")


if __name__ == "__main__":
    main()

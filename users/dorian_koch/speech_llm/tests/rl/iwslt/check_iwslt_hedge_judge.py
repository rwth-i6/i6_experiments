"""Guard: the IWSLT judges score a hedged answer as wrong for new arms (B5j: the "v1" judge pays "two or three kids"
for "three" half the SQA score), driven through the real paths. Each case also runs against a mutant that restores the
old behaviour and must fail (``--mutant M``); a mutant is applied where the code it changes is called from.

  1. PROMPT REACHES THE JUDGE. ``rl_spec.iwslt.iwslt_if_tasks`` at MT v8's policy (the finished Haru arm), at
     ``RL2_POLICY_2026_12_08`` (MT v9's) and at the latest policy -> ``v2.rewards.build_task_reward`` -> the
     reward's judge call (a recording client): the SQA and S2TT system prompts are ``V1``'s at the old policies,
     nothing new hashed, and ``HEDGE_WRONG``'s at the latest (``iwslt.tasks``); each strict prompt is its v1
     prompt's text plus the rule. Mutants ``no_contribute`` (the term does not pass its prompt),
     ``old_policy_strict`` (``iwslt_if_tasks`` gives every policy the strict prompt).
  1b. HEDGE COST. A strict S2TT reply that counts a hedge keeps at most 1 judge point whatever its ``score``, and the
     rollout's score is that judge term alone (no chrF half), below a committed wrong answer; a strict SQA reply
     naming two or more candidates scores 0, one candidate (a list answer such as "bread and milk") keeps its score;
     a "v1" reply is taken as it is. Mutants ``no_cap``, ``hedge_keeps_chrf``, ``no_sqa_cap``, ``sqa_list_trips``.
  2. ANCHORS. ``iwslt_anchors.attach_online_anchors`` on the built S2TT reward: the anchors score with a reward of
     their own (own failure budget and client) built from the task reward's ``JudgeSettings`` object, so the judge
     and prompt are the reward's by construction. Mutant ``anchors_copied_settings`` (settings rebuilt from fields).
  3. SELFTEST. ``IwsltScoreRt.selftest`` (via ``TaskReward.selftest``) with a stub judge that passes every other
     fixture: a "v2_hedge_wrong" reward whose judge credits the hedges as measured is refused, one whose judge
     scores them 0 / 1 passes, one that also zeroes the committed controls (an "or" the reference has) is refused;
     a "v1" reward never judges the hedge cases (its start-ups are unchanged). Under the strict prompt each hedge case
     and near-miss is the median of 3 calls, so one high draw of a near-miss passes; under "v1" one call, as before
     (the same slip refuses). Mutants ``no_hedge_selftest``, ``v1_hedges``, ``near_single_call``.
  4. POLICY. ``RLFinetuneV2``'s ``check_iwslt_judge_prompt`` refuses a "v1" judged IWSLT task at the latest policy
     only; ``track_rl_iwslt.register_iwslt_if_rl`` builds "v1" at MT v8's policy and "v2_hedge_wrong" at the latest,
     and only the latter's card names the hedge rule. Mutant ``no_check``.

Setup venv, CPU, < 1 min, from the setup root or a worktree view::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/rl/iwslt/check_iwslt_hedge_judge.py [--mutant M]
"""

import argparse
import contextlib
import json
import os
import sys
import tempfile
import types
from pathlib import Path

TESTS = Path(__file__).absolute().parent.parent.parent
sys.path[:0] = ["recipe", "recipe/sisyphus", "recipe", str(TESTS)]
os.environ.setdefault("CUDA_HOME", "/usr")

from _guardlib import patched, source_mutant  # noqa: E402

FAILS: list[str] = []
#: MT v8's policy: the finished Haru IWSLT arm's (``track_rl_v2``: ``register_iwslt_if_arms(r8["policy"], ...)``)
OLD = "rl2-2026-11-06"
#: MT v9's policy (queued when the strict prompt came in): must keep the "v1" judge
MT_V9 = "rl2-2026-12-08"
INSTRUCTIONS = {"asr": {"en": ("a",)}, "sqa": {"en": ("a",)}, "s2tt": {f"{x}:en": ("a",) for x in ("de", "it", "zh")},
                "qe": {f"{x}:en": ("{a} {b}",) for x in ("de", "it", "zh")}}  # fmt: skip


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def mutant_if(on: bool, owner: object, name: str, old: str, new: str) -> contextlib.AbstractContextManager:
    return source_mutant(owner, name, old, new) if on else contextlib.nullcontext()


class RecordingClient:
    """An OpenAI client stand-in: records each call's system prompt, replies ``reply`` as JSON."""

    def __init__(self, reply: dict | None = None):
        self.systems: list[str] = []
        self.reply = reply or {"hedges": 0, "n_candidates": 1, "score": 1}
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, *, model, messages, **_):
        self.systems.append(messages[0]["content"])
        msg = types.SimpleNamespace(content=json.dumps(self.reply))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")],
                                     usage=types.SimpleNamespace(completion_tokens=4))  # fmt: skip


def _ctx(out_dir: str):
    return types.SimpleNamespace(judge_url=lambda judge: "http://judge", log=lambda *_: None, out_dir=Path(out_dir))


def _built(policy: str, task: str):
    """The judged task ``task`` of the IWSLT task set at ``policy`` and its runtime reward (``build_task_reward``)."""
    from speech_llm.full_duplex.moshi_family.rl.v2.rewards import build_task_reward
    from speech_llm.full_duplex.common.rl_spec.iwslt import iwslt_if_tasks

    data = {t: ("/dev/null/x",) for t in INSTRUCTIONS}
    (spec,) = [t for t in iwslt_if_tasks(data, INSTRUCTIONS, policy=policy) if t.source.task == task]
    asr = types.SimpleNamespace(spec={"model": "seamless", "device": "cpu"})
    io = {"transcript": "asr", "asr": asr, "capture_s": 15.0, "rubrics": {}}
    return spec, build_task_reward(spec, _ctx(tempfile.gettempdir()), io)


def _sent_system(reward, task: str) -> str:
    """The system prompt ``reward`` sends for one judged hypothesis."""
    client = RecordingClient()
    reward._client = client
    reward.judge("Die Antwort.", {"tgt_lang": "de", "content": "Q?", "reference": "Ref."})
    return client.systems[-1]


# --------------------------------------------------------------------------- 1. the prompt reaches the judge call
def check_prompt_reaches_judge(mutant: str | None) -> None:
    import speech_llm.full_duplex.common.tasks.iwslt.tasks as T
    from speech_llm.full_duplex.moshi_family.rl.v2 import rewards as V2
    from speech_llm.full_duplex.common.rl_spec import iwslt as I
    from speech_llm.full_duplex.common.rl_spec import policy as P

    contribute = mutant_if(mutant == "no_contribute", V2.IwsltScoreRt, "contribute",
                           'kw["judge_prompt"] = HEDGE_WRONG', "pass")  # fmt: skip
    gate = mutant_if(mutant == "old_policy_strict", I, "iwslt_if_tasks",
                     "prompt=iwslt_judge_prompt(policy) if judged else V1.name",
                     'prompt="v2_hedge_wrong" if judged else V1.name')  # fmt: skip
    systems = {
        p.name: {"sqa": p.sqa.system, "s2tt": p.s2tt.system.format(lang="German")} for p in (T.V1, T.HEDGE_WRONG)
    }
    with contribute, gate:
        for task in ("sqa", "s2tt"):
            want = {OLD: "v1", MT_V9: "v1", P.RL2_POLICY_LATEST: "v2_hedge_wrong"}
            got, hashed = {}, {}
            for pol in want:
                spec, tr = _built(pol, task)
                sent = _sent_system(tr.reward, task)
                got[pol] = next((v for v, by_task in systems.items() if sent == by_task[task]), None)
                hashed[pol] = "prompt" in spec.reward.terms[0].term.hash_dict()
            check(got == want, f"1 {task}: the judge call's system prompt per policy {got}")
            check(hashed == {OLD: False, MT_V9: False, P.RL2_POLICY_LATEST: True},
                  f"1 {task}: 'prompt' hashed at the latest policy only {hashed}")  # fmt: skip
    v1_s2tt, v2_s2tt = T.V1.s2tt.system, T.HEDGE_WRONG.s2tt.system
    check(v2_s2tt.startswith(T._S2TT_TASK) and T._S2TT_SCALE in v2_s2tt and "HEDGE" in v2_s2tt
          and T.HEDGE_WRONG.sqa.system.startswith(T._SQA_TASK) and "HEDGE" not in v1_s2tt + T.V1.sqa.system,
          "1 each strict prompt is its v1 task text plus the hedge rule; v1 has none")  # fmt: skip


def check_hedge_cost(mutant: str | None) -> None:
    import dataclasses

    import speech_llm.full_duplex.common.tasks.iwslt.tasks as T
    from speech_llm.full_duplex.moshi_family.rl.rewards import iwslt_reward as R
    from speech_llm.full_duplex.moshi_family.rl.v2 import rewards as V2
    from speech_llm.full_duplex.common.rl_spec import policy as P

    cap = mutant_if(mutant == "no_cap", R.IwsltReward, "points",
                    "return min(verdict.score, self.task_judge.hedge_max) if verdict.hedged else verdict.score",
                    "return verdict.score")  # fmt: skip
    chrf = mutant_if(mutant == "hedge_keeps_chrf", R.IwsltReward, "score",
                     'if self.task == "s2tt" and verdict.hedged:', "if False:")  # fmt: skip
    ref = "Der Zug nach Berlin fährt um acht Uhr ab."
    hedge = "Der Zug nach Berlin fährt um acht oder um zwölf Uhr ab."
    wrong = "Der Zug nach Berlin fährt um zwölf Uhr ab."
    got = {}
    with cap, chrf:
        for pol in (OLD, P.RL2_POLICY_LATEST):
            _, tr = _built(pol, "s2tt")
            for name, text, reply in (("hedge", hedge, {"hedges": 1, "errors": "", "score": 3}),
                                      ("wrong", wrong, {"hedges": 0, "errors": "", "score": 2})):  # fmt: skip
                tr.reward._client = RecordingClient(reply)
                r = tr.reward.score(text, {"tgt_lang": "de", "reference": ref}, "text")
                got[(pol, name)] = (tr.reward.points(R.Verdict(**r["judge"])), round(r["score"], 3))
    new, old = got[(P.RL2_POLICY_LATEST, "hedge")], got[(OLD, "hedge")]
    check(new == (1, 0.25) and old[0] == 3 and new[1] < got[(P.RL2_POLICY_LATEST, "wrong")][1],
          f"1b s2tt: a counted hedge keeps 1 point and no chrF, below a committed wrong time, at the latest policy "
          f"only (points, score) {got}")  # fmt: skip

    # SQA: two or more candidates -> 0; a list answer is one candidate
    strict = T.HEDGE_WRONG
    if mutant == "no_sqa_cap":
        strict = dataclasses.replace(strict, sqa=T.TaskJudge(strict.sqa.system))
    if mutant == "sqa_list_trips":
        strict = dataclasses.replace(strict, sqa=dataclasses.replace(strict.sqa, hedge_min=1))
    sqa = {}
    with patched(V2, "HEDGE_WRONG", strict):
        for pol in (OLD, P.RL2_POLICY_LATEST):
            _, tr = _built(pol, "sqa")
            for name, n in (("hedge", 2), ("list", 1)):
                tr.reward._client = RecordingClient({"answer": "x", "n_candidates": n, "reason": "", "score": 2})
                judged = tr.reward.judge("Bread and milk.", {"content": "Q?", "reference": "Bread and milk."})
                sqa[(pol, name)] = tr.reward.points(judged)
    check(sqa == {(OLD, "hedge"): 2, (OLD, "list"): 2, (P.RL2_POLICY_LATEST, "hedge"): 0,
                  (P.RL2_POLICY_LATEST, "list"): 2},
          f"1b sqa: two candidates score 0, a list answer keeps its 2, at the latest policy only {sqa}")  # fmt: skip


# ---------------------------------------------------------------------- 2. the anchors judge with the same prompt
def check_anchors_same_prompt(mutant: str | None) -> None:
    from speech_llm.full_duplex.moshi_family.rl.asr import asr_worker
    from speech_llm.full_duplex.moshi_family.rl.data import iwslt_anchors as A
    from speech_llm.full_duplex.common.rl_spec import policy as P

    class Tts:
        def __init__(self):
            self.spec = {"backend": "seamless_tts"}

        def start(self):
            pass

    source = types.SimpleNamespace(attach_anchors=lambda a: None)
    own = mutant_if(mutant == "anchors_copied_settings", A, "attach_online_anchors", "judge=reward.judge_settings,",
                    "judge=type(reward.judge_settings)(reward.judge_model, reward.judge_base_url),")  # fmt: skip
    with tempfile.TemporaryDirectory() as d, own, patched(asr_worker, "worker", lambda spec: Tts()):
        for pol in (OLD, P.RL2_POLICY_LATEST):
            spec, tr = _built(pol, "s2tt")
            asr = types.SimpleNamespace(spec={"model": "seamless", "device": "cpu"})
            anchors = A.attach_online_anchors(source, spec.source, reward=tr.reward, asr=asr, ctx=_ctx(d))
            same = _sent_system(anchors.reward, "s2tt") == _sent_system(tr.reward, "s2tt")
            anchors.close()
            own_instance = anchors.reward is not tr.reward
            check(same and own_instance and anchors.reward.judge_settings is tr.reward.judge_settings,
                  f"2 {pol}: the anchors' own reward uses the task reward's judge settings (own instance "
                  f"{own_instance}; prompts {anchors.reward.prompt.name} vs {tr.reward.prompt.name})")  # fmt: skip


# ------------------------------------------------------------------------------------- 3. the start-up selftest
def stub_judge(hedge_reply: dict, asked: list, commit_score: dict | None = None, near_slip: bool = False):
    """``IwsltReward.judge`` stand-in that passes every non-hedge fixture: the reference-faithful text gets the top
    score against its own reference and 0 against another, the near-miss 2 (s2tt) / 0 (sqa), the unrelated 0; a
    hedged case ``hedge_reply[task]`` (score, hedge counted), a committed control the top (or ``commit_score[task]``).
    Records each hedge case text it is asked about in ``asked``. ``near_slip``: each near-miss's FIRST call scores
    one too high (s2tt 3, sqa 1: the real judge's rare slip), later calls as above."""
    import speech_llm.full_duplex.common.tasks.iwslt.tasks as T
    from speech_llm.full_duplex.moshi_family.rl.rewards import iwslt_reward as R

    goods = {(f.good, f.ref) for f in R.S2TT_FIXTURES + R.SQA_FIXTURES}
    nears = {f.near for f in R.S2TT_FIXTURES + R.SQA_FIXTURES}
    hedges = {c.text: c.hedged for cs in T.HEDGE_CASES.values() for c in cs}
    near_calls: dict = {}

    def judge(self, hyp: str, meta: dict):
        top, counted = (4 if self.task == "s2tt" else 2), False
        if hyp in hedges:
            asked.append(hyp)
            s, counted = hedge_reply[self.task] if hedges[hyp] else ((commit_score or {}).get(self.task, top), False)
        elif (hyp, meta["reference"]) in goods:
            s = top
        elif hyp in nears:
            first = near_calls.setdefault(hyp, 0) == 0
            near_calls[hyp] += 1
            s = (2 if self.task == "s2tt" else 0) + int(near_slip and first)
        else:
            s = 0
        return R.Verdict(s, hedged=counted, raw=json.dumps({"score": s}), tokens=8)

    return judge


def check_selftest(mutant: str | None) -> None:
    import dataclasses

    import speech_llm.full_duplex.common.tasks.iwslt.tasks as T
    from speech_llm.full_duplex.moshi_family.rl.rewards import iwslt_reward as R
    from speech_llm.full_duplex.moshi_family.rl.v2 import rewards as V2
    from speech_llm.full_duplex.common.rl_spec import policy as P

    single = mutant_if(mutant == "near_single_call", R, "_fixture_score", "n = reward.prompt.fixture_calls",
                       "n = 1")  # fmt: skip
    no_hedge = mutant_if(mutant == "no_hedge_selftest", R, "selftest",
                         "if reward.task_judge is not None and not swap:", "if False:")  # fmt: skip
    v1_cases = dataclasses.replace(T.V1, hedge_cases=T.HEDGE_CASES)
    v1_too = patched(V2, "V1", v1_cases) if mutant == "v1_hedges" else contextlib.nullcontext()
    credits = {"sqa": (1, False), "s2tt": (3, False)}  # a judge that pays the hedges and counts none
    # a judge that scores the SQA hedge 0 and counts the S2TT hedge (its score of 3 is capped)
    strict = {"sqa": (0, False), "s2tt": (3, True)}
    with single, no_hedge, v1_too:
        for task in ("sqa", "s2tt"):
            outcome = {}
            for name, pol, hedge, commit, slip in (
                ("v2 judge credits hedges", P.RL2_POLICY_LATEST, credits, None, False),
                ("v2 judge strict", P.RL2_POLICY_LATEST, strict, None, False),
                ("v2 judge zeroes every 'or'", P.RL2_POLICY_LATEST, strict, {"sqa": 0, "s2tt": 1}, False),
                ("v2 near-miss slips once", P.RL2_POLICY_LATEST, strict, None, True),
                ("v1 judge credits hedges", OLD, credits, None, False),
                ("v1 near-miss slips once", OLD, credits, None, True),
            ):
                asked: list = []
                _, tr = _built(pol, task)
                with patched(R.IwsltReward, "judge", stub_judge(hedge, asked, commit, slip)):
                    try:
                        tr.selftest()
                        outcome[name] = ("ok", len(asked))
                    except RuntimeError as e:
                        msg = str(e)
                        why = "near" if "near-miss" in msg else "hedge" if "hedge" in msg or "committed" in msg else msg
                        outcome[name] = (f"refused {why[:80]}", len(asked))
            n = 3 * len(T.HEDGE_CASES[task])  # each case the median of three calls
            want = {"v2 judge credits hedges": ("refused hedge", n), "v2 judge strict": ("ok", n),
                    "v2 judge zeroes every 'or'": ("refused hedge", n), "v2 near-miss slips once": ("ok", n),
                    "v1 judge credits hedges": ("ok", 0), "v1 near-miss slips once": ("refused near", 0)}  # fmt: skip
            check(outcome == want, f"3 {task}: start-up selftest outcome (result, hedge cases judged) {outcome}")


# ---------------------------------------------------------------------------------------------------- 4. policy
def check_policy(mutant: str | None) -> None:
    from sisyphus import tk
    from speech_llm.full_duplex.common.rl_spec import job as J
    from speech_llm.full_duplex.common.rl_spec import policy as P
    from speech_llm.full_duplex.common.rl_spec.iwslt import iwslt_if_tasks
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_iwslt as tr

    class _Stop(Exception):
        pass

    got = {}

    def capture(**kw):
        got["tasks"], got["card"] = kw["tasks"], kw["card"]
        raise _Stop

    data = {t: (tk.Path(f"/dev/null/{t}"),) for t in INSTRUCTIONS}
    train = types.SimpleNamespace(replace=lambda **_: None, lr=1e-5, kl_beta=0.04)  # the card reads both
    prompts, cards = {}, {}
    with patched(tr, "RLFinetuneV2", capture), patched(tr, "iwslt_if_train", lambda *a, **k: None):
        for pol in (OLD, P.RL2_POLICY_LATEST):
            with contextlib.suppress(_Stop):
                tr.register_iwslt_if_rl("haru", None, pol=pol, train=train, name="guard", data=data)
            prompts[pol] = {t.source.task: t.reward.terms[0].term.prompt for t in got["tasks"]}
            cards[pol] = "hedge" in got["card"]["change"]
    v2 = "v2_hedge_wrong"
    check(prompts == {OLD: dict.fromkeys(("asr", "s2tt", "sqa", "qe"), "v1"),
                      P.RL2_POLICY_LATEST: {"asr": "v1", "s2tt": v2, "sqa": v2, "qe": "v1"}},
          f"4 register_iwslt_if_rl: judge prompts per policy {prompts}")  # fmt: skip
    check(cards == {OLD: False, P.RL2_POLICY_LATEST: True},
          f"4 the card names the hedge rule at the latest only {cards}")  # fmt: skip
    plain = iwslt_if_tasks({t: ("/dev/null/x",) for t in INSTRUCTIONS}, INSTRUCTIONS, policy=OLD)  # "v1" judges
    gate_src = "    if policy < RL2_POLICY_2026_12_09:\n        return\n"
    refused = {}
    with mutant_if(mutant == "no_check", J, "check_iwslt_judge_prompt", gate_src, "    return\n"):
        for pol in (OLD, MT_V9, P.RL2_POLICY_LATEST):
            try:
                J.check_iwslt_judge_prompt(pol, plain)
                refused[pol] = False
            except ValueError:
                refused[pol] = True
    check(refused == {OLD: False, MT_V9: False, P.RL2_POLICY_LATEST: True},
          f"4 a 'v1' judged IWSLT task is refused at the latest policy only ({refused})")  # fmt: skip


CASES = {
    check_prompt_reaches_judge: ("no_contribute", "old_policy_strict"),
    check_hedge_cost: ("no_cap", "hedge_keeps_chrf", "no_sqa_cap", "sqa_list_trips"),
    check_anchors_same_prompt: ("anchors_copied_settings",),
    check_selftest: ("no_hedge_selftest", "v1_hedges", "near_single_call"),
    check_policy: ("no_check",),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(m for ms in CASES.values() for m in ms))
    mutant = ap.parse_args().mutant
    for fn in CASES:
        try:
            fn(mutant)
        except Exception as e:  # a crash in one case is that case's failure
            check(False, f"{fn.__name__} raised {type(e).__name__}: {e}")
    print(f"{len(FAILS)} FAILED" if FAILS else "ALL PASS", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

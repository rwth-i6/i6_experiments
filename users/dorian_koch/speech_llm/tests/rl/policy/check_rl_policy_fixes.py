"""Guard: the RL fixes of ``RL2_POLICY_2026_12_07`` (bug triage 2026-12-07: B5b, B5h, E7), each driven through its real
code, on for arms at that policy and off (the old behaviour, same hash) for every arm declared before. Each case also
runs against a mutant that restores the old behaviour and must fail (``--mutant M``).

  1. PROBE RECORDINGS (B5b). ``IwsltItemSource`` on a stand-in LibriSQA table (6 recordings x 2 questions):
     with ``IwsltItems.probe_by_recording`` no training row shares a recording (``iwslt.sft.segment_key``) with a
     probe row and the probe rows are the same as without it; without it (the finished Haru arm) they do share.
     ``iwslt_if_tasks`` sets it from the policy; a qe recording probed in one language with an undamageable text
     still leaves the other language's training. Mutants ``probe_rows``, ``qe_order``.
  2. SPOKEN QE (B5h). ``track_rl_iwslt.register_iwslt_if_rl`` at the new policy (stopped at ``iwslt_if_tasks``):
     every QE wording asks for the spoken answer (no ``[ANSWER``),
     and ``iwslt.tasks.qe_choice_text`` scores the reply the wording asks for;
     at MT v8's policy (the finished Haru arm) the wordings are ``QE_INSTRUCTIONS``, unchanged; at
     ``RL2_POLICY_2026_12_20C`` ``QE_SPOKEN_INSTRUCTIONS``, unchanged; from ``RL2_POLICY_2026_12_23`` the SFT cells'
     ``iwslt.sft.QE_SPOKEN_WORDINGS`` (and the SFT reply forms are scored). Mutant ``qe_bracket``.
  3. TIMING CLIP (E7). The self-play reward spec from ``SelfPlayRubricRt.contribute`` (``presets.selfplay_task`` at
     the new policy) into ``SelfPlayJudgeReward.__call__``, no word budget, A's last word 9.5-11.0 s in a 10 s
     judged window: the timing facts and the judge's message end at 10.0 s; at an older policy the field stays at its
     default (not hashed) and the facts keep 11.0. Mutant ``timing_unclipped``.
  4. POLICY CHECK. ``RLFinetuneV2``'s ``check_task_fixes``: an arm at ``RL2_POLICY_2026_12_07`` built with an older
     policy's tasks (row split, bracket QE, unclipped timing) is refused; built with its own policy it passes.
     Mutant ``no_check``.

Setup venv, CPU, ~1 min, from the setup root or a worktree view::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/rl/policy/check_rl_policy_fixes.py [--mutant M]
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


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def mutant_if(on: bool, owner: object, name: str, old: str, new: str) -> contextlib.AbstractContextManager:
    return source_mutant(owner, name, old, new) if on else contextlib.nullcontext()


# ---------------------------------------------------------------------------------------------- 1. probe recordings
def _sqa_table(d: str) -> str:
    from datasets import Dataset

    rows = [{"id": f"librisqaI/1-2-{r}#{q}/sqa-en", "audio": {"bytes": b"", "path": ""}, "duration": 5.0,
             "task": "sqa", "src_lang": "en", "tgt_lang": "en", "prompt": "", "content": f"Question {q}?",
             "text": f"answer {r} {q}"} for r in range(6) for q in (1, 2)]  # fmt: skip
    Dataset.from_list(rows).save_to_disk(f"{d}/sqa")
    return f"{d}/sqa"


def check_probe_recordings(mutant: str | None) -> None:
    from speech_llm.full_duplex.common.tasks.iwslt.sft import segment_key
    from speech_llm.full_duplex.moshi_family.rl.data import iwslt_source as src

    from speech_llm.full_duplex.common.rl_spec.components import IwsltItems
    from speech_llm.full_duplex.common.rl_spec.iwslt import iwslt_if_tasks
    from speech_llm.full_duplex.common.rl_spec.policy import RL2_POLICY_LATEST

    def split(path: str, on: bool):
        spec = IwsltItems(task="sqa", datasets=(path,), instructions={"en": ("Answer.",)}, n_probe=2,
                          probe_by_recording=on)  # fmt: skip
        s = src.IwsltItemSource(spec, sr=16000, log=lambda *_: None)
        ids = s.tables[0].column("id").to_pylist()
        rec = lambda rows: {segment_key(ids[j]) for _, j in rows}  # noqa: E731
        return s.probe["en"], s.train["en"], rec(s.probe["en"]) & rec(s.train["en"])

    with tempfile.TemporaryDirectory() as d:
        path = _sqa_table(d)
        probe0, train0, shared0 = split(path, False)
        with mutant_if(mutant == "probe_rows", src.IwsltItemSource, "__init__", "if spec.probe_by_recording else None",
                       "if False else None"):  # fmt: skip
            probe1, train1, shared1 = split(path, True)
    check(bool(shared0), f"1 probe recordings: the old split shares {len(shared0)} probed recordings with training")
    check(not shared1 and probe1 == probe0 and len(train1) == len(train0) - len(shared0),
          f"1 probe recordings: the new split shares none ({sorted(shared1)}), same probe, "
          f"{len(train0) - len(train1)} training rows left out")  # fmt: skip
    data = {t: ("/dev/null/x",) for t in ("asr", "s2tt", "sqa", "qe")}
    ins = {"asr": {"en": ("a",)}, "sqa": {"en": ("a",)},
           "s2tt": {f"{x}:en": ("a",) for x in ("de", "it", "zh")},
           "qe": {f"{x}:en": ("{a} {b}",) for x in ("de", "it", "zh")}}  # fmt: skip
    flags = [
        {t.source.probe_by_recording for t in iwslt_if_tasks(data, ins, policy=p)} for p in (OLD, RL2_POLICY_LATEST)
    ]
    check(flags == [{False}, {True}], f"1 probe recordings: iwslt_if_tasks old policy off, latest on ({flags})")
    # qe: a recording probed in de with an undamageable text ("Ja.") must still leave zh training
    import numpy as np
    from datasets import Dataset

    n = 6
    probed = int(np.random.default_rng([0, 11, 0]).permutation(n)[0])  # de's probe row (the source's draw)
    rows = [{"id": f"covost2/r{r}/st-{lg}", "audio": {"bytes": b"", "path": ""}, "duration": 5.0, "task": "st",
             "src_lang": "en", "tgt_lang": lg, "prompt": "", "content": "",
             "text": "Ja." if (lg, r) == ("de", probed) else f"ein zwei {r} {lg}"}
            for lg in ("de", "zh") for r in range(n)]  # fmt: skip
    import inspect
    import textwrap

    init = textwrap.dedent(inspect.getsource(src.IwsltItemSource.__init__))
    drop = "dropped = self._drop_probe_recordings() if spec.probe_by_recording else None\n"
    block = init[init.index(drop) : init.index("self._passes: dict = {}")]  # the drop, then qe's filter
    late = block[len(drop) :].lstrip(" ") + drop + "    "  # the mutant: the drop after qe's filter (as first written)
    with tempfile.TemporaryDirectory() as d, mutant_if(mutant == "qe_order", src.IwsltItemSource, "__init__", block,
                                                       late):  # fmt: skip
        Dataset.from_list(rows).save_to_disk(f"{d}/st")
        ins = {f"{x}:en": ("{a} {b}",) for x in ("de", "zh")}
        spec = IwsltItems(task="qe", datasets=(f"{d}/st",), instructions=ins, tgt_langs=("de", "zh"), n_probe=1,
                          probe_by_recording=True)  # fmt: skip
        s = src.IwsltItemSource(spec, sr=16000, log=lambda *_: None)
        ids = s.tables[0].column("id").to_pylist()
        zh_train = {segment_key(ids[j]) for _, j in s.train["zh"]}
    check(
        f"covost2/r{probed}" not in zh_train,
        f"1 probe recordings: qe drops a probed recording before its damage filter (r{probed} out of zh training)",
    )


# ------------------------------------------------------------------------------------------------------ 2. spoken QE
def check_spoken_qe(mutant: str | None) -> None:
    from speech_llm.full_duplex.common.tasks.iwslt.tasks import qe_choice_speech, qe_choice_text

    from speech_llm.full_duplex.common.tasks.iwslt.sft import QE_REPLIES, QE_SPOKEN_WORDINGS
    from speech_llm.full_duplex.common.tasks.iwslt.tasks import QE_INSTRUCTIONS, QE_SPOKEN_INSTRUCTIONS
    from speech_llm.full_duplex.common.rl_spec import policy as P
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_iwslt as tr

    class _Stop(Exception):
        pass

    got = {}

    def capture(data, instructions, *, policy, **_):
        got[policy] = instructions["qe"]
        raise _Stop

    off = contextlib.ExitStack()  # the mutant: the old wordings at every policy
    if mutant == "qe_bracket":
        off.enter_context(patched(tr, "iwslt_qe_wording", lambda policy: "bracket"))
    with patched(tr, "iwslt_if_tasks", capture), off:
        for pol in (OLD, P.RL2_POLICY_2026_12_20C, P.RL2_POLICY_LATEST):
            with contextlib.suppress(_Stop):  # the arm's own registration, stopped before the job
                tr.register_iwslt_if_rl("haru", None, pol=pol, train=None, name="guard", data={})
    old, mid, new = got[OLD], got[P.RL2_POLICY_2026_12_20C], got[P.RL2_POLICY_LATEST]
    words = [w for ws in new.values() for w in ws]
    check(old == {f"{x}:{il}": QE_INSTRUCTIONS[il] for x in ("de", "it", "zh") for il in ("en", x)},
          "2 spoken QE: MT v8's policy keeps QE_INSTRUCTIONS (the finished arm's hash)")  # fmt: skip
    check(mid == {f"{x}:{il}": QE_SPOKEN_INSTRUCTIONS[il] for x in ("de", "it", "zh") for il in ("en", x)},
          "2 spoken QE: the 12-07 .. 12-20C epochs keep QE_SPOKEN_INSTRUCTIONS (their arms' hash)")  # fmt: skip
    check(new == {f"{x}:{il}": QE_SPOKEN_WORDINGS[il] for x in ("de", "it", "zh") for il in ("en", x)} and bool(words)
          and not any("[ANSWER" in w for w in words),
          f"2 spoken QE: the new wordings are the SFT cells' ({words[0][-60:]!r})")  # fmt: skip
    check(all(qe_choice_text(r.format(x=x)) == x and qe_choice_speech(r.format(x=x)) == x
              for r in QE_REPLIES for x in "AB"),
          "2 spoken QE: the SFT reply forms are scored on both channels")  # fmt: skip


# ---------------------------------------------------------------------------------------------------- 3. timing clip
class _Client:
    """A judge giving every metric 5; keeps the messages."""

    def __init__(self, metrics):
        self.metrics, self.msgs = metrics, []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, *, messages, **_):
        self.msgs.append(messages[-1]["content"])
        reply = {m: {"score": 5, "reason": "r"} for m in self.metrics}
        msg = types.SimpleNamespace(content=json.dumps(reply))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")], usage=None)


def _timing(policy: str, reward_module, mutant: str | None) -> tuple[dict, str, bool]:
    from speech_llm.full_duplex.moshi_family.rl.v2 import rewards as v2r

    from speech_llm.full_duplex.common.rl_spec import presets as PR

    term = PR.selfplay_task(policy, scenarios="/dev/null/s").reward.terms[0].term.replace(
        rubric="spj2_judge_v1", components=None, weights=None, transcript_format="utterance_v1",
        transcript_source=None,
    )  # fmt: skip
    kw: dict = {}
    v2r.SelfPlayRubricRt(term, None, types.SimpleNamespace(judge_url=lambda j: "u")).contribute(kw)
    metrics = ["adherence_a", "adherence_b", "understanding_a", "understanding_b", "coherence", "responsiveness"]
    text = "Duration: {duration} s.\nTRANSCRIPT:\n{transcript}\n\nTIMING:\n{timing}\n\nRate."
    rubric = {"text": text, "schema": {}, "metrics": metrics, "reason_chars": 240}
    rubric = {**rubric, **({"reward": kw["reward_spec"]} if kw.get("reward_spec") else {})}  # as selfplay_backend
    r = reward_module.SelfPlayJudgeReward(judge_model="x", judge_base_url="u", rubric=rubric)
    r._client = _Client(metrics)
    wa = [{"text": "hello", "start": 1.0, "end": 1.4}, {"text": "sooooo", "start": 9.5, "end": 11.0}]
    wb = [{"text": "hi", "start": 2.0, "end": 2.3}]
    ro = [types.SimpleNamespace(conv={"judged": None, "words": [wa, wb], "dur": 10.0, "prompts": ("p", "q")}, info={})]
    with mutant_if(mutant == "timing_unclipped", reward_module.SelfPlayJudgeReward, "_judge_one",
                   "if self.timing_clip_words:", "if False:"):  # fmt: skip
        r(types.SimpleNamespace(meta={"side": 0}), ro)
    return ro[0].info["timing"], r._client.msgs[-1], term.timing_clip_words


def check_timing_clip(mutant: str | None) -> None:
    from speech_llm.full_duplex.moshi_family.rl.rewards.selfplay import reward as sp_reward

    from speech_llm.full_duplex.common.rl_spec.policy import RL2_POLICY_LATEST

    t_old, msg_old, flag_old = _timing(OLD, sp_reward, None)
    t_new, msg_new, flag_new = _timing(RL2_POLICY_LATEST, sp_reward, mutant)
    check(not flag_old and t_old["last_speech_s"] == 11.0 and "11.0" in msg_old,
          f"3 timing clip: an older policy keeps the recorded end ({t_old['last_speech_s']})")  # fmt: skip
    clipped = t_new["last_speech_s"] == 10.0 and "Last speech ends at 10.0 s." in msg_new and "11.0" not in msg_new
    check(flag_new and clipped, f"3 timing clip: the new policy clips to the window ({t_new['last_speech_s']})")


# ---------------------------------------------------------------------------------------------------- 4. policy check
def check_policy_gate(mutant: str | None) -> None:
    from speech_llm.full_duplex.common.rl_spec import job as J
    from speech_llm.full_duplex.common.rl_spec import presets as PR
    from speech_llm.full_duplex.common.rl_spec.iwslt import iwslt_if_tasks
    from speech_llm.full_duplex.common.rl_spec.policy import RL2_POLICY_LATEST

    data = {t: ("/dev/null/x",) for t in ("asr", "s2tt", "sqa", "qe")}
    br = {"asr": {"en": ("a",)}, "sqa": {"en": ("a",)}, "s2tt": {f"{x}:en": ("a",) for x in ("de", "it", "zh")},
          "qe": {f"{x}:en": ("{a} {b} [ANSWER: A]",) for x in ("de", "it", "zh")}}  # fmt: skip
    sp = {**br, "qe": {f"{x}:en": ("{a} {b} Say A or B.",) for x in ("de", "it", "zh")}}
    from speech_llm.full_duplex.common.tasks.iwslt.sft import QE_SPOKEN_WORDINGS

    sft = {**br, "qe": {f"{x}:{il}": QE_SPOKEN_WORDINGS[il] for x in ("de", "it", "zh") for il in ("en", x)}}
    cases = {
        "IWSLT tasks of an older policy": (iwslt_if_tasks(data, sp, policy=OLD), True),
        "bracket QE wordings": (iwslt_if_tasks(data, br, policy=RL2_POLICY_LATEST), True),
        "self-play task of an older policy": ([PR.selfplay_task(OLD, scenarios="/dev/null/s")], True),
        "IWSLT tasks of the new policy": (iwslt_if_tasks(data, sft, policy=RL2_POLICY_LATEST), False),
        "self-play task of the new policy": ([PR.selfplay_task(RL2_POLICY_LATEST, scenarios="/dev/null/s")], False),
    }
    gate = "    if policy < RL2_POLICY_2026_12_07:\n        return\n"
    with mutant_if(mutant == "no_check", J, "check_task_fixes", gate, "    return\n"):
        for what, (tasks, refused) in cases.items():
            try:
                J.check_task_fixes(RL2_POLICY_LATEST, tasks)
                got = False
            except ValueError:
                got = True
            check(got == refused, f"4 policy check: {what} {'refused' if refused else 'passes'} (got refused={got})")
    gate = "    if policy < RL2_POLICY_2026_12_23:\n        return\n"
    with mutant_if(mutant == "no_qe_check", J, "check_iwslt_qe_wording", gate, "    return\n"):
        for what, tasks, pol, refused in (
            (
                "other spoken QE wordings at the new policy",
                iwslt_if_tasks(data, sp, policy=RL2_POLICY_LATEST),
                RL2_POLICY_LATEST,
                True,
            ),
            (
                "SFT QE wordings at the new policy",
                iwslt_if_tasks(data, sft, policy=RL2_POLICY_LATEST),
                RL2_POLICY_LATEST,
                False,
            ),
            ("other spoken QE wordings at 12-20C", iwslt_if_tasks(data, sp, policy=OLD), "rl2-2026-12-20c", False),
        ):
            try:
                J.check_iwslt_qe_wording(pol, tasks)
                got = False
            except ValueError:
                got = True
            check(
                got == refused, f"4 QE wording check: {what} {'refused' if refused else 'passes'} (got refused={got})"
            )


CASES = {
    check_probe_recordings: ("probe_rows", "qe_order"),
    check_spoken_qe: ("qe_bracket",),
    check_timing_clip: ("timing_unclipped",),
    check_policy_gate: ("no_check", "no_qe_check"),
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

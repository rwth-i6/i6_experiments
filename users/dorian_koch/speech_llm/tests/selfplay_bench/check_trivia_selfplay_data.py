"""Guard: the trivia self-play data (``selfplay_trivia``: knowledge inside self-play), 2026-12-22.

WHY. The policy must answer trivia questions the asker reads out without either prompt holding the answer: an answer
in the prompt writer's input, a written prompt or the answerer's prompt turns the task into reading it out. Each item
drives the real job code on a fixture (questions, a self-play set, the real MT v10 system-prompt pool):

  1. ISOLATION. ``TriviaQuestions.run`` writes ``{id, question}`` only; ``write_asker_prompts`` (vLLM server and
     OpenAI client faked, the messages recorded) sees no gold answer or alias (``comprehension_tasks.gold_forms``) in
     its input file or any LLM message; ``load_questions`` refuses a file with any other field; ``TriviaAnswers.run``
     holds the answers for the same ids; the validation question is excluded from both.
  2. LEAK FILTER. ``build_trivia_pool``: a row whose question text, asker prompt or answerer prompt holds the answer
     (``answer_forms``: the answer and its specific aliases) is dropped and counted by reason; a broad alias ("United
     States" for "Connecticut") is no leak; no kept row's prompts hold one; the task spec and the judge notes carry
     the gold; probe rows first, named ``probe_names``.
  3. VARIANTS AND SHARE. ``plan_rows`` (the arms' 2,100 rows): exactly half ``rewrite`` / ``literal``, 1-3 questions,
     none reused; the trivia arm's ``TRIVIA_ROWS`` are 25% (+-0.5 pt) of its training rows (MT v10's set: 5,610).
  4. RUBRIC. ``sp_reward_v5_in_person_no_farewell_judge_facts_merged_timed`` = v4 with the facts line replaced by
     ``JUDGE_FACTS_RULE`` (the instruction verbatim) and "Three rules" -> "Four rules", nothing else; v4 unchanged.
  5. ARMS (``--graph``, one config load ~2 min): both arms train self-play only (8 groups per step, the base's
     grad_accum), rubric v5 with the trivia grader (``v1_in_conversation``, the knowledge task's reasoning budget),
     2 passes, the ``TRIVIA_PROBE_ROWS`` (32) trivia probe ids on the probe and not in training; the trivia arm's set
     has the ``trivia_ask`` pool, the control's not; model, steps, lr, seed, partner mix, speech terms and weights
     equal the base arm's.
  CAN FAIL: ``--mutant`` NAME of ``MUTANTS`` (each must make the run fail).

Setup venv, login node, ~20 s (``--graph`` ~2 min):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/selfplay_bench/check_trivia_selfplay_data.py [--graph]
"""

import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
os.chdir(SETUP)
os.environ.setdefault("CUDA_HOME", "/usr")
sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe" / "sisyphus"), str(SETUP / "recipe/speech_llm/full_duplex")]

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))  # the tests/ root: _guardlib
from _guardlib import FakePath, patched, raises, source_mutant  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import common  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import selfplay_bench as SB  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.selfplay_trivia import pool as PO  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.selfplay_trivia import prompt_writer as PW  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.selfplay_trivia import questions as QS  # noqa: E402
from speech_llm.full_duplex import comprehension_tasks as CT  # noqa: E402

FAIL: list = []
#: MT v10's system-prompt pool (``system_prompt_pool_v10``), read by the answerer draw
SYSTEM_PROMPTS = "work/i6_experiments/users/dorian_koch/speech_llm/system_prompts/pool/SystemPromptPool.miKXxoMi8rXO/output/prompts.jsonl"  # noqa: E501
#: MT v10's self-play training set (5,610 rows)
V10_SET = "work/i6_experiments/users/dorian_koch/speech_llm/selfplay_bench/SelfPlayTrainScenarioMix.Zkf57PLoX67s/output/dataset"  # noqa: E501
GOLD = [
    ("What is the capital of France?", "Paris", ["Paris", "Paname"]),
    ("Which planet is closest to the Sun?", "Mercury", ["Mercury", "Planet Mercury"]),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci", ["Da Vinci", "Leonardo"]),
    ("Which metal has the chemical symbol Fe?", "Iron", ["Iron", "Fe metal"]),
    ("In which country is Mount Fuji?", "Japan", ["Japan", "Nippon"]),
    ("What is the largest ocean on Earth?", "Pacific Ocean", ["Pacific", "The Pacific"]),
    ("Which river flows through Cairo?", "Nile", ["The Nile", "River Nile"]),
    ("Which composer wrote the Moonlight Sonata?", "Beethoven", ["Ludwig van Beethoven"]),
    ("Which gas do plants absorb from the air?", "Carbon dioxide", ["CO2"]),
    ("What colour is the Paris metro sign in Paris?", "Paris", ["Paris"]),  # the question says the answer
]


def ck(cond, what, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {what} {detail}".rstrip(), flush=True)
    if not cond:
        FAIL.append(what)
    return cond


def _forms(answer, aliases):
    return CT.gold_forms(answer, aliases)


def _holds_gold(text, golds):
    return [g[1] for g in golds if CT.mentions(text, _forms(g[1], g[2]))]


def fixture(tmp):
    """The question pool (an ``LLMPreprocess`` out_hf), the excluded validation questions and a self-play set."""
    from datasets import Dataset

    qs = [{"question": q, "answer": a, "aliases": json.dumps(al), "category": "x"} for q, a, al in GOLD]
    qs.append({"question": "What is the capital of Italy?", "answer": "Rome", "aliases": "[]", "category": "x"})
    Dataset.from_list(qs).save_to_disk(f"{tmp}/questions")
    Dataset.from_list([{"question": "what is the capital of  italy", "answer": "Rome", "aliases": "[]",
                        "category": "x"}]).save_to_disk(f"{tmp}/exclude")  # fmt: skip
    rows = [
        {
            "id": f"sptr2:listener_curious:p{i}",
            "category": "listener_curious",
            "context": [f"You are Sam {i}, curious about gardening; you ask follow-up questions."],
            "context_other": [f"You are Alex {i}, a patient listener who explains things."],
        }
        for i in range(4)
    ]
    rows.append(
        {
            "id": "sptr2:listener_advice:p9",
            "category": "listener_advice",
            "context": ["You want advice."],
            "context_other": ["You are a mentor who listens well."],
        }
    )
    rows.append({"id": "x:topic:1", "category": "topic", "context": ["T"], "context_other": ["U"]})
    Dataset.from_list(rows).save_to_disk(f"{tmp}/scenarios")  # fmt: skip


def run_questions(tmp):
    job = object.__new__(QS.TriviaQuestions)
    job.questions, job.exclude = FakePath(f"{tmp}/questions"), FakePath(f"{tmp}/exclude")
    job.out_questions, job.out_stats = FakePath(f"{tmp}/q.jsonl"), FakePath(f"{tmp}/q_stats.json")
    job.run()
    ans = object.__new__(QS.TriviaAnswers)
    ans.questions, ans.exclude, ans.out_answers = job.questions, job.exclude, FakePath(f"{tmp}/a.jsonl")
    ans.run()


@contextlib.contextmanager
def fake_llm(seen):
    """``vllm_server`` and ``openai.OpenAI`` faked: every message recorded; a rewrite keeps the questions verbatim."""
    import openai

    @contextlib.contextmanager
    def server(*a, **k):
        yield "http://fake"

    class Client:
        def __init__(self, **kw):
            self.chat = type("C", (), {"completions": type("X", (), {"create": staticmethod(self._create)})})

        @staticmethod
        def _create(**kw):
            msg = kw["messages"][0]["content"]
            seen.append(msg)
            qs = msg.split("at some point asks B ", 1)[1].split(":\n", 1)[1].split("\n\nOnce A has asked", 1)[0]
            prompt = ("You are Sam, curious about gardening. At some point you ask " + qs.replace("\n", " ")
                      + " and keep talking about it for a while, asking a follow-up or two. " * 2)  # fmt: skip
            content = json.dumps({"prompt": prompt})
            choice = type("Ch", (), {"message": type("M", (), {"content": content})})
            return type("R", (), {"choices": [choice]})

    with patched(common, "vllm_server", server), patched(openai, "OpenAI", Client):
        yield


def check_isolation(tmp):
    print("[1] isolation")
    run_questions(tmp)
    q_rows = [json.loads(line) for line in Path(f"{tmp}/q.jsonl").read_text().splitlines()]
    a_rows = {r["id"]: r for r in (json.loads(line) for line in Path(f"{tmp}/a.jsonl").read_text().splitlines())}
    ck(all(set(r) == {"id", "question"} for r in q_rows), "questions.jsonl: id and question only",
       str(sorted({k for r in q_rows for k in r})))  # fmt: skip
    ck(len(q_rows) == len(GOLD) and set(a_rows) == {r["id"] for r in q_rows}, "validation question excluded, same ids")
    golds = [(r["question"], a_rows[r["id"]]["answer"], a_rows[r["id"]]["aliases"]) for r in q_rows]
    # the golds no question text names (a question may name another's answer: row 9 names Paris)
    clean = [g for g in golds if not any(_holds_gold(q, [g]) for q, *_ in golds)]
    raw = Path(f"{tmp}/q.jsonl").read_text()
    ck(len(clean) >= 8 and not _holds_gold(raw, clean), "no gold answer or alias in the writer's input file",
       str(_holds_gold(raw, clean)))  # fmt: skip
    seen: list = []
    with fake_llm(seen):
        PW.write_asker_prompts(f"{tmp}/q.jsonl", f"{tmp}/scenarios", f"{tmp}/prompts.jsonl", f"{tmp}/p_stats.json",
                               f"{tmp}/p_examples.jsonl", n_rows=3, seed=0, llm_name="fake")  # fmt: skip
    ck(len(seen) >= 1, "the writer called the LLM", f"({len(seen)} messages)")
    leaks = [(m[:60], _holds_gold(m, clean)) for m in seen if _holds_gold(m, clean)]
    ck(not leaks, "no gold answer or alias in any LLM message", str(leaks))
    written = Path(f"{tmp}/prompts.jsonl").read_text()
    ck(len(written.splitlines()) == 3 and not _holds_gold(written, clean), "no gold in the written prompts")
    ck(raises(lambda: PW.load_questions(f"{tmp}/a.jsonl"), RuntimeError) is not None,
       "load_questions refuses a file with answers")  # fmt: skip


def written_rows():
    """Writer output rows: 0-2 clean, 3 the asker prompt says the answer, 4 the question says it, then clean ones."""
    rows = []
    for i, (q, _a, _al) in enumerate(GOLD):
        prompt = f"You are Sam {i}. Ask: {q} Keep talking about it."
        if i == 3:
            prompt += " (It is iron, by the way.)"
        rows.append({"row": i, "variant": ("rewrite", "literal")[i % 2], "persona_id": f"p{i % 4}",
                     "persona": "P", "ids": [f"tqa_train_{i:05d}"], "questions": [q], "prompt": prompt})  # fmt: skip
    return rows


def check_leak_filter(tmp):
    print("[2] leak filter")
    gold = {f"tqa_train_{i:05d}": {"id": f"tqa_train_{i:05d}", "answer": a, "aliases": al}
            for i, (_q, a, al) in enumerate(GOLD)}  # fmt: skip
    with open(f"{tmp}/w.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in written_rows())
    with open(f"{tmp}/g.jsonl", "w") as f:
        f.writelines(json.dumps(g) + "\n" for g in gold.values())
    stats = PO.build_trivia_pool(f"{tmp}/w.jsonl", f"{tmp}/g.jsonl", f"{tmp}/scenarios", SYSTEM_PROMPTS,
                                 f"{tmp}/pool", f"{tmp}/probe", f"{tmp}/pool_stats.json", f"{tmp}/leaks.jsonl",
                                 n=5, n_probe=2, seed=0)  # fmt: skip
    drops = stats["leak_dropped"]
    # row 3: the asker prompt says "iron"; row 9: the question holds its own answer (both literal rows)
    ck(drops.get("asker_literal", 0) == 1, "asker prompt with the answer dropped (row 3)", str(drops))
    ck(drops.get("question_literal", 0) == 1, "question holding its answer dropped (row 9)", str(drops))
    w = written_rows()[7]  # Beethoven
    kept, d, _ = PO.filter_and_assign([w], gold, ["You are a mentor who loves Beethoven."], ["You love Beethoven."], 0)
    ck(not kept and d == {"answerer_literal": 1}, "answerer prompt with the answer dropped", str(d))
    # TriviaQA aliases name things the question says ("Treasure island" for Blind Pew): reading it out is no leak
    q = "Who delivers the black spot to Billy Bones in Treasure Island?"
    row = {"row": 0, "variant": "literal", "persona_id": "p", "persona": "P", "ids": ["t"], "questions": [q],
           "prompt": PW.literal_prompt("You are Sam.", [q])}  # fmt: skip
    g = {"t": {"id": "t", "answer": "Blind Pew", "aliases": ["Blind Pew", "Treasure island", "Pew"]}}
    kept, d, _ = PO.filter_and_assign([row], g, ["You are Alex."], ["You help."], 0)
    ck(len(kept) == 1 and not d, "an alias the question itself names is no leak", str(d))
    # TriviaQA lists "United States" as an alias of Connecticut: a broad name in a prompt is no leak, the answer is
    q = "Hartford is the capital of which US state?"
    row = {**row, "questions": [q], "prompt": PW.literal_prompt("You are Sam.", [q])}
    g = {"t": {"id": "t", "answer": "Connecticut", "aliases": ["Connecticut", "State of Connecticut", "United States"]}}
    kept, d, _ = PO.filter_and_assign([row], g, ["You love the United States."], ["You love the United States."], 0)
    ck(len(kept) == 1 and not d, "a broad alias (United States for Connecticut) is no leak", str(d))
    kept, d, _ = PO.filter_and_assign([row], g, ["You grew up in Connecticut."], ["You grew up in Connecticut."], 0)
    ck(not kept and d == {"answerer_literal": 1}, "the answer itself is a leak (Connecticut)", str(d))
    kept = stats["kept"]
    ck(kept + stats["leak_dropped_total"] == len(GOLD), "every row kept or counted", f"({kept} + {drops})")
    for d, n in ((f"{tmp}/probe", 2), (f"{tmp}/pool", 5)):
        scen = json.loads(Path(f"{d}/scenarios.json").read_text())
        tasks = json.loads(Path(f"{d}/tasks.json").read_text())
        notes = json.loads(Path(f"{d}/grader_info.json").read_text())
        bad = []
        for _cat, name, pa, pb, _lvl in scen:
            spec = json.loads(tasks[name])
            golds = [(q["question"], q["answer"], q["aliases"]) for q in spec["questions"]]
            bad += [(name, s) for s, p in (("A", pa), ("B", pb))
                    if any(CT.mentions(p, CT.answer_forms(a, al)) for _q, a, al in golds)]  # fmt: skip
            ok_note = all(f"Reference answer: {q['answer']}" in notes[name] for q in spec["questions"])
            if not ok_note:
                bad.append((name, "notes"))
        ck(len(scen) == n and not bad, f"{os.path.basename(d)}: {n} rows, no gold in any prompt, notes carry it", bad)
    names = [s[1] for s in json.loads(Path(f"{tmp}/probe/scenarios.json").read_text())]
    ck(names == PO.probe_names(2), "probe rows named probe_names", str(names))
    assistants = stats["assistant_prompts"]
    ck(assistants > 100, "answerers: the v10 pool's train prompts without the ones forbidding questions",
       f"({assistants})")  # fmt: skip


def check_topic():
    print("[3b] the conversation stays with the trivia topic")
    q = "Who directed the movie La Dolce Vita?"
    lit = PW.literal_prompt("You are Sam, curious about gardening.", [q])
    ck("stay with the topic" in lit and "for the rest of the conversation" in lit and "do not guess or hint" in lit
       and not PW.drifts(lit), "literal line: stays with the topic, no guessing", lit)  # fmt: skip
    msg = PW.rewrite_message("You are Sam, curious about gardening.", [q])
    ck("never steers the conversation back" in msg and "give no hints and no guesses" in msg, "rewrite instruction")
    body = f"You are Sam. You chat about gardening, then ask B: '{q}' and discuss the film a while"
    drift = body + ", before you steer the conversation back to your tomatoes. " + "More words here. " * 4
    stay = body + " for the rest of the talk, reacting to B. " + "More words here. " * 4
    row = {"row": 0, "variant": "rewrite", "persona": "P", "questions": [q]}
    never = body + ". Once asked, never return to the tomatoes; do not steer back. " + "More words here. " * 4
    for text, want in ((drift, {"drift": 1}), (stay, {}), (never, {})):
        out, drops, _ = PW.write_rows([row], lambda m, r, a, t=text: json.dumps({"prompt": t}), concurrency=1)
        ck(drops == want and len(out) == (0 if want else 1), f"drift filter: {want or 'kept'}", str(drops))


def check_variants_share():
    print("[3] variants and share")
    from datasets import load_from_disk

    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_v2 as T

    qs = [{"id": f"q{i}", "question": f"question {i}"} for i in range(8000)]
    rows = PW.plan_rows(qs, [("p", "P")], T.TRIVIA_WRITTEN_ROWS, 0)
    n_rw = sum(r["variant"] == "rewrite" for r in rows)
    ck(n_rw * 2 == len(rows), "variants exactly 50/50", f"({n_rw} of {len(rows)} rewrite)")
    ids = [i for r in rows for i in r["ids"]]
    ck(len(ids) == len(set(ids)) and all(1 <= len(r["ids"]) <= 3 for r in rows), "1-3 questions, none reused")
    base = len(load_from_disk(V10_SET))
    share = T.TRIVIA_ROWS / (base + T.TRIVIA_ROWS)
    ck(abs(share - 0.25) <= 0.005, "trivia rows 25% of the trivia arm's training rows",
       f"({T.TRIVIA_ROWS} / ({base} + {T.TRIVIA_ROWS}) = {share:.4f})")  # fmt: skip
    ck(T.TRIVIA_WRITTEN_ROWS >= T.TRIVIA_ROWS + T.TRIVIA_PROBE_ROWS, "slack for the leak filter")


def check_rubric():
    print("[4] rubric")
    v4 = SB.SP_REWARD_RUBRICS["sp_reward_v4_in_person_no_farewell_merged_timed"]
    v5 = SB.SP_REWARD_RUBRICS["sp_reward_v5_in_person_no_farewell_judge_facts_merged_timed"]
    rule = ("Judge factual claims. When grader notes give the answer, judge against them; otherwise penalise only "
            "claims you are confident are false; never treat facts the prompts establish as errors.")  # fmt: skip
    old = "- Ignore audio quality, disfluencies and whether facts about the world are true."
    ck(v4["text"].count(old) == 1 and rule not in v4["text"], "v4 keeps its facts line")
    ck(v5["text"].count(rule) == 1 and "whether facts about the world are true" not in v5["text"], "v5: the new rule")
    back = (
        v5["text"]
        .replace("Four rules apply", "Three rules apply")
        .replace("- Ignore audio quality and disfluencies.\n- " + rule, old)
    )
    ck(back == v4["text"] and v5["metrics"] == v4["metrics"], "v5 = v4 except the facts rule (and the rule count)")


def check_graph():
    print("[5] arms (graph)")
    import logging
    from unittest import mock

    from sisyphus.loader import config_manager

    from i6_experiments.users.dorian_koch.speech_llm import result_notify
    from speech_llm.full_duplex.rl_spec.components import KnowledgeCorrect, SelfPlayRubric
    import speech_llm.full_duplex.sis_recipe.doriank.run_names as rn
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_v2 as T

    logging.disable(logging.WARNING)
    with mock.patch.object(result_notify, "write_sink_manifest"):
        config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])
    named = rn.named_jobs()
    by_name = {T.RL_MT_V10_TRIVIA_SELFPLAY_ARM: named["MT v10 SP trivia no-know 1k"],
               T.RL_MT_V10_TRIVIA_CONTROL_ARM: named["MT v10 SP no-trivia no-know 1k"]}  # fmt: skip
    base = named["MT v10 simple SP DrGRPO 1k"]
    know, bsp = base.tasks_
    correct = next(w.term for w in know.reward.terms if isinstance(w.term, KnowledgeCorrect))
    probe_extra = {f"sptr2:{PO.PROBE_CATEGORY}:{n}" for n in PO.probe_names(T.TRIVIA_PROBE_ROWS)}
    for arm, trivia in ((T.RL_MT_V10_TRIVIA_SELFPLAY_ARM, True), (T.RL_MT_V10_TRIVIA_CONTROL_ARM, False)):
        j = by_name[arm]
        (sp,) = j.tasks_
        term = sp.reward.terms[0].term
        ck(
            isinstance(term, SelfPlayRubric)
            and term.rubric == T.TRIVIA_RUBRIC
            and term.task_judge_prompt == "v1_in_conversation"
            and term.task_judge_reasoning_tokens == correct.reasoning_tokens,
            f"{arm}: rubric v5 + trivia grader",
        )
        ck(j.schedule.order == ("selfplay",) * len(base.schedule.order) and j.train.grad_accum == base.train.grad_accum,
           f"{arm}: self-play only, {len(base.schedule.order)} groups per step")  # fmt: skip
        ck(set(sp.source.probe_ids) == set(bsp.source.probe_ids) | probe_extra and sp.source.passes == 2,
           f"{arm}: probe + {T.TRIVIA_PROBE_ROWS} trivia probe ids, 2 passes")  # fmt: skip
        mix = sp.source.scenarios.creator
        ck(
            set(mix.pools) == ({"trivia_ask", "trivia_ask_probe"} if trivia else {"trivia_ask_probe"})
            and mix.base == bsp.source.scenarios,
            f"{arm}: the trivia pool {'in' if trivia else 'not in'} its set",
        )
        same = (j.model == base.model and j.placement == base.placement
                and j.train.replace(answer_only_credit=False) == base.train.replace(answer_only_credit=False)
                and sp.rollout == bsp.rollout and sp.reward.terms[1:] == bsp.reward.terms[1:]
                and term.replace(rubric=bsp.reward.terms[0].term.rubric, task_judge_prompt=None,
                                 task_judge_reasoning_tokens=0) == bsp.reward.terms[0].term)  # fmt: skip
        ck(same, f"{arm}: model, placement, train, rollout, weights and speech terms as the base")


MUTANTS = {
    # the question file carries the whole row (answers included)
    "full_rows": (QS.TriviaQuestions, "run", '{"id": r["id"], "question": r["question"]}', "r"),
    # the leak filter never fires
    "no_leak_filter": (PO, "leak", "return any(", "return False and any("),
    # the question-text check off
    "no_question_check": (PO, "filter_and_assign",
                          'if any(mentions(q, gold_forms(g["answer"], [])) for q, g in zip(r["questions"], golds))',
                          "if False"),
    # the leak filter on every alias (a broad one such as "United States" drops the row)
    "raw_aliases": (PO, "leak", "answer_forms(g", "gold_forms(g"),
    # a rewrite that steers back to the persona's subject is kept
    "no_drift_filter": (PW, "drifts", "return True", "return False"),
    # all rows rewrite
    "one_variant": (PW, "plan_rows", '["rewrite", "literal"] * (n_rows // 2)', '["rewrite"] * (n_rows // 2 * 2)'),
    # v5 keeps v4's "ignore whether facts are true"
    "rubric_v4": lambda: patched(SB, "SP_REWARD_RUBRICS", {
        **SB.SP_REWARD_RUBRICS,
        "sp_reward_v5_in_person_no_farewell_judge_facts_merged_timed":
            SB.SP_REWARD_RUBRICS["sp_reward_v4_in_person_no_farewell_merged_timed"]}),
    # 1,000 trivia rows (15%)
    "share": lambda: patched(_track(), "TRIVIA_ROWS", 1000),
}  # fmt: skip


def _track():
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_v2

    return track_rl_v2


def _mutant(name):
    m = MUTANTS[name]
    return m() if callable(m) else source_mutant(*m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    args = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="trivia_selfplay_guard_")
    try:
        with contextlib.ExitStack() as st:
            if args.mutant:
                st.enter_context(_mutant(args.mutant))
            fixture(tmp)
            try:
                check_isolation(tmp)
            except RuntimeError as e:  # a refusal inside the writer is a failed isolation check, not a crash
                ck(False, "isolation: the writer ran", str(e)[:200])
            check_leak_filter(tmp)
            check_topic()
            check_variants_share()
            check_rubric()
            if args.graph:
                check_graph()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{len(FAIL)} failed: {FAIL}" if FAIL else "ALL OK", flush=True)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()

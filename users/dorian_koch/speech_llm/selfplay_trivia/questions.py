"""The trivia question pool split in two: ``TriviaQuestions`` (``{id, question}``, the prompt writer's input) and
``TriviaAnswers`` (``{id, answer, aliases}``, the grading path's). Both select the same rows (``select_rows``)."""

from __future__ import annotations

import json

from sisyphus import Job, Task, tk


def select_rows(questions: str, exclude: str) -> tuple[list[dict], dict]:
    """The knowledge task's question pool: the rows of ``questions`` (an ``LLMPreprocess`` out_hf) whose normalised
    question (``knowledge_segments.norm_question``, the knowledge source's own rule) is not in ``exclude``, each with
    ``id`` = ``tqa_train_<row index>`` -> (rows with ``id``, ``question``, ``answer``, ``aliases`` (a list), stats)."""
    import sys

    from datasets import load_from_disk

    from ..common import speech_llm_src

    sys.path.insert(0, speech_llm_src())  # the worker's cwd is the job dir: ``speech_llm`` is not importable
    from speech_llm.full_duplex.moshi_family.rl.data.knowledge_segments import norm_question

    excl = {norm_question(q) for q in load_from_disk(exclude)["question"]}
    ds = load_from_disk(questions)
    rows, dropped = [], 0
    for i, r in enumerate(ds):
        if norm_question(r["question"]) in excl:
            dropped += 1
            continue
        aliases = r["aliases"] if isinstance(r["aliases"], list) else json.loads(r["aliases"] or "[]")
        rows.append(
            {
                "id": f"tqa_train_{i:05d}",
                "question": str(r["question"]),
                "answer": str(r["answer"]),
                "aliases": [str(a) for a in aliases],
            }
        )
    return rows, {"rows_in": len(ds), "excluded": dropped, "rows": len(rows)}


class TriviaQuestions(Job):
    """``questions.jsonl``: ``{id, question}`` per row of the knowledge task's pool (``select_rows``); no answer or
    alias leaves this job. ``stats.json``: rows in, excluded (validation split), kept."""

    def __init__(self, *, questions: tk.Path, exclude: tk.Path):
        self.questions, self.exclude = questions, exclude
        self.out_questions = self.output_path("questions.jsonl")
        self.out_stats = self.output_path("stats.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        rows, stats = select_rows(self.questions.get_path(), self.exclude.get_path())
        with open(self.out_questions.get_path(), "w") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "question": r["question"]}) + "\n")
        with open(self.out_stats.get_path(), "w") as f:
            json.dump(stats, f, indent=1)
        print(f"[trivia-questions] {stats}", flush=True)


class TriviaAnswers(Job):
    """``answers.jsonl``: ``{id, answer, aliases}`` for ``TriviaQuestions``' ids (the same ``select_rows``); read only
    by the grading path (``pool.TriviaScenarioPool``)."""

    def __init__(self, *, questions: tk.Path, exclude: tk.Path):
        self.questions, self.exclude = questions, exclude
        self.out_answers = self.output_path("answers.jsonl")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        rows, stats = select_rows(self.questions.get_path(), self.exclude.get_path())
        with open(self.out_answers.get_path(), "w") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "answer": r["answer"], "aliases": r["aliases"]}) + "\n")
        print(f"[trivia-answers] {stats}", flush=True)

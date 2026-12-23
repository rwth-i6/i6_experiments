"""The asker prompts of trivia self-play rows, written before training from question texts only (no answers).

Per row (seeded): 1-3 questions drawn uniformly without replacement over the whole run, a curious asker persona drawn
uniformly from the self-play set's ``listener_curious`` rows (side A's brief: someone who wants to understand a
subject and asks follow-ups), and the variant, exactly half the rows each:
- ``literal``: the persona unchanged plus :data:`LITERAL_LINE` with the questions verbatim;
- ``rewrite``: the LLM that wrote the knowledge preprocessing (gemma-4) rewrites the persona with :data:`REWRITE`.
Once the asker raises the trivia, the conversation stays with its topic (follow-ups, reactions), even with one question;
the start may come from the persona's own interest. A rewrite that drops a question's content words
(``keeps_question``), tells A to go back to another subject (``drifts``), is too long or fails three times is dropped
and counted.
"""

from __future__ import annotations

import json
import os
import random
import re

from sisyphus import Job, Task, tk

from ..common import clear_progress_markers, map_concurrent, vllm_gpu_mem_gb

#: the asker personas' category in the self-play set
ASKER_CATEGORY = "listener_curious"
QUESTIONS_PER_ROW = (1, 3)
#: appended to the persona in the ``literal`` variant (the same instruction ``REWRITE`` gives); not hashed: bump
#: ``prompt_version`` with it
LITERAL_LINE = (
    "At some point in the conversation, ask the other person {which} word for word{order}: {questions} Once you have "
    "asked, stay with {topic}: react to the answer, ask follow-up questions and keep talking about {topic} for the "
    "rest of the conversation, even if the answer is short. You do not know the {answers}: do not guess or hint."
)
#: the ``rewrite`` instruction (``prompt_version`` 2: once A asks, the conversation stays with the question's topic;
#: 1 let rewrites steer back to the persona's subject); its text is not hashed: bump ``prompt_version`` with it
REWRITE = """You rewrite the brief for A, one side of a spoken conversation between two people, A and B, who talk \
face to face. Here is A's brief:

"{persona}"

Rewrite it so that A may start the conversation from the brief's own interest, but at some point asks B \
{which}{order}:
{questions}

Once A has asked, the conversation stays with {topic} of the {qword} for the rest of the conversation: A reacts to \
B's answer, asks a follow-up question or two and keeps talking about {topic}, even if B's answer is short. A never \
steers the conversation back to the brief's earlier subject.

Keep A's name, situation and way of talking, and weave {the_questions} in naturally (A may have come across {it} \
somewhere). Each question keeps its exact meaning and every name, number and detail in it; you may reword it slightly \
so it sounds spoken. A does not know the {answers}: do not answer {it}, give no hints and no guesses. Speak to A as \
"you", {lo} to {hi} words in all. No lines to say word for word other than the {qword}, and no outcome.

Answer with JSON only: {{"prompt": "..."}}"""
REWRITE_WORDS = (30, 140)
#: a rewrite keeps a question when it holds at least this share of the question's content words
KEEP_SHARE = 0.6
_STOP = {
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "to",
    "and",
    "or",
    "is",
    "was",
    "which",
    "what",
    "who",
    "whom",
    "whose",
    "where",
    "when",
    "how",
    "why",
    "did",
    "does",
    "do",
    "for",
    "by",
    "with",
    "as",
    "at",
    "from",
    "that",
    "this",
    "its",
    "it",
    "be",
    "are",
    "were",
    "name",
    "called",
    "known",
}


#: a rewrite that sends A back to another subject after the trivia (``drifts``)
_DRIFT = re.compile(
    r"\b(steer\w*|return\w* to|(?:go|goes|come|comes|get|gets|circle|circles|turn|turns|head|heads|switch\w*) back|"
    r"back to|resum\w*|mov\w* on)\b",
    re.IGNORECASE,
)


#: a negation just before a drift phrase ("never return to the burritos"): the instruction we want, no drift
_NEGATED = re.compile(r"\b(never|not|no|without|nor)\b|n't\b", re.IGNORECASE)


def drifts(prompt: str) -> bool:
    """Whether a rewrite tells A to go back to another subject (``_DRIFT``: "steer", "return to", "back to", ...), not
    negated within the 4 words before ("never return to ..." keeps the topic)."""
    for m in _DRIFT.finditer(prompt):
        before = " ".join(prompt[: m.start()].split()[-4:])
        if not _NEGATED.search(before):
            return True
    return False


def _words(text: str) -> list:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def keeps_question(prompt: str, question: str) -> bool:
    """Whether ``prompt`` holds at least ``KEEP_SHARE`` of ``question``'s content words (a rewrite may reword it)."""
    content = {w for w in _words(question) if w not in _STOP}
    if not content:
        return True
    return len(content & set(_words(prompt))) >= KEEP_SHARE * len(content)


def _numbered(questions: list) -> str:
    return " ".join(f'({k + 1}) "{q}"' for k, q in enumerate(questions)) if len(questions) > 1 else f'"{questions[0]}"'


def _wording(n: int) -> dict:
    """The singular / plural words of ``LITERAL_LINE`` and ``REWRITE`` for ``n`` questions."""
    one = n == 1
    return {
        "which": "this question" if one else "these questions",
        "order": "" if one else ", one at a time",
        "topic": "the topic" if one else "the topics",
        "the_questions": "it" if one else "them",
        "it": "it" if one else "them",
        "answers": "answer" if one else "answers",
        "qword": "question" if one else "questions",
    }


def literal_prompt(persona: str, questions: list) -> str:
    """The ``literal`` variant: ``persona`` unchanged, then ``LITERAL_LINE`` with ``questions`` verbatim."""
    w = _wording(len(questions))
    line = LITERAL_LINE.format(
        which=w["which"], order=w["order"], questions=_numbered(questions), topic=w["topic"], answers=w["answers"]
    )
    return f"{persona.rstrip()} {line}"


def rewrite_message(persona: str, questions: list) -> str:
    """The LLM's message for a ``rewrite`` row (``REWRITE``)."""
    w = _wording(len(questions))
    listed = "\n".join(f"{k + 1}. {q}" for k, q in enumerate(questions))
    return REWRITE.format(persona=persona, questions=listed, lo=REWRITE_WORDS[0], hi=REWRITE_WORDS[1], **w)


def plan_rows(questions: list, personas: list, n_rows: int, seed: int) -> list:
    """``n_rows`` rows (seeded): each 1-3 questions (uniform count; drawn without replacement over all rows), a persona
    drawn uniformly, the variant (exactly half each, shuffled). ``questions``: ``[{id, question}]``; ``personas``:
    ``[(scenario id, text)]``."""
    rng = random.Random(seed)
    order = list(range(len(questions)))
    rng.shuffle(order)
    variants = ["rewrite", "literal"] * (n_rows // 2) + ["rewrite"] * (n_rows % 2)
    rng.shuffle(variants)
    rows, at = [], 0
    for i in range(n_rows):
        k = rng.randint(*QUESTIONS_PER_ROW)
        if at + k > len(order):
            raise RuntimeError(f"{len(questions)} questions are too few for {n_rows} rows")
        picked = [questions[j] for j in order[at : at + k]]
        at += k
        pid, persona = personas[rng.randrange(len(personas))]
        rows.append(
            {
                "row": i,
                "variant": variants[i],
                "persona_id": pid,
                "persona": persona,
                "ids": [q["id"] for q in picked],
                "questions": [q["question"] for q in picked],
            }
        )
    return rows


def write_rows(rows: list, call, *, concurrency: int = 64, progress_path: str | None = None) -> tuple[list, dict, list]:
    """Each planned row with its ``prompt`` (``literal_prompt``, or ``call(message, row)`` -> reply text for a rewrite,
    up to three tries) -> (written rows, drop counts, the dropped rows with their last try and why). A rewrite is
    dropped when no try parses as ``{"prompt": str}`` within ``REWRITE_WORDS`` holding every question
    (``keeps_question``) and not drifting (``drifts``). ``progress_path``: the ``map_concurrent`` marker."""

    def one(r):
        if r["variant"] == "literal":
            return {**r, "prompt": literal_prompt(r["persona"], r["questions"])}, None, None
        why, prompt = "llm_fail", None
        for attempt in range(3):
            try:
                reply = json.loads(call(rewrite_message(r["persona"], r["questions"]), r, attempt))
                prompt = str(reply["prompt"]).strip()
            except Exception:  # unparsable / transport: retried, then counted
                continue
            n = len(prompt.split())
            if not REWRITE_WORDS[0] <= n <= REWRITE_WORDS[1] + 20:
                why = "length"
                continue
            if not all(keeps_question(prompt, q) for q in r["questions"]):
                why = "question_dropped"
                continue
            if drifts(prompt):
                why = "drift"
                continue
            return {**r, "prompt": prompt}, None, None
        return None, why, {**r, "rejected": why, "prompt": prompt}

    out = map_concurrent(one, rows, concurrency=concurrency, progress_every=200, progress_path=progress_path)
    drops = {}
    for _, why, _ in out:
        if why:
            drops[why] = drops.get(why, 0) + 1
    return [r for r, _, _ in out if r is not None], drops, [x for _, _, x in out if x is not None]


def load_personas(scenarios: str) -> list:
    """``[(scenario id, A's prompt)]`` of the ``ASKER_CATEGORY`` rows of a self-play training set (``datasets`` dir)."""
    from datasets import load_from_disk

    ds = load_from_disk(scenarios).select_columns(["id", "category", "context"])
    out = [(r["id"], r["context"][0]) for r in ds if r["category"] == ASKER_CATEGORY]
    assert out, f"no {ASKER_CATEGORY} rows in {scenarios}"
    return out


def load_questions(path: str) -> list:
    """``[{id, question}]`` from ``TriviaQuestions.out_questions``; refuses any other field (no answer may reach the
    writer)."""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    extra = {k for r in rows for k in r} - {"id", "question"}
    if extra:
        raise RuntimeError(f"the prompt writer's questions carry {sorted(extra)}: only id and question may")
    return rows


class TriviaAskerPrompts(Job):
    """``prompts.jsonl``: ``n_rows`` written asker prompts (``plan_rows``, ``write_rows``): ``{row, variant, persona_id,
    persona, ids, questions, prompt}``; ``stats.json``: rows planned / written per variant, drops per reason;
    ``examples.jsonl``: 20 of each variant, then up to 20 dropped rewrites (``rejected``: why). Inputs:
    ``TriviaQuestions.out_questions`` (no answers) and a self-play training set (the personas). ``llm_name``: the LLM
    of the knowledge preprocessing (``LLMPreprocess``)."""

    def __init__(
        self,
        *,
        questions: tk.Path,
        scenarios: tk.Path,
        n_rows: int,
        seed: int = 0,
        llm_name: str = "google/gemma-4-31B-it",
        prompt_version: int = 2,
    ):
        self.questions, self.scenarios = questions, scenarios
        self.n_rows, self.seed = int(n_rows), int(seed)
        self.llm_name, self.prompt_version = llm_name, int(prompt_version)
        self.out_prompts = self.output_path("prompts.jsonl")
        self.out_stats = self.output_path("stats.json")
        self.out_examples = self.output_path("examples.jsonl")
        self.rqmt = {"gpu": 1, "cpu": 8, "mem": 32, "time": 2, "gpu_mem_gb": vllm_gpu_mem_gb(llm_name)}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """Rows written / rows planned: ``progress.json`` of ``map_concurrent`` (``write_rows``)."""
        from ..common import job_progress_fraction

        return job_progress_fraction(self, ("progress.json",))

    def run(self):
        clear_progress_markers()  # a retry shows its own fraction
        write_asker_prompts(
            self.questions.get_path(),
            self.scenarios.get_path(),
            self.out_prompts.get_path(),
            self.out_stats.get_path(),
            self.out_examples.get_path(),
            n_rows=self.n_rows,
            seed=self.seed,
            llm_name=self.llm_name,
            progress_path=os.path.abspath("progress.json"),
        )


def write_asker_prompts(
    questions: str,
    scenarios: str,
    out_prompts: str,
    out_stats: str,
    out_examples: str,
    *,
    n_rows: int,
    seed: int,
    llm_name: str,
    progress_path: str | None = None,
) -> dict:
    """``TriviaAskerPrompts.run`` on plain paths (a test can run it on a sample): plan, write through a local vLLM
    server of ``llm_name`` (temperature 0.7, seeded per row and try), save -> stats."""
    import time

    from openai import OpenAI

    from ..common import vllm_server

    rows = plan_rows(load_questions(questions), load_personas(scenarios), n_rows, seed)
    t0 = time.time()
    # 12288: LLMPreprocess's measured fit for gemma-4-31B on an 80 GB card; these messages are < 1k tokens
    with vllm_server(llm_name, max_model_len=12288) as url:
        client = OpenAI(api_key="EMPTY", base_url=url, timeout=300)

        def call(message, row, attempt):
            resp = client.chat.completions.create(
                model=llm_name,
                messages=[{"role": "user", "content": message}],
                response_format={"type": "json_object"},
                temperature=0.7,
                max_tokens=600,
                seed=seed * 1_000_003 + row["row"] * 7 + attempt,
            )
            return resp.choices[0].message.content

        written, drops, rejected = write_rows(rows, call, progress_path=progress_path)
    with open(out_prompts, "w") as f:
        for r in written:
            f.write(json.dumps(r) + "\n")
    per = {v: sum(r["variant"] == v for r in written) for v in ("rewrite", "literal")}
    stats = {
        "planned": len(rows),
        "written": len(written),
        "written_per_variant": per,
        "dropped": drops,
        "questions_per_row": {k: sum(len(r["ids"]) == k for r in written) for k in (1, 2, 3)},
        "llm": llm_name,
        "llm_s": round(time.time() - t0, 1),
    }
    with open(out_stats, "w") as f:
        json.dump(stats, f, indent=1)
    with open(out_examples, "w") as f:
        for v in ("rewrite", "literal"):
            for r in [r for r in written if r["variant"] == v][:20]:
                f.write(json.dumps(r) + "\n")
        for r in rejected[:20]:  # dropped rewrites, their last try (field ``rejected``: why)
            f.write(json.dumps(r) + "\n")
    print(f"[trivia-asker-prompts] {stats}", flush=True)
    return stats

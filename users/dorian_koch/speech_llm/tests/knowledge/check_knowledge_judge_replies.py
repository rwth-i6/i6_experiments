"""Guard: the knowledge benchmark's LLM jobs survive a malformed but parseable LLM reply (2026-12-05 review findings).

Drives the REAL ``LLMGrading.run`` and ``LLMPreprocess.run`` (their ``datasets.map`` workers included) against a fake
OpenAI-compatible server: ``common.vllm_server`` yields a dummy URL and ``openai.OpenAI`` is a stand-in that answers
each prompt from a table. Before the fixes both jobs crashed only AFTER every row had been sent to the GPU judge:

  [1] ``LLMGrading``: a verdict whose ``quality`` is a string (``"4"``) passed ``parse_judge_reply`` and crashed the job
      in ``avg_quality`` (``int + str``); a float (``4.5``) crashed it in the ``datasets.map`` merge (the shards'
      column types disagree). Now each is an invalid verdict: retried, then counted in ``judge_errors`` like any
      other (the row scores 0, as a failed request does). The other rows and the summary are as before.
  [2] the shared ``parse_judge_reply`` keeps accepting it for its other caller (the audio judge stores the verdict and
      never averages ``quality``): ``numeric_quality`` is LLMGrading's only.
  [3] ``LLMPreprocess``: a reply that is valid JSON but not an object (a list) raised ``AttributeError`` on
      ``data.get`` and crashed the job. Now that row keeps its source question / answer / aliases, as a reply that is
      not JSON at all always did; so does a reply with no content (``None``: a refusal), which raised ``TypeError``;
      the other rows take the LLM's question as before. A reply ``{"question": null}`` keeps the source question (it
      used to write ``None``).
  [3b] ``LLMPreprocess(gold_from_source=False)`` (the legacy question sets): a reply with ``"answer": null`` or
      ``"aliases": null`` kept the null (``json.loads("null")`` is None, so the graders crashed on ``join``). Now that
      field keeps the source row's value; a non-null LLM answer / aliases is kept as before.
  [3c] ...and a malformed one (2026-12-07 review): a non-string / empty ``question`` or ``answer`` (a number, a list,
      blanks) or ``aliases`` that are not a list of non-empty strings (a bare string, numbers) kept the LLM's value: a
      number crashed the ``datasets.map`` shard merge, a bare string was later read as one alias per character. Now
      each such field keeps the source value (both ``gold_from_source`` modes); every output column is a string.
  [1b] ``judge_errors`` counts only rows whose reasoning STARTS with the failure prefix: a graded row whose own
      reasoning mentions "LLM request/parse error" is not an error.

CAN FAIL: the pre-fix code crashes in [1] and [3] (the check reports the exception); ``--mutant null`` (the old
``data.get("question", ...)``) fails [3], ``--mutant mention`` (the old substring count) [1], ``--mutant nullanswer`` /
``--mutant nullaliases`` (the old ``data.get("answer", ...)`` / ``data.get("aliases", ...)``) fail [3b],
``--mutant nulltext`` / ``--mutant nulllist`` (the null-only checks of the [3b] fix) fail [3c].
CPU, setup venv, ~1 min:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/knowledge/check_knowledge_judge_replies.py
"""

import contextlib
import json
import os
import sys
import tempfile
import types
from pathlib import Path
from typing import ClassVar

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.chdir(SETUP)  # sisyphus loads ./settings.py
os.environ.setdefault("CUDA_HOME", "/usr")

import openai  # noqa: E402
from datasets import Dataset, load_from_disk  # noqa: E402
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import common  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import knowledge_benchmark as kb  # noqa: E402

sys.path.insert(0, str(Path(__file__).absolute().parent.parent))
from _guardlib import source_mutant  # noqa: E402

MUTANT = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv else ""

FAILS = []
N_ROWS = 250  # two bad rows of 250 stay under LLMGrading's 1% judge-error limit
BAD = {7: "BADQ", 9: "FLOATQ"}
MENTION = {11: "MENTIONQ"}  # graded fine; its reasoning merely contains the error phrase
MENTION_VERDICT = '{"binary": 1, "quality": 4, "reasoning": "the answer discusses LLM request/parse error handling"}'
NULL_QUESTION = '{"question": null, "answer": "llm answer", "aliases": ["llm alias"]}'
GOOD_VERDICT = '{"binary": 1, "quality": 4, "reasoning": "ok"}'
FLOAT_QUALITY = '{"binary": 1, "quality": 4.5, "reasoning": "a float score"}'
BAD_QUALITY = '{"binary": 1, "quality": "4", "reasoning": "a string score"}'
GOOD_CLEAN = '{"question": "cleaned question", "answer": "llm answer", "aliases": ["llm alias"]}'
NOT_AN_OBJECT = '["cleaned question", "llm answer"]'


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name}{'' if ok or not detail else f'  ({detail})'}", flush=True)
    if not ok:
        FAILS.append(name)


class FakeOpenAI:
    """``openai.OpenAI`` stand-in: the reply to a prompt is the first ``REPLIES`` entry whose marker is in it."""

    REPLIES: ClassVar[list] = []  # [(marker, reply)], set per check

    def __init__(self, *a, **k):
        self.models = types.SimpleNamespace(list=lambda: [])
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, *, messages, **_kw):
        text = messages[-1]["content"]
        reply = next(r for marker, r in self.REPLIES if marker in text)
        msg = types.SimpleNamespace(content=reply)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


@contextlib.contextmanager
def fake_server():
    @contextlib.contextmanager
    def vllm_server(*_a, **_k):
        yield "http://127.0.0.1:9/v1"

    saved = common.vllm_server, openai.OpenAI, kb.JUDGE_RETRY_BACKOFF_S
    common.vllm_server, openai.OpenAI, kb.JUDGE_RETRY_BACKOFF_S = vllm_server, FakeOpenAI, 0.0
    try:
        yield
    finally:
        common.vllm_server, openai.OpenAI, kb.JUDGE_RETRY_BACKOFF_S = saved


def run_in(tmp, job):
    """``job.run()`` in ``tmp`` (its progress files land there) -> the exception or None."""
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        job.run()
        return None
    except Exception as e:  # the pre-fix crash is the failure this reports
        return e
    finally:
        os.chdir(cwd)


def grading(tmp):
    rows = [
        {"index": i, "question": f"question {i}", "answer": f"answer {i}", "aliases": [f"alias {i}"],
         "transcription": f"{(BAD | MENTION)[i]} reply" if i in BAD | MENTION else f"reply {i}", "category": "unknown"}
        for i in range(N_ROWS)
    ]  # fmt: skip
    src = Path(tmp, "transcriptions.jsonl")
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    job = kb.LLMGrading(in_json=tk.Path(str(src)))
    job.out_eval = tk.Path(str(Path(tmp, "eval_results.jsonl")))
    job.out_summary = tk.Path(str(Path(tmp, "summary.json")))
    FakeOpenAI.REPLIES = [
        ("BADQ", BAD_QUALITY),
        ("FLOATQ", FLOAT_QUALITY),
        ("MENTIONQ", MENTION_VERDICT),
        ("", GOOD_VERDICT),
    ]
    err = run_in(tmp, job)
    check("[1] LLMGrading finishes on verdicts with a string / float quality (no crash)", err is None, repr(err)[:300])
    if err is not None:
        return
    ev = [json.loads(ln) for ln in Path(tmp, "eval_results.jsonl").read_text().splitlines()]
    summary = json.loads(Path(tmp, "summary.json").read_text())
    bad = [e for e in ev if e["index"] in BAD]
    check(
        "[1] ...the bad verdicts are counted judge errors (scored 0, quality 1), every other row graded as before",
        summary["judge_errors"] == len(BAD)
        and len(bad) == len(BAD)
        and all(b["binary_correct"] == 0 and b["quality_score"] == 1 and "parse error" in b["reasoning"] for b in bad)
        and all(e["binary_correct"] == 1 and e["quality_score"] == 4 for e in ev if e["index"] not in BAD)
        and len(ev) == N_ROWS,
        f"judge_errors {summary['judge_errors']}, bad row {bad}",
    )
    check(
        "[1b] a row whose reasoning only mentions the error phrase is graded, not a judge error",
        summary["judge_errors"] == len(BAD) and any(e["index"] in MENTION and e["binary_correct"] == 1 for e in ev),
        f"judge_errors {summary['judge_errors']}",
    )
    check(
        "[1] ...avg_quality is a number over every row",
        abs(summary["overall"]["avg_quality"] - (4 * (N_ROWS - len(BAD)) + len(BAD)) / N_ROWS) < 1e-9,
        summary["overall"],
    )


def shared_parse():
    got = kb.parse_judge_reply(BAD_QUALITY)
    check("[2] parse_judge_reply without numeric_quality still accepts it (the audio judge's verdicts)",
          got["quality"] == "4")  # fmt: skip
    for q in ('"4"', "null", "[4]", "4.5", "true", "1e309", "18446744073709551616"):
        try:
            kb.parse_judge_reply(f'{{"binary": 0, "quality": {q}}}', numeric_quality=True)
            check(f"[2] numeric_quality refuses quality {q}", False)
        except ValueError:
            check(f"[2] numeric_quality refuses quality {q}", True)
    for q in ("4", "1", "7"):
        check(
            f"[2] numeric_quality keeps int quality {q} (as before; range unchecked)",
            kb.parse_judge_reply(f'{{"binary": 0, "quality": {q}}}', numeric_quality=True)["quality"] == json.loads(q),
        )
    check("[2] a missing quality is fine (LLMGrading's default 1)",
          kb.parse_judge_reply('{"binary": 1}', numeric_quality=True) == {"binary": 1})  # fmt: skip


def preprocess_llm_gold(tmp):
    """[3b] ``gold_from_source=False``: a null answer / aliases in the reply keeps the source value."""
    rows = [
        {"question": f"{tag} q", "answer": f"answer {i}", "aliases": json.dumps([f"alias {i}"]), "category": "c"}
        for i, tag in enumerate(("NULLANS", "NULLALI", "GOODGOLD"))
    ]
    Dataset.from_list(rows).save_to_disk(str(Path(tmp, "in_hf")))
    job = kb.LLMPreprocess(in_hf=tk.Path(str(Path(tmp, "in_hf"))), gold_from_source=False)
    job.out_hf = tk.Path(str(Path(tmp, "out_hf")))
    FakeOpenAI.REPLIES = [
        ("NULLANS", '{"question": "cleaned question", "answer": null, "aliases": ["llm alias"]}'),
        ("NULLALI", '{"question": "cleaned question", "answer": "llm answer", "aliases": null}'),
        ("", GOOD_CLEAN),
    ]
    err = run_in(tmp, job)
    check(
        "[3b] LLMPreprocess(gold_from_source=False) finishes on a null answer / aliases", err is None, repr(err)[:300]
    )
    if err is not None:
        return
    out = list(load_from_disk(str(Path(tmp, "out_hf"))))
    got = [(o["answer"], json.loads(o["aliases"])) for o in out]
    want = [("answer 0", ["llm alias"]), ("llm answer", ["alias 1"]), ("llm answer", ["llm alias"])]
    check("[3b] ...a null field keeps the source value, a non-null one the LLM's", got == want, got)


def preprocess_malformed(tmp):
    """[3c] a malformed question / answer / aliases in the reply keeps the source value, in both gold modes."""
    replies = {
        "NUMANS": '{"question": "cleaned question", "answer": 42, "aliases": ["llm alias"]}',
        "LISTANS": '{"question": "cleaned question", "answer": ["llm answer"], "aliases": ["llm alias"]}',
        "BLANKANS": '{"question": "cleaned question", "answer": "  ", "aliases": ["llm alias"]}',
        "STRALI": '{"question": "cleaned question", "answer": "llm answer", "aliases": "llm alias"}',
        "NUMALI": '{"question": "cleaned question", "answer": "llm answer", "aliases": [1, 2]}',
        "NUMQ": '{"question": 7, "answer": "llm answer", "aliases": ["llm alias"]}',
        "LISTQ": '{"question": ["cleaned question"], "answer": "llm answer", "aliases": ["llm alias"]}',
    }
    rows = [
        {"question": f"{tag} q", "answer": f"answer {i}", "aliases": json.dumps([f"alias {i}"]), "category": "c"}
        for i, tag in enumerate([*replies, "GOODGOLD"])
    ]
    Dataset.from_list(rows).save_to_disk(str(Path(tmp, "in_hf")))
    FakeOpenAI.REPLIES = [*replies.items(), ("", GOOD_CLEAN)]
    llm_q, llm_a, llm_al = "cleaned question", "llm answer", ["llm alias"]
    for gold in (False, True):
        out_hf = Path(tmp, f"out_hf_{gold}")
        job = kb.LLMPreprocess(in_hf=tk.Path(str(Path(tmp, "in_hf"))), gold_from_source=gold)
        job.out_hf = tk.Path(str(out_hf))
        err = run_in(tmp, job)
        check(f"[3c] gold_from_source={gold}: LLMPreprocess finishes on malformed fields", err is None, repr(err)[:300])
        if err is not None:
            continue
        out = list(load_from_disk(str(out_hf)))
        typed = all(isinstance(o[k], str) for o in out for k in ("question", "answer", "aliases"))
        check(f"[3c] gold_from_source={gold}: every output column is a string", typed, out)
        if not typed:
            continue
        src = {r["question"].split()[0]: (r["question"], r["answer"], json.loads(r["aliases"])) for r in rows}
        want = {
            tag: (
                src[tag][0] if tag in ("NUMQ", "LISTQ") else llm_q,
                src[tag][1] if gold or tag in ("NUMANS", "LISTANS", "BLANKANS") else llm_a,
                src[tag][2] if gold or tag in ("STRALI", "NUMALI") else llm_al,
            )
            for tag in src
        }
        got = {tag: (o["question"], o["answer"], json.loads(o["aliases"])) for tag, o in zip(src, out)}
        check(f"[3c] gold_from_source={gold}: each malformed field keeps the source value, the rest the LLM's",
              got == want, {t: (got[t], want[t]) for t in got if got[t] != want[t]})  # fmt: skip


def preprocess(tmp):
    rows = [
        {"question": {1: "LISTREPLY q", 2: "NONEREPLY q", 4: "NULLQ q"}.get(i, f"raw question {i}"),
         "answer": f"answer {i}",
         "aliases": json.dumps([f"alias {i}", f"other {i}"]), "category": "c"}
        for i in range(5)
    ]  # fmt: skip
    Dataset.from_list(rows).save_to_disk(str(Path(tmp, "in_hf")))
    job = kb.LLMPreprocess(in_hf=tk.Path(str(Path(tmp, "in_hf"))))
    job.out_hf = tk.Path(str(Path(tmp, "out_hf")))
    FakeOpenAI.REPLIES = [("LISTREPLY", NOT_AN_OBJECT), ("NONEREPLY", None), ("NULLQ", NULL_QUESTION), ("", GOOD_CLEAN)]
    err = run_in(tmp, job)
    check(
        "[3] LLMPreprocess finishes on a reply that is JSON but not an object, one with no content, a null question",
        err is None,
        repr(err)[:300],
    )
    if err is not None:
        return
    out = list(load_from_disk(str(Path(tmp, "out_hf"))))
    want = [
        dict(r, question="cleaned question")
        if i not in (1, 2, 4)
        else dict(r, aliases=json.dumps(json.loads(r["aliases"])))
        for i, r in enumerate(rows)
    ]
    check("[3] ...those rows keep their source fields; the others take the LLM's question, source gold (as before)",
          [{k: o[k] for k in want[0]} for o in out] == want, out)  # fmt: skip


def main():
    old_null = ('_reply_text(data.get("question"), example["question"])', 'data.get("question", example["question"])')
    old_answer = ('_reply_text(data.get("answer"), example["answer"])', 'data.get("answer", example["answer"])')
    old_aliases = ('_reply_aliases(data.get("aliases"), aliases)', 'data.get("aliases", aliases)')
    old_text = (
        "return value if isinstance(value, str) and value.strip() else source",
        "return source if value is None else value",
    )
    old_list = (
        "ok = isinstance(value, list) and all(isinstance(a, str) and a.strip() for a in value)",
        "ok = value is not None",
    )
    old_count = (
        'str(er.get("reasoning", "")).startswith(JUDGE_ERROR_PREFIX)',
        '"LLM request/parse error" in str(er.get("reasoning", ""))',
    )
    with contextlib.ExitStack() as stack:
        if MUTANT == "null":
            stack.enter_context(source_mutant(kb.LLMPreprocess, "run", *old_null))
        if MUTANT == "nulltext":
            stack.enter_context(source_mutant(kb, "_reply_text", *old_text))
        if MUTANT == "nulllist":
            stack.enter_context(source_mutant(kb, "_reply_aliases", *old_list))
        if MUTANT == "nullanswer":
            stack.enter_context(source_mutant(kb.LLMPreprocess, "run", *old_answer))
        if MUTANT == "nullaliases":
            stack.enter_context(source_mutant(kb.LLMPreprocess, "run", *old_aliases))
        if MUTANT == "mention":
            stack.enter_context(source_mutant(kb.LLMGrading, "run", *old_count))
        _main()
    return 1 if FAILS else 0


def _main():
    with fake_server():
        with tempfile.TemporaryDirectory(prefix="judge_replies_") as tmp:
            grading(tmp)
        shared_parse()
        with tempfile.TemporaryDirectory(prefix="preprocess_replies_") as tmp:
            preprocess(tmp)
        with tempfile.TemporaryDirectory(prefix="preprocess_gold_") as tmp:
            preprocess_llm_gold(tmp)
        with tempfile.TemporaryDirectory(prefix="preprocess_malformed_") as tmp:
            preprocess_malformed(tmp)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")


if __name__ == "__main__":
    sys.exit(main())

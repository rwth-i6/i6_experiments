"""Guard: a stored alias that is one bare JSON string reaches the judge prompt whole, not as its characters.

Older ``LLMPreprocess`` sets store one alias as a bare JSON string (``'"Peter Cook and Dudley Moore"'``, 7 to 73 rows
per set; the n=1000 benchmark set has one). ``", ".join`` of that string gave the judge ``Also acceptable: P, e, t,
...``. Drives the REAL ``LLMGrading.run`` (its ``datasets.map`` workers included) and ``AudioJudgeAgreement.items``
against a fake judge that scores a row correct only when its prompt carries the expected ``Also acceptable:`` line:

  [1] ``LLMGrading``: a list, a JSON list string, a bare string and an over-quoted bare string (the alias itself holds
      the quotes) each reach the prompt as their alias list.
  [2] ``AudioJudgeAgreement.items``: the same four rows build the same prompt line.
  [3] the legacy knob ``LLMGrading(bare_alias_as_list=False)`` (the jobs submitted before the fix) still joins the
      characters, so its rows can be reproduced; a new job from ``llm_grading`` has the knob on, and a different hash.

CAN FAIL: ``--mutant chars`` (``stored_aliases`` without the bare-string branch, the old code) fails [1] and [2];
``--mutant nolist`` (a real list no longer passes through) fails the list row of [1] and [2].
CPU, setup venv, ~1 min:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/knowledge/check_bare_alias.py [--mutant chars]
"""

import contextlib
import hashlib
import json
import os
import sys
import tempfile
import types
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.chdir(SETUP)  # sisyphus loads ./settings.py
os.environ.setdefault("CUDA_HOME", "/usr")

import openai  # noqa: E402
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import audio_judge as aj  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import common  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import knowledge_benchmark as kb  # noqa: E402

sys.path.insert(0, str(Path(__file__).absolute().parent.parent))
from _guardlib import source_mutant  # noqa: E402

#: mutants of ``stored_aliases``: the old code (a bare string joined as characters); a list no longer passes through
MUTANTS = {
    "chars": ("if isinstance(aliases, str) and bare_as_list:", "if False:"),
    "nolist": ("aliases = value if isinstance(value, list) else json.loads(value)", "aliases = json.loads(value)"),
}
MUTANT = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv else ""
FAILS = []

#: (question, stored aliases as the dataset holds them, the prompt's aliases line)
ROWS = [
    ("q list", ["Nutmeg", "Mace"], "Nutmeg, Mace"),
    ("q json list", json.dumps(["Nutmeg", "Mace"]), "Nutmeg, Mace"),
    ("q bare", json.dumps("Peter Cook and Dudley Moore"), "Peter Cook and Dudley Moore"),
    ("q quoted", json.dumps('"""YOUR EMINENCE"""'), '"""YOUR EMINENCE"""'),
]
EXPECTED = {q: line for q, _stored, line in ROWS}


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name}{'' if ok or not detail else f'  ({detail})'}", flush=True)
    if not ok:
        FAILS.append(name)


def aliases_line(prompt: str) -> str:
    return next(ln for ln in prompt.splitlines() if ln.startswith("Also acceptable: ")).removeprefix(
        "Also acceptable: "
    )


class FakeJudge:
    """``openai.OpenAI`` stand-in: binary 1 iff the prompt's aliases line is the expected one for its question."""

    def __init__(self, *a, **k):
        self.models = types.SimpleNamespace(list=lambda: [])
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, *, messages, **_kw):
        text = messages[-1]["content"]
        question = next(ln for ln in text.splitlines() if ln.startswith("Question: ")).removeprefix("Question: ")
        reply = {"binary": int(aliases_line(text) == EXPECTED[question]), "quality": 4, "reasoning": aliases_line(text)}
        msg = types.SimpleNamespace(content=json.dumps(reply))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


@contextlib.contextmanager
def fake_server():
    @contextlib.contextmanager
    def vllm_server(*_a, **_k):
        yield "http://127.0.0.1:9/v1"

    saved = common.vllm_server, openai.OpenAI
    common.vllm_server, openai.OpenAI = vllm_server, FakeJudge
    try:
        yield
    finally:
        common.vllm_server, openai.OpenAI = saved


def grade_rows(tmp: str, rows: list[tuple], **knob) -> dict[str, str]:
    """question -> the aliases line the judge saw, from the real ``LLMGrading.run`` of a job built with ``knob``."""
    Path(tmp).mkdir(parents=True)
    lines = [{"index": i, "question": q, "answer": "a", "aliases": stored, "transcription": "t", "category": "c"}
             for i, (q, stored, _line) in enumerate(rows)]  # fmt: skip
    src = Path(tmp, "transcriptions.jsonl")
    src.write_text("".join(json.dumps(r) + "\n" for r in lines))
    job = kb.LLMGrading(in_json=tk.Path(str(src)), **knob)
    job.out_eval = tk.Path(str(Path(tmp, "eval_results.jsonl")))
    job.out_summary = tk.Path(str(Path(tmp, "summary.json")))
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        job.run()
    finally:
        os.chdir(cwd)
    ev = [json.loads(ln) for ln in Path(tmp, "eval_results.jsonl").read_text().splitlines()]
    return {rows[e["index"]][0]: e["reasoning"] for e in ev}


def grade(tmp: str, **knob) -> dict[str, str]:
    """``grade_rows`` of every row. One job per storage form: an arrow column cannot mix a list with a string, and
    the real inputs never do (the benchmark's rows hold a JSON string; a list is the other form)."""
    as_list = [r for r in ROWS if isinstance(r[1], list)]
    as_text = [r for r in ROWS if not isinstance(r[1], list)]
    return {**grade_rows(f"{tmp}/list", as_list, **knob), **grade_rows(f"{tmp}/text", as_text, **knob)}


def write_judge_inputs(tmp: str) -> None:
    """The transcription / grades files and the prepared wavs ``AudioJudgeAgreement.items`` reads."""
    Path(tmp).mkdir(exist_ok=True)
    transcriptions = [{"index": i, "question": q, "answer": "a", "aliases": stored, "transcription": "t"}
                      for i, (q, stored, _line) in enumerate(ROWS)]  # fmt: skip
    grades = [{"question": q, "binary_correct": 1} for q, *_ in ROWS]
    for name, body in (("transcription.jsonl", transcriptions), ("grades.jsonl", grades)):
        Path(tmp, name).write_text("".join(json.dumps(r) + "\n" for r in body))
    wav_dir = Path(tmp, "wav", "know", hashlib.md5(b"tag").hexdigest()[:12])
    wav_dir.mkdir(parents=True)
    for i in range(len(ROWS)):
        (wav_dir / f"q{i}.wav").touch()


def judge_items(tmp: str, judge_version: int = 3) -> dict[str, str]:
    """question -> the aliases line of ``AudioJudgeAgreement.items``' text prompt for it."""
    write_judge_inputs(tmp)
    path = lambda name: types.SimpleNamespace(get_path=lambda: str(Path(tmp, name)))  # noqa: E731
    job = object.__new__(aj.AudioJudgeAgreement)
    job.__dict__.update(
        knowledge={"tag": {"transcription": path("transcription.jsonl"), "grades": path("grades.jsonl")}},
        selfplay={},
        judge_version=judge_version,
        know_indices=lambda: list(range(len(ROWS))),
    )
    cwd = os.getcwd()
    os.chdir(tmp)  # ``items`` looks for the wavs under ./wav
    try:
        items = job.items()
    finally:
        os.chdir(cwd)
    return {it["msg"].split("Question: ")[1].splitlines()[0]: aliases_line(it["msg"]) for it in items
            if it["cond"] == "K_text"}  # fmt: skip


def attempt(what: str, fn, *args) -> dict[str, str]:
    """``fn(*args)``; a crash (a mutant may cause one) is a failed check, not a crashed guard."""
    try:
        return fn(*args)
    except Exception as e:
        print(f"  {what} raised {type(e).__name__}: {str(e)[:120]}")
        return {}


def check_new_behaviour(tmp: str) -> None:
    """[1] LLMGrading and [2] AudioJudgeAgreement.items: every storage form reaches the prompt as its alias list."""
    seen = attempt("LLMGrading.run", grade, tmp)
    for q, _stored, line in ROWS:
        check(f"[1] LLMGrading, {q}: the judge sees {line!r}", seen.get(q) == line, f"saw {seen.get(q)!r}")
    seen = attempt("items", judge_items, tmp)
    for q, _stored, line in ROWS:
        check(
            f"[2] AudioJudgeAgreement.items, {q}: the prompt carries {line!r}",
            seen.get(q) == line,
            f"saw {seen.get(q)!r}",
        )


def check_legacy_behaviour(tmp: str) -> None:
    """[3] the jobs that finished before the fix still build their old prompts; a new job gets the new ones."""
    characters = ", ".join("Peter Cook and Dudley Moore")
    for version in (1, 2):
        got = judge_items(f"{tmp}/v{version}", version)["q bare"]
        check(f"[3] AudioJudgeAgreement judge v{version} (finished jobs) keeps the characters", got == characters)
    seen = grade(f"{tmp}/legacy", bare_alias_as_list=False)
    check(
        "[3] the legacy LLMGrading knob keeps the characters of a bare alias",
        seen["q bare"] == characters,
        seen["q bare"],
    )
    check(
        "[3] ...and the list rows as before", seen["q list"] == "Nutmeg, Mace" and seen["q json list"] == "Nutmeg, Mace"
    )
    probe = tk.Path("/dev/null/_bare_alias_probe")
    check("[3] a new job from llm_grading has the knob on", kb.llm_grading(probe).bare_alias_as_list is True)
    legacy_job = kb.LLMGrading(in_json=probe, bare_alias_as_list=False)
    check("[3] ...and hashes differently from the legacy job", kb.llm_grading(probe)._sis_id() != legacy_job._sis_id())


def main() -> int:
    mutant = source_mutant(kb, "stored_aliases", *MUTANTS[MUTANT]) if MUTANT else contextlib.nullcontext()
    with mutant, fake_server(), tempfile.TemporaryDirectory() as tmp:
        check_new_behaviour(tmp)
    if MUTANT:
        print(f"{len(FAILS)} FAILED (mutant {MUTANT})" if FAILS else "NO FAILURE: the mutant was not caught")
        return 1 if FAILS else 0  # nonzero: the guard fails under the mutant
    with fake_server(), tempfile.TemporaryDirectory() as tmp:
        check_legacy_behaviour(tmp)
    print(f"{len(FAILS)} FAILED" if FAILS else "ALL PASS", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

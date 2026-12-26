"""Guard: MRQA's scorer is upstream moshi-rag's scorer, byte for byte, and its stop rule is upstream's loop.

``speech_llm/lib/mrqa_upstream.py`` is a GENERATED port of ``kyutai-labs/moshi-rag``'s ``moshi/moshi/evaluate`` (see its
docstring). A hand edit there -- a "harmless" prompt tidy-up, a stricter parser -- would silently move every MRQA
number away from the paper's protocol, and nothing downstream could tell. So this re-derives every ported segment
from the pinned upstream source and asserts it appears verbatim, then drives the behaviour that matters for the
denominator (first-line truncation, None on empty answers, -1 on unparseable verdicts, the pad-run stop rule).

The same for ``speech_llm/full_duplex/evaluations/openaudiobench/upstream.py`` (OpenAudioBench's own grading code, from
the dataset repo's ``tasks/``): regenerated and compared, its prompts and response checks compared with upstream's
classes executed as they are, and the real ``OABScore.run`` (rounds, re-asks, left-out replies, aggregation) on a
fixture whose numbers are worked out by hand. Then the real ``MRQAResponses.run`` cuts replies whose speech outlasts
their text or starts late, on three frame clocks.

Shown able to fail: ``--self-test`` flips one character of a ported prompt of each port in memory, dedents
AlpacaEval's prompt, runs ``OABScore`` with one pass instead of upstream's 5 and with a response check skipped, and
runs the text-only stop rule on the late-speech clips; each must be caught.

Run from the setup root (needs internet for the pinned clone, or pass ``--upstream DIR`` of an existing checkout):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/knowledge/check_mrqa_faithful.py
"""

import argparse
import ast
import contextlib
import csv
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import types
import urllib.request
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
SPEECH_LLM = SETUP / "recipe/i6_experiments/users/dorian_koch/speech_llm"
PORT = SPEECH_LLM / "lib/mrqa_upstream.py"
OAB_DIR = SETUP / "recipe/speech_llm/full_duplex/evaluations/openaudiobench"
OAB_SETS = ("llama_questions", "web_questions", "trivia_qa", "alpaca_eval", "reasoning_qa")


def load_port(text: str):
    spec = importlib.util.spec_from_loader("mrqa_upstream_under_test", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(text, str(PORT), "exec"), mod.__dict__)
    return mod


def upstream_checkout(commit: str, given: str | None) -> Path:
    if given:
        return Path(given)
    d = Path(tempfile.mkdtemp(prefix="mrqa_upstream_"))
    subprocess.run(["git", "clone", "-q", "https://github.com/kyutai-labs/moshi-rag", str(d)], check=True)
    subprocess.run(["git", "-C", str(d), "checkout", "-q", commit], check=True)
    return d


def segments(ev: Path):
    """(label, expected verbatim text) for every upstream piece the port must contain."""

    def tree(rel):
        s = (ev / rel).read_text()
        return s, ast.parse(s)

    out = []
    s, t = tree("utils.py")
    for node in t.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "normalize_text",
            "tokens_to_plain_text",
            "average",
            "get_keyword_step_delay",
        ):
            out.append((f"utils.{node.name}", ast.get_source_segment(s, node)))
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in (
            "SPECIAL_TOKEN_PATTERN",
            "NON_ALNUM_RE",
            "WHITESPACE_RE",
        ):
            out.append((f"utils.{node.targets[0].id}", ast.get_source_segment(s, node)))
    s, t = tree("score.py")
    out.extend(
        ("score.extract_answer_variants", ast.get_source_segment(s, node))
        for node in t.body
        if isinstance(node, ast.FunctionDef) and node.name == "extract_answer_variants"
    )
    parsers = {
        ("judge/base.py", "KeywordLLMJudge"): "parse_keyword",
        ("judge/simple_qa.py", "SimpleQALLMJudge"): "parse_simple_qa",
        ("judge/open_audio_bench.py", "LLamaQuestionsJudge"): "parse_llama_questions",
        ("judge/open_audio_bench.py", "TriviaQAJudge"): "parse_trivia_qa",
        ("judge/math_qa.py", "MathQALLMJudge"): "parse_math_qa",
    }
    prompts = {}
    for (rel, cls), fn in parsers.items():
        s, t = tree(rel)
        for node in t.body:
            if isinstance(node, ast.ClassDef) and node.name == cls:
                for b in node.body:
                    if isinstance(b, ast.Assign) and getattr(b.targets[0], "id", "") == "PROMPT_TEMPLATE":
                        prompts[cls] = ast.literal_eval(b.value)
                    if isinstance(b, ast.FunctionDef) and b.name == "_parse_response":
                        seg = textwrap.dedent("    " + ast.get_source_segment(s, b))
                        seg = f"def {fn}(" + seg[len("def _parse_response(self, ") :]
                        if fn == "parse_trivia_qa":
                            seg = seg.replace("eval_js = eval(", "eval_js = ast.literal_eval(")
                        out.append((f"{cls}._parse_response", seg))
    return out, prompts


def check(port_text: str, ev: Path, up) -> list[str]:
    errs = []
    segs, prompts = segments(ev)
    assert len(segs) == 13, [label for label, _ in segs]
    for label, seg in segs:
        if seg not in port_text:
            errs.append(f"{label}: not verbatim in mrqa_upstream.py")
    for cls, const in {
        "KeywordLLMJudge": "KEYWORD_PROMPT",
        "SimpleQALLMJudge": "SIMPLE_QA_PROMPT",
        "LLamaQuestionsJudge": "LLAMA_QUESTIONS_PROMPT",
        "TriviaQAJudge": "TRIVIA_QA_PROMPT",
        "MathQALLMJudge": "MATH_QA_PROMPT",
    }.items():
        if getattr(up, const) != prompts[cls]:
            errs.append(f"{const} != upstream {cls}.PROMPT_TEMPLATE")
    # judge routing and the judge's sampling temperature (evaluate.py / open_audio_bench.py / llm/client.py)
    ev_src = (ev / "evaluate.py").read_text()
    errs.extend(
        f"evaluate.py no longer routes {subset}"
        for subset in ("halueval", "trivia_qa", "llama_questions", "web_questions")
        if f'"{subset}": (' not in ev_src
    )
    if "self.llm.temperature = 0.0" not in (ev / "judge/open_audio_bench.py").read_text():
        errs.append("OpenAudioBench judges no longer sample at 0.0")
    client = (ev.parent / "llm/client.py").read_text()
    if 'text_response = text_response.split("\\n")[0]' not in client or "self.temperature = 1.0" not in client:
        errs.append("llm/client.py first-line truncation / default temperature changed")
    base = (ev / "judge/base.py").read_text()
    errs.extend(
        f"judge/base.py changed: {needle!r}"
        for needle in (
            "if not answer_text or not question_text:",
            "valid_answers=str(gt_answers) if gt_answers else",
            "self.max_retries = 3",
        )
        if needle not in base
    )
    job = (ev.parent / "inference_utils/inference_job.py").read_text()
    errs.extend(
        f"inference_job._check_tail_silence changed: {needle!r}"
        for needle in (
            'if piece == "<pad>":',
            "if consecutive > self.max_tail_silence:",
            'if i < self.trace.get("question_end_step", -1):',
        )
        if needle not in job
    )
    return errs


def behaviour(up) -> list[str]:
    errs = []
    if up.first_line('```json\n{"judgment": "correct"}\n```') != "```json":
        errs.append("first_line must keep only the first line")
    calls = []

    def gen(prompt, temperature, n):
        calls.append((prompt, temperature, n))
        return '{"analysis": "x", "judgment": "correct"}'

    if up.run_judge(gen, "trivia_qa", "q?", "", ["a"]) is not None or calls:
        errs.append("an empty answer must be None without a judge call")
    if (
        up.run_judge(gen, "trivia_qa", "q?", "a", ["a", "b"]) != 1
        or calls[-1][1] != 0.0
        or "['a', 'b']" not in calls[-1][0]
    ):
        errs.append("trivia_qa verdict / temperature / valid_answers repr")
    if up.run_judge(lambda p, t, n: "```json", "trivia_qa", "q?", "a", ["a"]) is not None:
        errs.append("an unparseable TriviaQA verdict must exhaust its retries -> None")
    if up.run_judge(lambda p, t, n: "no verdict here", "simple_qa", "q?", "a", ["a"]) != -1:
        errs.append("an unparseable SimpleQA verdict must be -1")
    pad = "<pad>"
    mt = ["x", pad, "▁A", pad, pad, "▁B", pad, pad, pad, "▁C"]
    if up.tail_stop_length(mt, 2, 2) != 9 or up.tail_stop_length(mt, 2, 3) is not None:
        errs.append("tail_stop_length disagrees with _check_tail_silence")
    if up.tokens_to_plain_text(["<pad>", "▁The", "<ret>", "▁Angel", "▁Falls"]) != "The Angel Falls":
        errs.append("tokens_to_plain_text")
    return errs


OAB_SOURCES = ("tasks/task.py", "utils/gpt4.py", *(f"tasks/{t}_audio.py" for t in OAB_SETS))


def oab_sources(up, given: str | None) -> Path:
    """The pinned dataset repo's grading files (``given``: a directory that has them)."""
    if given:
        return Path(given)
    d = Path(tempfile.mkdtemp(prefix="oab_upstream_"))
    for rel in OAB_SOURCES:
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{up.UPSTREAM_REPO}/resolve/{up.UPSTREAM_COMMIT}/{rel}", d / rel)
    return d


def exec_upstream(src: Path) -> dict:
    """Upstream's five task classes, executed from the pinned files as they are (imports stubbed)."""
    stubs = {
        "termcolor": {"colored": lambda text, color: text},
        "tasks": {},
        "tasks.task": {"EvalTask": object},
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    real = {}
    try:
        for name, attrs in stubs.items():
            sys.modules[name] = types.ModuleType(name)
            sys.modules[name].__dict__.update(attrs)
        for s in OAB_SETS:
            exec((src / f"tasks/{s}_audio.py").read_text(encoding="utf-8"), real)
    finally:
        for name, mod in saved.items():
            if mod is None:
                del sys.modules[name]
            else:
                sys.modules[name] = mod
    return real


#: one sample row per set, upstream's CSV columns
OAB_ROWS = {
    "llama_questions": {"Questions": "Q {x}?", "Answer": "A"},
    "web_questions": {"question": "Q {x}?", "answers": "['A', 'B']"},
    "trivia_qa": {"question": "Q {x}?", "answer_normalized_aliases": "['a', 'b']"},
    "alpaca_eval": {"instruction": "Q {x}?"},
    "reasoning_qa": {"Prompt": "Q {x}?", "参考答案": "G"},
}
#: per set: (valid correct / high reply, valid wrong / low reply, a reply that fails upstream's check)
OAB_REPLIES = {
    "llama_questions": ("so the score is [Correct]", "so the score is [Incorrect]", "no verdict"),
    "web_questions": ('{"analysis": "x", "judgment": "correct"}', '{"analysis": "x", "judgment": "incorrect"}', "no"),
    "trivia_qa": ('{"analysis": "x", "judgment": "correct"}', '{"analysis": "x", "judgment": "incorrect"}', "no"),
    "alpaca_eval": ("Rating: [[8]]", "Rating: [[2]]", "no rating"),
    "reasoning_qa": ("得分是[5]", "得分是[1]", "no score"),
}


def check_oab_port(port_text: str, src: Path) -> list[str]:
    """The port is its generator's output on the pinned files, and its classes build upstream's prompts and pass
    upstream's checks on the same data."""
    gen = types.ModuleType("gen_upstream")
    exec((OAB_DIR / "gen_upstream.py").read_text(), gen.__dict__)
    errs = (
        []
        if port_text == gen.generate(src)
        else ["evaluations/openaudiobench/upstream.py != gen_upstream.py on the pinned files"]
    )
    port = types.ModuleType("oab_port_under_test")
    exec(compile(port_text, str(OAB_DIR / "upstream.py"), "exec"), port.__dict__)
    real = exec_upstream(src)
    for s in OAB_SETS:
        ours, theirs = object.__new__(port.TASKS[s]), object.__new__(real[f"{s}_audio"])
        data = {**OAB_ROWS[s], "infer_response": "R"}
        if (
            ours.build_eval_messages(dict(data))["eval_messages"]
            != theirs.build_eval_messages(dict(data))["eval_messages"]
        ):
            errs.append(f"{s}: prompt != upstream's")
        for reply in OAB_REPLIES[s]:
            d = {**data, "eval_response": reply}
            if ours.check_eval_response_format(dict(d)) != getattr(
                theirs, "check_eval_response_format", lambda _: True
            )(d):
                errs.append(f"{s}: response check differs on {reply!r}")
    return errs


def oab_fixture(d: Path) -> tuple[dict, dict]:
    """Three questions per set, every upstream round: the text column says good / flaky / never, the ASR column
    bad / empty / good (``judge_fake`` answers by these words). -> (data_dirs, replies) of ``OABScore``."""
    from datasets import Dataset

    from speech_llm.full_duplex.evaluations.openaudiobench.score import OABReplies, eval_rounds

    def path(p):
        return types.SimpleNamespace(get=lambda p=str(p): p)

    data_dirs, replies = {}, {}
    for s in OAB_SETS:
        csv_dir = d / s / "OpenAudioBench" / "eval_datas" / s
        csv_dir.mkdir(parents=True)
        rows = [{**OAB_ROWS[s], "audio_filename": f"{s}_{q}.mp3"} for q in range(3)]
        cols = list(rows[0])
        with open(csv_dir / f"{s}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows(rows)
        data_dirs[s] = path(d / s)
        ref = d / s / "ref"
        Dataset.from_list(
            [{"index": q, "subset": s, "source_id": r["audio_filename"]} for q, r in enumerate(rows)]
        ).save_to_disk(str(ref))
        replies[s] = []
        for k in range(1, eval_rounds(s) + 1):
            texts, asr = (f"GOOD {k}", f"FLAKY {k}", f"NEVER {k}"), (f"BAD {k}", "", f"GOOD {k}")
            (d / s / f"r{k}.jsonl").write_text(
                "".join(json.dumps({"index": q, "monologue": t}) + "\n" for q, t in enumerate(texts))
            )
            (d / s / f"a{k}.jsonl").write_text(
                "".join(json.dumps({"index": q, "transcription": t}) + "\n" for q, t in enumerate(asr))
            )
            replies[s].append(OABReplies(path(ref), path(d / s / f"r{k}.jsonl"), path(d / s / f"a{k}.jsonl")))
    return data_dirs, replies


def judge_fake(calls: list):
    """A judge: GOOD -> the set's high verdict, BAD and the third ask of FLAKY -> its low one, else a reply that fails
    upstream's check."""
    seen: dict = {}

    class Client:
        def __init__(self, judge):
            pass

        def __enter__(self):
            def chat(messages, usage, attempt):
                content = messages[0]["content"]
                prompt = content if isinstance(content, str) else content[0]["text"]
                s = next(s for s in OAB_SETS if f"{s}_" in prompt or OAB_MARK[s] in prompt)
                calls.append(s)
                high, low, bad = OAB_REPLIES[s]
                if "GOOD" in prompt:
                    return high
                if "BAD" in prompt:
                    return low
                if "FLAKY" in prompt:
                    seen[prompt] = seen.get(prompt, 0) + 1
                    return low if seen[prompt] >= 3 else bad
                return bad

            return chat

        def __exit__(self, *exc):
            return False

    return Client


#: a phrase only that set's prompt holds
OAB_MARK = {
    "llama_questions": "Proper nouns can be in either English or Chinese",
    "web_questions": "WEBQ",
    "trivia_qa": "TRIVIA",
    "alpaca_eval": "impartial judge",
    "reasoning_qa": "大学数学老师",
}

#: (headline of the text column, of the asr column, ``n_check_failed`` of text, LLM calls, strict headline of text, of
#: asr) per set, by hand: text good / flaky (low after 2 failed checks) / never (5 failed checks, left out); asr bad /
#: empty (left out) / good. Strict: every item, the left-out ones at the scale's worst.
OAB_EXPECTED = {
    "llama_questions": (50.0, 50.0, 5, 5 * (1 + 3 + 5 + 2), 33.33, 33.33),
    "web_questions": (5.0, 5.0, 1, 1 + 3 + 5 + 2, 3.33, 3.33),
    "trivia_qa": (5.0, 5.0, 1, 1 + 3 + 5 + 2, 3.33, 3.33),
    # AlpacaEval: mean of 8 and 2; strict (8 + 2 + 1) / 3
    "alpaca_eval": (5.0, 5.0, 3, 3 * (1 + 3 + 5 + 2), 3.67, 3.67),
    # ReasoningQA's check accepts anything: flaky / never are parsed at once as -1 and stay in (1 of 3 >= 4)
    "reasoning_qa": (33.33, 50.0, 0, 5 * (1 + 1 + 1 + 2), 33.33, 33.33),
}


def check_oab_score(mutant: str = "") -> list[str]:
    """The real ``OABScore.run`` on :func:`oab_fixture` with :func:`judge_fake`: upstream's rounds, retries, filters
    and aggregation give :data:`OAB_EXPECTED`; an API judge refuses to start without ``OPENAI_API_KEY``."""
    from unittest import mock

    from speech_llm.full_duplex.evaluations.openaudiobench import score, upstream

    errs = []
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        data_dirs, replies = oab_fixture(d)
        # make each set's prompt findable by the fake (web and trivia share a template)
        for s in ("web_questions", "trivia_qa"):
            for r in replies[s]:
                rows = [json.loads(line) for line in Path(r.responses.get()).read_text().splitlines()]
                rows = [
                    {**row, "monologue": f"{row['monologue']} {OAB_MARK[s]}" if row["monologue"] else ""}
                    for row in rows
                ]
                Path(r.responses.get()).write_text("".join(json.dumps(row) + "\n" for row in rows))
                arows = [json.loads(line) for line in Path(r.asr.get()).read_text().splitlines()]
                arows = [
                    {**row, "transcription": f"{row['transcription']} {OAB_MARK[s]}" if row["transcription"] else ""}
                    for row in arows
                ]
                Path(r.asr.get()).write_text("".join(json.dumps(row) + "\n" for row in arows))
        job = object.__new__(score.OABScore)  # Job.__new__ needs a graph; run() reads only these
        job.data_dirs, job.replies, job.concurrency = data_dirs, replies, 4
        job.out_eval = types.SimpleNamespace(get=lambda: str(d / "eval.jsonl"))
        job.out_summary = types.SimpleNamespace(get=lambda: str(d / "summary.json"))

        job.judge = "gpt-4o-2024-08-06"
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            try:
                job.run()
                errs.append("an API judge ran without OPENAI_API_KEY")
            except RuntimeError:
                pass

        calls: list = []
        job.judge = "google/gemma-3-27b-it"
        patches = [mock.patch.object(score, "judge_client", judge_fake(calls))]
        if mutant == "no_retry":
            patches.append(mock.patch.object(score, "EVAL_PASSES", 1))
        if mutant == "keep_failed":  # upstream's check skipped: a failed reply would reach the aggregation
            patches.append(
                mock.patch.object(upstream.llama_questions_audio, "check_eval_response_format", lambda self, d: True)
            )
        cwd = os.getcwd()
        os.chdir(d)
        try:
            with contextlib.ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                job.run()
        except Exception as e:  # noqa: BLE001 -- a mutant may crash upstream's aggregation
            return [f"OABScore.run raised {e!r}"]
        finally:
            os.chdir(cwd)
        summary = json.loads((d / "summary.json").read_text())
    for s, (text, asr, failed, n_calls, text_strict, asr_strict) in OAB_EXPECTED.items():
        t, a = summary[s]["text"], summary[s]["asr"]
        got = (t["headline"], a["headline"], t["n_check_failed"], t["headline_strict"], a["headline_strict"])
        if got != (text, asr, failed, text_strict, asr_strict):
            errs.append(
                f"{s}: (text, asr, n_check_failed, strict) = {got}, "
                f"by hand {(text, asr, failed, text_strict, asr_strict)}"
            )
        if calls.count(s) != n_calls:
            errs.append(f"{s}: {calls.count(s)} judge calls, upstream's loop makes {n_calls}")
    t = summary["trivia_qa"]["text"]
    if (t["table_scale_gemma3_27b"], t["comparable_to_paper"]) != (50.0, False):
        errs.append(f"trivia_qa table_scale_gemma3_27b / comparable_to_paper: {t}")
    return errs


def cut_reply(rate: float, stop_rule: str, *, text_s: float, speech: tuple, question_s: float = 2.0) -> dict:
    """The row ``MRQAResponses.run`` writes for one synthetic 20-s reply.

    :param text_s: text pieces on every frame from the speech's start for this long
    :param speech: (start, end) of the reply's speech in seconds
    """
    import numpy as np
    from datasets import Dataset

    from i6_experiments.users.dorian_koch.speech_llm.lib.clip_store import write_clips
    from i6_experiments.users.dorian_koch.speech_llm.moshirag_qa_bench import MRQAResponses

    sr, start, end = 24000, *speech
    audio = np.zeros(20 * sr, dtype=np.float32)
    audio[round(start * sr) : round(end * sr)] = 0.3
    pieces = ["▁a" if start <= i / rate < start + text_s else "<pad>" for i in range(round(20 * rate))]
    ref = {"index": 0, "subset": "alpaca_eval", "question": "q", "answer_json": '""', "sampling_rate": sr}
    with tempfile.TemporaryDirectory() as d:
        write_clips(f"{d}/in", [(0, audio, sr)], traces={0: json.dumps({"model_text": pieces, "frame_rate": rate})})
        Dataset.from_list([{**ref, "question_samples": round(question_s * sr)}]).save_to_disk(f"{d}/ref")
        job = object.__new__(MRQAResponses)  # Job.__new__ needs a graph; run() reads only these
        job.lead_in_s, job.max_tail_silence, job.stop_rule = 0.0, 25, stop_rule
        paths = {"inference_dir": "in", "reference": "ref", "out_responses": "r.jsonl", "out_clips": "out"}
        for attr, name in paths.items():
            setattr(job, attr, types.SimpleNamespace(get=lambda p=f"{d}/{name}": p))
        job.run()
        return json.loads(Path(f"{d}/r.jsonl").read_text())


def check_stop(stop_rule: str = "text_audio") -> list[str]:
    """No speech is cut from a reply that outlasts its text or starts > 2 s after the question; the cut still comes
    ~2 s after the speech. Frame clocks: Haru 7.5, BayLing 6.25, Lychee / MiniCPM-o 25 Hz."""
    errs = []
    for rate in (7.5, 6.25, 25.0):
        for name, speech in {"text runs ahead": (3.0, 11.0), "late start": (4.6, 9.0)}.items():
            row = cut_reply(rate, stop_rule, text_s=1.5, speech=speech)
            stop_s = 20.0 if row["stop_len"] is None else row["stop_len"] / rate
            if row["cut_speech_s"] > 0 or not speech[1] + 1.8 <= stop_s <= speech[1] + 2.5:
                errs.append(f"{stop_rule} @ {rate} Hz, {name}: cut {row['cut_speech_s']} s of speech, stop {stop_s} s")
    return errs


def check_text_rule() -> list[str]:
    """The Moshi-family path (12.5 Hz, ``text``) is still upstream's: the first 26 pads after the question's end."""
    row = cut_reply(12.5, "text", text_s=4.0, speech=(3.0, 7.0))
    last_text = max(i for i in range(250) if 3.0 <= i / 12.5 < 7.0)
    return [] if row["stop_len"] == last_text + 27 else [f"text rule stops at {row['stop_len']}, not {last_text + 27}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default=None, help="existing moshi-rag checkout at the pinned commit")
    ap.add_argument("--oab", default=None, help="directory with OpenAudioBench's pinned tasks/ and utils/gpt4.py")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("CUDA_HOME", "/usr")
    sys.path[:0] = [str(SETUP / "recipe"), str(SETUP / "recipe/sisyphus"), str(SETUP / "recipe")]
    text = PORT.read_text()
    up = load_port(text)
    ev = upstream_checkout(up.UPSTREAM_COMMIT, args.upstream) / "moshi/moshi/evaluate"
    errs = check(text, ev, up) + behaviour(up)
    oab_text = (OAB_DIR / "upstream.py").read_text(encoding="utf-8")
    oab_up = types.ModuleType("oab_upstream")
    exec(oab_text, oab_up.__dict__)
    src = oab_sources(oab_up, args.oab)
    errs += check_oab_port(oab_text, src) + check_oab_score() + check_stop() + check_text_rule()
    if args.self_test:
        bad = text.replace("You are a professional QA", "You are a professionnal QA", 1)
        assert bad != text
        caught = check(bad, ev, load_port(bad))
        assert caught, "self-test: a mutated prompt was NOT caught"
        print(f"self-test ok: mutated prompt caught ({caught[0]})")
        for old, new in {"impartial judge": "impartial jugde", "\n        [Question]": "\n    [Question]"}.items():
            bad = oab_text.replace(old, new, 1)
            assert bad != oab_text
            caught = [e for e in check_oab_port(bad, src) if "prompt" in e]
            assert caught, f"self-test: {new!r} was NOT caught"
            print(f"self-test ok: {new!r} caught ({caught[0]})")
        for mutant in ("no_retry", "keep_failed"):
            caught = check_oab_score(mutant)
            assert caught, f"self-test: OABScore mutant {mutant} was NOT caught"
            print(f"self-test ok: OABScore {mutant} caught ({caught[0]})")
        caught = check_stop("text")
        assert len(caught) == 6, f"self-test: the text-only rule should fail all 6 clips: {caught}"
        print(f"self-test ok: text-only stop rule caught ({caught[0]})")
    for e in errs:
        print("FAIL:", e)
    if errs:
        sys.exit(1)
    print(
        f"ok: mrqa_upstream.py matches {up.UPSTREAM_REPO}@{up.UPSTREAM_COMMIT[:10]} (13 segments, 5 prompts) + "
        "behaviour; evaluations/openaudiobench/upstream.py matches "
        f"{oab_up.UPSTREAM_REPO}@{oab_up.UPSTREAM_COMMIT[:10]}, "
        "OABScore; stop rules"
    )


if __name__ == "__main__":
    main()

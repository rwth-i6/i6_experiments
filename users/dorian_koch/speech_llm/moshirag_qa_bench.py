"""MRQA: the MoshiRAG paper's factual-QA benchmark (arXiv 2604.12928, §5.1), run faithfully on our models.

Sets (exactly the paper's): OpenAudioBench's spoken Llama Questions (300), Web Questions (1000) and TriviaQA (1000)
(``baichuan-inc/OpenAudioBench``), and Kyutai's ``HaluEvalAudio_1000`` (1000; ships the gold ``knowledge`` document).
Scoring: the rules of ``kyutai-labs/moshi-rag``'s own evaluator, ported verbatim in :mod:`.mrqa_upstream` -- per-set
judge prompts, ``valid_answers=str(list)``, only the FIRST LINE of the judge reply is parsed, and empty replies or
unparseable verdicts drop OUT of the denominator. The judge model is ours and configurable (upstream: GPT-4o for the
three OpenAudioBench sets, Gemma 3 27B for HaluEval; the paper's appendix Tables 6-9 use Gemma 3 27B throughout).

Protocol, matching upstream ``run_inference.py`` / ``InferenceJob``:

* the user speaks first, from frame 0 (``lead_in_s=0``);
* the reply ends after MORE than ``max_tail_silence`` consecutive ``<pad>`` text frames once the question has been
  fed. Upstream stops generating there; we capture ``capture_s`` and cut at the same frame, which is the same
  transcript because the input after the question is silence either way (:func:`.mrqa_upstream.tail_stop_length`).
  The paper does not state its N; ours is a knob (default 25 frames = 2 s), applied at scoring time, so changing it
  re-runs no inference.

Columns. ``monologue`` grades the inner-monologue text cut at the stop frame -- upstream's protocol for Moshi-family
models (its ``model_text``); ``asr`` grades Whisper's transcript of the reply audio cut at the same frame (the column
every backend has); ``reference`` grades MoshiRAG's retrieved reference (upstream's "ref." column). Never rank one
column against another. Each reports ``acc_upstream`` (upstream's denominator: judged rows only) and ``acc_strict``
(all rows; empty and unjudgeable count as wrong), with ``n_empty`` and ``n_judge_fail``.

OpenAudioBench as its own harness grades it (all five sets, its rounds, prompts and aggregation) is
:func:`openaudiobench_py`: the replies come from here, the grading is
``speech_llm.full_duplex.evaluations.openaudiobench``.

Stop rule per backend (:data:`DRIVERS`): the ``<pad>`` rule above reads the text stream only, which is right where
text and audio share a frame clock and a word is spoken as it is written (Moshi family). A model that writes its text
faster than it speaks it would lose speech, so there a frame counts as silent only if its audio is silent too, and the
count starts with the reply (:func:`reply_stop_length`).

Two reconstructions, documented rather than hidden: the per-set gold-answer field (upstream's sidecar builder is not
released -- see :data:`ANSWER_FIELDS`) and the stop rule's N.

Jobs: :class:`MRQADownload` -> :class:`MRQAData` -> (``SpeechInference`` via ``sharded_knowledge_inference``) ->
:class:`MRQAResponses` -> ``WhisperTranscription`` -> :class:`MRQAScore`; :func:`mrqa_benchmark_py` wires one model.
"""

from __future__ import annotations

from typing import ClassVar, NamedTuple
import dataclasses
import json
import os
import re
import time

from sisyphus import Job, Task, tk
from i6_experiments.users.dorian_koch.misc.fused_jobs import exclude_from_fusion
from .lib.fused_evals import fusable_eval as _fusable_eval

from speech_llm.full_duplex.common.scoring.text_scoring import count_words, wilson_bounds

from .common import full_name, vllm_gpu_mem_gb

OAB_REPO = "baichuan-inc/OpenAudioBench"
OAB_REVISION = "98f8fa0d5fa7e530ec8e6f097b55f10b003d111b"
HALU_REPO = "kyutai/HaluEvalAudio_1000"
HALU_REVISION = "82a88135fbda632d5739ffeacfc794365f10e6bf"

#: Benchmark order = clip-index order in the combined container.
SUBSETS = ("llama_questions", "web_questions", "trivia_qa", "halueval")
OAB_SUBSETS = SUBSETS[:3]
#: OpenAudioBench's two sets with a score instead of a verdict; after :data:`SUBSETS` in the clip order.
OAB_SCORED = ("alpaca_eval", "reasoning_qa")
OAB_ALL = OAB_SUBSETS + OAB_SCORED
FULL_COUNTS = {
    "llama_questions": 300,
    "web_questions": 1000,
    "trivia_qa": 1000,
    "halueval": 1000,
    "alpaca_eval": 199,
    "reasoning_qa": 202,
}

#: Gold-answer field per set, in the form upstream's ``extract_answer_variants`` reads (str, or a dict with
#: ``normalized_aliases``/``normalized_value``). OUR RECONSTRUCTION: moshi-rag's evaluator reads ``answer`` from a
#: per-clip sidecar whose builder is not released. These are the columns OpenAudioBench's own scorers judge against
#: (``tasks/*_audio.py``); TriviaQA's comma-joined alias string is split into the alias list it was joined from.
ANSWER_FIELDS = {
    "llama_questions": "Answer",
    "web_questions": "answers",
    "trivia_qa": ("answer_normalized_value", "answer_normalized_aliases"),
    "halueval": "answer",
    "alpaca_eval": None,  # open-ended: upstream's judge sees no reference
    "reasoning_qa": "参考答案",
}
QUESTION_FIELDS = {
    "llama_questions": "Questions",
    "web_questions": "question",
    "trivia_qa": "question",
    "halueval": "text",
    "alpaca_eval": "instruction",
    "reasoning_qa": "Prompt",
}

#: Mimi: 24 kHz, 1920 samples per 12.5 Hz frame.
MIMI_SR = 24000
MIMI_FRAME_RATE = 12.5

DEFAULT_JUDGE = "google/gemma-3-27b-it"
#: Path-safe short names of the judges we serve. A judge not listed here is refused, so an output path can
#: never be ambiguous about which model graded it.
JUDGE_SHORT = {
    "google/gemma-3-27b-it": "gemma3_27b",
    "openai/gpt-oss-120b": "gpt_oss_120b",
    "google/gemma-4-31B-it": "gemma4_31b",
    "gpt-4o-2024-08-06": "gpt4o_2024_08_06",
}
#: OpenAudioBench's own judge, over the OpenAI API (``openaudiobench.score``; never MRQAScore's local vLLM)
OPENAI_JUDGE = "gpt-4o-2024-08-06"
#: ``SpeechInference.code_version`` of OpenAudioBench inference: today's decode path (eval_perf "fast" default since
#: 2026-12-21), so no round reuses an older engine's job (as ``track_model_table.VB_CURRENT_ENGINE``)
OAB_CODE_VERSION = 4
#: Base of the per-request judge seed (attempt k uses base + k): reproducible, and a retry still re-samples, as an
#: unseeded upstream retry would.
JUDGE_SEED = 1234

DEFAULT_MAX_TAIL_SILENCE = 25
DEFAULT_CAPTURE_S = 20.0
#: Open-ended answers run longer than the factual window; 45 s holds the longest turn a backend can give (Lychee-FD:
#: 1000 speech tokens = 40 s, from ~2.5 s after the question).
SCORED_CAPTURE_S = 45.0


class Driver(NamedTuple):
    """What MRQA needs to know about an offline driver that writes the text trace."""

    #: how the end of a reply is found (module docstring)
    stop_rule: str
    #: takes ``--max_truncated_frac`` (knowledge mode's truncation ceiling)
    ceiling: bool


#: Every driver MRQA runs. On 25 clips each, the text rule would cut off ongoing speech on 16 (Lychee-FD: its text ends
#: ~15 s before its speech), 18 (BayLing) and 5 (Haru); on none for MiniCPM-o, whose text leads by ~1 s, but it shares
#: the late starts.
DRIVERS = {
    "speech_llm.full_duplex.internal_models.moshi.offline_inference": Driver("text", ceiling=True),
    "speech_llm.full_duplex.internal_models.personaplex.offline_inference": Driver("text", ceiling=False),
    "speech_llm.full_duplex.external_models.moshirag.offline_inference": Driver("text", ceiling=False),
    "speech_llm.full_duplex.internal_models.haru.offline_inference": Driver("text_audio", ceiling=True),
    "speech_llm.full_duplex.external_models.bayling.offline_inference": Driver("text_audio", ceiling=True),
    "speech_llm.full_duplex.external_models.lychee.offline_inference": Driver("text_audio", ceiling=True),
    "speech_llm.full_duplex.external_models.minicpm_o.offline_inference": Driver("text_audio", ceiling=True),
}
#: Frame peak above this is speech (``moshi_family.duplex.reply.SPEECH_THRESHOLD``).
SPEECH_PEAK = 0.02
#: A cut that removes at least this much speech is counted (summary ``cut_speech_rate``).
CUT_SPEECH_S = 0.5

SOURCES = ("monologue", "asr", "reference")

#: Upstream's explicit verdict for the SimpleQA / LlamaQ prompts; anything else falls back to a substring test.
_EXPLICIT_VERDICT = r"[Tt]he score is \[(Correct|Incorrect)\]"


def unwrap_fence(content: str | None) -> str | None:
    """Drop a surrounding Markdown code fence (```` ```json ... ``` ````) from a judge reply.

    OUR ONE DEVIATION from upstream's client, and only for fenced replies: upstream parses the first line of the
    reply, and Gemma 3 27B fences every OpenAudioBench JSON verdict, so its first line is ```` ```json ```` and all
    TriviaQA / Web Questions verdicts became unparseable -> dropped (smoke 2026-10-01: 40/40). The JSON inside the
    fence is one line, so after unwrapping, upstream's first-line rule and parser apply unchanged.
    """
    if not content:
        return content
    s = content.strip()
    if s.startswith("```"):
        lines = s.split("\n")[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines)
    return content


class MRQADownload(Job):
    """Snapshot the two HF dataset repos at pinned revisions (login-node mini_task: needs internet).

    :param oab_subsets: only these OpenAudioBench sets, without HaluEvalAudio (None = the four MRQA sets)
    """

    __sis_hash_exclude__: ClassVar[dict] = {"oab_subsets": None}

    def __init__(
        self,
        *,
        oab_revision: str = OAB_REVISION,
        halu_revision: str = HALU_REVISION,
        oab_subsets: tuple | None = None,
    ):
        assert oab_subsets is None or set(oab_subsets) <= set(OAB_ALL), oab_subsets
        self.oab_subsets = oab_subsets
        self.oab_revision = oab_revision
        self.halu_revision = halu_revision
        self.out_dir = self.output_path("data", directory=True)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        from huggingface_hub import snapshot_download

        out = self.out_dir.get()
        only = getattr(self, "oab_subsets", None)  # a job pickled before the field existed
        subsets = only or OAB_SUBSETS
        snapshot_download(
            repo_id=OAB_REPO,
            repo_type="dataset",
            revision=self.oab_revision,
            local_dir=os.path.join(out, "OpenAudioBench"),
            allow_patterns=[f"eval_datas/{s}/*" for s in subsets] + [f"eval_datas/{s}/audios/*" for s in subsets],
        )
        if only:
            return
        snapshot_download(
            repo_id=HALU_REPO,
            repo_type="dataset",
            revision=self.halu_revision,
            local_dir=os.path.join(out, "HaluEvalAudio_1000"),
        )


def _answer_field(subset: str, row: dict):
    f = ANSWER_FIELDS[subset]
    if f is None:
        return ""
    if isinstance(f, tuple):
        value, aliases = row[f[0]], row[f[1]]
        return {"normalized_value": value, "normalized_aliases": [a for a in aliases.split(", ") if a]}
    return row[f]


class MRQAData(Job):
    """The four sets as ONE question-clip container (index order = :data:`SUBSETS`) + an index-aligned reference.

    ``out_clips``: arrow clip store (``clip_store``), audio at its native rate (drivers resample to 24 kHz).
    ``out_reference``: HF dataset with ``index, subset, question, answer, aliases, category`` (what
    ``WhisperTranscription`` reads; ``category`` = set) plus ``answer_json`` (upstream's gold field),
    ``gt_reference_text`` (HaluEval ``knowledge``), ``source_id``, ``question_samples``, ``sampling_rate``.
    ``n_per_subset``: the first N rows of each set (a smoke run); None = the full sets.
    ``subsets``: only these sets (None = the four of :data:`SUBSETS`); :data:`OAB_SCORED` rows follow them.
    """

    __sis_hash_exclude__: ClassVar[dict] = {"subsets": None}

    def __init__(self, *, data_dir: tk.Path, n_per_subset: int | None = None, subsets: tuple | None = None):
        self.data_dir = data_dir
        self.n_per_subset = n_per_subset
        self.subsets = None if subsets is None else tuple(subsets)
        assert self.subsets is None or set(self.subsets) <= {*SUBSETS, *OAB_SCORED}, self.subsets
        self.out_clips = self.output_path("clips", directory=True)
        self.out_reference = self.output_path("reference", directory=True)
        self.rqmt = {"cpu": 2, "mem": 8, "time": 1}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def _rows(self):
        """Yield ``(subset, row, audio, sr, source_id, knowledge)`` per question, in container order: OpenAudioBench's
        sets (:data:`OAB_ALL`), then HaluEvalAudio."""
        import csv
        import io

        import pyarrow.parquet as pq
        import soundfile as sf

        root = self.data_dir.get()
        wanted = self.subsets or SUBSETS
        for subset in OAB_ALL:
            if subset not in wanted:
                continue
            base = os.path.join(root, "OpenAudioBench", "eval_datas", subset)
            with open(os.path.join(base, f"{subset}.csv"), newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if self.n_per_subset is not None:
                rows = rows[: self.n_per_subset]
            for row in rows:
                audio, sr = sf.read(os.path.join(base, "audios", row["audio_filename"]), dtype="float32")
                yield subset, row, audio, sr, row["audio_filename"], ""
        if "halueval" not in wanted:
            return
        files = sorted(
            os.path.join(dp, n)
            for dp, _, ns in os.walk(os.path.join(root, "HaluEvalAudio_1000", "data"))
            for n in ns
            if n.endswith(".parquet")
        )
        assert files, f"no HaluEvalAudio parquet under {root}"
        k = 0
        for path in files:
            for row in pq.read_table(path).to_pylist():
                if self.n_per_subset is not None and k >= self.n_per_subset:
                    return
                audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                yield "halueval", row, audio, sr, f"halueval_{k}", row.get("knowledge") or ""
                k += 1

    def run(self):
        import numpy as np
        from datasets import Dataset

        from .lib.clip_store import write_clips
        from .lib.mrqa_upstream import extract_answer_variants

        ref = []

        def clips():
            for i, (subset, row, audio, sr, source_id, knowledge) in enumerate(self._rows()):
                audio = np.asarray(audio, dtype=np.float32)
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                answer = _answer_field(subset, row)
                variants = extract_answer_variants(answer)
                # the first variant, as before AlpacaEval (no reference: none)
                gold = variants[0] if variants else ""
                assert variants or ANSWER_FIELDS[subset] is None, (subset, source_id, answer)
                ref.append(
                    {
                        "index": i,
                        "subset": subset,
                        "category": subset,
                        "question": row[QUESTION_FIELDS[subset]],
                        "answer": gold if isinstance(answer, str) else answer["normalized_value"],
                        "aliases": variants,
                        "answer_json": json.dumps(answer),
                        "gt_reference_text": knowledge,
                        "source_id": source_id,
                        "question_samples": int(audio.shape[0]),
                        "sampling_rate": int(sr),
                    }
                )
                yield i, audio, int(sr)

        write_clips(self.out_clips.get(), clips())
        counts = {s: sum(r["subset"] == s for r in ref) for s in FULL_COUNTS}
        print(f"[mrqa] {len(ref)} questions: {counts}", flush=True)
        if self.n_per_subset is None:
            wanted = self.subsets or SUBSETS
            assert counts == {s: (n if s in wanted else 0) for s, n in FULL_COUNTS.items()}, counts
        Dataset.from_list(ref).save_to_disk(self.out_reference.get())


def question_end_step(
    question_samples: int, sampling_rate: int, lead_in_s: float, frame_rate: float = MIMI_FRAME_RATE
) -> int:
    """Index of the last model step that hears the question (upstream: the last ``feed_step`` of the input)."""
    n24 = round(question_samples * MIMI_SR / sampling_rate)
    return (round(lead_in_s * MIMI_SR) + n24) // round(MIMI_SR / frame_rate) - 1


def voiced_frames(audio, sr: int, frame_rate: float, n_steps: int):
    """Per model step, whether the reply audio of that frame is speech (peak > :data:`SPEECH_PEAK`)."""
    import numpy as np

    fs = round(sr / frame_rate)
    padded = np.zeros(n_steps * fs, dtype=np.float32)
    n = min(len(audio), len(padded))
    padded[:n] = audio[:n]
    return np.abs(padded).reshape(n_steps, fs).max(axis=1) > SPEECH_PEAK


def reply_stop_length(model_text: list[str], voiced, question_end: int, max_tail_steps: int) -> int | None:
    """The ``text_audio`` stop rule: upstream's :func:`.mrqa_upstream.tail_stop_length` on frames that count as
    ``<pad>`` only when they carry neither text nor speech.

    The count starts at the reply's first text or speech after the question, not at the question's end:
    these models answer a fixed chunk and decoder delay later (up to 1.7 s of the 2 s),
    so counting from the question would drop replies that were on their way.

    :return: steps kept, or None (the capture ended first, or no reply came after the question)
    """
    from .lib.mrqa_upstream import tail_stop_length

    merged = ["<pad>" if piece == "<pad>" and not v else "<reply>" for piece, v in zip(model_text, voiced)]
    start = next((i for i in range(max(question_end, 0), len(merged)) if merged[i] != "<pad>"), None)
    return None if start is None else tail_stop_length(merged, start, max_tail_steps)


class MRQAResponses(Job):
    """Apply upstream's stop rule to each reply; emit the graded texts and the cut reply audio.

    ``out_responses`` (jsonl, one row per clip, index order): the kept ``model_text`` pieces and their plain text
    (``monologue``), the RAG ``reference_text`` and retrieval steps when the engine recorded them,
    ``question_end_step``, ``stop_len`` (None = the capture ended before the stop rule fired), ``n_steps``,
    ``frame_rate`` (steps per second), ``stop_rule``, ``cut_speech_s`` (seconds of speech frames after the cut).
    ``out_clips``: the reply audio cut at the same frame -- what Whisper transcribes for the ``asr`` column.
    A clip without a trace (an engine run without ``--text_trace``) is an error, not an empty answer.

    :param max_tail_silence: in 12.5 Hz frames; a model on another clock gets the same duration
    :param stop_rule: ``text`` (upstream's) or ``text_audio`` (:func:`reply_stop_length`); see :data:`DRIVERS`
    """

    __sis_hash_exclude__: ClassVar[dict] = {"stop_rule": "text"}

    def __init__(
        self,
        *,
        inference_dir: tk.Path,
        reference: tk.Path,
        lead_in_s: float = 0.0,
        max_tail_silence: int = DEFAULT_MAX_TAIL_SILENCE,
        stop_rule: str = "text",
    ):
        assert stop_rule in ("text", "text_audio"), stop_rule
        self.stop_rule = stop_rule
        self.inference_dir = inference_dir
        self.reference = reference
        self.lead_in_s = lead_in_s
        self.max_tail_silence = max_tail_silence
        self.out_responses = self.output_path("responses.jsonl")
        self.out_clips = self.output_path("clips", directory=True)
        self.rqmt = {"cpu": 2, "mem": 12, "time": 1}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        import numpy as np
        from datasets import load_from_disk

        from .lib.clip_store import open_clips, write_clips
        from .lib.mrqa_upstream import tail_stop_length, tokens_to_plain_text

        stop_rule = getattr(self, "stop_rule", "text")  # a job pickled before the field existed
        ref = load_from_disk(self.reference.get())
        clips = open_clips(self.inference_dir.get())
        have = set(clips)  # iterating keys reads no audio
        missing = [r["index"] for r in ref if r["index"] not in have]
        assert not missing, f"{len(missing)} clips have no reply (first: {missing[:5]})"
        rows = []

        def cut():
            for r in ref:
                i = r["index"]
                raw = clips.sidecar(i, "trace")
                assert raw, f"clip {i} has no text trace -- was the engine run with --text_trace?"
                trace = json.loads(raw)
                model_text = trace["model_text"]
                rate = trace.get("frame_rate", MIMI_FRAME_RATE)
                q_end = question_end_step(r["question_samples"], r["sampling_rate"], self.lead_in_s, rate)
                max_tail = round(self.max_tail_silence * rate / MIMI_FRAME_RATE)
                audio, sr = clips[i]
                audio = np.asarray(audio, dtype=np.float32)
                voiced = voiced_frames(audio, sr, rate, len(model_text))

                if stop_rule == "text":
                    stop_len = tail_stop_length(model_text, q_end, max_tail)
                else:
                    stop_len = reply_stop_length(model_text, voiced, q_end, max_tail)
                kept = model_text if stop_len is None else model_text[:stop_len]
                if stop_len is not None:
                    audio = audio[: round(stop_len * sr / rate)]
                rows.append(
                    {
                        "index": i,
                        "subset": r["subset"],
                        "question": r["question"],
                        "answer_json": r["answer_json"],
                        "model_text": kept,
                        "monologue": tokens_to_plain_text(kept),
                        "reference_text": trace.get("reference_text") or "",
                        "rag_trigger_step": trace.get("rag_trigger_step", -1),
                        "retrieval_step": trace.get("retrieval_step", -1),
                        "retrieval_latency_s": trace.get("retrieval_latency_s", -1.0),
                        "question_end_step": q_end,
                        "stop_len": stop_len,
                        "n_steps": len(model_text),
                        "frame_rate": rate,
                        "stop_rule": stop_rule,
                        "cut_speech_s": 0.0 if stop_len is None else round(float(voiced[stop_len:].sum()) / rate, 2),
                    }
                )
                yield i, audio, int(sr)

        write_clips(self.out_clips.get(), cut())
        with open(self.out_responses.get(), "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        capped = sum(r["stop_len"] is None for r in rows)
        print(
            f"[mrqa] {len(rows)} replies; {stop_rule} stop rule (> {self.max_tail_silence} pad frames) "
            f"never fired on {capped} "
            f"({capped / max(1, len(rows)):.1%}) -- those are cut by the capture window instead",
            flush=True,
        )


def _wilson(k: int, n: int, z: float = 1.96):
    """``text_scoring.wilson_bounds`` rounded to 4 decimals as a list; None at n == 0 (this summary's convention)."""
    if n == 0:
        return None
    lo, hi = wilson_bounds(k, n, z)
    return [round(lo, 4), round(hi, 4)]


def summarize(rows: list[dict], sources=SOURCES) -> dict:
    """Per set x column: upstream's accuracy (judged rows only) next to the strict one, with the counts that
    separate them; plus keyword delay, RAG and stop-rule statistics. ``mean`` = the macro average over sets."""
    out: dict = {}
    for subset in (*SUBSETS, "mean"):
        sub = [r for r in rows if r["subset"] == subset] if subset != "mean" else None
        if subset != "mean" and not sub:
            continue
        block: dict = {}
        if subset == "mean":
            present = [s for s in SUBSETS if s in out]
            for src in sources:
                vals = [out[s][src] for s in present if src in out[s]]
                if vals:
                    block[src] = {
                        k: round(sum(v[k] for v in vals if v[k] is not None) / len(vals), 4)
                        for k in ("acc_upstream", "acc_strict", "acc_fullreply", "acc_fullreply_strict")
                        if all(v[k] is not None for v in vals)
                    }
            delays = [out[s]["keyword_delay_s"] for s in present if out[s].get("keyword_delay_s") is not None]
            if delays:
                block["keyword_delay_s"] = round(sum(delays) / len(delays), 3)
            out["mean"] = block
            continue
        n = len(sub)
        for src in sources:
            scores = [r["scores"].get(src) for r in sub if src in r["scores"]]
            if not scores:
                continue
            empty = sum(1 for r in sub if r["scores"].get(src) is None and not r["texts"].get(src))
            # spoke uses the knowledge tables' rule (>= 1 word, evalstats.spoke): a reply of only
            # punctuation or non-Latin script is silent there. n_empty stays upstream's rule ("" only).
            silent = sum(1 for r in sub if count_words(r["texts"].get(src)) == 0)
            judged = [s for s in scores if s in (0, 1)]
            k = sum(judged)
            block[src] = {
                "n": n,
                "n_judged": len(judged),
                "n_empty": empty,
                "n_judge_fail": n - len(judged) - empty,
                "acc_upstream": round(k / len(judged), 4) if judged else None,
                "acc_strict": round(k / n, 4),
                "ci95_upstream": _wilson(k, len(judged)),
                "ci95_strict": _wilson(k, n),
                "spoke": round((n - silent) / n, 4),
                "n_verdict_fallback": sum(1 for r in sub if r.get("verdict_fallback", {}).get(src)),
            }
            fr = [r.get("scores_fullreply", {}).get(src) for r in sub]
            fj = [s for s in fr if s in (0, 1)]
            block[src]["n_judged_fullreply"] = len(fj)
            block[src]["acc_fullreply"] = round(sum(fj) / len(fj), 4) if fj else None
            block[src]["acc_fullreply_strict"] = round(sum(fj) / n, 4)
        kd = [
            r["keyword_delay_steps"] / r.get("frame_rate", MIMI_FRAME_RATE)
            for r in sub
            if r.get("keyword_delay_steps") is not None
        ]
        block["keyword_delay_s"] = round(sum(kd) / len(kd), 3) if kd else None
        block["n_keyword"] = len(kd)
        rag = [r for r in sub if r["texts"].get("reference")]
        block["rag_percentage"] = round(len(rag) / n, 4)
        lat = sorted(r["retrieval_latency_s"] for r in rag if r.get("retrieval_latency_s", -1) >= 0)
        block["retrieval_latency_s_median"] = lat[len(lat) // 2] if lat else None
        block.update(_stop_stats(sub))
        out[subset] = block
    return out


def _stop_stats(sub: list[dict]) -> dict:
    """Stop-rule statistics of one set; ``cut_speech_rate``: replies whose cut removed >= CUT_SPEECH_S of speech,
    normally a model that speaks again after the pause that ended its reply."""
    n = len(sub)
    stats = {"stop_rule_not_fired": round(sum(r["stop_len"] is None for r in sub) / n, 4)}
    if all("cut_speech_s" in r for r in sub):
        stats["cut_speech_rate"] = round(sum(r["cut_speech_s"] >= CUT_SPEECH_S for r in sub) / n, 4)
    return stats


def _chat_with_retries(client, model: str, prompt: str, max_new_tokens: int, temperature: float, seed: int) -> str:
    """One judge chat completion's text.

    Transport retries are ours (a dropped connection is not a verdict);
    everything after the reply arrives is upstream's.
    """
    from openai import APIConnectionError, APIStatusError, APITimeoutError

    for k in range(5):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                max_tokens=max_new_tokens,
                temperature=temperature,
                reasoning_effort="low",
                seed=seed,
            )
            break
        except (APIConnectionError, APITimeoutError) as e:
            err = e
        except APIStatusError as e:
            if e.status_code < 500:
                raise
            err = e
        time.sleep(2.0 * 2**k)
    else:
        raise err
    return resp.choices[0].message.content


def _verdict_reread(score, reply: str, unwrap: bool) -> tuple[bool | None, int | None]:
    """-> (verdict from upstream's substring fallback?, full-reply verdict) of a SimpleQA / LlamaQ judge ``reply``.

    Fallback: a verdict decided by upstream's substring match ("incorrect"/"correct" anywhere in the first line)
    rather than its explicit "the score is [..]" -- counted, never changed; None when ``score`` is not 0/1.
    Full reply, NOT upstream: the LAST explicit verdict anywhere in the reply (summary ``acc_fullreply*``),
    else ``score``. Upstream reads only line 1 and Gemma reasons first, so its substring fallback misreads e.g.
    "... is not incorrect ... the score is [Correct]" as 0 (14% of fallback verdicts, smoke).
    """
    from .lib import mrqa_upstream as up

    fallback = None
    if score in (0, 1):
        first = up.first_line(unwrap_fence(reply) if unwrap else reply)
        fallback = re.search(_EXPLICIT_VERDICT, first) is None
    found = re.findall(_EXPLICIT_VERDICT, unwrap_fence(reply) or "")
    full = (1 if found[-1] == "Correct" else 0) if found else score
    return fallback, full


def _keyword_delay(r: dict, keyword: str) -> tuple:
    """-> (keyword as found in the monologue tokens, its delay in steps after the question ends or None)."""
    from .lib import mrqa_upstream as up

    step, _, keyword = up.get_keyword_step_delay(tokens=r["model_text"], keyword=keyword)
    if keyword and step >= 0 and step - r["question_end_step"] >= 0:
        return keyword, step - r["question_end_step"]
    return keyword, None


class MRQAScore(Job):
    """Grade every reply with upstream's judges, served by a local vLLM ``judge_llm``.

    ``acc_upstream`` / ``acc_strict`` are upstream's verdicts; ``acc_fullreply`` / ``acc_fullreply_strict`` re-read the
    SimpleQA / LlamaQ verdicts from the whole reply (identical for TriviaQA / WebQ) -- see ``judge_row``.

    One server, all requests: the correctness judge of each set (by :data:`.mrqa_upstream.DATASET_JUDGE`) on each
    column in ``sources`` that has text, plus the keyword judge on the monologue (upstream's keyword delay). Every
    raw reply is kept in ``out_eval`` (upstream parses only its first line -- the full text is what shows why a
    verdict was unparseable).
    """

    #: 2 = + the full-reply verdict columns (2026-10-01). ``spoke`` counts replies with >= 1 word since 2026-10-29,
    #: without a bump (no verdict changes): a summary without ``rules.spoke`` counted any non-empty text as spoken.
    __sis_version__ = 2
    __sis_hash_exclude__: ClassVar[dict] = {"judge_seed": JUDGE_SEED}

    def __init__(
        self,
        *,
        responses: tk.Path,
        asr: tk.Path | None = None,
        judge_llm: str = DEFAULT_JUDGE,
        sources: tuple = SOURCES,
        concurrency: int = 128,
        unwrap_fence: bool = True,
        judge_seed: int = JUDGE_SEED,
    ):
        assert judge_llm in JUDGE_SHORT, f"unknown judge {judge_llm!r}; add it to JUDGE_SHORT"
        assert judge_llm != OPENAI_JUDGE, "MRQAScore serves its judge with vLLM"
        assert set(sources) <= set(SOURCES), sources
        assert ("asr" in sources) == (asr is not None), "the asr column needs the Whisper transcripts and vice versa"
        self.responses = responses
        self.asr = asr
        self.judge_llm = judge_llm
        self.sources = tuple(sources)
        self.concurrency = concurrency
        # see :func:`unwrap_fence`; False = upstream's client byte for byte
        self.unwrap_fence = unwrap_fence
        # sampling seed of the first attempt (retries add 1 each); another value = an independent judge draw
        self.judge_seed = judge_seed
        self.out_eval = self.output_path("eval_results.jsonl")
        self.out_summary = self.output_path("summary.json")
        self.rqmt = {"gpu": 1, "cpu": 6, "mem": 24, "time": 2, "gpu_mem_gb": vllm_gpu_mem_gb(judge_llm)}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """``map_concurrent``'s progress.json in the work dir: replies judged / replies."""
        from .common import job_progress_fraction

        return job_progress_fraction(self, ("progress.json",))

    def _load_rows(self) -> list[dict]:
        """The response rows, each with ``texts``: its monologue, Whisper transcript (if ``asr``) and reference."""
        with open(self.responses.get()) as fh:
            rows = [json.loads(line) for line in fh]
        asr = {}
        if self.asr is not None:
            with open(self.asr.get()) as fh:
                for line in fh:
                    t = json.loads(line)
                    asr[int(t["index"])] = t["transcription"]
            assert len(asr) == len(rows), (len(asr), len(rows))
        for r in rows:
            r["texts"] = {
                "monologue": r["monologue"],
                "asr": asr.get(r["index"], ""),
                "reference": r["reference_text"],
            }
        return rows

    def run(self):
        """Judge every response per text source (monologue, ASR, reference) with moshi-rag's upstream rules
        (``mrqa_upstream``) on a local vLLM judge; writes per-row results and the summary. Transport errors are
        retried here, everything after a reply arrives is upstream's."""
        from openai import OpenAI

        from .lib import mrqa_upstream as up
        from .common import map_concurrent, vllm_server

        rows = self._load_rows()

        if os.path.exists("progress.json"):  # an earlier attempt's marker would read as this attempt's progress
            os.remove("progress.json")
        with vllm_server(self.judge_llm, max_model_len=4096, gpu_memory_utilization=0.85) as url:
            client = OpenAI(api_key="EMPTY", base_url=url, timeout=600)
            client.models.list()

            def make_generate(log: list):
                attempt = [0]

                def generate(prompt, temperature, max_new_tokens):
                    seed = self.judge_seed + attempt[0]
                    attempt[0] += 1
                    content = _chat_with_retries(client, self.judge_llm, prompt, max_new_tokens, temperature, seed)
                    log.append(content)
                    return up.first_line(unwrap_fence(content) if self.unwrap_fence else content)

                return generate

            def judge_row(r):
                kind = up.DATASET_JUDGE[r["subset"]][0]
                variants = up.extract_answer_variants(json.loads(r["answer_json"]))
                scores, raw, fallback, full = {}, {}, {}, {}
                for src in self.sources:
                    log: list = []
                    scores[src] = up.run_judge(make_generate(log), kind, r["question"], r["texts"][src], variants)
                    raw[src] = log
                    if kind in ("simple_qa", "llama_questions") and log:
                        fb, full[src] = _verdict_reread(scores[src], log[-1], self.unwrap_fence)
                        if fb is not None:
                            fallback[src] = fb
                    else:
                        full[src] = scores[src]
                log = []
                keyword = up.run_judge(make_generate(log), "keyword", r["question"], r["monologue"], variants)
                raw["keyword"] = log
                kd = None
                if keyword:
                    keyword, kd = _keyword_delay(r, keyword)
                return {
                    "scores": scores,
                    "raw": raw,
                    "verdict_fallback": fallback,
                    "scores_fullreply": full,
                    "keyword": keyword or "",
                    "keyword_delay_steps": kd,
                }

            t0 = time.time()
            results = map_concurrent(judge_row, rows, concurrency=self.concurrency, progress_path="progress.json")
            print(f"[mrqa] judged {len(rows)} replies in {time.time() - t0:.0f}s", flush=True)

        for r, res in zip(rows, results):
            r.update(res)
        with open(self.out_eval.get(), "w") as f:
            for r in rows:
                f.write(json.dumps({k: v for k, v in r.items() if k != "model_text"}) + "\n")
        summary = summarize(rows, self.sources)
        # >= 1 word (text_scoring.count_words); absent = the old non-empty-text rule
        summary["rules"] = {"spoke": "word"}
        summary["judge"] = {
            "model": self.judge_llm,
            "upstream": f"{up.UPSTREAM_REPO}@{up.UPSTREAM_COMMIT}",
            "temperature": up.JUDGE_TEMPERATURE,
            "seed_base": self.judge_seed,
            "unwrap_fence": self.unwrap_fence,
        }
        summary["rules"]["stop"] = sorted({r.get("stop_rule", "text") for r in rows})
        with open(self.out_summary.get(), "w") as f:
            json.dump(summary, f, indent=2)
        for s in (*SUBSETS, "mean"):
            if s in summary:
                print(f"[mrqa] {s}: " + json.dumps({k: v for k, v in summary[s].items() if k in self.sources}))


def mrqa_backend(spec):
    """The same backend, asked for the per-frame text trace (``--text_trace``) MRQA grades and cuts by.

    Only the drivers of :data:`DRIVERS` qualify (MoshiRAG always writes the trace, the others with the flag).
    Anything else (pip server, cloud, fork drivers) is refused rather than run and found empty afterwards.
    """
    module = full_name(spec.offline_module or "")
    if module == "speech_llm.full_duplex.external_models.moshirag.offline_inference":
        return spec
    assert module in DRIVERS, (
        f"MRQA needs a per-frame text trace; backend {spec.name!r} ({module or 'no offline module'}) has none"
    )
    return dataclasses.replace(spec, offline_extra_args=(*tuple(spec.offline_extra_args), "--text_trace"))


def subsets_suffix(subsets: tuple | None) -> str:
    """Name suffix of a run on some of the sets: ``_oab`` = OpenAudioBench's three factual sets, ``_oab_scored`` = its
    two LLM-scored ones."""
    if subsets is None or tuple(subsets) == SUBSETS:
        return ""
    named = {OAB_SUBSETS: "_oab", OAB_SCORED: "_oab_scored"}
    return named.get(tuple(subsets)) or "_" + "-".join(subsets)


def mrqa_data(n_per_subset: int | None = None, subsets: tuple | None = None) -> MRQAData:
    if subsets is not None and tuple(subsets) == SUBSETS:
        subsets = None
    # the two scored sets have their own download, so the finished one (and every job behind it) keeps its hash
    only = OAB_SCORED if subsets is not None and set(subsets) & set(OAB_SCORED) else None
    assert only is None or set(subsets) <= set(only), f"scored and factual sets run separately: {subsets}"
    data = MRQAData(data_dir=MRQADownload(oab_subsets=only).out_dir, n_per_subset=n_per_subset, subsets=subsets)
    sfx = ("" if n_per_subset is None else f"_n{n_per_subset}") + subsets_suffix(subsets)
    tk.register_output(f"mrqa/data{sfx}/reference", data.out_reference)
    return data


class MRQAReplies(NamedTuple):
    """One model's cut replies on some sets (:func:`mrqa_replies`)."""

    #: the run's name in output paths
    name: str
    data: MRQAData
    responses: MRQAResponses
    #: Whisper's transcripts of the cut reply audio; None without ``grade_asr``
    asr: tk.Path | None
    #: a RAG backend (its replies carry the retrieved reference)
    rag: bool


def mrqa_replies(
    tag: str,
    speech_backend,
    *,
    n_per_subset: int | None = None,
    max_tail_silence: int = DEFAULT_MAX_TAIL_SILENCE,
    capture_s: float = DEFAULT_CAPTURE_S,
    batch_size: int | None = None,
    inference_seed: int | None = None,
    num_shards: int | None = None,
    grade_asr: bool = True,
    lora_weights: tk.Path | None = None,
    lora_config: tk.Path | None = None,
    subsets: tuple | None = None,
    code_version: int = 1,
) -> MRQAReplies:
    """One model's replies to the questions of ``subsets``, cut where each reply ends, and their transcripts.

    Outputs: ``mrqa/<name>/{moshi_output,responses,transcription}``; ``name`` = ``tag`` + ``_n<N>`` (a smoke run) + the
    sets' suffix (:func:`subsets_suffix`) + ``_iseed<seed>`` (a decoding replicate).

    :param code_version: ``SpeechInference``'s; above 1 it must give a job no older engine ran (asserted)
    """
    from speech_llm.full_duplex.sis_recipe.doriank.venvs import moshi_venv, whisper_venv

    from .knowledge_benchmark import (
        KNOWLEDGE_INFERENCE_SEED,
        WhisperTranscription,
        reply_key,
        sharded_knowledge_inference,
    )

    if inference_seed is None:
        inference_seed = KNOWLEDGE_INFERENCE_SEED
    spec = mrqa_backend(speech_backend)
    with exclude_from_fusion():
        data = mrqa_data(n_per_subset, subsets)
    rag = spec.retrieval_llm is not None
    # BackendSpec.single_shard (cloud / RAG / oracle);
    # mrqa_backend already refuses cloud and oracle backends, so this is
    # the RAG rule for every backend MRQA accepts
    single = spec.single_shard
    if single:
        batch_size = 1
    name = (tag if n_per_subset is None else f"{tag}_n{n_per_subset}") + subsets_suffix(subsets)
    if inference_seed != KNOWLEDGE_INFERENCE_SEED:
        name += f"_iseed{inference_seed}"  # a decoding replicate; the default seed keeps the historical names
    if num_shards is None:
        num_shards = 1 if single or n_per_subset is not None else 2
    with exclude_from_fusion():
        inference_venv = spec.inference_venv() if spec.inference_venv else moshi_venv()
    inference_kw = dict(
        num_shards=num_shards,
        venv_python_path=inference_venv,
        **({} if batch_size is None else {"batch_size": batch_size}),
        in_dir=data.out_clips,
        storage="hf",
        seed=inference_seed,
        lora_weights=lora_weights,
        lora_config=lora_config,
        offline_script="moshi_offline_inference.py",
        offline_module=spec.offline_module,
        offline_extra_args=spec.offline_extra_args,
        extra_inputs=spec.extra_inputs,
        server=spec.server,
        retrieval_llm=spec.retrieval_llm,
        rqmt_override=spec.rqmt_override,
        lead_in_s=0.0,
        capture_s=capture_s,
    )
    moshi_out = sharded_knowledge_inference(**inference_kw, code_version=code_version)
    if code_version != 1:  # an engine marker: the same call without it (an October MRQA job) must be another job
        with exclude_from_fusion():
            old = sharded_knowledge_inference(**inference_kw)
        assert reply_key(old) != reply_key(moshi_out), f"{name}: inference reuses {reply_key(old)}"
    tk.register_output(f"mrqa/{name}/moshi_output", moshi_out)
    resp = MRQAResponses(
        inference_dir=moshi_out,
        reference=data.out_reference,
        lead_in_s=0.0,
        max_tail_silence=max_tail_silence,
        stop_rule=DRIVERS[full_name(spec.offline_module)].stop_rule,
    )
    tk.register_output(f"mrqa/{name}/responses", resp.out_responses)
    asr = None
    if grade_asr:
        asr = WhisperTranscription(
            venv_python_path=whisper_venv(),
            in_dir=resp.out_clips,
            reference_data=data.out_reference,
            model_size="large-v3-turbo",
        ).out_json
        tk.register_output(f"mrqa/{name}/transcription", asr)
    return MRQAReplies(name, data, resp, asr, rag)


def mrqa_benchmark_py(
    tag: str,
    speech_backend,
    *,
    judges: tuple = (DEFAULT_JUDGE,),
    judge_seeds: tuple = (),
    notify: bool = True,
    **replies_kw,
) -> dict:
    """Run one model through MRQA and grade it with each judge in ``judges``. Returns ``{judge: MRQAScore}``.

    Outputs: :func:`mrqa_replies`' and ``mrqa/<judge short>/<name>/{eval_results,summary}``. Kept out of ``benchmark/``
    on purpose: it is a different benchmark and grader, and ``read_benchmarks.py`` must never put it in one table with
    the TriviaQA judge.

    :param replies_kw: :func:`mrqa_replies`' keywords
    """
    from .result_notify import notify_result

    name, _, resp, asr, rag = mrqa_replies(tag, speech_backend, **replies_kw)
    sources = ("monologue",) + (("asr",) if asr is not None else ()) + (("reference",) if rag else ())
    out = {}
    for judge in judges:
        score = MRQAScore(responses=resp.out_responses, asr=asr, judge_llm=judge, sources=sources)
        short = JUDGE_SHORT[judge]
        tk.register_output(f"mrqa/{short}/{name}/eval_results", score.out_eval)
        tk.register_output(f"mrqa/{short}/{name}/summary", score.out_summary)
        if notify:
            notify_result(f"mrqa_{short}_{name}", {"summary": score.out_summary})
        out[judge] = score
        # Re-draws of the same judge on the same replies (monologue only): upstream samples SimpleQA/keyword at
        # T 1.0 and reads one line, so this measures how far acc_upstream moves on judge sampling alone.
        for seed in judge_seeds:
            redraw = MRQAScore(
                responses=resp.out_responses, asr=None, judge_llm=judge, sources=("monologue",), judge_seed=seed
            )
            tk.register_output(f"mrqa/{short}/{name}_jseed{seed}/summary", redraw.out_summary)
    return out


@_fusable_eval(
    lambda a: f"oab_{a['tag']}" + ("" if a["n_per_subset"] is None else f"_n{a['n_per_subset']}")
)
def openaudiobench_py(
    tag: str,
    speech_backend,
    *,
    judges: tuple,
    lora_weights: tk.Path | None = None,
    lora_config: tk.Path | None = None,
    batch_size: int | None = None,
    n_per_subset: int | None = None,
    num_shards: int | None = None,
) -> dict:
    """OpenAudioBench's five sets for one model, graded as its own harness grades them, once per judge.

    Inference repeats as upstream's rounds do (round ``k`` decodes with seed ``KNOWLEDGE_INFERENCE_SEED + k - 1``);
    every round's replies and transcripts are saved, and grading is its own job (``OABScore``), so a judge added later
    reruns no inference and no ASR. Outputs: :func:`mrqa_replies`' per round, ``oab/<judge short>/<tag>/{summary,
    eval_results}``, a result sink ``RESULTS/oab_<judge short>_<tag>`` per judge (``_n<N>`` on the tag for a smoke run).

    :param judges: :data:`JUDGE_SHORT` models (:data:`OPENAI_JUDGE`: upstream's, over the API)
    :param num_shards: inference shards of the factual sets' first round (None = 2; a RAG backend 1)
    :return: ``{judge: OABScore}``
    """
    from speech_llm.full_duplex.evaluations.openaudiobench.score import API_JUDGES, OABReplies, OABScore, eval_rounds

    from .knowledge_benchmark import KNOWLEDGE_INFERENCE_SEED
    from .result_notify import notify_result

    # a verbose model must not fail the run: the share cut by the window is in the summary (stop_rule_not_fired)
    module = full_name(speech_backend.offline_module)
    assert module in DRIVERS, f"OpenAudioBench needs a driver of DRIVERS (text trace + stop rule); {module!r} is none"
    driver = DRIVERS[module]
    if driver.ceiling and "--max_truncated_frac" not in speech_backend.offline_extra_args:
        args = (*speech_backend.offline_extra_args, "--max_truncated_frac", "1.0")
        speech_backend = dataclasses.replace(speech_backend, offline_extra_args=args)

    # every round's replies; a set takes part in as many rounds as upstream grades it
    replies: dict[str, list] = {s: [] for s in OAB_ALL}
    data_dirs = {}
    for k in range(1, max(eval_rounds(s) for s in OAB_ALL) + 1):
        for group, capture_s in ((OAB_SUBSETS, DEFAULT_CAPTURE_S), (OAB_SCORED, SCORED_CAPTURE_S)):
            subsets = tuple(s for s in group if eval_rounds(s) >= k)
            if not subsets:
                continue
            run = mrqa_replies(
                tag,
                speech_backend,
                subsets=subsets,
                n_per_subset=n_per_subset,
                capture_s=capture_s,
                batch_size=batch_size,
                inference_seed=KNOWLEDGE_INFERENCE_SEED + k - 1,
                num_shards=1 if group == OAB_SCORED else (num_shards if k == 1 else None),
                lora_weights=lora_weights,
                lora_config=lora_config,
                code_version=OAB_CODE_VERSION,
            )
            for s in subsets:
                replies[s].append(OABReplies(run.data.out_reference, run.responses.out_responses, run.asr))
                data_dirs[s] = run.data.data_dir

    # one grading per judge on the same saved replies
    name = tag if n_per_subset is None else f"{tag}_n{n_per_subset}"
    out = {}
    for judge in judges:
        # API judges are login-node mini_tasks needing network + OPENAI_API_KEY; never absorb into GPU FusedJobs.
        with exclude_from_fusion(judge in API_JUDGES):
            score = OABScore(data_dirs=data_dirs, replies={s: tuple(r) for s, r in replies.items()}, judge=judge)
        short = JUDGE_SHORT[judge]
        tk.register_output(f"oab/{short}/{name}/summary", score.out_summary)
        tk.register_output(f"oab/{short}/{name}/eval_results", score.out_eval)
        notify_result(f"oab_{short}_{name}", {"summary": score.out_summary})
        out[judge] = score
    return out

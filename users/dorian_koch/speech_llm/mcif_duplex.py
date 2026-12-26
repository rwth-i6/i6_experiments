"""MCIF short track (``FBK-MT/MCIF``, the public stand-in for the IWSLT 2026 Instruction-Following short track) on
our full-duplex models: ASR (en), S2TT en->de/it/zh, SQA (en, de, it, zh), mixed-prompt split.

Shared with the prefix-LM IWSLT setup (``speech_llm/prefix_lm/sis_recipe``), imported, never copied: the data job
(``data/mcif.py``: ``McifToHfOggJob`` at its pinned revision, references included) and the official scorer job
(``exp2026_09_09_iwslt26_if/eval.py``: ``McifEvalJob`` = ``mcif_eval`` of mcif-bench 1.0 + mwerSegmenter, the
IWSLT 2026 evaluation). New here is only what a duplex model needs:

* ``McifDuplexClips``      -- the split's items of the four languages as one clip store + the per-clip instruction
  (``prompted``: one clip per (language, item) with its instruction as the text prompt; else one clip per audio,
  for a model without a text-prompt channel, which hears the segment only).
* inference: ``SpeechInference`` knowledge mode (lead-in, the segment, ``capture_s`` of silence) with the driver's
  ``--clip_prompts`` (``moshi_family.offline_cli.load_clip_prompts``) and ``--text_trace``.
* ``McifDuplexTranscribe`` -- the spoken reply transcribed as the SFT pipeline checks speech per language
  (``chatterbox_v2_core.DEFAULT_ANNOTATORS``): Parakeet-TDT-0.6B-v3 for en/de/it, Qwen3-ASR-0.6B for zh.
* ``McifDuplexHyps``       -- per language two hypothesis files in ``McifEvalJob``'s format: the TEXT STREAM (what
  the track scores) and the transcript of the SPEECH.
* ``McifEvalJob`` per (source, language), then ``McifDuplexSummary``: both metrics, their gap and their mean (the
  planned RL reward averages the two), per task (``summary.json``, result sink kind ``mcif``).
* ``McifPublishedOutputs`` -- an anchor's published outputs from the mcif repo (Phi-4-Multimodal), scored the same way.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import ClassVar

from sisyphus import Job, Task, tk


# At module level, not in ``transcribe_replies``: tts looks ``speech_llm`` up when it is imported, which works from the
# setup root (the worker unpickling the job) but not from the job's work dir, where the task runs (2026-12-02).
from .tts import parakeet_worker_path

#: MCIF short-track target languages; en = ASR + SQA, de/it/zh = S2TT + SQA (``mcif.evaluation.main``)
MCIF_LANGS = ("en", "de", "it", "zh")
#: the reply ASR per target language: the SFT pipeline's per-language checker (``chatterbox_v2_core``'s defaults)
ASR_BY_LANG = {"en": "parakeet", "de": "parakeet", "it": "parakeet", "zh": "qwen3"}
PARAKEET_MODEL = "nvidia/parakeet-tdt-0.6b-v3"
#: replies per transcription chunk (host memory)
TRANSCRIBE_CHUNK = 256
QWEN3_ASR_MODEL = "Qwen/Qwen3-ASR-0.6B"
#: the hypothesis sources: the model's text stream, the transcript of its speech
SOURCES = ("text", "speech")
#: the mcif repo (github hlt-mt/mcif) at the commit whose ``baselines/outputs`` we score (head on 2026-11-30)
MCIF_REPO_COMMIT = "cdb1d62a00281a14bef52f829b113fc73981c85d"
#: RWTH mwerSegmenter (the binary mcif-bench 1.0 calls); the tarball as served on 2026-11-30
MWER_URL = "https://www-i6.informatik.rwth-aachen.de/web/Software/mwerSegmenter.tar.gz"
MWER_SHA256 = "ad48ac6621a6b13d236bc77a12cbbe04feba720c3232929671e8e59cc4e69e8d"


def build_items(rows, langs=MCIF_LANGS, *, prompted: bool, limit_per_task: int = 0) -> list[dict]:
    """The items of ``langs`` from MCIF rows (``McifToHfOggJob`` columns: ``id``, ``task``, ``prompt_<lang>``,
    ``audio_name``), each ``{lang, id, task, prompt, audio_name, clip}``. A row belongs to a language iff its prompt
    there is non-empty (MCIF leaves the other task's prompts empty: an ASR row has only ``prompt_en``). ``clip``: the
    clip index; ``prompted``: one clip per item (its own instruction), else one per audio (shared by every item on
    it). ``limit_per_task``: the first N items per (language, task) only (smoke)."""
    items, clip_of_audio, seen, count = [], {}, set(), {}
    for lang in langs:
        for r in rows:
            prompt = (r.get(f"prompt_{lang}") or "").strip()
            if not prompt:
                continue
            key = (lang, str(r["id"]))
            if key in seen:
                raise RuntimeError(f"MCIF: sample id {r['id']} twice with a {lang} prompt")
            seen.add(key)
            n = count[(lang, r["task"])] = count.get((lang, r["task"]), 0) + 1
            if limit_per_task and n > limit_per_task:
                continue
            clip = len(items) if prompted else clip_of_audio.setdefault(r["audio_name"], len(clip_of_audio))
            items.append({"lang": lang, "id": str(r["id"]), "task": r["task"], "prompt": prompt,
                          "audio_name": r["audio_name"], "clip": clip})  # fmt: skip
    return items


def _load_by_path(name: str, path: str):
    """A stdlib-only module loaded from ``path`` without importing its package (the ``moshi_family`` package pulls in
    the model stack, and this runs as a mini_task in the manager's environment). Registered in ``sys.modules`` first:
    ``@dataclass`` looks its module up there."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _text_trace():
    """``moshi_family/text_trace.py`` loaded by path (:func:`_load_by_path`)."""
    from .common import full_duplex_dir

    return _load_by_path("_mcif_text_trace", os.path.join(full_duplex_dir(), "moshi_family", "text_trace.py"))


def _iwslt_tasks():
    """``common/tasks/iwslt/tasks.py`` (``full_duplex/``) loaded by path (:func:`_load_by_path`)."""
    from .common import full_duplex_dir

    return _load_by_path("_mcif_iwslt_tasks", os.path.join(full_duplex_dir(), "common/tasks/iwslt/tasks.py"))


def canonical_hyp(item: dict, hyp: str, source: str) -> str:
    """The hypothesis as the scorer wants it. MCIF's own tasks (ASR / TRANS / QA) pass through unchanged; a QE item (an
    IWSLT27 set) becomes ``[ANSWER: A|B]`` when the reply names one choice in a spoken form, else stays as is
    (the scorer then counts it wrong). The bare letter counts for the speech transcript only."""
    if str(item["task"]).upper() != "QE":
        return hyp
    return _iwslt_tasks().qe_canonical(hyp, alone=source == "speech") or hyp


def asr_backend(item: dict) -> str:
    """The reply ASR of an item: ``ASR_BY_LANG`` of its language, except QE (the reply is English whatever the target
    language of the pair: ``iwslt.tasks.reply_lang``)."""
    return ASR_BY_LANG["en" if str(item["task"]).upper() == "QE" else item["lang"]]


def hyp_tag(item: dict) -> str:
    """``McifEvalJob``'s sequence tag: it takes the MCIF sample id from field 1."""
    return f"mcif/{item['id']}/{item['task']}-{item['lang']}"


def write_hyp_dict(path, hyps: dict) -> None:
    """``{tag: text}`` as the python-literal dict file ``McifEvalJob`` reads (``_load_text_dict``: ``eval``)."""
    with open(path, "w", encoding="utf8") as f:
        f.write("{\n")
        for tag in sorted(hyps):
            f.write(f"{tag!r}: {hyps[tag]!r},\n")
        f.write("}\n")


def transcribe_replies(clips, items: list[dict], parakeet_python: str, annotate_python: str) -> dict:
    """``{clip: {backend: transcript}}`` of the replies ``clips`` (a ``clip_store`` mapping) each item needs
    (``ASR_BY_LANG`` of its language); the body of ``McifDuplexTranscribe``."""
    from .workers.asr_worker_client import ASR_BATCH, WorkerProc, annotate_valid, call_sliced, parakeet_valid

    need = {}  # backend -> {clip: language}
    for it in items:
        need.setdefault(asr_backend(it), {})[it["clip"]] = "en" if str(it["task"]).upper() == "QE" else it["lang"]
    out = {str(c): {} for b in need.values() for c in b}
    for backend, by_clip in sorted(need.items()):
        keys = sorted(by_clip)
        print(f"[mcif] {backend}: {len(keys)} replies", flush=True)
        if backend == "parakeet":
            spec = {"backend": "parakeet", "model": PARAKEET_MODEL, "device": "cuda",
                    "python": parakeet_python}  # fmt: skip
            w = WorkerProc([parakeet_python, parakeet_worker_path(), json.dumps(spec)], "parakeet")
            kw, valid = {"batch_size": ASR_BATCH}, parakeet_valid
        else:
            langs = set(by_clip.values())
            assert len(langs) == 1, langs  # one forced language per backend
            worker = str(Path(__file__).resolve().parent / "workers" / "tts" / "speech_annotate_worker.py")
            spec = {"asr_model": QWEN3_ASR_MODEL, "aligner_model": None, "device": "cuda", "batch_size": ASR_BATCH}
            w = WorkerProc([annotate_python, worker, json.dumps(spec)], "qwen3")
            kw, valid = {"language": langs.pop()}, annotate_valid
        try:
            for a in range(0, len(keys), TRANSCRIBE_CHUNK):  # bounded memory: 3,560 replies of ~35 s are ~12 GB
                part = keys[a : a + TRANSCRIBE_CHUNK]
                pcms, srs = zip(*(clips[k] for k in part))
                assert len(set(srs)) == 1, set(srs)
                pcms = list(pcms)
                texts = call_sliced(w, "transcribe_many", ("pcms",), valid(pcms, srs[0]), pcms=pcms, sr=srs[0], **kw)
                for k, t in zip(part, texts, strict=True):
                    out[str(k)][backend] = t
                print(f"[mcif] {backend}: {a + len(part)}/{len(keys)}", flush=True)
        finally:  # also on a worker error: never leave a worker holding the GPU
            w.close()
    return out


def stream_texts(clips, items: list[dict], text_from: str) -> dict:
    """``{clip: text stream}`` (``McifDuplexHyps``' ``text_from``)."""
    trace_text = _text_trace().trace_text
    text = {}
    for c in sorted({it["clip"] for it in items}):
        if text_from == "monologue":
            t = clips.sidecar(c, "monologue")
            assert t is not None, f"clip {c}: no monologue sidecar"
        else:
            tr = clips.sidecar(c, "trace")
            assert tr is not None, f"clip {c}: no text trace (run the driver with --text_trace)"
            t = trace_text(json.loads(tr)["model_text"])
        text[c] = t.strip()
    return text


def build_hyps(items: list[dict], text: dict, transcripts: dict, langs=MCIF_LANGS) -> tuple[dict, dict]:
    """``({(source, lang): {tag: hypothesis}}, stats)``: per language the text stream and the transcript of the speech
    (``ASR_BY_LANG``) of each item's clip; stats = items and empty hypotheses per language and source."""
    hyps, stats = {}, {}
    for lang in langs:
        mine = [it for it in items if it["lang"] == lang]
        for s in SOURCES:
            h = {
                hyp_tag(it): canonical_hyp(
                    it, text[it["clip"]] if s == "text" else transcripts[str(it["clip"])][asr_backend(it)].strip(), s
                )
                for it in mine
            }
            hyps[(s, lang)] = h
            stats.setdefault(lang, {})[s] = {"n": len(h), "empty": sum(1 for v in h.values() if not v)}
    return hyps, stats


def decode_clips(items: list[dict], meta: list[dict], audio_bytes):
    """``(clip, float32 mono, sr)`` per clip of ``items``, decoded from the encoded audio of the first row carrying
    its audio (``audio_bytes(row index)``; the data job's 16 kHz OGG)."""
    import io

    import numpy as np
    import soundfile as sf

    row_of_audio = {}
    for i, r in enumerate(meta):
        row_of_audio.setdefault(r["audio_name"], i)
    audio_of_clip = {it["clip"]: it["audio_name"] for it in items}
    for clip in sorted(audio_of_clip):
        a, sr = sf.read(io.BytesIO(audio_bytes(row_of_audio[audio_of_clip[clip]])), dtype="float32")
        yield clip, (a.mean(axis=1) if a.ndim > 1 else a).astype(np.float32), int(sr)


class McifDuplexClips(Job):
    """The mixed-prompt (``prompt_type``) items of ``langs`` as one clip store (``clip_store``, 16 kHz, decoded from
    the data job's OGG) + ``items.json`` (``build_items``) + ``prompts.json`` (``{clip: instruction}``, the driver's
    ``--clip_prompts``; ``prompted`` only)."""

    __sis_hash_exclude__: ClassVar[dict] = {"limit_per_task": 0}

    def __init__(self, *, dataset: tk.Path, prompted: bool, langs=MCIF_LANGS, limit_per_task: int = 0):
        self.dataset = dataset
        self.prompted = prompted
        self.langs = tuple(langs)
        self.limit_per_task = limit_per_task
        self.out_clips = self.output_path("clips", directory=True)
        self.out_items = self.output_path("items.json")
        self.out_prompts = self.output_path("prompts.json")

    def tasks(self):
        yield Task("run", rqmt={"cpu": 4, "mem": 16, "time": 1})

    def run(self):
        from datasets import Audio, load_from_disk

        from .lib.clip_store import write_clips

        ds = load_from_disk(self.dataset.get_path())["test"].cast_column("audio", Audio(decode=False))
        meta = ds.remove_columns(["audio"]).to_list()
        items = build_items(meta, self.langs, prompted=self.prompted, limit_per_task=self.limit_per_task)
        print(f"[mcif] {len(items)} items, {len({it['clip'] for it in items})} clips, langs {self.langs}", flush=True)
        write_clips(self.out_clips.get_path(), decode_clips(items, meta, lambda i: ds[i]["audio"]["bytes"]))
        Path(self.out_items.get_path()).write_text(json.dumps(items, ensure_ascii=False, indent=1))
        prompts = {str(it["clip"]): it["prompt"] for it in items} if self.prompted else {}
        Path(self.out_prompts.get_path()).write_text(json.dumps(prompts, ensure_ascii=False, indent=1))


class McifDuplexTranscribe(Job):
    """The spoken replies (a ``SpeechInference`` clip store) transcribed per target language (``ASR_BY_LANG``):
    Parakeet v3 (``moshi_family/rl/asr/parakeet_worker.py``, NeMo venv) or Qwen3-ASR with the language forced
    (``speech_annotate_worker.py``, annotate venv). A clip shared by several languages (an unprompted model) is
    transcribed once per backend. Output ``transcripts.json``: ``{clip: {backend: text}}``."""

    def __init__(self, *, replies: tk.Path, items: tk.Path, parakeet_python, annotate_python):
        self.replies = replies
        self.items = items
        self.parakeet_python = parakeet_python
        self.annotate_python = annotate_python
        self.out_transcripts = self.output_path("transcripts.json")
        self.rqmt = {"gpu": 1, "cpu": 4, "mem": 32, "time": 2}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        from .lib.clip_store import open_clips
        from .common import worker_env

        os.environ.update(worker_env(offline=True, pythonpath=None))
        items = json.loads(Path(self.items.get_path()).read_text())
        out = transcribe_replies(open_clips(self.replies.get_path()), items, self.parakeet_python.get(),
                                 self.annotate_python.get())  # fmt: skip
        Path(self.out_transcripts.get_path()).write_text(json.dumps(out, ensure_ascii=False, indent=1))


class McifDuplexHyps(Job):
    """Per language the hypothesis dicts of both sources (``McifEvalJob`` format): ``text`` = the text stream
    (``text_from``: ``"trace"`` = ``text_trace.trace_text`` of the ``--text_trace`` sidecar, for the SentencePiece
    models Moshi / PersonaPlex; ``"monologue"`` = the driver's own decode, Haru), ``speech`` = the reply's transcript.
    ``stats.json``: per language and source the number of items and of empty hypotheses."""

    def __init__(self, *, items: tk.Path, replies: tk.Path, transcripts: tk.Path, text_from: str,
                 langs=MCIF_LANGS):  # fmt: skip
        assert text_from in ("trace", "monologue"), text_from
        self.items = items
        self.replies = replies
        self.transcripts = transcripts
        self.text_from = text_from
        self.langs = tuple(langs)
        self.out_hyps = {(s, lang): self.output_path(f"hyps.{s}.{lang}.py") for s in SOURCES for lang in self.langs}
        self.out_stats = self.output_path("stats.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        from .lib.clip_store import open_clips

        items = json.loads(Path(self.items.get_path()).read_text())
        trans = json.loads(Path(self.transcripts.get_path()).read_text())
        hyps, stats = build_hyps(items, stream_texts(open_clips(self.replies.get_path()), items, self.text_from), trans,
                                 self.langs)  # fmt: skip
        for key, h in hyps.items():
            write_hyp_dict(self.out_hyps[key].get_path(), h)
        Path(self.out_stats.get_path()).write_text(json.dumps(stats, indent=2))


class McifPublishedOutputs(Job):
    """A baseline's published MCIF outputs (``baselines/outputs/<dir>/audio_short_<lang>_<variant>_<name>_output.xml``
    of the mcif repo at ``MCIF_REPO_COMMIT``; ``random`` = the mixed-prompt split) as ``McifEvalJob`` hypothesis
    dicts, ``hyps.text.<lang>.py`` (login node: needs the internet)."""

    def __init__(self, *, subdir: str, name: str, variant: str = "random", langs=MCIF_LANGS,
                 commit: str = MCIF_REPO_COMMIT):  # fmt: skip
        self.subdir, self.name, self.variant, self.langs, self.commit = subdir, name, variant, tuple(langs), commit
        self.out_hyps = {lang: self.output_path(f"hyps.text.{lang}.py") for lang in self.langs}

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import urllib.request
        import xml.etree.ElementTree as ET

        for lang in self.langs:
            f = f"audio_short_{lang}_{self.variant}_{self.name}_output.xml"
            base = f"https://raw.githubusercontent.com/hlt-mt/mcif/{self.commit}/baselines/outputs"
            url = f"{base}/{self.subdir}/{self.name}/{f}"
            with urllib.request.urlopen(url, timeout=120) as r:
                root = ET.fromstring(r.read())
            task = next(t for t in root.iter("task") if t.attrib["track"] == "short" and t.attrib["text_lang"] == lang)
            hyps = {f"mcif/{s.attrib['id']}/x-{lang}": (s.text or "").strip() for s in task.iter("sample")}
            write_hyp_dict(self.out_hyps[lang].get_path(), hyps)
            print(f"[mcif] {lang}: {len(hyps)} outputs from {url}", flush=True)


class McifMwerSegmenter(Job):
    """The RWTH mwerSegmenter tarball (sha256-checked) as ``McifEvalJob``'s ``mwer_segmenter_root``: the static i686
    binary as ``mwerSegmenter.i686`` and as ``mwerSegmenter`` (``select_mwer_segmenter`` takes the ``.i686`` only if
    its argument-less run prints ``usecase``; this build prints "ERROR: no reference file!" there, so the job's
    fallback name must be the same binary)."""

    def __init__(self, *, url: str = MWER_URL, sha256: str = MWER_SHA256):
        self.url, self.sha256 = url, sha256
        self.out_root = self.output_path("mwerSegmenter", directory=True)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import hashlib
        import tarfile
        import tempfile
        import urllib.request

        with urllib.request.urlopen(self.url, timeout=120) as r:
            data = r.read()
        assert hashlib.sha256(data).hexdigest() == self.sha256, hashlib.sha256(data).hexdigest()
        os.makedirs(self.out_root.get_path(), exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            tgz = os.path.join(tmp, "m.tgz")
            Path(tgz).write_bytes(data)
            with tarfile.open(tgz) as t:
                t.extract("mwerSegmenter/mwerSegmenter", tmp, filter="data")
            src = os.path.join(tmp, "mwerSegmenter", "mwerSegmenter")
            for name in ("mwerSegmenter.i686", "mwerSegmenter"):
                dst = os.path.join(self.out_root.get_path(), name)
                shutil.copyfile(src, dst)
                os.chmod(dst, 0o755)
        out = subprocess.run([dst, "-h"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60, check=False)
        assert b"-usecase" in out.stdout, out.stdout[:500]


#: the official metric of each MCIF task (``mcif.evaluation.main``'s keys)
TASK_METRIC = {"ASR": "ASR-WER", "TRANS": "TRANS-COMET", "QA": "QA-BERTScore"}


class McifDuplexSummary(Job):
    """One model's MCIF short-track numbers: per language and source (``reports``: ``{source: {lang: report.json}}``
    of ``McifEvalJob``) the official metrics; per task the gap (text - speech) and the mean of the two (the planned
    RL reward averages them); ``stats``: empty-hypothesis counts (``McifDuplexHyps``). ``summary.json`` (sink kind
    ``mcif``)."""

    def __init__(self, *, reports: dict, model: str, note: str, stats: tk.Path | None = None):
        self.reports = reports
        self.model = model
        self.note = note
        self.stats = stats
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        """Per task cell: each source's metric (None when a report lacks it, e.g. a failed hypothesis set); gap and
        mean only when both sources are scored. Metrics keep the scorer's direction: WER lower is better, COMET /
        BERTScore higher."""
        per = {}
        for source, by_lang in self.reports.items():
            for lang, p in by_lang.items():
                r = json.loads(Path(p.get_path()).read_text())
                if "mwer_segmenter" in r:  # McifEvalJob's label of its fallback name; the binary that ran is below
                    r["mwer_segmenter"] = "RWTH i686 binary (McifEvalJob label: python drop-in)"
                per.setdefault(lang, {})[source] = r
        tasks = {}
        for lang, by_src in per.items():
            for task in ("ASR", "QA") if lang == "en" else ("TRANS", "QA"):
                key = TASK_METRIC[task]
                cell = {s: None if by_src[s].get(key) is None else float(by_src[s][key]) for s in by_src}
                if "text" in cell and "speech" in cell and None not in (cell["text"], cell["speech"]):
                    cell["gap_text_minus_speech"] = cell["text"] - cell["speech"]
                    cell["mean_text_speech"] = (cell["text"] + cell["speech"]) / 2
                tasks[f"{key}/{lang}"] = cell
        out = {
            "mcif": "short_mixedprompt",
            "model": self.model,
            "note": self.note,
            "metrics": tasks,
            "reports": per,
            "stats": None if self.stats is None else json.loads(Path(self.stats.get_path()).read_text()),
            # McifEvalJob labels the resegmenter "python drop-in" whenever it uses its fallback file name, which
            # McifMwerSegmenter fills with the original binary (its docstring); this is what actually ran
            "mwer_segmenter": f"RWTH mwerSegmenter i686 binary ({MWER_URL}, tarball sha256 {MWER_SHA256})",
        }
        Path(self.out_summary.get_path()).write_text(json.dumps(out, indent=2, ensure_ascii=False))


def mcif_eval_venv():
    from speech_llm.full_duplex.sis_recipe.doriank.venvs import mcif_eval_venv as _v

    return _v()


def mcif_eval_python() -> tk.Path:
    """The scorer venv's ``bin/python`` as a path. ``McifEvalJob`` runs ``<dir of python_exe>/mcif_eval``, so it needs
    the interpreter's own path: the venv's ``out_python_path`` is a Variable, whose ``get_path()`` is the file holding
    the path (``output/venv_python_path``), not the interpreter."""
    return mcif_eval_venv().creator.out_env_path.join_right("bin/python")


def _mcif_data():
    """The prefix-LM setup's MCIF data job (short track) and its references."""
    from speech_llm.prefix_lm.sis_recipe.data.mcif import get_mcif_hf_ogg

    return get_mcif_hf_ogg("short")


def mcif_score(hyps: dict, *, prefix: str) -> dict:
    """``McifEvalJob`` (the prefix-LM setup's official scorer) per ``{lang: hyp dict}``; returns ``{lang: report}``.
    rqmt (not hashed): a GPU job instead of its login-node default (COMET predicts with ``gpus=1``; our login nodes
    have no GPU)."""
    from speech_llm.prefix_lm.sis_recipe.exp2026_09_09_iwslt26_if.eval import McifEvalJob

    data = _mcif_data()
    out = {}
    for lang, h in hyps.items():
        j = McifEvalJob(hyp_text_dict=h, track="short", lang=lang, ref=data.out_refs[lang],
                        python_exe=mcif_eval_python(), mwer_segmenter_root=McifMwerSegmenter().out_root)  # fmt: skip
        j.rqmt = {"gpu": 1, "cpu": 4, "mem": 32, "time": 2}
        j.add_alias(f"{prefix}/{lang}/eval")
        tk.register_output(f"{prefix}/{lang}/report.json", j.out_report)
        out[lang] = j.out_report
    return out


def mcif_duplex_py(
    tag: str,
    *,
    backend,
    venv_python,
    prompted: bool,
    text_from: str,
    note: str,
    seed: int | None = None,
    batch_size: int = 16,
    capture_s: float = 20.0,
    num_shards: int = 2,
    driver_args: tuple = (),
    moshi_checkpoint: tk.Path | None = None,
    checkpoint_step: int | None = None,
    moshi_overlay_kind: str = "lora",
) -> tk.Path:
    """One model on MCIF short (mixed prompts, four languages): clips -> ``SpeechInference`` (knowledge mode, the
    instruction as the driver's per-clip text prompt when ``prompted``) -> transcripts -> hypotheses of both sources
    -> ``McifEvalJob`` per (source, language) -> ``mcif/<tag>/summary.json``. Returns the summary."""
    from speech_llm.full_duplex.sis_recipe.doriank.venvs import speech_annotate_venv

    from .fdb import fdb_asr_venv
    from .knowledge_benchmark import resolve_lora, sharded_knowledge_inference
    from .speech_backends import offline_routing_kwargs

    assert backend.offline_module and backend.server_hf_repo is None, f"{tag}: MCIF runs the offline drivers only"
    # base Moshi's driver runs every lane to its batch's longest clip unless trimmed: a reply window must not depend
    # on the batch neighbours (review 2026-11-30)
    from .common import full_name

    assert (
        full_name(backend.offline_module) != "speech_llm.full_duplex.internal_models.moshi.offline_inference"
        or "--trim_to_input" in driver_args
    ), tag
    data = _mcif_data()
    clips = McifDuplexClips(dataset=data.out_dirs["mixedprompt"], prompted=prompted)
    tk.register_output(f"mcif/clips_{'prompted' if prompted else 'audio'}/items.json", clips.out_items)
    lora_weights, lora_config = resolve_lora(moshi_checkpoint, checkpoint_step, moshi_overlay_kind)
    extra = (*backend.offline_extra_args, *driver_args, "--text_trace",
             *(("--clip_prompts", clips.out_prompts) if prompted else ()))  # fmt: skip
    replies = sharded_knowledge_inference(
        num_shards=num_shards, rqmt_override=backend.rqmt_override, venv_python_path=venv_python,
        in_dir=clips.out_clips, storage="hf", seed=seed, batch_size=batch_size, capture_s=capture_s,
        lora_weights=lora_weights, lora_config=lora_config, **offline_routing_kwargs(backend),
        offline_extra_args=extra, extra_inputs=backend.extra_inputs,
    )  # fmt: skip
    tk.register_output(f"mcif/{tag}/replies", replies)
    tr = McifDuplexTranscribe(replies=replies, items=clips.out_items, parakeet_python=fdb_asr_venv(),
                              annotate_python=speech_annotate_venv())  # fmt: skip
    tr.add_alias(f"mcif/{tag}/transcribe")
    hy = McifDuplexHyps(items=clips.out_items, replies=replies, transcripts=tr.out_transcripts, text_from=text_from)
    tk.register_output(f"mcif/{tag}/hyps_stats.json", hy.out_stats)
    reports = {s: mcif_score({lang: hy.out_hyps[(s, lang)] for lang in MCIF_LANGS}, prefix=f"mcif/{tag}/{s}")
               for s in SOURCES}  # fmt: skip
    sm = McifDuplexSummary(reports=reports, model=tag, note=note, stats=hy.out_stats)
    sm.add_alias(f"mcif/{tag}/summary")
    tk.register_output(f"mcif/{tag}/summary.json", sm.out_summary)
    return sm.out_summary


def mcif_published_anchor_py(tag: str, *, subdir: str, name: str, note: str) -> tk.Path:
    """An anchor's published mcif-repo outputs (mixed prompts) scored with the same ``McifEvalJob``."""
    pub = McifPublishedOutputs(subdir=subdir, name=name)
    reports = {"text": mcif_score(dict(pub.out_hyps), prefix=f"mcif/{tag}/text")}
    sm = McifDuplexSummary(reports=reports, model=tag, note=note)
    sm.add_alias(f"mcif/{tag}/summary")
    tk.register_output(f"mcif/{tag}/summary.json", sm.out_summary)
    return sm.out_summary

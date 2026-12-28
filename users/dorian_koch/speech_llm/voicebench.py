"""VoiceBench integration — faithful spoken-QA / knowledge eval for all our speech LLMs.

VoiceBench (https://github.com/MatthewCYM/VoiceBench) is a standard, leaderboard-comparable spoken
instruction/QA benchmark. We use its **own repo + datasets + scorers VERBATIM** — the authoritative,
trust-critical parts — and add only the inference glue that is inherently ours (our speech-out models):

  theirs (unchanged):  hlt-lab/voicebench datasets + src/evaluator/* + api_judge.py  (pinned commit)
  ours (thin):         materialize prompt audio -> our SpeechInference reply -> ASR-of-reply -> their JSONL

Nothing from their repo is reimplemented or copied into our tree; `VoiceBenchScore` imports/executes their
code. The rule-based subsets (mcq -> mmsu/openbookqa, ifeval, harm -> advbench, bbh) are torch-free and
deterministic -> 100% faithful. Only the open-ended subsets (open/qa) use the LLM judge: upstream's gpt-4o-mini
(OpenAI's own API), an OpenAI-compatible endpoint (``judge_base_url``, with ``judge_model`` naming the model it
serves), or a ``local_judge_model`` served by vLLM. Their `api_judge.py` asks for `gpt-4o-mini` by name and stays
byte-verbatim, so the other judges answer to that alias. Any judge but OpenAI's gpt-4o-mini is a deviation: its scores
are not leaderboard-comparable, so its name is in the job hash, in ``summary.json`` (``judge_model``; a judged summary
without the key predates it and was graded by OpenAI's gpt-4o-mini) and in the registered output root
(``voicebench-judge_<model>/...``, see ``output_name``). Rule-based subsets ignore the judge: their score job and
output name are the same whichever judge the call names.

Response columns: ``asr`` (ASR of the reply audio, faster-whisper; every backend) and, with ``monologue``,
``text`` (the model's own text stream, the ``<i>.txt`` / monologue sidecar its driver writes; ``asr=False``: this
column alone). VoiceBench grades
text responses (its paper; src/models/moshi.py reads Moshi's inner monologue), so ``text`` is upstream's protocol
and ``asr`` a documented deviation. ``openai_judge`` grades the judged subsets of every column by upstream's judge
as well (:class:`VoiceBenchColumn`), from the same response files.

Usage (from synthetic_train_data.py):
    from .voicebench import voicebench_all_py
    voicebench_all_py(models={"moshi_base": MOSHI_BACKEND, "moshi_rl_ckpt1400": ...}, subsets=("openbookqa", "mmsu"))
"""

import contextlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import ClassVar, NamedTuple
from urllib.parse import quote

from sisyphus import Job, Task, tk

from .common import (
    MarkerProgress,
    merge_jsonl_parts,
    run_worker_script,
    run_worker_script_per_gpu,
    vllm_server,
    write_progress,
)
from .knowledge_benchmark import (
    resolve_lora,
    resolve_personaplex_weights,
    sharded_knowledge_inference,
)
from .lib.clip_store import open_clips, write_clips
from .speech_backends import MOSHI_BACKEND, offline_routing_kwargs
from .hashing.label_free_hash import label_free_hash

# Pinned upstream commit — reproducibility contract. Bumping this re-hashes the whole chain (intended).
VOICEBENCH_REPO = "https://github.com/MatthewCYM/VoiceBench.git"
VOICEBENCH_COMMIT = "d9c570e3f5c637dbc2001716f1543395330b26a1"

# subset -> (their evaluator name, needs the LLM judge, hf split). Mirrors their README's evaluator table.
# Rule-based (needs_judge=False) subsets are fully faithful; only open/qa call the judge.
SUBSET_SPEC = {
    "openbookqa": ("mcq", False, "test"),
    "mmsu": ("mcq", False, "test"),
    "ifeval": ("ifeval", False, "test"),
    "bbh": ("bbh", False, "test"),
    "advbench": ("harm", False, "test"),
    "commoneval": ("open", True, "test"),
    "wildvoice": ("open", True, "test"),
    "alpacaeval": ("open", True, "test"),
    "alpacaeval_full": ("open", True, "test"),
    "sd-qa": ("qa", True, "usa"),  # sd-qa uses region-code splits; 'usa' is the English default
}

# Knowledge-focused default subset set (all rule-based -> zero judge dependency, fully reproducible).
KNOWLEDGE_SUBSETS = ("openbookqa", "mmsu", "bbh", "ifeval")
# Open-ended, QA, and safety subsets (open/qa use the local vLLM judge; advbench is rule-based).
OPEN_SUBSETS = ("alpacaeval", "commoneval", "sd-qa", "advbench")
# Full 8-subset standard suite (~6,346 items total) for single-shot packed runs.
ALL_SUBSETS = (*OPEN_SUBSETS, *KNOWLEDGE_SUBSETS)

#: The judge model their ``api_judge.py`` calls (hard-coded there); a local judge is served under this alias.
UPSTREAM_JUDGE = "gpt-4o-mini"
_SCORE_RUNNER = Path(__file__).resolve().parent / "workers" / "eval" / "voicebench_score_runner.py"
#: A score job's judge arguments as for upstream's judge: a job without a judged subset hashes with these.
_NO_JUDGE = {"judge_base_url": None, "judge_model": UPSTREAM_JUDGE, "local_judge_model": None, "endpoint_model": None}


def judge_name(judge_base_url: str | None, local_judge_model: str | None, endpoint_model: str | None = None) -> str:
    """The model that grades the judged subsets: the model behind ``judge_base_url`` (``endpoint_model``, required),
    else the local vLLM judge, else upstream's (OpenAI's API)."""
    if judge_base_url:
        if not endpoint_model or endpoint_model == UPSTREAM_JUDGE:
            raise ValueError(
                f"judge_base_url={judge_base_url!r} needs judge_model naming the model it serves (not "
                f"{UPSTREAM_JUDGE!r}: only OpenAI's own API counts as upstream's judge)"
            )
        return endpoint_model
    return local_judge_model or UPSTREAM_JUDGE


class _Judge(NamedTuple):
    """A score job's judge arguments (``VoiceBenchScore``); all None = upstream's (OpenAI's gpt-4o-mini)."""

    base_url: str | None = None
    local_model: str | None = None
    endpoint_model: str | None = None

    @property
    def name(self) -> str:
        return judge_name(self.base_url, self.local_model, self.endpoint_model)


class VoiceBenchColumn(NamedTuple):
    """One graded column of a model."""

    #: ``asr`` (ASR of the reply audio) or ``text`` (the model's text stream: upstream's protocol)
    responses: str
    #: the model that graded its judged subsets (:func:`judge_name`)
    judge: str
    #: ``{subset: summary.json}``; a column of a second judge holds only the judged subsets
    summaries: dict[str, tk.Path]


def _judge_dirname(judge: str) -> str:
    """Filesystem-safe, injective directory name for a judge model id: percent-encoding (``/`` becomes ``%2F``,
    case is kept), so two endpoints serving ``org-a/model`` and ``org-b/model`` never share a root."""
    if not judge:
        raise ValueError("empty judge model id")
    return quote(judge, safe="")


def output_name(
    tag: str, subset: str, kind: str, *, judge: str = UPSTREAM_JUDGE, packed_key: str | None = None, judged=None
) -> str:
    """Registered output name ``<root>/<tag>[/packed_<key>]/<subset>/<kind>``.

    ``root`` is ``voicebench``, or ``voicebench-judge_<model>`` (``/`` as ``%2F``) for the
    ``summary`` of a score job with a judged subset (``judged``, default: ``subset`` is judged) graded by a judge
    other than upstream's (not leaderboard-comparable). Packed mode adds its own level, so a tag run in both
    modes never registers one name twice.
    """
    judged = SUBSET_SPEC[subset][1] if judged is None else judged
    root = "voicebench"
    if kind == "summary" and judged and judge != UPSTREAM_JUDGE:
        root = f"voicebench-judge_{_judge_dirname(judge)}"
    level = f"/packed_{packed_key}" if packed_key else ""
    return f"{root}/{tag}{level}/{subset}/{kind}"


@contextlib.contextmanager
def _judge_endpoint(judge_base_url: str | None, local_judge_model: str | None, served_name: str):
    """Base URL for their ``api_judge.py``: ``judge_base_url``, a local vLLM judge served as ``served_name``, or None
    (the OpenAI default from the environment)."""
    if not judge_base_url and not local_judge_model and not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(f"upstream's judge (OpenAI {UPSTREAM_JUDGE}) needs OPENAI_API_KEY in the job's environment")
    if judge_base_url or not local_judge_model:
        yield judge_base_url
        return
    with vllm_server(local_judge_model, max_model_len=8192, extra_args=["--served-model-name", served_name]) as url:
        yield url


def _run_score(job: Job, *, responses: str, subset: str, out_summary: str, judge_url: str | None) -> None:
    """Run ``voicebench_score_runner.py`` (their evaluator; their judge first for open/qa) on one subset."""
    evaluator, needs_judge, _ = SUBSET_SPEC[subset]
    args = ["--repo", job.repo.get(), "--responses", responses, "--evaluator", evaluator, "--out_summary", out_summary]
    if needs_judge:
        args += [
            "--run_judge",
            "--judge_model",
            judge_name(job.judge_base_url, job.local_judge_model, job.endpoint_model),
        ]
        if judge_url:
            args += ["--judge_base_url", judge_url]
    run_worker_script(
        job.venv_python_path.get(),
        _SCORE_RUNNER,
        args,
        log_label=f"VoiceBench score [{subset}/{evaluator}]",
        with_hf_home=False,
    )


class VoiceBenchClone(Job):
    """Clone the upstream VoiceBench repo pinned at a fixed commit (durable, reproducible)."""

    def __init__(self, *, repo_url: str = VOICEBENCH_REPO, commit: str = VOICEBENCH_COMMIT):
        self.repo_url = repo_url
        self.commit = commit
        self.out_repo = self.output_path("VoiceBench", directory=True)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        dst = self.out_repo.get()
        # a failed earlier attempt leaves a partial clone: git refuses a non-empty dir, so start from an empty one
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst)
        subprocess.run(["git", "clone", self.repo_url, dst], check=True)
        subprocess.run(["git", "-C", dst, "checkout", self.commit], check=True)


class VoiceBenchData(Job):
    """Materialize one VoiceBench subset: `{i}.wav` prompt audio (16 kHz, dataset order) + the non-audio
    columns as an HF dataset (`out_ref`, index-aligned) carrying every field the scorers need
    (`prompt`, `reference`, ifeval kwargs, ...). Loaded exactly as their main.py (`hlt-lab/voicebench`)."""

    def __init__(self, *, venv_python_path: tk.AbstractPath, subset: str, split: str = "test"):
        self.venv_python_path = venv_python_path
        self.subset = subset
        self.split = split
        self.out_dir = self.output_path("prompts", directory=True)
        self.out_ref = self.output_path("ref_ds", directory=True)
        self.rqmt = {"cpu": 2, "mem": 16, "time": 4}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        script_path = Path(__file__).resolve().parent / "workers" / "eval" / "voicebench_data.py"
        run_worker_script(
            self.venv_python_path.get(),
            script_path,
            [
                "--subset",
                self.subset,
                "--split",
                self.split,
                "--out_dir",
                self.out_dir.get(),
                "--out_ref",
                self.out_ref.get(),
            ],
            log_label=f"VoiceBench data [{self.subset}]",
            with_hf_home=True,
        )


def _run_voicebench_responses_worker(
    *,
    venv_python: str,
    in_dir: str,
    ref_ds: str,
    out_jsonl: str,
    whisper_model: str,
    log_label: str,
    extra_args: tuple[str, ...] = (),
) -> int:
    """Run ``voicebench_responses.py`` with per-GPU fan-out and index-order merge."""
    script_path = Path(__file__).resolve().parent / "workers" / "eval" / "voicebench_responses.py"

    def args_for(k, n):
        return [
            "--in_dir",
            in_dir,
            "--ref_ds",
            ref_ds,
            "--out_jsonl",
            out_jsonl if n == 1 else f"{out_jsonl}.part{k}",
            "--model_size",
            whisper_model,
            *extra_args,
            *(["--shard", k, "--num_shards", n] if n > 1 else []),
        ]

    n = run_worker_script_per_gpu(
        venv_python,
        script_path,
        args_for,
        log_label=log_label,
        with_hf_home=False,
    )
    if n > 1:
        parts = [f"{out_jsonl}.part{k}" for k in range(n)]
        merge_jsonl_parts(out_jsonl, parts)
        for p in parts:
            os.remove(p)
            os.remove(p + ".idx")
    return n


def _written_name(job: Job, suffix: str) -> str | None:
    """The response file ending in ``suffix`` that a run of ``job`` already wrote (under any tag), else None."""
    from sisyphus import global_settings as gs

    out = job._sis_path(gs.JOB_OUTPUT)
    names = sorted(n for n in os.listdir(out) if n.endswith(suffix)) if os.path.isdir(out) else []
    if len(names) > 1:
        raise RuntimeError(f"{out}: {len(names)} response files {names}, expected at most one")
    return names[0] if names else None


class VoiceBenchResponses(Job):
    """ASR-transcribe our model's reply wavs and assemble VoiceBench's response JSONL schema
    (`{**non_audio_fields, 'response': transcript}`), index-aligned to `out_ref`. Reuses the same
    faster-whisper + Silero-VAD approach as our WhisperTranscription."""

    def __init__(
        self,
        *,
        venv_python_path: tk.AbstractPath,
        in_dir: tk.Path,
        ref_ds: tk.Path,
        model_tag: str,
        subset: str,
        whisper_model: str = "large-v3-turbo",
    ):
        self.venv_python_path = venv_python_path
        self.in_dir = in_dir
        self.ref_ds = ref_ds
        self.model_tag = model_tag
        self.subset = subset
        self.whisper_model = whisper_model
        # Their filename convention: {model}-{data}-{split}-{modality}.jsonl. The tag is out of the hash: a run written
        # under an older tag keeps its file (a renamed tag would name a file that does not exist)
        suffix = f"-{subset}-test-audio.jsonl"
        self.out_jsonl = self.output_path(_written_name(self, suffix) or f"{model_tag}{suffix}")
        self.rqmt = {"gpu": 1, "cpu": 2, "mem": 8, "time": 0.75}  # p95 15.5m, max 16.0m (n=45)

    @classmethod
    def hash(cls, parsed_args):
        """The model tag is not hashed for a new job (``label_free_hash``)."""
        return label_free_hash(
            cls,
            parsed_args,
            canon=lambda a: {k: v for k, v in a.items() if k != "model_tag"},
            base_hash=lambda a: super(VoiceBenchResponses, cls).hash(a),
            labels=lambda a: a["model_tag"],
        )

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """Replies done / replies, summed over the per-GPU workers (their ``progress.json``)."""
        from .common import job_progress_fraction

        return job_progress_fraction(self)

    def run(self):
        _run_voicebench_responses_worker(
            venv_python=self.venv_python_path.get(),
            in_dir=self.in_dir.get(),
            ref_ds=self.ref_ds.get(),
            out_jsonl=self.out_jsonl.get(),
            whisper_model=self.whisper_model,
            log_label=f"VoiceBench responses [{self.model_tag}/{self.subset}]",
        )


class VoiceBenchScore(Job):
    """Run VoiceBench's OWN scorers (verbatim) on our response JSONL -> per-subset score + summary.json.

    open/qa subsets: first run their `api_judge.py` (judge endpoint via env, see ``_judge_endpoint``), then their
    evaluator. Rule-based subsets: their evaluator directly. In all cases the scoring logic is theirs,
    imported/executed unchanged (`voicebench_score_runner.py` imports `src.evaluator.evaluator_mapping`).

    ``local_judge_model`` / ``endpoint_model`` (the model behind ``judge_base_url``) are hashed whenever set
    (sisyphus drops them only at None), so another judge never shares a job with upstream's. A rule-based subset
    hashes as for upstream's judge (``hash``): one job whichever judge the call names."""

    __sis_hash_exclude__: ClassVar[dict] = {"local_judge_model": None, "endpoint_model": None}

    def __init__(
        self,
        *,
        venv_python_path: tk.AbstractPath,
        repo: tk.Path,
        responses: tk.Path,
        subset: str,
        judge_base_url: str | None = None,
        judge_model: str = "gpt-4o-mini",
        local_judge_model: str | None = None,
        endpoint_model: str | None = None,
    ):
        self.venv_python_path = venv_python_path
        self.repo = repo
        self.responses = responses
        self.subset = subset
        self.evaluator, self.needs_judge, _ = SUBSET_SPEC[subset]
        self.judge_base_url = judge_base_url if self.needs_judge else None
        self.judge_model = judge_model
        self.local_judge_model = local_judge_model if self.needs_judge else None
        self.endpoint_model = endpoint_model if self.needs_judge else None
        judge_name(self.judge_base_url, self.local_judge_model, self.endpoint_model)  # refuses an unnamed endpoint
        self.out_summary = self.output_path("summary.json")
        if self.needs_judge and not self.judge_base_url and self.local_judge_model:
            self.rqmt = {"cpu": 4, "mem": 24, "gpu": 1, "gpu_mem_gb": 80, "time": 0.5}  # p95 4.9m, max 5.6m
        else:
            self.rqmt = {"cpu": 4, "mem": 8, "time": 4}

    @classmethod
    def hash(cls, parsed_args):
        """A rule-based subset hashes as for upstream's judge (``_NO_JUDGE``)."""
        d = dict(**parsed_args)
        if not SUBSET_SPEC[d["subset"]][1]:
            d.update(_NO_JUDGE)
        return super().hash(d)

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        endpoint = (
            _judge_endpoint(self.judge_base_url, self.local_judge_model, self.judge_model)
            if self.needs_judge
            else contextlib.nullcontext(None)
        )
        with endpoint as url:
            _run_score(
                self,
                responses=self.responses.get(),
                subset=self.subset,
                out_summary=self.out_summary.get(),
                judge_url=url,
            )


def _inference_out_dir(
    *,
    speech_backend,
    prompts_dir,
    tag,
    lora_weights,
    lora_config,
    ref_ds,
    code_version,
    batch_size,
    num_shards: int | None = None,
    storage: str | None = None,
    min_time_h: int | None = None,
):
    """Backend -> reply-wav dir, mirroring knowledge_benchmark_py's SpeechInference plumbing."""
    from speech_llm.full_duplex.sis_recipe.doriank.venvs import moshi_venv

    inference_venv = speech_backend.inference_venv() if speech_backend.inference_venv else moshi_venv()
    single = speech_backend.single_shard
    if single:
        batch_size = 1
    _bs_kw = {} if batch_size is None else {"batch_size": batch_size}
    _oracle_kw = {"oracle_dataset": ref_ds} if speech_backend.needs_oracle_dataset else {}
    _storage_kw = {} if storage is None else {"storage": storage}
    resolved_shards = 1 if single else (2 if num_shards is None else num_shards)
    rqmt_override = speech_backend.rqmt_override
    if min_time_h is not None:
        rqmt_override = {**(rqmt_override or {}), "time": max((rqmt_override or {}).get("time", 0), min_time_h)}
    return sharded_knowledge_inference(
        num_shards=resolved_shards,
        venv_python_path=inference_venv,
        **_bs_kw,
        **_oracle_kw,
        **_storage_kw,
        in_dir=prompts_dir,
        lora_weights=lora_weights,
        lora_config=lora_config,
        **offline_routing_kwargs(speech_backend),
        offline_extra_args=speech_backend.offline_extra_args,
        server=speech_backend.server,
        file_client=speech_backend.file_client,
        ws_url=speech_backend.ws_url,
        cloud_api=speech_backend.cloud_api,
        retrieval_llm=speech_backend.retrieval_llm,
        rqmt_override=rqmt_override,
        code_version=code_version,
    )


class VoiceBenchMonologueResponses(Job):
    """Assemble VoiceBench's response JSONL from the model's INNER-MONOLOGUE TEXT (`<i>.txt` dumped by
    moshi_engine.run_pairs, or the clip store's monologue column) as the `response`, instead of ASR-of-reply --
    matches the VoiceBench PAPER protocol ("assess text responses, not speech transcription")
    + official src/models/moshi.py.
    Same schema as VoiceBenchResponses ({**non_audio_fields, 'response': text}), index-aligned to out_ref.
    Light CPU mini_task (no GPU / no ASR). Needs a driver that writes the monologue (``ReplyProtocol.monologue``;
    PersonaPlex's only with ``--monologue``): a reply dir without any fails."""

    def __init__(self, *, in_dir: tk.Path, ref_ds: tk.Path, model_tag: str, subset: str):
        self.in_dir = in_dir
        self.ref_ds = ref_ds
        self.model_tag = model_tag
        self.subset = subset
        self.out_jsonl = self.output_path("responses.jsonl")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import json
        from datasets import load_from_disk

        ref = load_from_disk(self.ref_ds.get())
        clips = open_clips(self.in_dir.get())  # either layout: <i>.txt files or the store's monologue column
        n = empty = 0
        with open(self.out_jsonl.get(), "w") as f:
            for i, ex in enumerate(ref):
                try:
                    mono = (clips.sidecar(i, "monologue") or "").strip()
                except KeyError:  # arrow store without a row i
                    mono = ""
                if not mono:
                    empty += 1
                row = {k: ex[k] for k in ex}
                row["response"] = mono
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
        print(f"[vb-monologue {self.model_tag}/{self.subset}] {n} rows ({empty} empty)", flush=True)
        if n and empty == n:
            raise RuntimeError(f"{self.in_dir.get()}: no clip has a text response (the driver wrote no monologue)")


class VoiceBenchPackedData(Job):
    """Materialize multiple VoiceBench subsets into ONE arrow clip store + per-subset ref_ds manifest.

    ``out_dir``: arrow clip store (16 kHz mono float32, indices 0..total-1 in ``subsets`` order).
    ``out_ref``: dir with ``manifest.json`` (subset slices) and ``<subset>/`` per-subset HF ref datasets.
    """

    def __init__(self, *, venv_python_path: tk.AbstractPath, subsets: tuple[str, ...]):
        self.venv_python_path = venv_python_path
        self.subsets = tuple(subsets)
        assert self.subsets and all(s in SUBSET_SPEC for s in self.subsets), self.subsets
        assert len(set(self.subsets)) == len(self.subsets), f"duplicate subsets: {self.subsets}"
        self.out_dir = self.output_path("prompts", directory=True)
        self.out_ref = self.output_path("ref_ds", directory=True)
        self.rqmt = {"cpu": 2, "mem": 16, "time": 4}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        """Stage each subset via ``voicebench_data.py`` in TMPDIR, then pack into one clip store."""
        import numpy as np
        import soundfile as sf
        from datasets import load_from_disk

        script_path = Path(__file__).resolve().parent / "workers" / "eval" / "voicebench_data.py"
        ref_root = self.out_ref.get()
        os.makedirs(ref_root, exist_ok=True)
        stage = tempfile.mkdtemp(prefix="vb_packed_", dir=os.environ.get("TMPDIR") or None)
        try:
            slices = []
            offset = 0
            for subset in self.subsets:
                _, _, split = SUBSET_SPEC[subset]
                stage_prompts = os.path.join(stage, subset)
                sub_ref = os.path.join(ref_root, subset)
                run_worker_script(
                    self.venv_python_path.get(),
                    script_path,
                    ["--subset", subset, "--split", split, "--out_dir", stage_prompts, "--out_ref", sub_ref],
                    log_label=f"VoiceBench packed data [{subset}]",
                    with_hf_home=True,
                )
                count = len(load_from_disk(sub_ref))
                slices.append({"subset": subset, "split": split, "start": offset, "count": count})
                offset += count

            def _iter_clips():
                for entry in slices:
                    stage_prompts = os.path.join(stage, entry["subset"])
                    start = entry["start"]
                    for local_i in range(entry["count"]):
                        wav_path = os.path.join(stage_prompts, f"{local_i}.wav")
                        audio, sr = sf.read(wav_path, dtype="float32")
                        yield start + local_i, np.asarray(audio, dtype=np.float32), int(sr)

            write_clips(self.out_dir.get(), _iter_clips())
            manifest = {"subsets": slices, "total": offset}
            with open(os.path.join(ref_root, "manifest.json"), "w") as f:
                json.dump(manifest, f, indent=2)
            counts = {e["subset"]: e["count"] for e in slices}
            print(f"[voicebench-packed-data] {offset} prompts across {len(slices)} subsets: {counts}", flush=True)
        finally:
            shutil.rmtree(stage, ignore_errors=True)


class VoiceBenchPackedResponses(Job):
    """ASR-transcribe one packed reply clip store once with Whisper and split into per-subset JSONLs."""

    def __init__(
        self,
        *,
        venv_python_path: tk.AbstractPath,
        in_dir: tk.Path,
        ref_ds: tk.Path,
        subsets: tuple[str, ...],
        whisper_model: str = "large-v3-turbo",
    ):
        self.venv_python_path = venv_python_path
        self.in_dir = in_dir
        self.ref_ds = ref_ds
        self.subsets = tuple(subsets)
        assert self.subsets and all(s in SUBSET_SPEC for s in self.subsets), self.subsets
        self.whisper_model = whisper_model
        # Unhashed log label (set by caller after construction so tag renames never re-hash).
        self.model_tag = ""
        self.out_jsonls = {s: self.output_path(f"{s}_responses.jsonl") for s in self.subsets}
        self.rqmt = {"gpu": 1, "cpu": 2, "mem": 8, "time": 4}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """Replies done / replies, summed over the per-GPU workers (their ``progress.json``)."""
        from .common import job_progress_fraction

        return job_progress_fraction(self)

    def run(self):
        """Run Whisper once over the packed replies and split lines into per-subset JSONLs."""
        combined = os.path.join(os.getcwd(), "_packed_responses.jsonl")
        label = self.model_tag or "packed"
        try:
            _run_voicebench_responses_worker(
                venv_python=self.venv_python_path.get(),
                in_dir=self.in_dir.get(),
                ref_ds=self.ref_ds.get(),
                out_jsonl=combined,
                whisper_model=self.whisper_model,
                log_label=f"VoiceBench packed responses [{label}]",
                extra_args=("--packed",),
            )
            counts = {s: 0 for s in self.subsets}
            with contextlib.ExitStack() as stack:
                handles = {s: stack.enter_context(open(p.get(), "w")) for s, p in self.out_jsonls.items()}
                with open(combined) as src:
                    for line in src:
                        if not line.strip():
                            continue
                        subset, record_line = json.loads(line)
                        if subset not in handles:
                            raise RuntimeError(f"unexpected subset {subset!r} in packed responses")
                        handles[subset].write(record_line + "\n")
                        counts[subset] += 1
            print(f"[vb-packed-responses {label}] wrote {counts}", flush=True)
        finally:
            for path in (combined, combined + ".idx"):
                with contextlib.suppress(OSError):
                    os.remove(path)


class VoiceBenchPackedMonologueResponses(Job):
    """Split inner-monologue text from one packed reply store into per-subset response JSONLs (mini_task)."""

    def __init__(self, *, in_dir: tk.Path, ref_ds: tk.Path, subsets: tuple[str, ...]):
        self.in_dir = in_dir
        self.ref_ds = ref_ds
        self.subsets = tuple(subsets)
        assert self.subsets and all(s in SUBSET_SPEC for s in self.subsets), self.subsets
        self.model_tag = ""
        self.out_jsonls = {s: self.output_path(f"{s}_responses.jsonl") for s in self.subsets}

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        """Read packed monologue sidecars and emit byte-compatible per-subset JSONLs."""
        from datasets import load_from_disk

        ref_root = self.ref_ds.get()
        with open(os.path.join(ref_root, "manifest.json")) as f:
            manifest = json.load(f)
        clips = open_clips(self.in_dir.get())
        label = self.model_tag or "packed"
        for entry in manifest["subsets"]:
            subset, start, count = entry["subset"], int(entry["start"]), int(entry["count"])
            if subset not in self.out_jsonls:
                continue
            sub_ref = load_from_disk(os.path.join(ref_root, subset))
            if len(sub_ref) != count:
                raise RuntimeError(f"packed ref_ds {subset}: manifest count {count} != dataset len {len(sub_ref)}")
            n = empty = 0
            with open(self.out_jsonls[subset].get(), "w") as out:
                for local_i, ex in enumerate(sub_ref):
                    try:
                        mono = (clips.sidecar(start + local_i, "monologue") or "").strip()
                    except KeyError:
                        mono = ""
                    if not mono:
                        empty += 1
                    row = {k: ex[k] for k in ex}
                    row["response"] = mono
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
            print(f"[vb-packed-monologue {label}/{subset}] {n} rows ({empty} empty)", flush=True)
            if n and empty == n:
                raise RuntimeError(f"{self.in_dir.get()}: no {subset} clip has a text response (no monologue)")


class VoiceBenchPackedScore(MarkerProgress, Job):
    """Score multiple VoiceBench subsets in ONE job, booting the local vLLM judge at most once.

    Judge arguments as in ``VoiceBenchScore``; a job without a judged subset hashes as for upstream's judge."""

    __sis_hash_exclude__: ClassVar[dict] = {"endpoint_model": None}

    def __init__(
        self,
        *,
        venv_python_path: tk.AbstractPath,
        repo: tk.Path,
        responses_by_subset: dict[str, tk.Path],
        judge_base_url: str | None = None,
        judge_model: str = "gpt-4o-mini",
        local_judge_model: str | None = None,
        endpoint_model: str | None = None,
    ):
        """``judge_model``: the alias a local judge is served as; ``endpoint_model``: the model behind
        ``judge_base_url`` (required with it). Judge arguments are dropped unless a subset is judged."""
        assert responses_by_subset and all(s in SUBSET_SPEC for s in responses_by_subset), list(responses_by_subset)
        self.venv_python_path = venv_python_path
        self.repo = repo
        self.responses_by_subset = dict(responses_by_subset)
        self.judge_model = judge_model
        self.any_needs_judge = any(SUBSET_SPEC[s][1] for s in self.responses_by_subset)
        self.judge_base_url = judge_base_url if self.any_needs_judge else None
        self.local_judge_model = local_judge_model if self.any_needs_judge else None
        self.endpoint_model = endpoint_model if self.any_needs_judge else None
        judge_name(self.judge_base_url, self.local_judge_model, self.endpoint_model)  # refuses an unnamed endpoint
        self.out_summaries = {s: self.output_path(f"{s}_summary.json") for s in self.responses_by_subset}
        if self.any_needs_judge and not self.judge_base_url and self.local_judge_model:
            self.rqmt = {"cpu": 4, "mem": 24, "gpu": 1, "gpu_mem_gb": 80, "time": 4}
        else:
            self.rqmt = {"cpu": 4, "mem": 8, "time": 4}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    @classmethod
    def hash(cls, parsed_args):
        """Without a judged subset, hashes as for upstream's judge (``_NO_JUDGE``)."""
        d = dict(**parsed_args)
        if not any(SUBSET_SPEC[s][1] for s in d["responses_by_subset"]):
            d.update(_NO_JUDGE)
        return super().hash(d)

    def _score_subset(self, subset: str, judge_url: str | None) -> None:
        _run_score(
            self,
            responses=self.responses_by_subset[subset].get(),
            subset=subset,
            out_summary=self.out_summaries[subset].get(),
            judge_url=judge_url,
        )

    def run(self):
        """Run rule-based subsets directly, then every judged subset under ONE judge endpoint (vLLM booted once)."""
        rule_subsets = [s for s in self.responses_by_subset if not SUBSET_SPEC[s][1]]
        judged_subsets = [s for s in self.responses_by_subset if SUBSET_SPEC[s][1]]
        n = len(self.responses_by_subset)
        write_progress(0, n)
        for k, subset in enumerate(rule_subsets, 1):
            self._score_subset(subset, None)
            write_progress(k, n)
        if judged_subsets:
            endpoint = _judge_endpoint(self.judge_base_url, self.local_judge_model, self.judge_model)
            with endpoint as url:
                for k, subset in enumerate(judged_subsets, len(rule_subsets) + 1):
                    self._score_subset(subset, url)
                    write_progress(k, n)


def _score_venv(subsets: tuple[str, ...]) -> tk.Path:
    """The scorers' venv: the qa evaluator (PEDANT) needs its classifier baked in (``voicebench_qa_venv``)."""
    from speech_llm.full_duplex.sis_recipe.doriank.venvs import voicebench_qa_venv, voicebench_venv

    return voicebench_qa_venv() if any(SUBSET_SPEC[s][0] == "qa" for s in subsets) else voicebench_venv()


def _voicebench_packed_py(
    *,
    tag: str,
    speech_backend,
    subsets: tuple[str, ...],
    repo: tk.Path,
    lora_weights: tk.Path | None,
    lora_config: tk.Path | None,
    whisper_model: str,
    judge_base_url: str | None,
    judge_model: str | None,
    local_judge_model: str | None,
    code_version: int,
    batch_size: int | None,
    monologue: bool,
    num_shards: int | None,
    whisper_venv,
) -> list[VoiceBenchColumn]:
    """Packed multi-subset VoiceBench pipeline: 1 data + 1 inference + 1 ASR + 1 score job (per column)."""
    assert not speech_backend.needs_oracle_dataset, "packed VoiceBench does not support oracle_dataset backends"
    subsets = tuple(subsets)
    pack_key = "_".join(subsets)

    data = VoiceBenchPackedData(venv_python_path=whisper_venv(), subsets=subsets)
    tk.register_output(f"voicebench/data/packed/{pack_key}/prompts", data.out_dir)

    reply_dir = _inference_out_dir(
        speech_backend=speech_backend,
        prompts_dir=data.out_dir,
        tag=tag,
        lora_weights=lora_weights,
        lora_config=lora_config,
        ref_ds=data.out_ref,
        code_version=code_version,
        batch_size=batch_size,
        num_shards=1 if num_shards is None else num_shards,
        storage="hf",
        min_time_h=4,
    )
    tk.register_output(f"voicebench/{tag}/packed_{pack_key}/reply", reply_dir)

    resp_job = VoiceBenchPackedResponses(
        venv_python_path=whisper_venv(),
        in_dir=reply_dir,
        ref_ds=data.out_ref,
        subsets=subsets,
        whisper_model=whisper_model,
    )
    resp_job.model_tag = tag
    judge = judge_name(judge_base_url, local_judge_model, judge_model)
    judged = any(SUBSET_SPEC[s][1] for s in subsets)
    for subset, resp_path in resp_job.out_jsonls.items():
        tk.register_output(output_name(tag, subset, "responses", packed_key=pack_key), resp_path)

    score_job = VoiceBenchPackedScore(
        venv_python_path=_score_venv(subsets),
        repo=repo,
        responses_by_subset=resp_job.out_jsonls,
        judge_base_url=judge_base_url,
        local_judge_model=local_judge_model,
        endpoint_model=judge_model,
    )
    for subset, sum_path in score_job.out_summaries.items():
        tk.register_output(
            output_name(tag, subset, "summary", judge=judge, packed_key=pack_key, judged=judged), sum_path
        )
    columns = [VoiceBenchColumn("asr", judge, dict(score_job.out_summaries))]

    if monologue:
        mono_job = VoiceBenchPackedMonologueResponses(in_dir=reply_dir, ref_ds=data.out_ref, subsets=subsets)
        mono_job.model_tag = tag
        for subset, mresp_path in mono_job.out_jsonls.items():
            tk.register_output(output_name(f"{tag}_monologue", subset, "responses", packed_key=pack_key), mresp_path)
        mono_score = VoiceBenchPackedScore(
            venv_python_path=_score_venv(subsets),
            repo=repo,
            responses_by_subset=mono_job.out_jsonls,
            judge_base_url=judge_base_url,
            local_judge_model=local_judge_model,
            endpoint_model=judge_model,
        )
        for subset, msum_path in mono_score.out_summaries.items():
            name = output_name(f"{tag}_monologue", subset, "summary", judge=judge, packed_key=pack_key, judged=judged)
            tk.register_output(name, msum_path)
        columns.append(VoiceBenchColumn("text", judge, dict(mono_score.out_summaries)))

    return columns


def voicebench_columns_py(
    *,
    tag: str = "moshi_base",
    speech_backend=MOSHI_BACKEND,
    subsets=KNOWLEDGE_SUBSETS,
    moshi_checkpoint: tk.Path | None = None,
    checkpoint_step: int | None = None,
    #: Overlay layout of ``moshi_checkpoint``: "lora" (adapter) or "full" (whole state dict).
    #: Must match the ARM; see resolve_lora. Default keeps existing LoRA hashes.
    moshi_overlay_kind: str = "lora",
    pplex_checkpoint: tk.Path | None = None,
    pplex_step: int | None = None,
    whisper_model: str = "large-v3-turbo",
    judge_base_url: str | None = None,
    #: The model ``judge_base_url`` serves (required with it; it answers to the alias ``gpt-4o-mini``).
    judge_model: str | None = None,
    local_judge_model: str | None = None,
    code_version: int = 1,
    batch_size: int | None = None,
    monologue: bool = False,
    asr: bool = True,
    openai_judge: bool = False,
    packed: bool = False,
    num_shards: int | None = None,
) -> list[VoiceBenchColumn]:
    """Full VoiceBench pipeline for ONE model over `subsets`. Data stages are model-independent
    (shared under `voicebench/data/<subset>`); model stages are namespaced by `tag` (names: ``output_name``).

    :param monologue: also grade the model's text stream (column ``text``, under ``<tag>_monologue``).
    :param asr: False = no ``asr`` column (no ASR job): only the text stream is graded (needs ``monologue``).
    :param openai_judge: also grade every column's judged subsets by upstream's judge (OpenAI gpt-4o-mini, CPU;
        the job needs OPENAI_API_KEY): the same inference and response jobs, only score jobs are added.
    :return: the columns, ASR (if any) under the call's judge first.
    """
    assert asr or monologue, f"{tag}: VoiceBench with neither the asr nor the text column"

    from speech_llm.full_duplex.sis_recipe.doriank.venvs import whisper_venv

    repo = VoiceBenchClone().out_repo
    tk.register_output("voicebench/repo", repo)

    if pplex_checkpoint is not None:
        lora_weights, lora_config = resolve_personaplex_weights(pplex_checkpoint, pplex_step), None
    else:
        lora_weights, lora_config = resolve_lora(moshi_checkpoint, checkpoint_step, moshi_overlay_kind)

    if packed:
        assert not openai_judge, "packed VoiceBench grades with one judge"
        assert asr, "packed VoiceBench always grades the ASR column"
        return _voicebench_packed_py(
            tag=tag,
            speech_backend=speech_backend,
            subsets=subsets,
            repo=repo,
            lora_weights=lora_weights,
            lora_config=lora_config,
            whisper_model=whisper_model,
            judge_base_url=judge_base_url,
            judge_model=judge_model,
            local_judge_model=local_judge_model,
            code_version=code_version,
            batch_size=batch_size,
            monologue=monologue,
            num_shards=num_shards,
            whisper_venv=whisper_venv,
        )

    judges = [_Judge(judge_base_url, local_judge_model, judge_model)]
    if openai_judge and judges[0].name != UPSTREAM_JUDGE:
        judges.append(_Judge())
    columns: dict[tuple[str, str], dict[str, tk.Path]] = {}
    for subset in subsets:
        _, needs_judge, split = SUBSET_SPEC[subset]
        # 1. Data (shared across models)
        data = VoiceBenchData(venv_python_path=whisper_venv(), subset=subset, split=split)
        tk.register_output(f"voicebench/data/{subset}/prompts", data.out_dir)

        # 2. Inference (our model over the prompt wavs)
        reply_dir = _inference_out_dir(
            speech_backend=speech_backend,
            prompts_dir=data.out_dir,
            tag=tag,
            lora_weights=lora_weights,
            lora_config=lora_config,
            ref_ds=data.out_ref,
            code_version=code_version,
            batch_size=batch_size,
            num_shards=num_shards,
        )
        tk.register_output(f"voicebench/{tag}/{subset}/reply", reply_dir)

        # 3. The responses in their JSONL schema: ASR of the reply, and the model's text stream
        responses = {}
        if asr:
            responses["asr"] = VoiceBenchResponses(
                venv_python_path=whisper_venv(),
                in_dir=reply_dir,
                ref_ds=data.out_ref,
                model_tag=tag,
                subset=subset,
                whisper_model=whisper_model,
            ).out_jsonl
            tk.register_output(f"voicebench/{tag}/{subset}/responses", responses["asr"])
        if monologue:
            responses["text"] = VoiceBenchMonologueResponses(
                in_dir=reply_dir, ref_ds=data.out_ref, model_tag=tag, subset=subset
            ).out_jsonl
            tk.register_output(f"voicebench/{tag}_monologue/{subset}/responses", responses["text"])

        # 4. Their scorers (verbatim), per column and judge (a rule-based subset: one job, the first judge's)
        for kind, resp in responses.items():
            col_tag = tag if kind == "asr" else f"{tag}_monologue"
            for judge in judges if needs_judge else judges[:1]:
                score = VoiceBenchScore(
                    venv_python_path=_score_venv((subset,)),
                    repo=repo,
                    responses=resp,
                    subset=subset,
                    judge_base_url=judge.base_url,
                    local_judge_model=judge.local_model,
                    endpoint_model=judge.endpoint_model,
                )
                tk.register_output(output_name(col_tag, subset, "summary", judge=judge.name), score.out_summary)
                columns.setdefault((kind, judge.name), {})[subset] = score.out_summary
    return [VoiceBenchColumn(kind, judge, summaries) for (kind, judge), summaries in columns.items()]


def voicebench_all_py(*, models: dict, subsets=KNOWLEDGE_SUBSETS, **kwargs) -> dict:
    """Run VoiceBench for many models. `models` maps `tag -> speech_backend` (or a dict of
    per-model kwargs for voicebench_columns_py). Returns `{tag: {subset: summary_path}}` of the first column."""
    out = {}
    for tag, spec in models.items():
        if isinstance(spec, dict):
            out[tag] = voicebench_columns_py(tag=tag, subsets=subsets, **{**kwargs, **spec})[0].summaries
        else:
            out[tag] = voicebench_columns_py(tag=tag, speech_backend=spec, subsets=subsets, **kwargs)[0].summaries
    return out

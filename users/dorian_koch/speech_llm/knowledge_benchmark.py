"""
Knowledge benchmark for speech LLMs.

Evaluates a speech LLM's ability to answer factual questions.
Pipeline: HF dataset -> LLM preprocessing -> TTS -> speech LLM -> ASR -> LLM grading.

Extensible via DATASET_REGISTRY -- add new datasets by registering a loader.

Usage (from synthetic_train_data.py):

    from .knowledge_benchmark import knowledge_benchmark_py
    knowledge_benchmark_py()                                   # base moshiko
    knowledge_benchmark_py(moshi_checkpoint=ft.out_rundir, tag="moshi_ft")  # fine-tuned
"""

from typing import ClassVar
from sisyphus import Job, Task, tk
from i6_experiments.users.dorian_koch.misc.fused_jobs import FusedJobs, exclude_from_fusion
from .lib.fused_evals import fusable_eval as _fusable_eval
from datasets import load_from_disk
import json
import os
import time
from pathlib import Path

from .lib.clip_store import is_clip_dataset, merge_clip_datasets, open_clips, write_clips_merged
from .common import (
    add_torchcodec_to_env,
    merge_jsonl_parts,
    run_worker_script_per_gpu,
    vllm_gpu_mem_gb,
)
from .speech_backends import MOSHI_BACKEND, offline_routing_kwargs
from .speech_inference import SpeechInference, ResolveOverlayCheckpoint
from .tts import InstallFFmpeg


# ---------------------------------------------------------------------------
# Dataset loading job
# ---------------------------------------------------------------------------


class LoadRawDataset(Job):
    """Load and normalize a benchmark dataset into a standard format.

    Output HF dataset has keys: question, answer, aliases, category
    """

    def __init__(self, *, dataset_name: str, split: str = "validation", max_examples: int | None = None):
        self.dataset_name = dataset_name
        self.split = split
        self.max_examples = max_examples
        self.out_hf = self.output_path("out_hf", directory=True)
        self.rqmt = {"cpu": 2, "mem": 8, "time": 1}

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        loader = DATASET_REGISTRY[self.dataset_name]
        ds = loader(split=self.split)
        if self.max_examples is not None:
            # reproducible random subsample
            ds = ds.shuffle(seed=42).select(range(min(self.max_examples, len(ds))))
        ds.save_to_disk(str(self.out_hf.get()))


class SubsampleDataset(Job):
    """Reproducible random subsample of an HF dataset.

    Kept as a separate downstream step so the expensive LLM preprocessing can run once on the
    full dataset (and stay cached); changing the sample size/seed only re-runs this cheap job.
    """

    def __init__(self, *, in_hf: tk.Path, n: int, seed: int = 42):
        self.in_hf = in_hf
        self.n = n
        self.seed = seed
        self.out_hf = self.output_path("out_hf", directory=True)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        ds = load_from_disk(str(self.in_hf.get()))
        ds = ds.shuffle(seed=self.seed).select(range(min(self.n, len(ds))))
        ds.save_to_disk(str(self.out_hf.get()))


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------

DATASET_REGISTRY: dict[str, callable] = {}


def register_dataset(name: str):
    """Decorator to register a dataset loader.

    Loader signature: (split: str) -> datasets.Dataset
    Must yield examples with keys: question, answer, aliases, category
    """

    def wrapper(fn):
        DATASET_REGISTRY[name] = fn
        return fn

    return wrapper


@register_dataset("triviaqa")
def load_triviaqa(split: str = "validation"):
    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.wikipedia.nocontext", split=split, trust_remote_code=True)

    def normalize(example):
        return {
            "question": example["question"],
            "answer": example["answer"]["value"],
            "aliases": example["answer"]["aliases"],
            "category": example.get("category", "unknown"),
        }

    return ds.map(normalize, remove_columns=ds.column_names)


# ---------------------------------------------------------------------------
# LLM preprocessing -- makes questions speech-digestible
# ---------------------------------------------------------------------------

#: The decoding seed NEW knowledge tags should pass as ``inference_seed``. A single
#: named constant rather than a literal per call site, so a seeded tag is visibly the same seed as
#: every other seeded tag and a sweep is an explicit departure from it. Deliberately NOT a default
#: on ``knowledge_benchmark_py``: defaulting it would silently re-hash and re-run all 41 existing
#: call sites, which is the one thing the rule forbids. See the ``inference_seed`` docstring.
KNOWLEDGE_INFERENCE_SEED = 1234

LLM_PREPROCESS_INSTRUCTIONS = (
    "You are preparing questions for a speech-based AI assistant. "
    "Clean up the following question for spoken output: remove formatting artifacts, "
    "special characters, LaTeX, URLs, or anything not suitable for speech. "
    "Keep the meaning intact. Make it sound like a natural spoken question. "
    "If the question references a table, image, or code that isn't provided, "
    "rewrite it to be self-contained. "
    "Return JSON with keys: question (cleaned), answer (unchanged), aliases (unchanged list). "
    "ONLY output the JSON, nothing else."
)


def llm_preprocess(*, in_hf: tk.Path, llm_name: str = "google/gemma-4-31B-it") -> "LLMPreprocess":
    """The ``LLMPreprocess`` of ``in_hf``: one of the question sets built before 2026-10-29 keeps its LLM-echoed gold
    (``legacy_pins``), every other set takes the source gold. Build question sets through this, never with an
    explicit ``gold_from_source``."""
    from .hashing.legacy_pins import pinned_or_default

    return pinned_or_default(LLMPreprocess, "gold_from_source", False, in_hf=in_hf, llm_name=llm_name)


def _reply_text(value, source: str):
    """An LLM reply's text field if it is a non-empty string, else ``source`` (the source row's value)."""
    return value if isinstance(value, str) and value.strip() else source


def _reply_aliases(value, source: list):
    """An LLM reply's aliases if they are a list of non-empty strings, else ``source`` (the source row's)."""
    ok = isinstance(value, list) and all(isinstance(a, str) and a.strip() for a in value)
    return value if ok else source


def stored_aliases(value: list[str] | str, *, bare_as_list: bool = True) -> list[str] | str:
    """The alias list of a stored ``aliases`` value (a list, or its JSON string). Older ``LLMPreprocess`` sets store
    one alias as a bare JSON string (``'"Peter Cook and Dudley Moore"'``): it becomes a one-element list, not its
    characters. ``bare_as_list=False`` is the legacy behaviour (``legacy_pins``): the bare string itself, which
    ``", ".join`` then spells out."""
    aliases = value if isinstance(value, list) else json.loads(value)
    if isinstance(aliases, str) and bare_as_list:
        return [aliases]
    return aliases


class LLMPreprocess(Job):
    """Clean raw dataset questions for speech synthesis via LLM."""

    #: gold_from_source=True keeps ``answer``/``aliases`` from the source row and takes only ``question`` from the LLM.
    #: The echo changes them: aliases are sent joined by ", ", so "Hitler, Adolph" returns as two aliases (measured
    #: 2026-10-29 on the 12,000-row TriviaQA input: 101 answers and 2,514 alias lists differ). Every NEW set takes the
    #: source gold (the default); the sets built before keep False, their hash and rows (``llm_preprocess``,
    #: ``legacy_pins``).
    __sis_hash_exclude__: ClassVar[dict] = {"gold_from_source": False}

    def __init__(self, *, in_hf: tk.Path, llm_name: str = "google/gemma-4-31B-it", gold_from_source: bool = True):
        self.in_hf = in_hf
        self.llm_name = llm_name
        self.gold_from_source = gold_from_source
        self.out_hf = self.output_path("out_hf", directory=True)
        self.rqmt = {"gpu": 1, "cpu": 6, "mem": 32, "time": 4, "gpu_mem_gb": vllm_gpu_mem_gb(llm_name)}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """Rows rewritten / rows: ``progress.json`` + the ``.ticks`` of the ``datasets.map`` workers."""
        from .common import job_progress_fraction

        return job_progress_fraction(self, ("progress.json",))

    def run(self):
        from .common import start_ticks, ticked, vllm_server
        from openai import OpenAI

        ds = load_from_disk(str(self.in_hf.get()))
        start_ticks(len(ds))
        ticks = os.path.abspath("progress.ticks")

        # Shrink the context so this fits c25g's 80 GB card: gemma-4-31B-it at vLLM's 65536 default
        # loads 58.9 GiB of weights and leaves only 8.2 GiB for KV, which is not enough for 65536 --
        # the engine refused to start and this job errored (2026-08-05), stalling the whole graph.
        # 12288 is measured against BOTH constraints, which is the part a first pass got wrong.
        #   Prompt: over all 12,000 rows of the real input the worst is 13,731 chars (~3.9k tokens --
        #     one row carries a very long alias list), and the completion echoes those aliases back
        #     as JSON with no max_tokens cap, so the context must hold ~2x the worst prompt.
        #   KV budget: c25g leaves 8.21 GiB after the 58.9 GiB of weights, and this model needs
        #     ~0.506 MiB/token -- so 16384 wants 8.29 GiB and vLLM refuses to start ("estimated
        #     maximum model length is 15200"). 12288 needs ~6.2 GiB and fits with ~2 GiB spare,
        #     while still leaving ~8.4k tokens for the completion after the worst prompt.
        # Sizing the prompt headroom without checking it against the KV budget is what cost a second
        # failed run here (2026-09-06); do both halves of the arithmetic.
        with vllm_server(self.llm_name, max_model_len=12288) as llm_url:
            _client = OpenAI(api_key="EMPTY", base_url=llm_url)
            _client.models.list()

            def preprocess_fn(example):
                client = OpenAI(api_key="EMPTY", base_url=llm_url)
                aliases = example["aliases"] if isinstance(example["aliases"], list) else json.loads(example["aliases"])
                prompt = (
                    f"Question: {example['question']}\n"
                    f"Answer: {example['answer']}\n"
                    f"Aliases: {', '.join(aliases)}\n\n"
                    f"{LLM_PREPROCESS_INSTRUCTIONS}"
                )
                resp = client.chat.completions.create(
                    model=self.llm_name,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                )
                try:
                    data = json.loads(resp.choices[0].message.content)
                    if not isinstance(data, dict):  # a JSON list / string / number: the source row, as for bad JSON
                        raise ValueError(f"reply is not a JSON object: {type(data).__name__}")
                    if getattr(self, "gold_from_source", False):
                        data = {"question": data.get("question")}
                    # a malformed field (null, a number, a list, empty) keeps the source value: the graders and the
                    # datasets.map shard merge need a non-empty str question / answer and a list of str aliases
                    return {
                        "question": _reply_text(data.get("question"), example["question"]),
                        "answer": _reply_text(data.get("answer"), example["answer"]),
                        "aliases": json.dumps(_reply_aliases(data.get("aliases"), aliases)),
                        "category": example.get("category", "unknown"),
                    }
                except (ValueError, KeyError, TypeError):  # JSONDecodeError is a ValueError; TypeError: content None
                    return {
                        "question": example["question"],
                        "answer": example["answer"],
                        "aliases": json.dumps(aliases),
                        "category": example.get("category", "unknown"),
                    }

            ds = ds.map(ticked(preprocess_fn, ticks), num_proc=64)
            ds.save_to_disk(str(self.out_hf.get()))


# ---------------------------------------------------------------------------
# TTS -- single-speaker synthesis for benchmark questions
# ---------------------------------------------------------------------------


class ChatterboxSingleSpeakerInference(Job):
    """Synthesize a single speaker voice from question text using Chatterbox TTS."""

    __sis_hash_exclude__: ClassVar[dict] = {
        # Clip layout (worker --storage). "wav" (loose wavs) is excluded so the jobs that wrote them keep their hash;
        # they are legacy pins (legacy_pins.py).
        "storage": "wav",
        # Our own FFmpeg build, passed so torchcodec does not depend on the node providing one.
        # Excluded at None so adding it re-hashes nothing.
        "ffmpeg_path": None,
    }

    def __init__(
        self,
        *,
        venv_python_path: tk.AbstractPath,
        in_hf: tk.Path,
        speaker_dir: tk.Path,
        speaker_name: str = "user_voices/rng_a",
        storage: str = "hf_pcm16",
        ffmpeg_path: tk.Path | None = None,
        env_ffmpeg_path: tk.Path | None = None,
    ):
        self.ffmpeg_path = ffmpeg_path
        # Same FFmpeg build as ``ffmpeg_path``, reaching the job through a channel that ``hash()``
        # drops. Two channels exist for one thing because they are not interchangeable:
        # ``ffmpeg_path`` is already IN the settled hash of the corpus-pipeline user_audio job
        # (pipelines.py), so it cannot be un-hashed without re-running that job and every corpus
        # downstream of it; and it is None on all ~40 benchmark call sites, so it cannot be
        # populated there without re-hashing every benchmark TTS and cascading through
        # transcription -> grading -> the whole judged ledger. The hash-excluded channel is the
        # only way to give the benchmark jobs the library without moving either set of hashes --
        # the same split, and for the same reason, as SpeechFinetune's ``compute``.
        self.env_ffmpeg_path = env_ffmpeg_path
        self.venv_python_path = venv_python_path
        self.in_hf = in_hf
        self.speaker_dir = speaker_dir
        self.speaker_name = speaker_name
        assert storage in ("wav", "hf", "hf_pcm16"), f"storage must be 'wav', 'hf' or 'hf_pcm16', got {storage!r}"
        self.storage = storage
        self.out_dir = self.output_path("tts_output", directory=True)
        # Chatterbox pulls in torchcodec, which dlopens FFmpeg (libavutil.so.56). c25g has no system
        # FFmpeg, so a run scheduled there dies at import with "libavutil.so.56: cannot open shared
        # object file" -- 9 minutes in, after the GPU is allocated. Declared as a CAPABILITY, not a
        # partition, so settings.py owns the mapping (same as ChatterboxInference). rqmt is not part
        # of the Sisyphus hash, so adding this re-runs nothing.
        #
        # mem stays 16 -- and must not be raised again. Under storage="hf" this job OOM-died three
        # times (2026-09-07/08/09), each time AFTER generating every clip, and each time the response
        # was to double the request: 16 -> 48 -> 120. That was treating the symptom. Peak scaled with
        # the CORPUS, because the worker accumulated every clip and handed the whole set to
        # Dataset.from_dict, which copies it again into arrow -- so no value of this number was ever
        # going to be enough. The escalation ended by hitting a wall rather than a fix: 128 was
        # REJECTED outright by c23g's submit filter, which caps memory at 122 GB per GPU ("Can only
        # request up to 122GB per GPU (488GB per node max)!"), and a rejected job is not resubmitted,
        # it just silently never runs.
        #
        # The worker now spools each clip to disk as it is produced and streams the spool into arrow
        # one clip at a time (chatterbox_benchmark_inference.ClipSpool), so peak is ONE clip and the
        # corpus is bounded by disk instead of by this line. If this job OOMs again, the memory
        # profile regressed -- fix that, not this number.
        #
        # ⚠ rqmt is not hashed, so changing it re-runs nothing -- but that ALSO means Sisyphus will
        # not resubmit a job already sitting in the SLURM queue to apply it, and SLURM froze the old
        # request at submit time. On 09-07 the bump landed minutes after the job queued; 18 h later it
        # started still holding ReqMem 16G and died exactly the way the bump was meant to prevent.
        # After changing rqmt on a QUEUED job, hpc-rerun.py it (or scancel and let the manager
        # resubmit) -- otherwise the change applies only to the NEXT submission.
        # No `requires: ["system_ffmpeg"]` -- same reasoning as ChatterboxInference (2026-09-16):
        # FFmpeg, CUDA NPP and libpython all travel with the job via env_hook, proven on c25g.
        self.rqmt = {"gpu": 1, "cpu": 4, "mem": 16, "time": 24}

    @classmethod
    def hash(cls, parsed_args):
        d = dict(**parsed_args)
        # ``env_ffmpeg_path`` only puts a shared library on LD_LIBRARY_PATH; it cannot change a
        # single synthesised sample. Popped unconditionally rather than declared in
        # __sis_hash_exclude__, because that form excludes an argument ONLY while it equals the
        # listed default -- so a populated path would be hashed like any other and the leak would
        # move rather than close (exactly the guard bit that caught SpeechFinetune.compute).
        d.pop("env_ffmpeg_path", None)
        return super().hash(d)

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """Clips done / clips, summed over the per-GPU workers (their ``progress.json``)."""
        from .common import job_progress_fraction

        return job_progress_fraction(self)

    def run(self):
        script_path = Path(__file__).resolve().parent / "workers" / "tts" / "chatterbox_benchmark_inference.py"
        args = [
            "--in_hf",
            self.in_hf.get(),
            "--speaker_dir",
            self.speaker_dir.get(),
            "--speaker_name",
            self.speaker_name,
            "--out_dir",
            self.out_dir.get(),
            "--storage",
            self.storage,
        ]

        # torchcodec needs our FFmpeg libs AND CUDA NPP on LD_LIBRARY_PATH; supplying both is what
        # makes this job node-independent instead of relying on c23g providing them system-wide.
        # FFmpeg is not optional: dropping `requires: ["system_ffmpeg"]` (2026-09-16) let this job reach c25g with
        # neither channel set, where it died on our own build's libavutil after its GPU allocation.
        def env_hook(env):
            add_torchcodec_to_env(
                env,
                ffmpeg_path=self.ffmpeg_path or self.env_ffmpeg_path,
                npp_venv_python=self.venv_python_path.get(),
                venv_python=self.venv_python_path.get(),
                who="ChatterboxSingleSpeakerInference",
            )

        # Per-GPU fan-out: clips are strided by index across the workers (clip i's
        # seed is SEED + i, so each clip is bit-identical to the single-worker run). Under
        # storage="wav" the workers write disjoint <i>.wav into the same dir; otherwise each
        # writes its own arrow part and the parts are merged (indices asserted disjoint).
        out_dir = self.out_dir.get()

        def args_for(k, n):
            a = list(args)
            if n > 1:
                a += ["--shard", k, "--num_shards", n]
                if self.storage != "wav":
                    a[a.index("--out_dir") + 1] = f"{out_dir}.gpu{k}"
            return a

        n = run_worker_script_per_gpu(
            self.venv_python_path.get(),
            script_path,
            args_for,
            log_label="Chatterbox benchmark inference",
            with_hf_home=False,
            env_hook=env_hook,
        )
        if n > 1 and self.storage != "wav":
            import shutil

            parts = [f"{out_dir}.gpu{k}" for k in range(n)]
            merge_clip_datasets(out_dir, parts)
            for p in parts:
                shutil.rmtree(p, ignore_errors=True)


# ---------------------------------------------------------------------------
# Speech LLM inference (Moshi)
# ---------------------------------------------------------------------------


def resolve_lora(moshi_checkpoint, checkpoint_step=None, overlay_kind="lora"):
    """Map a moshi-family run_dir (+ optional step) to (weights, config) output handles, or
    (None, None) for the base model. Shared by both benchmark builders. Backed by the unified
    ResolveOverlayCheckpoint.

    ``overlay_kind`` must be the ARM'S kind, not this function's name: a **full** finetune
    resolves ``model.safetensors`` and has no LoRA config, so it returns ``(weights, None)``.
    Hardcoding "lora" here is what silently broke a11_full (2026-08-21) -- it produced symlinks
    to a ``lora.safetensors`` and a ``config.json`` that a full-FT checkpoint never writes, and
    ``os.symlink`` creates a dangling link without complaining, so the resolver reported success
    and the SpeechInference downstream died on "inputs are not ready" with no log. The default
    keeps every existing LoRA arm's hash unchanged.
    """
    if moshi_checkpoint is None:
        return None, None
    assert overlay_kind in ("lora", "full"), (
        f"resolve_lora handles the moshi checkpoint layouts (lora | full); got {overlay_kind!r}. "
        f"PersonaPlex and Audex have their own resolve_* helpers."
    )
    creator = moshi_checkpoint.creator
    if checkpoint_step is not None and getattr(creator, "checkpoint_outputs", False):
        # a run that exposes its checkpoints as outputs: the eval starts once the step is written
        ckpt = ResolveOverlayCheckpoint(
            checkpoint=creator.checkpoint(checkpoint_step), overlay_kind=overlay_kind, step=checkpoint_step
        )
    else:
        ckpt = ResolveOverlayCheckpoint(run_dir=moshi_checkpoint, overlay_kind=overlay_kind, step=checkpoint_step)
    return ckpt.out_weights, ckpt.out_config


def resolve_personaplex_weights(run_dir, step=None):
    """Map a PersonaPlex SpeechFinetune run_dir (+ optional step) to a single trained-weights
    output handle for the offline driver's --trained_weights overlay (no separate config). Backed
    by the unified ResolveOverlayCheckpoint (overlay_kind="personaplex_heads")."""
    return ResolveOverlayCheckpoint(run_dir=run_dir, overlay_kind="personaplex_heads", step=step).out_weights


def resolve_audex_weights(run_dir, step=None):
    """Map an AudexDuplexFinetune run_dir (+ optional step) to the trained Stage-0 overlay handle
    (a single partial state_dict ``stage0.safetensors``, no config -- the trained Mimi audio emb +
    depformer over the frozen Audex trunk). Backed by ResolveOverlayCheckpoint (overlay_kind=
    "audex_stage0")."""
    return ResolveOverlayCheckpoint(run_dir=run_dir, overlay_kind="audex_stage0", step=step).out_weights


class MergeMoshiOutputsViaSymlinks(Job):
    """Merge sharded SpeechInference (knowledge-mode) outputs into a single dir via symlinks."""

    OUT_NAME = "moshi_output"

    def __init__(self, *, in_dirs: list[tk.Path]):
        self.in_dirs = in_dirs
        self.out_merged = self.output_path(self.OUT_NAME, directory=True)

    def tasks(self):
        yield Task("merge", mini_task=True)

    def merge(self):
        """All shards arrow: one store linking theirs; mixed layouts: one copied store; all loose wavs: symlinks."""
        out = self.out_merged.get()
        # Arrow shards concatenate into one dataset. The symlink path below spends one inode PER
        # CLIP a second time, so a sharded 1000-clip benchmark cost ~2000 inodes just to be
        # readable as a single dir -- on a shared /hpcwork volume whose binding limit is inodes.
        # Concatenation costs a handful of files no matter how many shards.
        srcs = [d.get() for d in self.in_dirs]
        arrow = [is_clip_dataset(s) for s in srcs]
        if srcs and all(arrow):
            # zero-copy: links to the shard jobs' arrow files (the same dataset; 2026-10-16, check_zero_copy_merge)
            merge_clip_datasets(out, srcs, link=True)
            return
        if any(arrow):
            # loose-wav shards finished before 2026-12-06 beside shards packed since (SpeechInference writes a clip
            # store under either storage): copy all into one store
            write_clips_merged(out, srcs)
            return
        os.makedirs(out, exist_ok=True)
        for in_dir in self.in_dirs:
            src_dir = in_dir.get()
            for name in os.listdir(src_dir):
                # .wav = reply audio; .txt = inner-monologue dump (run_pairs); .json = RAG ref trace.
                # Merge ALL of them so the monologue/reference paths see them (was .wav-only -> the
                # monologue <i>.txt got dropped -> empty responses -> MCQ parse-fail 100%).
                if not name.endswith((".wav", ".txt", ".json")):
                    continue
                link = os.path.join(out, name)
                if not os.path.exists(link):
                    os.symlink(os.path.join(src_dir, name), link)


def sharded_knowledge_inference(*, num_shards: int, rqmt_override: dict | None = None, **kwargs) -> tk.Path:
    """Build the knowledge-mode SpeechInference, sharded across GPUs for throughput.

    num_shards==1 -> a single job's out_dir; >1 -> one SpeechInference per shard
    (wavs[shard::num_shards]) merged back via MergeMoshiOutputsViaSymlinks.

    rqmt_override is applied by mutating each job's .rqmt AFTER construction (rqmt is not
    part of the Sisyphus hash), so tuning a backend's walltime/GPUs never re-hashes it."""

    def _make(**kw):
        job = SpeechInference(mode="knowledge", **kw)
        if rqmt_override is not None:
            job.rqmt = {**job.rqmt, **rqmt_override}
        return job

    if num_shards == 1:
        return _make(**kwargs).out_dir
    assert num_shards > 1
    shards = [_make(shard=i, num_shards=num_shards, **kwargs) for i in range(num_shards)]
    shard_dirs = [s.out_dir for s in shards]
    fused_merged = FusedJobs.find_fused_consumer(
        MergeMoshiOutputsViaSymlinks.__name__, shard_dirs, MergeMoshiOutputsViaSymlinks.OUT_NAME
    )
    if fused_merged is not None:
        return fused_merged
    return MergeMoshiOutputsViaSymlinks(in_dirs=shard_dirs).out_merged


#: ``"<bench prefix>/<tag>"`` -> the tag's ``WhisperTranscription`` job, filled as ``knowledge_benchmark_py`` declares
#: it, so a later reader takes the job's OUTPUT instead of a raw path into its work dir (check_no_raw_job_paths).
KNOWLEDGE_TRANSCRIPTIONS: dict = {}
#: ``"<bench prefix>/<tag>"`` -> ``(question set, ChatterboxSingleSpeakerInference)`` the tag was asked with (same
#: filling), for readers that need the questions' audio (``forced_choice.KnowledgeForcedChoice``).
KNOWLEDGE_QUESTION_SETS: dict = {}
#: ``"<bench prefix>/<tag>"`` -> the tag's ``LLMGrading`` job (same filling; 2026-10-19, ``audio_judge``).
KNOWLEDGE_GRADINGS: dict = {}


#: ``asr`` values that select the Parakeet (NeMo TDT) worker instead of faster-whisper.
PARAKEET_MODELS = ("nvidia/parakeet-tdt-0.6b-v2", "nvidia/parakeet-tdt-0.6b-v3")


def asr_venv_python(asr: str | None) -> tk.AbstractPath:
    """The venv a ``WhisperTranscription(asr=...)`` runs in: NeMo for Parakeet, else the whisper venv."""
    if asr in PARAKEET_MODELS:
        from .fdb import fdb_asr_venv

        return fdb_asr_venv()
    assert asr is None, f"unknown asr {asr!r}; None (Whisper, model_size) or one of {PARAKEET_MODELS}"
    from speech_llm.full_duplex.sis_recipe.doriank.venvs import whisper_venv

    return whisper_venv()


class WhisperTranscription(Job):
    """Transcribe response audio: faster-whisper ``model_size`` (default), or Parakeet when ``asr`` names one.

    ``asr``: None = Whisper (every result before 2026-10-28); a ``PARAKEET_MODELS`` entry = the NeMo worker
    (``parakeet_benchmark_inference.py``, same output schema). The venv must match: ``asr_venv_python(asr)``.
    Hash-excluded at None, so no existing transcription moves.
    """

    __sis_hash_exclude__: ClassVar[dict] = {"asr": None}

    def __init__(
        self,
        *,
        venv_python_path: tk.AbstractPath,
        in_dir: tk.Path,
        reference_data: tk.Path,
        model_size: str = "medium",
        asr: str | None = None,
    ):
        assert asr is None or asr in PARAKEET_MODELS, asr
        self.venv_python_path = venv_python_path
        self.in_dir = in_dir
        self.reference_data = reference_data
        self.model_size = model_size
        self.asr = asr
        self.out_json = self.output_path("transcriptions.jsonl")
        self.rqmt = {"gpu": 1, "cpu": 2, "mem": 8, "time": 0.25}  # p95 1.5m, max 8.2m (n=80)

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """Clips done / clips, summed over the per-GPU workers (their ``progress.json``)."""
        from .common import job_progress_fraction

        return job_progress_fraction(self)

    def run(self):
        parakeet = getattr(self, "asr", None) is not None
        script = "parakeet_benchmark_inference.py" if parakeet else "whisper_benchmark_inference.py"
        script_path = Path(__file__).resolve().parent / "workers" / "eval" / script
        args = [
            "--in_dir",
            self.in_dir.get(),
            "--reference_data",
            self.reference_data.get(),
            "--out_json",
            self.out_json.get(),
            *(["--model", self.asr] if parakeet else ["--model_size", self.model_size]),
        ]
        # Per-GPU fan-out: clips strided by index across workers, each writing its own
        # jsonl part + .idx sidecar; merged back into clip order below.
        out_json = self.out_json.get()

        def args_for(k, n):
            a = list(args)
            if n > 1:
                a += ["--shard", k, "--num_shards", n]
                a[a.index("--out_json") + 1] = f"{out_json}.part{k}"
            return a

        n = run_worker_script_per_gpu(
            self.venv_python_path.get(),
            script_path,
            args_for,
            log_label="Parakeet benchmark transcription" if parakeet else "Whisper benchmark transcription",
            with_hf_home=parakeet,  # Parakeet loads offline from the shared HF cache
        )
        if n > 1:
            parts = [f"{out_json}.part{k}" for k in range(n)]
            merge_jsonl_parts(out_json, parts)
            for p in parts:
                os.remove(p)
                os.remove(p + ".idx")


class ReferenceStringTranscription(Job):
    """Emit a transcriptions.jsonl whose ``transcription`` is the MoshiRAG RETRIEVED reference string
    (read from each clip's ``<i>.json`` trace written by the rag engine), NOT the ASR of the spoken
    reply. Feeds the existing ``LLMGrading`` so we can score the *reference* directly -- the oracle
    ceiling of retrieval vs. how well the model verbalizes it. Mirrors ``WhisperTranscription``'s I/O
    contract + clip indexing exactly (clip i = ``reference_data`` row i = ``<i>.json``), so it drops
    into the same grading path. Light CPU mini_task (no GPU / no ASR)."""

    def __init__(self, *, in_dir: tk.Path, reference_data: tk.Path):
        self.in_dir = in_dir
        self.reference_data = reference_data
        self.out_json = self.output_path("transcriptions.jsonl")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import json
        from datasets import load_from_disk

        ref_ds = load_from_disk(self.reference_data.get())
        # Either clip-store layout: under storage="hf" the <i>.json traces live in the arrow store's
        # trace column, so globbing for files would find none and score an empty set.
        clips = open_clips(self.in_dir.get())
        n = 0
        empty = 0
        with open(self.out_json.get(), "w") as f:
            for i, example in enumerate(ref_ds):
                try:
                    raw = clips.sidecar(i, "trace")
                except KeyError:
                    raw = None
                if raw is None:
                    continue  # no reply for this clip (same filter semantics as the wav check)
                trace = json.loads(raw)
                reference = (trace.get("reference_text") or "").strip()
                if not reference:
                    empty += 1
                f.write(
                    json.dumps(
                        {
                            "question": example["question"],
                            "answer": example["answer"],
                            "aliases": example["aliases"],
                            "category": example.get("category", "unknown"),
                            "transcription": reference,
                        }
                    )
                    + "\n"
                )
                n += 1
        print(f"[reference-strings] wrote {n} rows ({empty} empty references) to {self.out_json.get()}", flush=True)
        if n == 0:
            raise RuntimeError(f"no reply traces found in {self.in_dir.get()}")


# ---------------------------------------------------------------------------
# LLM grading
# ---------------------------------------------------------------------------


class MonologueTranscription(Job):
    """Emit transcriptions.jsonl whose `transcription` is the model's INNER-MONOLOGUE TEXT stream -- the
    `<i>.txt` dumped next to each reply wav by moshi_engine.run_pairs -- NOT ASR-of-speech. Matches
    VoiceBench's paper protocol ("assess the quality of text responses instead of ... speech transcription")
    and the official src/models/moshi.py. Feeds LLMGrading unchanged. clip i = reference_data row i =
    `<i>.txt`. Light CPU mini_task (no GPU / no ASR)."""

    def __init__(self, *, in_dir: tk.Path, reference_data: tk.Path):
        self.in_dir = in_dir
        self.reference_data = reference_data
        self.out_json = self.output_path("transcriptions.jsonl")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import json
        from datasets import load_from_disk

        ref_ds = load_from_disk(self.reference_data.get())
        in_dir = self.in_dir.get()
        # Either layout: <i>.txt beside the reply wav (original) or the `monologue` column of an
        # arrow clip dataset (storage="hf"). open_clips resolves both; sidecar() returns None when
        # this clip has no monologue, which is the same "skip it" case as a missing .txt.
        clips = open_clips(in_dir)
        n = empty = 0
        with open(self.out_json.get(), "w") as f:
            for i, example in enumerate(ref_ds):
                if i not in clips:
                    continue
                mono = clips.sidecar(i, "monologue")
                if mono is None:
                    continue
                mono = mono.strip()
                if not mono:
                    empty += 1
                f.write(
                    json.dumps(
                        {
                            "question": example["question"],
                            "answer": example["answer"],
                            "aliases": example["aliases"],
                            "category": example.get("category", "unknown"),
                            "transcription": mono,
                        }
                    )
                    + "\n"
                )
                n += 1
        print(f"[monologue] wrote {n} rows ({empty} empty) to {self.out_json.get()}", flush=True)


GRADING_PROMPT_TEMPLATE = """You are evaluating a speech AI assistant's response to a factual question.

Question: {question}
Reference answer: {answer}
Also acceptable: {aliases}

The assistant's response (transcribed via ASR): {transcription}

Grade the response:
1. binary: Is the response correct? (1 = correct, 0 = incorrect)
2. quality: Rate overall quality 1-5 (1=wrong/gibberish, 2=partially relevant, 3=approximately correct, 4=correct but \
verbose, 5=concise and correct)

Return ONLY JSON: {{"binary": 0 or 1, "quality": 1-5, "reasoning": "brief explanation"}}"""


#: Bumped when a grader's scoring RULE changes in a way that makes new numbers incomparable with
#: old ones. It is recorded per summary, so an old number keeps the version it was scored under
#: rather than silently inheriting the new meaning. Per grader, so a judge change does not relabel
#: alias scores whose rule did not move.
#:   llm_judge v1 -- gemma's default sampling (no temperature, no seed), ``binary`` read unchecked
#:                   (a missing key or odd value silently scored 0).
#:   llm_judge v2 -- (2026-10-12, user-approved) ``JUDGE_SAMPLING`` (temperature 0 + fixed seed) and
#:                   ``parse_judge_reply``'s strict ``binary in (0, 1)``, retried like a request
#:                   error; exhausted retries are a counted judge error. run()-side only: no job hash
#:                   moves, so FINISHED v1 grades stay as they are (never auto-regraded) and every
#:                   LLMGrading that RUNS after this lands as v2 -- read ``grader.schema_version``
#:                   before putting two judged numbers in one table (measured gap:
#:                   v1 vs v2 on the same replies).
# alias_match 2: an article after the first word of a gold answer is kept ("Vitamin A" != "vitamin C").
#   Unlike llm_judge, AliasMatchGrading hashes this version, so every finished alias summary was re-scored (seconds
#   each); the in-training probe and self_rehearsal use the new rule from their next run.
GRADER_SCHEMA_VERSIONS = {"llm_judge": 2, "alias_match": 2}
GRADER_SCHEMA_VERSION = GRADER_SCHEMA_VERSIONS["llm_judge"]

#: The judge's decoding: greedy, plus a fixed seed so any residual sampling is reproducible too.
JUDGE_SEED = 42
JUDGE_SAMPLING = {"temperature": 0.0, "seed": JUDGE_SEED}


def parse_judge_reply(content: str, *, numeric_quality: bool = False) -> dict:
    """The judge's JSON verdict, or ValueError -- never a silent default.

    ``binary`` must be the int 0 or 1 (bool, "1", 2, null and a missing key are all refused), so a
    malformed verdict is retried and, if it persists, counted in ``judge_errors`` instead of being
    scored as a wrong answer the way v1's unchecked ``.get`` with a 0 default did.

    ``numeric_quality`` (``LLMGrading``): ``quality``, when present, must also be an int (not bool), as the rubric asks
    and as every finished row holds (468,892 of 468,892, 2026-12-05). A string or null crashed the job in
    ``avg_quality``, a float or bool in the old ``datasets.map`` shard merge (column types disagreed; inf would
    also write non-JSON ``Infinity``), all after every row was graded; now each is retried like any invalid
    verdict. Its range is not checked (quality is a style statistic). Off for the other callers (the audio judge
    stores the verdict without averaging it).
    """
    grade = json.loads(content)
    if not isinstance(grade, dict):
        raise ValueError(f"judge reply is not a JSON object: {content[:100]!r}")
    b = grade.get("binary")
    if type(b) is not int or b not in (0, 1):
        raise ValueError(f"judge reply has invalid binary {b!r}")
    q = grade.get("quality", 1)
    if numeric_quality and (type(q) is not int or not -(2**63) <= q < 2**63):  # an int the int64 column can hold
        raise ValueError(f"judge reply has a non-int quality {q!r}")
    return grade


#: A judge failure is scored as a WRONG ANSWER, not as a missing measurement, so it biases accuracy
#: downward -- retry before accepting one. 64 concurrent workers against a single vLLM server make
#: transient busy/timeout responses ordinary.
JUDGE_MAX_ATTEMPTS = 4
JUDGE_RETRY_BACKOFF_S = 2.0
#: What a failed judge row's ``reasoning`` starts with; ``judge_errors`` counts only rows that start with it.
JUDGE_ERROR_PREFIX = "LLM request/parse error after"

#: LLMGrading fails instead of publishing when more rows than this share end in a judge error. 2026-11-04, 264
#: finished summaries: at most 1 per 1000. 10x that only fires on an outage, which would otherwise read as collapse.
JUDGE_MAX_ERROR_FRAC = 0.01


def check_judge_error_rate(n_errors: int, n: int, max_frac: float = JUDGE_MAX_ERROR_FRAC) -> None:
    """Raise when the judge failed on more than ``max_frac`` of ``n`` graded rows, or there are none."""
    if n == 0 or n_errors > max_frac * n:
        raise RuntimeError(
            f"LLMGrading: the judge failed on {n_errors}/{n} rows (limit {max_frac:.0%}); those rows would score as "
            "wrong answers. The errors are in eval_results.jsonl (reasoning)."
        )


#: The judge server's context and memory share. They trade against each other; the arithmetic is in
#: LLMGrading.run(). 4096 / 0.85 until 2026-10-12 (one 218-alias question overflowed it).
JUDGE_MAX_MODEL_LEN = 5120
JUDGE_GPU_MEM_UTIL = 0.86
JUDGE_CONCURRENCY = 64


def _judge_fast_boot_options(llm_name: str) -> tuple[list[str] | None, dict[str, str] | None]:
    """Text-only fast vLLM boot args/env for ``LLMGrading``.

    ``VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`` leaves the CUDA-graph pool out of the KV budget, so real use exceeds
    ``JUDGE_GPU_MEM_UTIL`` by that pool. Measured on c25g (2026-12-21, gemma-4-31B, capture sizes <= 64): pool 0.08 GiB
    (vLLM's estimate 0.18), KV 5.79 GiB with the setting vs 5.61 without: it takes ~0.1 GiB of the 11.1 GiB headroom.
    """
    from .common import _VLLM_MODEL_ARGS

    model_args = _VLLM_MODEL_ARGS.get(llm_name, ())
    extra_args: list[str] = []
    if "--limit-mm-per-prompt" not in model_args:
        extra_args += ["--limit-mm-per-prompt", '{"image": 0, "video": 0}']
    if "--compilation-config" not in model_args:
        extra_args += ["--compilation-config", f'{{"max_cudagraph_capture_size": {JUDGE_CONCURRENCY}}}']
    return extra_args or None, {"VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "0"}


def _make_judge_client(openai_cls, base_url: str):
    """Create one shared keep-alive ``OpenAI`` client for concurrent judge threads (falls back if mocked)."""
    http_client = None
    try:
        import httpx

        http_client = httpx.Client(
            limits=httpx.Limits(max_connections=96, max_keepalive_connections=JUDGE_CONCURRENCY),
            timeout=httpx.Timeout(600.0, connect=30.0),
        )
        return openai_cls(api_key="EMPTY", base_url=base_url, http_client=http_client), http_client
    except TypeError:
        if http_client is not None:
            http_client.close()
        return openai_cls(api_key="EMPTY", base_url=base_url), None


def eval_result_row(r: dict, *, binary, quality, reasoning: str) -> dict:
    """One ``eval_results.jsonl`` row from a transcription row ``r`` (both graders). ``index`` = the reference
    dataset row (the ASR workers write it; absent in older inputs): evalstats' join key for paired comparisons,
    since question text is not unique in general and a missing clip shifts every position."""
    return {
        **({"index": int(r["index"])} if r.get("index") is not None else {}),
        "question": r["question"],
        "reference": r["answer"],
        "transcription": r.get("transcription", ""),
        "category": r.get("category", "unknown"),
        "binary_correct": binary,
        "quality_score": quality,
        "reasoning": reasoning,
    }


def _grader_block(name: str, *, model: str | None = None) -> dict:
    """Identity of the grader that produced a summary, written INTO the summary.

    ``name`` is "llm_judge" or "alias_match". These are not interchangeable and must never share a
    ranking: the judge reads for meaning, the alias scorer asks only whether a gold string appears
    anywhere in the reply, and the measured gap is ~6 pts on base (0 on terse arms, which is worse --
    the bias is not even a constant offset). Accuracy is the comparable field; ``avg_quality`` is
    NOT, because the judge's 1-5 rubric distinguishes "correct but verbose" (4) from "concise and
    correct" (5), so it moves with reply LENGTH at constant accuracy -- measured both directions on
    2026-09-18 (a41 18 words shorter: q|correct 2.93 -> 3.94; personaplex_ft 30 words longer:
    3.78 -> 3.02). Read accuracy; treat quality as a style statistic.
    """
    assert name in ("llm_judge", "alias_match"), f"unknown grader {name!r}"
    block = {"name": name, "schema_version": GRADER_SCHEMA_VERSIONS[name]}
    if model is not None:
        block["model"] = model
    return block


def asr_label(asr: str | None) -> str | None:
    """Path label of a reply ASR: None (Whisper, the historical protocol) -> None; Parakeet -> ``parakeet_v3`` etc."""
    if asr is None:
        return None
    assert asr in PARAKEET_MODELS, asr
    return "parakeet_" + asr.rsplit("-", 1)[-1]


#: The reply ASR of a new knowledge tag (2026-10-29): about 10x faster than Whisper large-v3-turbo, accuracy within
#: noise on 4 of 5 models in the 2026-10-28 compare (track_asr_compare).
KNOWLEDGE_DEFAULT_ASR = "nvidia/parakeet-tdt-0.6b-v3"
#: ``(key, asr)`` of every default resolution in this process (guard check_knowledge_default_asr).
DEFAULT_ASR_CALLS: list = []


def reply_key(reply: tk.Path) -> str:
    """The identity of a benchmark's replies: the job that wrote them and the output's name (label-free)."""
    orig = FusedJobs.source_id_for(reply)
    if orig is not None:
        return f"{orig[0]}/{orig[1]}"
    return f"{reply.creator._sis_id()}/{reply.path}"


def default_knowledge_asr(reply: tk.Path) -> str | None:
    """Whisper (None) for replies whose job existed on 2026-10-29 (``knowledge_whisper_tags.WHISPER_REPLIES``), else
    :data:`KNOWLEDGE_DEFAULT_ASR`. Keyed by the replies, not the tag: the tag is a label, and a label never decides a
    hash (renaming an arm must move nothing)."""
    from .hashing.knowledge_whisper_tags import WHISPER_REPLIES

    key = reply_key(reply)
    if WHISPER_REPLIES is None:  # bootstrap: record the declared replies
        DEFAULT_ASR_CALLS.append((key, None))
        return None
    asr = None if key in WHISPER_REPLIES else KNOWLEDGE_DEFAULT_ASR
    DEFAULT_ASR_CALLS.append((key, asr))
    return asr


def bench_out_prefix(grader: str, n: int | None, asr: str | None = None) -> str:
    """Where a benchmark tag's outputs are registered: ``benchmark/<grader>[-<asr>]/n<N>/<tag>/...``.

    The reply ASR is part of the scoring protocol, so a non-Whisper ASR is in the path too (2026-10-28):
    ``benchmark/llm_judge-parakeet_v3/n1000/<tag>``. Rows from different directories are different protocols and
    never go in one table; ``evalstats.load_eval(tag, grader="llm_judge-parakeet_v3")`` reads them.

    The grader and the sample size are the two axes that have actually been confused when reading
    these numbers, so they are in the PATH rather than implied by which directory a tool happened to
    glob. The old layout put the judged results at ``benchmark/<tag>`` and the alias ones at
    ``benchmark/quick/<tag>`` -- a split that carried no meaning at a glance, and that
    ``read_benchmarks.py`` half-globbed for its whole life, so one grader was invisible to the
    ledger tool. With this layout a listing of ``output/benchmark/`` states the partition itself.

    ``n`` is the REQUESTED sample size, which is known at graph build. It is safe to put in the path:
    measured across all 78 tags on 2026-09-18, transcription == eval_results == summary.overall.n
    everywhere, i.e. rows never drop between sampling and scoring. ``check_grader_provenance.py``
    asserts that equality so a future divergence fails a check instead of mislabelling a directory.
    """
    assert grader in ("llm_judge", "alias_match"), f"unknown grader {grader!r}"
    g = grader if asr is None else f"{grader}-{asr_label(asr)}"
    return f"benchmark/{g}/n{n if n is not None else 'full'}"


class LLMGrading(Job):
    """Grade ASR transcriptions using an LLM judge."""

    #: bare_alias_as_list=False: a bare-string alias reaches the judge prompt as its characters (``stored_aliases``).
    #: The jobs submitted before the fix keep False, their hash and rows (``llm_grading``, ``legacy_pins``).
    __sis_hash_exclude__: ClassVar[dict] = {"bare_alias_as_list": False}

    def __init__(self, *, in_json: tk.Path, llm_name: str = "google/gemma-4-31B-it", bare_alias_as_list: bool = True):
        self.in_json = in_json
        self.llm_name = llm_name
        self.bare_alias_as_list = bare_alias_as_list
        self.out_eval = self.output_path("eval_results.jsonl")
        self.out_summary = self.output_path("summary.json")
        # Grading prompts are short (worst ~4.1k tokens), so we serve the judge with a small
        # max_model_len (JUDGE_MAX_MODEL_LEN, see run()) -> its KV cache fits c25g's 80 GiB H100 at TP=1,
        # so we keep the default (fast) c25g GPU
        # routing instead of pinning the judge to the scarce c23g big-GPU queue.
        self.rqmt = {
            "gpu": 1,
            "cpu": 6,
            "mem": 16,
            "time": 0.5,
            "gpu_mem_gb": vllm_gpu_mem_gb(llm_name),
        }  # p95 6.8m, max 8.4m

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """Rows done / rows: ``progress.json`` + the ``.ticks`` of the judge threads (``common.tick_progress``)."""
        from .common import job_progress_fraction

        return job_progress_fraction(self, ("progress.json",))

    def run(self):
        """Judge every transcription row (vLLM server, 64 workers, retries); a judge failure is kept as a wrong
        answer and counted in ``judge_errors``. Rows keep the reference ``index`` (``eval_result_row``)."""
        from concurrent.futures import ThreadPoolExecutor

        from .common import start_ticks, tick_progress, vllm_server
        from openai import OpenAI

        results = []
        with open(str(self.in_json.get())) as f:
            results.extend(json.loads(line) for line in f)
        if not results:
            raise RuntimeError(f"{self.in_json.get()} is empty: a broken input, not accuracy 0")
        start_ticks(len(results))
        ticks = os.path.abspath("progress.ticks")

        # Both numbers are MEASURED, and they trade against each other -- pick them together
        # (JUDGE_MAX_MODEL_LEN / JUDGE_GPU_MEM_UTIL, module level; run()-side, so no hash moves).
        #
        # Prompt (re-measured 2026-10-12 with the real tokenizer + chat template): median ~280 tokens,
        # p99 ~710, next-worst ~900 -- and ONE outlier, "What does the usual base of a Florentine
        # biscuit consist of?", whose TriviaQA alias list has 218 entries (Kids Next Door episode
        # titles: 7,901 chars, very token-dense) -> 4,050-4,104 tokens depending on the reply. The old
        # "8,905 chars ~ 2,544 tokens" estimate was that row, under-counted 1.6x. At 4096 it was
        # 154 of the 157 judge errors in all 236 registered tags: either a 400 (prompt > 4096) or a
        # verdict cut off after the ~0-46 completion tokens left ("Unterminated string"). The
        # completion is a short JSON verdict (~50-200 tokens), so 5120 covers it with ~800 to spare.
        #
        # KV budget on c25g (79.18 GiB card), from real vLLM startups on this model:
        #     KV_available(util) = util * 79.18 - 63.05 GiB      [63.05 = weights + overhead]
        #     KV_needed(len)     = len * 0.941 MiB  [measured: 4.25 GiB = 4,624 tokens at util 0.85,
        #                                            grader_t0_measure 2026-10-12; the old 6.89 GiB/8192
        #                                            figure under-read it by ~8%]
        # vLLM refuses to start unless KV holds one max_model_len sequence.
        #     4096 @ 0.85: needs 3.76, has 4.25, headroom (1-util)*79.18 = 11.9 GiB  (until 2026-10-12)
        #     5120 @ 0.86: needs 4.71, has 5.04 (~5,490 tokens), headroom 11.1 GiB   <- current
        #                  (fast boot, 2026-12-21: has 5.79, minus a 0.08 GiB graph pool outside the budget,
        #                  _judge_fast_boot_options)
        #     6144:        needs 5.65 -> util >= 0.868 -> headroom <= 10.5 GiB: too little
        #     8192:        needs 7.53 -> util >= 0.891 -> headroom 8.6 GiB: does NOT fit
        # The headroom must cover the 10.8 GiB of someone else's memory that killed this job on
        # n25g0004 (2026-09-06). c23g's 94 GB cards have far more of everything.
        #
        # ⚠ Lowering util or raising len without redoing BOTH lines is exactly the half-of-the-
        # arithmetic mistake this comment exists to stop (8192 @ 0.85 was tried and failed).
        # enforce_eager is deliberately NOT set here -- see vllm_server's docstring for the
        # measurement that withdrew it. On a WARM node compile is only ~11 s and capture ~8 s, so
        # eager would buy ~19 s of boot and pay it back in slower decoding over ~1,000 requests,
        # which is very likely a net loss. The [vllm-timing] line is what will settle it.
        extra_args, extra_env = _judge_fast_boot_options(self.llm_name)
        vllm_kw: dict = {
            "max_model_len": JUDGE_MAX_MODEL_LEN,
            "gpu_memory_utilization": JUDGE_GPU_MEM_UTIL,
        }
        if extra_args:
            vllm_kw["extra_args"] = extra_args
        if extra_env:
            vllm_kw["extra_env"] = extra_env
        with vllm_server(self.llm_name, **vllm_kw) as llm_url:
            client, http_client = _make_judge_client(OpenAI, llm_url)
            try:
                client.models.list()  # block until the server is ready to serve

                def grade_fn(r):
                    aliases = stored_aliases(r["aliases"], bare_as_list=getattr(self, "bare_alias_as_list", False))
                    prompt = GRADING_PROMPT_TEMPLATE.format(
                        question=r["question"],
                        answer=r["answer"],
                        aliases=", ".join(aliases),
                        transcription=r["transcription"],
                    )
                    # Retry transient HTTP / malformed-JSON errors; rows that still fail stay scored 0 (preserving n)
                    # and are counted in summary['judge_errors'].
                    grade = None
                    last_err = ""
                    for attempt in range(JUDGE_MAX_ATTEMPTS):
                        try:
                            resp = client.chat.completions.create(
                                model=self.llm_name,
                                messages=[{"role": "user", "content": prompt}],
                                response_format={"type": "json_object"},
                                **JUDGE_SAMPLING,
                            )
                            # raises on an invalid verdict -> retried, then counted (schema v2)
                            grade = parse_judge_reply(resp.choices[0].message.content, numeric_quality=True)
                            break
                        except Exception as e:  # any failure is retryable here
                            last_err = f"{type(e).__name__}: {e}"[:200]
                            if attempt + 1 < JUDGE_MAX_ATTEMPTS:
                                time.sleep(JUDGE_RETRY_BACKOFF_S * (2**attempt))
                    if grade is None:
                        grade = {
                            "binary": 0,
                            "quality": 1,
                            "reasoning": f"{JUDGE_ERROR_PREFIX} {JUDGE_MAX_ATTEMPTS} attempts -- {last_err}",
                        }
                    tick_progress(ticks)
                    return eval_result_row(
                        r,
                        binary=grade["binary"],
                        quality=grade.get("quality", 1),
                        reasoning=grade.get("reasoning", ""),
                    )

                with ThreadPoolExecutor(max_workers=JUDGE_CONCURRENCY) as pool:
                    eval_results = list(pool.map(grade_fn, results))
            finally:
                if http_client is not None:
                    http_client.close()

        with open(str(self.out_eval.get()), "w") as f:
            for er in eval_results:
                f.write(json.dumps(er) + "\n")

        # Aggregate by category
        cats: dict[str, list] = {}
        for er in eval_results:
            cats.setdefault(er["category"], []).append(er)
        summary = {}
        for cat, items in cats.items():
            summary[cat] = {
                "n": len(items),
                "accuracy": sum(i["binary_correct"] for i in items) / len(items),
                "avg_quality": sum(i["quality_score"] for i in items) / len(items),
            }
        n = len(eval_results)
        summary["overall"] = {
            "n": n,
            "accuracy": sum(i["binary_correct"] for i in eval_results) / n if n else 0.0,
            "avg_quality": sum(i["quality_score"] for i in eval_results) / n if n else 0.0,
        }
        # WHICH GRADER PRODUCED THIS NUMBER, in the data rather than in a naming convention.
        # AliasMatchGrading deliberately emits this identical schema so it can be a drop-in for the
        # tail of the pipeline -- which also made the two indistinguishable once the number left the
        # job, and a judged score and an alias score differ by ~6 pts on base. The grader was
        # recoverable only from the `quick_` tag prefix, and that has now caused the same misreading
        # twice. `_grader_block` is shared with AliasMatchGrading so the two can never drift.
        summary["grader"] = _grader_block("llm_judge", model=self.llm_name)
        # How often the JUDGE failed, kept rather than hidden. A request/parse error is caught above
        # and written as {"binary": 0, ...}, i.e. "the judge broke" is recorded as "the model got it
        # wrong" -- a strictly downward bias that nothing surfaced. Measured 2026-09-18: 18 of 78
        # tags carry 1-2 such rows per 1000 (<=0.2 pt, so no published number moves), but the count
        # belongs in the summary so a future run that errors on 30% of rows is visible instead of
        # looking like a collapse.
        summary["judge_errors"] = sum(
            1 for er in eval_results if str(er.get("reasoning", "")).startswith(JUDGE_ERROR_PREFIX)
        )
        check_judge_error_rate(summary["judge_errors"], n)
        with open(str(self.out_summary.get()), "w") as f:
            json.dump(summary, f, indent=2)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _question_set(dataset_name: str, split: str, llm_name: str, max_examples: int | None) -> tk.Path:
    """The benchmark questions: load -> LLM preprocess -> (optional) subsample, each stage registered."""
    # 1. Load the full dataset
    raw = LoadRawDataset(dataset_name=dataset_name, split=split)
    tk.register_output("benchmark/raw_dataset", raw.out_hf)

    # 2. LLM preprocessing on the FULL dataset (cached; reused across subsamples)
    preprocess = llm_preprocess(in_hf=raw.out_hf, llm_name=llm_name)
    tk.register_output("benchmark/preprocessed", preprocess.out_hf)

    # 2b. Reproducible random subsample AFTER preprocessing, so changing the sample size/seed
    # only re-runs this cheap step rather than the whole preprocess.
    data = preprocess.out_hf
    if max_examples is not None:
        data = SubsampleDataset(in_hf=preprocess.out_hf, n=max_examples).out_hf
        tk.register_output("benchmark/sampled", data)
    return data


def llm_grading(in_json: tk.Path, llm_name: str = "google/gemma-4-31B-it") -> LLMGrading:
    """The ``LLMGrading`` of ``in_json``: a job submitted before the bare-alias fix keeps its prompt (hash and rows),
    every new one passes a bare alias as one alias."""
    from .hashing.legacy_pins import pinned_or_default

    return pinned_or_default(LLMGrading, "bare_alias_as_list", False, in_json=in_json, llm_name=llm_name)


def _grade(prefix: str, in_json: tk.Path, llm_name: str) -> LLMGrading:
    """Grade a transcription with ``llm_name``; registers ``<prefix>/eval_results`` and ``<prefix>/summary``."""
    grading = llm_grading(in_json, llm_name)
    tk.register_output(f"{prefix}/eval_results", grading.out_eval)
    tk.register_output(f"{prefix}/summary", grading.out_summary)
    return grading


@_fusable_eval(lambda a: f"kb_{a['tag']}")
def knowledge_benchmark_py(
    dataset_name: str = "triviaqa",
    split: str = "validation",
    llm_name: str = "google/gemma-4-31B-it",
    whisper_model: str = "large-v3-turbo",
    max_examples: int | None = None,
    moshi_checkpoint: tk.Path | None = None,
    checkpoint_step: int | None = None,
    #: Overlay layout of ``moshi_checkpoint``: "lora" (adapter) or "full" (whole state dict).
    #: Must match the ARM; see resolve_lora. Default keeps existing LoRA hashes.
    moshi_overlay_kind: str = "lora",
    pplex_checkpoint: tk.Path | None = None,
    pplex_step: int | None = None,
    audex_checkpoint: tk.Path | None = None,
    audex_step: int | None = None,
    tag: str = "moshi_base",
    speech_backend=MOSHI_BACKEND,
    unmute_llm: str | None = None,
    code_version: int = 1,
    grade_references: bool = False,
    batch_size: int | None = None,
    audex_base_speech: bool = False,
    audex_base_s2s: bool = False,
    monologue: bool = False,
    storage: str = "hf",
    ffmpeg_path: tk.Path | None = None,
    inference_seed: int | None = None,
    text_logits_first_n: int | None = None,
    lead_in_s: float | None = None,
    data: tk.Path | None = None,
    data_label: str | None = None,
    data_n: int | None = None,
    asr: str | None = "default",
):
    """Build the knowledge benchmark pipeline.

    Imports venvs and speakers from synthetic_train_data to reuse existing jobs.

    The data stages (load -> preprocess -> subsample -> TTS) are model-independent and shared
    across runs (registered under ``benchmark/...``); the model-dependent stages
    (Moshi -> Whisper -> grading) are namespaced under ``benchmark/<tag>/...`` so a base and a
    fine-tuned run coexist without clobbering each other.

    Args:
        moshi_checkpoint: a ``MoshiFinetune.out_rundir`` to benchmark a fine-tuned (LoRA) model.
            ``None`` benchmarks the base ``kyutai/moshiko``.
        checkpoint_step: which fine-tune checkpoint step to use (``None`` = latest).
        tag: output namespace for the model-dependent stages (e.g. ``moshi_base`` / ``moshi_ft``).
        storage: ``"hf"`` (default) or ``"wav"``, hashed into the question TTS and the reply job. Replies are one arrow
            clip store either way; the question TTS is one arrow store of the float samples under ``"hf"``, and under
            ``"wav"`` loose 16-bit wavs only for the question sets that already have them (``legacy_pins``), else
            ``"hf_pcm16"`` (the same samples, one store). Readers take every layout (``clip_store.open_clips``).
            ⚠ The pre-existing call sites pass ``"wav"`` to keep their hashes: removing it re-runs that benchmark.
        ffmpeg_path: our own ``InstallFFmpeg`` build, handed to the question-TTS job so torchcodec
            can load without the NODE providing FFmpeg. With this (plus nvidia-npp-cu12 in the
            venv) the job no longer needs ``requires: ["system_ffmpeg"]`` and stops being pinned to
            c23g. Hash-excluded at ``None`` on the job, so passing it re-runs only the tag that
            opts in.
        inference_seed: RNG seed for the model's decoding. ``None`` (default) is the
            historical unseeded behaviour. ⚠ Only the **lib** (``offline_module``) and served backends
            honour it -- the fork drivers (``offline_script``) have their own argparse and are not sent
            ``--seed`` (they would exit(2) after the GPU is allocated), so a fork-backend tag given a seed
            is refused at graph build (it used to be dropped silently: a tag that claims a seed it never
            had). Hash-excluded at ``None``, so it re-runs only the tag that opts in.

            **The standing rule (2026-09-15):
            pass ``inference_seed=KNOWLEDGE_INFERENCE_SEED`` on NEW tags; never retro-seed an
            existing one.** Retro-seeding re-runs ~30 already-scored numbers and not one of them
            would reproduce, because they were produced unseeded -- so it buys nothing and costs
            every historical comparison. The precedent is E8: apply a determinism fix where it
            changes nothing, and gate the honest version on a new tag.
            **Seeded and unseeded numbers must never appear in the same table.**

            Note the seeding capability is not theoretical -- FDB has used it in production since
            ``seed_variance_py`` (3 models x 3 seeds), one of them through the offline lib driver.
            It is the knowledge line that has 43 unseeded call sites and zero seeded ones.
        text_logits_first_n: also run a small text-logit PROBE (PersonaPlex lib driver only): one extra
            ``SpeechInference`` with this benchmark's own inference arguments on the first N clips of its shard 0
            (``max_clips``), dumping the inner-monologue text logits of every frame (``dump_text_logits``;
            ~25 MB/clip). Same shard, batch and seed as the scored run, so its replies are the scored replies of
            those clips (indices 0, 2, 4, ... for the 2-shard layout) and the logits line up with the
            transcripts/judgements. Outputs ``benchmark/text_probs/<tag>/{text_logits,moshi_output}``. None (default)
            declares nothing, so no existing job moves.
        lead_in_s: user-channel silence before the question (knowledge at depth: the question arrives this many
            seconds into the clip). None (default) = SpeechInference's 2 s, not passed, so no existing job moves.
        data / data_label / data_n: an already prepared question set (an ``LLMPreprocess`` out_hf, e.g. the broad
            knowledge-RL held-out set) instead of ``dataset_name``'s load -> preprocess ->
            subsample. Its TTS registers under ``benchmark/<data_label>/tts_output`` (the default TriviaQA paths would
            collide), the model stages under ``benchmark/llm_judge/n<data_n>/<tag>/``; the summary's per-``category``
            accuracies are the per-set numbers. None (default) = the original path, unchanged.
        asr: the reply ASR. "default" = :data:`KNOWLEDGE_DEFAULT_ASR` (Parakeet v3) for new replies, faster-whisper
            ``whisper_model`` for replies whose inference job existed on 2026-10-29 (``knowledge_whisper_tags``: they
            keep their hash and table; keyed by the inference job, so renaming an arm changes nothing); None = Whisper;
            a ``PARAKEET_MODELS`` entry = Parakeet. Changes only the transcription and grading jobs (the inference job
            is shared), so a Parakeet re-score of an existing tag runs ASR + grading only. Each ASR writes its own
            table: never compare tags scored with different ASR.
    """
    from speech_llm.full_duplex.sis_recipe.doriank.pipelines import make_speakers
    from speech_llm.full_duplex.sis_recipe.doriank.venvs import chatterbox_venv, moshi_venv

    from .hashing.legacy_pins import pinned_or_default

    # "default" is resolved once the reply-producing job exists (default_knowledge_asr: keyed by that job, not the tag)
    resolve_asr, bench_n = asr == "default", (data_n if data is not None else max_examples)
    if resolve_asr:
        asr = None
    tts_alias = "benchmark/tts_output"
    with exclude_from_fusion():
        if data is not None:  # a prepared question set (docstring: data / data_label / data_n)
            assert data_label and data_n and max_examples is None, (data_label, data_n, max_examples)
            tts_alias = f"benchmark/{data_label}/tts_output"
            _bench = bench_out_prefix("llm_judge", data_n, asr=asr)
        else:
            data = _question_set(dataset_name, split, llm_name, max_examples)
            # Registered under the grader and sample size, so `ls output/benchmark` shows the partition.
            _bench = bench_out_prefix("llm_judge", max_examples, asr=asr)

        # 3. Speaker voice (reuse existing speaker pool)
        speakers = make_speakers()

        # 4. TTS synthesis (shared across all models; kept outside any enclosing FusedJobs so
        # unfinished preprocessing + TTS on a new question set stay shared and acyclic).
        tts_kw = {
            "venv_python_path": chatterbox_venv(),
            "in_hf": data,
            "speaker_dir": speakers.out_dir,
            "ffmpeg_path": ffmpeg_path,
            "env_ffmpeg_path": InstallFFmpeg().out_path,
        }
        # legacy pin: storage="wav" keeps the loose wavs of the question sets synthesised that way; else packed
        tts = (
            pinned_or_default(ChatterboxSingleSpeakerInference, "storage", "wav", **tts_kw)
            if storage == "wav"
            else ChatterboxSingleSpeakerInference(storage=storage, **tts_kw)
        )
        tk.register_output(tts_alias, tts.out_dir)

    # --- base Audex-2B native SPEECH-in reference (speech-in question audio -> Audex audio-QA -> text) ---
    # Answers the SAME tts_output question wavs through Audex's own NV-Whisper->audio-model->text path,
    # then grades the text answer directly (no Whisper -- it already answers in text). The base-model
    # speech-knowledge ceiling to compare the AudexDuplex graft's ASR-of-reply score against.
    if audex_base_speech:
        from .audex_speech_qa import AudexSpeechQA

        qa = AudexSpeechQA(in_dir=tts.out_dir, reference_data=data)
        tk.register_output(f"{_bench}/{tag}/transcription", qa.out_json)
        _grade(f"{_bench}/{tag}", qa.out_json, llm_name)
        return

    # --- base Audex-2B native SPEECH-to-SPEECH cascade (true apples-to-apples: pays the speech round-trip
    # + ASR loss like the FD models). Question audio -> Audex audioqa->audiogen->decoder -> reply wav ->
    # existing Whisper -> grade.
    if audex_base_s2s:
        from .audex_speech_s2s import AudexSpeechS2S

        s2s = AudexSpeechS2S(in_dir=tts.out_dir)
        if resolve_asr:
            asr = default_knowledge_asr(s2s.out_dir)
            _bench = bench_out_prefix("llm_judge", bench_n, asr=asr)
        tk.register_output(f"{_bench}/{tag}/s2s_wavs", s2s.out_dir)
        transcription = WhisperTranscription(
            venv_python_path=asr_venv_python(asr),
            in_dir=s2s.out_dir,
            reference_data=data,
            model_size=whisper_model,
            asr=asr,
        )
        tk.register_output(f"{_bench}/{tag}/transcription", transcription.out_json)
        _grade(f"{_bench}/{tag}", transcription.out_json, llm_name)
        return

    # --- model-dependent stages (namespaced by tag) -------------------------

    # A fork driver never sees the seed (SpeechInference._offline drops it; check_offline_driver_cli): refuse it here,
    # at graph build, instead of declaring a "seeded" tag that runs unseeded.
    assert inference_seed is None or speech_backend.offline_module or not speech_backend.offline_script, (
        f"{tag}: inference_seed={inference_seed} on fork-driver backend {speech_backend.name!r} "
        f"(offline_script={speech_backend.offline_script!r}); only lib (offline_module) and served backends take a seed"
    )

    # Optional trained-weights overlay for a fine-tuned model (shared resolvers). PersonaPlex
    # uses a partial state_dict (trained_heads.safetensors, no config); Moshi uses a LoRA adapter.
    if audex_checkpoint is not None:
        lora_weights, lora_config = resolve_audex_weights(audex_checkpoint, audex_step), None
    elif pplex_checkpoint is not None:
        lora_weights, lora_config = resolve_personaplex_weights(pplex_checkpoint, pplex_step), None
    else:
        lora_weights, lora_config = resolve_lora(moshi_checkpoint, checkpoint_step, moshi_overlay_kind)

    # 5. Moshi inference (sharded across GPUs for throughput; a cloud realtime backend
    # runs as a single login-node mini_task, so it is not sharded).
    inference_venv = speech_backend.inference_venv() if speech_backend.inference_venv else moshi_venv()
    # Single shard for a cloud API (one login-node mini_task) or a RAG backend (one shared
    # vLLM retrieval server); otherwise shard across GPUs for throughput.
    single = speech_backend.single_shard
    # Single-shard backends (cloud realtime API; MoshiRAG's serial retrieval pump) have no batched
    # path -- force B=1 there regardless of the caller / the SpeechInference default, so a batched
    # default can't leak into the RAG eval (the worker asserts batch_size==1; see
    # moshirag/offline_inference.py, and the graph-build guard in speech_inference.py).
    if single:
        batch_size = 1
    _bs_kw = {} if batch_size is None else {"batch_size": batch_size}
    _oracle_kw = {"oracle_dataset": data} if speech_backend.needs_oracle_dataset else {}
    inference_kwargs = dict(
        venv_python_path=inference_venv,
        **_bs_kw,
        **_oracle_kw,
        in_dir=tts.out_dir,
        storage=storage,
        seed=inference_seed,
        lora_weights=lora_weights,
        lora_config=lora_config,
        # SpeechInference infers offline-vs-server from offline_script/module presence (no
        # explicit `backend`): an offline backend keeps Moshi's default script (or rides its
        # offline_module); a pure server backend, or one naming a released repo, streams.
        **offline_routing_kwargs(speech_backend),
        offline_extra_args=speech_backend.offline_extra_args,
        extra_inputs=speech_backend.extra_inputs,
        server=speech_backend.server,
        file_client=speech_backend.file_client,
        ws_url=speech_backend.ws_url,
        unmute_llm=unmute_llm,
        cloud_api=speech_backend.cloud_api,
        retrieval_llm=speech_backend.retrieval_llm,
        rqmt_override=speech_backend.rqmt_override,
        code_version=code_version,
        # knowledge at depth (2026-10-01): the question starts lead_in_s into the clip (user-channel silence before
        # it); None keeps SpeechInference's own 2 s default and every existing hash
        **({} if lead_in_s is None else {"lead_in_s": lead_in_s}),
    )
    num_shards = 1 if single else 2
    moshi_out = sharded_knowledge_inference(num_shards=num_shards, **inference_kwargs)
    if resolve_asr:
        asr = default_knowledge_asr(moshi_out)
        _bench = bench_out_prefix("llm_judge", bench_n, asr=asr)
    tk.register_output(f"{_bench}/{tag}/moshi_output", moshi_out)

    if text_logits_first_n is not None:
        rqmt_override = inference_kwargs.pop("rqmt_override")
        probe = SpeechInference(
            mode="knowledge",
            **({} if num_shards == 1 else {"shard": 0, "num_shards": num_shards}),
            max_clips=text_logits_first_n,
            dump_text_logits=True,
            **inference_kwargs,
        )
        probe.rqmt = {**probe.rqmt, **(rqmt_override or {}), "time": 2}
        tk.register_output(f"benchmark/text_probs/{tag}/text_logits", probe.out_text_logits)
        tk.register_output(f"benchmark/text_probs/{tag}/moshi_output", probe.out_dir)

    # 6. Whisper transcription
    transcription = WhisperTranscription(
        venv_python_path=asr_venv_python(asr),
        in_dir=moshi_out,
        reference_data=data,
        model_size=whisper_model,
        asr=asr,
    )
    tk.register_output(f"{_bench}/{tag}/transcription", transcription.out_json)
    KNOWLEDGE_TRANSCRIPTIONS[f"{_bench}/{tag}"] = transcription
    KNOWLEDGE_QUESTION_SETS[f"{_bench}/{tag}"] = (data, tts)

    # 7. LLM grading
    KNOWLEDGE_GRADINGS[f"{_bench}/{tag}"] = _grade(f"{_bench}/{tag}", transcription.out_json, llm_name)

    # Optional: ALSO score the INNER-MONOLOGUE TEXT (VoiceBench-paper protocol) alongside ASR-of-reply,
    # under a *_monologue tag, so both are reported (moshi-family only -- needs the run_pairs text dump).
    if monologue:
        mono_t = MonologueTranscription(in_dir=moshi_out, reference_data=data)
        tk.register_output(f"{_bench}/{tag}_monologue/transcription", mono_t.out_json)
        _grade(f"{_bench}/{tag}_monologue", mono_t.out_json, llm_name)

    # Optional: also score the RETRIEVED REFERENCE strings directly (the oracle ceiling of retrieval
    # vs. how well the model verbalizes them). Only meaningful for a RAG backend -- its engine writes a
    # per-clip `<i>.json` trace carrying `reference_text`; other backends have no such trace.
    if grade_references:
        ref_transcription = ReferenceStringTranscription(in_dir=moshi_out, reference_data=data)
        tk.register_output(f"{_bench}/{tag}_references/transcription", ref_transcription.out_json)
        _grade(f"{_bench}/{tag}_references", ref_transcription.out_json, llm_name)

"""Synthetic knowledge dialogues as PersonaPlex training rows (ablation ab_epad1_know30, 2026-09-25).

Goal: 30% of each batch from the synthetic knowledge dialogues, adapted to PersonaPlex's row format.
PersonaPlex trains on rows that carry a HYBRID system prompt (voice + role text);
the TTS'd TriviaQA-train dialogues carry neither. ``KnowledgeDialogueCodes`` gives them both, the way the
PersonaPlex paper built its own QA data (arXiv 2602.06053, section 3.2):

  * role text: the paper's fixed QA role, verbatim -- "We use a fixed role for this dataset: 'You are a wise and
    friendly teacher. Answer questions or provide advice in a clear and engaging way.'" It is also the engine's
    DEFAULT_SYSTEM_PROMPT, i.e. the prompt the knowledge benchmark runs every PersonaPlex model with, so the
    knowledge rows teach "teacher prompt -> answer" while the JRE rows keep their podcast personas;
  * voice: the paper clones "a randomly chosen voice sample for each role" with Chatterbox and uses that sample as
    the agent's voice prompt. Our corpus clones ONE assistant voice (``pipelines.DEFAULT_SPEAKER_ALIAS``), so every
    knowledge row gets that reference clip as its voice prompt, encoded like the JRE voices. It is not cut from any
    dialogue, so it cannot leak a row's content;
  * audio + text: the JRE rows' conventions (loudness, offline Mimi encode) plus the A21 clamp that a codes
    corpus can only get at build time. See the worker ``data.corpora.knowledge_codes`` for each step.
"""

from __future__ import annotations

from typing import ClassVar
import json
import os
import subprocess

from sisyphus import Job, Task, tk

from .common import MarkerProgress, RqmtUnhashed, job_progress_fraction, worker_env

#: PersonaPlex's QA role, verbatim from the paper (section 3.2.1) and ``personaplex.engine.DEFAULT_SYSTEM_PROMPT``.
PERSONAPLEX_QA_ROLE = (
    "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way."
)


MAX_BATCH_VARIANTS = 8  # the worker's limit (``knowledge_codes.MAX_BATCH_VARIANTS``)


def _batches_variants(batch_variants, user_augment) -> bool:
    """The option takes effect only with 1..``MAX_BATCH_VARIANTS`` ``user_augment`` variants (else False, as before)."""
    return (
        bool(batch_variants) and user_augment is not None and 1 <= int(user_augment["variants"]) <= MAX_BATCH_VARIANTS
    )


class KnowledgeDialogueCodes(Job):
    """TTS'd knowledge dialogues (``MoshiAnnotate`` waveform corpora) -> one PersonaPlex codes corpus.

    ``corpora``: ``[(name, annotated dataset dir)]``, concatenated in this order (every row of each; for the v6
    corpus the per-template weights are the slices' row shares, so all rows = the merged corpus). ``voice_dir`` +
    ``voice_alias``: the TTS speaker dir and the assistant's alias (``<dir>/<alias>.wav``, the clip Chatterbox
    cloned). ``system_prompt``: the role text of every row. ``loudness_norm``: the ingest's dict
    (``synthetic_train_data.PODCAST_INGEST["loudness_norm"]``). Output ``out_dir`` (dataset) + ``out_summary``.

    v7 (2026-09-28: random assistant voices + the JRE user augmentation), all three opt-in and hash-excluded
    when None (the v6 job keeps its hash):
      * ``assistant_audio``: ``[(name, KnowledgeVoiceConvert.out_dir)]`` with the SAME names as ``corpora``: each
        row's assistant channel is read from there (row-aligned, ids checked) instead of the annotated corpus;
      * ``voice_pool``: ``KnowledgeVoicePool.out_dir`` (then ``voice_dir`` / ``voice_alias`` must be None): each
        row's voice prompt = its pool voice's codes (the ``voice`` the conversion recorded), plus a ``voice_id``
        column (``data.corpora.knowledge_concat`` groups by it);
      * ``user_augment`` (+ ``noise_pool``): the ingest's ``{"variants", "seed", "augment"}`` dict: stored augmented
        variants of the USER channel (``codes_user_aug``, ``n_user_aug``, ``user_aug_json``) made by the ingest's
        own ``podcast_mimi_encode.augment_user_variants`` from the TTS waveform, encoded like the clean codes.

    ``user_words`` (2026-10-12: future synthetic and knowledge corpora always carry the user side's
    word timings; ON for every new declaration): the rows also carry the TTS questioner's words --
    ``alignments_other`` + ``other_ok``, the JRE windows' layout, which the user-text head reads -- taken from the
    annotated corpora's own ``alignments_other`` (``MoshiAnnotate(user_words=True)``: Whisper on the user channel),
    clamped and cut as the assistant's. Every input corpus must carry them (the worker refuses otherwise). Hashed only
    when True: ``user_words=False`` = the v6 / v7 jobs (declared before; those call sites pin it).

    ``batch_variants`` (2026-12-05: ON for every new declaration; it has an effect only with ``user_augment`` of 1..8
    variants, else it is stored False): encode a row's V user variants as ONE Mimi batch instead of V pairs (clean
    assistant, variant), whose assistant half is discarded: V - 1 fewer encode calls per row and no second encode of the
    clean ``a``. NOT bit-identical (Mimi's codes depend on the batch shape and row index: measured on 44 real rows,
    0.22% of the variants' tokens differ; accepted). Hashed only when True: ``batch_variants=False`` = the jobs declared
    before (the v6 / v7 call sites pin it). ``data.corpora.knowledge_codes.user_variant_columns``.
    """

    def __init__(
        self,
        *,
        corpora: list,
        voice_dir: tk.Path | None,
        voice_alias: str | None,
        venv_python_path: tk.Path,
        loudness_norm: dict,
        system_prompt: str = PERSONAPLEX_QA_ROLE,
        voice_sec: float = 4.0,
        max_sec: float = 60.0,
        assistant_audio: list | None = None,
        voice_pool: tk.Path | None = None,
        user_augment: dict | None = None,
        noise_pool: tk.Path | None = None,
        user_words: bool = True,
        batch_variants: bool = True,
    ):
        """Arguments: see the class docstring. Asserts the opt-in combinations that make no sense (a voice pool
        without the converted assistant audio, a noise pool without noise draws)."""
        names = [n for n, _ in corpora]
        assert len(set(names)) == len(names), f"corpus names must be unique: {names}"
        self.corpora = [(str(n), p) for n, p in corpora]
        assert (voice_pool is None) == (voice_dir is not None and voice_alias is not None), (
            "exactly one voice source: voice_dir + voice_alias (one voice) or voice_pool (per-row voices)"
        )
        self.voice_dir = voice_dir
        self.voice_alias = None if voice_alias is None else str(voice_alias)
        self.venv_python_path = venv_python_path
        self.loudness_norm = dict(loudness_norm)
        self.system_prompt = str(system_prompt)
        self.voice_sec = float(voice_sec)
        self.max_sec = float(max_sec)
        if assistant_audio is not None:
            assert [str(n) for n, _ in assistant_audio] == names, "assistant_audio names must match corpora, in order"
            assistant_audio = [(str(n), p) for n, p in assistant_audio]
        assert voice_pool is None or assistant_audio is not None, "voice_pool reads the voices assistant_audio used"
        self.assistant_audio = assistant_audio
        self.voice_pool = voice_pool
        self.user_augment = None if user_augment is None else dict(user_augment)
        if self.user_augment is not None:
            assert "noise_pool" not in self.user_augment, "pass the noise pool as noise_pool= (a tk.Path)"
            draws_noise = float(self.user_augment.get("augment", {}).get("noise_prob", 0.0)) > 0.0
            assert draws_noise == (noise_pool is not None), "noise_pool goes with a nonzero noise_prob"
        else:
            assert noise_pool is None, "noise_pool without user_augment"
        self.noise_pool = noise_pool
        self.user_words = bool(user_words)
        self.batch_variants = _batches_variants(batch_variants, user_augment)
        self.out_dir = self.output_path("dataset", directory=True)
        self.out_summary = self.output_path("summary.json")
        # One GPU for the offline Mimi encode (~327 h of stereo audio for the v6 corpus); decode, loudness and the
        # clamp run in CPU threads beside it. Small GPU memory: Mimi alone. With user_augment: 1 + variants encodes per
        # row and the augmentation in the CPU threads (the noise pool is staged on node-local disk first).
        self.rqmt = {"gpu": 1, "cpu": 8, "mem": 48, "time": 8 if user_augment is None else 16, "gpu_mem_gb": 20}

    @classmethod
    def hash(cls, parsed_args):
        d = dict(parsed_args)
        for k in ("assistant_audio", "voice_pool", "user_augment", "noise_pool"):
            if d.get(k) is None:
                d.pop(k, None)  # v7's opt-ins: absent at the default, so the v6 corpus keeps its hash
        if not d.get("user_words"):
            d.pop("user_words", None)  # False = the v6 / v7 jobs (before 2026-10-12): their hashes are unchanged
        if not _batches_variants(d.get("batch_variants"), d.get("user_augment")):
            d.pop("batch_variants", None)  # False (every job before 2026-12-05) or nothing to batch: hashes unchanged
        return super().hash(d)

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        return job_progress_fraction(self)

    def info(self):
        f = job_progress_fraction(self)
        return None if f is None else f"{100 * f:.1f}% of rows encoded"

    def run(self):
        """Run the worker once over every corpus; each opt-in (``getattr``: jobs pickled before it existed lack the
        attribute) adds its worker flag."""
        env = worker_env(offline=False)
        if getattr(self, "voice_pool", None) is not None:
            voice_args = ["--voice_pool", self.voice_pool.get_path()]
        else:
            voice_wav = os.path.join(self.voice_dir.get_path(), self.voice_alias + ".wav")
            if not os.path.isfile(voice_wav):
                raise RuntimeError(f"voice clip not found: {voice_wav}")
            voice_args = ["--voice_wav", voice_wav]
        extra = []
        for n, p in getattr(self, "assistant_audio", None) or []:
            extra += ["--assistant_audio", f"{n}={p.get_path()}"]
        if getattr(self, "user_augment", None) is not None:
            aug = dict(self.user_augment)
            if self.noise_pool is not None:
                aug["noise_pool"] = self.noise_pool.get_path()
            extra += ["--user_augment", json.dumps(aug, sort_keys=True)]
        if getattr(self, "user_words", False):
            extra += ["--user_words"]
        if getattr(self, "batch_variants", False):
            extra += ["--batch_variants"]
        cmd = [
            self.venv_python_path.get(),
            "-m",
            "speech_llm.full_duplex.data.corpora.knowledge_codes",
            "--out",
            self.out_dir.get_path(),
            *voice_args,
            *extra,
            "--voice_sec",
            str(self.voice_sec),
            "--system_prompt",
            self.system_prompt,
            "--loudness_norm",
            json.dumps(self.loudness_norm, sort_keys=True),
            "--max_sec",
            str(self.max_sec),
            "--device",
            "cuda",
            "--progress",
            "progress.json",
        ] + [f"{n}={p.get_path()}" for n, p in self.corpora]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)
        # the worker writes summary.json beside the dataset dir, i.e. into output/
        if not os.path.isfile(self.out_summary.get_path()):
            raise RuntimeError(f"worker wrote no {self.out_summary.get_path()}")


class SftDialogueCodes(Job):
    """Cells of the SFT dialogue corpus (``sft_pipeline``, the corpus of Haru instruction SFT) -> one PersonaPlex codes
    corpus, built like ``KnowledgeDialogueCodes``'s rows (worker ``data.corpora.sft_dialogue_codes``: steps and
    columns there), so the PersonaPlex loader and the RL SFT anchor read it as they read Open Yap.

    ``cells``: ``[(name, cell dataset)]``; per cell, ``per_cell`` rows drawn (seeded by ``seed`` and the name) from Haru
    instruction SFT's ``split`` (``"train"``; ``"heldout"`` = the 1 in ``heldout_every`` held out by id hash,
    ``haru.sft_data.heldout``, for evaluation sets) whose system prompt is in ``prompt_lang``. ``voice_dir``: the
    corpus's voice pool (``SftCorpus.pool.out_dir``); each row's voice prompt is its assistant voice clip, ``voice_sec``
    long. ``loudness_norm`` / ``user_augment`` (+ ``noise_pool``): the ingest's dicts. Each dialogue is cut at
    ``max_sec``. Rows carry both sides' words and no other side's prompt: never swapped. Output ``out_dir`` (dataset) +
    ``out_summary``. ``distractors`` + ``distractor_speech``: ``keep_talking.plan``'s rows, mixed into the user side."""

    #: ``split`` (2026-12-05) and the distractor inputs hash only when they differ from every earlier build
    __sis_hash_exclude__: ClassVar[dict] = {"split": "train", "distractors": None, "distractor_speech": None}

    def __init__(
        self,
        *,
        cells: list,
        voice_dir: tk.Path,
        venv_python_path: tk.Path,
        loudness_norm: dict,
        user_augment: dict,
        noise_pool: tk.Path | None,
        per_cell: int,
        prompt_lang: str = "en",
        heldout_every: int = 25,
        seed: int = 0,
        voice_sec: float = 4.0,
        max_sec: float = 60.0,
        split: str = "train",
        distractors: tk.Path | None = None,
        distractor_speech: tk.Path | None = None,
    ):
        assert split in ("train", "heldout"), split
        assert (distractors is None) == (distractor_speech is None), "a distractor plan goes with its speech"
        self.distractors = distractors
        self.distractor_speech = distractor_speech
        names = [n for n, _ in cells]
        assert len(set(names)) == len(names), f"cell names must be unique: {names}"
        self.cells = [(str(n), p) for n, p in cells]
        self.voice_dir = voice_dir
        self.venv_python_path = venv_python_path
        self.loudness_norm = dict(loudness_norm)
        self.user_augment = dict(user_augment)
        assert "noise_pool" not in self.user_augment, "pass the noise pool as noise_pool= (a tk.Path)"
        draws_noise = float(self.user_augment.get("augment", {}).get("noise_prob", 0.0)) > 0.0
        assert draws_noise == (noise_pool is not None), "noise_pool goes with a nonzero noise_prob"
        self.noise_pool = noise_pool
        self.per_cell = int(per_cell)
        self.prompt_lang = str(prompt_lang)
        self.heldout_every = int(heldout_every)
        self.seed = int(seed)
        self.voice_sec = float(voice_sec)
        self.max_sec = float(max_sec)
        self.split = str(split)
        self.out_dir = self.output_path("dataset", directory=True)
        self.out_summary = self.output_path("summary.json")
        # one GPU for the offline Mimi encode (1 + variants encodes per row; ~4 rows/s of 60 s expected from
        # KnowledgeDialogueCodes v7's 11.9 rows/s of ~20 s); decode, loudness and augmentation in CPU threads
        self.rqmt = {"gpu": 1, "cpu": 8, "mem": 48, "time": 4, "gpu_mem_gb": 20}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        return job_progress_fraction(self)

    def info(self):
        f = job_progress_fraction(self)
        return None if f is None else f"{100 * f:.1f}% of rows encoded"

    def worker_cmd(self, *, out: str, device: str = "cuda", per_cell: int | None = None) -> list[str]:
        """The worker's command line (``run``; a guard runs it on a few rows with ``per_cell`` / ``device``)."""
        aug = dict(self.user_augment)
        if self.noise_pool is not None:
            aug["noise_pool"] = self.noise_pool.get_path()
        plan = getattr(self, "distractors", None)  # a job pickled before the distractor inputs existed
        mix = [] if plan is None else ["--distractors", plan.get_path(),
                                       "--distractor_speech", self.distractor_speech.get_path()]  # fmt: skip
        return [
            self.venv_python_path.get(), "-m", "speech_llm.full_duplex.data.corpora.sft_dialogue_codes",
            "--out", out,
            "--voice_dir", self.voice_dir.get_path(),
            "--voice_sec", str(self.voice_sec),
            "--loudness_norm", json.dumps(self.loudness_norm, sort_keys=True),
            "--user_augment", json.dumps(aug, sort_keys=True),
            "--per_cell", str(self.per_cell if per_cell is None else per_cell),
            "--prompt_lang", self.prompt_lang,
            "--heldout_every", str(self.heldout_every),
            "--split", getattr(self, "split", "train"),  # a job pickled before split existed
            "--seed", str(self.seed),
            "--max_sec", str(self.max_sec),
            "--device", device,
            "--progress", "progress.json",
        ] + mix + [f"{n}={p.get_path()}" for n, p in self.cells]  # fmt: skip

    def run(self):
        cmd = self.worker_cmd(out=self.out_dir.get_path())
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=worker_env(offline=False), check=True)
        if not os.path.isfile(self.out_summary.get_path()):
            raise RuntimeError(f"worker wrote no {self.out_summary.get_path()}")


class OwnReplyCodes(RqmtUnhashed, Job):
    """A PersonaPlex policy's OWN replies to the user side of a codes corpus (``SftDialogueCodes`` output) -> a codes
    corpus of the same rows with the assistant channel and its words replaced (worker
    ``data.corpora.own_reply_codes``: the steps there). The policy hears each row's clean user channel under
    the row's own prompt and voice, and speaks for itself; every other column is copied, so an SFT arm on the output
    differs from one on ``data`` only in whose replies it learns.

    ``overlay`` + ``lora_rank`` / ``lora_scaling``: the policy (a LoRA checkpoint's weights,
    ``PpxCkpt.weights_path()``).
    ``text_sampler``: ``"t1"`` (T 1, no top-k: what GRPO trains) or ``"released"`` (T 0.7 / top-k 25); audio is the
    model's own sampler. ``batch``: rows per engine call (hashed: the random draws differ between batch sizes).
    ``asr_python``: the NeMo venv (Parakeet word timings). Tasks: ``generate`` (GPUs, one worker per card, resuming per
    batch), ``assemble`` (CPU). Not hashed: ``rqmt``. Output ``out_dir`` (dataset), ``out_summary``,
    ``out_monologue``."""

    def __init__(
        self,
        *,
        data: tk.Path,
        overlay: tk.Path,
        lora_rank: int,
        venv_python_path: tk.Path,
        asr_python,
        lora_scaling: float = 2.0,
        text_sampler: str = "t1",
        silence_frames: int = 6,
        batch: int = 48,
        seed: int = 0,
        asr_model: str = "nvidia/parakeet-tdt-0.6b-v3",
        asr_batch: int = 16,  # hashed: batched ASR may change the words
        code_version: int = 1,
        rqmt: dict | None = None,
    ):
        assert text_sampler in ("t1", "released"), text_sampler
        self.data, self.overlay, self.lora_rank, self.lora_scaling = data, overlay, int(lora_rank), float(lora_scaling)
        self.venv_python_path, self.asr_python = venv_python_path, asr_python
        self.text_sampler, self.silence_frames = str(text_sampler), int(silence_frames)
        self.batch, self.seed, self.asr_model, self.asr_batch = int(batch), int(seed), str(asr_model), int(asr_batch)
        self.code_version = int(code_version)
        self.out_dir = self.output_path("dataset", directory=True)
        self.out_summary = self.output_path("summary.json")
        self.out_monologue = self.output_path("monologue.jsonl")
        # PersonaPlex at batch 48 + Parakeet on the same card; resumes per batch across submits
        self.rqmt = rqmt or {"gpu": 1, "cpu": 8, "mem": 64, "time": 24, "gpu_mem_gb": 80}

    def tasks(self):
        yield Task("generate", resume="generate", rqmt=self.rqmt)
        yield Task("assemble", mini_task=False, rqmt={"cpu": 4, "mem": 48, "time": 4})

    def completed_fraction(self):
        return job_progress_fraction(self)

    def _python(self) -> str:
        return self.venv_python_path.get()

    def generate(self):
        from .common import run_cmds_per_gpu, visible_gpus

        gpus = visible_gpus() or [""]
        work = os.path.abspath("gen_work")
        asr = self.asr_python.get() if hasattr(self.asr_python, "get") else str(self.asr_python)
        base = [self._python(), "-m", "speech_llm.full_duplex.data.corpora.own_reply_codes", "generate",
                "--data", self.data.get_path(), "--work", work, "--overlay", self.overlay.get_path(),
                "--lora_rank", str(self.lora_rank), "--lora_scaling", str(self.lora_scaling),
                "--text_sampler", self.text_sampler, "--silence_frames", str(self.silence_frames),
                "--batch", str(self.batch), "--seed", str(self.seed), "--asr_python", asr,
                "--asr_model", self.asr_model, "--asr_batch", str(self.asr_batch),
                "--progress", "progress.json"]  # fmt: skip
        n = len(gpus)
        workers = []
        for k, g in enumerate(gpus):
            env = worker_env(offline=False, pythonpath="lib")
            if g:
                env["CUDA_VISIBLE_DEVICES"] = g
            workers.append(([*base, "--shard", str(k), "--num_shards", str(n)], env))
        run_cmds_per_gpu(workers, log_label="own replies (generate)")

    def assemble(self):
        cmd = [self._python(), "-m", "speech_llm.full_duplex.data.corpora.own_reply_codes", "assemble",
               "--data", self.data.get_path(), "--work", os.path.abspath("gen_work"),
               "--out", self.out_dir.get_path(), "--summary", self.out_summary.get_path(),
               "--monologue", self.out_monologue.get_path()]  # fmt: skip
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=worker_env(offline=False, pythonpath="lib"), check=True)


class KnowledgeConcatMeta(Job):
    """Per-row turn metadata of a ``KnowledgeDialogueCodes`` corpus for concatenating its dialogues back to back
    (ablation ab_epad1_know30_concat, 2026-09-25; worker ``data.corpora.knowledge_concat``).

    The annotated corpora keep only the assistant's words; the TTS outputs keep each turn's speaker / start / end.
    Joined by id (``<name>/<TTS id>``), per codes row: the user's first-turn start, the last (assistant) turn's
    start, the answer end (min of the last word's end and the last turn's end) and ``ok`` (first turn = user, last =
    assistant, last turn ends at the row's last frame +- 2 frames, the last answer has words). Plus the silence
    filler (offline Mimi codes of digital zeros, mid-signal). CPU only, ~minutes (no audio is decoded).

    ``codes``: ``KnowledgeDialogueCodes.out_dir``; ``tts``: ``[(name, ChatterboxInference output)]`` with the SAME
    names as the codes job's corpora. Output ``out_meta`` (meta.npz, row-aligned with ``codes``), ``out_summary``.
    """

    def __init__(self, *, codes: tk.Path, tts: list, venv_python_path: tk.Path):
        names = [n for n, _ in tts]
        assert len(set(names)) == len(names), f"tts names must be unique: {names}"
        self.codes = codes
        self.tts = [(str(n), p) for n, p in tts]
        self.venv_python_path = venv_python_path
        self.out_meta = self.output_path("meta.npz")
        self.out_summary = self.output_path("summary.json")
        self.rqmt = {"cpu": 2, "mem": 16, "time": 1}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        env = worker_env(offline=False)
        cmd = [
            self.venv_python_path.get(),
            "-m",
            "speech_llm.full_duplex.data.corpora.knowledge_concat",
            "--codes",
            self.codes.get_path(),
            "--out",
            self.out_meta.get_path(),
            "--summary",
            self.out_summary.get_path(),
        ] + [f"{n}={p.get_path()}" for n, p in self.tts]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)


class KnowledgeUserWordsCTC(Job):
    """The USER side's word timings of TTS'd knowledge dialogues by CTC forced alignment of the KNOWN script
    (backfill, 2026-10-13, for the knowledge rows; worker
    ``data.corpora.ctc_user_words``: torchaudio's MMS_FA aligner as published, per user turn of the TTS script
    on the annotated user channel inside the turn's TTS span). Chosen over the annotate stage's Whisper user pass
    (``MoshiAnnotateUserWords``) on cost: that pass measured ~1x the assistant pass, ~10 GPU-h for the 60,000 v6 rows,
    above the ~6 GPU-h bound; the two agree on onsets (220 seeded v6 rows: |CTC - Whisper| median 0.48 Mimi frames, 82%
    within 1 frame, 97% within 2).

    ``corpora``: ``[(name, annotated dir, ChatterboxInference dir)]``. Output per corpus ``out_sidecars[name]`` (the
    ``{id, alignments_other, other_ok}`` sidecar ``KnowledgeAttachUserWords`` reads, row-aligned with the annotated
    corpus) + ``out_summary``. The MMS_FA weights come from torch hub (``~/.cache/torch``)."""

    #: drop_rows_with_failed_turns: a row in which any user turn failed to align gets other_ok=False (no user-text
    #: supervision) instead of PAD over that turn. Default for new corpora; False = the sidecars built before
    #: 2026-10-29.
    __sis_hash_exclude__: ClassVar[dict] = {"drop_rows_with_failed_turns": False}

    def __init__(self, *, corpora: list, venv_python_path: tk.Path, drop_rows_with_failed_turns: bool = True):
        names = [c[0] for c in corpora]
        assert len(set(names)) == len(names), f"corpus names must be unique: {names}"
        assert all(len(c) == 3 for c in corpora), "corpora: [(name, annotated dir, TTS dir)]"
        self.corpora = [(str(n), a, t) for n, a, t in corpora]
        self.venv_python_path = venv_python_path
        self.drop_rows_with_failed_turns = drop_rows_with_failed_turns
        self.out_root = self.output_path("sidecars", directory=True)
        self.out_sidecars = {n: self.out_root.join_right(n) for n in names}
        self.out_summary = self.out_root.join_right("summary.json")
        self.rqmt = {"gpu": 1, "cpu": 4, "mem": 32, "time": 6, "gpu_mem_gb": 20}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        return job_progress_fraction(self)

    def info(self):
        f = job_progress_fraction(self)
        return None if f is None else f"{100 * f:.1f}% of rows aligned"

    def run(self):
        env = worker_env(offline=False)
        cmd = [
            self.venv_python_path.get(),
            "-m",
            "speech_llm.full_duplex.data.corpora.ctc_user_words",
            "--out_root",
            self.out_root.get_path(),
            "--device",
            "cuda",
            "--progress",
            "progress.json",
        ]
        if getattr(self, "drop_rows_with_failed_turns", False):
            cmd.append("--drop_rows_with_failed_turns")
        cmd += [f"{n}={a.get_path()}={t.get_path()}" for n, a, t in self.corpora]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)
        if not os.path.isfile(self.out_summary.get_path()):
            raise RuntimeError(f"worker wrote no {self.out_summary.get_path()}")


class KnowledgeQuestionWordsCTC(MarkerProgress, Job):
    """Gold word timings of the knowledge BENCHMARK's question clips (2026-10-18; the user-text input stream's oracle,
    ``common.training.user_text_stream``): each single-speaker clip aligned to its own question text as one user
    turn, by the same MMS_FA forced aligner as :class:`KnowledgeUserWordsCTC` (worker
    ``data.corpora.ctc_user_words questions``). ``questions``: the out_hf the clips were made from; ``audio``:
    its
    ``ChatterboxSingleSpeakerInference`` tts_output (clip store). ``out_words``: jsonl ``{index, words: [{text, start,
    end}]}`` (seconds from the clip start) = ``offline_inference --user_text_oracle``; ``out_stats``."""

    def __init__(self, *, questions: tk.Path, audio: tk.Path, venv_python_path: tk.Path):
        self.questions = questions
        self.audio = audio
        self.venv_python_path = venv_python_path
        self.out_words = self.output_path("words.jsonl")
        self.out_stats = self.output_path("words.jsonl.stats.json")
        self.rqmt = {"gpu": 1, "cpu": 4, "mem": 24, "time": 1, "gpu_mem_gb": 20}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        cmd = [
            self.venv_python_path.get(),
            "-m",
            "speech_llm.full_duplex.data.corpora.ctc_user_words",
            "questions",
        ]
        cmd += ["--clips", self.audio.get_path(), "--questions", self.questions.get_path()]
        cmd += ["--out", self.out_words.get_path(), "--device", "cuda"]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=worker_env(offline=False), check=True)
        if not os.path.isfile(self.out_stats.get_path()):
            raise RuntimeError(f"worker wrote no {self.out_stats.get_path()}")


class KnowledgeAttachUserWords(Job):
    """An existing knowledge codes corpus + the USER side's word timings (backfill, 2026-10-13, for the knowledge
    rows; worker ``data.corpora.knowledge_user_words``).

    ``codes``: a ``KnowledgeDialogueCodes(user_words=False)`` dataset (v6); ``corpora``: ``[(name, annotated dir,
    MoshiAnnotateUserWords sidecar)]`` with the codes build's names, in its order; ``loudness_norm`` / ``max_sec``:
    the codes build's. Output ``out_dir`` = ``codes`` with every column bit-identical (nothing re-encoded) +
    ``alignments_other`` / ``other_ok`` exactly as ``KnowledgeDialogueCodes(user_words=True)`` writes them (the
    builder's own ``prepare_row``: the user words clamped to the user channel's speech onset, cut at ``max_sec``),
    + ``out_summary``. Fails unless the recomputed assistant words and durations equal the stored build's on every
    row. Row ids unchanged, so the codes corpus's ``KnowledgeConcatMeta`` (keyed by id, built from the assistant side)
    serves it as is. CPU only (decode + loudness of every row)."""

    def __init__(
        self,
        *,
        codes: tk.Path,
        corpora: list,
        loudness_norm: dict,
        max_sec: float,
        venv_python_path: tk.Path,
    ):
        names = [c[0] for c in corpora]
        assert len(set(names)) == len(names), f"corpus names must be unique: {names}"
        assert all(len(c) == 3 for c in corpora), "corpora: [(name, annotated dir, user-words sidecar)]"
        self.codes = codes
        self.corpora = [(str(n), a, s) for n, a, s in corpora]
        self.loudness_norm = dict(loudness_norm)
        self.max_sec = float(max_sec)
        self.venv_python_path = venv_python_path
        self.out_dir = self.output_path("dataset", directory=True)
        self.out_summary = self.output_path("summary.json")
        self.rqmt = {"cpu": 8, "mem": 48, "time": 6}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        return job_progress_fraction(self)

    def info(self):
        f = job_progress_fraction(self)
        return None if f is None else f"{100 * f:.1f}% of rows"

    def run(self):
        env = worker_env(offline=False)
        cmd = [
            self.venv_python_path.get(),
            "-m",
            "speech_llm.full_duplex.data.corpora.knowledge_user_words",
            "--codes",
            self.codes.get_path(),
            "--out",
            self.out_dir.get_path(),
            "--loudness_norm",
            json.dumps(self.loudness_norm, sort_keys=True),
            "--max_sec",
            str(self.max_sec),
            "--workers",
            str(self.rqmt["cpu"]),
            "--progress",
            "progress.json",
        ] + [f"{n}={a.get_path()}={s.get_path()}" for n, a, s in self.corpora]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)
        if not os.path.isfile(self.out_summary.get_path()):
            raise RuntimeError(f"worker wrote no {self.out_summary.get_path()}")


class KnowledgeKnownScore(Job):
    """Which TriviaQA-train questions does base PersonaPlex already know? (ablation ab2_know_known, 2026-09-29; worker
    ``internal_models.personaplex.eval.knowledge_known_score``, whose docstring has the method.)

    Goal: train only on examples the base model already knows (Gekhman et al. 2024), with a length-normalised score
    from the speech model itself, not from a text model.
    One teacher-forced forward of the RELEASED PersonaPlex per knowledge dialogue, read as the training loader reads a
    knowledge row; score = mean log-prob per token of the answer where the ASSISTANT first says it (TriviaQA's main
    answer; unscorable when never said or when the user says it first). Per question: the mean over its scorable
    dialogues. Known = the top ``quantile`` of the scored questions.

    ``codes``: ``KnowledgeDialogueCodes.out_dir``; ``dialogues``: the cleaned dialogue dataset the TTS read
    (question_id, answer, dialogue, template_name); ``tts``: ``[(name, ChatterboxInference output)]`` with the codes
    corpora's names (codes id = ``<name>/<TTS id>``; joined to the dialogue by slice + turn text). ``settings``: the
    text-stream / loss keys of a run config (``heldout_loss.loss_settings``). ``stable_softmax_from_config``: the CE
    with ``stable_softmax`` as ``settings`` sets it (as the scored run's launcher did); False (hash-excluded default,
    every scorer before 2026-12-03) = the plain CE. Set it on new scorers, with the run's ``stable_softmax`` in
    ``settings``. ``max_rows``: 0 = every
    row; N = N rows evenly spaced over the corpus (the smoke). ``spearman_ties``: the summary's length-check Spearman
    ranks, "ordinal" (hash-excluded default, every scorer before 2026-12-03: ties broken arbitrarily) or "average" (tied
    values share their mean rank; set it on new scorers). Outputs: ``out_dir`` (dialogues.jsonl, questions.jsonl,
    known_questions.json, summary.json), ``out_rows`` (the ascending codes-row keep-list of every dialogue of a known
    question: ``knowledge_train_rows`` of an arm), ``out_summary``."""

    __sis_hash_exclude__: ClassVar[dict] = {"spearman_ties": "ordinal", "stable_softmax_from_config": False}

    def __init__(
        self,
        *,
        codes: tk.Path,
        dialogues: tk.Path,
        tts: list,
        venv_python_path: tk.Path,
        settings: dict,
        quantile: float = 0.25,
        max_rows: int = 0,
        batch: int = 16,
        control_n: int = 400,
        spearman_ties: str = "ordinal",
        stable_softmax_from_config: bool = False,
    ):
        names = [n for n, _ in tts]
        assert len(set(names)) == len(names), f"tts names must be unique: {names}"
        assert 0.0 < float(quantile) < 1.0, quantile
        self.codes = codes
        self.dialogues = dialogues
        self.tts = [(str(n), p) for n, p in tts]
        self.venv_python_path = venv_python_path
        self.settings = dict(settings)
        self.quantile = float(quantile)
        self.max_rows = int(max_rows)
        self.batch = int(batch)
        self.control_n = int(control_n)
        assert spearman_ties in ("ordinal", "average"), spearman_ties
        self.spearman_ties = spearman_ties
        self.stable_softmax_from_config = bool(stable_softmax_from_config)
        self.out_dir = self.output_path("score", directory=True)
        self.out_rows = self.output_path("known_rows.npy")
        # the same cut within each answer-length stratum (the per-token mean still favours longer answers)
        self.out_rows_len_strat = self.output_path("known_rows_len_strat.npy")
        self.out_summary = self.output_path("summary.json")
        # one 7B forward per 16 dialogues (~21 s each) in bf16; test node 2026-09-29: ~14 rows/s -> ~75 min for 60k
        self.rqmt = {"gpu": 1, "cpu": 4, "mem": 64, "time": 3, "gpu_mem_gb": 80}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        from .common import job_progress_fraction

        return job_progress_fraction(self, root=self.out_dir.get_path())

    def info(self):
        f = self.completed_fraction()
        return None if f is None else f"{100 * f:.1f}% of dialogues scored"

    def run(self):
        import shutil

        env = worker_env(offline=True)
        out = self.out_dir.get_path()
        cmd = [
            self.venv_python_path.get(),
            "-u",
            "-m",
            "speech_llm.full_duplex.internal_models.personaplex.eval.knowledge_known_score",
        ]
        cmd += ["--codes", self.codes.get_path(), "--dialogues", self.dialogues.get_path(), "--out", out]
        cmd += ["--settings", json.dumps(self.settings, sort_keys=True), "--quantile", str(self.quantile)]
        cmd += ["--max_rows", str(self.max_rows), "--batch", str(self.batch), "--control_n", str(self.control_n)]
        # a job pickled before these knobs has neither attribute: the defaults
        if getattr(self, "spearman_ties", "ordinal") != "ordinal":
            cmd += ["--spearman_ties", self.spearman_ties]
        if getattr(self, "stable_softmax_from_config", False):
            cmd += ["--stable_softmax_from_config"]
        for n, p in self.tts:
            cmd += ["--tts", f"{n}={p.get_path()}"]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)
        shutil.copyfile(os.path.join(out, "known_rows.npy"), self.out_rows.get_path())
        shutil.copyfile(os.path.join(out, "known_rows_len_strat.npy"), self.out_rows_len_strat.get_path())
        shutil.copyfile(os.path.join(out, "summary.json"), self.out_summary.get_path())


class KnowledgeVoicePool(Job):
    """The assistant voices of the knowledge corpus v7 (2026-09-28: varied assistant voices, as in the
    JRE training data, drawn at random; worker ``data.corpora.knowledge_voices``,
    CPU, minutes).

    ``n`` voice clips drawn uniformly (``seed``) from the (episode, speaker) clips that ``train_data``'s rows (p4's
    AttachPersonaPrompts table) use as voice prompts, minus the episodes of ``heldout`` (the shared held-out set) and
    ``exclude_episodes`` (the evaluation episodes), with a source clip >= ``prompt_sec`` + 6 s. Per voice: its
    ``voice_codes`` rows' codes as the voice prompt (identical to JRE's) and the same reference clip's
    ``[prompt_sec, prompt_sec + 10 s)`` as the cloning reference (same speaker, not the prompt audio).
    ``episode_shard_dirs``: the ingest shards whose episode rows hold the reference clips (``speaker_ref_audio``).
    Output ``out_dir`` (one row per voice) + ``out_summary``.
    """

    def __init__(
        self,
        *,
        voice_codes: tk.Path,
        train_data: tk.Path,
        heldout: tk.Path,
        exclude_episodes: list,
        episode_shard_dirs: list,
        venv_python_path: tk.Path,
        n: int = 1000,
        seed: int = 0,
        prompt_sec: float = 4.0,
    ):
        self.voice_codes = voice_codes
        self.train_data = train_data
        self.heldout = heldout
        self.exclude_episodes = sorted(str(e) for e in exclude_episodes)
        self.episode_shard_dirs = list(episode_shard_dirs)
        self.venv_python_path = venv_python_path
        self.n = int(n)
        self.seed = int(seed)
        self.prompt_sec = float(prompt_sec)
        self.out_dir = self.output_path("dataset", directory=True)
        self.out_summary = self.output_path("summary.json")
        self.rqmt = {"cpu": 2, "mem": 16, "time": 2}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        env = worker_env(offline=False)
        excl = os.path.abspath("exclude_episodes.json")
        with open(excl, "w") as f:
            json.dump(self.exclude_episodes, f)
        cmd = [
            self.venv_python_path.get(),
            "-m",
            "speech_llm.full_duplex.data.corpora.knowledge_voices",
            "--out",
            self.out_dir.get_path(),
            "--summary",
            self.out_summary.get_path(),
            "--voice_codes",
            self.voice_codes.get_path(),
            "--train_data",
            self.train_data.get_path(),
            "--heldout",
            self.heldout.get_path(),
            "--exclude_episodes_json",
            excl,
            "--n",
            str(self.n),
            "--seed",
            str(self.seed),
            "--prompt_sec",
            str(self.prompt_sec),
        ] + [d.get_path() for d in self.episode_shard_dirs]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)


class KnowledgeVoiceConvert(Job):
    """One knowledge slice's ASSISTANT channel re-voiced with the TTS's own decoder (knowledge corpus v7, 2026-09-28;
    worker ``knowledge_voice_convert.py`` in the chatterbox venv, one GPU).

    Per row a pool voice (``pool``: ``KnowledgeVoicePool.out_dir``; balanced, seeded by ``seed`` + ``name``); per
    assistant turn (``tts``: the slice's ``ChatterboxInference`` output, for the turn spans) Chatterbox's voice
    conversion with the Turbo S3Gen decoder that made v6 -- S3 tokens of the turn's audio decoded with the new speaker
    condition -- written back at the turn's own samples, so words, timing and the user channel are v6's. Why not
    re-TTS from text: that changes timing and prosody as well (two changes) and costs ~1 GPU-h per 1,000 dialogues
    plus a Whisper pass and ~3 inodes per dialogue. ``annotated``: the slice's ``MoshiAnnotate`` output (the v6
    assistant audio). ``orig_voice_wav``: the v6 reference clip, for the summary's speaker check only.
    ``max_rows``: a pilot on the first rows (0 = all). Output ``out_dir`` (row-aligned with ``annotated``) +
    ``out_summary``.
    """

    def __init__(
        self,
        *,
        name: str,
        annotated: tk.Path,
        tts: tk.Path,
        pool: tk.Path,
        orig_voice_wav: tk.Path,
        venv_python_path: tk.Path,
        ffmpeg_path: tk.Path | None = None,
        seed: int = 0,
        max_rows: int = 0,
    ):
        self.name = str(name)
        self.annotated = annotated
        self.tts = tts
        self.pool = pool
        self.orig_voice_wav = orig_voice_wav
        self.venv_python_path = venv_python_path
        self.ffmpeg_path = ffmpeg_path
        self.seed = int(seed)
        self.max_rows = int(max_rows)
        self.out_dir = self.output_path("dataset", directory=True)
        self.out_summary = self.output_path("summary.json")
        self.rqmt = {"gpu": 1, "cpu": 4, "mem": 32, "time": 4, "gpu_mem_gb": 20}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        return job_progress_fraction(self)

    def info(self):
        f = job_progress_fraction(self)
        return None if f is None else f"{100 * f:.1f}% of rows converted"

    def run(self):
        from pathlib import Path

        from .common import add_torchcodec_to_env, run_worker_script

        def env_hook(env):
            # the chatterbox stack imports torchaudio/torchcodec
            add_torchcodec_to_env(
                env,
                ffmpeg_path=self.ffmpeg_path,
                npp_venv_python=self.venv_python_path.get(),
                venv_python=self.venv_python_path.get(),
                who=type(self).__name__,
            )

        args = [
            "--annotated",
            self.annotated.get_path(),
            "--tts",
            self.tts.get_path(),
            "--pool",
            self.pool.get_path(),
            "--name",
            self.name,
            "--out",
            self.out_dir.get_path(),
            "--summary",
            self.out_summary.get_path(),
            "--orig_voice_wav",
            self.orig_voice_wav.get_path(),
            "--seed",
            self.seed,
            "--max_rows",
            self.max_rows,
            "--progress",
            os.path.abspath("progress.json"),
        ]
        run_worker_script(
            self.venv_python_path.get(),
            Path(__file__).resolve().parent / "workers" / "tts" / "knowledge_voice_convert.py",
            args,
            log_label="knowledge voice conversion",
            env_hook=env_hook,
        )
        if not os.path.isfile(self.out_summary.get_path()):
            raise RuntimeError(f"worker wrote no {self.out_summary.get_path()}")

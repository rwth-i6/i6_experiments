"""SFT dialogue data for full-duplex post-training (plan: the setup's ``sft_data_plan.md``): scenario seeds -> an LLM
writes each dialogue AND the assistant's system prompt -> ``tts.ChatterboxInferenceV2``. The Jobs and the hashed
version numbers; the code they run is in the ``sft`` package.

One chain per (scenario, language), so changing one scenario (its entry in ``SCENARIO_VERSIONS``) or a mix share
re-runs nothing else:

  SftSourceRows(source, lang, ...)   login node (network): native source rows -> rows.jsonl (``sft.sources``)
  SftSeeds(scenario, lang, n, ...)   CPU: the scenario's seeds -> seeds.jsonl; a seed is one dialogue's whole brief
                                     (``sft.seeds``, ``sft.scenarios``)
  SftWriteDialogues(seeds, model)    GPU (vLLM): system prompt + turns per seed (``sft.prompt``), repaired
                                     (``sft.repair``), checked (``sft.checks``), retried (``sft.write``) -> rows in
                                     ChatterboxInferenceV2's input format + metadata columns; stats.json

Voices: ``SftDesignVoices`` (the SFT voice pool) and ``RlDesignVoices`` (the RL voice pool), both from
``sft.voices``' VoiceDesign descriptions. Job ids are ``<module>/<class>``: these classes stay in this module.
"""

from __future__ import annotations

import json
import os
import random
import time

from sisyphus import Job, Task, tk

from .common import read_jsonl, resume_json, worker_env
from .sft.checks.identity import IdentityCap
from .sft.identity import SEED_IDENTITY_FROM, assign_seed_identities
from .sft.langs import LANGS
from .sft.requests import SCENARIO_SMOOTHING
from .sft.scenarios import REQUEST_SCENARIOS, SCENARIO_SOURCES, SCENARIOS
from .sft.seeds import make_seeds
from .sft.sources import SOURCE_REPOS, source_rows
from .sft.voices import rl_voice_descriptions, voice_design_jobs, voice_prompt_texts
from .sft.write import write_dialogues, write_groups

#: bump a scenario's entry when its seeds or writer brief change: only that scenario's jobs re-hash
SCENARIO_VERSIONS = {
    "service": 6,
    "grounded": 5,
    "help": 7,
    "chitchat": 6,
    "skills": 7,
    "tutor": 7,
    "longtask": 6,
    "assistant": 6,
    "safety": 2,
}  # fmt: skip (+1 each: a seeded shape for invented names, ``draw_name_shape``)
#: the writer prompt / validation (every scenario): hashed into SftWriteDialogues. The template is code under this
#: number, not a Job input: make it one at the next bump (``readability.md``, sft_dialogues audit)
WRITER_VERSION = 17


class SftSourceRows(Job):
    """``source_rows`` -> ``rows.jsonl``; ``files``: which parquet files of the source's repo (a sample of the dump)."""

    def __init__(self, *, source: str, lang: str, files: list[str], n: int, seed: int = 0):
        assert source in SOURCE_REPOS
        self.source, self.lang, self.files, self.n, self.seed = source, lang, files, n, seed
        self.out_rows = self.output_path("rows.jsonl")

    def tasks(self):
        yield Task("run", mini_task=True)  # network (login node)

    def run(self):
        rows = source_rows(self.source, self.lang, self.files, self.n, self.seed)
        with open(self.out_rows.get(), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[SftSourceRows] {self.source} {self.lang}: {len(rows)} rows", flush=True)


class SftSeeds(Job):
    """``n`` seeds of one scenario for users speaking ``lang`` (``make_seeds``), from index ``start`` (a shard) ->
    ``seeds.jsonl``. ``sources``: the scenario's ``SftSourceRows`` outputs by name (``SCENARIO_SOURCES``). The
    scenario's version is hashed."""

    def __init__(self, *, scenario: str, lang: str, n: int, seed: int = 0, sources: dict | None = None,
                 start: int = 0, scenario_smoothing: float = SCENARIO_SMOOTHING):  # fmt: skip
        assert scenario in SCENARIOS and lang in LANGS
        need = set(SCENARIO_SOURCES.get(scenario, []))  # personas: the language's own pool or the English one
        assert need <= set(sources or {}), f"{scenario} needs sources {need}"
        self.scenario, self.lang, self.n, self.seed, self.start = scenario, lang, n, seed, start
        self.scenario_smoothing = scenario_smoothing
        self.sources = {
            k: v for k, v in (sources or {}).items() if k in need or (k == "tagged_fallback" and "tagged" in need)
        }
        self.scenario_version = SCENARIO_VERSIONS[scenario]
        self.out_seeds = self.output_path("seeds.jsonl")

    @classmethod
    def hash(cls, parsed_args):  # Sisyphus hashes the constructor's arguments only: the version goes in here
        d = {**parsed_args, "scenario_version": SCENARIO_VERSIONS[parsed_args["scenario"]]}
        need = set(SCENARIO_SOURCES[d["scenario"]]) | (
            {"tagged_fallback"} if "tagged" in SCENARIO_SOURCES[d["scenario"]] else set()
        )
        d["sources"] = {k: v for k, v in (d.get("sources") or {}).items() if k in need}  # only what the cell reads
        if d.get("start") == 0:  # absent at 0: the seeds from before sharding keep their hashes
            d.pop("start")
        if d["scenario"] not in REQUEST_SCENARIOS:  # no request draw (grounded): no effect, no hash
            d.pop("scenario_smoothing", None)
        return super().hash(d)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        rows = {k: [x for p in (v if isinstance(v, list) else [v]) for x in read_jsonl(p.get())]
                for k, v in self.sources.items()}  # fmt: skip
        with open(self.out_seeds.get(), "w", encoding="utf-8") as f:
            for s in make_seeds(self.scenario, self.lang, self.n, self.seed, rows, start=self.start,
                                smoothing=self.scenario_smoothing):  # fmt: skip
                f.write(json.dumps(s, ensure_ascii=False) + "\n")


class SftWriteDialogues(Job):
    """``write_dialogues`` over the seeds of ``seeds`` (``SftSeeds`` outputs, one shard each) with the writer on one
    vLLM server, each shard written separately (``write_groups``) -> ``out_hfs[i]`` (ChatterboxInferenceV2's input
    ``dialogue`` plus ``id, scenario, lang, prompt_lang, policy, level, system_prompt, assistant_name,
    assistant_operator, seed, tries``) and ``out_stats_parts[i]`` (kept / dropped per reason, with examples);
    ``out_stats`` sums the group. ``review``: review passes per dialogue (``write_dialogues``); ``vllm_args``: extra
    server arguments (e.g. ``--quantization fp8 --kv-cache-dtype fp8``: Gemma 4 31B in 8-bit, judged no worse than
    bf16 at 2.5x the speed, 2026-11-19); ``workers``: requests in flight (not hashed).

    ``thinking``, ``reasoning_effort``, ``review_until_clean``, ``seed_slice`` and ``per_input`` stay only for the
    hashes: every live job runs them at one value (asserted), the code for the others is gone (2026-12-05)."""

    def __init__(self, *, seeds: list[tk.Path], model: str = "Qwen/Qwen3.8-27B", temperature: float = 0.8,
                 max_tries: int = 3, thinking: bool = False, reasoning_effort: str | None = None,
                 max_tokens: int = 12288, max_model_len: int | None = None, review: int = 0,
                 review_until_clean: bool = False, vllm_args: list[str] | None = None,
                 seed_slice: tuple[int, int] | None = None, workers: int = 64,
                 rqmt: dict | None = None, per_input: bool = True, writer_version: int | None = None):  # fmt: skip
        live = per_input and not thinking and reasoning_effort is None and not review_until_clean and seed_slice is None
        assert live, "SftWriteDialogues: only per_input=True without thinking, review_until_clean or seed_slice exists"
        self.seeds, self.model, self.temperature, self.max_tries = seeds, model, temperature, max_tries
        self.thinking, self.reasoning_effort, self.max_tokens = thinking, reasoning_effort, max_tokens
        self.max_model_len = max_model_len
        self.review, self.review_until_clean, self.vllm_args = review, review_until_clean, vllm_args
        self.seed_slice, self.workers = seed_slice, workers
        self.writer_version = writer_version or WRITER_VERSION
        self.per_input = per_input
        self.out_hfs = [self.output_path(f"out_hf_{i}", directory=True) for i in range(len(seeds))]
        self.out_stats_parts = [self.output_path(f"stats_{i}.json") for i in range(len(seeds))]
        self.out_stats = self.output_path("stats.json")
        self.rqmt = rqmt or {"gpu": 1, "cpu": 8, "mem": 48, "time": 4}

    @classmethod
    def hash(cls, parsed_args):
        d = dict(**parsed_args)
        d.pop("rqmt", None)
        d.pop("workers", None)
        for k, default in (("review", 0), ("review_until_clean", False), ("vllm_args", None), ("seed_slice", None),
                           ("per_input", False)):  # fmt: skip
            if d.get(k) == default:  # absent at their old defaults: the hashes from before these options stay
                d.pop(k, None)
        d["writer_version"] = d.get("writer_version") or WRITER_VERSION  # an older one only for the pinned jobs
        return super().hash(d)

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """Seeds written (kept or dropped) / seeds: ``progress.json`` + the ``.ticks`` of the writer threads."""
        from .common import job_progress_fraction

        return job_progress_fraction(self, ("progress.json",))

    def run(self):
        """Write every shard on one server; from ``SEED_IDENTITY_FROM`` the identities are assigned (and capped)
        over all shards first, so which dialogues are kept never depends on workers or finishing order."""
        from datasets import Dataset

        from .common import start_ticks, vllm_server

        lists = [read_jsonl(p.get()) for p in self.seeds]
        if self.writer_version >= SEED_IDENTITY_FROM:  # the identity cap over the whole job, before any LLM call
            named = iter(assign_seed_identities([s for part in lists for s in part]))
            lists = [[next(named) for _ in part] for part in lists]
        start_ticks(sum(len(x) for x in lists))
        ticks = os.path.abspath("progress.ticks")  # every group's writer ticks the one file
        t0 = time.time()
        identities = IdentityCap(seeds=sum(len(x) for x in lists))  # counts over the whole job, across its shards
        with vllm_server(self.model, max_model_len=self.max_model_len, extra_args=self.vllm_args) as url:

            def one(seeds, workers):
                return write_dialogues(seeds, url, self.model, self.temperature, self.max_tries, workers=workers,
                                       max_tokens=self.max_tokens, review=self.review, identities=identities,
                                       ticks=ticks, writer_version=self.writer_version)  # fmt: skip

            res = write_groups(lists, one, self.workers)
        for (rows, stats), hf, st in zip(res, self.out_hfs, self.out_stats_parts):
            Dataset.from_list(rows).save_to_disk(hf.get())
            with open(st.get(), "w", encoding="utf-8") as f:
                json.dump(stats, f, ensure_ascii=False, indent=1)
        total = {"parts": len(res), "seeds": sum(len(s) for s in lists), "kept": sum(len(r) for r, _ in res),
                 "kept_by_part": [len(r) for r, _ in res], "wall_s": round(time.time() - t0, 1)}  # fmt: skip
        with open(self.out_stats.get(), "w", encoding="utf-8") as f:
            json.dump(total, f, indent=1)
        print(f"[SftWriteDialogues] {total}", flush=True)


class SftDesignVoices(Job):
    """Designed voices for ``ChatterboxInferenceV2`` with Qwen3-TTS: per language and gender ``n_assistant`` +
    ``n_user`` VoiceDesign descriptions (``voice_descriptions``; ``region``: the share of user voices with a light
    regional accent), each speaking a native text from ``texts`` (``sft_pipeline.SftVoiceTexts``: written for the
    voices, so no dialogue cell feeds the shared voice stage), kept when Qwen3-ASR reads it back
    (``sft_voice_design.py``). ``out_dir``: ``<lang>/<role>/<gender>/vd_<id>.wav`` + ``.txt`` transcript, the
    layout the TTS draws ``rng_*`` voices from. Pilot 2026-11-19: 771 of 800 kept, 8,273 s of audio in 616 s."""

    def __init__(self, *, tts_python: tk.AbstractPath, annotate_python: tk.AbstractPath, texts: tk.Path,
                 langs: list[str], n_assistant: int = 40, n_user: int = 60, seed: int = 1, region: float = 0.5,
                 model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                 asr_model: str = "Qwen/Qwen3-ASR-0.6B"):  # fmt: skip
        self.tts_python, self.annotate_python, self.texts = tts_python, annotate_python, texts
        self.langs, self.n_assistant, self.n_user, self.seed, self.region = langs, n_assistant, n_user, seed, region
        self.model, self.asr_model = model, asr_model
        self.out_work = self.output_path("work", directory=True)
        self.out_dir = self.output_path("voices", directory=True)

    def tasks(self):
        yield Task("run", rqmt={"gpu": 1, "cpu": 4, "mem": 32, "time": 3})

    def completed_fraction(self):
        """The ``gen`` phase: clips written / clips in ``jobs.json`` (the ``check`` phase is short)."""
        from .common import manifest_progress_fraction

        w = self.out_work.get_path()
        return manifest_progress_fraction(f"{w}/jobs.json", f"{w}/wav/*.wav", skip_suffix=".part.wav")

    def run(self):
        import shutil
        import subprocess

        from huggingface_hub import snapshot_download

        w = self.out_work.get()

        def build():
            return voice_design_jobs(voice_prompt_texts(self.texts.get(), self.langs), self.langs, self.n_assistant,
                                     self.n_user, self.seed, self.region)  # fmt: skip

        resume_json(f"{w}/jobs.json", build)  # a retry resumes from a complete manifest; a cut one is rebuilt
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workers", "tts", "sft_voice_design.py")
        env = worker_env(offline=False, pythonpath=None, hf_cache=False)  # the import root
        subprocess.run([self.tts_python.get(), script, "gen", w, snapshot_download(self.model)], check=True, env=env)
        subprocess.run([self.annotate_python.get(), script, "check", w, self.asr_model], check=True, env=env)
        if os.path.isdir(self.out_dir.get()):
            shutil.rmtree(self.out_dir.get())
        shutil.copytree(f"{w}/voices", self.out_dir.get())


class RlDesignVoices(Job):
    """English VoiceDesign voices for the RL voice pool (``selfplay_bench.RlVoicePool``): ``n_female`` / ``n_male``
    ``rl_voice_descriptions`` voices, each speaking an English text of ``texts`` (``SftVoiceTexts``, in rotation),
    kept when Qwen3-ASR reads them back (``sft_voice_design.py``, as ``SftDesignVoices``). ``out_dir``:
    ``en/user/<gender>/vdrl_<k>.wav`` + transcript."""

    def __init__(self, *, tts_python: tk.AbstractPath, annotate_python: tk.AbstractPath, texts: tk.Path,
                 n_female: int, n_male: int, seed: int = 0, model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                 asr_model: str = "Qwen/Qwen3-ASR-0.6B"):  # fmt: skip
        self.tts_python, self.annotate_python, self.texts = tts_python, annotate_python, texts
        self.n_female, self.n_male, self.seed, self.model, self.asr_model = n_female, n_male, seed, model, asr_model
        self.out_work = self.output_path("work", directory=True)
        self.out_dir = self.output_path("voices", directory=True)

    def tasks(self):
        yield Task("run", rqmt={"gpu": 1, "cpu": 4, "mem": 32, "time": 3})

    def completed_fraction(self):
        """The ``gen`` phase: clips written / clips in ``jobs.json`` (the ``check`` phase is short)."""
        from .common import manifest_progress_fraction

        w = self.out_work.get_path()
        return manifest_progress_fraction(f"{w}/jobs.json", f"{w}/wav/*.wav", skip_suffix=".part.wav")

    def run(self):
        import shutil
        import subprocess

        from huggingface_hub import snapshot_download

        w = self.out_work.get()

        def build():
            tx = sorted(set(voice_prompt_texts(self.texts.get(), ["en"])["en"]))
            assert tx, "no English voice-prompt texts"
            random.Random(f"rlvd/texts/{self.seed}").shuffle(tx)
            jobs, k = [], 0
            for g, n in (("female", self.n_female), ("male", self.n_male)):
                for d in rl_voice_descriptions(g, n, seed=self.seed):
                    jobs.append({"id": f"{g}_{k}", "lang": "en", "role": "user", "gender": g, "instruct": d,
                                 "text": tx[k % len(tx)], "language": "English", "name": f"vdrl_{k}"})  # fmt: skip
                    k += 1
            return jobs

        resume_json(f"{w}/jobs.json", build)  # a retry resumes from a complete manifest; a cut one is rebuilt
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workers", "tts", "sft_voice_design.py")
        print(f"[RlDesignVoices] start: {self.n_female} female + {self.n_male} male", flush=True)
        env = worker_env(offline=False, pythonpath=None, hf_cache=False)  # the import root
        subprocess.run([self.tts_python.get(), script, "gen", w, snapshot_download(self.model)], check=True, env=env)
        subprocess.run([self.annotate_python.get(), script, "check", w, self.asr_model], check=True, env=env)
        if os.path.isdir(self.out_dir.get()):
            shutil.rmtree(self.out_dir.get())
        shutil.copytree(f"{w}/voices", self.out_dir.get())

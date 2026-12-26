"""Free-form self-play of PersonaPlex models: two instances converse, one per channel.

Each conversation takes one training window's two sides -- per side its own persona prompt (at a
chosen level) and its own speaker's voice prompt, from ``AttachPersonaPrompts(with_other_side=True)``
-- and lets two models talk for ``duration_sec``, each hearing the other's output codes. The worker
is ``moshi_family.duplex.selfplay_bench`` (every family; PersonaPlex's frame-level protocol:
``internal_models.personaplex.selfplay``); the output is one arrow dataset of the audio + text streams
per conversation (PersonaPlex: codes, in the podcast codes schema).
"""

from __future__ import annotations

from typing import ClassVar
import os
import subprocess

from sisyphus import Job, Task, tk

from .common import MarkerProgress, full_duplex_dir, worker_env, write_progress
from .hashing.label_free_hash import label_free_hash
from .persona_prompts import PERSONA_MINIMAL


class PersonaSelfPlay(Job):
    """``n`` seeded conversations of ``duration_sec`` between model A (the window's assistant side)
    and model B (the other side). ``overlay_*``: a resolved ``lora.safetensors`` (None = base
    PersonaPlex), with its ``lora_rank_*``; or (2026-09-23, p5) a FULL finetune's ``model.safetensors`` with
    ``lora_rank_*`` None -- the engine then overlays the whole state dict, no LoRA wrapping.
    ``label_*`` name the models in the output rows. ``family`` (2026-11-27): ``personaplex`` (the default; the
    codes exchanged) or a waveform family behind the duplex seam (``haru``: waveforms exchanged, its own sampler;
    ``hf_repo`` is that family's repo). One worker for both: ``moshi_family.duplex.selfplay_bench``.

    ``partner_aligned`` (PersonaPlex; ON for every new declaration since 2026-12-07): each side hears the partner's
    frame ``f`` as its own frame ``f``, the training data's alignment (``--partner_aligned``). Off, the partner is
    heard 2 frames (0.16 s) late, which biases turn-taking timing; the jobs declared before keep it via the legacy
    pin (``hashing.legacy_pins``). Hashed only when True; stored False for other families (no effect there)."""

    def __init__(
        self,
        *,
        data: tk.Path,
        venv_python_path: tk.Path,
        n: int = 100,
        seed: int = 0,
        level: str = "topic",
        duration_sec: float = 60.0,
        overlay_a: tk.Path | None = None,
        overlay_b: tk.Path | None = None,
        lora_rank_a: int | None = None,
        lora_rank_b: int | None = None,
        label_a: str = "a",
        label_b: str = "b",
        hf_repo: str = "nvidia/personaplex-7b-v1",
        batch_size: int = 32,
        temp_text: float | None = None,
        text_sampler: str | None = None,
        family: str = "personaplex",
        partner_aligned: bool = True,
    ):
        """Arguments: the class docstring. ``text_sampler`` is PersonaPlex-only."""
        # A LoRA rank needs its adapter; an overlay without a rank is a full state dict (full finetune).
        assert not (overlay_a is None and lora_rank_a is not None) and not (
            overlay_b is None and lora_rank_b is not None
        )
        assert text_sampler in (None, "two_stage"), text_sampler
        assert family in ("personaplex", "haru"), family
        assert family == "personaplex" or text_sampler is None, "text_sampler is a PersonaPlex sampler"
        # a Haru overlay is a LoRA adapter (no full state dicts)
        assert family == "personaplex" or ((overlay_a is None or lora_rank_a) and (overlay_b is None or lora_rank_b))
        self.family = family
        self.data = data
        self.venv_python_path = venv_python_path
        self.n = int(n)
        self.seed = int(seed)
        self.level = level
        self.duration_sec = float(duration_sec)
        self.overlay_a, self.overlay_b = overlay_a, overlay_b
        self.lora_rank_a, self.lora_rank_b = lora_rank_a, lora_rank_b
        self.label_a, self.label_b = label_a, label_b
        self.hf_repo = hf_repo
        self.batch_size = int(batch_size)
        #: Text sampling temperature of both sides (None = the engine's default, 0.7; audio unchanged).
        self.temp_text = None if temp_text is None else float(temp_text)
        #: Opt-in text sampler of both sides (None = the released one; internal_models.personaplex.text_sampling).
        self.text_sampler = text_sampler
        self.partner_aligned = bool(partner_aligned) and family == "personaplex"
        self.out_dir = self.output_path("dataset", directory=True)
        # Two 7B models in bf16 (~16 GB each), four mimi, and a KV cache per conversation sized by the
        # worker's context (conversation frames + 256; see selfplay --context). Measured 2026-09-22 at
        # 60 s: batch 32 -> 66.3 GiB peak, so it fits the 80 GB cards of either partition. (The full
        # 3000-frame context took 82.7 GiB at batch 16.) Outside the measured range, ask for more.
        # A full-finetune overlay is read onto the GPU (~15 GB transient per side) while the models sit
        # there -- unmeasured, so it asks for the 94 GB cards (rqmt is not hashed).
        full_overlay = (overlay_a is not None and lora_rank_a is None) or (
            overlay_b is not None and lora_rank_b is None
        )
        big = self.batch_size > 32 or self.duration_sec > 60.0 or full_overlay
        self.rqmt = {"gpu": 1, "cpu": 4, "mem": 32, "time": 0.5, "gpu_mem_gb": 94 if big else 80}  # p95 7.3m, max 9.7m

    #: Added 2026-09-23 (text-temperature grid); every earlier self-play keeps its hash.
    __sis_hash_exclude__: ClassVar[dict] = {
        "temp_text": None,
        "text_sampler": None,
        "family": "personaplex",
        "partner_aligned": False,
    }

    @classmethod
    def hash(cls, parsed_args):
        """``label_a`` / ``label_b`` only name the models in the output rows: not hashed for a new job
        (``label_free_hash``). ``partner_aligned`` False (and any non-PersonaPlex family's) hashes nothing."""
        if parsed_args.get("family", "personaplex") != "personaplex":
            parsed_args = {**parsed_args, "partner_aligned": False}
        return label_free_hash(
            cls,
            parsed_args,
            canon=lambda a: {k: v for k, v in a.items() if k not in ("label_a", "label_b")},
            base_hash=lambda a: super(PersonaSelfPlay, cls).hash(a),
            labels=lambda a: (a["label_a"], a["label_b"]),
        )

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        from .common import job_progress_fraction

        return job_progress_fraction(self)

    def run(self):
        env = worker_env(offline=True)
        family = getattr(self, "family", "personaplex")
        cmd = [
            self.venv_python_path.get(),
            "-m",
            "speech_llm.full_duplex.moshi_family.duplex.selfplay_bench",
            "--family",
            family,
        ]
        cmd += ["--data", self.data.get_path(), "--out", self.out_dir.get_path(), "--n", str(self.n)]
        cmd += ["--seed", str(self.seed), "--level", self.level, "--duration_sec", str(self.duration_sec)]
        cmd += ["--hf_repo", self.hf_repo, "--label_a", self.label_a, "--label_b", self.label_b]
        cmd += ["--batch_size", str(self.batch_size)]
        for s, ov, rank in (("a", self.overlay_a, self.lora_rank_a), ("b", self.overlay_b, self.lora_rank_b)):
            if ov is not None:
                cmd += [f"--overlay_{s}", ov.get_path()]
                if rank is not None:  # None = a full state dict (the worker builds no LoRA)
                    cmd += [f"--lora_rank_{s}", str(rank)]
        if getattr(self, "temp_text", None) is not None:
            cmd += ["--temp_text", str(self.temp_text)]
        if getattr(self, "text_sampler", None) is not None:
            cmd += ["--text_sampler", self.text_sampler]
        if getattr(self, "partner_aligned", False):  # a job pickled before 2026-12-07 lacks the attribute
            cmd += ["--partner_aligned"]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)


def persona_selfplay(**kwargs) -> PersonaSelfPlay:
    """``PersonaSelfPlay(**kwargs)``, ``partner_aligned`` False for the jobs declared before 2026-12-07 (legacy pin,
    ``hashing.legacy_pins``), the default (True) for every other. An explicit ``partner_aligned`` is taken as given
    (e.g. an aligned re-run of a pinned reference; an unpinned False still fails the graph's legacy-pin check)."""
    from .hashing.legacy_pins import pinned_or_default

    if "partner_aligned" in kwargs:
        return PersonaSelfPlay(**kwargs)
    return pinned_or_default(PersonaSelfPlay, "partner_aligned", False, **kwargs)


class SelfPlayTranscribe(MarkerProgress, Job):
    """Per-channel word-level ASR of self-play conversations, with the podcast corpus's OWN ASR.

    Decodes each conversation's two code streams to audio (``internal_models.personaplex.selfplay_decode``)
    and transcribes each channel separately with ``moshi_family/ingest/podcast_asr.py --serve`` -- the same
    backend and model (faster_whisper/medium) and the same word cleaning that produced the JRE
    corpus's ``words_a``/``words_b``. So turn-taking statistics computed on this output and on the
    real windows come from the same ASR, not two. Output: the self-play dataset plus ``words_a`` /
    ``words_b`` (JSON lists of ``{text, start, end, ...}``, seconds from the recording start) and
    ``energy_a`` / ``energy_b`` (JSON: ``selfplay_decode.channel_energy`` of the decoded audio --
    active-frame share above -45 dBFS, integrated LUFS, RMS, peak), so few ASR words can be told
    apart from silence (2026-09-22; run-side, outputs before it lack the two columns).
    """

    def __init__(
        self,
        *,
        selfplay_data: tk.Path,
        venv_python_path: tk.Path,
        asr_venv_python: tk.Path,
        asr_backend: str = "faster_whisper",
        asr_model: str = "medium",
        asr_batch_size: int = 16,
    ):
        self.selfplay_data = selfplay_data
        self.venv_python_path = venv_python_path
        self.asr_venv_python = asr_venv_python
        self.asr_backend = asr_backend
        self.asr_model = asr_model
        self.asr_batch_size = int(asr_batch_size)
        self.out_dir = self.output_path("dataset", directory=True)

    def tasks(self):
        yield Task("run", rqmt={"gpu": 1, "cpu": 4, "mem": 32, "time": 0.25})  # p95 5.7m, max 7.8m

    def run(self):
        """Decode the self-play codes to wavs, transcribe each channel with one long-lived
        ``ingest/podcast_asr.py --serve`` process, and write the dataset with the word timings."""
        import json
        import shutil

        from datasets import load_from_disk

        env = worker_env(offline=True)
        wav_dir = os.path.abspath("wav_scratch")
        subprocess.run(
            [
                self.venv_python_path.get(),
                "-m",
                "speech_llm.full_duplex.internal_models.personaplex.selfplay_decode",
                "--data",
                self.selfplay_data.get_path(),
                "--out_dir",
                wav_dir,
            ],
            env=env,
            check=True,
        )
        worker = os.path.join(full_duplex_dir(), "moshi_family", "ingest", "podcast_asr.py")
        cmd = [
            self.asr_venv_python.get(),
            worker,
            "--backend",
            self.asr_backend,
            "--model",
            self.asr_model,
            "--batch_size",
            str(self.asr_batch_size),
            "--serve",
        ]
        print(" ".join(cmd), flush=True)
        ds = load_from_disk(self.selfplay_data.get_path())
        words = {}
        write_progress(0, len(ds))
        # One long-lived ASR process (model loaded once); requests one per line on stdin, one JSON
        # response per line on stdout, logging on stderr (see podcast_asr.py).
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        try:
            for i in range(len(ds)):
                for side in ("a", "b"):
                    req = {
                        "wav": os.path.join(wav_dir, f"{i}_{side}.wav"),
                        "out": os.path.join(wav_dir, f"{i}_{side}.json"),
                    }
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                    resp = json.loads(proc.stdout.readline())
                    if not resp.get("ok"):
                        raise RuntimeError(f"ASR failed on row {i} side {side}: {resp}")
                    with open(req["out"]) as f:
                        words[(i, side)] = json.load(f)["words"]
                write_progress(i + 1, len(ds))
                print(f"[selfplay-asr] {i + 1}/{len(ds)}", flush=True)
        finally:
            proc.stdin.close()
            proc.wait()
        out = ds.add_column("words_a", [json.dumps(words[(i, "a")]) for i in range(len(ds))])
        out = out.add_column("words_b", [json.dumps(words[(i, "b")]) for i in range(len(ds))])
        energy = energy_columns(wav_dir, len(ds))
        for side in ("a", "b"):
            out = out.add_column(f"energy_{side}", [json.dumps(e) for e in energy[side]])
        out.save_to_disk(self.out_dir.get_path())
        n_words = sum(len(v) for v in words.values())
        act = [e["active_frac"] for side in ("a", "b") for e in energy[side]]
        print(
            f"[selfplay-asr] {len(ds)} conversations, {n_words} words; median active-frame share "
            f"{sorted(act)[len(act) // 2]:.2f} (> -45 dBFS)",
            flush=True,
        )
        shutil.rmtree(wav_dir)  # scratch audio; the dataset keeps the codes


def energy_columns(wav_dir: str, n_rows: int) -> dict:
    """``{"a": [..], "b": [..]}``: per row the ``energy.jsonl`` entry ``selfplay_decode`` wrote for
    that channel (without its ``i``/``side`` keys). A missing entry is an error, not an empty level."""
    import json

    got = {}
    with open(os.path.join(wav_dir, "energy.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            got[(int(e.pop("i")), e.pop("side"))] = e
    missing = [(i, s) for i in range(n_rows) for s in ("a", "b") if (i, s) not in got]
    if missing:
        raise RuntimeError(f"energy.jsonl lacks {len(missing)} channels, e.g. {missing[:3]}")
    return {s: [got[(i, s)] for i in range(n_rows)] for s in ("a", "b")}


class CustomSelfPlayPrompts(Job):
    """A self-play input dataset from hand-written prompt PAIRS instead of LLM-described windows.

    ``pairs``: ``[(name, prompt_a, prompt_b), ...]`` -- one prompt per side (the paper's Minimal line
    is prepended). Each pair is used ``voice_pairs`` times, each time with the two speakers of a
    different seeded JRE window from ``voice_data`` (an ``AttachPersonaPrompts(with_other_side=True)``
    output), so a pair is heard in more than one voice combination. Rows carry the columns
    ``internal_models.personaplex.selfplay`` reads, with the single level ``custom``.
    """

    def __init__(self, *, pairs: list, voice_data: tk.Path, voice_pairs: int = 2, seed: int = 0):
        self.pairs = [tuple(p) for p in pairs]
        assert len({p[0] for p in self.pairs}) == len(self.pairs), "pair names must be unique"
        self.voice_data = voice_data
        self.voice_pairs = int(voice_pairs)
        self.seed = int(seed)
        self.out_dir = self.output_path("dataset", directory=True)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import numpy as np
        from datasets import Dataset, load_from_disk

        src = load_from_disk(self.voice_data.get_path())
        ok = [i for i, v in enumerate(src["other_ok"]) if v]
        rng = np.random.default_rng(self.seed)
        pick = rng.choice(ok, size=len(self.pairs) * self.voice_pairs, replace=False).tolist()
        cols = ["id", "voice_codes", "voice_codes_other", "voice_label", "voice_label_other"]
        rows = []
        for n, (name, pa, pb) in enumerate(self.pairs):
            for k in range(self.voice_pairs):
                v = src.select_columns(cols)[int(pick[n * self.voice_pairs + k])]
                rows.append(
                    {
                        "id": f"custom:{name}#{k}",
                        "voice_window": v["id"],
                        "other_ok": True,
                        "context_level": ["custom"],
                        "context": [f"{PERSONA_MINIMAL} {pa}"],
                        "context_other": [f"{PERSONA_MINIMAL} {pb}"],
                        "voice_codes": v["voice_codes"],
                        "voice_codes_other": v["voice_codes_other"],
                        "voice_label": v["voice_label"],
                        "voice_label_other": v["voice_label_other"],
                    }
                )
        Dataset.from_list(rows).save_to_disk(self.out_dir.get_path())
        print(
            f"[custom-prompts] {len(self.pairs)} pairs x {self.voice_pairs} voice pairs = {len(rows)} rows", flush=True
        )

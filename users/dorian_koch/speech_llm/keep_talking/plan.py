"""Keep-talking training rows: SFT dialogues with distractors on the user channel while the assistant talks on.

Chain: ``UserDistractorPlan`` -> ``ChatterboxInferenceV2`` on its ``out_tts`` -> ``SftDialogueCodes(distractors=...)``.
"""

from __future__ import annotations

import os
import subprocess

from sisyphus import Job, Task, tk

from ..common import worker_env


class UserDistractorPlan(Job):
    """The distractors of the selected rows of ``cells`` and their TTS input (worker ``user_distractor_plan``)."""

    def __init__(
        self,
        *,
        cells: list,
        venv_python_path: tk.Path,
        per_cell: int,
        seed: int = 0,
        prompt_lang: str = "en",
        heldout_every: int = 25,
        max_sec: float = 60.0,
        code_version: int = 2,
    ):
        self.cells = [(str(n), p) for n, p in cells]
        self.venv_python_path = venv_python_path
        self.per_cell = int(per_cell)
        self.seed = int(seed)
        self.prompt_lang = str(prompt_lang)
        self.heldout_every = int(heldout_every)
        self.max_sec = float(max_sec)
        # the worker's texts and placement rules are code: a change of the plan they give bumps this
        self.code_version = int(code_version)
        self.out_plan = self.output_path("plan.jsonl")
        self.out_tts = self.output_path("tts_rows", directory=True)
        self.out_stats = self.output_path("stats.json")
        self.rqmt = {"cpu": 2, "mem": 16, "time": 1}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        cmd = [
            self.venv_python_path.get(), "-m", "speech_llm.full_duplex.data.corpora.user_distractor_plan",
            "--out", os.path.dirname(self.out_plan.get_path()),
            "--per_cell", str(self.per_cell),
            "--seed", str(self.seed),
            "--prompt_lang", self.prompt_lang,
            "--heldout_every", str(self.heldout_every),
            "--max_sec", str(self.max_sec),
        ] + [f"{n}={p.get_path()}" for n, p in self.cells]  # fmt: skip
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=worker_env(offline=True), check=True)

"""Supervised rows that teach a policy to pick its own answer up again after a remark meant for somebody else.

``ResumeQuestions`` -> ``persona_knowledge.OwnReplyCodes`` (the policy's own answers) -> ``ResumeRows``; worker
``data.corpora.resume_codes``.
"""

from __future__ import annotations

from sisyphus import Job, Task, tk

from ..common import run_worker_script
from ..persona_knowledge import OwnReplyCodes

_WORKER = "speech_llm.full_duplex.data.corpora.resume_codes"


class _ResumeCodesJob(Job):
    """Runs one command of the worker on the CPU; ``worker_args``: its command line."""

    venv_python_path: tk.Path

    def worker_args(self) -> list:
        raise NotImplementedError

    def tasks(self):
        yield Task("run", rqmt={"cpu": 16, "mem": 48, "time": 4})

    def run(self):
        args = [_WORKER, *self.worker_args()]
        run_worker_script(self.venv_python_path.get(), "-m", args, log_label=type(self).__name__)


class ResumeQuestions(_ResumeCodesJob):
    """The train clips of a ``HumDialTrack2Rows(side_speech=True)`` set as requests to a policy, in codes."""

    def __init__(self, *, clips: tk.Path, voices: tk.Path, prompt: str, venv_python_path: tk.Path, seed: int = 0):
        self.clips = clips
        self.voices = voices  # RlVoicePool.out_train: each row's voice prompt is drawn from it
        self.prompt = prompt
        self.venv_python_path = venv_python_path
        self.seed = seed
        self.out_dir = self.output_path("dataset", directory=True)
        self.out_plan = self.output_path("plan.json")
        self.out_summary = self.output_path("summary.json")

    def worker_args(self) -> list:
        return ["questions", "--clips", self.clips.get_path(), "--voices", self.voices.get_path(),
                "--prompt", self.prompt, "--out", self.out_dir.get_path(), "--plan", self.out_plan.get_path(),
                "--summary", self.out_summary.get_path(), "--seed", self.seed]  # fmt: skip


class ResumeRows(_ResumeCodesJob):
    """The training rows: a policy's ``answers`` to ``questions``, cut and resumed around the recorded remarks."""

    def __init__(self, *, questions: ResumeQuestions, answers: OwnReplyCodes, min_rows: int = 200):
        self.clips = questions.clips
        self.plan = questions.out_plan
        self.venv_python_path = questions.venv_python_path
        self.seed = questions.seed
        self.answers = answers.out_dir
        self.monologue = answers.out_monologue
        self.min_rows = min_rows  # of remarks, and of interruptions
        self.out_dir = self.output_path("dataset", directory=True)
        self.out_plans = self.output_path("plans.json")
        self.out_summary = self.output_path("summary.json")  # sink kind wl_data (result_notify)

    def worker_args(self) -> list:
        return ["rows", "--clips", self.clips.get_path(), "--answers", self.answers.get_path(),
                "--monologue", self.monologue.get_path(), "--plan", self.plan.get_path(),
                "--out", self.out_dir.get_path(), "--plans", self.out_plans.get_path(),
                "--summary", self.out_summary.get_path(), "--seed", self.seed, "--min_rows", self.min_rows]  # fmt: skip

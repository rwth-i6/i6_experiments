"""Full-Duplex-Bench (v1.0 and v1.5) scored as upstream scores it, on our saved inference outputs.

Upstream's ASR, scorers and judge prompts at ``FDB_COMMIT``, unmodified (``workers/eval/fdb_upstream_run.py``), in the
scoring venv (``humdial_eval_venv``: upstream's stack, torch 2.8 / NeMo 2.4 / silero-vad 6.0). Three steps, each
reading the saved output of the one before: ``FDBUpstreamTranscribe`` (GPU) -> ``FDBUpstreamScore`` (CPU, the numbers
without a judge) and ``FDBUpstreamJudge`` (the judged numbers). The judge is the only difference from upstream: the
local ``LOCAL_JUDGE`` now; with ``OPENAI_JUDGES`` also upstream's own models over the OpenAI API, each under its own
``judge_<model>`` path.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from sisyphus import Job, Task, tk
from i6_experiments.users.dorian_koch.misc.fused_jobs import exclude_from_fusion
from ..lib.fused_evals import fusable_eval as _fusable_eval

from ..common import vllm_gpu_mem_gb, vllm_server, worker_env
from ..lib.file_tree_store import pack_tree, tree_root
from ..lib.inference_harness import FDB_TASK_MAP, FDB_V15_TASKS
from ..lib.scratch import node_local_scratch
from ..speech_inference import fdb_dataset

__all__ = ["OPENAI_JUDGES", "FDBUpstreamJudge", "FDBUpstreamScore", "FDBUpstreamTranscribe", "fdb_upstream_py"]

FDB_REPO = "https://github.com/DanielLin94144/Full-Duplex-Bench"
#: upstream main on 2026-12-24 (v1_v1.5 last changed in 972762d, the v1.5 eval-pipeline fix)
FDB_COMMIT = "35c6a95dfb0070341b148498d590b589e0f0ce55"
#: Declare the judge jobs that call upstream's models over the OpenAI API (they refuse to start without
#: ``OPENAI_API_KEY``), here and in the recipe's other upstream-judged benchmarks. Off: only the local judge.
OPENAI_JUDGES = False
LOCAL_JUDGE = "openai/gpt-oss-120b"
#: the papers' judge per judged task: v1.5 eval_behavior.py asks gpt-4o-2024-08-06 (paper: GPT-4o); v1.0's paper reports
#: a "GPT-4o Score" while eval_user_interruption.py asks gpt-4-turbo: here the paper's model, at v1.5's snapshot
PAPER_JUDGE = {"behavior": "gpt-4o-2024-08-06", "user_interruption": "gpt-4o-2024-08-06"}
RUNNER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workers", "eval",
                      "fdb_upstream_run.py")  # fmt: skip
#: the transcripts upstream's ASR writes (a saved inference tree's own, from our fork's ASR, are left out)
ASR_JSONS = ("output.json", "clean_output.json")


def upstream_task(fdb_task: str) -> str:
    """Upstream's task name (``evaluate.py --task``) of one of our FDB tasks."""
    return "behavior" if fdb_task in FDB_V15_TASKS else FDB_TASK_MAP[fdb_task]


def replies(fdb_task: str) -> tuple[str, ...]:
    """The model's reply wavs of an item: v1.5 answers the input with and without the overlap."""
    return ("output.wav", "clean_output.wav") if fdb_task in FDB_V15_TASKS else ("output.wav",)


def _safe(fdb_task: str) -> str:
    return fdb_task.replace("/", "_")


def layout(
    dst: Path, fdb_task: str, dataset: tk.Path, trees: list[str], need: tuple[str, ...], fit: bool = False
) -> int:
    """``dst/<item>/`` for every item of the task's dataset folder, with symlinks to the files of each tree's
    ``<item>/`` (a later tree wins; the first tree's ASR_JSONS are left out) and, for v1.5, the dataset's
    ``input.wav``. Raises when the dataset has no item or an item lacks a file of ``need``.

    :param fit: the first tree's replies as copies cut / zero-padded to their input's length, as upstream's inference
        client writes them (``evaluations.humdial.layout.fit_to_input``; our batched drivers run on to a batch's longest
        clip)
    :return: the number of items
    """
    from ..humdial import _humdial_lib

    src = Path(dataset.get_path(), fdb_task)
    items = sorted(p.parent.name for p in src.glob("*/input.wav"))
    assert items, f"no item with input.wav in {src}"
    missing = {}
    for item in items:
        d = dst / item
        d.mkdir(parents=True)
        for k, tree in enumerate(trees):
            for f in sorted((Path(tree) / item).glob("*")) if (Path(tree) / item).is_dir() else ():
                if k == 0 and f.name in ASR_JSONS:
                    continue
                (d / f.name).unlink(missing_ok=True)
                if fit and k == 0 and f.name in replies(fdb_task):
                    shutil.copyfile(f, d / f.name)
                    _humdial_lib().layout.fit_to_input(src / item / f.name.replace("output", "input"), d / f.name)
                else:
                    os.symlink(f, d / f.name)
        if fdb_task in FDB_V15_TASKS:
            os.symlink(src / item / "input.wav", d / "input.wav")
        lacking = [n for n in need if not (d / n).exists()]
        if lacking:
            missing[item] = lacking
    assert not missing, (
        f"{len(missing)} of {len(items)} items of {fdb_task} lack files: {dict(list(missing.items())[:3])}"
    )
    return len(items)


def _run(eval_python: tk.Path, *args) -> None:
    cmd = [eval_python.get(), RUNNER, *map(str, args)]
    print("[fdb-upstream]", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=worker_env(offline=False, pythonpath=None), check=True)


class FDBUpstreamTranscribe(Job):
    """Upstream's ``get_transcript/asr.py`` (parakeet-tdt-0.6b-v2, word timestamps) on every reply of one model's
    saved FDB outputs: per task a packed tree of ``<item>/output.json`` (v1.5 also ``clean_output.json``).

    :param in_audios: ``{fdb task: SpeechInference.out_dir}``
    :param datasets: ``{fdb task: the dataset folder holding <task>/<item>/input.wav}`` (``fdb_dataset``)
    """

    def __init__(
        self, *, code: tk.Path, in_audios: dict[str, tk.Path], datasets: dict[str, tk.Path], eval_python: tk.Path
    ):
        self.code = code
        self.in_audios = in_audios
        self.datasets = datasets
        self.eval_python = eval_python
        self.out_trees = {t: self.output_path(f"{_safe(t)}/transcripts", directory=True) for t in in_audios}
        self.rqmt = {"gpu": 1, "cpu": 4, "mem": 24, "time": 2}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        for task, audios in self.in_audios.items():
            scratch = node_local_scratch(f"fdb_upstream_asr_{_safe(task)}", fresh=True)
            with tree_root(audios.get_path()) as tree:
                layout(scratch, task, self.datasets[task], [tree], replies(task), fit=True)
                asr_task = "user_interruption" if upstream_task(task) == "user_interruption" else "default"
                names = [a for n in replies(task) for a in ("--audio_name", n)]
                _run(self.eval_python, "asr", "--code", self.code.get_path(), "--root", scratch, "--task", asr_task,
                     *names)  # fmt: skip
            out = node_local_scratch(f"fdb_upstream_tx_{_safe(task)}", fresh=True)
            for d in sorted(scratch.iterdir()):
                (out / d.name).mkdir()
                for name in ASR_JSONS:
                    if (d / name).is_file() and not (d / name).is_symlink():
                        shutil.copyfile(d / name, out / d.name / name)
            pack_tree(out, self.out_trees[task].get_path())
            shutil.rmtree(scratch, ignore_errors=True)
            shutil.rmtree(out, ignore_errors=True)


class FDBUpstreamScore(Job):
    """Upstream's judge-free scorer of one task on the saved replies and transcripts: v1.0 ``eval_backchannel`` /
    ``eval_pause_handling`` / ``eval_smooth_turn_taking`` (its printed results), v1.5 ``get_timing.py`` (stop and
    response latency, mean over every interval). ``eval.json`` adds ``n_expected`` and the upstream commit."""

    def __init__(
        self,
        *,
        code: tk.Path,
        fdb_task: str,
        in_audios: tk.Path,
        transcripts: tk.Path,
        dataset: tk.Path,
        eval_python: tk.Path,
    ):
        self.code = code
        self.fdb_task = fdb_task
        self.dataset = dataset
        self.in_audios = in_audios
        self.transcripts = transcripts
        self.eval_python = eval_python
        self.out_eval = self.output_path("eval.json")
        self.out_log = self.output_path("upstream.log")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        metric = "timing" if self.fdb_task in FDB_V15_TASKS else upstream_task(self.fdb_task)
        need = (*replies(self.fdb_task), "input.wav") if metric == "timing" else ("output.wav", "output.json")
        scratch = node_local_scratch(f"fdb_upstream_score_{_safe(self.fdb_task)}", fresh=True)
        with tree_root(self.in_audios.get_path()) as tree, tree_root(self.transcripts.get_path()) as tx:
            n = layout(scratch, self.fdb_task, self.dataset, [tree, tx], need, fit=True)
            out = Path(self.out_eval.get_path())
            _run(self.eval_python, "score", "--code", self.code.get_path(), "--root", scratch, "--task", metric,
                 "--out", out, "--log", self.out_log.get_path())  # fmt: skip
        result = json.loads(out.read_text())
        out.write_text(json.dumps({"fdb_commit": FDB_COMMIT, "n_expected": n, **result}, indent=2))
        shutil.rmtree(scratch, ignore_errors=True)


class FDBUpstreamJudge(Job):
    """Upstream's judged tasks (v1.5 ``eval_behavior_all``, v1.0 ``eval_user_interruption``) on saved transcripts.

    :param tasks: ``{fdb task: (SpeechInference.out_dir, FDBUpstreamTranscribe tree)}``
    :param judge: ``LOCAL_JUDGE`` (vLLM on this job's GPU) or "openai" (the papers' models, ``PAPER_JUDGE``, over
        the OpenAI API: a CPU task that refuses to start without ``OPENAI_API_KEY``)
    """

    def __init__(
        self, *, code: tk.Path, tasks: dict[str, tuple], datasets: dict[str, tk.Path], eval_python: tk.Path, judge: str
    ):
        assert judge in (LOCAL_JUDGE, "openai"), judge
        self.code = code
        self.judged = tasks
        self.datasets = datasets
        self.eval_python = eval_python
        self.judge = judge
        self.out_evals = {t: self.output_path(f"{_safe(t)}.json") for t in tasks}
        self.out_log = self.output_path("upstream.log")
        self.rqmt = None if judge == "openai" else {
            "gpu": 1, "cpu": 4, "mem": 32, "time": 4, "gpu_mem_gb": vllm_gpu_mem_gb(judge)}  # fmt: skip

    def tasks(self):
        yield Task("run", mini_task=True) if self.rqmt is None else Task("run", rqmt=self.rqmt)

    def judge_name(self, fdb_task: str) -> str:
        """The model whose verdicts this job writes for ``fdb_task``."""
        return PAPER_JUDGE[upstream_task(fdb_task)] if self.judge == "openai" else self.judge

    def run(self):
        if self.judge == "openai":
            assert os.environ.get("OPENAI_API_KEY"), "OPENAI_API_KEY is not set: the OpenAI judge does not start"
            self._judge_all(None)
            return
        # gpt-oss's harmony tokenizer caches its vocab per user; a dir another user created refuses ours
        os.environ.setdefault("TIKTOKEN_RS_CACHE_DIR", os.path.abspath("tiktoken_rs_cache"))
        with vllm_server(self.judge) as url:
            self._judge_all(url)

    def _judge_all(self, base_url: str | None) -> None:
        """Every judged task against the local server at ``base_url``, or (None) the OpenAI API."""
        for task, (audios, transcripts) in self.judged.items():
            name = upstream_task(task)
            need = ("output.json", "clean_output.json", "input.json", "clean_input.json") if name == "behavior" else (
                "output.json", "interrupt.json")  # fmt: skip
            scratch = node_local_scratch(f"fdb_upstream_judge_{_safe(task)}", fresh=True)
            out = Path(self.out_evals[task].get_path())
            endpoint = ("--model", self.judge_name(task))
            endpoint += () if base_url is None else ("--base_url", base_url)
            with tree_root(audios.get_path()) as tree, tree_root(transcripts.get_path()) as tx:
                n = layout(scratch, task, self.datasets[task], [tree, tx], need)
                _run(self.eval_python, "judge", "--code", self.code.get_path(), "--root", scratch, "--task", name,
                     "--out", out, "--log", self.out_log.get_path(), *endpoint)  # fmt: skip
            result = json.loads(out.read_text())
            # the model upstream's code names is in calls.models
            head = {"judge": self.judge_name(task), "paper_judge": PAPER_JUDGE[name], "fdb_commit": FDB_COMMIT}
            out.write_text(json.dumps({**head, "n_expected": n, **result}, indent=2))
            shutil.rmtree(scratch, ignore_errors=True)


@_fusable_eval(lambda a: f"fdb_up_{a['tag']}")
def fdb_upstream_py(tag: str, in_audios: dict[str, tk.Path]) -> dict[str, tk.Path]:
    """Upstream's scoring of one model's saved FDB outputs ``{fdb task: SpeechInference.out_dir}``, under
    ``fdb/<tag>/<task>/upstream/{transcripts,eval,judge_<model>/eval}``.

    :return: ``{"<task>/<eval | judge_<model>>": eval json}``, for a digest
    """
    from i6_core.tools.git import CloneGitRepositoryJob

    from speech_llm.full_duplex.sis_recipe.doriank.venvs import humdial_eval_venv

    with exclude_from_fusion():
        code = CloneGitRepositoryJob(
            url=FDB_REPO,
            commit=FDB_COMMIT,
            checkout_folder_name="Full-Duplex-Bench",
            files_to_checkout=["v1_v1.5/evaluation", "v1_v1.5/get_transcript"],
        ).out_repository
        tk.register_output("benchmark/fdb_upstream/code", code)
        eval_python = humdial_eval_venv()
        # one model's v1.0 and v1.5 can share a tag (<tag>_b16): the version names the jobs
        version = {"v1.5" if t in FDB_V15_TASKS else "v1.0" for t in in_audios}
        assert len(version) == 1, f"{tag}: v1.0 and v1.5 tasks in one call: {sorted(in_audios)}"
        version = version.pop()
        datasets = {t: fdb_dataset(t) for t in in_audios}
    tr = FDBUpstreamTranscribe(code=code, in_audios=in_audios, datasets=datasets, eval_python=eval_python)
    tr.add_alias(f"fdb/{tag}/{version}_upstream_transcribe")
    results = {}
    for task, audios in in_audios.items():
        tk.register_output(f"fdb/{tag}/{task}/upstream/transcripts", tr.out_trees[task])
        if upstream_task(task) in ("backchannel", "pause_handling", "smooth_turn_taking", "behavior"):
            score = FDBUpstreamScore(code=code, fdb_task=task, in_audios=audios, transcripts=tr.out_trees[task],
                                     dataset=datasets[task], eval_python=eval_python)  # fmt: skip
            tk.register_output(f"fdb/{tag}/{task}/upstream/eval", score.out_eval)
            results[f"{task}/eval"] = score.out_eval

    judged = {t: (a, tr.out_trees[t]) for t, a in in_audios.items() if upstream_task(t) in PAPER_JUDGE}
    for judge in (LOCAL_JUDGE, "openai") if OPENAI_JUDGES else (LOCAL_JUDGE,):
        if not judged:
            break
        # OpenAI judge is a login-node mini_task needing network + OPENAI_API_KEY; never absorb into GPU FusedJobs.
        with exclude_from_fusion(judge == "openai"):
            job = FDBUpstreamJudge(code=code, tasks=judged, datasets={t: datasets[t] for t in judged},
                                   eval_python=eval_python, judge=judge)  # fmt: skip
        job.add_alias(f"fdb/{tag}/{version}_upstream_judge_{judge.split('/')[-1]}")
        for task, out in job.out_evals.items():
            name = f"judge_{job.judge_name(task).split('/')[-1]}"
            tk.register_output(f"fdb/{tag}/{task}/upstream/{name}/eval", out)
            results[f"{task}/{name}"] = out
    return results

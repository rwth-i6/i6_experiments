"""Guard: a storage="hf" SpeechInference reports progress from the scratch its run writes into.

``run`` (cwd = the job's ``work/`` dir) writes replies into ``CLIP_SCRATCH`` and packs them at the end; the progress
hooks (``completed_fraction`` / ``info``) counted ``<job>/clip_scratch`` instead, so every storage="hf" job showed 0
until done. CAN FAIL: the old path reads 0 of 3.

    CUDA_HOME=/usr .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_inference_progress.py
"""

import os
import sys
import tempfile

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")

from sisyphus import global_settings as gs  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.speech_inference import CLIP_SCRATCH, SpeechInference  # noqa: E402

with tempfile.TemporaryDirectory() as job_dir:
    work = os.path.join(job_dir, gs.JOB_WORK_DIR)
    os.makedirs(work)
    cwd = os.getcwd()
    os.chdir(work)  # the task's cwd, as sisyphus runs it
    try:
        scratch = os.path.abspath(CLIP_SCRATCH)  # where run() writes
    finally:
        os.chdir(cwd)
    os.makedirs(scratch)
    for i in range(3):
        open(os.path.join(scratch, f"q{i}.wav"), "w").close()
    job = object.__new__(SpeechInference)  # Job.__new__ needs a graph; the hooks read only these
    job.mode, job.storage, job._total_cache = "knowledge", "hf", 4
    job._sis_path = lambda name=None: os.path.join(job_dir, name) if name else job_dir
    assert job._progress_dir() == scratch, (job._progress_dir(), scratch)
    assert job.completed_fraction() == 0.75 and job.info() == "3/4 clips", (job.completed_fraction(), job.info())
print("check_inference_progress: storage=hf progress counts the scratch run() writes (3/4)")

# The long GPU jobs that had no completed_fraction (code review 2026-12-03). CAN FAIL: before, these classes had none.
import json  # noqa: E402
import types  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.common import map_concurrent  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.moshirag_qa_bench import MRQAScore  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.sft_dialogues import RlDesignVoices, SftDesignVoices  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.sft_pipeline import SftParlerVoices  # noqa: E402

with tempfile.TemporaryDirectory() as job_dir:
    work = os.path.join(job_dir, gs.JOB_WORK_DIR)
    os.makedirs(work)
    job = object.__new__(MRQAScore)
    job._sis_path = lambda name=None: os.path.join(job_dir, name) if name else job_dir
    assert job.completed_fraction() is None, "progress before any marker"
    cwd = os.getcwd()
    os.chdir(work)  # run()'s cwd: map_concurrent writes its marker there, as MRQAScore.run passes it
    try:
        map_concurrent(lambda x: x, range(30), concurrency=2, progress_path="progress.json")
    finally:
        os.chdir(cwd)
    assert job.completed_fraction() == 1.0, job.completed_fraction()
    with open(os.path.join(work, "progress.json"), "w") as f:
        json.dump({"done": 10, "total": 40}, f)
    assert job.completed_fraction() == 0.25, job.completed_fraction()
print("check_inference_progress: MRQAScore reads map_concurrent's progress.json (0.25)")

for cls in (SftDesignVoices, RlDesignVoices, SftParlerVoices):
    with tempfile.TemporaryDirectory() as w:
        job = object.__new__(cls)
        job.out_work = types.SimpleNamespace(get_path=lambda w=w: w)
        assert job.completed_fraction() is None, f"{cls.__name__}: progress before jobs.json"
        with open(os.path.join(w, "jobs.json"), "w") as f:
            json.dump([{"id": f"c{i}"} for i in range(4)], f)
        os.makedirs(os.path.join(w, "wav"))
        for name in ("c0.wav", "c1.wav", "c2.part.wav"):  # the worker writes <id>.part.wav, then renames
            open(os.path.join(w, "wav", name), "w").close()
        assert job.completed_fraction() == 0.5, (cls.__name__, job.completed_fraction())
print("check_inference_progress: Sft/RlDesignVoices + SftParlerVoices count wav/<id>.wav of jobs.json (2/4)")

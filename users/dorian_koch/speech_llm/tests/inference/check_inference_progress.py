"""Guard: a storage="hf" SpeechInference reports progress from the scratch its run writes into.

``run`` (cwd = the job's ``work/`` dir) writes replies into ``CLIP_SCRATCH`` and packs them at the end; the progress
hooks (``completed_fraction`` / ``info``) counted ``<job>/clip_scratch`` instead, so every storage="hf" job showed 0
until done. CAN FAIL: the old path reads 0 of 3.

    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/inference/check_inference_progress.py

The last section (B9, 2026-12-05) drives eleven more Job classes with fake work dirs; ``PROGRESS_MUTANT=<name>``
(no_ticks, loops_unticked, top_level_only, watcher_noop, workers_silent, marker_elsewhere, stale_markers, grade_untick,
unwired) reintroduces one defect and the guard must fail; section 7 runs LLMPreprocess's ticks (``preprocess_unread``).

Section 8 (2026-12-23) adds fifteen more classes (``r2_unread``, ``r2_silent``, ``r2_shards_top``, ``r2_writer_dead``).
"""

import os
import sys
import tempfile

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")

from sisyphus import global_settings as gs

from i6_experiments.users.dorian_koch.speech_llm.speech_inference import CLIP_SCRATCH, SpeechInference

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

# ---- B9, second pass (2026-12-05): the rest of the long jobs ------------------------------------------------------
# Real Job classes with fake work dirs: the marker the job's worker writes -> ``completed_fraction`` moves 0 -> 1.
# PROGRESS_MUTANT=<name> reintroduces one defect (see MUTANTS); the section must then fail (run with each).
import contextlib  # noqa: E402
import functools  # noqa: E402
import inspect  # noqa: E402
import multiprocessing  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import i6_experiments.users.dorian_koch.speech_llm.common as C  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.humdial import HumDialInference, HumDialTranscribe, transcribe_counts  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.knowledge_benchmark import (  # noqa: E402
    ChatterboxSingleSpeakerInference,
    LLMGrading,
    WhisperTranscription,
)
from i6_experiments.users.dorian_koch.speech_llm.mtr_duplexbench import MTRJudge  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.selfplay_bench import RlVoicePool  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.sft_dialogues import SftWriteDialogues  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.sft_pipeline import (  # noqa: E402
    SftTagRequests,
    SftVoiceTexts,
    tag_requests,
    write_voice_texts,
)
from i6_experiments.users.dorian_koch.speech_llm.voicebench import VoiceBenchResponses  # noqa: E402

SPEECH_LLM = Path("recipe/i6_experiments/users/dorian_koch/speech_llm")
MUT = os.environ.get("PROGRESS_MUTANT", "")
MUTANTS = ("no_ticks", "loops_unticked", "top_level_only", "watcher_noop", "workers_silent", "marker_elsewhere",
           "stale_markers", "grade_untick", "unwired", "row_jobs_unmarked", "write_rows_drops_path",
           "stale_row_markers", "preprocess_unread")  # fmt: skip


def _lost_tick(*a, **k):
    return None


if MUT == "no_ticks":  # a tick that never lands (the old ex.map loops had no counter)
    C.tick_progress = _lost_tick
if MUT == "loops_unticked":  # the request loops no longer wrap their items
    C.ticked = lambda fn, path: fn
if MUT == "stale_markers":  # a retry keeps the dead attempt's markers
    C.clear_progress_markers = functools.partial(C.clear_progress_markers, top_only=True)  # the per-GPU ones stay
if MUT == "top_level_only":  # a reader of <work>/progress.json alone: misses every per-GPU worker's gpu<k>/
    WhisperTranscription.completed_fraction = lambda self: C.job_progress_fraction(self, ("progress.json",))
if MUT == "watcher_noop":  # a watcher that never writes
    C.progress_watcher = lambda count, path="progress.json", every=20.0: __import__("contextlib").nullcontext()


def _src(path: str) -> str:
    text = (SPEECH_LLM / path).read_text()
    if MUT == "marker_elsewhere":
        text = text.replace("write_progress(", "write_progress(0, 0, 'status.json') or write_progress(")
    return text.replace("write_progress(", "write_prog(") if MUT == "workers_silent" else text


def _job(cls, job_dir):
    job = object.__new__(cls)
    job._sis_path = lambda name=None: os.path.join(job_dir, name) if name else job_dir
    return job


def _marker(path, done, total):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"done": done, "total": total}, f)


# 1. every class reads the marker its worker writes (per-GPU workers: gpu<k>/progress.json, summed)
FLAT = (LLMGrading, SftWriteDialogues, SftVoiceTexts, SftTagRequests, MTRJudge, HumDialInference,
        HumDialTranscribe, RlVoicePool)  # fmt: skip
PER_GPU = (WhisperTranscription, ChatterboxSingleSpeakerInference, VoiceBenchResponses)
for cls in FLAT + PER_GPU:
    assert "completed_fraction" in vars(cls), f"{cls.__name__} has no completed_fraction"
    with tempfile.TemporaryDirectory() as job_dir:
        work = os.path.join(job_dir, gs.JOB_WORK_DIR)
        os.makedirs(work)
        job = _job(cls, job_dir)
        assert job.completed_fraction() is None, f"{cls.__name__}: progress before any marker"
        shards = ("gpu0", "gpu1") if cls in PER_GPU else (".",)
        for k, s in enumerate(shards):
            _marker(os.path.join(work, s, "progress.json"), 10 * (k + 1), 40)
        want = 0.25 if len(shards) == 1 else 30 / 80
        assert abs(job.completed_fraction() - want) < 1e-9, (cls.__name__, job.completed_fraction(), want)
        for s in shards:
            _marker(os.path.join(work, s, "progress.json"), 40, 40)
        assert job.completed_fraction() == 1.0, (cls.__name__, job.completed_fraction())
print(f"check_inference_progress: {len(FLAT) + len(PER_GPU)} job classes: None -> marker fraction -> 1.0 (per-GPU "
      "summed)")

# 2. ticks from several processes (datasets.map workers): start_ticks, 20 of 40 ticks -> 0.5 -> 1.0
with tempfile.TemporaryDirectory() as job_dir:
    work = os.path.join(job_dir, gs.JOB_WORK_DIR)
    os.makedirs(work)
    job = _job(LLMGrading, job_dir)
    cwd = os.getcwd()
    os.chdir(work)
    try:
        C.start_ticks(40)
        ticks = os.path.abspath("progress.ticks")
        assert job.completed_fraction() == 0.0, job.completed_fraction()
        with multiprocessing.get_context("fork").Pool(4) as pool:
            pool.map(C.tick_progress, [ticks] * 20)
            assert job.completed_fraction() == 0.5, job.completed_fraction()
            pool.map(C.tick_progress, [ticks] * 20)
        assert job.completed_fraction() == 1.0, job.completed_fraction()
        C.start_ticks(40)  # a retry starts from zero, not from the failed attempt's ticks
        assert job.completed_fraction() == 0.0, job.completed_fraction()
    finally:
        os.chdir(cwd)
print("check_inference_progress: ticks from 4 processes add up (0 -> 20/40 -> 40/40); a retry resets")


# 3. the real request loops tick once per item, kept or dropped (fake OpenAI client)
class _Msg:
    def __init__(self, content):
        self.message = types.SimpleNamespace(content=content)


class _FakeOpenAI:
    reply = json.dumps({"text": " ".join(["word"] * 28)})

    def __init__(self, *a, **k):
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kw):
        return types.SimpleNamespace(choices=[_Msg(self.reply)])


import openai  # noqa: E402

_real_openai = openai.OpenAI
openai.OpenAI = _FakeOpenAI
try:
    with tempfile.TemporaryDirectory() as d:
        ticks = os.path.join(d, "progress.ticks")
        marker = os.path.join(d, "progress.json")
        for name, call, n in (
            (
                "write_voice_texts",
                lambda t: write_voice_texts(
                    [{"id": "p0", "text": "a cook"}], ["en"], 6, 0, "http://x", "m", workers=3, ticks=t
                ),
                6,
            ),
            (
                "tag_requests",
                lambda t: tag_requests(
                    [{"id": f"r{i}", "text": "hi"} for i in range(5)], "en", "http://x", "m", workers=2, ticks=t
                ),
                5,
            ),
        ):
            if os.path.exists(ticks):
                os.remove(ticks)
            _marker(marker, 0, n)
            job = _job(SftVoiceTexts, d)
            job._sis_path = lambda name=None, d=d: d
            assert job.completed_fraction() == 0.0, (name, job.completed_fraction())
            with contextlib.suppress(Exception):  # the stats of failed items are not what is checked here
                call(ticks)
            assert job.completed_fraction() == 1.0, (name, job.completed_fraction())
finally:
    openai.OpenAI = _real_openai
print("check_inference_progress: write_voice_texts and tag_requests tick once per item (0 -> 1)")

# 4. a subprocess writing into node-local scratch: progress_watcher polls it (HumDial inference / transcription)
with tempfile.TemporaryDirectory() as job_dir:
    work_job = os.path.join(job_dir, gs.JOB_WORK_DIR)
    scratch = Path(job_dir, "scratch")
    for c in ("ask", "talk"):
        (scratch / c).mkdir(parents=True)
        for i in range(2):
            (scratch / c / f"{i}_output.wav").write_bytes(b"x")
    os.makedirs(work_job)
    job = _job(HumDialTranscribe, job_dir)
    assert transcribe_counts(Path(job_dir, "nowhere"), ["ask"]) is None
    cwd = os.getcwd()
    os.chdir(work_job)
    try:
        _marker(os.path.join(work_job, "progress.json"), 9, 10)  # a failed attempt's marker
        with C.progress_watcher(lambda: None, every=0.05):  # setup: nothing to count yet
            time.sleep(0.2)
            assert job.completed_fraction() is None, f"stale marker kept: {job.completed_fraction()}"
        with C.progress_watcher(lambda: transcribe_counts(scratch, ["ask", "talk"]), every=0.05):
            time.sleep(0.3)
            assert job.completed_fraction() == 0.0, job.completed_fraction()
            for k, w in enumerate(sorted(scratch.glob("*/*.wav"))):
                w.with_suffix(".json").write_text("{}")
                if k == 1:
                    time.sleep(0.4)
                    assert job.completed_fraction() == 0.5, job.completed_fraction()
            time.sleep(0.4)
            assert job.completed_fraction() == 1.0, job.completed_fraction()
    finally:
        os.chdir(cwd)
print("check_inference_progress: progress_watcher + transcribe_counts follow scratch (0 -> 2/4 -> 4/4)")

# 4b. a retry: the per-GPU runner drops the dead attempt's shard markers (here a 4-GPU attempt, then 1 GPU)
with tempfile.TemporaryDirectory() as job_dir:
    work = os.path.join(job_dir, gs.JOB_WORK_DIR)
    for k in range(4):
        _marker(os.path.join(work, f"gpu{k}", "progress.json"), 100, 250)
    script = os.path.join(job_dir, "w.py")
    Path(script).write_text("pass\n")
    cwd = os.getcwd()
    os.chdir(work)
    try:
        C.run_worker_script_per_gpu(sys.executable, script, lambda k, n: [], log_label="stale", with_hf_home=False)
    finally:
        os.chdir(cwd)
    job = _job(WhisperTranscription, job_dir)
    assert job.completed_fraction() is None, f"dead attempt's markers kept: {job.completed_fraction()}"
print("check_inference_progress: a retried per-GPU run starts without the dead attempt's markers")

# 5. the RL voice pool worker's marker (candidates embedded of candidates + 1; the last unit is the whole job)
sys.path.insert(0, "recipe")
import numpy as np  # noqa: E402
from speech_llm.full_duplex.data.corpora import rl_voice_pool as rvp  # noqa: E402

with tempfile.TemporaryDirectory() as job_dir:
    work = os.path.join(job_dir, gs.JOB_WORK_DIR)
    os.makedirs(work)
    job = _job(RlVoicePool, job_dir)
    cwd, (read, emb_f) = os.getcwd(), (rvp._read, lambda w: {m: np.zeros(2) for m in rvp.MODELS})
    os.chdir(work)
    rvp._read = lambda data: (np.ones(16000 * 6, dtype=np.float32), 16000)
    try:
        cands = [{"cls": "real", "data": b"", "origin": "o", "gender": "female", "label": f"o:{i}"} for i in range(120)]
        rvp.write_progress(120, 121)  # a failed attempt's marker
        rvp._progress_start()  # what main() does first, before any model loads
        assert job.completed_fraction() == 0.0, f"stale marker kept: {job.completed_fraction()}"
        rvp._windows(cands, emb_f, 4.0, 0.0, {}, time.time())
        mid = job.completed_fraction()
        assert mid is not None and 0.8 < mid < 1.0, mid  # the embedding is done, the selection and writing are not
        rvp._progress_done(len(cands))  # what main() does last
        assert job.completed_fraction() == 1.0
    finally:
        rvp._read = read
        os.chdir(cwd)
print(f"check_inference_progress: rl_voice_pool marker {mid:.3f} after the embeddings, 1.0 at the end")

# 6. wiring that cannot run without a GPU: the worker scripts write the marker, the jobs hand it the counter
import ast  # noqa: E402
import textwrap  # noqa: E402

for script in (
    "workers/eval/whisper_benchmark_inference.py",
    "workers/eval/parakeet_benchmark_inference.py",
    "workers/tts/chatterbox_benchmark_inference.py",
    "workers/eval/voicebench_responses.py",
):
    text = _src(script)
    calls = [
        n
        for n in ast.walk(ast.parse(text.replace("write_prog(", "wp(")))
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("write_progress",)
    ]
    assert len(calls) >= 2, f"{script}: the worker writes no progress marker"
    # the marker lands in cwd as progress.json (job_progress_fraction reads <work>/[gpu<k>/]progress.json): no path
    assert all(len(c.args) == 2 and not c.keywords for c in calls), f"{script}: the marker goes elsewhere"


def _code(fn):
    code = inspect.getsource(fn)
    if MUT == "grade_untick":  # grade_fn no longer ticks
        code = code.replace("tick_progress(ticks)", "pass")
    if MUT == "stale_row_markers":  # run() no longer clears the dead attempt's marker
        code = code.replace("clear_progress_markers(", "keep(")
    if MUT == "row_jobs_unmarked":  # the row jobs' map_concurrent calls lose their marker path
        code = code.replace("progress_path=", "pp=")
    if MUT == "r2_silent":  # the loops no longer write their marker
        code = code.replace("write_progress(", "write_prog(")
    if MUT == "unwired":
        code = code.replace("ticks=", "tk=").replace("progress_watcher", "pw").replace("tick_progress", "tp")
        code = code.replace("_progress_start", "ps").replace("_progress_done", "pd")
    return code


def _calls(fn, name: str, inside: str | None = None) -> bool:
    """Does ``fn``'s source call ``name`` (inside the nested function ``inside``, if given)? AST, not text."""
    tree = ast.parse(textwrap.dedent(_code(fn)))
    scope = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == inside] if inside else [tree]
    return any(isinstance(c, ast.Call) and getattr(c.func, "id", "") == name for s in scope for c in ast.walk(s))


assert "ticks=ticks" in _code(SftWriteDialogues.run), "SftWriteDialogues.run: no ticks"
assert "progress_watcher(" in _code(HumDialInference._run), "HumDialInference._run: no watcher"
assert "progress_watcher(" in _code(HumDialTranscribe._run), "HumDialTranscribe._run: no watcher"
assert _calls(LLMGrading.run, "tick_progress", inside="grade_fn"), "LLMGrading grade_fn never ticks"
for fn_name in ("_progress_start", "_progress_done"):
    assert _calls(rvp.main, fn_name), f"rl_voice_pool.main never calls {fn_name}"
print("check_inference_progress: GPU workers write the marker; SftWriteDialogues / HumDial are wired to it")

# 7. (2026-12-23) the vLLM row jobs, TriviaAskerPrompts and LLMPreprocess report progress
from i6_experiments.users.dorian_koch.speech_llm.broad_questions import VerifyBroadQuestions  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.common import VllmRowJob  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.instruct_prompts import (  # noqa: E402
    InstructPromptPrep,
    InstructThreadPrep,
)
from i6_experiments.users.dorian_koch.speech_llm.knowledge_benchmark import LLMPreprocess  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.selfplay_trivia import prompt_writer as PW  # noqa: E402

for cls in (InstructPromptPrep, InstructThreadPrep, VerifyBroadQuestions):  # the base's fraction reads their marker
    assert issubclass(cls, VllmRowJob) and "completed_fraction" not in vars(cls)
    with tempfile.TemporaryDirectory() as job_dir:
        work = os.path.join(job_dir, gs.JOB_WORK_DIR)
        os.makedirs(work)
        job = _job(cls, job_dir)
        assert job.completed_fraction() is None, f"{cls.__name__}: progress before any marker"
        _marker(os.path.join(work, "progress.json"), 10, 40)
        assert job.completed_fraction() == 0.25, (cls.__name__, job.completed_fraction())
    run_src = textwrap.dedent(_code(cls.run))
    nodes = ast.walk(ast.parse(run_src))
    calls = [c for c in nodes if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "map_concurrent"]
    marked = all("progress_path" in [k.arg for k in c.keywords] for c in calls)
    assert calls and marked, f"{cls.__name__}.run: no marker"
    assert _calls(cls.run, "clear_progress_markers"), f"{cls.__name__}.run keeps a failed attempt's marker"
    with tempfile.TemporaryDirectory() as job_dir:  # the helper run() calls: a retry starts without the old marker
        work = os.path.join(job_dir, gs.JOB_WORK_DIR)
        os.makedirs(work)
        _marker(os.path.join(work, "progress.json"), 30, 40)
        C.clear_progress_markers(work)
        assert _job(cls, job_dir).completed_fraction() is None

with tempfile.TemporaryDirectory() as job_dir:  # TriviaAskerPrompts: write_rows is what its run() calls
    work = os.path.join(job_dir, gs.JOB_WORK_DIR)
    os.makedirs(work)
    job = _job(PW.TriviaAskerPrompts, job_dir)
    assert job.completed_fraction() is None
    rows = [{"row": i, "variant": "literal", "persona": "a cook", "questions": ["Who?"]} for i in range(30)]
    _real_map = PW.map_concurrent
    if MUT == "write_rows_drops_path":  # write_rows no longer hands the marker path on

        def _no_marker(*a, progress_path=None, **k):
            return _real_map(*a, **k)

        PW.map_concurrent = _no_marker
    try:
        PW.write_rows(rows, None, concurrency=2, progress_path=os.path.join(work, "progress.json"))
    finally:
        PW.map_concurrent = _real_map
    assert job.completed_fraction() == 1.0, f"write_rows writes no marker: {job.completed_fraction()}"
    assert "progress_path=os.path.abspath" in _code(PW.write_asker_prompts) or "progress_path=progress_path" in _code(
        PW.write_asker_prompts
    )
    assert "progress_path=os.path.abspath" in _code(PW.TriviaAskerPrompts.run), "run() passes no marker path"
    assert _calls(PW.TriviaAskerPrompts.run, "clear_progress_markers"), "TriviaAskerPrompts keeps a failed marker"

assert _calls(LLMPreprocess.run, "start_ticks"), "LLMPreprocess.run never starts the ticks"
assert _calls(LLMPreprocess.run, "ticked"), "LLMPreprocess rows never tick"
if MUT == "preprocess_unread":  # a reader that misses the ticks beside progress.json
    LLMPreprocess.completed_fraction = lambda self: C.job_progress_fraction(self, ("status.json",))
with tempfile.TemporaryDirectory() as job_dir:  # its run(): start_ticks, then ticked rows in datasets.map's processes
    work = os.path.join(job_dir, gs.JOB_WORK_DIR)
    os.makedirs(work)
    job = _job(LLMPreprocess, job_dir)
    assert job.completed_fraction() is None, "LLMPreprocess: progress before any marker"
    cwd = os.getcwd()
    os.chdir(work)
    try:
        C.start_ticks(40)
        row = C.ticked(lambda x: x, os.path.abspath("progress.ticks"))  # a closure: forked, not pickled
        assert job.completed_fraction() == 0.0, job.completed_fraction()
        fork = multiprocessing.get_context("fork")
        for done, n in ((10, 10), (40, 30)):
            procs = [fork.Process(target=lambda k=k, n=n: [row(i) for i in range(k, n, 4)]) for k in range(4)]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
            assert job.completed_fraction() == done / 40, f"LLMPreprocess: {job.completed_fraction()} after {done}/40"
    finally:
        os.chdir(cwd)
print("check_inference_progress: VllmRowJob subclasses, TriviaAskerPrompts, LLMPreprocess report progress")


# ---- 8. (2026-12-23) the GPU jobs whose workers or loops had no marker, and their readers --------------------------
# Real Job classes with fake work dirs (the marker the worker writes -> ``completed_fraction`` 0 -> 1), the shared
# writer and the censor shard writer run for real, and the worker / loop wiring that needs a GPU checked by AST.
from i6_experiments.users.dorian_koch.speech_llm.audex_selfdistill import AudexSelfDistillGen  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.audex_speech_qa import AudexSpeechQA  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.audex_speech_s2s import AudexSpeechS2S  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.forced_choice import KnowledgeForcedChoice  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.interaction_bench import InteractionBenchInference  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.mtr_duplexbench import MTRDuplexEval  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.persona_knowledge import KnowledgeQuestionWordsCTC  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.persona_selfplay import SelfPlayTranscribe  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.row_filters import CensorFlaggedWords  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.seamless_jobs import SeamlessSegmentEncodeJob  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.selfplay_bench import SelfPlayScenarioGen  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.system_prompts.pool import SystemPromptPool  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.text_mode_probe import TextModeKnowledgeProbe  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.tts import ParlerTTSInference  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.voicebench import VoiceBenchPackedScore  # noqa: E402

FULL_DUPLEX = Path("recipe/speech_llm/full_duplex")
sys.path.insert(0, os.path.dirname(os.path.dirname(str(FULL_DUPLEX))))  # speech_llm's parent
from speech_llm.full_duplex.common import progress_marker  # noqa: E402

if MUT == "r2_unread":  # a reader of another file than the workers write
    for _cls in (KnowledgeForcedChoice, SystemPromptPool, AudexSpeechQA):
        _cls.completed_fraction = lambda self: C.job_progress_fraction(self, ("status.json",))
if MUT == "r2_shards_top":  # a censor reader of <work>/progress.json alone: misses every shard's
    CensorFlaggedWords.completed_fraction = lambda self: C.job_progress_fraction(self, ("progress.json",))
if MUT == "r2_writer_dead":  # the shared writer never lands
    progress_marker.write_progress = lambda *a, **k: None

FLAT2 = (KnowledgeForcedChoice, KnowledgeQuestionWordsCTC, TextModeKnowledgeProbe, InteractionBenchInference,
         MTRDuplexEval, SelfPlayScenarioGen, SystemPromptPool, AudexSpeechQA, AudexSpeechS2S, AudexSelfDistillGen,
         SelfPlayTranscribe, VoiceBenchPackedScore)  # fmt: skip

# 8a. every class reads the marker its worker writes (flat <work>/progress.json)
for cls in FLAT2:
    assert issubclass(cls, C.MarkerProgress), f"{cls.__name__} has no completed_fraction"
    with tempfile.TemporaryDirectory() as job_dir:
        work = os.path.join(job_dir, gs.JOB_WORK_DIR)
        os.makedirs(work)
        job = _job(cls, job_dir)
        assert job.completed_fraction() is None, f"{cls.__name__}: progress before any marker"
        _marker(os.path.join(work, "progress.json"), 10, 40)
        assert job.completed_fraction() == 0.25, (cls.__name__, job.completed_fraction())
        _marker(os.path.join(work, "progress.json"), 40, 40)
        assert job.completed_fraction() == 1.0, (cls.__name__, job.completed_fraction())

# 8b. the three readers with another root: censor (sum over shard_<k>/), seamless (out_dir), parler (the voice files)
with tempfile.TemporaryDirectory() as job_dir:
    work = os.path.join(job_dir, gs.JOB_WORK_DIR)
    os.makedirs(work)
    job = _job(CensorFlaggedWords, job_dir)
    assert job.completed_fraction() is None
    for k, done in enumerate((10, 30)):
        _marker(os.path.join(work, f"shard_{k}", "progress.json"), done, 40)
    assert job.completed_fraction() == 0.5, job.completed_fraction()
with tempfile.TemporaryDirectory() as job_dir, tempfile.TemporaryDirectory() as out_dir:
    job = _job(SeamlessSegmentEncodeJob, job_dir)
    job.out_dir = types.SimpleNamespace(get_path=lambda: out_dir)
    assert job.completed_fraction() is None
    _marker(os.path.join(out_dir, "progress.json"), 5, 20)
    assert job.completed_fraction() == 0.25, job.completed_fraction()
with tempfile.TemporaryDirectory() as job_dir, tempfile.TemporaryDirectory() as out_dir:
    job = _job(ParlerTTSInference, job_dir)
    job.out_dir = types.SimpleNamespace(get_path=lambda: out_dir)
    job.voices_per_prompt, job.voice_descriptions = 2, ["a", "b"]
    assert job.completed_fraction() == 0.0
    for name in list(job.get_filenames())[:1]:
        Path(out_dir, name).write_bytes(b"x")
    assert job.completed_fraction() == 0.25, job.completed_fraction()
    for name in job.get_filenames():
        Path(out_dir, name).write_bytes(b"x")
    assert job.completed_fraction() == 1.0
print(f"check_inference_progress: {len(FLAT2) + 3} more job classes: None -> marker fraction -> 1.0 (censor shards "
      "summed, seamless out_dir, parler files)")

# 8c. the shared writer and the censor shard writer, run for real
import importlib  # noqa: E402

with tempfile.TemporaryDirectory() as job_dir:
    work = os.path.join(job_dir, gs.JOB_WORK_DIR)
    os.makedirs(work)
    cwd = os.getcwd()
    os.chdir(work)
    try:
        progress_marker.write_progress(10, 40)  # the default path: ./progress.json
        assert C.job_progress_fraction(_job(KnowledgeForcedChoice, job_dir), ("progress.json",)) == 0.25
        censor = importlib.import_module("speech_llm.full_duplex.internal_models.personaplex.censor_words")
        write = censor._progress_writer("shard_0", 8)
        assert _job(CensorFlaggedWords, job_dir).completed_fraction() == 0.0
        write(2)
        assert _job(CensorFlaggedWords, job_dir).completed_fraction() == 0.25
        write(8)
        assert _job(CensorFlaggedWords, job_dir).completed_fraction() == 1.0
    finally:
        os.chdir(cwd)
print("check_inference_progress: progress_marker.write_progress lands in cwd; the censor shard writer fills shard_0/")

# 8c2. two drivers run for real on the CPU with a fake model: the text probe and the interaction bench driver
text_probe = importlib.import_module("speech_llm.full_duplex.common.training.text_mode_probe")
ib_driver = importlib.import_module("speech_llm.full_duplex.evaluations.interaction_bench.driver")
ib_protocol = importlib.import_module("speech_llm.full_duplex.evaluations.interaction_bench.protocol")
mtr_driver = importlib.import_module("speech_llm.full_duplex.evaluations.mtr.driver")


class _FakeLM:
    stops, report_silent, silent_argmax = False, False, 0

    def prompt(self, row):
        return row["question"]

    def prefill(self, prompt):
        pass

    def next(self):
        return 1

    def decode(self, ids):
        return "an answer"


with tempfile.TemporaryDirectory() as job_dir:
    work = os.path.join(job_dir, gs.JOB_WORK_DIR)
    os.makedirs(work)
    cwd = os.getcwd()
    os.chdir(work)
    try:
        with open("q.jsonl", "w") as f:
            f.writelines(json.dumps({"question": f"q{i}"}) + "\n" for i in range(4))
        probe_args = types.SimpleNamespace(questions="q.jsonl", limit=None, out="a.jsonl", family="moshi",
                                           hf_repo="x", overlay=None, max_new=2)  # fmt: skip
        text_probe.probe(_FakeLM(), probe_args)
        assert _job(TextModeKnowledgeProbe, job_dir).completed_fraction() == 1.0, "text probe: no marker"

        # interaction bench: 3 items, the middle one already done by an earlier attempt (meta.json): it counts
        sr = ib_protocol.SR
        items = [types.SimpleNamespace(root="r", task="t", item=f"i{k}", key=f"t/i{k}", interrupt_text=None,
                                       src=None, injections=None, user=np.zeros(sr // 10, dtype=np.float32),
                                       run_id=lambda: "0") for k in range(3)]  # fmt: skip
        done_dir = Path("runs/r/t/i1") / f"live_0_{ib_protocol.SYSTEM_ID}"
        done_dir.mkdir(parents=True)
        (done_dir / "meta.json").write_text("{}")
        seen = []
        fake_reply = lambda pcm, seed: seen.append(  # noqa: E731
            _job(InteractionBenchInference, job_dir).completed_fraction()) or np.zeros_like(pcm)
        saved = (ib_protocol.items, ib_driver.make_reply, mtr_driver.load_model)
        ib_protocol.items = lambda root, tasks: items
        ib_driver.make_reply = lambda backend, model: fake_reply
        mtr_driver.load_model = lambda *a, **k: object()
        try:
            ib_driver.run(types.SimpleNamespace(tasks="", limit=0, data_root="d", out_dir="runs", backend="b",
                                                hf_repo="x", seed=0, overlay=None, lora_rank=None,
                                                lora_scaling=2.0))  # fmt: skip
        finally:
            ib_protocol.items, ib_driver.make_reply, mtr_driver.load_model = saved
        assert seen == [0.0, 2 / 3], f"interaction bench: progress while running {seen}"  # item 1 done before
        assert _job(InteractionBenchInference, job_dir).completed_fraction() == 1.0
    finally:
        os.chdir(cwd)
print("check_inference_progress: text probe + interaction bench driver run on the CPU: 0 -> 1 (resume counts)")

# 8d. wiring that needs a GPU: the drivers write the marker; the Jobs' loops write it (AST, not text)
for rel, min_calls in (
    ("common/rl/forced_choice.py", 2),
    ("common/training/text_mode_probe.py", 2),
    ("data/corpora/ctc_user_words.py", 2),
    ("internal_models/personaplex/censor_words.py", 1),
    ("evaluations/interaction_bench/driver.py", 2),
    ("evaluations/mtr/asr_runner.py", 2),
    ("evaluations/mtr/dq_asr_runner.py", 2),
):
    text = (FULL_DUPLEX / rel).read_text()
    if MUT == "r2_silent":
        text = text.replace("write_progress(", "write_prog(")
    calls = [c for c in ast.walk(ast.parse(text)) if isinstance(c, ast.Call)]
    n = sum(getattr(c.func, "id", "") == "write_progress" for c in calls)
    assert n >= min_calls, f"{rel}: {n} write_progress calls, want >= {min_calls}"
censor_main = ast.parse((FULL_DUPLEX / "internal_models/personaplex/censor_words.py").read_text())
assert any(isinstance(c, ast.Call) and getattr(c.func, "id", "") == "progress" for c in ast.walk(censor_main)) or \
    MUT == "r2_silent", "censor_words.main never reports progress"
for fn in (AudexSpeechQA.run, AudexSpeechS2S.run, AudexSelfDistillGen.run, SelfPlayTranscribe.run,
           VoiceBenchPackedScore.run):
    assert _calls(fn, "write_progress"), f"{fn.__qualname__} never writes the marker"
assert "progress_path=" in _code(SystemPromptPool.run), "pool: no marker"
assert _calls(SystemPromptPool.run, "write_progress"), "SystemPromptPool.run does not clear the earlier marker"
print("check_inference_progress: drivers and Job loops write the marker (forced choice, text probe, ctc questions, "
      "censor, interaction bench, mtr asr, audex x3, selfplay asr, packed score, prompt pool)")

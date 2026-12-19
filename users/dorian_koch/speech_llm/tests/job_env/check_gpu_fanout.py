"""Guard: a job scales to however many GPUs the cluster hands it, without changing what it produces.

Since 2026-09-08/09: the next cluster's smallest GPU node is 4 cards. Nothing in
a recipe says "4"; ``settings.MIN_GPUS_PER_JOB`` raises the request and the job reads what it got
(``common.visible_gpus``) and fans out. Three things have to hold for that to be safe, and each is
asserted here against the REAL helpers and the REAL source:

  * **The fan-out itself** -- ``run_worker_script_per_gpu`` runs one pinned worker per visible GPU,
    in its own ``gpu<k>/`` cwd, with the argv ``args_for_shard(k, n)`` names; a failing worker
    fails the job AND stops the others (a partial output must never be merged); one visible GPU is
    byte-for-byte the old single call.
  * **The arithmetic that keeps outputs identical** -- the contiguous cut equals
    ``datasets.Dataset.shard(contiguous=True)`` (global row numbering, ids, seeds unchanged); the
    nested stride partitions a Sisyphus shard exactly; the jsonl merge restores clip order and
    refuses overlaps; the progress sum reads every worker.
  * **The wiring** -- every converted job calls the helper, every converted worker takes the flag,
    vLLM asks for tensor-parallel, settings raises to the minimum, and training caps its ranks at
    the DECLARED count (an inference job given more GPUs is free speed; a training run given more
    would silently quadruple its effective batch); co-located trainings get distinct free rendezvous ports
    (``check_master_port``).

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/job_env/check_gpu_fanout.py
"""

import os
import re
import sys
import tempfile
import textwrap
import time
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

from i6_experiments.users.dorian_koch.speech_llm import common  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.common import (  # noqa: E402
    contiguous_slice,
    job_progress_fraction,
    merge_hf_parts,
    merge_jsonl_parts,
    nested_shard,
    run_worker_script_per_gpu,
    visible_gpus,
)

K = SETUP / "recipe/i6_experiments/users/dorian_koch/speech_llm"

WORKER = textwrap.dedent(
    """
    import json, os, sys, time
    # record what this worker saw, where the job can read it
    with open("seen.json", "w") as f:
        json.dump({"argv": sys.argv[1:], "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "cwd": os.getcwd()}, f)
    if "--fail" in sys.argv:
        sys.exit(3)
    if "--slow" in sys.argv:
        time.sleep(60)
    """
)


def _with_env(**kv):
    saved = {k: os.environ.get(k) for k in kv}
    for k, v in kv.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return saved


def _restore(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def check_visible_gpus():
    s = _with_env(CUDA_VISIBLE_DEVICES="2,5,7")
    try:
        assert visible_gpus() == ["2", "5", "7"]
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        assert visible_gpus() == [], "an explicitly empty CUDA_VISIBLE_DEVICES means no GPU"
    finally:
        _restore(s)
    print("PASS  visible_gpus reads the cgroup's CUDA_VISIBLE_DEVICES, empty means none")


def check_fan_out_runs_one_pinned_worker_per_gpu(tmp):
    script = Path(tmp, "worker.py")
    script.write_text(WORKER)
    cwd = Path(tmp, "job")
    cwd.mkdir()
    here = os.getcwd()
    s = _with_env(CUDA_VISIBLE_DEVICES="0,1,2,3")
    try:
        os.chdir(cwd)
        n = run_worker_script_per_gpu(
            sys.executable, script, lambda k, n: ["--part", k, "--of", n], log_label="t", with_hf_home=False
        )
        assert n == 4, n
        import json

        for k in range(4):
            seen = json.loads(Path(cwd / f"gpu{k}" / "seen.json").read_text())
            assert seen["gpu"] == str(k), seen
            assert seen["argv"] == ["--part", str(k), "--of", "4"], seen
            assert Path(seen["cwd"]).resolve() == (cwd / f"gpu{k}").resolve(), seen
            assert (cwd / f"gpu{k}" / "worker.log").is_file()
    finally:
        os.chdir(here)
        _restore(s)
    print("PASS  4 visible GPUs -> 4 workers, each pinned to its card, own cwd, own argv")


def check_single_gpu_path_is_the_old_call(tmp):
    script = Path(tmp, "worker1.py")
    script.write_text(WORKER)
    cwd = Path(tmp, "job1")
    cwd.mkdir()
    here = os.getcwd()
    calls = []
    orig = common.run_worker_script
    common.run_worker_script = lambda *a, **kw: calls.append((a, kw)) or orig(*a, **kw)
    s = _with_env(CUDA_VISIBLE_DEVICES="0")
    try:
        os.chdir(cwd)
        n = run_worker_script_per_gpu(
            sys.executable, script, lambda k, n: ["--k", k], log_label="t", with_hf_home=False
        )
        assert n == 1 and len(calls) == 1, (n, calls)
        assert calls[0][0][2] == ["--k", 0], calls[0]
        assert (cwd / "seen.json").is_file() and not (cwd / "gpu0").exists(), "one GPU must not create gpu0/"
    finally:
        common.run_worker_script = orig
        os.chdir(here)
        _restore(s)
    print("PASS  one visible GPU is exactly the old run_worker_script call, in the job cwd")


def check_failure_stops_the_others(tmp):
    script = Path(tmp, "worker_fail.py")
    script.write_text(WORKER)
    cwd = Path(tmp, "jobf")
    cwd.mkdir()
    here = os.getcwd()
    s = _with_env(CUDA_VISIBLE_DEVICES="0,1,2")
    t0 = time.monotonic()
    try:
        os.chdir(cwd)
        try:
            run_worker_script_per_gpu(
                sys.executable,
                script,
                lambda k, n: ["--fail"] if k == 1 else ["--slow"],
                log_label="t",
                with_hf_home=False,
            )
        except RuntimeError as e:
            assert "worker 1/3" in str(e) and "exited with 3" in str(e), e
        else:
            raise SystemExit("FAIL: a failing worker did not fail the job")
    finally:
        os.chdir(here)
        _restore(s)
    elapsed = time.monotonic() - t0
    assert elapsed < 40, f"the slow workers were not terminated after the failure ({elapsed:.0f}s)"
    print("PASS  a failing worker fails the job and the other workers are stopped, not awaited")


def check_offline_driver_fanout_fails_fast(tmp):
    """SpeechInference's per-GPU offline drivers go through the same runner: worker 0 failing stops worker 1."""
    script = Path(tmp, "worker_fail2.py")
    script.write_text(WORKER)
    cwd = Path(tmp, "jobd")
    cwd.mkdir()
    here = os.getcwd()
    env = dict(os.environ)
    workers = [
        ([sys.executable, str(script), "--fail"], {**env, "CUDA_VISIBLE_DEVICES": "0"}),
        ([sys.executable, str(script), "--slow"], {**env, "CUDA_VISIBLE_DEVICES": "1"}),
    ]
    t0 = time.monotonic()
    try:
        os.chdir(cwd)
        try:
            common.run_cmds_per_gpu(workers, log_label="driver", worker_cwd=False, poll_s=0.5)
        except RuntimeError as e:
            assert "worker 0/2" in str(e), e
        else:
            raise SystemExit("FAIL: a failing offline driver did not fail the job")
        assert (cwd / "gpu1" / "worker.log").exists(), "per-worker logs are missing"
    finally:
        os.chdir(here)
    elapsed = time.monotonic() - t0
    assert elapsed < 10, f"the second driver was awaited after the first failed ({elapsed:.0f}s)"
    src = (K / "speech_inference.py").read_text()
    assert src.count("run_cmds_per_gpu(workers") == 2 and "ThreadPoolExecutor" not in src, (
        "SpeechInference's two fan-outs (knowledge clips, FDB) must use run_cmds_per_gpu"
    )
    print("PASS  the offline-driver fan-out stops the other drivers on the first failure")


STUBBORN = textwrap.dedent(
    """
    import os, signal, subprocess, sys, time
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a worker that ignores SIGTERM (e.g. stuck in a CUDA call)
    if "--fail" in sys.argv:
        time.sleep(5)  # the other worker has started its child by now
        sys.exit(3)
    child = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, \
signal.SIG_IGN); time.sleep(120)"])
    with open(sys.argv[sys.argv.index("--pidfile") + 1], "w") as f:
        f.write(str(child.pid))
    time.sleep(120)
    """
)


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"  # a zombie is dead
    except OSError:
        return False


def check_stubborn_worker_and_its_children_are_killed(tmp):
    """A worker that ignores SIGTERM must not hang the poll loop, and the processes it started must die with it
    (code review 2026-12-03: plain ``terminate()`` on the worker only; the pre-fix runner waits the full 120 s here
    and leaves the child running). The same on an exception in the loop (KeyboardInterrupt on the test node)."""
    script = Path(tmp, "worker_stubborn.py")
    script.write_text(STUBBORN)
    cwd = Path(tmp, "jobs")
    cwd.mkdir()
    here = os.getcwd()
    env = dict(os.environ)
    pidfile = Path(tmp, "child.pid")
    workers = [
        ([sys.executable, str(script), "--fail"], {**env, "CUDA_VISIBLE_DEVICES": "0"}),
        ([sys.executable, str(script), "--pidfile", str(pidfile)], {**env, "CUDA_VISIBLE_DEVICES": "1"}),
    ]
    t0 = time.monotonic()
    try:
        os.chdir(cwd)
        try:
            common.run_cmds_per_gpu(workers, log_label="stubborn", worker_cwd=False, poll_s=0.5)
        except RuntimeError as e:
            assert "worker 0/2" in str(e), e
        else:
            raise SystemExit("FAIL: a failing worker did not fail the job")
        elapsed = time.monotonic() - t0
        assert elapsed < 30, f"a worker ignoring SIGTERM hung the fan-out for {elapsed:.0f}s"
        child = int(pidfile.read_text())
        deadline = time.monotonic() + 5
        while _alive(child) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not _alive(child), f"the stopped worker's child {child} is still running"

        # an exception inside the poll loop stops every worker's process group
        pidfile.unlink()
        workers[0] = ([sys.executable, str(script), "--pidfile", str(Path(tmp, "child0.pid"))], workers[0][1])
        real_sleep, calls = common.time.sleep, []

        def interrupt(s):
            calls.append(s)
            if len(calls) == 12:  # once, 6 s in: both workers have written their child pid by now
                raise KeyboardInterrupt
            real_sleep(s)  # time.sleep is the module's: the stop's own waits must keep working

        common.time.sleep = interrupt
        try:
            common.run_cmds_per_gpu(workers, log_label="interrupted", worker_cwd=False, poll_s=0.5)
        except KeyboardInterrupt:
            pass
        else:
            raise SystemExit("FAIL: the KeyboardInterrupt did not propagate")
        finally:
            common.time.sleep = real_sleep
        kids = [int(Path(tmp, p).read_text()) for p in ("child0.pid", "child.pid")]
        deadline = time.monotonic() + 5
        while any(map(_alive, kids)) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not any(map(_alive, kids)), f"workers' children survived an interrupted fan-out: {kids}"
    finally:
        os.chdir(here)
    print("PASS  a worker ignoring SIGTERM is SIGKILLed with its children; an interrupt stops every worker group")


POLITE = textwrap.dedent(
    """
    import os, signal, subprocess, sys, time
    if "--fail" in sys.argv:
        time.sleep(5)
        sys.exit(3)
    # this worker dies of SIGTERM, its child ignores it
    child = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, \
signal.SIG_IGN); time.sleep(120)"])
    with open(sys.argv[sys.argv.index("--pidfile") + 1], "w") as f:
        f.write(str(child.pid))
    time.sleep(120)
    """
)


def _wait_dead(pids, s=5.0):
    deadline = time.monotonic() + s
    while any(map(_alive, pids)) and time.monotonic() < deadline:
        time.sleep(0.2)
    return not any(map(_alive, pids))


def check_fanout_cleanup_edges(tmp):
    """Codex review round 1 (2026-12-03): (a) a worker that exits on SIGTERM leaves no child that ignores it; (b) a
    worker that fails to LAUNCH stops the ones already started; (c) SIGTERM to the fan-out parent (shell ``timeout``,
    scancel) stops the workers, which lead their own sessions, and the parent still dies of the signal."""
    import json
    import signal
    import subprocess

    script = Path(tmp, "worker_polite.py")
    script.write_text(POLITE)
    env = dict(os.environ)
    here = os.getcwd()
    cwd = Path(tmp, "jobe")
    cwd.mkdir()
    try:
        os.chdir(cwd)
        pid_a = Path(tmp, "a.pid")
        workers = [
            ([sys.executable, str(script), "--fail"], env),
            ([sys.executable, str(script), "--pidfile", str(pid_a)], env),
        ]
        try:
            common.run_cmds_per_gpu(workers, log_label="polite", worker_cwd=False, poll_s=0.5)
        except RuntimeError:
            pass
        else:
            raise SystemExit("FAIL: a failing worker did not fail the job")
        child = int(pid_a.read_text())
        assert _wait_dead([child]), f"(a) the child {child} of a worker that exited on SIGTERM survived"

        pid_b = Path(tmp, "b.pid")
        workers = [([sys.executable, str(script), "--pidfile", str(pid_b)], env), (["/nonexistent/python"], env)]
        try:
            common.run_cmds_per_gpu(workers, log_label="launch", worker_cwd=False, poll_s=0.5)
        except FileNotFoundError:
            pass
        else:
            raise SystemExit("FAIL: a worker that cannot launch did not fail the fan-out")
        time.sleep(3)  # a surviving worker 0 would have written its child's pid by now
        assert not pid_b.exists() or _wait_dead([int(pid_b.read_text())]), "(b) worker 0 survived a launch failure"
    finally:
        os.chdir(here)

    pid_c = [Path(tmp, f"c{k}.pid") for k in range(2)]
    parent = Path(tmp, "parent.py")
    parent.write_text(
        "import os, sys\n"
        f"sys.path[:0] = [{str(SETUP / 'recipe')!r}, {str(SETUP / 'recipe' / 'sisyphus')!r}]\n"
        "from i6_experiments.users.dorian_koch.speech_llm import common\n"
        f"w = [([sys.executable, {str(script)!r}, '--pidfile', p], dict(os.environ)) for p in "
        f"{json.dumps([str(p) for p in pid_c])}]\n"
        "common.run_cmds_per_gpu(w, log_label='term', worker_cwd=False, poll_s=0.5)\n"
    )
    p = subprocess.Popen([sys.executable, str(parent)], cwd=tmp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 30
    while not all(q.exists() for q in pid_c) and time.monotonic() < deadline:
        time.sleep(0.2)
    kids = [int(q.read_text()) for q in pid_c]
    p.send_signal(signal.SIGTERM)
    rc = p.wait(timeout=40)
    assert rc == -signal.SIGTERM, f"(c) the parent did not die of the SIGTERM (rc {rc})"
    assert _wait_dead(kids), f"(c) workers' children survived a SIGTERM to the fan-out parent: {kids}"
    print("PASS  fan-out cleanup: SIGTERM-exiting worker's child, a launch failure, SIGTERM to the parent")


def check_retrieval_needs_two_gpus():
    """``run_with_optional_retrieval``: vLLM on the first visible GPU, the driver on the last; with one visible GPU it
    raises before any server starts (code review 2026-12-03: both shared GPU 0, vLLM at 0.9 of its memory)."""
    import contextlib
    import types

    from i6_experiments.users.dorian_koch.speech_llm.lib import inference_harness

    seen = []

    @contextlib.contextmanager
    def fake_server(model, max_model_len=None):
        seen.append(("server", os.environ.get("CUDA_VISIBLE_DEVICES")))
        yield "http://fake/v1"

    real = common.vllm_server
    common.vllm_server = fake_server  # run_with_optional_retrieval imports it from common at call time
    job = types.SimpleNamespace(retrieval_llm="some/llm")
    s = _with_env(CUDA_VISIBLE_DEVICES="3,5")
    try:
        inference_harness.run_with_optional_retrieval(
            job, lambda a, e: seen.append(("drive", e["CUDA_VISIBLE_DEVICES"]))
        )
        assert seen == [("server", "3"), ("drive", "5")], seen
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "3,5", "the job's CUDA_VISIBLE_DEVICES was not restored"
        seen.clear()
        os.environ["CUDA_VISIBLE_DEVICES"] = "3"
        try:
            inference_harness.run_with_optional_retrieval(job, lambda a, e: seen.append(("drive", e)))
        except RuntimeError as e:
            assert ">= 2 visible GPUs" in str(e), e
        else:
            raise SystemExit(f"FAIL: retrieval on one visible GPU ran: {seen}")
        assert seen == [], f"a server or driver started before the 1-GPU refusal: {seen}"
        no_retr = []
        inference_harness.run_with_optional_retrieval(types.SimpleNamespace(), lambda a, e: no_retr.append((a, e)))
        assert no_retr == [((), None)], no_retr
    finally:
        common.vllm_server = real
        _restore(s)
    print("PASS  retrieval: vLLM on the first GPU, driver on the last; one visible GPU raises before any start")


def check_contiguous_slice_matches_datasets():
    from datasets import Dataset

    for total in (1, 4, 7, 100, 1001):
        ds = Dataset.from_dict({"i": list(range(total))})
        for n in (1, 2, 3, 4):
            if n > total:
                continue
            covered = []
            for k in range(n):
                a, b = contiguous_slice(total, k, n)
                ref = ds.shard(num_shards=n, index=k, contiguous=True)["i"]
                assert list(range(a, b)) == ref, (total, n, k, (a, b), ref[:3])
                covered += list(range(a, b))
            assert covered == list(range(total)), (total, n)
    print("PASS  contiguous_slice == datasets.shard(contiguous=True): row numbering survives the split")


def check_nested_shard_partitions_the_outer_shard():
    total = 97
    for S in (1, 3, 5):
        for s in range(S):
            outer = list(range(total))[s::S]
            for n in (1, 2, 4):
                parts = []
                for k in range(n):
                    sh, num = nested_shard(s if S > 1 else None, S if S > 1 else None, k, n)
                    parts.append(list(range(total))[sh::num])
                flat = sorted(x for p in parts for x in p)
                assert flat == sorted(outer), (S, s, n, flat[:5], outer[:5])
                assert sum(len(p) for p in parts) == len(outer)
    print("PASS  nested_shard(k, n) partitions exactly the job's own Sisyphus shard, driver unchanged")


def check_jsonl_merge_restores_clip_order(tmp):
    import json

    parts = []
    for k in range(3):
        p = Path(tmp, f"out.jsonl.part{k}")
        idx = [i for i in range(20) if i % 3 == k and i != 7]  # clip 7 missing: a silent reply dropped
        p.write_text("".join(json.dumps({"index": i, "v": i * i}) + "\n" for i in idx))
        Path(str(p) + ".idx").write_text("".join(f"{i}\n" for i in idx))
        parts.append(p)
    out = Path(tmp, "out.jsonl")
    n = merge_jsonl_parts(out, parts)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert n == 19 and [r["index"] for r in rows] == [i for i in range(20) if i != 7], rows
    Path(tmp, "dup.part0").write_text(json.dumps({"index": 1}) + "\n")
    Path(tmp, "dup.part0.idx").write_text("1\n")
    try:
        merge_jsonl_parts(Path(tmp, "dup.jsonl"), [parts[1], Path(tmp, "dup.part0")])
    except AssertionError as e:
        assert "overlap" in str(e), e
    else:
        raise SystemExit("FAIL: overlapping parts were merged")
    print("PASS  merge_jsonl_parts restores clip order across parts and refuses an overlap")


def check_hf_merge_sums_every_counter(tmp):
    """``merge_hf_parts`` sums ``stats.json`` over the union of the parts' keys: a counter only an earlier part has
    is kept (a part without it counts 0)."""
    import json

    from datasets import Dataset

    parts = []
    for k, st in enumerate([{"rows": 2, "llm_fail": 1}, {"rows": 3, "user_words": 4}, {"rows": 1}]):
        p = Path(tmp, f"hf.part{k}")
        Dataset.from_dict({"id": [f"{k}_{i}" for i in range(st["rows"])]}).save_to_disk(str(p))
        Path(p, "stats.json").write_text(json.dumps(st))
        parts.append(p)
    out = Path(tmp, "hf_merged")
    n = merge_hf_parts(out, parts)
    got = json.loads(Path(out, "stats.json").read_text())
    want = {"rows": 6, "llm_fail": 1, "user_words": 4}
    assert n == 6 and got == want, f"merged stats {got}, expected {want}"
    print("PASS  merge_hf_parts sums stats.json over the union of the parts' counters")


def check_progress_sums_every_worker(tmp):
    import json

    work = Path(tmp, "work")
    for k, (d, t) in enumerate(((10, 100), (30, 100), (0, 100))):
        (work / f"gpu{k}").mkdir(parents=True)
        (work / f"gpu{k}" / "progress.json").write_text(json.dumps({"done": d, "total": t}))

    class _J:
        def _sis_path(self, *_a, **_k):
            return str(work)

    assert abs(job_progress_fraction(_J()) - 40 / 300) < 1e-9
    (work / "progress.json").write_text(json.dumps({"done": 5, "total": 10}))
    assert abs(job_progress_fraction(_J()) - 45 / 310) < 1e-9
    print("PASS  completed_fraction sums the per-GPU progress files (and a lone one still works)")


def check_wiring():
    src = {
        p: (K / p).read_text()
        for p in (
            "tts.py",
            "knowledge_benchmark.py",
            "moshi.py",
            "voicebench.py",
            "speech_inference.py",
            "common.py",
            "finetune.py",
            "lib/inference_harness.py",
        )
    }
    # converted jobs
    assert src["tts.py"].count("run_worker_script_per_gpu(") == 2, "ChatterboxInference + ChatterboxInferenceV2"
    assert src["knowledge_benchmark.py"].count("run_worker_script_per_gpu(") == 2, (
        "ChatterboxSingleSpeakerInference + WhisperTranscription"
    )
    assert src["moshi.py"].count("run_worker_script_per_gpu(") == 2, "MoshiAnnotate + MoshiAnnotateUserWords"
    assert src["voicebench.py"].count("run_worker_script_per_gpu(") == 1, "VoiceBenchResponses"
    assert "def _driver_shards" in src["speech_inference.py"] and "nested_shard(" in src["speech_inference.py"]
    assert 'name=f"offline_manifest.gpu{k}.json"' in src["speech_inference.py"], "FDB manifests per GPU"
    # every merge happens in index/row order, never by finish order
    assert src["tts.py"].count("merge_hf_parts(out_hf") == 2 and "merge_hf_parts(out_hf" in src["moshi.py"]
    assert "merge_clip_datasets(out_dir, parts)" in src["knowledge_benchmark.py"]
    assert (
        src["knowledge_benchmark.py"].count("merge_jsonl_parts(") == 1
        and src["voicebench.py"].count("merge_jsonl_parts(") == 1
    )
    # workers take the flags the jobs send
    for w, flag in (
        ("workers/tts/chatterbox_inference.py", "--sub_shard"),
        ("workers/tts/chatterbox_v2_inference.py", "--sub_shard"),
        ("workers/eval/moshi_annotate_inference.py", "--sub_shard"),
        ("workers/tts/chatterbox_benchmark_inference.py", "--shard"),
        ("workers/eval/whisper_benchmark_inference.py", "--shard"),
        ("workers/eval/voicebench_responses.py", "--shard"),
    ):
        assert f'"{flag}"' in (K / w).read_text(), (w, flag)
    # the index sidecar both writers emit is what the merge reads
    for w in ("workers/eval/whisper_benchmark_inference.py", "workers/eval/voicebench_responses.py"):
        assert '+ ".idx", "w")' in (K / w).read_text(), w
    # vLLM: tensor-parallel over the visible GPUs
    assert '"--tensor-parallel-size", str(n_gpus)' in src["common.py"]
    # the retrieval seam's pin survives the fan-out's pin
    assert "{**pinned_env, **(extra_env or {})}" in src["lib/inference_harness.py"]
    # settings: the cluster minimum, applied to GPU jobs only
    st = (SETUP / "settings.py").read_text()
    assert re.search(r"^\s*MIN_GPUS_PER_JOB = \d+", st, re.M), "settings.MIN_GPUS_PER_JOB"
    assert 'current_rqmt["gpu"] < MIN_GPUS_PER_JOB' in st and 'current_rqmt["gpu"] = MIN_GPUS_PER_JOB' in st
    # training never takes more ranks than it declared (behaviourally: check_training_ranks)
    assert "n_train_gpus = declared" in src["finetune.py"]
    print("PASS  every converted job/worker is wired, vLLM is TP, settings raises, training caps at declared")


def _torchrun_cmd(job, visible: str, finetune=None, slurm_job_id: str | None = None) -> list:
    """Drive the REAL ``finetune.launch_training`` with ``subprocess.run`` captured -> its torchrun command."""
    import subprocess
    import types

    if finetune is None:
        from i6_experiments.users.dorian_koch.speech_llm import finetune

    seen = []

    def fake_run(cmd, *a, **k):
        seen.append(cmd)
        return types.SimpleNamespace(stdout="", returncode=0)

    env = {"CUDA_VISIBLE_DEVICES": visible, "SLURM_JOB_ID": slurm_job_id}
    real, old_env = subprocess.run, {k: os.environ.get(k) for k in env}
    subprocess.run = fake_run
    for k, v in env.items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    try:
        adapter = types.SimpleNamespace(name="probe", pythonpath_package="_no_such_package_", launcher_module="m")
        finetune.launch_training(job, adapter)
    finally:
        subprocess.run = real
        for k, v in old_env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return next(c for c in seen if "torch.distributed.run" in c)


def _torchrun_nproc(job, visible: str, finetune=None) -> int:
    """``--nproc-per-node`` of :func:`_torchrun_cmd`."""
    cmd = _torchrun_cmd(job, visible, finetune)
    return int(cmd[cmd.index("--nproc-per-node") + 1])


def _probe_job(hparams: dict, compute: dict):
    """The attributes ``launch_training`` reads from a training job."""
    import types

    return types.SimpleNamespace(
        hparams=hparams,
        compute=compute,
        rqmt={"gpu": 4},
        knowledge_probe_data=None,
        venv_python_path=types.SimpleNamespace(get=lambda: "python"),
        out_config=types.SimpleNamespace(get=lambda: "c.yaml"),
    )


def check_master_port():
    """Co-located trainings get distinct, bindable rendezvous ports: two jobs whose ids gave the same
    ``20000 + md5(SLURM_JOB_ID) % 4000`` (100042 and 100113: 22960, EADDRINUSE), driven through the REAL
    ``launch_training``, the first's port held as its torchrun would hold it; a third job whose start port is the
    first's (id 101042) steps past it. Can fail: the md5 port gives the second job the held port."""
    import hashlib
    import socket
    import types

    def port_of(job_id: str, finetune=None) -> int:
        cmd = _torchrun_cmd(_probe_job({}, {}), "0", finetune, slurm_job_id=job_id)
        return int(next(a for a in cmd if a.startswith("--rdzv_endpoint=")).rsplit(":", 1)[1])

    def bindable(port: int) -> bool:
        with socket.socket() as s:
            try:
                s.bind(("localhost", port))
            except OSError:
                return False
        return True

    def md5_port(job_id: str) -> int:
        return 20000 + int(hashlib.md5(job_id.encode()).hexdigest()[:4], 16) % 4000

    assert md5_port("100042") == md5_port("100113") == 22960, "the colliding ids of the old port"
    with socket.socket() as first:
        p1 = port_of("100042")
        first.bind(("localhost", p1))  # the first job's torchrun holds its port
        p2, p3 = port_of("100113"), port_of("101042")
        assert len({p1, p2, p3}) == 3 and bindable(p2) and bindable(p3), (p1, p2, p3)
    fixed = (p1, p2, p3)
    # CAN FAIL: the old port (md5 of SLURM_JOB_ID), via a launch_training re-defined over it
    from i6_experiments.users.dorian_koch.speech_llm import finetune

    import inspect

    ns = dict(vars(finetune))
    ns["pick_free_port"] = lambda _base: md5_port(os.environ["SLURM_JOB_ID"])
    exec(compile(inspect.getsource(finetune.launch_training), finetune.__file__, "exec"), ns)
    mut = types.SimpleNamespace(launch_training=ns["launch_training"])
    with socket.socket() as first:
        p1 = port_of("100042", mut)
        first.bind(("localhost", p1))
        p2 = port_of("100113", mut)
        assert p2 == p1 and not bindable(p2), f"the md5 port gave {p1} / {p2}: this check cannot see the collision"
    print(f"PASS  rendezvous ports of co-located jobs distinct and free {fixed}; the md5 port collided ({p1} twice)")


def check_training_ranks():
    """``launch_training`` trains on the DECLARED GPU count -- read from the hash-excluded ``compute`` channel
    (every run since RULE_RQMT_NOT_HASHED, 2026-09-17) or, for older runs, from ``hparams`` -- capped by what
    is visible. Found 2026-09-23 (p5, before it ran): only ``hparams`` was read, so a ``compute={"gpu": 4}`` run
    would have trained ONE rank on a 4-GPU allocation, a quarter of its batch. Can fail: the old expression."""
    import types

    job = _probe_job

    cases = [
        ({}, {"gpu": 4}, "0,1,2,3", 4),  # a new run: the count travels in compute
        ({"gpu": 4}, {}, "0,1,2,3", 4),  # a pre-2026-09-17 run: in hparams
        ({}, {}, "0,1,2,3", 1),  # declares nothing -> 1 rank, the surplus idles
        ({}, {"gpu": 4}, "0,1", 2),  # capped by what is visible
    ]
    for hp, comp, vis, want in cases:
        got = _torchrun_nproc(job(hp, comp), vis)
        assert got == want, f"hparams={hp} compute={comp} visible={vis}: {got} ranks, expected {want}"
    # CAN FAIL: the real finetune.py with the pre-fix line reads 1 rank for the compute-channel run

    from i6_experiments.users.dorian_koch.speech_llm import finetune

    import inspect

    # The read lives in ``declared_train_gpus`` since i6 c2c651562 (2026-09-29; it was inline in launch_training).
    assert "declared = declared_train_gpus(job)" in inspect.getsource(finetune.launch_training)
    src = inspect.getsource(finetune.declared_train_gpus)
    fixed = (
        '    return int((getattr(job, "compute", None) or {}).get("gpu", (getattr(job, "hparams", None) or '
        '{}).get("gpu", 1)))\n'
    )
    assert fixed in src, "mutation anchor moved: update check_training_ranks"
    # The real module globals with declared_train_gpus re-defined from the pre-fix read (hparams only); the real
    # launch_training is re-defined in the same namespace, so it calls the mutant.
    ns = dict(vars(finetune))
    exec(compile(src.replace(fixed, '    return int(job.hparams.get("gpu", 1))\n'), finetune.__file__, "exec"), ns)
    exec(compile(inspect.getsource(finetune.launch_training), finetune.__file__, "exec"), ns)
    mut = types.SimpleNamespace(launch_training=ns["launch_training"])
    got = _torchrun_nproc(job({}, {"gpu": 4}), "0,1,2,3", finetune=mut)
    assert got == 1, f"the pre-fix launch_training gave {got} ranks -- this check cannot see the bug"
    print("PASS  training ranks = declared GPUs (compute, else hparams), capped by visible; the pre-fix read gave 1")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check_visible_gpus()
        check_fan_out_runs_one_pinned_worker_per_gpu(tmp)
        check_single_gpu_path_is_the_old_call(tmp)
        check_failure_stops_the_others(tmp)
        check_offline_driver_fanout_fails_fast(tmp)
        check_stubborn_worker_and_its_children_are_killed(tmp)
        check_retrieval_needs_two_gpus()
        check_fanout_cleanup_edges(tmp)
        check_contiguous_slice_matches_datasets()
        check_nested_shard_partitions_the_outer_shard()
        check_jsonl_merge_restores_clip_order(tmp)
        check_hf_merge_sums_every_counter(tmp)
        check_progress_sums_every_worker(tmp)
    check_wiring()
    check_training_ranks()
    check_master_port()
    print("ALL PASS")

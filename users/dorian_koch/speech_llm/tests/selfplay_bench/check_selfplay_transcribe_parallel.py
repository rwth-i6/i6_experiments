"""Guard: parallel ``SelfPlayTranscribe`` pool preserves channel mapping, cancels peers on error/SIGINT, and caps count.

Drives ``SelfPlayTranscribe.run`` with stub decode and ASR worker processes to verify pool invariants:

  1. 4-worker dataset columns (``words_a``, ``words_b``, ``energy_a``, ``energy_b``) match 1-worker output
     under reversed completion latency, with ``OMP_NUM_THREADS=1`` on parallel workers and monotonic progress.
  2. A worker failure immediately terminates a peer blocked in ``stdout.readline()``, closes and reaps every
     child process, writes no partial dataset, and propagates the ``RuntimeError``.
  3. A ``KeyboardInterrupt`` during thread ``join()`` cancels, terminates, and reaps all active worker processes.
  4. A ``subprocess.Popen`` spawn failure propagates its own exception (not a silent thread exit + ``KeyError``).
  5. ``_asr_worker_count`` respects backend, dataset size, CPU affinity, VRAM headroom, and the 4-worker cap.

Setup venv, CPU, seconds:
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/selfplay_bench/check_selfplay_transcribe_parallel.py
"""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
os.environ.setdefault("CUDA_HOME", "/usr")

from _guardlib import patched, source_mutant  # noqa: E402
from datasets import Dataset, load_from_disk  # noqa: E402
from sisyphus import tk  # noqa: E402

import i6_experiments.users.dorian_koch.speech_llm.persona_selfplay as ps  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument(
    "--mutant",
    choices=["swap_sides", "no_peer_terminate", "no_interrupt_cleanup", "popen_outside_try"],
)
MUTANT = ap.parse_args().mutant

N = 12

MUTATED = contextlib.ExitStack()
if MUTANT == "swap_sides":
    MUTATED.enter_context(
        source_mutant(
            ps,
            "_run_asr_pool",
            "words[(i, side)] = row_words",
            "words[(i, \"b\" if side == \"a\" else \"a\")] = row_words",
        )
    )
elif MUTANT == "no_peer_terminate":
    MUTATED.enter_context(source_mutant(ps, "_run_asr_pool", "terminate_processes(active_procs, lock)", "pass"))
elif MUTANT == "no_interrupt_cleanup":
    MUTATED.enter_context(source_mutant(ps, "_join_pool_threads", "terminate_processes(active_procs, lock)", "pass"))
elif MUTANT == "popen_outside_try":
    _popen = "proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=asr_env)"
    MUTATED.enter_context(
        source_mutant(
            ps,
            "_run_asr_pool",
            f"        proc = None\n        try:\n            {_popen}",
            f"        {_popen}\n        try:",
        )
    )


def make_dataset(path: str) -> None:
    Dataset.from_list(
        [
            {
                "id": f"conv{i}",
                "n_codebooks": 8,
                "n_frames": 10,
                "frame_rate": 12.5,
                "codes_a": [1] * 80,
                "codes_b": [2] * 80,
                "text_a": f"ta{i}",
                "text_b": f"tb{i}",
            }
            for i in range(N)
        ]
    ).save_to_disk(path)


def fake_decode(cmd, **_kw):
    out_dir = cmd[cmd.index("--out_dir") + 1]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "energy.jsonl"), "w") as f:
        for i in range(N):
            for side in ("a", "b"):
                open(os.path.join(out_dir, f"{i}_{side}.wav"), "wb").close()
                f.write(json.dumps({"i": i, "side": side, "active_frac": 0.5, "rms_dbfs": -20.0}) + "\n")
    return subprocess.CompletedProcess(cmd, 0)


def run_case(
    tmp: str, tag: str, n_workers: int, *, fail_on=None, stall_on=None, spawn_fail=False, interrupt_join=False
):
    sp_dir = os.path.join(tmp, f"sp_{tag}")
    out_dir = os.path.join(tmp, f"out_{tag}")
    work_dir = os.path.join(tmp, f"work_{tag}")
    os.makedirs(work_dir)
    make_dataset(sp_dir)

    spawned = []
    progress = []
    spawn_lock = threading.Lock()
    all_stalled = threading.Event()
    stalled_count = 0

    class FakeProc:
        def __init__(self, cmd, *, env=None, **_kw):
            if spawn_fail:
                raise FileNotFoundError("missing asr python")
            self.cmd = cmd
            self.env = dict(env or {})
            self.closed = False
            self.waited = False
            self.terminated = False
            self._killed = threading.Event()
            self._item = None
            self.stdin = self
            self.stdout = self
            with spawn_lock:
                spawned.append(self)

        def write(self, line):
            req = json.loads(line)
            i_s, side = os.path.basename(req["wav"])[:-4].split("_")
            self._item = (int(i_s), side, req["out"])

        def flush(self):
            pass

        def readline(self):
            nonlocal stalled_count
            i, side, out_path = self._item
            if stall_on == "all" or stall_on == (i, side):
                with spawn_lock:
                    stalled_count += 1
                    if stalled_count >= n_workers:
                        all_stalled.set()
                self._killed.wait(timeout=3.0)
                return ""
            time.sleep(0.002 * ((N - i) % 4))
            if fail_on == (i, side):
                return json.dumps({"ok": False, "error": "boom"}) + "\n"
            with open(out_path, "w") as f:
                json.dump({"words": [{"text": f"r{i}_{side}", "start": 0.1 * i, "end": 0.1 * i + 0.05}]}, f)
            return json.dumps({"ok": True}) + "\n"

        def close(self):
            self.closed = True

        def terminate(self):
            self.terminated = True
            self._killed.set()

        def wait(self):
            self.waited = True
            return 0

    orig_thread = ps.threading.Thread

    class _InterruptThread(orig_thread):
        _raised = False

        def join(self, timeout=None):
            tgt = getattr(self, "_target", None)
            if interrupt_join and getattr(tgt, "__module__", "") == ps.__name__ and not _InterruptThread._raised:
                _InterruptThread._raised = True
                all_stalled.wait(timeout=1.0)
                raise KeyboardInterrupt("simulated SIGINT")
            return super().join(timeout=timeout)

    cwd = os.getcwd()
    os.chdir(work_dir)
    exc = None
    ds_out = None
    t0 = time.perf_counter()
    try:
        with (
            patched(ps, "subprocess", types.SimpleNamespace(run=fake_decode, Popen=FakeProc, PIPE=None)),
            patched(ps, "write_progress", lambda done, total: progress.append((done, total))),
            patched(ps, "_asr_worker_count", lambda _n, _b: n_workers),
            patched(ps.threading, "Thread", _InterruptThread if interrupt_join else orig_thread),
        ):
            job = ps.SelfPlayTranscribe(
                selfplay_data=tk.Path(sp_dir),
                venv_python_path=tk.Path("python"),
                asr_venv_python=tk.Path("python"),
            )
            job.out_dir = tk.Path(out_dir)
            try:
                job.run()
                ds_out = load_from_disk(out_dir)
            except BaseException as e:
                exc = e
    finally:
        elapsed = time.perf_counter() - t0
        os.chdir(cwd)
    return ds_out, exc, spawned, progress, out_dir, elapsed


with tempfile.TemporaryDirectory(prefix="check_sp_par_") as tmp:
    # 1. 1w vs 4w channel mapping under out-of-order completion
    ds1, exc1, procs1, prog1, _, _ = run_case(tmp, "w1", 1)
    ds4, exc4, procs4, prog4, _, _ = run_case(tmp, "w4", 4)
    assert exc1 is None and exc4 is None, (exc1, exc4)
    assert len(procs1) == 1 and len(procs4) == 4
    assert all(p.closed and p.waited and not p.terminated for p in procs1 + procs4)
    assert all(p.env.get("OMP_NUM_THREADS") == "1" for p in procs4)
    assert [d for d, _ in prog1] == list(range(N + 1))
    assert [d for d, _ in prog4] == list(range(N + 1))
    for col in ("words_a", "words_b", "energy_a", "energy_b"):
        assert ds1[col] == ds4[col], f"column {col} differs between 1-worker and 4-worker output"
    assert json.loads(ds4["words_a"][0])[0]["text"] == "r0_a"
    assert json.loads(ds4["words_b"][0])[0]["text"] == "r0_b"

    # 2. Peer cancellation on worker error: stalled peer is terminated promptly; no partial output
    _, exc_err, procs_err, _, out_err, elapsed_err = run_case(
        tmp, "err", 2, stall_on=(0, "a"), fail_on=(0, "b")
    )
    assert isinstance(exc_err, RuntimeError) and "row 0 side b" in str(exc_err), exc_err
    assert elapsed_err < 1.0, f"stalled peer was not terminated promptly ({elapsed_err:.2f}s)"
    assert len(procs_err) == 2
    assert all(p.closed and p.waited and p.terminated for p in procs_err), "workers not closed/terminated/waited"
    assert not os.path.exists(out_err), "partial output dataset must not be written on error"

    # 3. Main-thread KeyboardInterrupt during join() cancels, terminates, and reaps all workers promptly
    _, exc_int, procs_int, _, out_int, elapsed_int = run_case(
        tmp, "int", 2, stall_on="all", interrupt_join=True
    )
    assert isinstance(exc_int, KeyboardInterrupt), f"expected KeyboardInterrupt, got {type(exc_int)}: {exc_int}"
    assert elapsed_int < 1.0, f"KeyboardInterrupt did not terminate stalled workers promptly ({elapsed_int:.2f}s)"
    assert len(procs_int) == 2
    assert all(p.closed and p.waited and p.terminated for p in procs_int), "SIGINT left workers unterminated/unreaped"
    assert not os.path.exists(out_int)

    # 4. Spawn failure propagates FileNotFoundError (not silent thread death -> KeyError)
    _, exc_spawn, _, _, out_spawn, _ = run_case(tmp, "spawn", 4, spawn_fail=True)
    assert isinstance(exc_spawn, FileNotFoundError), f"expected FileNotFoundError, got {type(exc_spawn)}: {exc_spawn}"
    assert not os.path.exists(out_spawn)

    # 5. _asr_worker_count policy checks (backend, dataset size, CPU affinity, VRAM headroom, 4-worker cap)
    assert ps._asr_worker_count(3, "faster_whisper") == 1, "tiny datasets stay single-worker"
    assert ps._asr_worker_count(100, "whisper_timestamped") == 1, "non-faster_whisper stays single-worker"
    import torch

    def _probe(cpus: int, vram_gb: float, n_convs: int = 192) -> int:
        fake_props = types.SimpleNamespace(total_memory=int(vram_gb * (1024**3)))
        with (
            patched(os, "sched_getaffinity", lambda _pid: set(range(cpus))),
            patched(torch.cuda, "is_available", lambda: True),
            patched(torch.cuda, "get_device_properties", lambda _idx: fake_props),
        ):
            return ps._asr_worker_count(n_convs, "faster_whisper")

    assert _probe(cpus=48, vram_gb=94.0) == 4, "capped at 4 on H100"
    assert _probe(cpus=4, vram_gb=24.0) == 4, "4 workers on 24 GiB / 4 CPUs"
    assert _probe(cpus=2, vram_gb=48.0) == 2, "capped by CPU affinity"
    assert _probe(cpus=8, vram_gb=12.0) == 2, "capped by 12 GiB VRAM headroom"
    assert _probe(cpus=8, vram_gb=7.0) == 1, "single worker on tight 7 GiB VRAM"

print("check_selfplay_transcribe_parallel: PASS (1w==4w, peer cancel, SIGINT reap, spawn error, count policy)")

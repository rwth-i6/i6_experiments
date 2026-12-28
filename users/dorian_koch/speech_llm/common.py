from sisyphus import Job, Task, tk
import contextlib
import functools
import json
import os
import signal
import subprocess
import threading
import time
import socket
import random
import getpass
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import ClassVar

from .workers.worker_io import write_progress  # the workers' marker writer (no sisyphus import)

#: The HF **hub** cache -- the directory that holds ``models--*`` / ``datasets--*``. This is the
#: value for ``HF_HUB_CACHE``, NOT for ``HF_HOME``.
HF_CACHE_DIR = tk.Path(os.environ["SPEECH_LLM_HF_HOME"] + "/hub", hash_overwrite="HF_CACHE_DIR")

#: The HF **home** root, one level up. ``huggingface_hub`` derives its hub cache as
#: ``$HF_HOME/hub``, so assigning the *hub* path to ``HF_HOME`` makes it append ``/hub`` a second
#: time and quietly opens a SECOND cache at ``common_hf_home/hub/hub`` -- which is exactly what
#: happened: 14 repos / 50 GB were re-downloaded there because ``run_worker_script`` set only
#: ``HF_HOME``. ``finetune.py`` escaped it by also setting ``HF_HUB_CACHE``, which wins. Both are set
#: together everywhere now, so neither variable alone can move the cache. Run()-side, not hashed.
HF_HOME_DIR = tk.Path(os.environ["SPEECH_LLM_HF_HOME"], hash_overwrite="HF_HOME_DIR")


# ---------------------------------------------------------------------------
# Subprocess-server scaffolding (shared by vllm_server + moshi_client.moshi_server)
# ---------------------------------------------------------------------------
#
# Both servers boot a local model server in a subprocess and need the exact same
# lifecycle: pick a free port, Popen in its own process group, tail stdout in a
# thread until a "ready" line appears, poll the port with a timeout, and tear the
# whole process group down on exit. None of this is hashed (pure runtime).


def pick_free_port(base: int) -> int:
    """Pick a free port near ``base``.

    Seeded by ``SLURM_JOB_ID`` (so concurrent array tasks spread out) and then
    bumped past any port already in use.
    """
    if "SLURM_JOB_ID" in os.environ:
        port = base + (int(os.environ["SLURM_JOB_ID"]) % 1000)
    else:
        port = base + random.randint(0, 999)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        for _ in range(50):
            try:
                s.bind(("localhost", port))
                break
            except OSError:
                port += 1
    return port


def terminate_processes(procs: list, lock=None) -> None:
    """``terminate()`` each of ``procs`` without waiting, copying the list under ``lock`` if given. For children in the
    caller's own process group, which ``_terminate_process_group`` must not signal."""
    with lock or contextlib.nullcontext():
        procs = list(procs)
    for proc in procs:
        with contextlib.suppress(OSError):
            proc.terminate()


def _terminate_process_group(proc, log_prefix: str, kind: str = "server") -> None:
    """SIGTERM (then SIGKILL after 10 s) the whole process group of ``proc``, which must lead its own group
    (``start_new_session`` / ``setsid``): else this signals the caller's group too."""
    if not (proc and proc.poll() is None):
        return
    print(f"Stopping {log_prefix} {kind}...")
    try:
        if hasattr(os, "killpg"):
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=10)
        print(f"{log_prefix} {kind} stopped gracefully")
    except (subprocess.TimeoutExpired, ProcessLookupError, OSError):
        print(f"Force killing {log_prefix} {kind}...")
        if hasattr(os, "killpg"):
            with contextlib.suppress(ProcessLookupError, OSError):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:
            proc.kill()
        proc.wait()


def _write_server_status(path: str | os.PathLike | None, payload: dict) -> None:
    """Atomically write a server status JSON (pid, state, port, boot_s / returncode) for non-blocking callers."""
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, p)


def _wait_server_ready(proc, port: int, ready: dict, log_prefix: str, max_wait: int) -> float:
    """Poll until ``proc`` logs a ready substring and accepts TCP connections on ``port`` -> boot seconds."""
    start_time = time.time()
    while time.time() - start_time < max_wait:
        if proc.poll() is not None:
            # the reader thread owns stdout and has printed the server's log above
            raise RuntimeError(f"{log_prefix} server died during startup (exit {proc.returncode}); its log is above")
        try:
            sock = socket.create_connection(("localhost", port), timeout=1)
            sock.close()
            if ready["flag"]:
                print(f"{log_prefix} server is ready and accepting connections", flush=True)
                return time.time() - start_time
            print(f"{log_prefix} server port is open but server not ready yet", flush=True)
        except OSError:  # refused, timed out, reset, address not available: not up yet
            pass
        time.sleep(0.5)
    raise TimeoutError(f"{log_prefix} server not ready after {max_wait} seconds")


def _start_ready_monitor(proc, port: int, ready: dict, log_prefix: str, max_wait: int, status_file, on_ready):
    """Background readiness monitor for ``managed_subprocess_server(..., wait=False)`` -> stop event."""
    stop = threading.Event()

    def _monitor() -> None:
        t0 = time.time()
        while not stop.is_set() and time.time() - t0 < max_wait:
            if proc.poll() is not None:
                _write_server_status(
                    status_file, {"state": "dead", "pid": proc.pid, "port": port, "returncode": proc.returncode}
                )
                return
            if ready["flag"]:
                try:
                    sock = socket.create_connection(("localhost", port), timeout=1)
                    sock.close()
                except OSError:
                    pass
                else:
                    boot_s = time.time() - t0
                    _write_server_status(
                        status_file, {"state": "ready", "pid": proc.pid, "port": port, "boot_s": boot_s}
                    )
                    print(f"{log_prefix} server is ready and accepting connections", flush=True)
                    if on_ready is not None:
                        on_ready(boot_s)
                    return
            stop.wait(0.25)
        if not stop.is_set():
            _write_server_status(status_file, {"state": "dead", "pid": proc.pid, "port": port, "returncode": -1})

    threading.Thread(target=_monitor, name=f"{log_prefix}-ready", daemon=True).start()
    return stop


@contextmanager
def managed_subprocess_server(
    cmd,
    *,
    port: int,
    ready_substrings,
    log_prefix: str,
    cwd: str | None = None,
    env: dict | None = None,
    drop_line: str | None = None,
    max_wait: int = 15 * 60,
    wait: bool = True,
    status_file: str | os.PathLike | None = None,
    on_ready=None,
):
    """Run ``cmd`` as a model server, yield once it is ready, tear it down after.

    Streams the server's stdout (dropping lines containing ``drop_line`` if set),
    marks the server ready when any of ``ready_substrings`` is seen, and waits for
    the port to accept connections. Raises if the process dies during startup or
    is not ready within ``max_wait`` seconds.
    """
    full_env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if env:
        full_env.update(env)
    print(f"Starting {log_prefix} server: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
        start_new_session=hasattr(os, "setsid"),
        cwd=cwd,
        env=full_env,
    )

    ready = {"flag": False}

    def read_server_output():
        if proc.stdout:
            for line in iter(proc.stdout.readline, ""):
                if line and (drop_line is None or drop_line not in line):
                    print(f"[{log_prefix} Server] {line.rstrip()}", flush=True)
                if any(sub in line for sub in ready_substrings):
                    ready["flag"] = True
        print(f"{log_prefix} server output thread exiting")

    threading.Thread(target=read_server_output, daemon=True).start()

    _write_server_status(status_file, {"state": "starting", "pid": proc.pid, "port": port})
    if wait:
        try:
            boot_s = _wait_server_ready(proc, port, ready, log_prefix, max_wait)
        except BaseException:
            _write_server_status(
                status_file, {"state": "dead", "pid": proc.pid, "port": port, "returncode": proc.poll()}
            )
            # a failed start must not leave the server's process group (e.g. vLLM holding its GPU memory) running
            _terminate_process_group(proc, log_prefix)
            raise
        _write_server_status(status_file, {"state": "ready", "pid": proc.pid, "port": port, "boot_s": boot_s})
        if on_ready is not None:
            on_ready(boot_s)
        print(f"{log_prefix} server started successfully", flush=True)
    else:
        stop_monitor = _start_ready_monitor(proc, port, ready, log_prefix, max_wait, status_file, on_ready)

    try:
        yield port
    finally:
        if not wait:
            stop_monitor.set()
        _terminate_process_group(proc, log_prefix)


# Per-model vLLM serving overrides (context length etc.); models not listed use vLLM defaults.
# gemma keeps its exact prior args so existing dialogue-gen jobs are unaffected. GPT-OSS-120B is an
# MoE shipping MXFP4 weights (~63 GB) -> fits one H100; if it OOMs on an 80 GB card, raise the
# dialogue shard's gpu rqmt and add "--tensor-parallel-size 2" here.
#: Smallest per-GPU memory (GB, as settings.GPU_PARTITIONS counts it) that :func:`vllm_server` can
#: serve a model on at its defaults. Put it in a job's rqmt via :func:`vllm_gpu_mem_gb`.
#:
#: gpt-oss-120b fits 80 GB on the vLLM 0.30 image (measured 2026-12-06, one 80 GB H100, these defaults: weights
#: 61.4 GiB, KV 5.7 GiB = 110k tokens; 512/512 judge-like requests at 64 and 192 in flight, no OOM, KV full so
#: requests queue). The 94 GB minimum of 2026-09-22 (3/3 OOM on 80 GB) was measured on an older vLLM.
#: Models not listed fit 80 GB at the max_model_len their callers pass.
VLLM_MIN_GPU_MEM_GB: dict[str, int] = {
    "openai/gpt-oss-120b": 80,
    "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16": 80,
}


def vllm_gpu_mem_gb(hf_model: str, default: int = 0) -> int:
    """The ``gpu_mem_gb`` rqmt for a job that serves ``hf_model`` with :func:`vllm_server`."""
    return max(int(default), VLLM_MIN_GPU_MEM_GB.get(hf_model, 0))


#: the share of rows whose LLM call failed (3 tries each) above which a ``VllmRowJob`` raises (the finished sets: at
#: most 4 of 6,000 rows, 0.07%)
LLM_FAIL_GATE = 0.01


class VllmRowJob(Job):
    """Base of the jobs that make one vLLM call per row of ``in_hf``: ``out_hf``, ``stats.json``, ``examples.jsonl``.
    A subclass sets ``time_h`` (its SLURM hours) and writes ``run``. ``max_llm_fail_share``: failed calls are counted
    apart from the LLM's own drops (``stats.json`` ``llm_fail``) and more than this share of the rows raises after
    the outputs are written (:meth:`llm_fail_gate`); None: failed calls are counted as drop reasons and never raise
    (the jobs built before 2026-12-07, ``legacy_pins``)."""

    time_h = 6
    __sis_hash_exclude__: ClassVar[dict] = {"max_llm_fail_share": None}

    def __init__(self, *, in_hf: tk.Path, llm_name: str = "google/gemma-4-31B-it", prompt_version: int = 1,
                 max_llm_fail_share: float | None = LLM_FAIL_GATE):  # fmt: skip
        self.in_hf = in_hf
        self.llm_name = llm_name
        self.prompt_version = prompt_version
        self.max_llm_fail_share = max_llm_fail_share
        self.out_hf = self.output_path("out_hf", directory=True)
        self.out_stats = self.output_path("stats.json")
        self.out_examples = self.output_path("examples.jsonl")
        self.rqmt = {"gpu": 1, "cpu": 8, "mem": 32, "time": self.time_h, "gpu_mem_gb": vllm_gpu_mem_gb(llm_name)}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """Rows called / rows: a subclass's ``map_concurrent(..., progress_path=)`` marker in ``progress.json``."""
        return job_progress_fraction(self, ("progress.json",))

    def counts_llm_fail(self, reason: str) -> bool:
        """True when ``reason`` is a failed call this job counts apart from the drop reasons."""
        return getattr(self, "max_llm_fail_share", None) is not None and reason.startswith("llm_fail:")

    def llm_fail_gate(self, failed: int, total: int) -> None:
        """RuntimeError when ``failed`` of ``total`` calls exceed ``max_llm_fail_share`` (call after the outputs)."""
        share = getattr(self, "max_llm_fail_share", None)
        if share is not None and failed > share * total:
            raise RuntimeError(f"{type(self).__name__}: {failed} of {total} LLM calls failed (> {share:.1%})")


def run_task(rqmt: dict | None) -> Task:
    """A job's single ``run`` task: a mini task when it has no ``rqmt``."""
    return Task("run", mini_task=True) if rqmt is None else Task("run", rqmt=rqmt)


_VLLM_MODEL_ARGS: dict[str, list[str]] = {
    # thinking off server-side too (vLLM 0.30; 2026-10-27: 0.30 vs 0.19 on 300 graded items: 299/300 binary,
    # 298/300 quality identical, no thought text in any reply) -- a request that omits the kwarg still can't think
    "google/gemma-4-31B-it": [
        "--max-model-len",
        "65536",
        "--default-chat-template-kwargs",
        '{"enable_thinking": false}',
    ],
    # MRQA judge + MoshiRAG retrieval backend (the paper's); its native 128k context would not leave KV room.
    "google/gemma-3-27b-it": ["--max-model-len", "32768"],
    "Qwen/Qwen3-32B": ["--max-model-len", "32768"],
    "openai/gpt-oss-120b": ["--max-model-len", "32768"],
    # RL judge (2026-11-09 trial, sbatch judge_qwen38): thinking off server-side; text only; its linear-attention
    # layers need one Mamba cache block per running sequence (vLLM's default 1024 sequences refused to start on an
    # 80 GB card at 0.9, 326 fit; 128 leaves room at the RL judge card's 0.85 beside the ASR, ~4x the trial's 32 in
    # flight); its own MTP layer drafts 2 tokens (~2.4 accepted per step). Sampling: rl.rewards.judge_call.
    "Qwen/Qwen3.8-27B": [
        "--max-model-len",
        "16384",
        "--reasoning-parser",
        "qwen3",
        "--default-chat-template-kwargs",
        '{"enable_thinking": false}',
        "--limit-mm-per-prompt",
        '{"image": 0, "video": 0}',
        "--max-num-seqs",
        "128",
        "--speculative-config",
        '{"method": "qwen3_5_mtp", "num_speculative_tokens": 2}',
    ],
    # audio judge (2026-10-19): the model card's flags (vLLM >= 0.20; our image registers the architecture) -- its
    # own processor code, the reasoning split, audio files read from the shared filesystem by path
    # IWSLT IF RL judge (the constrained track's LLM; Qwen3.8-27B's family): thinking off server-side, text only, a
    # Mamba cache block per running sequence as Qwen3.8-27B
    "Qwen/Qwen3.5-4B": [
        "--max-model-len",
        "8192",
        "--reasoning-parser",
        "qwen3",
        "--default-chat-template-kwargs",
        '{"enable_thinking": false}',
        "--limit-mm-per-prompt",
        '{"image": 0, "video": 0}',
        "--max-num-seqs",
        "128",
    ],
    "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16": [
        "--max-model-len",
        "32768",
        "--trust-remote-code",
        "--reasoning-parser",
        "nemotron_v3",
        "--allowed-local-media-path",
        "/",
        # Triton MoE kernels: the default FlashInfer MoE JIT-compiles 182 kernels with nvcc at startup (it died on a
        # node without the CUDA module, 2026-10-19); the card names triton as the portable backend
        "--moe-backend",
        "triton",
    ],
}


#: ``CreateVenv(hash_overwrite=VLLM_VENV_HASH)`` (sis_recipe venvs.vllm_venv, which imports this name): its job id is
#: fixed by hash_overwrite, so the image's place is known without making every vLLM job depend on it (which would
#: re-hash ~13 job types). Bump the image here, in one place.
VLLM_VENV_HASH = "vllm_venv_v030"
_VLLM_VENV_JOB = f"work/i6_experiments/users/dorian_koch/jobs/venv/CreateVenv.{VLLM_VENV_HASH}"


def vllm_python(hf_model: str | None = None) -> str:
    """Interpreter to launch vLLM with: the squashfs ``vllm_venv`` (vLLM 0.30.0, venvs.vllm_venv), the only vLLM.

    A squashfs image because the setup ``.venv`` is a plain directory on the shared filesystem; vLLM imports torch +
    vllm twice per server at 10-20 ms per small-file read -- 40-130 s of a 120-250 s Gemma 3 27B startup
    (2026-10-01). ``VLLM_PYTHON=<path>`` overrides. No fallback: until 2026-10-27 a missing probe marker (looked up
    under the job's /hpcwork root, which has no ``output/``) silently put every job on the old 0.19 ``.venv`` vLLM.
    """
    forced = os.environ.get("VLLM_PYTHON")
    if forced:
        return forced
    # a job runs inside its own work dir (under /hpcwork); a copied job dir (test node) still imports this module
    # from the setup's recipe/
    roots = [os.getcwd().split("/work/")[0], os.path.abspath(__file__).split("/recipe/")[0]]
    for root in roots:
        job = os.path.join(root, _VLLM_VENV_JOB)
        python = os.path.join(job, "output", "venv", "bin", "python")
        built = any(os.path.exists(os.path.join(job, m)) for m in ("finished.pack.1", "finished.tar.gz", "finished"))
        if built and os.path.exists(python):
            return python
    raise RuntimeError(f"vLLM image {_VLLM_VENV_JOB} not built under any of {roots}")


def _hf_model_cached(hf_model: str) -> bool:
    """True when ``hf_model`` (a hub id) has a snapshot in the shared HF cache; False for a local path."""
    snapshots = os.path.join(HF_CACHE_DIR.get(), "models--" + hf_model.replace("/", "--"), "snapshots")
    return os.path.isdir(snapshots) and bool(os.listdir(snapshots))


#: vLLM's default CUDA graph capture ceiling; capping to a smaller ``--max-num-seqs`` skips unreachable graph sizes.
_VLLM_DEFAULT_CUDAGRAPH_MAX = 512


def _vllm_cudagraph_cap_args(cmd: list[str]) -> list[str]:
    """Cap CUDA graph capture size to ``--max-num-seqs`` (< 512) unless eager or ``--compilation-config`` is set."""
    has_comp = any(a == "--compilation-config" or a.startswith("--compilation-config=") for a in cmd)
    if "--enforce-eager" in cmd or has_comp:
        return []
    raw: str | None = None
    for i, arg in enumerate(cmd):
        if arg == "--max-num-seqs" and i + 1 < len(cmd):
            raw = cmd[i + 1]
        elif arg.startswith("--max-num-seqs="):
            raw = arg.split("=", 1)[1]
    if raw is None:
        return []
    try:
        max_seqs = int(raw)
    except ValueError:
        return []
    if 0 < max_seqs < _VLLM_DEFAULT_CUDAGRAPH_MAX:
        return ["--compilation-config", json.dumps({"max_cudagraph_capture_size": max_seqs})]
    return []


class _VllmServerPool:
    """Process-local lease pool keeping one vLLM server alive only across *immediately adjacent* matching sub-jobs."""

    def __init__(self) -> None:
        self._key: tuple | None = None
        self._url: str | None = None
        self._port: int | None = None
        self._stack: ExitStack | None = None
        self._next_key: tuple | None = None
        self.tmpdir: str | None = os.environ.get("TMPDIR")

    def before_slot(self, key: tuple | None) -> None:
        """Close any resident server before a non-matching slot runs (prevents GPU OOM)."""
        if self._key is not None:
            live_model = self._key[0]
            if not (isinstance(key, tuple) and len(key) >= 2 and key[0] == "vllm" and key[1] == live_model):
                self.close_all()

    def set_next_key(self, key: tuple | None) -> None:
        self._next_key = key

    def _should_keep(self, hf_model: str) -> bool:
        k = self._next_key
        return isinstance(k, tuple) and len(k) >= 2 and k[0] == "vllm" and k[1] == hf_model

    def _is_alive(self) -> bool:
        if self._port is None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", self._port), timeout=1.0):
                return True
        except OSError:
            return False

    def acquire(self, key: tuple, start_fn) -> tuple[str, bool]:
        if self._key == key and self._url is not None and self._stack is not None and self._is_alive():
            return self._url, True
        self.close_all()
        stack = ExitStack()
        try:
            url, port = start_fn(stack)
        except Exception:
            stack.close()
            raise
        self._key = key
        self._url = url
        self._port = port
        self._stack = stack
        return url, False

    def release(self, hf_model: str, *, failed: bool = False) -> None:
        if failed or not self._should_keep(hf_model):
            self.close_all()

    def close_all(self) -> None:
        stack = self._stack
        self._key = None
        self._url = None
        self._port = None
        self._stack = None
        if stack is not None:
            stack.close()


_ACTIVE_VLLM_POOL: _VllmServerPool | None = None


@contextmanager
def vllm_server_pool():
    """Keep a live ``vllm_server`` across sequential sub-jobs in ``FusedJobs`` when their server config matches."""
    global _ACTIVE_VLLM_POOL
    prev = _ACTIVE_VLLM_POOL
    pool = _VllmServerPool()
    _ACTIVE_VLLM_POOL = pool
    try:
        yield pool
    finally:
        pool.close_all()
        _ACTIVE_VLLM_POOL = prev


@contextmanager
def vllm_server(
    hf_model: str,
    max_model_len: int | None = None,
    gpu_memory_utilization: float = 0.9,
    enforce_eager: bool = False,
    extra_args: list[str] | None = None,
    *,
    wait: bool = True,
    status_file: str | os.PathLike | None = None,
    extra_env: dict[str, str] | None = None,
):
    """Boot a local vLLM OpenAI-compatible server for ``hf_model`` -> base URL (``wait=False`` yields immediately)."""
    # `max_model_len` override: a short-context caller (e.g. LLMGrading, whose prompts measure ~2.5k
    # tokens worst case over the real data, median 249) can pass a small value so the judge's KV cache
    # fits c25g's 80 GB H100 at TP=1 -- otherwise the
    # dict's large context (gemma 65536 -> ~12 GiB KV) only fits c23g's 94 GB cards, forcing the job onto
    # the scarce c23g queue. None keeps the per-model dict default (dialogue-gen needs the long context).
    #
    # `gpu_memory_utilization` override: 0.9 demands 71.26 of the card's 79.18 GiB and vLLM REFUSES TO
    # START if that much is not free, so a few GiB left on the card by anyone else kills the job --
    # and one errored job stalls the entire Sisyphus graph. Seen 2026-09-06: LLMGrading landed on
    # n25g0004 with 10.8 GiB already resident (68.38 free vs 71.26 wanted) and died. Lower this ONLY
    # for callers with KV headroom to spare; it is a straight trade of KV cache for tolerance of a
    # dirty card, and LLMPreprocess (12288) has none to give.
    port = pick_free_port(18998)
    print(f"Selected port {port} for vLLM server")
    # gpt-oss's harmony tokenizer (tiktoken-rs) caches its vocab in /tmp/tiktoken-rs-cache, one dir for every user of
    # a node: a dir another user created there refuses ours (test node 2026-11-30, HTTP 500 on every request). So a
    # per-user dir, downloaded once per node; a caller's own TIKTOKEN_RS_CACHE_DIR (HumDialJudge: per job) wins.
    # tiktoken-rs does not create the dir: a missing one is the same HTTP 500 on every request (seen 2026-12-06).
    server_env = {
        "TIKTOKEN_RS_CACHE_DIR": os.environ.get("TIKTOKEN_RS_CACHE_DIR")
        or f"/tmp/tiktoken-rs-cache-{getpass.getuser()}"
    }
    os.makedirs(server_env["TIKTOKEN_RS_CACHE_DIR"], exist_ok=True)
    # A model already in the shared cache loads offline: online, every vLLM start lists the repo on the hub, and ~20
    # judges starting together hit HF's 1000-requests-per-5-min limit (429; two LLMGrading jobs died, 2026-12-14).
    if _hf_model_cached(hf_model):
        server_env["HF_HUB_OFFLINE"] = os.environ.get("HF_HUB_OFFLINE", "1")
    if extra_env:
        server_env.update({str(k): str(v) for k, v in extra_env.items()})
    # Tensor-parallel over every GPU the job was handed. On a 1-GPU allocation this is
    # exactly the old command; on a 4-GPU one the weights are split 4 ways, which is both faster
    # and what makes the big judges fit a 80 GB card WITHOUT the max_model_len workaround (kept as
    # a floor for the 1-GPU case). The RL judge/trainer split pins this process to one card via
    # CUDA_VISIBLE_DEVICES, so it sees 1 and stays at TP=1.
    n_gpus = max(1, len(visible_gpus()))
    cmd = [
        vllm_python(hf_model),
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        hf_model,
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--enable-prefix-caching",
        "true",
    ]
    # `enforce_eager` skips torch.compile + CUDA-graph capture. Available, but OFF everywhere by
    # default, and the measurement is why:
    #
    #   run              weights  compile  capture  engine-init
    #   yuHZaBu9zg08      98.3 s   33.2 s    10 s      69.0 s     <- COLD node
    #   jQxiG0smmHPT      41.4 s   12.2 s     7 s      40.9 s
    #   oocY3FqKpufd      48.5 s   10.5 s     8 s      40.7 s
    #
    # A first reading of the cold run alone said "43 s of compile+capture, 70% of the job is boot"
    # and enabled eager on the judge. Two warm runs withdrew that: compile is ~11 s and capture
    # ~8 s once the torch.compile cache is warm, so eager buys ~19 s of boot and pays it back in
    # slower decoding across every request. On ~1,000 gradings that is very likely a net loss.
    #
    # Two things that reading got right and are worth keeping: the compile cache ALREADY works here
    # (33 s cold -> 10-12 s warm) because ~/.cache is symlinked to shared hpcwork, so every node
    # reuses it; and weight loading is the dominant phase (41-98 s), which is what to attack.
    #
    # So: measure with the "[vllm-timing]" line below before enabling this for any caller. Do not
    # infer it from one cold boot, which is exactly the mistake this comment records.
    if enforce_eager:
        cmd += ["--enforce-eager"]
    if n_gpus > 1:
        print(f"vLLM: tensor-parallel over {n_gpus} visible GPUs", flush=True)
        cmd += ["--tensor-parallel-size", str(n_gpus)]
    model_args = list(_VLLM_MODEL_ARGS.get(hf_model, []))
    if max_model_len is not None:
        if "--max-model-len" in model_args:
            model_args[model_args.index("--max-model-len") + 1] = str(max_model_len)
        else:
            model_args += ["--max-model-len", str(max_model_len)]
    cmd += model_args
    # `extra_args`: appended last (e.g. ["--quantization", "fp8", "--kv-cache-dtype", "fp8"] for a writer whose
    # bf16 weights leave too little KV cache on one card: gemma-4-31B ran at 96% KV with ~20 requests in flight)
    cmd += list(extra_args or [])
    cmd += _vllm_cudagraph_cap_args(cmd)

    # Boot cost is invisible unless it is recorded: this job's wall time reads as "grading was
    # slow" when in fact the model spent most of it loading. One line, so any future caller can see
    # its own split without re-deriving it from vLLM's own log.
    _t0 = time.time()
    _boot_box: list[float] = []
    print(f"[vllm-timing] starting server for {hf_model} (enforce_eager={enforce_eager}, wait={wait})", flush=True)

    def _on_ready(_s: float) -> None:
        b = time.time() - _t0
        _boot_box.append(b)
        print(f"[vllm-timing] server ready after {b:.1f}s", flush=True)

    def _server(c):
        return managed_subprocess_server(
            c,
            port=port,
            ready_substrings=("Uvicorn running on", "Application startup complete"),
            log_prefix="vLLM",
            env=server_env,
            # A cold Lustre load of a big checkpoint (gemma-4-31B: 58 GiB) can take ~11-12 min for
            # weights alone before CUDA-graph capture -- the 900s default tips over on a c25g node whose
            # page cache is cold, though warm c23g nodes booted fine. Give cold loads generous headroom;
            # a genuinely dead server is still caught immediately by the proc.poll() check.
            max_wait=30 * 60,
            wait=wait,
            status_file=status_file,
            on_ready=_on_ready,
        )

    def _log_timing(*, reused: bool | None = None) -> None:
        total = time.time() - _t0
        boot = 0.0 if reused else (_boot_box[0] if _boot_box else total)
        work = max(0.0, total - boot)
        pct = 100.0 * boot / total if total > 0 else 0.0
        extra = f"; reused={reused}" if reused is not None else ""
        print(
            f"[vllm-timing] boot {boot:.1f}s + work {work:.1f}s = {total:.1f}s "
            f"({pct:.0f}% of this job was vLLM startup{extra})",
            flush=True,
        )

    pool = _ACTIVE_VLLM_POOL
    if pool is not None and wait and status_file is None:
        # Pooled servers outlive individual slots; inherit the outer pool TMPDIR, never an ephemeral per-slot TMPDIR.
        if pool.tmpdir is not None:
            server_env["TMPDIR"] = pool.tmpdir
        port_idx = cmd.index("--port")
        cmd_key = tuple(cmd[i] for i in range(len(cmd)) if i not in (port_idx, port_idx + 1))
        pool_key = (hf_model, cmd_key, tuple(sorted(server_env.items())))

        def _start(s: ExitStack) -> tuple[str, int]:
            s.enter_context(_server(cmd))
            return f"http://localhost:{port}/v1", port

        url, reused = pool.acquire(pool_key, _start)
        if reused:
            print(f"[vllm-pool] reusing live server for {hf_model} at {url}", flush=True)
        failed = False
        try:
            yield url
        except Exception:
            failed = True
            raise
        finally:
            _log_timing(reused=reused)
            pool.release(hf_model, failed=failed)
        return

    stack = ExitStack()
    stack.enter_context(_server(cmd))
    with stack:
        try:
            yield f"http://localhost:{port}/v1"
        finally:
            _log_timing()


def json_schema_format(schema: dict, name: str = "reply") -> dict:
    """The ``chat.completions.create`` kwargs that make our vLLM server ENFORCE ``schema`` at decode time:
    ``response_format={"type": "json_schema", ...}`` (vLLM structured outputs). On gpt-oss vLLM auto-selects the
    ``openai_gptoss`` reasoning parser, so the constraint applies to the final answer only: the reasoning is untouched
    (probe 2026-10-12, gpt-oss-20b on 0.30.0: identical reasoning, 6/6 replies schema-valid vs 0/6 unconstrained).

    NOT ``extra_body={"guided_json": ...}``: vLLM removed the ``guided_*`` request fields; 0.19.1 (the setup .venv)
    and 0.30.0 (``vllm_venv_v030``) accept them with HTTP 200 and decode UNCONSTRAINED (0.30 logs a warning, 0.19
    only at debug). Every guided_json judge in this package (spj2, coherence, persona/profile/content prompts, safety
    labels, dialogue generation, self-play training scenarios) therefore ran unconstrained until 2026-10-12. The same
    request form as the training self-play judge (``common/rl/rewards/selfplay/reward.py``). Guard:
    ``tests/job_env/check_json_constraint.py``."""
    return {"response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": schema}}}


# ---------------------------------------------------------------------------
# Worker-script subprocess launcher (shared by the Job.run() wrappers that shell
# out to a sibling worker script in their own venv).
# ---------------------------------------------------------------------------


def add_cuda_npp_to_env(venv_python_path, env: dict) -> None:
    """Put a venv's CUDA NPP libraries on ``LD_LIBRARY_PATH``.

    torchcodec's ``libtorchcodec_core*.so`` link against ``libnppicc.so.12`` (NVIDIA Performance
    Primitives) for colour conversion. torch does NOT bundle NPP -- a torch venv ships
    cublas/cudnn/cufft/... under ``site-packages/nvidia/`` but no ``npp`` -- so the import dies with
    ``libnppicc.so.12: cannot open shared object file`` on any node that does not provide it
    system-wide. Installing ``nvidia-npp-cu12`` puts it in the venv; this puts it on the path.

    Pair with :meth:`InstallFFmpeg.add_to_env`. Together they are what make torchcodec
    node-independent, i.e. what lets a job drop ``requires: ["system_ffmpeg"]``. Runtime only --
    nothing here is hashed.
    """
    import glob as _glob

    from i6_experiments.users.dorian_koch.jobs.sqsh_venv import venv_prefix

    base = venv_prefix(venv_python_path)  # a packed venv's bin/ is a launcher skeleton with no lib/
    hits = _glob.glob(os.path.join(base, "lib", "python*", "site-packages", "nvidia", "npp", "lib"))
    if not hits:
        print(f"[npp] WARNING: no nvidia/npp/lib under {base} -- is nvidia-npp-cu12 installed?", flush=True)
        return
    env["LD_LIBRARY_PATH"] = hits[0] + ":" + env.get("LD_LIBRARY_PATH", "")


def add_torchcodec_to_env(env: dict, *, ffmpeg_path, npp_venv_python, venv_python, who: str) -> None:
    """Put everything torchcodec dlopens at import on a worker's library path: our FFmpeg build (an
    ``InstallFFmpeg`` output), a venv's CUDA NPP and the job venv's libpython. The one implementation for every
    Job whose worker decodes audio through torchcodec / ``datasets`` Audio().

    Both libraries are required: no partition is guaranteed to provide libavutil or libnppicc, and a job that
    skipped a missing FFmpeg path reached c25g and died at import after its GPU allocation (2026-09-16).
    """
    from .tts import InstallFFmpeg

    missing = [n for n, v in (("an FFmpeg build", ffmpeg_path), ("a CUDA NPP venv", npp_venv_python)) if v is None]
    if missing:
        raise RuntimeError(
            f"{who} needs {' and '.join(missing)}: torchcodec dlopens libavutil and libnppicc.so.12 at import. "
            "Pass the InstallFFmpeg output / npp venv (both hash-free) from the caller."
        )
    InstallFFmpeg.add_to_env(ffmpeg_path, env)
    add_cuda_npp_to_env(npp_venv_python, env)
    add_venv_python_lib_to_env(venv_python, env)


def add_venv_python_lib_to_env(venv_python_path, env: dict) -> None:
    """Put the venv's BASE INTERPRETER ``lib/`` on ``LD_LIBRARY_PATH``.

    ``libtorchcodec_core*.so`` resolves ``libpython3.12.so.1.0`` transitively, and our interpreter is
    a uv-managed CPython under ``~/.local/share/uv/python/``, not a system one -- so nothing puts its
    ``lib/`` on the loader path. c23g happens to provide a compatible libpython system-wide and
    **c25g does not**, which is the same class of node-dependency as the missing NPP: measured
    2026-09-16, a c25g job got past ``libnppicc`` and then died on ``libpython3.12.so.1.0``.

    Pair with :func:`add_cuda_npp_to_env` and :meth:`InstallFFmpeg.add_to_env`. Those three together
    are what let a job drop ``requires: ["system_ffmpeg"]`` -- verified on a real c25g node with no
    system FFmpeg and no system NPP: torchcodec imports and a ``datasets`` ``Audio()`` column round
    trips. Runtime only, nothing hashed.

    The base interpreter is named by ``pyvenv.cfg``'s ``home`` (its ``bin/``), so its ``lib/`` is the
    sibling. Read from the venv rather than from ``sys`` -- the caller is the MANAGER's interpreter,
    which is a different Python from the job's.
    """
    import os as _os

    from i6_experiments.users.dorian_koch.jobs.sqsh_venv import venv_prefix

    base = venv_prefix(venv_python_path)
    cfg = _os.path.join(base, "pyvenv.cfg")
    home = None
    try:
        with open(cfg) as fh:
            for line in fh:
                if line.startswith("home"):
                    home = line.split("=", 1)[1].strip()
                    break
    except OSError:
        pass
    if not home:
        print(f"[pylib] WARNING: no `home` in {cfg} -- libpython may not resolve", flush=True)
        return
    lib = _os.path.join(_os.path.dirname(home), "lib")
    if not _os.path.isdir(lib):
        print(f"[pylib] WARNING: {lib} does not exist -- libpython may not resolve", flush=True)
        return
    env["LD_LIBRARY_PATH"] = lib + ":" + env.get("LD_LIBRARY_PATH", "")


class TorchcodecWorker:
    """Run a job's Sisyphus WORKER under a job venv with torchcodec, its libraries on the loader path.

    For a job that reads or writes ``datasets`` ``Audio()`` in-process (``datasets`` >= 4 needs torchcodec for both)
    and that we may not edit: the manager ``.venv`` has no torchcodec, so the worker must run elsewhere. Installed
    via :meth:`apply` as the job's ``_sis_worker_wrapper`` (per job, never hashed, never pickled), and the venv and
    FFmpeg build become extra inputs (ordering only: ``add_input`` does not touch the hash). The launcher
    ``misc/torchcodec_worker.py`` runs on the worker's node and calls :func:`add_torchcodec_to_env` there, since a
    packed venv's mount path is only known on that node.
    """

    LAUNCHER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "misc", "torchcodec_worker.py")

    def __init__(self, base_wrapper, *, venv_python: tk.Path, ffmpeg_path: tk.Path):
        self.base_wrapper = base_wrapper
        self.venv_python = venv_python
        self.ffmpeg_path = ffmpeg_path

    @classmethod
    def apply(cls, job, *, venv_python: tk.Path, ffmpeg_path: tk.Path) -> None:
        """Route ``job``'s worker through ``venv_python`` (needs ``datasets``, torchcodec and CUDA NPP; the launcher
        puts the manager's site-packages last on ``sys.path`` for the worker's own tooling)."""
        if isinstance(job._sis_worker_wrapper, cls):
            return
        job.add_input(venv_python)
        job.add_input(ffmpeg_path)
        job._sis_worker_wrapper = cls(job._sis_worker_wrapper, venv_python=venv_python, ffmpeg_path=ffmpeg_path)

    def __call__(self, job, task_name, call):
        import sys as _sys

        # The launcher runs call[1] as a script: interpreter flags there (`python -u sis ...`) are not supported.
        if call[0] != _sys.executable or call[1].startswith("-"):
            raise RuntimeError(f"TorchcodecWorker: worker call is not '<manager python> <sis script> ...': {call[:3]}")
        call = [_sys.executable, self.LAUNCHER, self.venv_python.get(), self.ffmpeg_path.get(), "--", *call[1:]]
        return self.base_wrapper(job, task_name, call)


def full_duplex_dir() -> str:
    """``recipe/speech_llm/full_duplex`` (absolute): where the worker scripts a job runs by path live."""
    return os.path.join(recipe_root(), "speech_llm", "full_duplex")


def speech_llm_src() -> str:
    """The dir holding only the ``speech_llm`` package (its repo's ``src/``): a worker puts it on ``PYTHONPATH`` or
    ``sys.path`` to import ``speech_llm.full_duplex``. Not the recipe root, whose ``moshi`` would shadow a venv's."""
    return os.path.dirname(os.path.realpath(os.path.join(recipe_root(), "speech_llm")))


@functools.cache
def _legacy_names():
    """``speech_llm.full_duplex.legacy_names``, loaded from any cwd (a worker after its chdir into the job dir)."""
    import importlib
    import sys

    sys.path.append(speech_llm_src())  # once: what the job's own subprocesses get on PYTHONPATH
    return importlib.import_module("speech_llm.full_duplex.legacy_names")


def source_path_hash(path: str) -> str:
    """A source-tree file's path below the recipe root, as it was before any module move: the same hash in every
    setup (a plain ``tk.Path`` hashes the absolute path, which names the user's home) and across moves."""
    return _legacy_names().old_path(os.path.relpath(path, recipe_root()))


def full_name(module: str) -> str:
    """The full name of a module name that a hashed spec may carry in its old top-level form (``moshi_family.x``)."""
    return _legacy_names().full_name(module)


def recipe_root() -> str:
    """The recipe root (the dir holding ``i6_experiments``, ``speech_llm``, ``moshi``), found by walking UP the
    UNRESOLVED path of this file: ``recipe/`` is a symlink tree, and resolving lands in ``projects/``, which lacks the
    sibling packages."""
    from pathlib import Path

    root = next((str(p) for p in Path(__file__).parents if (p / "i6_experiments").exists()), None)
    if not root:
        raise RuntimeError("could not locate the recipe root from common.py")
    return root


def projects_dir() -> str:
    """The setup's ``projects/`` (the source checkouts beside ``recipe/``: ``moshi``, ``Full-Duplex-Bench``, ...)."""
    return os.path.join(os.path.dirname(recipe_root()), "projects")


def prepend_pythonpath(prefix: str, existing: str | None) -> str:
    """``prefix`` ahead of an ``existing`` PYTHONPATH value (None / "" = just ``prefix``). The one spelling of the idiom
    for every job that PREPENDS to the inherited PYTHONPATH (``worker_env``, the voice-code / TurnBench / MTR / Moshi
    annotate jobs). Jobs passing ``extra_env={"PYTHONPATH": ...}`` to ``run_worker_script`` REPLACE it instead, on
    purpose (standalone worker scripts); ``check_pythonpath_prepend.py`` keeps both kinds apart."""
    return prefix + (os.pathsep + existing if existing else "")


def moshi_pythonpath() -> str:
    """PYTHONPATH for a worker that imports both ``speech_llm`` and kyutai's ``moshi`` (the recipe root's)."""
    return os.pathsep.join([speech_llm_src(), recipe_root()])


def worker_env(*, offline: bool, pythonpath: str | None = "moshi", hf_cache: bool = True) -> dict:
    """The environment of a job's worker subprocess: ``os.environ`` + ``PYTHONUNBUFFERED`` + a PYTHONPATH prefix + the
    HF cache + (``offline``) HF offline mode. Run()-side only, never hashed.

    ``pythonpath``: "moshi" = :func:`moshi_pythonpath` (``speech_llm`` + the recipe root), "lib" =
    :func:`speech_llm_src` only (the offline drivers: the recipe root would put ``recipe/moshi`` ahead of a
    venv's own ``moshi``), any other string = that prefix, None = leave PYTHONPATH alone. ``hf_cache``: ``HF_HOME`` +
    ``HF_HUB_CACHE`` (both, see ``HF_HOME_DIR``). ``offline``: ``HF_HUB_OFFLINE`` + ``TRANSFORMERS_OFFLINE`` = 1
    (unless already set): no hub calls, no download / Xet re-verification of a 16 GB checkpoint, no dependence on
    writable cache space. Only for a worker whose every HF file is already in ``HF_CACHE_DIR`` -- a missing one fails
    the job instead of downloading."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    prefix = {"moshi": moshi_pythonpath, "lib": speech_llm_src}.get(pythonpath, lambda: pythonpath)()
    if prefix:
        env["PYTHONPATH"] = prepend_pythonpath(prefix, env.get("PYTHONPATH"))
    if hf_cache:
        env["HF_HOME"] = HF_HOME_DIR.get()
        env["HF_HUB_CACHE"] = HF_CACHE_DIR.get()
    if offline:
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
    return env


def run_worker_script(
    python_exe,
    script_path,
    args,
    *,
    log_label: str,
    with_hf_home: bool = True,
    extra_env: dict | None = None,
    env_hook=None,
) -> None:
    """Run ``python_exe script_path *args`` as a checked subprocess.

    The env is :func:`worker_env`'s (``PYTHONUNBUFFERED``, and the HF cache when ``with_hf_home``), then applies
    ``extra_env`` and finally ``env_hook(env)`` (in-place mutation, e.g. to splice in
    an FFmpeg install) before launching. Pure runtime helper; nothing here is hashed.
    """
    cmd = [str(python_exe), str(script_path), *[str(a) for a in args]]
    env = worker_env(offline=False, pythonpath=None, hf_cache=with_hf_home)
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    if env_hook is not None:
        env_hook(env)
    print(f"Running {log_label}: {' '.join(cmd)}", flush=True)
    if with_hf_home:
        print(f"Using HF cache directory: {HF_CACHE_DIR}")
    subprocess.run(cmd, env=env, check=True)


# ---------------------------------------------------------------------------
# Multi-GPU fan-out: a job scales to however many GPUs the cluster hands it.
# ---------------------------------------------------------------------------
#
# A job declares the SMALLEST allocation it can use (usually ``gpu: 1``); ``settings.py`` may raise
# that to the cluster's minimum (``MIN_GPUS_PER_JOB`` -- 1 here, 4 on a cluster whose smallest GPU
# node is 4 cards). Nothing in the recipe hardcodes the count: at run time the job asks
# ``visible_gpus()`` what it actually got and fans its embarrassingly-parallel worker out over them,
# one subprocess per card. ``rqmt`` is not hashed, so none of this moves a job hash.
#
# Determinism contract: the fan-out must not change WHAT a job produces, only how fast. Every worker
# that participates therefore (a) derives per-item randomness from the item INDEX (TTS seeds are
# ``SEED + i``), (b) writes to index-disjoint locations or per-shard parts the job merges in index
# order, and (c) never depends on the order in which shards finish.


def visible_gpus() -> list[str]:
    """The GPU ids this process may use, as CUDA sees them.

    Reads ``CUDA_VISIBLE_DEVICES`` (SLURM sets it inside the job cgroup; the RL judge/trainer split
    sets it by hand). An unset variable means "everything on the node" -- ask ``nvidia-smi`` -- and an
    explicitly EMPTY one means no GPU. Never imports torch: the caller may be a login-node process
    or a job venv without it.
    """
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [x.strip() for x in env.split(",") if x.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [str(i) for i, line in enumerate(out.splitlines()) if line.startswith("GPU ")]


def run_worker_script_per_gpu(
    python_exe,
    script_path,
    args_for_shard,
    *,
    log_label: str,
    max_gpus: int | None = None,
    with_hf_home: bool = True,
    extra_env: dict | None = None,
    env_hook=None,
) -> int:
    """Run ``script_path`` once per visible GPU, each pinned to its card, and wait for all.

    ``args_for_shard(k, n)`` returns the argv for worker ``k`` of ``n`` -- the worker's own in-job
    shard flags plus any per-shard output path. With one visible GPU this is exactly
    :func:`run_worker_script`, so the single-GPU path is unchanged byte for byte.

    Each worker runs in its own subdirectory ``gpu<k>/`` of the job work dir, so a worker's
    ``progress.json`` (and any other cwd-relative scratch) cannot collide; ``job_progress_fraction``
    sums those. Worker stdout/stderr go to ``gpu<k>/worker.log`` AND are echoed, prefixed, to the
    job log, so a failure still reads from ``log.run.1``. The first worker to fail kills the rest
    and the job fails -- a partial output must never be merged.

    Returns the number of workers that ran, so the caller knows how many parts to merge.
    """
    gpus = visible_gpus()
    n = len(gpus)
    if max_gpus is not None:
        n = min(n, max_gpus)
    clear_progress_markers()  # a retry (maybe with another GPU count) starts its progress from zero
    if n <= 1:
        run_worker_script(
            python_exe,
            script_path,
            args_for_shard(0, 1),
            log_label=log_label,
            with_hf_home=with_hf_home,
            extra_env=extra_env,
            env_hook=env_hook,
        )
        return 1

    base_env = worker_env(offline=False, pythonpath=None, hf_cache=with_hf_home)
    if extra_env:
        base_env.update({k: str(v) for k, v in extra_env.items()})
    if env_hook is not None:
        env_hook(base_env)

    print(f"[fan-out] {log_label}: {n} workers over GPUs {gpus[:n]}", flush=True)
    workers = []
    for k in range(n):
        env = dict(base_env)
        env["CUDA_VISIBLE_DEVICES"] = gpus[k]
        workers.append(([str(python_exe), str(script_path), *[str(a) for a in args_for_shard(k, n)]], env))
    run_cmds_per_gpu(workers, log_label=log_label)
    return n


def run_cmds_per_gpu(workers, *, log_label: str, worker_cwd: bool = True, poll_s: float = 5.0) -> None:
    """Run ``[(argv, env), ...]`` concurrently (each env already pinned to its card) and wait for all.

    Worker ``k`` logs to ``gpu<k>/worker.log`` (tail echoed, prefixed, to the job log) and, with ``worker_cwd``, also
    runs in ``gpu<k>/`` so cwd-relative scratch cannot collide. The first worker to fail terminates the others and
    this raises: a partial output must never be merged, and the others' hours of work would be wasted anyway.
    Each worker leads its own process group, so the stop (SIGTERM, SIGKILL after 10 s) reaches the processes it
    started too, and a worker that ignores SIGTERM cannot hang this loop (code review 2026-12-03); an exception here
    (e.g. KeyboardInterrupt on the test node) stops every worker the same way.
    """
    n = len(workers)
    procs = []
    old_term = _sigterm_raises()
    try:
        for k, (cmd, env) in enumerate(workers):
            procs.append((k, _launch_worker(k, n, cmd, env, worker_cwd)))
        failed = _poll_workers(procs, n, log_label, poll_s)
    except BaseException as e:
        for j, proc in procs:
            if isinstance(e, _FanoutTerminated):  # SIGKILL at once: a `timeout -k` may SIGKILL this parent soon
                _kill_group(proc)
            _stop_worker(proc, f"{log_label} {j}/{n}")
        if isinstance(e, _FanoutTerminated):  # die of the SIGTERM as before, now that the workers are stopped
            _restore_sigterm(old_term)
            os.kill(os.getpid(), signal.SIGTERM)
        raise
    finally:
        _restore_sigterm(old_term)
        for _k, proc in procs:
            proc._fanout_log.close()
    if failed is not None:  # whatever of any worker's group outlived its leader (a child ignoring SIGTERM)
        for j, proc in procs:
            _stop_worker(proc, f"{log_label} {j}/{n}")
    _print_worker_tails([k for k, _p in procs])
    if failed is not None:
        k, rc = failed
        raise RuntimeError(
            f"{log_label}: worker {k}/{n} exited with {rc}; the other workers were terminated and "
            f"nothing was merged. Full log: {os.path.join(os.getcwd(), f'gpu{k}', 'worker.log')}"
        )


class _FanoutTerminated(BaseException):
    """SIGTERM reached the fan-out parent (shell ``timeout``, scancel): the workers lead their own sessions and would
    not get it, so ``run_cmds_per_gpu`` stops them first and then dies of the signal."""


def _sigterm_raises():
    """Make SIGTERM raise ``_FanoutTerminated`` in this (main) thread; the old handler, or None off the main thread."""
    import threading

    if threading.current_thread() is not threading.main_thread():
        return None

    def _raise(signum, frame):
        raise _FanoutTerminated()

    return (signal.signal(signal.SIGTERM, _raise),)


def _restore_sigterm(old) -> None:
    if old is not None:
        signal.signal(signal.SIGTERM, old[0])


def _launch_worker(k: int, n: int, cmd, env, worker_cwd: bool):
    """Start worker ``k`` as the leader of its own session, logging to ``gpu<k>/worker.log``."""
    log_dir = os.path.join(os.getcwd(), f"gpu{k}")
    os.makedirs(log_dir, exist_ok=True)
    cmd = [str(c) for c in cmd]
    print(
        f"[fan-out] worker {k}/{n} (CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')}): {' '.join(cmd)}",
        flush=True,
    )
    log = open(os.path.join(log_dir, "worker.log"), "w")  # noqa: SIM115 -- outlives this function (kept on the Popen)
    try:
        proc = subprocess.Popen(
            cmd, env=env, cwd=log_dir if worker_cwd else None, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )  # fmt: skip
    except BaseException:
        log.close()
        raise
    proc._fanout_log = log
    return proc


def _poll_workers(procs, n: int, log_label: str, poll_s: float):
    """Wait for every worker; the first non-zero exit stops the others. Polls rather than wait() in order: a worker
    that dies early must stop the others. Returns ``(k, rc)`` of the first failure, or None."""
    failed = None
    pending = {k for k, _p in procs}
    while pending:
        for k, proc in procs:
            if k not in pending:
                continue
            rc = proc.poll()
            if rc is None:
                continue
            pending.discard(k)
            if rc != 0 and failed is None:
                failed = (k, rc)
                for j, other in procs:
                    if j in pending:
                        _stop_worker(other, f"{log_label} {j}/{n}")
        if pending:
            time.sleep(poll_s)
    return failed


def _stop_worker(proc, label: str) -> None:
    """Stop a worker's whole process group (SIGTERM, SIGKILL after 10 s), then SIGKILL whatever of the group outlived
    its leader. The group id is the leader's pid (``start_new_session``)."""
    _terminate_process_group(proc, label, kind="worker")
    _kill_group(proc)


def _kill_group(proc) -> None:
    """SIGKILL the process group ``proc`` leads (``start_new_session``: group id = its pid), if any member is left."""
    with contextlib.suppress(OSError):  # ProcessLookupError: the group is gone
        os.killpg(proc.pid, signal.SIGKILL)


def _print_worker_tails(ks) -> None:
    """Echo the last 40 lines of each ``gpu<k>/worker.log`` into the job log, prefixed ``[gpu<k>]``."""
    for k in ks:
        path = os.path.join(os.getcwd(), f"gpu{k}", "worker.log")
        try:
            with open(path) as f:
                tail = f.readlines()[-40:]
        except OSError:
            tail = []
        print(f"[fan-out] ---- worker {k} log tail ({path}) ----", flush=True)
        for line in tail:
            print(f"[gpu{k}] {line.rstrip()}", flush=True)


def contiguous_slice(total: int, k: int, n: int) -> tuple[int, int]:
    """``[start, end)`` of part ``k`` of ``n`` over ``total`` items, the way
    ``datasets.Dataset.shard(num_shards=n, index=k, contiguous=True)`` cuts them: the first
    ``total % n`` parts get one extra item. Used by workers that sub-shard a dataset per GPU and
    must keep GLOBAL row numbering (ids, seeds) identical to the single-GPU run."""
    assert 0 <= k < n, (k, n)
    div, mod = divmod(int(total), n)
    start = k * div + min(k, mod)
    return start, start + div + (1 if k < mod else 0)


def nested_shard(shard: int | None, num_shards: int | None, k: int, n: int) -> tuple[int, int]:
    """Sub-shard ``k`` of ``n`` INSIDE Sisyphus-level shard ``shard`` of ``num_shards``, for a
    worker whose sharding rule is strided (``items[shard::num_shards]``): ``(shard + k*num_shards,
    num_shards*n)`` selects exactly the items ``i`` with ``i % num_shards == shard`` and
    ``(i // num_shards) % n == k`` -- a partition of the outer shard over the ``n`` GPUs with no
    change to the worker at all."""
    s, S = (0, 1) if shard is None or num_shards is None else (int(shard), int(num_shards))
    return s + k * S, S * n


def merge_hf_parts(out_path, parts) -> int:
    """Concatenate per-GPU HF dataset parts -- written from CONTIGUOUS sub-shards, in order -- into
    ``out_path``, so the result has the row order a single worker would have produced. Rows keep
    their ids untouched (unlike ``HfMergeShards``, which prefixes Sisyphus-shard ids). A
    ``stats.json`` of integer counters, if the parts carry one, is summed over the union of the
    parts' keys (a part without a counter counts 0). The parts are deleted
    after a successful write. Returns the row count."""
    import shutil

    from datasets import concatenate_datasets, load_from_disk

    parts = [str(p) for p in parts]
    merged = concatenate_datasets([load_from_disk(p) for p in parts])
    assert len(merged) > 0, f"per-GPU parts are all empty: {parts}"
    merged.save_to_disk(str(out_path))
    stats = None
    for p in parts:
        sp = os.path.join(p, "stats.json")
        if os.path.isfile(sp):
            with open(sp) as f:
                d = json.load(f)
            stats = d if stats is None else {k: stats.get(k, 0) + d.get(k, 0) for k in {**stats, **d}}
    if stats is not None:
        with open(os.path.join(str(out_path), "stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
    for p in parts:
        shutil.rmtree(p, ignore_errors=True)
    print(f"[fan-out] merged {len(parts)} parts -> {out_path} ({len(merged)} rows)", flush=True)
    return len(merged)


def merge_jsonl_parts(out_path, parts) -> int:
    """Merge per-GPU ``<part>`` jsonl files, each with a ``<part>.idx`` sidecar (one clip index per
    line, same order), into ``out_path`` in ascending clip-index order -- the order a single worker
    would have written. Returns the row count. The sidecar keeps the record schema untouched."""
    rows = []
    for part in parts:
        with open(part) as f, open(str(part) + ".idx") as g:
            recs, idx = f.read().splitlines(), g.read().splitlines()
        assert len(recs) == len(idx), f"{part}: {len(recs)} records but {len(idx)} indices"
        rows.extend((int(i), r) for i, r in zip(idx, recs))
    rows.sort(key=lambda t: t[0])
    seen = [i for i, _ in rows]
    assert len(set(seen)) == len(seen), "per-GPU parts overlap: the same clip index appears twice"
    with open(out_path, "w") as f:
        for _i, r in rows:
            f.write(r + "\n")
    return len(rows)


# ---------------------------------------------------------------------------
# Progress reporting helpers (for Job.completed_fraction)
# ---------------------------------------------------------------------------
#
# Sisyphus calls Job.completed_fraction() manager-side for every running job and
# prints "[XX.X%]". It must be cheap and read progress off the shared filesystem.
# Two flavours:
#   - job_progress_fraction(job): reads a tiny progress.json our worker scripts
#     write into their cwd (= the job work dir) as {"done", "total"}.
#   - last_jsonl_value(path, field): tail-reads the last JSON line of a .jsonl
#     metrics file (e.g. moshi-finetune's metrics.train.jsonl "percent_done").


def map_concurrent(fn, items, *, concurrency: int, progress_path: str | None = None, progress_every: int = 10) -> list:
    """Apply ``fn`` to every item with ``concurrency`` threads; results come back in INPUT order.

    For I/O-bound calls against one of our LLM servers (:func:`vllm_server`): one thread per request
    in flight, so the server sees ``concurrency`` requests at once and batches them. The concurrency
    is what decides the server's utilisation, so set it from a measurement -- vLLM logs
    ``Running: N reqs, Waiting: M reqs, GPU KV cache usage: X%`` every 10 s. Measured 2026-09-22 on an
    H100 with gpt-oss-120b: 32 in flight ran at 5% KV use and 1.6k generated tok/s; 192 ran at ~28%
    and 5.3k tok/s. (32 was the ``datasets.map(num_proc=32)`` of the job it replaced; a serial loop
    is 1 in flight.) Jobs whose log already shows the KV cache full with requests waiting gain
    nothing from more.

    An exception in ``fn`` propagates, as it would from a serial loop; handle per-item failures
    (retries, None results) inside ``fn``. ``progress_path``: a :func:`write_progress` marker, updated
    every ``progress_every`` completions, for ``Job.completed_fraction``.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    items = list(items)
    out = [None] * len(items)
    ex = ThreadPoolExecutor(max(1, int(concurrency)))
    try:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for n_done, f in enumerate(as_completed(futs), 1):
            out[futs[f]] = f.result()
            if progress_path and (n_done % progress_every == 0 or n_done == len(items)):
                with contextlib.suppress(Exception):
                    write_progress(n_done, len(items), progress_path)
    except BaseException:
        # cancel what is still queued: a `with` block would run every remaining item before re-raising
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    return out


def start_ticks(total: int, path: str = "progress.json") -> None:
    """Worker-side: begin a run counted with :func:`tick_progress`: the {done: 0, total} marker at ``path`` and no
    ticks of an earlier attempt. For loops that run in several processes (``datasets.map(num_proc=...)``), where one
    counter cannot be shared. Failure-tolerant: progress is a display, never a reason to fail the job."""
    import os

    try:
        path = os.path.abspath(path)
        ticks = os.path.splitext(path)[0] + ".ticks"
        if os.path.exists(ticks):
            os.remove(ticks)
        write_progress(0, total, path)
    except OSError:
        pass


def clear_progress_markers(work: "str | None" = None, top_only: bool = False) -> None:
    """Remove an earlier attempt's markers from the work dir (default: cwd): ``progress.json``, ``progress.ticks`` and,
    unless ``top_only``, every per-GPU ``gpu<k>/progress.json`` (a retry with another GPU count would otherwise add the
    dead attempt's shards to its own). Failure-tolerant."""
    import glob
    import os

    work = work or os.getcwd()
    names = ["progress.json", "progress.ticks"] + ([] if top_only else ["gpu*/progress.json"])
    for name in names:
        for p in glob.glob(os.path.join(work, name)):
            with contextlib.suppress(OSError):
                os.remove(p)


def tick_progress(path: str = "progress.ticks") -> None:
    """Worker-side, any process: one item done = one byte appended to ``path`` (``O_APPEND`` is atomic across
    processes). :func:`job_progress_fraction` reads the size of the ``.ticks`` file beside a ``progress.json`` as the
    done count; the total comes from :func:`start_ticks`. ``path`` is absolute when the caller may have changed cwd."""
    import os

    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
        try:
            os.write(fd, b".")
        finally:
            os.close(fd)
    except OSError:
        pass


def ticked(fn, path: "str | None"):
    """``fn`` that ticks :func:`tick_progress` at ``path`` after every call, success or not (an item that failed
    still ends); ``fn`` itself when ``path`` is None. Thread- and process-safe."""
    if not path:
        return fn

    def wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        finally:
            tick_progress(path)

    return wrapped


def progress_watcher(count, path: str = "progress.json", every: float = 20.0):
    """Context manager for a worker whose items finish out of reach of ``write_progress`` (a subprocess that writes
    files into node-local scratch): a daemon thread calls ``count() -> (done, total) | None`` every ``every`` seconds
    and writes the marker when it changed. An exception in ``count`` or in the write is swallowed (progress is a
    display); the thread stops, with a last write, on exit. Known limit: a poll blocked on the filesystem holds the lock
    the last write needs, so leaving the block waits for it."""
    import contextlib
    import os
    import threading

    path = os.path.abspath(path)  # the worker may chdir

    @contextlib.contextmanager
    def cm():
        stop, last, lock = threading.Event(), [None], threading.Lock()

        def tick(final=False):
            with lock:  # a poll that was in flight at the stop must not write after the final one
                if stop.is_set() and not final:
                    return
                try:
                    cur = count()
                    if cur is not None and cur != last[0]:
                        write_progress(cur[0], cur[1], path)
                        last[0] = cur
                except Exception:  # see the docstring
                    pass

        def loop():
            while not stop.wait(every):
                tick()

        for stale in (path, os.path.splitext(path)[0] + ".ticks"):  # an earlier attempt's marker is not this one's
            with contextlib.suppress(OSError):
                os.remove(stale)
        t = threading.Thread(target=loop, daemon=True)
        t.start()
        try:
            yield
        finally:
            stop.set()
            t.join(5)
            tick(final=True)

    return cm()


def job_progress_fraction(
    job,
    names: "tuple[str, ...]" = ("progress.json", "gpu*/progress.json"),
    *,
    root: "str | None" = None,
    shared_total: bool = False,
) -> "float | None":
    """Manager-side: sum the worker-written {done, total} markers matching ``names`` (globs) under ``root`` (default:
    the job work dir). ``shared_total``: every marker carries the job's whole total (workers of one ``datasets.map``),
    so the total is their max, not their sum.

    The one implementation for every Job's ``completed_fraction`` (per-job copies missed the per-GPU fan-out).
    :return: fraction in [0, 1], or None if no usable progress yet.
    """
    import json
    import os
    from sisyphus import global_settings as gs

    import glob

    work = root or job._sis_path(gs.JOB_WORK_DIR)
    # One progress.json for a single worker; under the per-GPU fan-out each worker writes its own
    # in gpu<k>/, and the job's progress is their sum.
    # known limit: a shard that has not written its first marker (still loading) is missing from the sum, so the
    # fraction can read high until every worker has started
    paths = [p for name in names for p in sorted(glob.glob(os.path.join(work, name)))]
    done = total = 0
    for path in paths:
        try:
            with open(path) as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        n_done = int(d.get("done", 0) or 0)
        with contextlib.suppress(OSError):  # ticks from several processes (tick_progress) beside the marker
            n_done = max(n_done, os.path.getsize(os.path.splitext(path)[0] + ".ticks"))
        done += n_done
        t = int(d.get("total", 0) or 0)
        total = max(total, t) if shared_total else total + t
    if total <= 0:
        return None
    return max(0.0, min(1.0, done / total))


class RqmtUnhashed:
    """Mixin, listed before ``Job``: ``rqmt`` (how the job runs) never reaches its hash."""

    @classmethod
    def hash(cls, parsed_args):
        d = dict(parsed_args)
        d.pop("rqmt", None)
        return super().hash(d)


class MarkerProgress:
    """Mixin for a Job whose worker writes ``progress.json`` markers (``write_progress``): its ``completed_fraction`` is
    :func:`job_progress_fraction` over ``progress_markers`` (globs under the work dir, or under ``progress_root()``)."""

    progress_markers: ClassVar[tuple[str, ...]] = ("progress.json",)

    def progress_root(self) -> "str | None":
        """Where the markers are: None = the job work dir."""
        return None

    def completed_fraction(self):
        """Done / total over the worker markers; None before the first one."""
        return job_progress_fraction(self, self.progress_markers, root=self.progress_root())


def manifest_progress_fraction(manifest: str, done_glob: str, skip_suffix: str | None = None) -> "float | None":
    """Manager-side: the progress of a worker that turns each entry of the JSON list ``manifest`` into one file, as
    (files matching ``done_glob``, except those ending in ``skip_suffix``: a file in flight) / (entries). For workers
    that write no {done, total} marker but resume by file (``sft_voice_design.py gen``, ``sft_parler_voices.py``). None
    while the manifest is missing or empty. :return: fraction in [0, 1], or None
    """
    import glob
    import json
    import os

    try:
        with open(manifest) as f:
            total = len(json.load(f))
    except (OSError, ValueError, TypeError):
        return None
    if total <= 0:
        return None
    done = sum(1 for p in glob.glob(done_glob) if os.path.isfile(p) and not (skip_suffix and p.endswith(skip_suffix)))
    return max(0.0, min(1.0, done / total))


def last_jsonl_value(path: str, field: str):
    """Tail-read the last complete JSON line of a .jsonl file and return field.

    Cheap: only the file tail is read. Returns None if unavailable/unparseable.
    """
    import json
    import os

    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    if size == 0:
        return None
    with open(path, "rb") as f:
        f.seek(max(0, size - 4096))
        tail = f.read()
    for line in reversed(tail.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if field in obj:
            return obj[field]
    return None


# ---------------------------------------------------------------------------------------------------------------
# JSON files


def read_jsonl(path: str) -> list[dict]:
    """The rows of a JSON-lines file."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def resume_json(path: str, build):
    """A job's manifest: the one at ``path`` when it is complete (present and parseable: ``ensure_json`` writes it
    atomically, so parseable = complete), else ``build()`` written there by ``ensure_json``. A retry resumes from it
    without re-reading the inputs ``build`` reads; a cut or missing file is rebuilt, never reused."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):  # missing, truncated (pre-atomic writers) or not JSON
        pass
    obj = build()
    ensure_json(path, obj)
    return obj


def ensure_json(path: str, obj) -> bool:
    """``path`` holds exactly ``obj`` as JSON afterwards: kept when it already does, else written atomically (a temp
    file renamed over it), so an interrupted write never leaves a truncated file a retry would reuse. -> rewritten."""
    try:
        with open(path, encoding="utf-8") as f:
            if json.load(f) == json.loads(json.dumps(obj)):
                return False
    except (OSError, ValueError):  # missing, truncated or not JSON
        pass
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:  # a kill mid-write: the final name keeps what it had, the temp goes
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return True

"""Run every standalone guard (``check_*.py`` / ``test_*.py``) and report which pass, fail or time out.

A guard drives the real code (import or exec of its source), never a copy; helpers sit here, guards in topic dirs;
``full_duplex`` guards import ``i6_experiments.users.dorian_koch.speech_llm.tests._guardlib`` (``recipe`` on path).

The guards live in seven places (``ROOTS``) and run in three kinds of interpreter; ``guards_manifest.json`` (next to
this file) says for each guard how it runs:

* ``env``: ``login`` = the login node's ``python3``; ``setup`` = the setup's ``.venv`` (``CUDA_HOME=/usr``); ``module``
  = the setup ``.venv`` with ``PYTHONPATH=recipe``, run as ``-m speech_llm.full_duplex.<its dotted path>`` (a file
  without a ``__main__`` block under pytest instead); ``venv:<name>`` = the ``CreateVenv.<name>`` job venv (a packed one
  mounts itself), same ``PYTHONPATH``.
* ``pythonpath``: (``setup``) put ``recipe`` on ``PYTHONPATH`` as the other envs do.
* ``sisyphus``: (any non-login env) also put ``recipe/sisyphus`` on ``PYTHONPATH``, for a guard that imports recipe
  modules (``from sisyphus import tk``) without inserting the path itself.
* ``args``: extra argv (e.g. ``["--graph"]``); ``graph``: loads the recipe config (at most ``MAX_GRAPH_PARALLEL`` at
  once); ``shared_graph``: the config a ``setup`` graph guard loads, when it changes nothing before the load: it
  runs in a fork of one process that loaded it (``graph_server.py``), ~35 s less; ``gpu``: needs a GPU (skipped
  unless ``--gpu``); ``gpus``: how many (default 1; skipped unless ``--gpu N`` with N at least that, the run's own
  cards are what the guard sees); ``timeout`` (s).
* ``mutants``: the names the guard's ``--mutant <name>`` accepts (its argparse choices or ``MUTANTS`` table, copied
  from there, not invented); ``all_mutants``: it has a ``--mutants`` mode that runs all of them itself and passes when
  each is caught. Ignored by a normal run; ``--mutants`` runs only these: each ``--mutant <name>`` run must FAIL
  THROUGH A CHECK (``mutant_verdict``): exit 0 = ``survived``; 2 = an argparse usage error = a stale name, reported
  as ``error``, as is a run that died on a stale mutant text (``NOT_A_CATCH``) and any mutant of a guard pytest
  runs (pytest refuses ``--mutant`` with exit 4); exit nonzero whose output ends in an
  uncaught exception other than ``AssertionError`` (``TypeError``, ``ImportError``, ... from a changed signature)
  = ``crashed``: no check ran, so it is red like ``survived``; any other nonzero exit (an ``AssertionError``
  traceback, or the guard's own ``FAIL`` lines then ``sys.exit(1)`` / pytest failures) = ``caught``.

A guard with several modes (unit tests in a job venv, ``--graph`` in the setup venv) has a list of such specs.

A guard missing from the manifest is reported as ``unlisted`` (add it); a manifest entry without a file as ``missing``;
a ``venv:<name>`` guard whose venv is not built on this cluster as ``skip`` (with the reason; does not fail the run).
A ``<name>`` that no recipe file has as a string is a manifest error (a typo): the run is refused.
A run that leaves a new entry in the setup root fails (``STRAY``): a guard's cwd is the root, so it writes into its
own temp dir (``--jobs 1`` names the guard exactly).
Run from the setup root, never for long on the login node: ``--sbatch`` submits the same command as a CPU job.

    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/run_guards.py --list
    python3 .../run_guards.py --sbatch [--jobs 16]          # all CPU guards in one SLURM job, report in OUT_ROOT
    python3 .../run_guards.py --testnode --only haru lychee  # detached on a GPU test node, with --gpu 1 (log printed)
    python3 .../run_guards.py --only legacy_pins awaited     # name substrings, run here (short ones only)
    python3 .../run_guards.py --report                       # the newest report
    python3 .../run_guards.py --mutants --sbatch             # every declared mutant must make its guard fail

On a shared node (the GPU test nodes) a plain run sizes itself: workers and threads per guard from the cores this
process may really use (its cgroup's CPU quota, 4 cores on login25-g-1, not the 128 it sees; sized by the 128,
three guards at once starved and 19 of 113 timed out, 2026-12-11), and with ``--gpu N`` and no
``CUDA_VISIBLE_DEVICES`` the first N cards nobody uses. With ``--gpu``, each GPU guard gets its own card(s) of the
run's ``CUDA_VISIBLE_DEVICES`` while it runs (``CardPool``; a guard waits for a free card), never all of them: 8
real-model guards at once all loaded onto card 0 of a 4-card JSC node and 7 died of OOM (2026-12-19).
``--testnode [HOST]`` starts that run on a test node (``TEST_NODES``, the first that answers) detached from this
shell, so it survives the SSH call.

Standard library only (the login node's python3, 3.9).
"""

from __future__ import annotations

import argparse
import ast
import atexit
import contextlib
import concurrent.futures as cf
import datetime as dt
import fnmatch
import functools
import glob
import json
import os
import re
import resource
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "guards_manifest.json")
#: Guard directories, relative to the setup root.
ROOTS = (
    "recipe/i6_experiments/users/dorian_koch/speech_llm/tests/**/check_*.py",
    # the tests tree mirroring full_duplex/
    "recipe/speech_llm/full_duplex/tests/**/check_*.py",
    "recipe/speech_llm/full_duplex/tests/**/test_*.py",
)
#: the user's $HPCWORK: reports, compile cache, sbatch logs
HPCWORK = os.path.join("/hpcwork", os.environ.get("USER", "tt201262"))
OUT_ROOT = os.path.join(HPCWORK, "guard_runs")
#: The RZ GPU test nodes, tried in this order by ``--testnode``.
TEST_NODES = ("login23-g-1.hpc.itc.rwth-aachen.de", "login25-g-1.hpc.itc.rwth-aachen.de")
VENV_GLOB = "work/i6_experiments/users/dorian_koch/jobs/venv/CreateVenv.{name}/output/venv/bin/python"
DEFAULT_TIMEOUT = 900
#: Graph guards load the whole config (~35 s, a few GB each): at most this many at once.
MAX_GRAPH_PARALLEL = 4
#: Set by ``run`` from the CPUs this process may use and ``--jobs``.
THREADS_PER_GUARD = 1


def usable_cpus() -> int:
    """Cores this process may use: its CPU affinity, capped by the CPU quota (``cpu.max``) of its cgroup and every
    cgroup above it."""
    n = len(os.sched_getaffinity(0))
    try:
        with open("/proc/self/cgroup") as f:
            rel = next(ln.split(":", 2)[2].strip() for ln in f if ln.startswith("0::"))
    except (OSError, StopIteration):
        return n
    d = os.path.normpath("/sys/fs/cgroup/" + rel)
    while True:
        try:
            with open(os.path.join(d, "cpu.max")) as f:
                quota, period = f.read().split()
            if quota != "max":
                n = min(n, max(1, int(quota) // int(period)))
        except (OSError, ValueError):
            pass
        if d in ("/sys/fs/cgroup", "/") or not d.startswith("/sys/fs/cgroup"):  # also a path with '..' in it
            return n
        d = os.path.dirname(d)


def free_gpus() -> list:
    """Indices of the cards no process uses (< 1 GB used, compute mode Default, a readable utilisation: a card
    reporting ``[N/A]`` is unavailable)."""
    q = "--query-gpu=index,memory.used,compute_mode,utilization.gpu"
    try:
        out = subprocess.run(["nvidia-smi", q, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             check=False).stdout  # fmt: skip
    except OSError:
        return []
    free = []
    for line in out.strip().splitlines():
        idx, mem, mode, util = (x.strip() for x in line.split(","))
        if mode == "Default" and util.isdigit() and mem.isdigit() and int(mem) < 1000:
            free.append(idx)
    return free


class CardPool:
    """The run's cards, handed to one GPU guard at a time (``take`` blocks until enough are free)."""

    def __init__(self, cards: list):
        self.free = list(cards)
        self.cv = threading.Condition()

    def take(self, n: int) -> list:
        with self.cv:
            while len(self.free) < n:
                self.cv.wait()
            got, self.free = self.free[:n], self.free[n:]
            return got

    def give(self, cards: list) -> None:
        with self.cv:
            self.free += cards
            self.cv.notify_all()


#: set by ``run`` with ``--gpu`` and a known ``CUDA_VISIBLE_DEVICES``; None: GPU guards see every card (old behaviour)
CARDS = None


def shared_config(spec: dict) -> str | None:
    """The config whose graph server runs this guard (``shared_graph``); None for a mutant run (it may patch the code
    before the load) and the ``--mutants`` mode."""
    if spec.get("must_fail") or "--mutants" in spec.get("args", []):
        return None
    return spec.get("shared_graph")


class GraphServer:
    """``graph_server.py`` (in the guards' interpreter) loading ``configs`` in the background; ``run`` waits until it is
    ready. If it never got ready, a guard runs on its own (``run`` returns None). The server lives only as long as this
    process: it exits, killing its forks, when its stdin (a pipe from here) closes; ``close`` also kills the forks."""

    #: how long (s) a guard waits for the load (~35 s) before the server is given up
    LOAD_TIMEOUT = 600

    def __init__(self, argv: list, env: dict, root: str, configs: list):
        self.dir = tempfile.mkdtemp(prefix="guard_graph_")
        self.sock, self.ready, self.ok, self.log = os.path.join(self.dir, "s"), threading.Event(), False, []
        self.closed, self.was_ready, self.forks, self.lock = False, False, set(), threading.Lock()
        server = [argv[0], os.path.join(HERE, "graph_server.py"), self.sock, *configs]
        try:
            self.p = subprocess.Popen(server, cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, errors="replace")  # fmt: skip
        except OSError:
            shutil.rmtree(self.dir, ignore_errors=True)
            raise
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.p.stdout:
            if line.strip() == "ready":
                self.ok = self.was_ready = True
                self.ready.set()
            else:
                self.log = [*self.log, line][-50:]
        self.ok = False
        self.ready.set()
        if not self.closed:
            print("run_guards: the graph server ended:\n" + "".join(self.log))

    def run(self, argv: list, env: dict, timeout: float) -> tuple[int, str] | None:
        """Run a guard in a fork of the server. A server lost after its load (killed, interrupted) fails the guard:
        no rerun.

        :param argv: ``[python, path, *args]`` as for the guard's own process
        :param env: the guard's environment
        :param timeout: seconds before the fork (and every process it started) is killed
        :return: ``(returncode, output)``; None: the server never got ready, the guard runs on its own
        """
        if not self.ready.wait(self.LOAD_TIMEOUT):  # a stalled load: give up on the server
            self.p.kill()
            self.ready.wait()
        if not self.ok:
            return (1, "run_guards: the graph server ended before this guard ran\n") if self.was_ready else None
        fd, out = tempfile.mkstemp(prefix="out_", dir=self.dir)
        os.close(fd)
        pid = None
        try:
            with socket.socket(socket.AF_UNIX) as s:
                s.settimeout(timeout)
                s.connect(self.sock)
                f = s.makefile("rw")
                f.write(json.dumps({"argv": argv[1:], "env": env, "out": out}) + "\n")
                f.flush()
                pid = json.loads(f.readline())["pid"]
                with self.lock:
                    self.forks.add(pid)
                code = json.loads(f.readline())["code"]
        except (OSError, ValueError, KeyError) as e:  # socket.timeout is an OSError
            if pid is not None:
                with contextlib.suppress(OSError):
                    os.killpg(pid, signal.SIGKILL)
            if isinstance(e, socket.timeout):
                raise subprocess.TimeoutExpired(argv, timeout, output=_read_rm(out)) from None
            return 1, f"run_guards: the graph server ended while this guard ran ({e!r})\n" + _read_rm(out)
        finally:
            with self.lock:
                self.forks.discard(pid)
        return code, _read_rm(out)

    def close(self) -> None:
        """Stop the server and every fork still running (Ctrl-C included: a fork is in its own session)."""
        self.closed = True
        with contextlib.suppress(OSError):
            self.p.stdin.close()  # the server's signal to kill its forks and exit
        try:
            self.p.wait(5)
        except subprocess.TimeoutExpired:
            self.p.kill()
        with self.lock:
            for pid in self.forks:
                with contextlib.suppress(OSError):
                    os.killpg(pid, signal.SIGKILL)
        shutil.rmtree(self.dir, ignore_errors=True)


@contextlib.contextmanager
def graph_servers(todo: list[tuple[str, dict]], root: str):
    """``({config: server}, {config: why it failed})`` for the shared configs of ``todo``, one started server each; all
    closed on exit. A server that cannot start, or never gets ready by the end, is a failure: its guards ran on their
    own, and ``run`` reports it as an error (a silently cold suite would hide a broken server)."""
    servers, failed = {}, {}
    try:
        for p, s in todo:
            cfg = shared_config(s)
            if cfg and cfg not in servers and cfg not in failed:
                try:
                    servers[cfg] = GraphServer(*command(p, s, root), root, [cfg])
                except OSError as e:
                    failed[cfg] = repr(e)
        yield servers, failed
        failed.update({c: "".join(s.log) or "(no output)" for c, s in servers.items() if not s.was_ready})
    finally:
        for server in servers.values():
            server.close()


def _read_rm(path: str) -> str:
    with open(path, errors="replace") as f:
        text = f.read()
    os.unlink(path)
    return text


@functools.lru_cache(maxsize=None)
def slurm_stub_dir() -> str:
    """A dir of stubs for the SLURM commands that reach the controller, first on every guard's ``PATH``: tests never
    contact it. A stub logs the call to ``$GUARD_SLURM_LOG`` (``run_one`` then fails the guard) and exits 1."""
    stub = '#!/bin/sh\necho "$(basename "$0") $*" >> "${GUARD_SLURM_LOG:-/dev/null}"\nexit 1\n'
    d = tempfile.mkdtemp(prefix="guard_slurm_stubs_")
    atexit.register(shutil.rmtree, d, True)
    for name in ("squeue", "sbatch", "scontrol", "sacct", "scancel", "srun", "salloc", "sattach", "sinfo", "sprio",
                 "sshare", "sstat", "sreport", "strigger", "r_wlm_usage"):  # fmt: skip
        with open(os.path.join(d, name), "w") as f:
            f.write(stub)
        os.chmod(os.path.join(d, name), 0o755)
    return d


def setup_root() -> str:
    d = HERE
    while d != "/":
        if os.path.isdir(os.path.join(d, "recipe")) and os.path.isfile(os.path.join(d, "settings.py")):
            return d
        d = os.path.dirname(d)
    raise SystemExit("run_guards: no setup root above " + HERE)


def discover(root: str) -> list:
    out = []
    for pat in ROOTS:
        out += sorted(os.path.relpath(p, root) for p in glob.glob(os.path.join(root, pat), recursive=True))
    return out


def _load_json_no_dup_keys(path: str) -> dict:
    def _no_dups(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"{path}: duplicate JSON key {k!r}")
            out[k] = v
        return out

    with open(path) as f:
        return json.load(f, object_pairs_hook=_no_dups)


def load_manifest() -> dict:
    return _load_json_no_dup_keys(MANIFEST)


def cluster_paths(root: str) -> dict:
    """``settings.py``'s ``CLUSTER_PATHS``: the cluster's locations the code reads from the environment. Sisyphus jobs
    get them from ``settings.py`` itself; a guard run here would not (``KeyError: 'SPEECH_LLM_VOICE_BANK'``)."""
    with open(os.path.join(root, "settings.py")) as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "CLUSTER_PATHS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit("run_guards: no CLUSTER_PATHS in settings.py")


def venv_name(spec: dict) -> str | None:
    """The job venv a ``venv:<name>`` guard runs in, else None."""
    kind, sep, name = spec["env"].partition(":")
    return name if kind == "venv" and sep else None


def command(path: str, spec: dict, root: str):
    """(argv, env) of one guard."""
    env = dict(cluster_paths(root), **os.environ)  # a value already in the environment wins, as in settings.py
    job = os.environ.get("SLURM_JOB_ID")
    if job:  # without SLURM_JOB_ID the squashfs venv mounts node-wide: another job ending kills it (ENOTCONN, SIGBUS)
        env.setdefault("SQSH_VENV_MOUNT_BASE", os.path.join(os.environ.get("TMPDIR") or "/tmp", f"sqsh-venv-job{job}"))
    env = {k: v for k, v in env.items() if not k.startswith(("SLURM_", "SBATCH_"))}
    env["PATH"] = slurm_stub_dir() + os.pathsep + env.get("PATH", "")
    env.update(CUDA_HOME="/usr", HF_HUB_OFFLINE="1")
    if "SPEECH_LLM_HF_HOME" in env:  # offline hf_hub_download reads HF_HOME (unset in a JSC batch job: ~/.cache misses)
        env.setdefault("HF_HOME", env["SPEECH_LLM_HF_HOME"])
    if not spec.get("gpu"):  # a CPU spec runs on the CPU on a GPU host too (its GPU run is a gpu spec of its own)
        env["CUDA_VISIBLE_DEVICES"] = ""
    # Torch starts one thread per core in every guard; 16 guards at once then thrash. Share the cores out.
    threads = str(THREADS_PER_GUARD)
    env.update(OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads)
    # inductor's per-process startup costs, ~15-30 s a compiling guard: the CPU vector-ISA probe (a test lib built
    # and loaded by a child that imports torch) and the pool of compile workers (each imports torch)
    env.setdefault("TORCHINDUCTOR_VEC_ISA_OK", "1")
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    if os.path.isdir(HPCWORK):  # compiled kernels kept across runs (a node's /tmp starts empty): 4x on a hit
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(HPCWORK, "guard_cache", "inductor"))
        env.setdefault("TRITON_CACHE_DIR", os.path.join(HPCWORK, "guard_cache", "triton"))
    fd = os.path.join(root, "recipe/speech_llm/full_duplex")
    kind = spec["env"]
    args = list(spec.get("args", []))
    if kind == "login":
        return ["python3", path, *args], env
    setup_py = os.path.join(root, ".venv/bin/python")
    if spec.get("sisyphus"):
        env["PYTHONPATH"] = os.path.join(root, "recipe/sisyphus") + (
            ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
    pythonpath = os.path.join(root, "recipe") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if kind == "setup":
        if spec.get("pythonpath"):  # a setup-venv guard that imports speech_llm.full_duplex modules
            env["PYTHONPATH"] = pythonpath
        return [setup_py, path, *args], env
    env["PYTHONPATH"] = pythonpath
    if kind == "module":
        with open(os.path.join(root, path)) as f:
            has_main = "__main__" in f.read()
        if not has_main:  # pytest-style: run as a module it would exit 0 without testing anything
            return [setup_py, "-m", "pytest", "-q", "-p", "no:cacheprovider", path, *args], env
        rel = os.path.splitext(os.path.relpath(os.path.join(root, path), fd))[0]
        mod = "speech_llm.full_duplex." + rel.replace(os.sep, ".")
        return [setup_py, "-m", mod, *args], env
    if venv_name(spec) is not None:
        py = os.path.join(root, VENV_GLOB.format(name=venv_name(spec)))
        return [py, path, *args], env
    raise ValueError(f"{path}: unknown env {kind!r}")


def mutant_runs(todo: list) -> list:
    """The (path, spec) runs of the declared mutants of ``todo``'s guards: ``--mutant <name>`` must fail."""
    runs = []
    for path, spec in todo:
        args = spec.get("args", [])
        runs += [(path, dict(spec, args=[*args, "--mutant", name], must_fail=True)) for name in spec.get("mutants", [])]
        if spec.get("all_mutants"):
            runs.append((path, dict(spec, args=[*args, "--mutants"])))
    return runs


def unbuilt_venv(spec: dict, root: str):
    """The name of the job venv a ``venv:<name>`` guard needs when it is not built here (another cluster builds only
    the venvs its jobs need, e.g. JSC's aarch64 ones), else None."""
    name = venv_name(spec)
    if name is None:
        return None
    py = os.path.join(root, VENV_GLOB.format(name=name))
    job = py.split("/output/")[0]  # a cleaned-up finished job keeps finished.tar.gz instead of finished
    done = any(os.path.exists(os.path.join(job, f)) for f in ("finished", "finished.tar.gz"))
    return None if os.path.exists(py) and done else name


#: a mutant run that dies with one of these never ran the mutated code: a stale mutant text (``source_mutant``; an
#: import error can be a mutant's own catch, e.g. check_evalstats_cli's ``selfplay_import``, so it is not listed)
NOT_A_CATCH = ("is not in its body exactly once",)


def mutant_verdict(returncode: int, output: str) -> str:
    """``caught`` / ``survived`` / ``error`` / ``crashed`` of one ``--mutant`` run (see the module docstring)."""
    if returncode == 0:
        return "survived"
    if returncode < 0:
        return "crashed"
    if returncode == 2 or any(s in output for s in NOT_A_CATCH):
        return "error"
    lines = [ln for ln in output.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    m = re.match(r"^([A-Za-z_][\w.]*)(: .*)?$", last)  # a traceback ends with its exception line, at column 0
    # ... under an indented traceback line (or a chaining header): a log line like "deadline: ..." is no exception
    prev = lines[-2] if len(lines) > 1 else ""
    tb_end = m and any(ln.startswith("Traceback (most recent call last):") for ln in lines) and (
        prev[:1].isspace() or prev.startswith(("Traceback (most recent", "During handling", "The above exception"))
    )
    if tb_end and not m.group(1).endswith("AssertionError"):
        return "crashed"
    return "caught"


def label(path: str, spec: dict) -> str:
    """A guard run's name in the reports: its path and arguments."""
    return " ".join([path, *spec.get("args", [])])


def recent_reports(out: str) -> list[str]:
    """The run reports in ``out``, oldest first (by mtime: the pid in the name does not sort)."""
    return sorted(glob.glob(os.path.join(out, "guards_*.json")), key=os.path.getmtime)


def run_alone(argv: list, root: str, env: dict, timeout: float) -> tuple[int, str]:
    """``argv`` in its own process: ``(returncode, output)``, as ``GraphServer.run`` gives them for a fork."""
    p = subprocess.run(argv, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       timeout=timeout, errors="replace", check=False)  # fmt: skip
    return p.returncode, p.stdout


def run_one(path: str, spec: dict, root: str, servers: dict | None = None) -> dict:
    """One guard run's result row; a ``shared_graph`` guard in a fork of ``servers[<its config>]`` when there is one."""
    guard = label(path, spec)
    venv = unbuilt_venv(spec, root)
    if venv:
        return {"guard": guard, "status": "skip", "seconds": 0.0, "env": spec["env"],
                "tail": f"venv {venv} is not built on this cluster (no finished CreateVenv.{venv})"}  # fmt: skip
    argv, env = command(path, spec, root)
    if spec.get("must_fail") and argv[1:3] == ["-m", "pytest"]:  # pytest exits 4 on --mutant: read as caught
        return {"guard": guard, "status": "error", "seconds": 0.0, "env": spec["env"],
                "tail": "a guard run by pytest takes no --mutant: give it a __main__ that parses one"}  # fmt: skip
    cards = CARDS.take(spec.get("gpus", 1)) if spec.get("gpu") and CARDS is not None else None
    if cards is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(cards)
    fd, log = tempfile.mkstemp(prefix="guard_slurm_", suffix=".log")
    os.close(fd)
    env["GUARD_SLURM_LOG"] = log
    t0 = time.time()
    timeout = spec.get("timeout", DEFAULT_TIMEOUT)
    try:
        server = (servers or {}).get(shared_config(spec))
        res = server.run(argv, env, timeout) if server is not None else None  # both raise TimeoutExpired
        code, out = res if res is not None else run_alone(argv, root, env, timeout)
        status = mutant_verdict(code, out) if spec.get("must_fail") else "pass" if code == 0 else "fail"
        tail = out[-3000:]
    except subprocess.TimeoutExpired as e:
        status = "timeout"
        # TimeoutExpired carries bytes even under text=True: decode, or a timed-out guard's output is lost
        out = [x.decode("utf8", "replace") if isinstance(x, bytes) else (x or "") for x in (e.stdout, e.stderr)]
        tail = "".join(out)[-3000:]
    except OSError as e:  # e.g. a missing interpreter
        status, tail = "error", repr(e)
    finally:
        if cards is not None:
            CARDS.give(cards)
        with open(log) as f:
            called = f.read().split("\n")[:-1]
        os.unlink(log)
    if called:
        status = "error" if spec.get("must_fail") else "fail"
        tail = f"ran SLURM commands (tests never contact the controller): {called[:5]}\n" + tail
    return {"guard": guard, "status": status, "seconds": round(time.time() - t0, 1), "env": spec["env"], "tail": tail}


def recipe_literals(root: str) -> set[str]:
    """The quoted words of our non-test recipe files: every ``CreateVenv`` name is one, however it reaches the call."""
    patterns = (
        "recipe/i6_experiments/users/dorian_koch/**/*.py",
        "recipe/speech_llm/full_duplex/sis_recipe/doriank/**/*.py",
    )
    words = set()
    for path in (p for pattern in patterns for p in glob.glob(os.path.join(root, pattern), recursive=True)):
        if "/tests/" not in path[len(root) :]:
            with open(path) as f:
                words.update(re.findall(r"""["']([\w.-]+)["']""", f.read()))
    return words


def manifest_venvs(manifest: dict) -> set[str]:
    """The job venvs the manifest's guards run in."""
    specs = (s for v in manifest.values() for s in (v if isinstance(v, list) else [v]))
    return {venv_name(s) for s in specs} - {None}


def select(root: str, manifest: dict, only, gpu: int):
    """``(todo, gpu_skipped, unlisted, missing)`` for a run; raises ``SystemExit`` on a manifest error."""
    found = discover(root)
    specs = [(p, s) for p, v in manifest.items() for s in (v if isinstance(v, list) else [v])]
    bad = [p for p, s in specs if "--mutant" in s.get("args", [])]
    if bad:  # a mutant exits nonzero when caught: as a plain run it always FAILs; declare it under "mutants"
        raise SystemExit(f"run_guards: plain entries with --mutant in args (use the entry's \"mutants\" list): {bad}")
    venvs = manifest_venvs(manifest)
    unknown = sorted(venvs - recipe_literals(root)) if venvs else []
    if unknown:  # would otherwise read as "not built here": a skip that stays green
        raise SystemExit(f"run_guards: guards_manifest.json names venvs no recipe file mentions: {unknown}")
    unlisted = [p for p in found if p not in manifest]
    missing = [p for p in manifest if p not in found]
    todo = [
        (p, s)
        for p in found
        if p in manifest
        for s in (manifest[p] if isinstance(manifest[p], list) else [manifest[p]])
    ]
    if only:
        todo = [(p, s) for p, s in todo if any(o in p for o in only)]
    have = int(gpu or 0)  # --gpu [N]: N cards (a bare --gpu is one)

    def runnable(s: dict) -> bool:
        return not s.get("gpu") or have >= s.get("gpus", 1)

    skipped = [p for p, s in todo if not runnable(s)]
    todo = [(p, s) for p, s in todo if runnable(s)]
    return todo, skipped, unlisted, missing


def longest_first(todo: list[tuple[str, dict]], out: str) -> list[tuple[str, dict]]:
    """``todo`` by the guards' last measured seconds (the newest of the recent reports in ``out``), longest first;
    a guard with no time yet first of all: the wall is the slowest guard's, so it must not start last."""
    secs = {}
    for f in recent_reports(out)[-20:]:
        with contextlib.suppress(OSError, ValueError), open(f) as fh:
            secs.update({r["guard"]: r["seconds"] for r in json.load(fh)["results"] if r["status"] != "skip"})
    return sorted(todo, key=lambda t: -secs.get(label(*t), float("inf")))


#: setup-root names that may appear during a run: caches, and what the steward, manager and other sessions write
ROOT_MAY_APPEAR = ("__pycache__", ".ruff_cache", ".pytest_cache", ".nfs*", ".history.*", "steward_*", "AWAITED.jsonl*",
                   "RESULTS*", "WORKSYNC_ACTIVE", "worksync_*", "output", "alias", "log")  # fmt: skip


def new_root_entries(root: str, seen: set) -> list[str]:
    """The setup root's entries not in ``seen`` (and not ``ROOT_MAY_APPEAR``), which it then adds to ``seen``."""
    new = sorted(n for n in set(os.listdir(root)) - seen if not any(fnmatch.fnmatch(n, p) for p in ROOT_MAY_APPEAR))
    seen.update(new)
    return new


def run(root: str, args) -> int:
    """Run the selected guards, write and print the report; the exit code."""
    global THREADS_PER_GUARD, CARDS
    # inherited by every guard: one that aborts (a mutant's catch) leaves no core file in the setup root
    resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    cpus = usable_cpus()
    if args.jobs is None:
        args.jobs = min(16, cpus)
    THREADS_PER_GUARD = max(1, cpus // args.jobs)
    if args.gpu and "CUDA_VISIBLE_DEVICES" not in os.environ:  # a SLURM job sets it; a shared node: pick idle cards
        free = free_gpus()
        if len(free) < args.gpu:
            raise SystemExit(f"run_guards: --gpu {args.gpu}, but the idle cards here are {free}")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(free[: args.gpu])
    visible = [c.strip() for c in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if c.strip()]
    if args.gpu and visible and len(visible) < args.gpu:
        raise SystemExit(
            f"run_guards: --gpu {args.gpu}, but CUDA_VISIBLE_DEVICES exposes only {len(visible)} card(s): {visible}"
        )
    CARDS = CardPool(visible) if args.gpu and visible else None
    manifest = load_manifest()
    todo, skipped, unlisted, missing = select(root, manifest, args.only, args.gpu)
    if args.mutants:
        todo = mutant_runs(todo)
    todo = longest_first(todo, args.out)
    graph = [t for t in todo if t[1].get("graph")]
    rest = [t for t in todo if t not in graph]
    print(f"run_guards: {len(todo)} to run ({len(graph)} graph), {len(skipped)} GPU skipped, {len(unlisted)} unlisted, "
          f"{len(missing)} missing; {args.jobs} workers x {THREADS_PER_GUARD} threads ({cpus} cores), "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}", flush=True)  # fmt: skip
    results, strays = [], []
    seen = set(os.listdir(root))
    t0 = time.time()
    with graph_servers(todo, root) as (servers, failed):  # noqa: SIM117 (one with: parenthesized needs 3.10, not 3.9)
        with cf.ThreadPoolExecutor(args.jobs) as pool, cf.ThreadPoolExecutor(MAX_GRAPH_PARALLEL) as gpool:
            futs = [pool.submit(run_one, p, s, root, servers) for p, s in rest] + [
                gpool.submit(run_one, p, s, root, servers) for p, s in graph
            ]
            for f in cf.as_completed(futs):
                r = f.result()
                results.append(r)
                print(f"  {r['status']:7s} {r['seconds']:7.1f}s  {r['guard']}", flush=True)
                # first seen when this guard ended: it, or one still running, wrote it
                strays += [{"name": n, "after": r["guard"]} for n in new_root_entries(root, seen)]
    results += [{"guard": f"graph_server {c}", "status": "error", "seconds": 0.0, "env": "setup", "tail": why[-3000:]}
                for c, why in failed.items()]  # fmt: skip
    results.sort(key=lambda r: r["guard"])
    # a running guard's own temp dir may have been seen and is gone again
    strays = [s for s in strays if os.path.lexists(os.path.join(root, s["name"]))]
    report = {
        "at": dt.datetime.now().isoformat(timespec="seconds"),
        "host": os.uname().nodename,
        "wall_s": round(time.time() - t0, 1),
        "results": results,
        "skipped_gpu": skipped,
        "unlisted": unlisted,
        "missing": missing,
        "strays": strays,
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"guards_{report['at'].replace(':', '')}-{os.getpid()}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=1)
    print_report(report, path)
    return exit_code(results, unlisted, missing, args.strict, strays)


def exit_code(results: list, unlisted: list, missing: list, strict: bool = False, strays: tuple = ()) -> int:
    """0 when every guard passed (or was caught). A ``skip`` (venv not built here: normal on JSC, which builds fewer
    venvs) passes unless ``strict``; then it fails, so a cluster that must have every venv (RZ) cannot go green with
    unchecked guards: ``--strict``. The report always counts the skips."""
    ok = ("pass", "caught") if strict else ("pass", "caught", "skip")
    return 0 if all(r["status"] in ok for r in results) and not unlisted and not missing and not strays else 1


def print_report(report: dict, path: str = "") -> None:
    res = report["results"]
    by = {}
    for r in res:
        by.setdefault(r["status"], []).append(r)
    cpu = sum(r["seconds"] for r in res)
    print(f"\nguard run {report['at']} on {report['host']}: wall {report['wall_s']:.0f}s, summed {cpu:.0f}s  {path}")
    print("  " + ", ".join(f"{k} {len(v)}" for k, v in sorted(by.items())) +
          f", GPU skipped {len(report['skipped_gpu'])}, unlisted {len(report['unlisted'])}, missing "
          f"{len(report['missing'])}")  # fmt: skip
    if by.get("skip"):
        print(f"  NOT CHECKED: {len(by['skip'])} guard(s) skipped, venv not built here (--strict makes this a failure)")
    for k in ("fail", "survived", "crashed", "timeout", "error", "skip"):
        for r in by.get(k, []):
            last = [ln for ln in r["tail"].strip().splitlines() if ln.strip()][-1:] or [""]
            print(f"  {k.upper():7s} {r['guard']} ({r['env']}, {r['seconds']:.0f}s): {last[0][:160]}")
    for p in report["unlisted"]:
        print(f"  UNLISTED {p}: add it to guards_manifest.json")
    for p in report["missing"]:
        print(f"  MISSING  {p}: in the manifest, no such file")
    for s in report.get("strays", []):
        print(f"  STRAY    {s['name']}: written into the setup root (first seen after {s['after']})")
    slow = sorted(res, key=lambda r: -r["seconds"])[:5]
    print("  slowest: " + ", ".join(f"{os.path.basename(r['guard'].split()[0])} {r['seconds']:.0f}s" for r in slow))


def sbatch(root: str, args) -> int:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"  # two calls in one second: two logs
    d = os.path.join(HPCWORK, "sbatch", "guards")
    os.makedirs(d, exist_ok=True)
    me = os.path.relpath(os.path.abspath(__file__), root)
    only = (" --only " + " ".join(args.only)) if args.only else ""
    only += " --mutants" if args.mutants else ""
    script = os.path.join(d, f"guards_{stamp}.sh")
    with open(script, "w") as f:
        f.write(f"""#!/bin/bash
#SBATCH --job-name=run_guards
#SBATCH --cpus-per-task={args.jobs or 16}
#SBATCH --mem={args.mem}G
#SBATCH --time={args.time}
#SBATCH --output={d}/guards_{stamp}.log
set -u
cd {root}
python3 {me} --jobs {args.jobs or 16} --out {args.out}{only}{" --strict" if args.strict else ""}
""")
    out = subprocess.run(["sbatch", script], capture_output=True, text=True, check=False)
    print(out.stdout.strip() or out.stderr.strip())
    print(f"log: {d}/guards_{stamp}.log; report: {args.out}/guards_<time>.json (--report)")
    return out.returncode


def testnode(root: str, args) -> int:
    """Start this run (``--gpu`` default 1) on a GPU test node, detached; print where its log goes."""
    nodes = TEST_NODES if args.testnode == "auto" else (args.testnode,)
    ok = lambda n: subprocess.run(["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", n, "true"],  # noqa: E731
                                  capture_output=True, check=False).returncode == 0  # fmt: skip
    node = next((n for n in nodes if ok(n)), None)
    if node is None:
        print(f"run_guards: no test node answers ({', '.join(nodes)})")
        return 1
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"  # two calls in one second: two logs
    d = os.path.join(HPCWORK, "sbatch", "guards")
    os.makedirs(d, exist_ok=True)
    log = os.path.join(d, f"guards_{stamp}_{node.split('.')[0]}.log")
    argv = ["--gpu", str(args.gpu or 1), "--out", args.out]
    argv += ["--jobs", str(args.jobs)] if args.jobs else []
    argv += ["--only", *args.only] if args.only else []
    argv += ["--mutants"] if args.mutants else []
    argv += ["--strict"] if args.strict else []
    me = os.path.relpath(os.path.abspath(__file__), root)
    cmd = f"cd {shlex.quote(root)} && nohup python3 {me} {shlex.join(argv)} > {log} 2>&1 < /dev/null &"
    res = subprocess.run(["ssh", node, cmd], check=False)
    print(f"run_guards on {node}: log {log}; report: {args.out}/guards_<time>.json (--report)")
    return res.returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="the guards and how each runs")
    ap.add_argument("--report", action="store_true", help="print the newest report")
    ap.add_argument("--sbatch", action="store_true", help="submit the run as a CPU SLURM job")
    ap.add_argument("--strict", action="store_true",
                    help="a guard skipped for an unbuilt venv fails the run (default: reported, exit 0)")  # fmt: skip
    ap.add_argument("--mutants", action="store_true", help="run only the declared mutants (each must fail)")
    ap.add_argument("--only", nargs="+", help="guards whose path contains any of these")
    ap.add_argument("--gpu", nargs="?", type=int, const=1, default=0, metavar="N",
                    help="also run gpu guards needing <= N cards (default 1; the host must have them)")  # fmt: skip
    ap.add_argument("--jobs", type=int, default=None, help="workers (default: min(16, usable cores); --sbatch 16)")
    ap.add_argument("--mem", type=int, default=96, help="GB, --sbatch")
    ap.add_argument("--time", default="3:00:00", help="--sbatch")
    ap.add_argument("--out", default=OUT_ROOT)
    ap.add_argument("--testnode", nargs="?", const="auto", metavar="HOST",
                    help="run detached on a GPU test node (default: the first of TEST_NODES that answers)")  # fmt: skip
    args = ap.parse_args(argv)
    root = setup_root()
    if args.list:
        manifest = load_manifest()
        todo, _skipped, unlisted, missing = select(root, manifest, args.only, 99)
        for p, s in todo:
            cards = f"{s.get('gpus', 1)}gpu" if s.get("gpu") else ""
            print(f"{s['env']:30s} {cards:5s} {' '.join(s.get('args', [])):10s} {p}")
        for p in unlisted:
            print(f"{'UNLISTED':30s}     {'':10s} {p}")
        for p in missing:
            print(f"{'MISSING':30s}     {'':10s} {p}")
        return 0
    if args.report:
        runs = recent_reports(args.out)
        if not runs:
            print("no guard run yet")
            return 1
        with open(runs[-1]) as f:
            print_report(json.load(f), runs[-1])
        return 0
    if args.sbatch:
        return sbatch(root, args)
    if args.testnode:
        return testnode(root, args)
    return run(root, args)


if __name__ == "__main__":
    raise SystemExit(main())

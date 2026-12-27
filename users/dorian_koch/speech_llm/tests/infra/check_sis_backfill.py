"""Guard: ``misc/sis_backfill.py`` (slot backfill) against a fake SLURM and a fake ``sis worker`` (CPU, ~1 min).

The fake ``squeue`` / ``scontrol`` / ``scancel`` / ``nvidia-smi`` share one JSON state file and log every call; the fake
``sis worker`` does what Sisyphus' worker does for the backfill: reads its task id and engine log name from
``SLURM_ARRAY_TASK_ID`` / ``SLURM_JOB_NAME`` / ``SLURM_ARRAY_JOB_ID``, writes ``usage.<task>.<id>``, hard-links
``log.<task>.<id>`` to the engine log, then ``finished`` / ``error`` per a behaviour file. Verifies:
  1. A fitting pending job is held, run in the slot (its env, its engine log), its copy cancelled only after its
     usage file is fresh (the manager never sees it RUNNABLE), ledger start/end, lock removed.
  2. Every misfit is skipped without a hold (time, account, gres, foreign sbatch option, features, excluded node,
     held/dependency reason, not a sis script, task already finished) and the pass ends at once (no polling).
  3. No backfill (no squeue at all) when the slot's task failed, too little time is left, ``DISABLED`` exists,
     the GPUs are busy, or the job dir is not under the setup's ``work/``; ``run`` keeps the task's exit code;
     inside a stolen job ``run`` just execs.
  4. Hold race (job started; or hold "succeeded" yet it runs) -> next candidate, the started job never released or
     run twice; a foreign lock -> next candidate.
  5. Stolen task errors -> copy cancelled, slot stops; dies before writing -> copy released (runs normally later).
  6. Past its declared limit -> killed, copy cancelled; a ``cancel`` request kills it.
  7. A held copy that can't be cancelled keeps its lock; ``sweep`` cancels it once the slot is gone.
     ``sweep``: a dead slot's lock -> release (nothing written) or scancel (written); alive slot, young lock,
     other user's lock untouched.
  8. A pending array range (one record, ``ArrayTaskId=1-10``): its element runs as its own task id.
  9. Parsers on real ``scontrol`` / ``squeue`` text: submit line, batch script, and whole captured job, node and
     squeue lines through ``_scontrol_job``, ``_slot``, ``_misfit``, ``_pending``.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time

_HERE = Path(__file__).resolve()
_MOD = _HERE.parents[3] / "misc" / "sis_backfill.py"

#: ``--mutant <name>``: one change to the module (old text, new text); each must make a check FAIL
MUTANTS = {
    "cancel_before_usage": (
        'return os.path.getmtime(files["usage"]) >= since - 2 and os.path.isfile(files["log"])',
        "return True",
    ),
    "never_cancel": ("if _wrote_since(job_dir, task, task_id, since):", "if False:"),
    "no_deadline": ("if time.time() > deadline:", "if False:"),
    "ignore_task_rc": ("if rc == 0 and not _stop_requested:", "if not _stop_requested:"),
    "hold_unchecked": ('if rc_q == 0 and out.startswith("PENDING|JobHeld") and not _stop_requested:', "if True:"),
    "sweep_alive_slot": ("for lock in locks if lock.slot not in alive)", "for lock in locks)"),
    "features_ignored": ('if feats not in ("(null)", "") and (', "if False and ("),
    "options_ignored": ("if bad is not None:", "if False:"),
    "rerun_finished_task": ("if _task_finished(parsed[0], parsed[1], int(tid)):", "if False:"),
    "continue_after_error": ("if stolen_rc != 0:", "if False:"),
    "outside_setup": ("if not _in_setup(job_dir) or _disabled()", "if _disabled()"),
    "unlock_unconfirmed_hold": ("    if _settle(c, since)[0]:\n        _unlock", "    if True:\n        _unlock"),
    "range_rejected": ("or not _in_task_ids(int(tid), f)", 'or f.get("ArrayTaskId") != tid'),
    "kill_busy_wait": ("            time.sleep(0.5)\n", "            pass\n"),
    "copy_gone_on_any_listing": ("if rc2 != 0 or job_id in listing.split():", "if rc2 != 0:"),
    "kill_leader_only": ("if p.returncode is not None and not _group_alive(p.pid):", "if p.returncode is not None:"),
    "other_setup_taken": ("    if not _in_setup(parsed[0]):\n", "    if False:\n"),
    "hold_failure_unlocks": (
        "    if rc != 0:  # refused, or applied with the reply lost: undo whatever happened; the lock goes once "
        "confirmed\n        if _settle(c, since)[0]:",
        "    if rc != 0:\n        if True:",
    ),
    "sweep_stale_snapshot": ("        if _read_lock(lock.path) != lock:\n            return False", "        pass"),
    "sweep_claim_ignored": ("        return False\n    try:\n        if _read_lock", "    try:\n        if _read_lock"),
    "ledger_copy_fixed": (
        "_usage_fresh(c, since):\n            copy_done, what = _settle(c, since)\n",
        '_usage_fresh(c, since):\n            copy_done, what = _settle(c, since)[0], "cancelled copy"\n',
    ),
    "submitline_until_stderr": ('" SubmitLine=(.*?) WorkDir="', '" SubmitLine=(.*?) StdErr="'),
    "gpu_query_whole_node": ('    query += ["-i", ours]\n', ""),
    "drop_unresolved_lock": (
        "        if copy_done:\n            _unlock(lock_path)",
        "        if True:\n            _unlock(lock_path)",
    ),
}

_FAKE = r"""
import json, os, sys, time
state_path = os.environ["FAKE_SLURM_STATE"]
def load():
    with open(state_path) as f:
        return json.load(f)
def save(s):
    tmp = state_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(s, f)
    os.replace(tmp, state_path)
prog = os.path.basename(sys.argv[0]); args = sys.argv[1:]
s = load()
s["calls"].append([time.time(), prog] + args)
save(s)
jobs = s["jobs"]
def job(jid):
    return jobs.get(jid) or next((j for j in jobs.values() if j.get("JobId") == jid), None)
if prog == "nvidia-smi":  # gpu_procs: {GPU index: "pid\\n..."} of the whole node; -i selects GPUs, as the real one
    procs = s.get("gpu_procs", {})
    wanted = args[args.index("-i") + 1].split(",") if "-i" in args else list(procs)
    print("".join(procs.get(i, "") for i in wanted), end="")
    sys.exit(0)
if prog == "scancel":
    if s.get("scancel_fails"):
        sys.exit(1)
    if args[0] in jobs:
        del jobs[args[0]]
        s["cancelled"].append([time.time(), args[0]])
    save(s); sys.exit(0)
if prog == "squeue":
    fmt = args[args.index("-o") + 1]
    sel = list(jobs.items())
    if "-j" in args:
        jid = args[args.index("-j") + 1]
        if jid in s.get("squeue_j_fails", []):  # a scheduler timeout for this one query
            sys.exit(1)
        if jid not in jobs:
            print("slurm_load_jobs error: Invalid job id specified", file=sys.stderr); sys.exit(1)
        sel = [(jid, jobs[jid])]
    if "-t" in args:
        sel = [(k, j) for k, j in sel if j["JobState"] == args[args.index("-t") + 1].replace("PD", "PENDING")]
    for jid, j in sel:
        reason = "JobHeldUser" if j.get("held") else j["Reason"]
        if fmt == "%T": print(j["JobState"])
        elif fmt == "%T|%r": print(f'{j["JobState"]}|{reason}')
        elif fmt == "%i %A": print(f'{jid} {j.get("JobId", jid)}')
        elif fmt == "%i": print(jid)
        else:
            print("|".join([jid, j["Partition"], j["TimeLimit"], j["NumNodes"], j["NumCPUs"], j["MinMemoryNode"],
                            j["TresPerNode"], reason, j["SubmitTime"], j["Account"]]))
    sys.exit(0)
if prog == "scontrol":
    if args[:2] == ["show", "hostnames"]:
        print("\n".join(args[2].split(","))); sys.exit(0)
    if args[:2] == ["show", "node"]:
        n = s["node"]; print(f'NodeName={n["name"]} AvailableFeatures={n["features"]} Gres={n["gres"]}'); sys.exit(0)
    if args[:2] == ["show", "job"]:
        j = job(args[-1])
        if j is None: sys.exit(1)
        reason = "JobHeldUser" if j.get("held") else j["Reason"]
        keys = ["JobId", "JobName", "JobState", "Reason", "Dependency", "TimeLimit", "Partition", "Account", "NumNodes",
                "NumCPUs", "MinMemoryNode", "TresPerNode", "Features", "ExcNodeList", "ReqNodeList", "Licenses",
                "Exclusive", "ArrayJobId", "ArrayTaskId", "EndTime", "NodeList"]
        parts = []
        for k in keys:
            v = reason if k == "Reason" else j.get(k)
            if v is not None: parts.append(f"{k}={v}")
        parts.append(f'SubmitLine={j["SubmitLine"]}'); parts.append(f'WorkDir={j["WorkDir"]}')
        parts.append(f'StdOut={j["StdOut"]}')
        print(" ".join(parts)); sys.exit(0)
    if args[:2] == ["write", "batch_script"]:
        print(jobs[args[2]]["script"], end=""); sys.exit(0)
    if args[0] in ("hold", "release"):
        j = job(args[1])
        if args[0] == "hold" and j is not None and j.get("hold_reply_lost"):  # applied, but the caller sees rc 1
            j["held"] = True; save(s); sys.exit(1)
        if args[0] == "hold" and j is not None and j.get("start_after_hold"):  # hold "worked", SLURM started it anyway
            j["JobState"] = "RUNNING"; save(s); sys.exit(0)
        if args[0] == "hold" and j is not None and j.get("start_on_hold"):
            j["JobState"] = "RUNNING"; save(s)
            print("Job is no longer pending execution", file=sys.stderr); sys.exit(1)
        if j is not None and j["JobState"] == "RUNNING":  # real SLURM 26: rc 0, no effect on the running job
            sys.exit(0)
        if j is None or j["JobState"] != "PENDING": sys.exit(1)
        j["held"] = args[0] == "hold"
        s[args[0] + "s"].append([time.time(), args[1]])
        save(s); sys.exit(0)
sys.exit(2)
"""

_FAKE_SIS = r"""
import json, os, sys, time
a = sys.argv[1:]
assert a[0] == "worker", a
rest = a[1:]
if rest[0] == "--engine": rest = rest[2:]
job_dir, task = rest[0], rest[1]
tid = int(os.environ["SLURM_ARRAY_TASK_ID"])
beh = json.load(open(os.path.join(job_dir, "behaviour.json")))
if beh.get("die_silently"): sys.exit(3)
time.sleep(beh.get("startup", 0))  # loading job.save on a slow filesystem: nothing written yet
with open(os.path.join(job_dir, "env.json"), "w") as f:
    json.dump({k: v for k, v in os.environ.items() if k.startswith(("SLURM", "SIS_", "TMPDIR"))}, f)
usage = os.path.join(job_dir, f"usage.{task}.{tid}")
open(usage, "w").write("{}")
with open(os.path.join(job_dir, "usage_first"), "w") as f: f.write(str(time.time()))
engine = os.path.join(job_dir, "engine", f'{os.environ["SLURM_JOB_NAME"]}.{os.environ["SLURM_ARRAY_JOB_ID"]}.{tid}')
log = os.path.join(job_dir, f"log.{task}.{tid}")
if os.path.exists(log): os.unlink(log)
os.link(engine, log)
print("fake worker ran", flush=True)
if beh.get("copy_vanishes"):  # someone else cancels the held copy while this runs
    st = json.load(open(os.environ["FAKE_SLURM_STATE"]))
    st["jobs"] = {k: v for k, v in st["jobs"].items() if not k.startswith(os.environ["SLURM_ARRAY_JOB_ID"] + "_")}
    json.dump(st, open(os.environ["FAKE_SLURM_STATE"], "w"))
if beh.get("stubborn_child"):  # a child that ignores SIGTERM and outlives the shell leader
    import subprocess
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(300)"
    child = subprocess.Popen([sys.executable, "-c", code])
    open(os.path.join(job_dir, "child.pid"), "w").write(str(child.pid))
end = time.time() + beh.get("sleep", 0)
while time.time() < end:
    time.sleep(0.2); os.utime(usage)
marker = "finished" if beh.get("rc", 0) == 0 else "error"
open(os.path.join(job_dir, f"{marker}.{task}.{tid}"), "w").close()
sys.exit(beh.get("rc", 0))
"""

_SUBMIT_REAL = (
    "/opt/slurm/current/bin/sbatch --export=NONE -J i6_experiments.users.x.FusedJobs.hTijUcUWXUaT.run --mail-type=None "
    "--open-mode=append --mem=32G --gres=gpu:1 --cpus-per-task=6 --time=270 --export=all --ntasks-per-node=1 -p c23g "
    "-A p0023565 -x w23g0009,n23g0023 -a 1-1:1 -o work/x/FusedJobs.hTijUcUWXUaT/engine/%x.%A.%a "
    "--wrap=/venv/bin/python /setup/recipe/i6_experiments/users/dorian_koch/misc/sis_shared_work.py start "
    "/setup/work/x/FusedJobs.hTijUcUWXUaT -- /venv/bin/python ./sis worker --engine long "
    "work/x/FusedJobs.hTijUcUWXUaT run"
)


def _load():
    spec = importlib.util.spec_from_file_location("sis_backfill_under_test", _MOD)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look their module up
    spec.loader.exec_module(mod)
    mod.MIN_SLOT_S, mod.MARGIN_S, mod.POLL_S, mod.KILL_AFTER_S = 60, 10, 0.2, 2
    mod.GPU_FREE_WAIT_S, mod.SWEEP_MIN_AGE_S, mod.SCANCEL_RETRY_S = 1, 5, (0, 0)
    return mod


class World:
    """A temp setup root (cwd), fake SLURM binaries on PATH, a slot job 900 and pending jobs."""

    def __init__(self, root: Path):
        self.root = root
        (root / "bin").mkdir()
        fake = root / "bin" / "fake_slurm.py"
        fake.write_text(f"#!{sys.executable}\n" + _FAKE)
        fake.chmod(0o755)
        for prog in ("squeue", "scontrol", "scancel", "nvidia-smi"):
            (root / "bin" / prog).symlink_to(fake)
        sis = root / "sis"
        sis.write_text(f"#!{sys.executable}\n" + _FAKE_SIS)
        sis.chmod(0o755)
        (root / "work").mkdir()
        self.state = root / "state.json"
        end = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + 3600))
        self.save(
            {
                "calls": [],
                "cancelled": [],
                "holds": [],
                "releases": [],
                "gpu_procs": {},
                "node": {"name": "n1", "features": "Rocky9,hostok,24h", "gres": "gpu:hopper:1(S:0-1)"},
                "jobs": {
                    "900_1": self._job("900", "slot", JobState="RUNNING", JobId="900", EndTime=end, NodeList="n1"),
                },
            }
        )
        self.env = {
            "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
            "FAKE_SLURM_STATE": str(self.state),
            "SLURM_JOB_ID": "900",
            "SLURM_ARRAY_TASK_ID": "1",
            "SLURMD_NODENAME": "n1",
            "CUDA_VISIBLE_DEVICES": "0",
            "TMPDIR": str(root / "tmp"),
        }
        (root / "tmp").mkdir()

    def _job(self, aid: str, name: str, **kw) -> dict:
        jd = f"work/x/Job.{name}"
        j = {
            "JobName": f"x.Job.{name}.run",
            "JobState": "PENDING",
            "Reason": "Priority",
            "Dependency": "(null)",
            "TimeLimit": "00:05:00",
            "Partition": "c23g",
            "Account": "p0023999",
            "NumNodes": "1",
            "NumCPUs": "8",
            "MinMemoryNode": "64G",
            "TresPerNode": "gres/gpu:1",
            "Features": "Rocky9&hostok&24h",
            "ExcNodeList": "w1,w2",
            "ReqNodeList": "(null)",
            "Licenses": "(null)",
            "Exclusive": "NO",
            "ArrayJobId": aid,
            "ArrayTaskId": "1",
            "SubmitTime": f"2026-12-26T00:00:{int(aid) % 60:02d}",
            "SubmitLine": f"/opt/slurm/current/bin/sbatch --export=NONE -J x.Job.{name}.run --mail-type=None "
            "--open-mode=append --mem=64G --gres=gpu:1 --cpus-per-task=8 --time=5 --export=all --ntasks-per-node=1 "
            f"-p c23g -A p0023999 -x w1,w2 -a 1-1:1 -o {jd}/engine/%x.%A.%a --wrap=./sis worker --engine long {jd} run",
            "WorkDir": str(self.root),
            "StdOut": str(self.root / jd / "engine" / f"x.Job.{name}.run.{aid}.1"),
            "script": "#!/bin/sh\n# This script was created by sbatch --wrap.\n\n"
            f"{self.root}/sis worker --engine long {jd} run\n",
        }
        j.update(kw)
        return j

    def add(self, aid: str, name: str, behaviour: dict | None = None, tid: int = 1, **kw) -> Path:
        s = self.load()
        s["jobs"][f"{aid}_{tid}"] = self._job(aid, name, **kw)
        self.save(s)
        jd = self.root / "work" / "x" / f"Job.{name}"
        (jd / "engine").mkdir(parents=True, exist_ok=True)
        (jd / "behaviour.json").write_text(json.dumps(behaviour or {}))
        return jd

    def slot_task(self, finished: bool = True) -> Path:
        jd = self.root / "work" / "x" / "Job.slot"
        jd.mkdir(parents=True, exist_ok=True)
        if finished:
            (jd / "finished.run.1").touch()
        return jd

    def load(self) -> dict:
        return json.loads(self.state.read_text())

    def save(self, s: dict) -> None:
        self.state.write_text(json.dumps(s))

    def ledger(self) -> list[dict]:
        p = self.root / "work" / ".backfill" / "ledger.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def progs(self) -> list[str]:
        return [c[1] + " " + " ".join(c[2:4]) for c in self.load()["calls"]]


class _Env:
    """cwd + env for an in-process call of the module."""

    def __init__(self, w: World):
        self.w = w

    def __enter__(self):
        self.old_env, self.old_cwd = dict(os.environ), os.getcwd()
        os.environ.update(self.w.env)
        os.chdir(self.w.root)

    def __exit__(self, *exc):
        os.chdir(self.old_cwd)
        os.environ.clear()
        os.environ.update(self.old_env)


def _world():
    return World(Path(tempfile.mkdtemp(prefix="check_backfill_")))


def test_happy_path():
    m, w = _load(), _world()
    slot = w.slot_task()
    jd = w.add("901", "a", {"sleep": 1.5, "startup": 1.0})
    with _Env(w):
        m.backfill(str(slot), "run")
    s = w.load()
    assert (jd / "finished.run.1").exists(), "stolen task did not run"
    assert [c[1] for c in s["holds"]] == ["901_1"], s["holds"]
    assert [c[1] for c in s["cancelled"]] == ["901_1"], s["cancelled"]
    assert s["releases"] == [], s["releases"]
    usage_first = float((jd / "usage_first").read_text())
    assert s["cancelled"][0][0] >= usage_first, "copy cancelled before the usage file existed: manager sees RUNNABLE"
    env = json.loads((jd / "env.json").read_text())
    assert env["SLURM_ARRAY_TASK_ID"] == "1" and env["SLURM_ARRAY_JOB_ID"] == "901", env
    assert env["SLURM_JOB_NAME"] == "x.Job.a.run" and env["SLURM_JOB_ID"] == "900", env
    assert env["SIS_BACKFILL_ACTIVE"] == "900" and env["SLURM_CPUS_PER_TASK"] == "8", env
    log = (jd / "log.run.1").read_text()
    assert "[backfill]" in log and "fake worker ran" in log, log
    ev = [e["event"] for e in w.ledger()]
    assert ev == ["start", "end", "pass"], ev  # start/end of 901, then a pass that finds nothing more
    assert not os.listdir(w.root / "work" / ".backfill" / "steal"), "lock left behind"


def test_misfits_skipped_without_hold():
    m, w = _load(), _world()
    slot = w.slot_task()
    w.add("910", "long", TimeLimit="02:00:00")
    w.add("911", "acct", Account="p0023565")
    w.add("912", "gres", TresPerNode="gres/gpu:2")
    w.add("913", "opt", SubmitLine=w._job("913", "opt")["SubmitLine"].replace("--export=all", "--signal=USR1@60"))
    w.add("914", "feat", Features="Rocky9&120h")
    w.add("915", "exc", ExcNodeList="n1,w2")
    w.add("916", "dep", Reason="Dependency")
    w.add("917", "held", held=True)
    w.add("918", "notsis", script="#!/bin/bash\n#SBATCH -J x\nsleep 1\n")
    w.add("919", "mem", MinMemoryNode="128G")
    (w.add("909", "done") / "finished.run.1").touch()  # a stale copy of a finished task
    t0 = time.time()
    with _Env(w):
        m.backfill(str(slot), "run")
    assert time.time() - t0 < 10, "a pass with nothing to do took long: polling?"
    s = w.load()
    assert s["holds"] == [], s["holds"]
    passes = [e for e in w.ledger() if e["event"] == "pass"]
    assert len(passes) == 1 and passes[0]["result"] == "nothing fits", passes
    tried = " ".join(passes[0]["tried"])
    for why in ("option --signal", "features", "node excluded", "not a sis worker", "task already finished"):
        assert why in tried, (why, tried)


def test_no_backfill_gates():
    m = _load()
    for case in ("failed", "short", "disabled", "gpus"):
        w = _world()
        slot = w.slot_task(finished=case != "failed")
        w.add("920", "a")
        if case == "short":
            s = w.load()
            s["jobs"]["900_1"]["EndTime"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + 30))
            w.save(s)
        if case == "disabled":
            (w.root / "work" / ".backfill").mkdir()
            (w.root / "work" / ".backfill" / "DISABLED").touch()
        if case == "gpus":
            s = w.load()
            s["gpu_procs"] = {"0": "12345\n"}
            w.save(s)
        with _Env(w):
            m.backfill(str(slot), "run")
        assert not any(p.startswith("squeue --me -t") for p in w.progs()), (case, w.progs())
        assert w.load()["holds"] == [], case


def test_other_jobs_gpu_on_shared_node_is_not_ours():
    """A process on GPU 1 of a shared node (another job's) does not stop the slot that owns GPU 0."""
    m, w = _load(), _world()
    slot = w.slot_task()
    jd = w.add("995", "a")
    s = w.load()
    s["gpu_procs"] = {"1": "777\n"}
    w.save(s)
    with _Env(w):
        m.backfill(str(slot), "run")
    assert (jd / "finished.run.1").exists(), [e for e in w.ledger() if e["event"] == "pass"]


def test_job_outside_work_is_no_slot():
    """A worker_wrapper call outside a setup (a guard's temp job under sbatch) never backfills."""
    m, w = _load(), _world()
    w.add("925", "a")
    outside = Path(tempfile.mkdtemp(prefix="not_a_setup_"))
    (outside / "finished.run.1").touch()
    with _Env(w):
        m.backfill(str(outside), "run")
    assert not any(p.startswith("squeue --me -t") for p in w.progs()), w.progs()


def _run_cli(w: World, args: list[str], extra_env: dict | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ, **w.env, **(extra_env or {}))
    cmd = [sys.executable, str(_MOD), *args]
    return subprocess.run(cmd, cwd=w.root, env=env, capture_output=True, text=True, check=False)


def test_run_keeps_exit_code_and_nested_execs():
    w = _world()
    slot = w.slot_task(finished=True)  # a marker from an earlier run: only the exit code tells this run failed
    p = _run_cli(w, ["run", str(slot), "run", "--", "sh", "-c", "exit 7"])
    assert p.returncode == 7, (p.returncode, p.stderr)
    assert not any(x.startswith("squeue --me -t") for x in w.progs()), "backfilled after a failed task"
    p = _run_cli(w, ["run", str(slot), "run", "--", "sh", "-c", 'echo "$$" ; exit 0'], {"SIS_BACKFILL_ACTIVE": "1"})
    assert p.returncode == 0 and w.load()["calls"] == [], "nested run did more than exec"


def test_hold_race_and_foreign_lock():
    m, w = _load(), _world()
    slot = w.slot_task()
    w.add("930", "started", start_on_hold=True)
    w.add("929", "started_late", start_after_hold=True)
    w.add("931", "locked")
    jd = w.add("932", "ok")
    steal = w.root / "work" / ".backfill" / "steal"
    steal.mkdir(parents=True)
    os.symlink(f"v1|other|777|h|{int(time.time())}|x|run|1", steal / "931_1")
    with _Env(w):
        m.backfill(str(slot), "run")
    s = w.load()
    assert (jd / "finished.run.1").exists(), "next candidate not taken"
    assert [c[1] for c in s["releases"]] == [], "a started job was released"
    assert s["jobs"]["930_1"]["JobState"] == "RUNNING" and "931_1" in s["jobs"]
    late = w.root / "work" / "x" / "Job.started_late"
    assert not (late / "usage.run.1").exists(), "ran a job SLURM had started (hold reported success)"
    assert os.path.islink(steal / "931_1") and not os.path.lexists(steal / "930_1")
    assert not os.path.lexists(steal / "929_1")


def test_stolen_error_and_silent_death():
    m, w = _load(), _world()
    slot = w.slot_task()
    jd = w.add("940", "err", {"rc": 1})
    w.add("941", "later")
    with _Env(w):
        m.backfill(str(slot), "run")
    s = w.load()
    assert (jd / "error.run.1").exists() and [c[1] for c in s["cancelled"]] == ["940_1"], s["cancelled"]
    assert "941_1" in s["jobs"] and not s["jobs"]["941_1"].get("held"), "slot went on after an error"

    m, w = _load(), _world()
    slot = w.slot_task()
    w.add("942", "silent", {"die_silently": True})
    with _Env(w):
        m.backfill(str(slot), "run")
    s = w.load()
    j = s["jobs"]["942_1"]
    assert j["JobState"] == "PENDING" and not j["held"] and s["cancelled"] == [], "silent death: copy not released"


def test_time_limit_and_cancel():
    m, w = _load(), _world()
    slot = w.slot_task()
    jd = w.add("950", "slow", {"sleep": 60, "stubborn_child": True}, TimeLimit="00:02")
    probes = []  # group-alive probes (killpg sig 0) while killing: a few per second, thousands when it spins
    real_alive = m._group_alive
    m._group_alive = lambda pgid: probes.append(1) or real_alive(pgid)
    t0 = time.time()
    with _Env(w):
        m.backfill(str(slot), "run")
    assert time.time() - t0 < 20, "time limit not enforced"
    assert len(probes) < 100, f"{len(probes)} group probes in {time.time() - t0:.1f} s: the kill wait spins"
    end = next(e for e in w.ledger() if e["event"] == "end")
    assert end["killed"] == "time limit" and end["copy"] == "cancelled copy", end
    pid = int((jd / "child.pid").read_text())
    try:
        os.kill(pid, 0)
        alive = Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except ProcessLookupError:
        alive = False
    assert not alive, "a SIGTERM-ignoring child of the stolen job outlived the slot's kill"

    m, w = _load(), _world()
    slot = w.slot_task()
    jd = w.add("951", "cancelme", {"sleep": 60})

    def _cancel():
        time.sleep(1.5)
        _run_cli(w, ["cancel", str(jd)])

    th = threading.Thread(target=_cancel)
    th.start()
    with _Env(w):
        m.backfill(str(slot), "run")
    th.join()
    end = next(e for e in w.ledger() if e["event"] == "end")
    assert end["killed"] == "cancel request", end


def test_scancel_failure_keeps_lock_for_sweep():
    m, w = _load(), _world()
    slot = w.slot_task()
    w.add("970", "a", {"sleep": 0.5})
    s = w.load()
    s["scancel_fails"] = True
    w.save(s)
    with _Env(w):
        m.backfill(str(slot), "run")
    steal = w.root / "work" / ".backfill" / "steal"
    assert os.listdir(steal) == ["970_1"], "lock dropped although the held copy is still queued"
    s = w.load()
    s["scancel_fails"] = False
    del s["jobs"]["900_1"]  # the slot is gone
    w.save(s)
    m.SWEEP_MIN_AGE_S = 0
    with _Env(w):
        assert m.sweep() == 1
    assert "970_1" not in w.load()["jobs"] and not os.listdir(steal), "sweep did not cancel the copy"


def test_unconfirmed_hold_keeps_lock():
    """squeue fails right after the hold: the job is not run, its hold stays recorded (lock) until sweep undoes it."""
    m, w = _load(), _world()
    slot = w.slot_task()
    jd = w.add("975", "a")
    s = w.load()
    s["squeue_j_fails"] = ["975_1"]
    w.save(s)
    with _Env(w):
        m.backfill(str(slot), "run")
    steal = w.root / "work" / ".backfill" / "steal"
    assert not (jd / "usage.run.1").exists(), "ran a job whose hold was never confirmed"
    assert w.load()["jobs"]["975_1"]["held"] and os.listdir(steal) == ["975_1"], "lock dropped, hold unrecorded"
    s = w.load()
    s["squeue_j_fails"] = []
    del s["jobs"]["900_1"]
    w.save(s)
    m.SWEEP_MIN_AGE_S = 0
    with _Env(w):
        assert m.sweep() == 1
    assert not w.load()["jobs"]["975_1"]["held"] and not os.listdir(steal), "sweep did not release it"


def test_other_setup_skipped():
    m, w = _load(), _world()
    slot = w.slot_task()
    other = Path(tempfile.mkdtemp(prefix="other_setup_"))
    jd = w.add("976", "theirs")
    (other / "work" / "x").mkdir(parents=True)
    os.rename(jd, other / "work" / "x" / "Job.theirs")
    s = w.load()
    s["jobs"]["976_1"]["WorkDir"] = str(other)
    w.save(s)
    with _Env(w):
        m.backfill(str(slot), "run")
    assert w.load()["holds"] == []
    assert "another setup" in " ".join(next(e for e in w.ledger() if e["event"] == "pass")["tried"])


def test_pending_array_range():
    """A pending array keeps one record (ArrayTaskId=1-10): element 4 is stolen and runs as task 4."""
    m, w = _load(), _world()
    slot = w.slot_task()
    jd = w.add("980", "arr", tid=4, ArrayTaskId="1-10")
    with _Env(w):
        m.backfill(str(slot), "run")
    assert (jd / "finished.run.4").exists(), [e.get("tried") for e in w.ledger()]
    assert json.loads((jd / "env.json").read_text())["SLURM_ARRAY_TASK_ID"] == "4"
    assert "fake worker ran" in (jd / "log.run.4").read_text()


def test_hold_reply_lost():
    """scontrol hold applied the hold but reported failure: the slot undoes it instead of forgetting it."""
    m, w = _load(), _world()
    slot = w.slot_task()
    jd = w.add("985", "a", hold_reply_lost=True)
    with _Env(w):
        m.backfill(str(slot), "run")
    j = w.load()["jobs"]["985_1"]
    assert not j["held"] and j["JobState"] == "PENDING", "hold left in place with no lock to recover it"
    assert not (jd / "usage.run.1").exists() and not os.listdir(w.root / "work" / ".backfill" / "steal")


def test_ledger_names_what_happened_to_the_copy():
    m, w = _load(), _world()
    slot = w.slot_task()
    w.add("986", "a", {"sleep": 1.0, "copy_vanishes": True})
    with _Env(w):
        m.backfill(str(slot), "run")
    end = next(e for e in w.ledger() if e["event"] == "end")
    assert end["copy"] == "copy gone", end


def test_concurrent_sweepers():
    """B listed an orphan lock; A resolved it and a slot locked the job anew: B must touch neither. A fresh
    ``.sweeping`` claim keeps a second sweeper out; an expired one is cleared."""
    m, w = _load(), _world()
    m.SWEEP_MIN_AGE_S = 0
    steal = w.root / "work" / ".backfill" / "steal"
    steal.mkdir(parents=True)
    me = __import__("getpass").getuser()
    jd = w.add("990", "a")
    s = w.load()
    s["jobs"]["990_1"]["held"] = True
    w.save(s)
    os.symlink(f"v1|{me}|555|h|{int(time.time()) - 60}|{jd}|run|1", steal / "990_1")
    with _Env(w):
        snapshot = m.active_steals()
        assert m.sweep() == 1  # A
        os.symlink(f"v1|{me}|900|h|{int(time.time())}|{jd}|run|1", steal / "990_1")  # a live slot takes it
        s = w.load()
        s["jobs"]["990_1"]["held"] = True
        w.save(s)
        assert m._sweep_one(snapshot[0]) is False  # B, on its old listing
    assert w.load()["jobs"]["990_1"]["held"], "B released the new slot's hold"
    assert "|900|" in os.readlink(steal / "990_1"), "B deleted the new slot's lock"

    os.unlink(steal / "990_1")
    os.symlink(f"v1|{me}|555|h|{int(time.time()) - 60}|{jd}|run|1", steal / "990_1")
    os.symlink("sweep|other|1|0", steal / "990_1.sweeping")
    with _Env(w):
        assert m.sweep() == 0, "swept while another sweeper holds the claim"
        old = time.time() - 3600
        os.utime(steal / "990_1.sweeping", (old, old), follow_symlinks=False)
        m.sweep()  # clears the expired claim
        assert m.sweep() == 1
    assert sorted(os.listdir(steal)) == [], os.listdir(steal)


def test_sweep():
    m, w = _load(), _world()
    steal = w.root / "work" / ".backfill" / "steal"
    steal.mkdir(parents=True)
    old = int(time.time()) - 60
    me = os.environ.get("USER") or __import__("getpass").getuser()
    jd_a, jd_b = w.add("960", "nothing"), w.add("961", "wrote")
    for aid in ("960", "961", "962", "963", "964"):
        if aid not in ("960", "961"):
            w.add(aid, f"j{aid}")
        s = w.load()
        s["jobs"][f"{aid}_1"]["held"] = True
        w.save(s)
    (jd_b / "usage.run.1").touch()
    os.symlink(f"v1|{me}|555|h|{old}|{jd_a}|run|1", steal / "960_1")  # dead slot, nothing written -> release
    os.symlink(f"v1|{me}|555|h|{old}|{jd_b}|run|1", steal / "961_1")  # dead slot, usage written -> scancel
    os.symlink(f"v1|{me}|900|h|{old}|x|run|1", steal / "962_1")  # slot 900 alive
    os.symlink(f"v1|{me}|555|h|{int(time.time())}|x|run|1", steal / "963_1")  # young
    os.symlink(f"v1|other|555|h|{old}|x|run|1", steal / "964_1")  # other user's
    with _Env(w):
        n = m.sweep()
    s = w.load()
    assert n == 2, n
    assert not s["jobs"]["960_1"]["held"] and "961_1" not in s["jobs"], s["jobs"].keys()
    assert sorted(os.listdir(steal)) == ["962_1", "963_1", "964_1"], os.listdir(steal)


# Captured from SLURM 26.05 on the cluster (paths, user, account and names replaced; field order and keys kept)
_REAL_PENDING = (
    "JobId=7123183 ArrayJobId=7123183 ArrayTaskId=1 JobName=x.Job.abc.generate UserId=user(1000) "
    "GroupId=user(1000) MCS_label=N/A Priority=50217747 Nice=0 Account=p0000001 QOS=normal "
    "JobState=PENDING Reason=Priority Dependency=(null) Requeue=0 Restarts=0 BatchFlag=1 Reboot=0 "
    "ExitCode=0:0 RunTime=00:00:00 TimeLimit=1-00:00:00 TimeMin=N/A SubmitTime=2026-12-26T01:24:08 "
    "EligibleTime=2026-12-26T01:24:10 AccrueTime=2026-12-26T01:24:10 StartTime=2026-12-30T17:00:00 "
    "EndTime=2026-12-31T17:00:00 Deadline=N/A SuspendTime=None SecsPreSuspend=0 "
    "LastSchedEval=2026-12-27T16:10:04 Scheduler=Main Partition=c23g AllocNode:Sid=login23-2:74621 "
    "ReqNodeList=(null) "
    "ExcNodeList=n23g[0015,0018,0023],n23i0001,n25g0004,s25g[0003-0004],w23g[0005,0008-0009],w25g[0004,0014] "
    "NodeList= SchedNodeList=n23g0022 NumNodes=1 NumCPUs=8 NumTasks=1 CPUs/Task=8 ReqB:S:C:T=0:0:*:* "
    "ReqTRES=cpu=8,mem=64G,node=1,billing=24,gres/gpu=1 AllocTRES=(null) Socks/Node=* "
    "NtasksPerN:B:S:C=1:0:*:* CoreSpec=* MinCPUsNode=8 MinMemoryNode=64G MinTmpDiskNode=0 "
    "Features=Rocky9&hostok&24h DelayBoot=00:00:00 OverSubscribe=NO Exclusive=NO Contiguous=0 "
    "Licenses=(null) LicensesAlloc=(null) Network=(null) Command=(null) "
    "SubmitLine=/opt/slurm/current/bin/sbatch --export=NONE -J x.Job.abc.generate --mail-type=None "
    "--open-mode=append --mem=64G --gres=gpu:1 --cpus-per-task=8 --time=1440 --export=all "
    "--ntasks-per-node=1 -p c23g -A p0000001 -x "
    "w23g0009,n23g0023,w23g0008,n23g0018,n23g0015,w23g0005,s25g0003,s25g0004,n23i0001,n25g0004,w25g0004,w25g0014 "
    "-a 1-1:1 -o work/x/Job.abc/engine/%x.%A.%a --wrap=/setup/.venv/bin/python "
    "/setup/recipe/misc/sis_shared_work.py start /setup/work/x/Job.abc -- bash "
    "/setup/recipe/misc/gpu_foreign_watch.sh work/x/Job.abc/log.generate -- /setup/.venv/bin/python ./sis "
    "worker --engine long work/x/Job.abc generate WorkDir=/setup AdminComment=##itc exclusive=false itc## "
    "StdErr=/setup/work/x/Job.abc/engine/x.Job.abc.generate.7123183.1 StdIn=/dev/null "
    "StdOut=/setup/work/x/Job.abc/engine/x.Job.abc.generate.7123183.1 TresPerNode=gres/gpu:1 "
    "TresPerTask=cpu=8"
)
_REAL_SQUEUE = "7123183_1|c23g|1-00:00:00|1|8|64G|gres/gpu:1|Priority|2026-12-26T01:24:08|p0000001"
_REAL_RUNNING = (
    "JobId=7090579 JobName=holder UserId=user(1000) GroupId=user(1000) MCS_label=N/A Priority=50290115 "
    "Nice=0 Account=p0000001 QOS=normal JobState=RUNNING Reason=None Dependency=(null) Requeue=0 "
    "Restarts=0 BatchFlag=1 Reboot=0 ExitCode=0:0 RunTime=00:38:38 TimeLimit=23:00:00 TimeMin=N/A "
    "SubmitTime=2026-12-25T09:20:55 EligibleTime=2026-12-25T09:20:55 AccrueTime=2026-12-25T09:20:55 "
    "StartTime=2026-12-27T15:31:12 EndTime=2026-12-28T14:31:12 Deadline=N/A SuspendTime=None "
    "SecsPreSuspend=0 LastSchedEval=2026-12-27T15:31:12 Scheduler=Backfill Partition=c23g "
    "AllocNode:Sid=login23-2:490741 ReqNodeList=(null) ExcNodeList=(null) NodeList=n23g0022 "
    "BatchHost=n23g0022 NumNodes=1 NumCPUs=48 NumTasks=1 CPUs/Task=48 ReqB:S:C:T=0:0:*:* "
    "ReqTRES=cpu=48,mem=360G,node=1,billing=96,gres/gpu=4 "
    "AllocTRES=cpu=48,mem=360G,node=1,billing=96,gres/gpu=4,gres/gpu:hopper=4 Socks/Node=* "
    "NtasksPerN:B:S:C=0:0:*:* CoreSpec=* MinCPUsNode=48 MinMemoryNode=360G MinTmpDiskNode=0 "
    "Features=Rocky9&hostok&24h DelayBoot=00:00:00 OverSubscribe=NO Exclusive=NO Contiguous=0 "
    "Licenses=(null) LicensesAlloc=(null) Network=(null) Command=/setup/run.sh SubmitLine=X WorkDir=/setup "
    "AdminComment=##itc exclusive=false itc## StdErr=/setup/out.log StdIn=/dev/null StdOut=/setup/out.log "
    "TresPerNode=gres/gpu:4 TresPerTask=cpu=48"
)
_REAL_NODE = (
    "NodeName=n23g0022 Arch=x86_64 CoresPerSocket=48  CPUAlloc=48 CPUEfctv=96 CPUTot=96 CPULoad=8.42 "
    "AvailableFeatures=sapphire,spr8468,hostok,hpcwork,Rocky9,24h "
    "ActiveFeatures=sapphire,spr8468,hostok,hpcwork,Rocky9,24h Gres=gpu:hopper:4(S:0-1) NodeAddr=n23g0022 "
    "NodeHostName=n23g0022 Version=26.05.6 OS=Linux 5.14.0-687.66.1.el9_8.x86_64 #1 SMP PREEMPT_DYNAMIC "
    "Thu Nov 5 17:03:23 UTC 2026  RealMemory=499800 AllocMem=368640 FreeMem=325864 Sockets=2 Boards=1 "
    "State=MIXED+PLANNED ThreadsPerCore=1 TmpDisk=0 Weight=150533 Owner=N/A MCS_label=N/A "
    "Partitions=c23g,c23g_low  BootTime=2026-12-16T17:20:36 SlurmdStartTime=2026-12-21T13:21:41 "
    "LastBusyTime=2026-12-27T15:31:10 ResumeAfterTime=None SuspendTime=INFINITE "
    "CfgTRES=cpu=96,mem=499800M,billing=96,gres/gpu=4,gres/gpu:hopper=4 "
    "AllocTRES=cpu=48,mem=360G,gres/gpu=4,gres/gpu:hopper=4 CurrentWatts=519 AveWatts=425"
)


def test_scontrol_and_squeue_formats_on_real_lines():
    """_scontrol_job, _slot, _misfit and _pending on captured real lines: a format difference (SubmitLine/WorkDir
    order, a renamed key) would make backfill silently find nothing while the fake-SLURM tests stay green."""
    m = _load()
    saved = {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURMD_NODENAME")}
    os.environ.update(SLURM_JOB_ID="7090579", SLURMD_NODENAME="n23g0022")
    try:
        _real_lines(m)
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def _real_lines(m) -> None:
    hosts = (
        "n23g0015 n23g0018 n23g0023 n23i0001 n25g0004 s25g0003 s25g0004 w23g0005 w23g0008 w23g0009 w25g0004 w25g0014"
    )
    out = {"job": _REAL_RUNNING, "node": _REAL_NODE, "hostnames": hosts.replace(" ", "\n")}  # real expansion
    m._sh = lambda argv, **_: (0, out[argv[2]] if argv[:2] == ["scontrol", "show"] else "")
    slot = m._slot()
    assert slot is not None and (slot.partition, slot.account, slot.cpus, slot.gpus) == ("c23g", "p0000001", 48, 4)
    assert slot.gpu_type == "hopper" and {"Rocky9", "hostok", "24h"} <= slot.features, slot
    out["job"] = _REAL_PENDING
    f = m._scontrol_job("7123183_1")
    assert f["SubmitLine"].startswith("/opt/slurm/") and f["SubmitLine"].endswith(" generate"), f["SubmitLine"][-60:]
    assert f["WorkDir"] == "/setup" and f["JobState"] == "PENDING" and f["ArrayTaskId"] == "1"
    assert m._submit_line_ok(f["SubmitLine"]) is None
    assert m._misfit(slot, f, 2 * 86400) == "gres gres/gpu:1"  # 1-GPU job, 4-GPU slot
    slot.gpus = 1
    assert m._misfit(slot, f, 2 * 86400) is None
    assert m._misfit(slot, f, 3600) == "time 1-00:00:00"
    slot.node = "w23g0008"
    assert m._misfit(slot, f, 2 * 86400) == "node excluded"
    m._sh = lambda argv, **_: (0, _REAL_SQUEUE)
    assert m._pending(slot, 2 * 86400) == ["7123183_1"]


def test_parsers_on_real_text():
    m = _load()
    assert m._submit_line_ok(_SUBMIT_REAL) is None
    assert m._submit_line_ok(_SUBMIT_REAL.replace("--export=all", "--signal=B:USR1@60")) == "--signal=B:USR1@60"
    script = (
        "#!/bin/sh\n# This script was created by sbatch --wrap.\n\n"
        "/venv/bin/python /setup/recipe/i6_experiments/users/dorian_koch/misc/sis_shared_work.py start "
        "/setup/work/x/J.h -- bash /setup/gpu_foreign_watch.sh work/x/J.h/log.run -- "
        "/venv/bin/python ./sis worker --engine long work/x/J.h run\n"
    )
    assert m._parse_worker(script, "/setup") == ("/setup/work/x/J.h", "run")
    assert m._parse_duration("1-22:00:00") == 46 * 3600 and m._parse_duration("4:30:00") == 16200
    assert m._parse_duration("00:02") == 2 and m._parse_duration("UNLIMITED") is None
    assert m._parse_gres("gres/gpu:hopper:2") == (2, "hopper") and m._parse_gres("gpu:hopper:4(S:0-1)") == (4, "hopper")


def main() -> int:
    global _MOD
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    mutant = ap.parse_args().mutant
    if mutant:
        old, new = MUTANTS[mutant]
        src = _MOD.read_text()
        if src.count(old) != 1:
            print(f"NOT_A_CATCH: mutant {mutant}: its text is not in its body exactly once ({src.count(old)}x, {_MOD})")
            return 2
        _MOD = Path(tempfile.mkdtemp(prefix="backfill_mutant_")) / "sis_backfill.py"
        _MOD.write_text(src.replace(old, new))
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

    class _Hang(AssertionError):  # not an OSError (the module's _sh swallows those); a hang is a caught mutant
        pass

    def _timeout(*_):
        raise _Hang("check took > 90 s: a slot loop that never ends?")

    signal.signal(signal.SIGALRM, _timeout)
    for t in tests:
        t0 = time.time()
        signal.alarm(90)
        t()
        signal.alarm(0)
        print(f"ok  {t.__name__}  {time.time() - t0:.1f}s", flush=True)
    print(f"all {len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

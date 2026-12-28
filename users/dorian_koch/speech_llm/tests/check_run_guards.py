"""``run_guards.py``'s mutant verdict: a mutant counts as caught only when the guard failed through a check. Fake
guards are run through the real ``run_one``: a mutant that makes the guard raise ``TypeError`` / ``ImportError`` is
``crashed``, an ``AssertionError`` or ``FAIL`` lines then exit 1 are ``caught``, exit 0 is ``survived``, exit 2 is
``error``. ``--mutant old_rule`` swaps in the old verdict (any nonzero exit but 2 = caught): the crash cases fail.
Also: a guard's env gets ``HF_HOME`` from ``settings.py``'s ``SPEECH_LLM_HF_HOME`` when the shell has none (a JSC batch
job: offline ``hf_hub_download`` then looked in ``~/.cache`` and every real-model guard crashed, 2026-12-18);
``--mutant no_hf_home`` drops it again. And: concurrent GPU guards each see only their own card (``CardPool``: 3 fake
GPU guards on a 2-card pool, one needing 2 cards), never a card another one holds; ``--mutant shared_cards`` hands
every guard all cards again (the 2026-12-19 JSC OOMs). And a guard never reaches SLURM: no ``SLURM_*`` variable, and
a SLURM command it runs fails it (``--mutant slurm_allowed``: the real commands run); inside a SLURM job its squashfs
venvs still mount per job (``SQSH_VENV_MOUNT_BASE``; ``--mutant shared_venv_mount``: node-wide, killed by another job).
A guard ``run()`` starts has a core limit of 0 (``--mutant core_dumps``: the shell's, an abort leaves a core file).
A run that leaves a new entry in the setup root fails (``--mutant strays_ignored``).

    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_run_guards.py [--mutant M]
    (M: old_rule, no_hf_home, shared_cards, allow_dup_manifest, slurm_allowed, ...)
"""

import argparse
import concurrent.futures as cf
import contextlib
import json
import os
import resource
import socket
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_guards  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument(
    "--mutant",
    choices=[
        "old_rule", "no_hf_home", "shared_cards", "allow_dup_manifest", "signal_as_caught", "allow_undersized_pool",
        "strict_ignored",
        "testnode_drops_strict",
        "slurm_allowed",
        "pytest_mutant_run",
        "no_longest_first",
        "fork_unused",
        "fork_drops_env",
        "fork_timeout_no_kill",
        "run_unordered",
        "run_no_server",
        "fork_loads_other_config",
        "fork_lost_reruns_cold",
        "server_error_aborts",
        "close_leaves_forks",
        "server_failure_silent",
        "shared_venv_mount",
        "unknown_venv_allowed",
        "core_dumps",
        "strays_ignored",
    ],
)
MUTANT = ap.parse_args().mutant

if MUTANT == "old_rule":

    def _old(returncode, output):
        status = {0: "survived", 2: "error"}.get(returncode, "caught")
        if status == "caught" and any(s in output for s in run_guards.NOT_A_CATCH):
            status = "error"
        return status

    run_guards.mutant_verdict = _old

if MUTANT == "no_hf_home":
    _command = run_guards.command

    def _no_hf(path, spec, root):
        argv, env = _command(path, spec, root)
        if os.environ.get("HF_HOME") is None:
            env.pop("HF_HOME", None)
        return argv, env

    run_guards.command = _no_hf

if MUTANT == "allow_dup_manifest":
    import json as _json

    def _plain_load(path: str) -> dict:
        with open(path) as f:
            return _json.load(f)

    run_guards._load_json_no_dup_keys = _plain_load

if MUTANT == "signal_as_caught":
    _orig_mv = run_guards.mutant_verdict
    run_guards.mutant_verdict = lambda rc, out: "caught" if rc < 0 else _orig_mv(rc, out)

if MUTANT == "allow_undersized_pool":
    _orig_run = run_guards.run

    def _run_no_check(r, a):
        saved_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if a.gpu and saved_cvd:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(a.gpu))
        try:
            return _orig_run(r, a)
        finally:
            if saved_cvd is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = saved_cvd

    run_guards.run = _run_no_check

if MUTANT == "slurm_allowed":  # no stubs: the real commands run, also when run_guards itself started this guard
    run_guards.slurm_stub_dir = tempfile.mkdtemp
    _path = os.environ["PATH"].split(os.pathsep)
    os.environ["PATH"] = os.pathsep.join(d for d in _path if "guard_slurm_stubs_" not in d)

if MUTANT == "shared_venv_mount":
    _command_svm = run_guards.command

    def _shared_mount(path, spec, root):
        argv, env = _command_svm(path, spec, root)
        env.pop("SQSH_VENV_MOUNT_BASE", None)
        return argv, env

    run_guards.command = _shared_mount

#: fake guard body when run with ``--mutant m``, and the verdict ``run_one`` must give
CASES = {
    "typeerror": ("def f(a):\n    pass\nf(1, 2)\n", "crashed"),
    "importerror": ("from nonexistent_module_xyz import y\n", "crashed"),
    "attributeerror": ("import os\nos.no_such_attr\n", "crashed"),
    "custom_exception": ("class Boom(Exception):\n    pass\nraise Boom('x')\n", "crashed"),
    "chained_crash": (
        "try:\n    assert False, 'a'\nexcept AssertionError:\n    raise KeyError('k')\n", "crashed"),
    "assertion": ("assert 1 == 2, 'the check fired'\n", "caught"),
    "fail_lines": ("print('PASS a')\nprint('FAIL b: wrong')\nimport sys\nsys.exit(1)\n", "caught"),
    "fail_lines_after_traceback": (
        "import traceback\ntry:\n    1/0\nexcept ZeroDivisionError:\n    traceback.print_exc()\n"
        "print('FAIL c')\nraise SystemExit(1)\n", "caught"),
    "log_line_after_traceback": (
        "import traceback\ntry:\n    1/0\nexcept ZeroDivisionError:\n    traceback.print_exc()\n"
        "print('deadline: job has 2 h left')\nraise SystemExit(1)\n", "caught"),
    "survives": ("print('ALL OK')\n", "survived"),
    "stale_name": ("import sys\nsys.exit(2)\n", "error"),
}
FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


root = run_guards.setup_root()
with tempfile.TemporaryDirectory() as tmp:
    for name, (body, want) in CASES.items():
        path = os.path.join(tmp, f"fake_{name}.py")
        with open(path, "w") as f:
            f.write(body)
        r = run_guards.run_one(path, {"env": "login", "must_fail": True}, root)
        check(r["status"] == want, f"{name}: verdict {r['status']!r}, want {want!r}")
    # a normal (non-mutant) run is unchanged: a crash is a plain fail
    path = os.path.join(tmp, "fake_plain.py")
    with open(path, "w") as f:
        f.write("raise TypeError('x')\n")
    check(run_guards.run_one(path, {"env": "login"}, root)["status"] == "fail", "plain run: a crash is 'fail'")

# no SLURM: a guard sees no SLURM_* variable, and a SLURM command it runs fails it (tests never contact the controller)
with tempfile.TemporaryDirectory() as tmp:
    calls, quiet = os.path.join(tmp, "fake_slurm.py"), os.path.join(tmp, "fake_quiet.py")
    with open(calls, "w") as f:
        f.write("import os, subprocess\nassert 'SLURM_JOB_ID' not in os.environ, 'a SLURM job id reached the guard'\n"
                "subprocess.run(['squeue', '--version'], capture_output=True)\n")
    with open(quiet, "w") as f:
        f.write("import os\nprint('ok', os.environ.get('SQSH_VENV_MOUNT_BASE'))\n")
    saved_job = os.environ.get("SLURM_JOB_ID")
    saved_mount = os.environ.pop("SQSH_VENV_MOUNT_BASE", None)  # set when run_guards started this check
    os.environ["SLURM_JOB_ID"] = "1"
    try:
        r = run_guards.run_one(calls, {"env": "login"}, root)
        q = run_guards.run_one(quiet, {"env": "login"}, root)
    finally:
        if saved_job is None:
            os.environ.pop("SLURM_JOB_ID")
        else:
            os.environ["SLURM_JOB_ID"] = saved_job
        if saved_mount is not None:
            os.environ["SQSH_VENV_MOUNT_BASE"] = saved_mount
    check(r["status"] == "fail" and "never contact the controller" in r["tail"] and "squeue" in r["tail"],
          f"a guard running squeue fails, named: {r['status']} {r['tail'][:120]!r}")  # fmt: skip
    check(q["status"] == "pass", f"a guard without SLURM calls passes: {q['status']}")
    check("/sqsh-venv-job1" in q["tail"],
          f"in a SLURM job the guard's squashfs venvs mount per job: {q['tail'].strip()!r}")  # fmt: skip

# HF_HOME: from settings.py's SPEECH_LLM_HF_HOME when the shell has none; a shell value wins
want_hf = run_guards.cluster_paths(root).get("SPEECH_LLM_HF_HOME")
saved = os.environ.pop("HF_HOME", None)
try:
    env = run_guards.command("fake.py", {"env": "login"}, root)[1]
    got = env.get("HF_HOME")
    check(want_hf is not None and got == want_hf, f"no HF_HOME in the shell: guard gets {got!r}")
    os.environ["HF_HOME"] = "/shell/hf"
    env = run_guards.command("fake.py", {"env": "login"}, root)[1]
    check(env.get("HF_HOME") == "/shell/hf", "HF_HOME in the shell wins")
finally:
    os.environ.pop("HF_HOME", None)
    if saved is not None:
        os.environ["HF_HOME"] = saved

# GPU cards: each concurrent GPU guard sees only the cards it holds
with tempfile.TemporaryDirectory() as tmp:
    log = os.path.join(tmp, "cards.log")
    body = (
        "import os, time\n"
        f"open({log!r}, 'a').write('start %s %f\\n' % (os.environ.get('CUDA_VISIBLE_DEVICES'), time.time()))\n"
        "time.sleep(1.0)\n"
        f"open({log!r}, 'a').write('end %s %f\\n' % (os.environ.get('CUDA_VISIBLE_DEVICES'), time.time()))\n"
    )
    path = os.path.join(tmp, "fake_gpu.py")
    with open(path, "w") as f:
        f.write(body)
    run_guards.CARDS = None if MUTANT == "shared_cards" else run_guards.CardPool(["0", "1"])
    saved = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
    try:
        specs = [{"env": "login", "gpu": True}, {"env": "login", "gpu": True}, {"env": "login", "gpu": True, "gpus": 2}]
        with cf.ThreadPoolExecutor(3) as pool:
            res = list(pool.map(lambda sp: run_guards.run_one(path, sp, root), specs))
    finally:
        run_guards.CARDS = None
        if saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved
    check(all(r["status"] == "pass" for r in res), f"fake GPU guards ran ({[r['status'] for r in res]})")
    with open(log) as f:
        ev = [ln.split() for ln in f.read().splitlines()]
    spans = {}
    for kind, cards, t in ev:
        spans.setdefault(cards, []).append((kind, float(t)))
    widths = sorted(len(cards.split(",")) for kind, cards, t in ev if kind == "start")
    check(widths == [1, 1, 2], f"each guard saw only the cards it asked for: {sorted(spans)} (card counts {widths})")
    # no two guards held a common card at the same time
    iv = []
    for cards, evs in spans.items():
        starts = sorted(t for k, t in evs if k == "start")
        ends = sorted(t for k, t in evs if k == "end")
        iv += [(set(cards.split(",")), a, b) for a, b in zip(starts, ends)]
    clash = [(x[0], y[0]) for i, x in enumerate(iv) for y in iv[i + 1:] if x[0] & y[0] and x[1] < y[2] and y[1] < x[2]]
    check(not clash, f"no card shared by two running guards ({clash})")

# Manifest loader refuses duplicate keys (real manifest is clean too)
real_m = run_guards.load_manifest()
check(bool(real_m), f"real guards_manifest.json loads with zero duplicate keys ({len(real_m)} entries)")
with tempfile.TemporaryDirectory() as tmp:
    dup_path = os.path.join(tmp, "dup_manifest.json")
    with open(dup_path, "w") as f:
        f.write('{"a.py": {"env": "login"}, "a.py": {"env": "setup"}}\n')
    refused_dup = False
    try:
        run_guards._load_json_no_dup_keys(dup_path)
    except ValueError:
        refused_dup = True
    check(refused_dup, "load_manifest refuses duplicate keys in guards_manifest.json")

# longest first: by the newest measured time, a guard never measured before all others
if MUTANT == "no_longest_first":
    run_guards.longest_first = lambda todo, out: todo
with tempfile.TemporaryDirectory() as tmp:
    for name, res in (("guards_a.json", {"a.py": 50.0, "b.py": 1.0, "c.py": 9.0}), ("guards_b.json", {"b.py": 99.0})):
        with open(os.path.join(tmp, name), "w") as f:
            json.dump({"results": [{"guard": g, "seconds": s, "status": "pass"} for g, s in res.items()]}, f)
        os.utime(os.path.join(tmp, name), (1, 1 if name == "guards_a.json" else 2))
    todo = [(g, {}) for g in ("c.py", "a.py", "new.py", "b.py")]
    order = [p for p, _ in run_guards.longest_first(todo, tmp)]
check(order == ["new.py", "b.py", "a.py", "c.py"], f"longest first, the newest time wins, unmeasured first: {order}")

# Signal-killed mutant (e.g. OOM SIGKILL -9) must be classified as crashed, not caught
sig_v = run_guards.mutant_verdict(-9, "")
check(sig_v == "crashed", f"signal-killed mutant (-9): verdict {sig_v!r}, want 'crashed'")

# an unbuilt job venv is a counted skip (exit 0) and fails under --strict: a green run cannot hide unchecked guards
if MUTANT == "strict_ignored":
    run_guards.exit_code = lambda results, unlisted, missing, strict=False: 0
skipped = run_guards.run_one("fake.py", {"env": "venv:__no_such_venv__"}, root)
check(skipped["status"] == "skip", f"a guard of an unbuilt venv is 'skip' ({skipped['status']!r})")
check(run_guards.exit_code([skipped], [], []) == 0, "a skip alone: exit 0 by default")
check(run_guards.exit_code([skipped], [], [], strict=True) == 1, "a skip under --strict: exit 1")

from _guardlib import source_mutant  # noqa: E402

# an unmentioned venv name is refused; the typo below is in a test file, which the scan must not read
used = run_guards.manifest_venvs(real_m)
literals = run_guards.recipe_literals(root)
check(used <= literals, f"every venv of the manifest is mentioned, missing {sorted(used - literals)}")
refusal_off = contextlib.nullcontext()
if MUTANT == "unknown_venv_allowed":
    refusal_off = source_mutant(run_guards, "select", "if unknown:", "if 0:")
typo = {"gpu_guard.py": {"env": "venv:moshi_family_venv_v1x", "gpu": True}}
refused = ""
with refusal_off:
    try:
        run_guards.select(root, typo, None, 0)
    except SystemExit as e:
        refused = str(e)
check("moshi_family_venv_v1x" in refused, f"a misspelled venv in the manifest is refused by name: {refused!r}")
with tempfile.TemporaryDirectory() as tmp:  # nothing built there
    unbuilt = run_guards.run_one("fake.py", {"env": "venv:moshi_family_venv_v1"}, tmp)
real_todo = run_guards.select(root, real_m, None, 0)[0]
check(bool(real_todo), f"select() accepts the real manifest's venvs ({len(real_todo)} guards to run)")
check(unbuilt["status"] == "skip", f"a mentioned, unbuilt venv stays a skip: {unbuilt['status']!r}")

# a mutant of a guard pytest runs is an error: pytest's exit 4 on the unknown --mutant read as caught

refusal = 'if spec.get("must_fail") and argv[1:3] == ["-m", "pytest"]:'
old_code = source_mutant(run_guards, "run_one", refusal, "if False:") if MUTANT == "pytest_mutant_run" else None
_cmd = run_guards.command
run_guards.command = lambda p, s, r: ([sys.executable, "-m", "pytest", "-q", p, *s["args"]], dict(os.environ))
try:
    with old_code or contextlib.nullcontext():
        pm = run_guards.run_one("test_x.py", {"env": "module", "args": ["--mutant", "m"], "must_fail": True}, root)
finally:
    run_guards.command = _cmd
check(pm["status"] == "error", f"a mutant run of a pytest-run guard is 'error' ({pm['status']!r}: {pm['tail'][:80]})")

# run() itself starts the guards longest first (one worker; select and run_one faked)
call = "    todo = longest_first(todo, args.out)\n"
order_off = source_mutant(run_guards, "run", call, "") if MUTANT == "run_unordered" else None
started = []
real = run_guards.select, run_guards.run_one
run_guards.select = lambda root, m, only, gpu: ([(g, {"env": "login"}) for g in ("c.py", "a.py", "b.py")], [], [], [])
run_guards.run_one = lambda p, s, r, srv=None: started.append(p) or {"guard": p, "status": "pass", "seconds": 0}
try:
    with tempfile.TemporaryDirectory() as tmp, order_off or contextlib.nullcontext():
        with open(os.path.join(tmp, "guards_a.json"), "w") as f:
            measured = [{"guard": g, "seconds": t, "status": "pass"} for g, t in (("a.py", 5), ("b.py", 9))]
            json.dump({"results": measured}, f)
        run_guards.run(root, SimpleNamespace(jobs=1, gpu=0, only=None, mutants=False, strict=False, out=tmp))
finally:
    run_guards.select, run_guards.run_one = real
check(started == ["c.py", "b.py", "a.py"], f"run() starts the unmeasured guard, then the longest: {started}")

# a guard run() starts dumps no core: the soft limit is raised first, as a login shell has it
core_on = contextlib.nullcontext()
if MUTANT == "core_dumps":
    limit = "    resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))\n"
    core_on = source_mutant(run_guards, "run", limit, "")
saved_core = resource.getrlimit(resource.RLIMIT_CORE)
real_select = run_guards.select
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "fake_core.py")
    with open(path, "w") as f:
        f.write("import resource\nprint('core limit', resource.getrlimit(resource.RLIMIT_CORE)[0])\n")
    run_guards.select = lambda root, m, only, gpu: ([(path, {"env": "login"})], [], [], [])
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (saved_core[1], saved_core[1]))
        with core_on:
            run_guards.run(root, SimpleNamespace(jobs=1, gpu=0, only=None, mutants=False, strict=False, out=tmp))
        with open(run_guards.recent_reports(tmp)[-1]) as f:
            seen_limit = json.load(f)["results"][0]["tail"].strip()
    finally:
        run_guards.select = real_select
        resource.setrlimit(resource.RLIMIT_CORE, saved_core)
# a hard limit of 0 could not be raised above: the check would see nothing
check(saved_core[1] != 0 and seen_limit == "core limit 0",
      f"a guard run() starts dumps no core: {seen_limit!r} (hard limit {saved_core[1]}, must not be 0)")  # fmt: skip

# --testnode forwards --strict to the run it starts on the node
sent = []
real_sub_run = run_guards.subprocess.run
real_makedirs = run_guards.os.makedirs
run_guards.os.makedirs = lambda *a, **k: None  # testnode makes the log dir under /hpcwork: absent on other hosts
run_guards.subprocess.run = lambda cmd, *a, **k: (
    sent.append(cmd[-1] if cmd[0] == "ssh" else ""),
    run_guards.subprocess.CompletedProcess(cmd, 0),
)[1]
try:
    from types import SimpleNamespace as NS

    strict = MUTANT != "testnode_drops_strict"
    run_guards.testnode(root, NS(testnode="n1", gpu=1, out="/x", jobs=None, only=None, mutants=False, strict=strict))
finally:
    run_guards.subprocess.run = real_sub_run
    run_guards.os.makedirs = real_makedirs
launch = [c for c in sent if "run_guards.py" in c]
check(bool(launch) and "--strict" in launch[0], f"testnode forwards --strict ({launch})")

# shared_graph guards run in forks of their config's graph server (here one loading nothing): exit code, output, the
# SLURM stubs and the timeout as in a guard's own process. A server lost after its load fails the guard (no silent
# rerun: an interrupt must not restart it); one that never got ready leaves the guard to run on its own.
if MUTANT == "fork_unused":
    run_guards.GraphServer.run = lambda self, argv, env, timeout: None
if MUTANT == "fork_drops_env":
    _fork_run = run_guards.GraphServer.run
    run_guards.GraphServer.run = lambda self, a, env, t: _fork_run(self, a, dict(env, GUARD_SLURM_LOG="/dev/null"), t)
if MUTANT == "fork_timeout_no_kill":
    run_guards.os.killpg = lambda pid, sig: None
if MUTANT == "fork_lost_reruns_cold":
    _fork_run2 = run_guards.GraphServer.run
    run_guards.GraphServer.run = lambda self, a, e, t: None if not self.ok else _fork_run2(self, a, e, t)
with tempfile.TemporaryDirectory() as tmp:
    pidfile = os.path.join(tmp, "sleep.pid")
    bodies = {
        "ok": "import os\nprint('parent', os.getppid())\n",
        "bad": "import sys\nprint('nope')\nsys.exit(3)\n",
        "slurm": "import subprocess\nsubprocess.run(['squeue'])\n",
        "hang": f"import subprocess, time\nopen({pidfile!r}, 'w').write(str(subprocess.Popen(['sleep', '60']).pid))\n"
        "time.sleep(60)\n",
    }
    paths = {}
    for name, body in bodies.items():
        paths[name] = os.path.join(tmp, f"fake_{name}.py")
        with open(paths[name], "w") as f:
            f.write(body)
    spec = {"env": "login", "shared_graph": "cfg.py"}
    servers = {"cfg.py": run_guards.GraphServer(*run_guards.command(paths["ok"], spec, root), root, [])}
    try:
        ok, bad, slurm = (run_guards.run_one(paths[k], spec, root, servers) for k in ("ok", "bad", "slurm"))
        hang = run_guards.run_one(paths["hang"], dict(spec, timeout=3), root, servers)
        server = servers["cfg.py"].p.pid
        servers["cfg.py"].p.kill()
        servers["cfg.py"].p.wait()
        for _ in range(100):  # until its reader saw it end
            if not servers["cfg.py"].ok:
                break
            time.sleep(0.02)
        lost = run_guards.run_one(paths["ok"], spec, root, servers)
    finally:
        servers["cfg.py"].close()
    # a server that never gets ready (its config cannot load here): the guard runs on its own
    servers = {"cfg.py": run_guards.GraphServer(*run_guards.command(paths["ok"], spec, root), root, ["no/such.py"])}
    try:
        cold = run_guards.run_one(paths["ok"], spec, root, servers)
    finally:
        servers["cfg.py"].close()
    check(ok["status"] == "pass" and f"parent {server}" in ok["tail"], f"a shared_graph guard runs in a fork: {ok}")
    check(bad["status"] == "fail" and "nope" in bad["tail"], f"its exit code and output come back: {bad}")
    check(slurm["status"] == "fail" and "ran SLURM commands" in slurm["tail"], f"the SLURM stubs see it: {slurm}")
    with open(pidfile) as f:
        sleeper = int(f.read())

    def running(pid):  # a zombie is dead
        with contextlib.suppress(OSError), open(f"/proc/{pid}/stat") as f:
            return f.read().split()[2] != "Z"
        return False

    for _ in range(40):
        if not running(sleeper):
            break
        time.sleep(0.05)
    alive = running(sleeper)
    if alive:
        os.kill(sleeper, 9)
    check(
        hang["status"] == "timeout" and not alive,
        f"a timeout kills the fork and its children: {hang['status']}, {alive=}",
    )
    check(lost["status"] == "fail" and "graph server ended" in lost["tail"], f"lost server: fail, no rerun: {lost}")
    check(cold["status"] == "pass" and "parent" in cold["tail"], f"server never ready: it runs alone: {cold}")

# a fork never outlives run_guards: close() (also on Ctrl-C) kills a running one, and so does the server itself when
# its stdin closes (run_guards killed, its finally skipped)
if MUTANT == "close_leaves_forks":
    run_guards.GraphServer.close = lambda self: self.p.kill()


def fork_ends(stop) -> bool:
    """A fork of a fresh server running a 60 s guard: is it gone within 5 s of ``stop(server)``?"""
    with tempfile.TemporaryDirectory() as tmp:
        pidf, path = os.path.join(tmp, "pid"), os.path.join(tmp, "fake_long.py")
        with open(path, "w") as f:
            f.write(f"import os, time\nopen({pidf!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n")
        argv, env = run_guards.command(path, {"env": "login"}, root)
        srv = run_guards.GraphServer(argv, env, root, [])
        srv.ready.wait(30)
        with socket.socket(socket.AF_UNIX) as s:  # straight to the server: only its own cleanup can end the fork
            s.connect(srv.sock)
            f = s.makefile("rw")
            f.write(json.dumps({"argv": [path], "env": env, "out": os.path.join(tmp, "out")}) + "\n")
            f.flush()
            pid = json.loads(f.readline())["pid"]
            for _ in range(200):
                if os.path.exists(pidf) and os.path.getsize(pidf):
                    break
                time.sleep(0.05)
            stop(srv)
            for _ in range(100):
                if not running(pid):
                    break
                time.sleep(0.05)
        gone = not running(pid)
        if not gone:
            os.kill(pid, 9)
        srv.close()
        return gone


check(fork_ends(lambda s: s.close()), "close() kills a running fork")
check(fork_ends(lambda s: s.p.stdin.close()), "the server kills its forks and exits when its stdin closes")

# run() starts one graph server per shared config (from the spec) and stops it; one that cannot start (no interpreter)
# or never gets ready leaves its guards to run on their own, the run goes on, and the report has it as an error
import graph_server  # noqa: E402

no_server = aborts = contextlib.nullcontext()
if MUTANT == "run_no_server":
    no_server = source_mutant(run_guards, "graph_servers", "if cfg and cfg not in servers and", "if 0 and")
if MUTANT == "server_error_aborts":
    err = "                except OSError as e:\n"
    aborts = source_mutant(run_guards, "graph_servers", err, err.replace("OSError", "KeyError"))
quiet_failure = contextlib.nullcontext()
if MUTANT == "server_failure_silent":
    quiet_failure = source_mutant(run_guards, "run", "for c, why in failed.items()]", "for c, why in {}.items()]")
made, seen = [], []


class FakeServer:
    def __init__(self, argv, env, root, configs):
        if configs == ["broken.py"]:
            raise FileNotFoundError(argv[0])
        made.append(configs)
        self.was_ready, self.log = configs != ["c/never.py"], ["ModuleNotFoundError: no c\n"]

    def close(self):
        made.append("closed")


real = run_guards.select, run_guards.run_one, run_guards.GraphServer
specs = [("g.py", {"env": "setup", "graph": True, "shared_graph": "a/cfg.py"}),
         ("h.py", {"env": "setup", "graph": True, "shared_graph": "broken.py"}),
         ("k.py", {"env": "setup", "graph": True, "shared_graph": "c/never.py"})]  # fmt: skip
run_guards.select = lambda root, m, only, gpu: (specs, [], [], [])


def fake_run_one(path, spec, root, servers=None):
    seen.append((path, sorted(servers or {})))
    return {"guard": path, "status": "pass", "seconds": 0}


run_guards.run_one = fake_run_one
run_guards.GraphServer = FakeServer
try:
    with tempfile.TemporaryDirectory() as tmp, no_server, aborts, quiet_failure:
        code = run_guards.run(root, SimpleNamespace(jobs=1, gpu=0, only=None, mutants=False, strict=False, out=tmp))
        with open(run_guards.recent_reports(tmp)[-1]) as f:
            rows = {r["guard"]: r for r in json.load(f)["results"]}
except FileNotFoundError:
    code, rows = None, {}
finally:
    run_guards.select, run_guards.run_one, run_guards.GraphServer = real
served = sorted(seen) == [("g.py", ["a/cfg.py", "c/never.py"]), ("h.py", ["a/cfg.py", "c/never.py"]),
                          ("k.py", ["a/cfg.py", "c/never.py"])]  # fmt: skip
check(made == [["a/cfg.py"], ["c/never.py"], "closed", "closed"] and served, f"one server per shared config: {made}")
errs = {g: r["status"] for g, r in rows.items() if g.startswith("graph_server")}
check(code == 1 and errs == {"graph_server broken.py": "error", "graph_server c/never.py": "error"},
      f"a server that cannot start or never gets ready is an error of the run: {code}, {errs}")  # fmt: skip
# in the fork the server's config loads as a no-op, any other is refused
if MUTANT == "fork_loads_other_config":
    graph_server.shared_load = lambda configs: lambda filenames=None: None
load = graph_server.shared_load(["recipe/a/cfg.py"])
try:
    load(["recipe/b/other.py"])
    refused_other = False
except RuntimeError:
    refused_other = True
check(load("recipe/a/cfg.py") is None and refused_other, "a fork loads the server's config as a no-op, refuses another")

# --gpu N exceeding CUDA_VISIBLE_DEVICES must fail fast instead of deadlocking CardPool.take
saved_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
refused_pool = False
with tempfile.TemporaryDirectory() as tmp_out:
    try:
        from types import SimpleNamespace

        run_guards.run(
            root,
            SimpleNamespace(jobs=1, gpu=2, only=["__nonexistent_guard__"], mutants=False, strict=False, out=tmp_out),
        )
    except SystemExit as e:
        refused_pool = "CUDA_VISIBLE_DEVICES" in str(e)
    finally:
        if saved_cvd is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved_cvd
check(refused_pool, "run_guards --gpu 2 under CUDA_VISIBLE_DEVICES=0 fails fast (no CardPool deadlock)")

# a run that leaves a new entry in the setup root fails and names it; caches and the steward's files do not count
if MUTANT == "strays_ignored":
    run_guards.new_root_entries = lambda root, seen: []


def writing_run_one(path, spec, root, servers=None):
    for name in (path, "__pycache__", "steward_log.jsonl"):
        with open(os.path.join(root, name), "w") as f:
            f.write("x")
    return {"guard": "g.py", "status": "pass", "seconds": 0, "env": "login", "tail": ""}


real = run_guards.select, run_guards.run_one
run_guards.run_one = writing_run_one
try:
    for wrote, want in (("progress.json", 1), ("steward_state.json", 0)):
        run_guards.select = lambda r, m, only, gpu, w=wrote: ([(w, {"env": "login"})], [], [], [])
        with tempfile.TemporaryDirectory() as fake_root, tempfile.TemporaryDirectory() as tmp:
            code = run_guards.run(fake_root, SimpleNamespace(jobs=1, gpu=0, only=None, mutants=False, strict=False,
                                                             out=tmp))  # fmt: skip
            with open(run_guards.recent_reports(tmp)[-1]) as f:
                named = [s["name"] for s in json.load(f).get("strays", [])]
        check(code == want and named == [wrote][:want], f"a guard writing {wrote} into the root: {code}, {named}")
finally:
    run_guards.select, run_guards.run_one = real

print(f"\n{'ALL OK' if not FAILS else 'FAILED: ' + str(FAILS)}")
sys.exit(1 if FAILS else 0)

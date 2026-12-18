"""``run_guards.py``'s mutant verdict: a mutant counts as caught only when the guard failed through a check. Fake
guards are run through the real ``run_one``: a mutant that makes the guard raise ``TypeError`` / ``ImportError`` is
``crashed``, an ``AssertionError`` or ``FAIL`` lines then exit 1 are ``caught``, exit 0 is ``survived``, exit 2 is
``error``. ``--mutant old_rule`` swaps in the old verdict (any nonzero exit but 2 = caught): the crash cases fail.
Also: a guard's env gets ``HF_HOME`` from ``settings.py``'s ``SPEECH_LLM_HF_HOME`` when the shell has none (a JSC batch
job: offline ``hf_hub_download`` then looked in ``~/.cache`` and every real-model guard crashed, 2026-12-18);
``--mutant no_hf_home`` drops it again.

    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_run_guards.py [--mutant old_rule|no_hf_home]
"""

import argparse
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_guards  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mutant", choices=["old_rule", "no_hf_home"])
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

print(f"\n{'ALL OK' if not FAILS else 'FAILED: ' + str(FAILS)}")
sys.exit(1 if FAILS else 0)

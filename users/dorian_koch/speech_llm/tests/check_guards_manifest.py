"""``guards_manifest.py``: each subcommand on a real file in a temp dir, and the real manifest is canonical.
``--mutant M`` breaks the tool one way and the check must fail: ``unsorted_write`` (writer keeps insertion order),
``check_ignores_format`` (``check`` accepts a hand-indented file), ``no_validate`` (a bad entry is written),
``dup_ok`` (``check`` accepts duplicate keys), ``rename_copies`` (rename keeps the old key).

    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_guards_manifest.py [--mutant M]
"""

import argparse
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import guards_manifest as gm  # noqa: E402
import run_guards  # noqa: E402

def read(path):
    with open(path) as fh:
        return json.load(fh)


ap = argparse.ArgumentParser()
ap.add_argument(
    "--mutant", choices=["unsorted_write", "check_ignores_format", "no_validate", "dup_ok", "rename_copies"]
)
MUTANT = ap.parse_args().mutant

if MUTANT == "unsorted_write":
    gm.render = lambda m: json.dumps(m, indent=2, ensure_ascii=False) + "\n"
if MUTANT == "check_ignores_format":
    _orig_problems = gm.problems
    gm.problems = lambda path=gm.MANIFEST: [p for p in _orig_problems(path) if "not canonical" not in p]
if MUTANT == "no_validate":
    gm.validate = lambda m: []
if MUTANT == "dup_ok":
    run_guards._load_json_no_dup_keys = read
if MUTANT == "rename_copies":
    _orig_main = gm.main

    def _main(argv=None):
        if argv and "rename" in argv:
            m = read(argv[1])
            old, new = argv[-2:]
            m[new] = m[old]
            gm.write_manifest(m, argv[1])
            return 0
        return _orig_main(argv)

    gm.main = _main

FAILS = []


def text_of(path):
    with open(path) as fh:
        return fh.read()


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def refused(argv):
    try:
        gm.main(argv)
    except SystemExit as e:
        return bool(e.code)
    return False


A, B = "recipe/x/check_a.py", "recipe/x/check_b.py"
with tempfile.TemporaryDirectory() as tmp:
    f = os.path.join(tmp, "m.json")

    def run(*argv):
        return gm.main(["--manifest", f, *argv])

    def load():
        return read(f)

    with open(f, "w") as fh:  # hand-written: indent 4, unsorted
        json.dump({B: {"env": "login"}, A: {"env": "setup", "mutants": ["m1"]}}, fh, indent=4)
    check(run("check") == 1, "check refuses a non-canonical file")
    run("fmt")
    check(list(load()) == [A, B] and run("check") == 0, "fmt sorts keys and check then passes")
    text = text_of(f)
    run("fmt")
    check(text_of(f) == text, "fmt is idempotent")

    run(
        "add",
        "recipe/x/check_c.py",
        "--venv",
        "moshi_family_venv_v1",
        "--gpus",
        "2",
        "--timeout",
        "900",
        "--mutant",
        "z",
        "--mutant",
        "a",
    )
    c = load()["recipe/x/check_c.py"]
    check(
        c == {"env": "venv:moshi_family_venv_v1", "gpu": True, "gpus": 2, "timeout": 900, "mutants": ["z", "a"]},
        f"add builds the entry ({c})",
    )
    check(refused(["--manifest", f, "add", A]), "add refuses an existing guard")
    check(refused(["--manifest", f, "add", "x.txt"]), "add refuses a non-.py path")
    check(refused(["--manifest", f, "set", A, "env", '"nope"']), "set refuses an invalid env")
    check(refused(["--manifest", f, "set", A, "bogus", "1"]), "set refuses an unknown field")
    check(refused(["--manifest", f, "set", A, "shared_graph", '"recipe/c.py"']), "set refuses shared_graph, no graph")
    check(refused(["--manifest", f, "set", A, "shared_graph", "true"]), "set refuses a shared_graph that is no config")
    check(load()[A]["env"] == "setup", "a refused edit writes nothing")

    run("set", A, "timeout", "600")
    check(load()[A]["timeout"] == 600, "set sets a field")
    run("set", A, "timeout", "null")
    check("timeout" not in load()[A], "set null deletes a field")
    run("add-mutant", A, "m0", "m1")
    check(load()[A]["mutants"] == ["m1", "m0"], "add-mutant appends, skipping existing")
    run("remove-mutant", A, "m1", "m0")
    check("mutants" not in load()[A], "remove-mutant drops the emptied list")
    check(refused(["--manifest", f, "remove-mutant", A, "m1"]), "remove-mutant refuses a missing name")

    m = load()
    m[B] = [{"env": "setup"}, {"env": "setup", "graph": True}]
    gm.write_manifest(m, f)
    run("add-mutant", B, "g1", "--spec", "1")
    check(load()[B][1]["mutants"] == ["g1"] and "mutants" not in load()[B][0], "--spec picks a list item")

    before = load()
    run("rename", A, "recipe/x/check_aa.py")
    after = load()
    check("recipe/x/check_aa.py" in after and A not in after and len(after) == len(before), "rename moves the key")
    check(list(after) == sorted(after), "rename keeps the file sorted")
    run("remove", "recipe/x/check_aa.py")
    check("recipe/x/check_aa.py" not in load(), "remove drops the entry")

    with open(f, "w") as fh:
        fh.write('{"a.py": {"env": "login"}, "a.py": {"env": "setup"}}\n')
    check(run("check") == 1 and any("duplicate" in p for p in gm.problems(f)), "check refuses duplicate keys")

real = gm.problems()
check(not real, f"the real guards_manifest.json is canonical and valid ({real[:2]})")
print(f"\n{'ALL OK' if not FAILS else 'FAILED: ' + str(FAILS)}")
sys.exit(1 if FAILS else 0)

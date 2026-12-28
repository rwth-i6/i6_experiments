"""``_guardlib`` fails when it should: each helper is run against the case it exists to catch (nothing raised, the
wrong message, a mutant that is not applied or misses a caller that imported the function by name, an attribute
left patched after an exception).

    CUDA_HOME=/usr .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_guardlib.py
"""

import functools
import os
import sys
import tempfile
import types

sys.path[:0] = ["recipe", "recipe/sisyphus"]
from _guardlib import expect_fail, family_sources, patched, raises, run_job, run_selftest, source_mutant  # noqa: E402

FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def fails(fn, exc=AssertionError):
    """True iff ``fn()`` raises ``exc`` (the guard-of-the-guard)."""
    try:
        fn()
    except exc:
        return True
    return False


def boom(exc, msg=""):
    def f():
        raise exc(msg)

    return f


# ---- raises
check(raises(lambda: None) is None, "raises: nothing raised -> None (the guard's check fails)")
check(raises(boom(ValueError, "bad x")) == "bad x", "raises: a refusal -> its message")
check(bool(raises(boom(RuntimeError))), "raises: an empty message is still truthy")
check(
    fails(lambda: raises(boom(TypeError, "x")), TypeError), "raises: a TypeError (a bug) propagates, is not a refusal"
)
check(
    fails(lambda: raises(boom(ValueError, "x"), exc=RuntimeError), ValueError),
    "raises: a wrong exception type propagates",
)
check(raises(boom(ValueError, "a b c"), ValueError, match="b c") == "a b c", "raises: match found -> message")
check(
    fails(lambda: raises(boom(ValueError, "other"), ValueError, match="b c")), "raises: wrong message -> AssertionError"
)
check(raises(boom(KeyboardInterrupt, "k"), KeyboardInterrupt) == "k", "raises: exc may be a BaseException")


# ---- patched
class Base:
    def f(self):
        return "base"

    @staticmethod
    def s():
        return "static"


class Sub(Base):
    pass


mod = types.SimpleNamespace(v=1)
with patched(mod, "v", 2):
    inside = mod.v
check((inside, mod.v) == (2, 1), "patched: value inside, restored after")
try:
    with patched(mod, "v", 3):
        raise KeyError
except KeyError:
    pass
check(mod.v == 1, "patched: restored when the block raises")
try:
    with patched(Sub, "f", lambda self: "mutant"):
        inside = Sub().f()
        raise KeyError
except KeyError:
    pass
check(
    inside == "mutant" and "f" not in vars(Sub) and Sub().f() == "base",
    "patched: an inherited attribute is removed again",
)
with patched(Base, "s", staticmethod(lambda: "mutant")):
    inside = Base.s()
check(
    inside == "mutant" and Base.s() == "static" and isinstance(vars(Base)["s"], staticmethod),
    "patched: a staticmethod is restored as itself",
)
check(fails(lambda: patched(mod, "typo", 1).__enter__(), AttributeError), "patched: a missing attribute is refused")


# ---- source_mutant
class Calc:
    def total(self, a, b):
        return a + b


with source_mutant(Calc, "total", "a + b", "a - b"):
    inside = Calc().total(5, 3)
check(inside == 2 and Calc().total(5, 3) == 8, "source_mutant: the mutated source runs, the original is restored")
try:
    with source_mutant(Calc, "total", "a + b", "a * b"):
        raise KeyError
except KeyError:
    pass
check(Calc().total(5, 3) == 8, "source_mutant: restored when the block raises")
check(
    fails(lambda: source_mutant(Calc, "total", "a - b", "x").__enter__()),
    "source_mutant: an `old` that is absent is refused",
)
check(
    fails(lambda: source_mutant(Calc, "total", "a", "x").__enter__()),
    "source_mutant: an `old` that occurs twice is refused",
)
check(Calc().total(5, 3) == 8, "source_mutant: a refused mutant leaves the class untouched")

# a mutant must reach every name bound to the function, not only ``owner.name``: a caller that imported it by name
# and a table holding it kept the original under the old rebinding, so a guard's mutant could never fail
with tempfile.TemporaryDirectory() as tmp:
    with open(os.path.join(tmp, "guardlib_lib.py"), "w") as f:
        f.write("def answer():\n    return 'original'\n")
    with open(os.path.join(tmp, "guardlib_user.py"), "w") as f:
        f.write("from guardlib_lib import answer\nTABLE = {'a': answer}\n\n\ndef call():\n    return answer()\n")
    sys.path.insert(0, tmp)
    import guardlib_lib  # noqa: E402
    import guardlib_user  # noqa: E402

    sys.path.remove(tmp)
    with source_mutant(guardlib_lib, "answer", "'original'", "'mutant'"):
        inside = guardlib_user.call(), guardlib_user.TABLE["a"]()
    check(inside == ("mutant", "mutant"), f"source_mutant: reaches a `from m import f` caller and a table ({inside})")
    check(guardlib_user.call() == "original", "source_mutant: the importer's function is restored")


def suffixed(f):
    @functools.wraps(f)
    def wrapper(*a):
        return f(*a) + "!"

    return wrapper


class Child(Base):
    @suffixed
    def f(self):
        return "child of " + super().f()

    def kind(self):
        return Child.__name__


def make_scaled(k):
    def scaled(x):
        return x * k

    return scaled


with source_mutant(Child, "f", '"child of "', '"mutant of "'):
    inside = Child().f()
check(
    inside == "mutant of base!" and Child().f() == "child of base!",
    f"source_mutant: a decorated method with super() ({inside})",
)
with source_mutant(Child, "kind", "Child.__name__", "Child.__name__ + '?'"):
    inside = Child().kind()
check(inside == "Child?", f"source_mutant: a method naming its own class reaches the real class ({inside})")
closures = types.SimpleNamespace(scaled=make_scaled(3))
with source_mutant(closures, "scaled", "x * k", "x * k + 1"):
    inside = closures.scaled(2)
check(inside == 7 and closures.scaled(2) == 6, f"source_mutant: a closure keeps its cells ({inside})")
with source_mutant(Base, "s", '"static"', '"mutant"'):
    inside = Base.s()
check(inside == "mutant" and isinstance(vars(Base)["s"], staticmethod), "source_mutant: a staticmethod")
check(
    fails(lambda: source_mutant(Child, "f", "@suffixed", "").__enter__()),
    "source_mutant: a decorator line is refused (use patched)",
)


# ---- expect_fail
expect_fail(boom(ValueError, "the reason"), "reason")
check(fails(lambda: expect_fail(lambda: None, "reason")), "expect_fail: nothing raised -> AssertionError")
check(
    fails(lambda: expect_fail(boom(ValueError, "another"), "reason")), "expect_fail: another message -> AssertionError"
)


def wrapped():
    try:
        raise ValueError("inner reason")
    except ValueError as e:
        raise RuntimeError("generator failed") from e


expect_fail(wrapped, "inner reason")
check(True, "expect_fail: the text may sit in the cause chain")

# ---- run_job
with tempfile.TemporaryDirectory() as tmp:
    from datasets import Dataset

    cwd = os.getcwd()
    job = types.SimpleNamespace()
    job.run = lambda: Dataset.from_dict({"a": [1, 2]}).save_to_disk(job.out_dir.get_path())
    ds = run_job(job, "sub", tmp)
    check(len(ds) == 2 and os.getcwd() == cwd, "run_job: the saved dataset comes back, cwd restored")
    job.run = boom(RuntimeError, "job died")
    check(
        fails(lambda: run_job(job, "sub2", tmp), RuntimeError) and os.getcwd() == cwd,
        "run_job: a failing job propagates and cwd is restored",
    )

# ---- run_selftest: a guard script that passes plain, fails under mutant "caught", passes under "missed"
with tempfile.TemporaryDirectory() as tmp:
    script = os.path.join(tmp, "toy_guard.py")
    with open(script, "w") as f:
        f.write("import sys\nsys.exit(1 if sys.argv[1:] == ['--mutant', 'caught'] else 0)\n")
    check(run_selftest(script, ["caught"]) == 0, "run_selftest: baseline passes, the mutant is caught -> 0")
    check(run_selftest(script, ["caught", "missed"]) == 1, "run_selftest: a mutant that passes -> 1")
    check(run_selftest(script, []) == 0, "run_selftest: no mutants, a passing baseline -> 0")
    with open(script, "w") as f:
        f.write("import sys\nsys.exit(1)\n")
    check(run_selftest(script, ["caught"]) == 1, "run_selftest: a failing baseline -> 1")

with tempfile.TemporaryDirectory() as setup:
    fd = os.path.join(setup, "recipe", "speech_llm", "full_duplex")
    for rel in ("internal_models/haru/sft.py", "internal_models/newmodel/finetune_launcher.py", "common/tool.py"):
        os.makedirs(os.path.dirname(os.path.join(fd, rel)), exist_ok=True)
        open(os.path.join(fd, rel), "w").close()
    with (
        open("recipe/speech_llm/full_duplex/legacy_names.py") as src,
        open(os.path.join(fd, "legacy_names.py"), "w") as f,
    ):
        f.write(src.read())
    keys = set(family_sources(setup))
    check(
        keys == {"haru/sft.py", "internal_models/newmodel/finetune_launcher.py"},
        f"family_sources: a moved file keeps its old name, a new model's file is walked, other files are not ({keys})",
    )

print(f"\n{'ALL OK' if not FAILS else 'FAILED: ' + str(FAILS)}")
sys.exit(1 if FAILS else 0)

"""Helpers shared by the guards in this directory, so a guard's "can fail" machinery exists once and is itself guarded
(``check_guardlib.py``). A guard imports them with ``from _guardlib import raises`` (the guard's directory is
``sys.path[0]`` when it runs as a script). Module-level imports are the standard library only: a guard that needs
``sisyphus`` or ``datasets`` still inserts its own paths."""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import inspect
import os
import pathlib
import re
import subprocess
import sys
import textwrap
import types

#: What a guard's "this must be refused" check accepts unless it names the type: the refusals the recipe code raises.
REFUSALS = (ValueError, AssertionError, RuntimeError)


def raises(fn, exc=REFUSALS, match=None):
    """Call ``fn()``: the message (never empty, so truthy) of the ``exc`` it raised, ``None`` if it returned.

    ``match`` is a substring the message must contain, else an ``AssertionError`` (a refusal for the wrong reason is
    never a pass). An exception that is not an ``exc`` propagates: a ``TypeError`` is a bug, not a refusal."""
    try:
        fn()
    except exc as e:
        msg = str(e)
        if match is not None and match not in msg:
            raise AssertionError(f"raised {type(e).__name__} without {match!r}: {msg[:200]!r}") from e
        return (msg or type(e).__name__)[:120]
    return None


@contextlib.contextmanager
def patched(obj, name, value):
    """``obj.name = value`` inside the block, put back afterwards even if the block raises (an attribute the object
    only inherits is removed again, not left shadowed). The attribute must already exist (a typo patches nothing)."""
    getattr(obj, name)
    try:
        own = name in vars(obj)
    except TypeError:  # __slots__ objects
        own = True
    saved = vars(obj)[name] if own and hasattr(obj, "__dict__") else getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, saved) if own else delattr(obj, name)


@contextlib.contextmanager
def source_mutant(owner, name, old, new):
    """The function ``owner.name`` runs its own source with ``old`` (exactly once, in the body) replaced by ``new``
    inside the block, restored after.

    The mutant replaces the function's code object in place, so every reference to the function runs it: a caller
    that did ``from m import f``, a dict holding ``f``, a decorator's wrapper. (Rebinding ``owner.name`` reached only
    callers that look the name up on ``owner``.) Methods, staticmethods, classmethods and ``functools.wraps``
    decorators are unwrapped to the function; a decorator line itself is not mutable here, use ``patched``.

    :param owner: the module or class whose ``__dict__`` holds ``name``"""
    fn = _plain_function(owner.__dict__[name])
    raw = inspect.getsource(fn)
    src = textwrap.dedent(raw)  # ``old`` and ``new`` are written against the dedented source
    start = re.search(rf"^[ \t]*(async\s+)?def\s+{fn.__name__}\b", src, re.M).start()  # decorators dropped
    assert src.count(old) == 1 and src[start:].count(old) == 1, f"{name}: {old!r} is not in its body exactly once"

    # compile it at its own indentation (multi-line strings unchanged) where it was defined: the same free variables
    # (closure cells) and, for a method, inside a class of the same name (``super()``, ``__private`` mangling)
    pad = raw[: len(raw.split("\n")[0]) - len(src.split("\n")[0])]
    code = textwrap.indent(src[start:].replace(old, new), pad)
    ind = " " * (len(code) - len(code.lstrip()))
    free = [v for v in fn.__code__.co_freevars if v != "__class__"]
    if not ind:  # a module-level function
        scope = [code]
    elif isinstance(owner, type):
        cls = "__" + owner.__name__.lstrip("_")  # mangles as the real class, which it must not shadow
        scope = ["def _scope():", *(f" {v} = None" for v in free), f" class {cls}:", code, f" return vars({cls})"]
    else:
        scope = ["def _scope():", *(f"{ind}{v} = None" for v in free), code, f"{ind}return locals()"]
    ns: dict = {}
    exec(compile("\n".join(scope), f"<mutant {name}>", "exec"), fn.__globals__, ns)
    mutant = ns[fn.__name__] if not ind else ns["_scope"]()[fn.__name__]
    assert mutant.__code__.co_freevars == fn.__code__.co_freevars, f"{name}: the mutant changes the closure variables"

    saved = fn.__code__, fn.__defaults__, fn.__kwdefaults__
    fn.__code__, fn.__defaults__, fn.__kwdefaults__ = mutant.__code__, mutant.__defaults__, mutant.__kwdefaults__
    try:
        yield
    finally:
        fn.__code__, fn.__defaults__, fn.__kwdefaults__ = saved


def _plain_function(obj):
    """The plain function behind a staticmethod, classmethod or ``functools.wraps`` decorator (``torch.no_grad``)."""
    fn = inspect.unwrap(getattr(obj, "__func__", obj))
    assert isinstance(fn, types.FunctionType), f"source_mutant mutates functions, not {type(fn).__name__}"
    return fn


class FakePath:
    """A ``tk.Path`` / ``tk.Variable`` stand-in for a plain path, to call a Job's ``run()`` without Sisyphus:
    ``get_path()``, ``get()``, ``str()`` and ``os.fspath()`` all give the path as a string."""

    def __init__(self, path):
        self.path = str(path)

    def get_path(self) -> str:
        return self.path

    get = __str__ = __fspath__ = get_path

    def __repr__(self) -> str:
        return f"FakePath({self.path!r})"


def expect_fail(fn, text):
    """``fn()`` must raise with ``text`` in the message or its cause (``datasets`` wraps generator errors)."""
    try:
        fn()
    except Exception as e:
        chain, x = [], e
        while x is not None:
            chain.append(str(x))
            x = x.__cause__ or x.__context__
        assert any(text in m for m in chain), chain
        return
    raise AssertionError(f"expected a failure containing {text!r}")


def run_selftest(script: str, mutants, tail: int = 800) -> int:
    """0 iff ``script`` passes plain and fails with each ``--mutant m`` of ``mutants`` (exit codes), else 1 + output."""
    for label, extra in [("baseline", []), *[(f"mutant:{m}", ["--mutant", m]) for m in mutants]]:
        r = subprocess.run([sys.executable, script, *extra], capture_output=True, text=True, check=False)
        ok = (r.returncode == 0) == (label == "baseline")
        print(f"{'PASS' if ok else 'FAIL'} selftest {label} (rc={r.returncode})", flush=True)
        if not ok:
            print(r.stdout[-tail:], r.stderr[-tail:], flush=True)
            return 1
    return 0


def run_job(job, sub, tmp):
    """Run a Sisyphus job's ``run()`` inside ``tmp`` with ``out_dir`` / ``out_summary`` there; the dataset it saved."""
    from datasets import load_from_disk
    from sisyphus import tk

    job.out_dir = tk.Path(os.path.join(tmp, sub))
    job.out_summary = tk.Path(os.path.join(tmp, sub + "_summary.json"))
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        job.run()
    finally:
        os.chdir(cwd)
    return load_from_disk(os.path.join(tmp, sub))


@functools.cache
def _legacy_names(setup: str) -> types.ModuleType:
    """``full_duplex/legacy_names.py`` of the setup at ``setup`` (standard library only), loaded by path."""
    path = os.path.join(setup, "recipe", "speech_llm", "full_duplex", "legacy_names.py")
    spec = importlib.util.spec_from_file_location("_guard_legacy_names", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def moved_source(setup: str, old: str) -> str:
    """The current path of ``moshi_family/<old>`` (a ``.py`` file or a directory), wherever the moves put it."""
    ln = _legacy_names(setup)
    stem = old[: -len(".py")] if old.endswith(".py") else old.rstrip("/")
    new = ln.full_name(ln.PREFIX + "moshi_family." + stem.replace("/", "."))
    path = os.path.join(setup, "recipe", *new.split("."))
    return path + ".py" if old.endswith(".py") else path


def old_source_name(setup: str, path: str) -> str | None:
    """``path`` (a file under ``full_duplex/``) as its path below ``moshi_family/`` before the moves, else ``None``."""
    ln = _legacy_names(setup)
    lib = os.path.realpath(os.path.join(setup, "recipe", "speech_llm"))
    rel = ln.old_path("speech_llm/" + os.path.relpath(os.path.realpath(path), lib))
    head = "speech_llm/full_duplex/moshi_family/"
    return rel[len(head) :] if rel.startswith(head) else None


def framework_roots(setup: str) -> list[pathlib.Path]:
    """The package roots of the model framework below ``full_duplex/`` (where moshi_family's files went)."""
    fd = pathlib.Path(setup, "recipe", "speech_llm", "full_duplex")
    return [fd / top for top in ("moshi_family", "common", "data", "internal_models", "external_models")]


def family_sources(setup: str) -> dict[str, pathlib.Path]:
    """Every ``.py`` of the model framework: ``{its path below moshi_family/ before the moves: current path}``; a
    file under ``internal_models/`` or ``external_models/`` never there is keyed by its ``full_duplex/`` path."""
    fd = os.path.join(setup, "recipe", "speech_llm", "full_duplex")
    out = {}
    for root in framework_roots(setup):
        top = root.name
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for fn in (f for f in files if f.endswith(".py")):
                path = os.path.join(dirpath, fn)
                key = old_source_name(setup, path)
                if key is None and top.endswith("_models"):
                    key = os.path.relpath(path, fd)
                if key is not None:
                    out[key] = pathlib.Path(path)
    return dict(sorted(out.items()))

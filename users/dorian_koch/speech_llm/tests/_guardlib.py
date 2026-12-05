"""Helpers shared by the guards in this directory, so a guard's "can fail" machinery exists once and is itself guarded
(``check_guardlib.py``). A guard imports them with ``from _guardlib import raises`` (the guard's directory is
``sys.path[0]`` when it runs as a script). Module-level imports are the standard library only: a guard that needs
``sisyphus`` or ``datasets`` still inserts its own paths."""

from __future__ import annotations

import contextlib
import inspect
import os
import sys
import textwrap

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
    """``owner.name`` recompiled from its own source with ``old`` (exactly once) replaced by ``new``, restored after."""
    fn = owner.__dict__[name]
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(old) == 1, (name, old)
    ns: dict = {}
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), sys.modules[fn.__module__].__dict__, ns)
    setattr(owner, name, ns[name])
    try:
        yield
    finally:
        setattr(owner, name, fn)


def expect_fail(fn, text):
    """``fn()`` must raise with ``text`` in the message or its cause (``datasets`` wraps generator errors)."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        chain, x = [], e
        while x is not None:
            chain.append(str(x))
            x = x.__cause__ or x.__context__
        assert any(text in m for m in chain), chain
        return
    raise AssertionError(f"expected a failure containing {text!r}")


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

"""Guard: every worker PYTHONPATH is built by ``lib.import_root.worker_pythonpath`` (entries, the import root, the
inherited value), and every job module builds its worker's env through ``common.worker_env``.

Why (duplication audit item 8, 2026-10-12): the idiom ``prefix + (os.pathsep + env["PYTHONPATH"] if ... else "")``
was hand-rolled in six places; since 2026-12-31 the one builder also adds the import root, so every worker can import
``i6_experiments`` and ``speech_llm`` by package name. Jobs that pass ``extra_env={"PYTHONPATH": ...}`` to
``run_worker_script`` REPLACE the inherited value on purpose (standalone worker scripts in their own venvs) and keep
the import root.

Checks:
  [1] ``worker_pythonpath`` semantics: entries first, then the import root, the old value kept after them, each path
      once, no stray separator;
  [2] the REAL callers, driven with a PYTHONPATH set and unset: ``worker_env`` (all ``pythonpath=`` modes),
      ``run_worker_script`` with and without a replacing ``extra_env`` PYTHONPATH, Fisher's NeMo words pass (import
      root only), ``mtr_duplexbench._pythonpath_env``, and the ``run()`` of ``VoicePromptCodes`` /
      ``EvalVoiceCodes`` / ``TurnBenchScore`` (``subprocess.run`` intercepted; the env it would have received is
      inspected);
  [3] no module under ``speech_llm/`` or ``full_duplex/sis_recipe/`` hand-rolls the idiom again, and none sets or
      drops a ``PYTHONPATH`` in an env (``env["PYTHONPATH"] = x``, ``.pop("PYTHONPATH")``, ``{**os.environ,
      "PYTHONPATH": x}``) other than through ``worker_pythonpath``;
  [4] the job callers of [2] hand their worker the HF cache of ``common`` (``HF_HOME`` / ``HF_HUB_CACHE``), whatever
      the manager's env says (code review 2026-12-03, B7: nine job modules copied ``os.environ`` themselves and so
      dropped ``HF_HUB_CACHE``; harmless only while the manager env exports the same ``HF_HOME``);
  [5] no job module under ``speech_llm/`` (``tests/`` and the in-job ``workers/`` aside) copies ``os.environ``
      (``dict(os.environ)``, ``os.environ.copy()``, ``{**os.environ}``) outside :data:`OWN_ENV`;
  [6] ``ChatterboxInferenceV2``'s worker imports ``speech_llm.full_duplex`` with the job's env and no PYTHONPATH.

CAN FAIL: the self-test re-runs [2] with a ``worker_pythonpath`` that drops the import root and one that drops the
inherited value, [3] on in-memory copies of ``common.py`` with the old hand-rolled line put back and of
``fisher_prep.py`` with its old ``env.pop("PYTHONPATH")``, and [5] on an in-memory copy of ``fdb.py`` with its old
``dict(os.environ)`` put back; each must be flagged. [4] failed on the job modules before they used ``worker_env``
(2026-12-07).

Run from the setup root, no GPU, ~10 s:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/job_env/check_pythonpath_prepend.py
"""

import ast
import contextlib
import os
import re
import sys
import tempfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

import i6_experiments.users.dorian_koch.speech_llm.common as common  # noqa: E402
import i6_experiments.users.dorian_koch.speech_llm.fisher_prep as fisher  # noqa: E402
import i6_experiments.users.dorian_koch.speech_llm.lib.import_root as ir  # noqa: E402
import i6_experiments.users.dorian_koch.speech_llm.mtr_duplexbench as mtr  # noqa: E402
import i6_experiments.users.dorian_koch.speech_llm.persona_prompts as pp  # noqa: E402
import i6_experiments.users.dorian_koch.speech_llm.selfplay_bench as sb  # noqa: E402
import i6_experiments.users.dorian_koch.speech_llm.tts as tts  # noqa: E402
import i6_experiments.users.dorian_koch.speech_llm.turnbench as tb  # noqa: E402

SPEECH_LLM = SETUP / "recipe" / "i6_experiments" / "users" / "dorian_koch" / "speech_llm"
FULL_DUPLEX = SETUP / "recipe" / "speech_llm" / "full_duplex"
#: other users' code (not ours to change) and frozen upstream snapshots (ruff.toml's extend-exclude)
OTHER_DIRS = (
    "sis_recipe/schmitt",
    "sis_recipe/datasets",
    "sis_recipe/train",
    "model/schmitt",
    "external_models/flmaudio",
)
OTHER_USERS = tuple(f"speech_llm/full_duplex/{d}/" for d in OTHER_DIRS)
#: modules that bind ``worker_pythonpath`` at import (patched there for the self-test); the jobs reach it through
#: ``common.worker_env`` / ``run_worker_script``
BINDERS = (common,)
ROOT = ir.import_root()
#: (module, function) allowed to copy ``os.environ``: the builder itself, the generic server launcher (its callers pass
#: their env), and an ``ldd`` probe of a binary (``LD_LIBRARY_PATH`` only, no Python worker)
OWN_ENV = {
    ("common.py", "worker_env"),
    ("common.py", "managed_subprocess_server"),
    ("tts.py", "ldd_stray_deps"),
}
#: the hand-rolled spellings that existed before the helper
HANDROLLED = re.compile(
    r"os\.pathsep\s*\+\s*env\[\s*[\"']PYTHONPATH[\"']\s*\]\)?\s*if\s+env\.get\(\s*[\"']PYTHONPATH|"
    r"\{os\.pathsep\}\{existing\}"
)
OLD = "/old/a" + os.pathsep + "/old/b"


class _Captured(Exception):
    def __init__(self, env):
        self.env = env


class _Stub:
    """Any attribute a job's run() reads: paths answer ``get()``/``get_path()``, lists iterate empty."""

    def __init__(self, path="/stub"):
        self._p = path

    def get(self):
        return self._p

    def get_path(self):
        return self._p

    def __iter__(self):
        return iter(())

    def __str__(self):
        return self._p


def _fake_job(cls, **attrs):
    job = object.__new__(cls)
    for k, v in attrs.items():
        object.__setattr__(job, k, v)
    return job


def _env_of_run(module, job, call=None) -> dict:
    """The env ``job.run()`` (or ``call()``) hands to ``module.subprocess.run`` (intercepted before anything is
    spawned)."""
    real = module.subprocess.run

    def fake(cmd, *a, env=None, **kw):
        raise _Captured(env)

    module.subprocess.run = fake
    try:
        (call or job.run)()
    except _Captured as c:
        return c.env
    finally:
        module.subprocess.run = real
    raise AssertionError(f"{type(job).__name__} never called subprocess.run")


def _script_env(extra_env=None) -> dict:
    """The env ``common.run_worker_script`` gives its script."""
    return _env_of_run(
        common,
        None,
        lambda: common.run_worker_script("/venv/python", "/w.py", [], log_label="t", extra_env=extra_env),
    )


def _fisher_words_env() -> dict:
    """The env of ``FisherTwoSidedCodes.words``' NeMo pass (Parakeet words)."""
    job = _fake_job(
        fisher.FisherTwoSidedCodes,
        asr_python=_Stub("/venv/python"),
        calls=_Stub(),
        shard=0,
        num_shards=1,
        sph2pipe_path=_Stub(),
        sph_dirs=[],
        transcript_dirs=[],
        asr_model="m",
        asr_batch=1,
        out_words=_Stub(),
    )
    return _env_of_run(common, job, job.words)


def _tts_worker_env(tmp: str) -> dict:
    """The env ``ChatterboxInferenceV2._run`` gives its worker, built without spawning anything."""
    job = _fake_job(
        tts.ChatterboxInferenceV2,
        config={},
        chunk=1,
        qwen3_slots=1,
        in_hfs=None,
        in_hf=_Stub(),
        out_hf=_Stub(),
        keep_columns=[],
        out_stats=_Stub(os.path.join(tmp, "stats.json")),
        speaker_dir=_Stub(),
        speaker_alias={},
        venv_python_path=_Stub("/venv/python"),
        annotate_python_path=_Stub("/venv/python"),
        parakeet_python_path=None,
        stress_python_path=None,
        qwen3_tts_python_path=None,
        shard=None,
        id_prefix=None,
        ffmpeg_path=_Stub(),
    )
    hooks = []

    def launcher(python_exe, script_path, args_for, *, log_label, env_hook):
        hooks.append(env_hook)
        raise _Captured(None)

    real = tts.run_worker_script_per_gpu, tts.add_torchcodec_to_env
    tts.run_worker_script_per_gpu = launcher
    tts.add_torchcodec_to_env = lambda env, **kw: None  # library paths of a real FFmpeg build and venv
    try:
        with contextlib.suppress(_Captured):
            job._run(tmp)
        assert hooks, "ChatterboxInferenceV2._run never started its worker"
        env = common.worker_env(offline=False, pythonpath=None, hf_cache=True)
        hooks[0](env)
        return env
    finally:
        tts.run_worker_script_per_gpu, tts.add_torchcodec_to_env = real


def check_tts_worker_import(tmp: str) -> list[str]:
    """[6]: a fresh interpreter with the job's env imports the worker's package; without the prefix it must fail."""
    import subprocess

    def imports(env) -> bool:
        cmd = [sys.executable, "-c", "import speech_llm.full_duplex.data.sft_row_schema"]
        return subprocess.run(cmd, env=env, cwd=tmp, capture_output=True, check=False).returncode == 0

    env = _with_pythonpath(None, lambda: _tts_worker_env(tmp))
    bad = []
    if imports({k: v for k, v in env.items() if k != "PYTHONPATH"}):
        bad.append("speech_llm imports with no PYTHONPATH at all: this check cannot tell")
    if not imports(env):
        bad.append(f"the worker's env (PYTHONPATH={env.get('PYTHONPATH')!r}) cannot import speech_llm.full_duplex")
    return bad


def _with_pythonpath(value, fn):
    saved = os.environ.get("PYTHONPATH")
    try:
        if value is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = value
        return fn()
    finally:
        if saved is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = saved


def callers(tmp: str) -> dict:
    """{caller name: (expected entries ahead of the import root, inherits the old value, fn() -> env)} -- the REAL
    code paths."""
    pred = os.path.join(tmp, "pred.jsonl")
    Path(pred).write_text("")
    voice_kw = {"voice_sec": 4.0, "venv_python_path": _Stub("/venv/python"), "out_dir": _Stub(os.path.join(tmp, "o"))}
    return {
        "worker_env(pythonpath=None)": (
            "",
            True,
            lambda: common.worker_env(offline=False, pythonpath=None, hf_cache=False),
        ),
        "run_worker_script": ("", True, _script_env),
        "run_worker_script(extra_env PYTHONPATH)": ("/x/y", False, lambda: _script_env({"PYTHONPATH": "/x/y"})),
        "FisherTwoSidedCodes.words (NeMo)": ("", False, _fisher_words_env),
        "worker_env(pythonpath='moshi')": (
            common.moshi_pythonpath(),
            True,
            lambda: common.worker_env(offline=False, hf_cache=False),
        ),
        "worker_env(pythonpath='lib')": (
            common.speech_llm_src(),
            True,
            lambda: common.worker_env(offline=False, pythonpath="lib", hf_cache=False),
        ),
        "worker_env(pythonpath='/x/y')": (
            "/x/y",
            True,
            lambda: common.worker_env(offline=False, pythonpath="/x/y", hf_cache=False),
        ),
        "mtr_duplexbench._pythonpath_env": (common.speech_llm_src(), True, mtr._pythonpath_env),
        "VoicePromptCodes.run": (
            common.moshi_pythonpath(),
            True,
            lambda: _env_of_run(pp, _fake_job(pp.VoicePromptCodes, episode_shard_dirs=[], **voice_kw)),
        ),
        "EvalVoiceCodes.run": (
            common.moshi_pythonpath(),
            True,
            lambda: _env_of_run(
                sb,
                _fake_job(
                    sb.EvalVoiceCodes,
                    n=1,
                    seed=0,
                    subset="s",
                    repo="r",
                    revision="v",
                    min_active=0.5,
                    **voice_kw,
                ),
            ),
        ),
        "ChatterboxInferenceV2._run": ("", True, lambda: _tts_worker_env(tmp)),
        "TurnBenchScore.run": (
            tmp,
            True,
            lambda: _env_of_run(
                tb,
                _fake_job(
                    tb.TurnBenchScore,
                    repo=_Stub(tmp),
                    predictions_rel="pred.jsonl",
                    predictions_path=None,
                    venv_python=_Stub("/venv/python"),
                    dataset=None,
                ),
            ),
        ),
    }


def check_callers(tmp: str) -> list[str]:
    bad = []
    for name, (prefix, inherits, fn) in callers(tmp).items():
        got_old = _with_pythonpath(OLD, fn).get("PYTHONPATH")
        got_none = _with_pythonpath(None, fn).get("PYTHONPATH")
        want_old = os.pathsep.join(filter(None, [prefix, ROOT, OLD if inherits else ""]))
        want_none = os.pathsep.join(filter(None, [prefix, ROOT]))
        if got_old != want_old:
            bad.append(f"{name}: with PYTHONPATH={OLD!r} got {got_old!r}, want {want_old!r}")
        if got_none != want_none:
            bad.append(f"{name}: with no PYTHONPATH got {got_none!r}, want {want_none!r}")
    return bad


def check_hf_cache(tmp: str) -> list[str]:
    """[4]: the job callers' env carries common's HF cache even when the manager's env points elsewhere."""
    want = {"HF_HOME": common.HF_HOME_DIR.get(), "HF_HUB_CACHE": common.HF_CACHE_DIR.get()}
    saved = {k: os.environ.get(k) for k in want}
    bad = []
    try:
        os.environ.update({"HF_HOME": "/elsewhere", "HF_HUB_CACHE": "/elsewhere/hub"})
        for name, (_prefix, _inherits, fn) in callers(tmp).items():
            if name.startswith(("worker_env(", "run_worker_script", "Fisher")):  # not job envs, or [2]'s hf_cache=False
                continue
            env = fn()
            got = {k: env.get(k) for k in want}
            if got != want:
                bad.append(f"{name}: {got}, want {want}")
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return bad


def _copies_environ(node) -> bool:
    """``dict(os.environ)``, ``os.environ.copy()`` or ``{**os.environ, ...}``."""

    def is_environ(n):
        return isinstance(n, ast.Attribute) and n.attr == "environ" and getattr(n.value, "id", "") == "os"

    if isinstance(node, ast.Call):
        f = node.func
        if getattr(f, "id", "") == "dict" and node.args and is_environ(node.args[0]):
            return True
        return isinstance(f, ast.Attribute) and f.attr == "copy" and is_environ(f.value)
    return isinstance(node, ast.Dict) and any(k is None and is_environ(v) for k, v in zip(node.keys, node.values))


def check_own_env(texts: dict[str, str]) -> list[str]:
    """[5]: {relative path: source} -> every ``os.environ`` copy outside :data:`OWN_ENV`."""
    bad = []
    for name, src in texts.items():
        tree = ast.parse(src)
        for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))] + [tree]:
            top = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.ClassDef))]
            body = fn.body if fn is not tree else top
            for node in (m for b in body for m in ast.walk(b)):
                where = (Path(name).name, getattr(fn, "name", "<module>"))
                if _copies_environ(node) and where not in OWN_ENV:
                    bad.append(f"{name}:{node.lineno} ({where[1]}): own os.environ copy -- use common.worker_env")
    return sorted(set(bad))


def _job_sources() -> dict[str, str]:
    files = [p for p in SPEECH_LLM.rglob("*.py") if "__pycache__" not in p.parts]
    skip = ("tests", "workers")
    return {
        str(p.relative_to(SPEECH_LLM)): p.read_text() for p in files if p.relative_to(SPEECH_LLM).parts[0] not in skip
    }


def _is_builder_call(node) -> bool:
    f = getattr(node, "func", None)
    return isinstance(node, ast.Call) and (getattr(f, "id", "") or getattr(f, "attr", "")) == "worker_pythonpath"


def _pythonpath_sets(tree) -> list[int]:
    """Lines that set or drop an env's PYTHONPATH other than through ``worker_pythonpath``."""

    def is_key(n):
        return isinstance(n, ast.Constant) and n.value == "PYTHONPATH"

    def is_environ(n):
        return isinstance(n, ast.Attribute) and n.attr == "environ" and getattr(n.value, "id", "") == "os"

    lines = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            hit = any(isinstance(t, ast.Subscript) and is_key(t.slice) for t in targets)
            if hit and (isinstance(node, ast.AugAssign) or not _is_builder_call(node.value)):
                lines.append(node.lineno)
        elif isinstance(node, ast.Call):
            pop = getattr(node.func, "attr", "") == "pop" and node.args and is_key(node.args[0])
            kw = getattr(node.func, "id", "") == "dict" and node.args and is_environ(node.args[0])
            kw = kw and any(k.arg == "PYTHONPATH" and not _is_builder_call(k.value) for k in node.keywords)
            if pop or kw:
                lines.append(node.lineno)
        elif isinstance(node, ast.Dict) and any(k is None and is_environ(v) for k, v in zip(node.keys, node.values)):
            if any(is_key(k) and not _is_builder_call(v) for k, v in zip(node.keys, node.values)):
                lines.append(node.lineno)
        elif isinstance(node, ast.DictComp) and any(is_key(n) for n in ast.walk(node)):
            lines.append(node.lineno)  # os.environ minus PYTHONPATH
    return lines


def check_source(texts: dict[str, str]) -> list[str]:
    bad = []
    for name, src in texts.items():
        for ln, line in enumerate(src.splitlines(), 1):
            if HANDROLLED.search(line):
                bad.append(f"{name}:{ln}: hand-rolled PYTHONPATH prepend -- use worker_pythonpath")
        if not name.startswith(OTHER_USERS):
            bad += [f"{name}:{ln}: PYTHONPATH set or dropped by hand -- use worker_pythonpath"
                    for ln in _pythonpath_sets(ast.parse(src))]  # fmt: skip
    return bad


def _sources() -> dict[str, str]:
    files = [p for d in (SPEECH_LLM, FULL_DUPLEX) for p in d.rglob("*.py") if "__pycache__" not in p.parts]
    return {
        str(p.relative_to(SETUP / "recipe")): p.read_text()
        for p in files
        if "tests" not in p.relative_to(SETUP / "recipe").parts
    }


def _patched(fn, impl):
    saved = [(m, m.worker_pythonpath) for m in BINDERS]
    try:
        for m in BINDERS:
            m.worker_pythonpath = impl
        return fn()
    finally:
        for m, f in saved:
            m.worker_pythonpath = f


def main():
    failed = False
    p, sep = ir.worker_pythonpath, os.pathsep
    sem = {
        "no entries, no old value": (p(), ROOT),
        "entries first, empty old value": (p("/a", inherited=""), f"/a{sep}{ROOT}"),
        "old value kept after the root": (p("/a", inherited=f"/b{sep}/c"), f"/a{sep}{ROOT}{sep}/b{sep}/c"),
        "joined entries split, each path once": (p(f"/a{sep}/b", "/a", inherited=ROOT), f"/a{sep}/b{sep}{ROOT}"),
    }
    for what, (got, want) in sem.items():
        ok = got == want
        failed |= not ok
        print(f"[{'ok' if ok else 'FAIL'}] [1] worker_pythonpath: {what}: {got!r}")

    with tempfile.TemporaryDirectory() as tmp:
        bad = check_callers(tmp)
        n = len(callers(tmp))
        failed |= bool(bad)
        print(
            f"[{'ok' if not bad else 'FAIL'}] [2] {n} real callers: entries, the import root, the old value"
            + "".join(f"\n   - {b}" for b in bad)
        )

        src = _sources()
        bad3 = check_source(src)
        failed |= bool(bad3)
        print(
            f"[{'ok' if not bad3 else 'FAIL'}] [3] {len(src)} recipe modules, PYTHONPATH only via worker_pythonpath"
            + "".join(f"\n   - {b}" for b in bad3)
        )

        bad4 = check_hf_cache(tmp)
        failed |= bool(bad4)
        print(f"[{'ok' if not bad4 else 'FAIL'}] [4] the job callers carry common's HF cache"
              + "".join(f"\n   - {b}" for b in bad4))  # fmt: skip
        jobs = _job_sources()
        bad5 = check_own_env(jobs)
        failed |= bool(bad5)
        print(f"[{'ok' if not bad5 else 'FAIL'}] [5] {len(jobs)} job modules, no own os.environ copy"
              + "".join(f"\n   - {b}" for b in bad5))  # fmt: skip
        bad6 = check_tts_worker_import(tmp)
        failed |= bool(bad6)
        print(f"[{'ok' if not bad6 else 'FAIL'}] [6] the speech worker's env imports speech_llm.full_duplex"
              + "".join(f"\n   - {b}" for b in bad6))  # fmt: skip

        # self-test: each mutation must be flagged
        def no_root(*entries, inherited=None):
            return os.pathsep.join(filter(None, [*entries, inherited]))

        def no_inherited(*entries, inherited=None):
            return p(*entries)

        inheriting = {name for name, (_p, inherits, _f) in callers(tmp).items() if inherits}
        for what, impl, want in (
            ("a builder that DROPS the import root", no_root, set(callers(tmp))),
            ("a builder that DROPS the inherited value", no_inherited, inheriting),
        ):
            got = _patched(lambda: check_callers(tmp), impl)
            hit = {g.split(":")[0] for g in got}
            ok = hit == want
            failed |= not ok
            print(f"[{'ok' if ok else 'FAIL'}] can fail: {what:46s} -> {len(hit)}/{len(want)} callers flagged")
        got = _patched(lambda: check_tts_worker_import(tmp), lambda *e, inherited=None: inherited or "")
        ok = len(got) == 1 and "cannot import" in got[0]
        failed |= not ok
        print(f"[{'ok' if ok else 'FAIL'}] can fail: {'a builder that DROPS every entry':46s} -> "
              f"{(got or ['NOT flagged'])[0][:100]}")  # fmt: skip
        key = "i6_experiments/users/dorian_koch/speech_llm/common.py"
        new = 'env["PYTHONPATH"] = worker_pythonpath(*filter(None, [prefix]), inherited=env.get("PYTHONPATH"))'
        old = 'env["PYTHONPATH"] = prefix + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")'
        key2 = "i6_experiments/users/dorian_koch/speech_llm/fisher_prep.py"
        new2, old2 = 'env["PYTHONPATH"] = worker_pythonpath()', 'env.pop("PYTHONPATH", None)'
        for what, k, a, b in (("the old hand-rolled line put back", key, new, old),
                              ("Fisher's old pop of PYTHONPATH put back", key2, new2, old2)):  # fmt: skip
            assert a in src[k], f"self-test: {k} lacks {a!r} -- update the mutation"
            got = check_source({k: src[k].replace(a, b, 1)})
            ok = bool(got)
            failed |= not ok
            print(f"[{'ok' if ok else 'FAIL'}] can fail: {what:46s} -> {(got or ['NOT flagged'])[0][:100]}")
        new5, old5 = "env = worker_env(offline=False, pythonpath=None)", "env = dict(os.environ)"
        assert new5 in jobs["fdb.py"], "self-test: fdb.py no longer calls worker_env -- update the mutation"
        got = check_own_env({"fdb.py": jobs["fdb.py"].replace(new5, old5, 1)})
        ok = bool(got)
        failed |= not ok
        print(f"[{'ok' if ok else 'FAIL'}] can fail: {'fdb.py with its own dict(os.environ) back':46s} -> "
              f"{(got or ['NOT flagged'])[0][:100]}")  # fmt: skip
    if failed:
        sys.exit(1)
    print("\nevery worker PYTHONPATH through worker_pythonpath, every job env through common.worker_env")


if __name__ == "__main__":
    main()

"""Guard: no hardcoded setup root, user home or HF cache path in our code; each comes from one place.

Code review 2026-12-03, B12: ``qwen3_tts_fast.MODEL`` (a snapshot path in the shared HF cache), ``speech_inference``'s
FDB dataset and ``moshi_client``'s server cwd (``/home/tt201262/setups/2026-01-speech-llm/projects/...``), the HumDial
venv's base interpreter (``/home/tt201262/.local/...``), ``dryrun_loader``'s ``sys.path``; also ``unmute_backend`` /
``audex_audioqa``'s own copies of the HF cache. Each worked on i6-rz only and breaks on a setup move or another user.
None is hashed by its path (``tk.Path(hash_overwrite=...)``, ``CreateVenv(hash_overwrite=...)``, run-side strings).

  [1] SCAN. No string constant (docstrings aside) under ``speech_llm/`` (i6_experiments) or ``full_duplex/`` (our
      code: ``moshi_family``, ``sis_recipe/doriank``, ``analysis_tools``, ...; tests and vendored ``upstream/`` aside)
      holds a :data:`FORMS` path outside :data:`ALLOWED`. The HF cache lives in ``common.HF_HOME_DIR`` /
      ``HF_CACHE_DIR``, the setup's checkouts under ``common.projects_dir()``.
  [2] RESOLVERS. ``common.projects_dir()`` is ``projects/`` beside the recipe root and holds ``moshi`` and the FDB
      dataset; ``moshi_client.moshi_server`` (``managed_subprocess_server`` intercepted) runs the from-source server
      in ``projects_dir()/moshi``; ``qwen3_tts_fast.MODEL`` (the real module in a fresh interpreter) is under
      the ``HF_HUB_CACHE`` of its env; ``dryrun_loader.py`` run from another directory gets past its imports (it
      stops on the missing config argument, not a ``ModuleNotFoundError``).

CAN FAIL: [1] on an in-memory copy of ``moshi_client.py`` with its old literal put back; [1] and [2] failed on the code
before the fix (2026-12-07).

Setup venv, CPU, ~20 s::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/job_env/check_no_cluster_paths.py
"""

import ast
import contextlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

from i6_experiments.users.dorian_koch.speech_llm import common, moshi_client  # noqa: E402

SPEECH_LLM = SETUP / "recipe" / "i6_experiments" / "users" / "dorian_koch" / "speech_llm"
FULL_DUPLEX = SETUP / "recipe" / "speech_llm" / "full_duplex"
#: the path forms that name one cluster / user / setup
FORMS = re.compile(r"/home/tt201262\b|common_hf_home")
#: (file name, why) allowed to spell one
ALLOWED = {
    "common.py": "THE place: HF_HOME_DIR / HF_CACHE_DIR",
    "legacy_path_hash.py": "hashed: the setup location frozen into legacy job hashes",
}
#: dirs not scanned: guards, vendored upstream code, other users' code under full_duplex/
SKIP_DIRS = {"tests", "upstream", "__pycache__", "model", "train", "datasets"}
FAILS: list[str] = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def _docstrings(tree) -> set[int]:
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body:
            first = n.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                out.add(id(first.value))
    return out


def scan(texts: dict[str, str]) -> list[str]:
    """{relative path: source} -> every non-docstring string constant with a :data:`FORMS` path."""
    bad = []
    for name, src in texts.items():
        if Path(name).name in ALLOWED:
            continue
        tree = ast.parse(src)
        docs = _docstrings(tree)
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
                m = FORMS.search(n.value)
                if m:
                    bad.append(f"{name}:{n.lineno}: {m.group(0)!r} in {n.value[:70]!r}")
    return bad


def sources() -> dict[str, str]:
    out = {}
    for root in (SPEECH_LLM, FULL_DUPLEX):
        for p in root.rglob("*.py"):
            rel = p.relative_to(root)
            if SKIP_DIRS & set(rel.parts[:-1]) and not str(rel).startswith("sis_recipe/doriank"):
                continue
            out[f"{root.name}/{rel}"] = p.read_text()
    return out


def check_scan():
    print("[1] scan")
    src = sources()
    bad = scan(src)
    check(
        not bad,
        f"{len(src)} modules: no hardcoded setup / home / HF-cache path" + "".join(f"\n     - {b}" for b in bad),
    )
    key = "speech_llm/moshi_client.py"
    new = 'os.path.join(projects_dir(), "moshi")'
    if new in src.get(key, ""):
        old = '"/home/tt201262/setups/2026-01-speech-llm/projects/moshi"'
        got = scan({key: src[key].replace(new, old, 1)})
        check(bool(got), f"CAN FAIL: moshi_client.py with its old literal back -> {(got or ['NOT flagged'])[0][:90]}")
    else:
        check(False, "CAN FAIL: moshi_client.py no longer resolves through projects_dir -- update the mutation")


def check_resolvers():
    print("[2] resolvers")
    proj = common.projects_dir() if hasattr(common, "projects_dir") else None
    check(proj == os.path.join(os.path.dirname(common.recipe_root()), "projects")
          and os.path.isdir(os.path.join(proj, "moshi"))
          and os.path.isdir(os.path.join(proj, "Full-Duplex-Bench", "v1_v1.5", "dataset", "v1.0")),
          f"projects_dir() = {proj}: beside the recipe root, holds moshi and the FDB dataset")  # fmt: skip

    seen = {}

    @contextlib.contextmanager
    def fake_server(cmd, *, cwd=None, **kw):
        seen["cwd"] = cwd
        yield

    real = moshi_client.managed_subprocess_server
    moshi_client.managed_subprocess_server = fake_server
    saved = os.environ.pop("MOSHI_SERVER_CWD", None)
    try:
        with moshi_client.moshi_server():
            pass
    finally:
        moshi_client.managed_subprocess_server = real
        if saved is not None:
            os.environ["MOSHI_SERVER_CWD"] = saved
    check(proj is not None and seen.get("cwd") == os.path.join(proj, "moshi"),
          f"moshi_server (from source) runs in projects_dir()/moshi: {seen.get('cwd')}")  # fmt: skip

    q3 = SPEECH_LLM / "workers" / "tts"
    probe = f"import sys; sys.path.insert(0, {str(q3)!r}); import qwen3_tts_fast; print(qwen3_tts_fast.MODEL)"
    with tempfile.TemporaryDirectory() as hub:
        r = subprocess.run([sys.executable, "-c", probe], env={**os.environ, "HF_HUB_CACHE": hub},
                           capture_output=True, text=True, check=False)  # fmt: skip
        model = r.stdout.strip()
        check(r.returncode == 0 and model.startswith(hub + os.sep) and model.endswith(
              "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base/snapshots/fd4b254389122332181a7c3db7f27e918eec64e3"),
              f"qwen3_tts_fast.MODEL under the env's HF_HUB_CACHE: {model or r.stderr.strip()[-150:]}")  # fmt: skip

    with tempfile.TemporaryDirectory() as elsewhere:
        r = subprocess.run([sys.executable, str(FULL_DUPLEX / "analysis_tools" / "dryrun_loader.py")], cwd=elsewhere,
                           env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                           capture_output=True, text=True, check=False)  # fmt: skip
        tail = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""
        check("IndexError" in tail, f"dryrun_loader.py from another dir: past its imports ({tail[:100]})")


def main() -> int:
    check_scan()
    check_resolvers()
    print(f"FAILED: {len(FAILS)}" if FAILS else "ALL PASS")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

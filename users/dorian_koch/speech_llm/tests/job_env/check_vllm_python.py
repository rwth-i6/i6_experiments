"""Guard: vLLM server interpreter, tiktoken-rs cache env, and CUDA-graph capture cap.

Checks:
  - ``common.vllm_python`` resolves the vLLM 0.30 squashfs image from job/copied cwds and fails loudly if missing.
  - ``common.vllm_server`` sets per-user ``TIKTOKEN_RS_CACHE_DIR`` without mutating the caller's env.
  - ``common.vllm_server`` caps ``max_cudagraph_capture_size`` to ``--max-num-seqs`` (< 512) unless
    ``enforce_eager`` is set or the caller already passed ``--compilation-config``.

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python \
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/job_env/check_vllm_python.py [--mutant NAME]
"""

from __future__ import annotations

import argparse
import contextlib
import getpass
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from unittest import mock

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.chdir(SETUP)

from i6_experiments.users.dorian_koch.speech_llm import common  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import knowledge_benchmark as kb  # noqa: E402

sys.path.insert(0, str(Path(__file__).absolute().parent.parent))
from _guardlib import source_mutant  # noqa: E402

FAKE = """
import json, os, socket, sys, time
port = int(sys.argv[sys.argv.index("--port") + 1])
d = os.environ.get("TIKTOKEN_RS_CACHE_DIR")
json.dump(
    {"TIKTOKEN_RS_CACHE_DIR": d, "exists": bool(d) and os.path.isdir(d), "argv": sys.argv[1:]},
    open(os.environ["FAKE_VLLM_OUT"], "w"),
)
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("localhost", port))
s.listen()
print("Uvicorn running on fake", flush=True)
time.sleep(300)
"""


def _compilation_configs(cmd: list[str]) -> list[dict]:
    out: list[dict] = []
    for i, arg in enumerate(cmd):
        if arg == "--compilation-config" and i + 1 < len(cmd):
            out.append(json.loads(cmd[i + 1]))
        elif arg.startswith("--compilation-config="):
            out.append(json.loads(arg.split("=", 1)[1]))
    return out


def _capture_vllm_cmd(hf_model: str, **kwargs) -> list[str]:
    captured: list[list[str]] = []

    @contextlib.contextmanager
    def _spy_managed(cmd, **_kw):
        captured.append(list(cmd))
        yield

    with (
        mock.patch.object(common, "managed_subprocess_server", side_effect=_spy_managed),
        mock.patch.object(common, "vllm_python", return_value=sys.executable),
        mock.patch.object(common, "pick_free_port", return_value=19999),
        mock.patch.object(common, "visible_gpus", return_value=[0]),
        mock.patch.object(common, "_hf_model_cached", return_value=False),
        common.vllm_server(hf_model, **kwargs),
    ):
        pass
    assert len(captured) == 1, f"expected 1 server launch, got {len(captured)}"
    return captured[0]


def run() -> None:
    image = os.path.join(os.getcwd(), common._VLLM_VENV_JOB, "output", "venv", "bin", "python")
    assert os.path.exists(image), image
    os.environ.pop("VLLM_PYTHON", None)
    here = os.getcwd()

    # a real job's cwd: inside the work dir under /hpcwork, whose root holds only work/
    job_cwd = os.path.realpath(os.path.join(common._VLLM_VENV_JOB, ".."))
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp_cwd:
        for cwd in (job_cwd, tmp_cwd):  # ... and a copied job dir outside the setup (test node)
            os.chdir(cwd)
            for model in ("openai/gpt-oss-120b", "google/gemma-4-31B-it", None):
                got = common.vllm_python(model)
                assert os.path.realpath(got) == os.path.realpath(image), (cwd, model, got)
            print(f"[ok] image chosen from cwd {cwd}")
    os.chdir(here)

    # no image -> loud failure, not another interpreter
    real = common._VLLM_VENV_JOB
    common._VLLM_VENV_JOB = "work/no/such/CreateVenv.job"
    try:
        got = common.vllm_python("openai/gpt-oss-120b")
    except RuntimeError as e:
        print("[ok] missing image raises:", str(e)[:70], "...")
    else:
        raise AssertionError(f"missing image silently gave {got}")
    finally:
        common._VLLM_VENV_JOB = real

    # Gemma 4 thinking is off server-side
    args = common._VLLM_MODEL_ARGS["google/gemma-4-31B-it"]
    i = args.index("--default-chat-template-kwargs")
    assert args[i + 1] == '{"enable_thinking": false}', args
    print("[ok] gemma-4 server default enable_thinking=false")

    # the recipe builds the image under the same name this module looks it up by (one constant, no second literal)
    with open("recipe/speech_llm/full_duplex/sis_recipe/doriank/venvs.py") as _f:
        venvs_src = _f.read()
    assert not re.search(r"[\"']vllm_venv_v\d", venvs_src), "venvs.py spells the vLLM image name: use VLLM_VENV_HASH"
    assert common._VLLM_VENV_JOB.endswith("CreateVenv." + common.VLLM_VENV_HASH), common._VLLM_VENV_JOB
    print("[ok] vllm_venv and vllm_python share VLLM_VENV_HASH")

    # The vLLM process gets a per-user tiktoken-rs cache (gpt-oss: a /tmp/tiktoken-rs-cache another user created refuses
    # ours, HTTP 500 on every request); a caller's own TIKTOKEN_RS_CACHE_DIR (HumDialJudge: per job) wins, and the
    # caller's environment is left alone. The real vllm_server, with a fake server binary recording env and argv.
    with tempfile.TemporaryDirectory(dir="/tmp") as fake_dir:
        with open(os.path.join(fake_dir, "server.py"), "w") as f:
            f.write(FAKE)
        fake_py = os.path.join(fake_dir, "python")
        with open(fake_py, "w") as f:
            f.write(f'#!/bin/sh\nexec {sys.executable} {fake_dir}/server.py "$@"\n')
        os.chmod(fake_py, 0o755)
        saved = {
            k: os.environ.get(k)
            for k in ("VLLM_PYTHON", "TIKTOKEN_RS_CACHE_DIR", "CUDA_VISIBLE_DEVICES", "FAKE_VLLM_OUT")
        }
        os.environ.update(
            VLLM_PYTHON=fake_py, CUDA_VISIBLE_DEVICES="0", FAKE_VLLM_OUT=os.path.join(fake_dir, "env.json")
        )

        def served(model: str, preset: str | None, **kw) -> dict:
            os.environ.pop("TIKTOKEN_RS_CACHE_DIR", None)
            if preset:
                os.environ["TIKTOKEN_RS_CACHE_DIR"] = preset
            with common.vllm_server(model, **kw):
                pass
            assert os.environ.get("TIKTOKEN_RS_CACHE_DIR") == preset, "vllm_server changed the caller's environment"
            with open(os.environ["FAKE_VLLM_OUT"]) as f:
                seen = json.load(f)
            # tiktoken-rs never creates the dir: a missing one fails every gpt-oss request with HTTP 500
            assert seen["exists"], (
                f"the server started without its tiktoken-rs cache dir {seen['TIKTOKEN_RS_CACHE_DIR']!r}"
            )
            return seen

        try:
            got = served("openai/gpt-oss-120b", None)["TIKTOKEN_RS_CACHE_DIR"]
            assert got == f"/tmp/tiktoken-rs-cache-{getpass.getuser()}", f"vLLM got TIKTOKEN_RS_CACHE_DIR={got!r}"
            job_dir = os.path.join(fake_dir, "job", "tiktoken_rs_cache")  # a dir nobody created yet
            assert served("openai/gpt-oss-120b", job_dir)["TIKTOKEN_RS_CACHE_DIR"] == job_dir, (
                "the caller's dir was overridden"
            )
            # End-to-end subprocess.Popen check: RL judge (--max-num-seqs 128) gets capped CUDA graph capture size
            qwen_seen = served("Qwen/Qwen3.8-27B", None, max_model_len=32768)
            qwen_cfgs = _compilation_configs(qwen_seen["argv"])
            assert qwen_cfgs == [{"max_cudagraph_capture_size": 128}], (
                f"expected max_cudagraph_capture_size=128 in subprocess argv, got {qwen_cfgs} from {qwen_seen['argv']}"
            )
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    print(f"[ok] vLLM gets a per-user tiktoken-rs cache ({got}), created before start; a caller's own dir wins")
    print("[ok] real vllm_server subprocess caps Qwen3.8-27B CUDA graph capture size to --max-num-seqs 128")

    # Command-builder coverage via real common.vllm_server: --max-num-seqs forms, caller override, enforce_eager
    cmd_q35 = _capture_vllm_cmd("Qwen/Qwen3.5-4B")
    assert _compilation_configs(cmd_q35) == [{"max_cudagraph_capture_size": 128}], cmd_q35

    cmd_eq = _capture_vllm_cmd("google/gemma-4-31B-it", extra_args=["--max-num-seqs=64"])
    assert _compilation_configs(cmd_eq) == [{"max_cudagraph_capture_size": 64}], cmd_eq

    cmd_override = _capture_vllm_cmd("Qwen/Qwen3.8-27B", extra_args=["--max-num-seqs", "64"])
    assert _compilation_configs(cmd_override) == [{"max_cudagraph_capture_size": 64}], cmd_override

    cmd_high = _capture_vllm_cmd("google/gemma-4-31B-it", extra_args=["--max-num-seqs", "512"])
    assert _compilation_configs(cmd_high) == [], cmd_high

    # Caller already passed --compilation-config (both space and '=' forms, plus real LLMGrading fast-boot options)
    cmd_space_comp = _capture_vllm_cmd(
        "Qwen/Qwen3.8-27B",
        extra_args=["--compilation-config", '{"max_cudagraph_capture_size": 64}'],
    )
    assert _compilation_configs(cmd_space_comp) == [{"max_cudagraph_capture_size": 64}], cmd_space_comp

    cmd_eq_comp = _capture_vllm_cmd(
        "Qwen/Qwen3.8-27B",
        extra_args=['--compilation-config={"max_cudagraph_capture_size": 64}'],
    )
    assert _compilation_configs(cmd_eq_comp) == [{"max_cudagraph_capture_size": 64}], cmd_eq_comp

    with mock.patch.dict(os.environ, {"KB_FAST_JUDGE_BOOT": "1"}, clear=False):
        kb_args_qwen, _ = kb._judge_fast_boot_options("Qwen/Qwen3.8-27B")
        kb_args_gemma, _ = kb._judge_fast_boot_options("google/gemma-4-31B-it")
    cmd_kb_qwen = _capture_vllm_cmd("Qwen/Qwen3.8-27B", extra_args=kb_args_qwen)
    assert _compilation_configs(cmd_kb_qwen) == [{"max_cudagraph_capture_size": kb.JUDGE_CONCURRENCY}], cmd_kb_qwen
    cmd_kb_gemma = _capture_vllm_cmd("google/gemma-4-31B-it", extra_args=kb_args_gemma)
    assert _compilation_configs(cmd_kb_gemma) == [{"max_cudagraph_capture_size": kb.JUDGE_CONCURRENCY}], cmd_kb_gemma

    # enforce_eager=True (and --enforce-eager in extra_args) never adds --compilation-config
    cmd_eager = _capture_vllm_cmd("Qwen/Qwen3.8-27B", enforce_eager=True)
    assert "--enforce-eager" in cmd_eager and _compilation_configs(cmd_eager) == [], cmd_eager
    cmd_eager_extra = _capture_vllm_cmd("Qwen/Qwen3.8-27B", extra_args=["--enforce-eager"])
    assert _compilation_configs(cmd_eager_extra) == [], cmd_eager_extra
    print("[ok] vllm_server CUDA graph cap handles =/override/no-duplicate/knowledge_benchmark/enforce_eager")
    print("\nALL CHECKS PASSED")


MUTANTS = {
    "skip_cudagraph_cap": (common, "vllm_server", "cmd += _vllm_cudagraph_cap_args(cmd)", "pass"),
    "dup_compilation_config": (
        common,
        "_vllm_cudagraph_cap_args",
        'if "--enforce-eager" in cmd or has_comp:',
        'if "--enforce-eager" in cmd:',
    ),
    "cap_when_eager": (
        common,
        "_vllm_cudagraph_cap_args",
        'if "--enforce-eager" in cmd or has_comp:',
        "if has_comp:",
    ),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    a = ap.parse_args()
    with source_mutant(*MUTANTS[a.mutant]) if a.mutant else contextlib.nullcontext():
        run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

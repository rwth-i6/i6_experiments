"""Guard: every vLLM server runs from the vLLM 0.30 squashfs image, never silently from another interpreter.

Until 2026-10-27 ``common.vllm_python`` looked for a probe marker under the job's /hpcwork root (no ``output/`` there)
and fell back to the setup ``.venv``'s vLLM 0.19 for every job; Gemma 4 was also kept on 0.19 by name, and a failed
image boot retried on 0.19. Run from the setup root.
"""

import os
import sys
import tempfile

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
from i6_experiments.users.dorian_koch.speech_llm import common

IMAGE = os.path.join(os.getcwd(), common._VLLM_VENV_JOB, "output", "venv", "bin", "python")
assert os.path.exists(IMAGE), IMAGE
os.environ.pop("VLLM_PYTHON", None)
here = os.getcwd()

# a real job's cwd: inside the work dir under /hpcwork, whose root holds only work/
job_cwd = os.path.realpath(os.path.join(common._VLLM_VENV_JOB, ".."))
for cwd in (job_cwd, tempfile.mkdtemp(dir="/tmp")):  # ... and a copied job dir outside the setup (test node)
    os.chdir(cwd)
    for model in ("openai/gpt-oss-120b", "google/gemma-4-31B-it", None):
        got = common.vllm_python(model)
        assert os.path.realpath(got) == os.path.realpath(IMAGE), (cwd, model, got)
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
    raise SystemExit(f"FAIL: missing image silently gave {got}")
finally:
    common._VLLM_VENV_JOB = real

# Gemma 4 thinking is off server-side
args = common._VLLM_MODEL_ARGS["google/gemma-4-31B-it"]
i = args.index("--default-chat-template-kwargs")
assert args[i + 1] == '{"enable_thinking": false}', args
print("[ok] gemma-4 server default enable_thinking=false")

# the recipe builds the image under the same name this module looks it up by (one constant, no second literal)
import re  # noqa: E402

with open("recipe/speech_llm/full_duplex/sis_recipe/doriank/venvs.py") as _f:
    venvs_src = _f.read()
assert not re.search(r"[\"']vllm_venv_v\d", venvs_src), "venvs.py spells the vLLM image name: use VLLM_VENV_HASH"
assert common._VLLM_VENV_JOB.endswith("CreateVenv." + common.VLLM_VENV_HASH), common._VLLM_VENV_JOB
print("[ok] vllm_venv and vllm_python share VLLM_VENV_HASH")

# The vLLM process gets a per-user tiktoken-rs cache (gpt-oss: a /tmp/tiktoken-rs-cache another user created refuses
# ours, HTTP 500 on every request); a caller's own TIKTOKEN_RS_CACHE_DIR (HumDialJudge: per job) wins, and the caller's
# environment is left alone. The real vllm_server, with a fake server binary that records its environment.
import getpass  # noqa: E402
import json  # noqa: E402

FAKE = """
import json, os, socket, sys, time
port = int(sys.argv[sys.argv.index("--port") + 1])
d = os.environ.get("TIKTOKEN_RS_CACHE_DIR")
json.dump({"TIKTOKEN_RS_CACHE_DIR": d, "exists": bool(d) and os.path.isdir(d)}, open(os.environ["FAKE_VLLM_OUT"], "w"))
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("localhost", port))
s.listen()
print("Uvicorn running on fake", flush=True)
time.sleep(300)
"""
fake_dir = tempfile.mkdtemp(dir="/tmp")
with open(os.path.join(fake_dir, "server.py"), "w") as f:
    f.write(FAKE)
fake_py = os.path.join(fake_dir, "python")
with open(fake_py, "w") as f:
    f.write(f'#!/bin/sh\nexec {sys.executable} {fake_dir}/server.py "$@"\n')
os.chmod(fake_py, 0o755)
saved = {
    k: os.environ.get(k) for k in ("VLLM_PYTHON", "TIKTOKEN_RS_CACHE_DIR", "CUDA_VISIBLE_DEVICES", "FAKE_VLLM_OUT")
}
os.environ.update(VLLM_PYTHON=fake_py, CUDA_VISIBLE_DEVICES="0", FAKE_VLLM_OUT=os.path.join(fake_dir, "env.json"))


def served_cache_dir(preset):
    os.environ.pop("TIKTOKEN_RS_CACHE_DIR", None)
    if preset:
        os.environ["TIKTOKEN_RS_CACHE_DIR"] = preset
    with common.vllm_server("openai/gpt-oss-120b"):
        pass
    assert os.environ.get("TIKTOKEN_RS_CACHE_DIR") == preset, "vllm_server changed the caller's environment"
    with open(os.environ["FAKE_VLLM_OUT"]) as f:
        seen = json.load(f)
    # tiktoken-rs never creates the dir: a missing one fails every gpt-oss request with HTTP 500
    assert seen["exists"], f"the server started without its tiktoken-rs cache dir {seen['TIKTOKEN_RS_CACHE_DIR']!r}"
    return seen["TIKTOKEN_RS_CACHE_DIR"]


try:
    got = served_cache_dir(None)
    assert got == f"/tmp/tiktoken-rs-cache-{getpass.getuser()}", f"vLLM got TIKTOKEN_RS_CACHE_DIR={got!r}"
    job_dir = os.path.join(tempfile.mkdtemp(dir="/tmp"), "job", "tiktoken_rs_cache")  # a dir nobody created yet
    assert served_cache_dir(job_dir) == job_dir, "the caller's dir was overridden"
finally:
    for k, v in saved.items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
print(f"[ok] vLLM gets a per-user tiktoken-rs cache ({got}), created before the server starts; a caller's own dir wins")
print("\nALL CHECKS PASSED")

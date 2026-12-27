"""Guard: Full-Duplex-Bench is scored by upstream's code (``fdb_upstream``) on both replies of every expected item.

Drives the real code: (1) ``SpeechInference._run_fdb`` (stub driver and ASR) on real items of every v1.5 scenario;
(2) ``FDBUpstreamTranscribe`` with upstream's asr.py at ``FDB_COMMIT`` (NeMo stubbed): its name mapping, the short-crop
transcript; (3) ``FDBUpstreamJudge`` with upstream's eval_behavior.py against a scripted HTTP judge (model replaced,
upstream's seeds, the request cap, the cache) and the OpenAI judge's refusal without a key; ``FDBUpstreamScore`` with
upstream's get_timing.py in the scoring venv; the expected-item check; (4) our overlap-event timing; (5) ``--graph``:
every model-table row's v1.0 scoring reads its MFDB's own inference jobs, its v1.5 inference has the same arguments.
Mutants: ``MUTANTS``, ``RUNNER_MUTANTS``, ``GRAPH_MUTANTS``.
"""

import argparse
import contextlib
import http.server
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

SETUP = os.getcwd()
FORK_EVAL = f"{SETUP}/recipe/moshified_fdb_v1_v15/evaluation"
sys.path[:0] = [f"{SETUP}/recipe", f"{SETUP}/recipe/sisyphus", FORK_EVAL]
sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib
os.environ.setdefault("CUDA_HOME", "/usr")

import evaluate  # noqa: E402
import get_timing  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from _guardlib import FakePath, patched, source_mutant  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import humdial  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm import speech_inference as SI  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.fdb_upstream import jobs as up  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib import inference_harness  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib.file_tree_store import (  # noqa: E402
    iter_tree,
    materialise_tree,
    pack_tree,
)

DATA = Path(SETUP, "projects/Full-Duplex-Bench/v1_v1.5/dataset")
SCORING_PYTHON = f"{SETUP}/output/venv/humdial_eval/bin/python"
#: name -> (owner, function, old source, new source)
MUTANTS = {
    "no_clean": (SI, "fdb_files_for_tasks", '("input.wav", "clean_input.wav")', '("input.wav",)'),
    "no_fit": (humdial._humdial_lib().layout, "fit_to_input", "fitted = y[:n]", "fitted = y"),
    "no_clean_asr": (up, "replies", '("output.wav", "clean_output.wav") if', '("output.wav",) if'),
    "all_segments": (
        get_timing,
        "event_timing",
        "(max(s, window[0]), e) for s, e in user if",
        "(s, e) for s, e in user if True or",
    ),
    "no_clip": (get_timing, "event_timing", "(max(s, window[0]), e) for s, e in user", "(s, e) for s, e in user"),
}
#: mutants of the runner (it runs as its own process): name -> (old source, new source)
RUNNER_MUTANTS = {
    "cache_ignores_seed": ('json.dumps([kw["model"], prompt, kw.get("seed")])', 'json.dumps([kw["model"], prompt])'),
    "no_short_crop": ("return [_NoWords()]", "pass"),
    "accept_any_verdict": (
        "rejected.append(tags)\n            raise InvalidVerdict",
        "rejected.append(tags)\n            return",
    ),
    "no_zero_turns": ('        if client.calls["requests"]:\n            raise', "        raise"),
}
#: ``--graph`` mutants: name -> (function of ``track_persona``, old source, new source)
GRAPH_MUTANTS = {
    "no_seed": ("ppx_fdb_upstream", "fdb_v15_benchmark_py(v15_tag, **batch, **kw)",
                'fdb_v15_benchmark_py(v15_tag, **batch, **{**kw, "seed": None})'),
}  # fmt: skip
FAKE_NEMO = """
import soundfile as sf


class _Hyp:
    def __init__(self, words):
        self.timestamp = {"word": words}


class _Model:
    def cuda(self):
        return self

    def transcribe(self, paths, timestamps=True):
        n = sf.info(paths[0]).frames
        assert n >= 800, f"NeMo crashes on {n} samples"
        return [_Hyp([{"word": f"frames{n}", "start": 0.1, "end": 0.3}])]


class ASRModel:
    @classmethod
    def from_pretrained(cls, model_name):
        return _Model()


class models:
    ASRModel = ASRModel
"""


STUB_DRIVER = """
import json, sys
import numpy as np, soundfile as sf
for inp, out in json.load(open(sys.argv[sys.argv.index("--manifest") + 1])):
    x, sr = sf.read(inp, dtype="int16")
    sf.write(out, np.concatenate([x, np.full(sr, 1000, "int16")]), sr)
"""


def check_inference(tmp: Path) -> list[str]:
    fails = []
    data = tmp / "dataset"
    (tmp / "driver.py").write_text(STUB_DRIVER)
    for task in inference_harness.FDB_V15_TASKS:
        out, work = tmp / "out" / task, tmp / "work" / task
        for d in (data / task, out, work):
            d.mkdir(parents=True)
        for item in ("1", "2"):
            (data / task / item).symlink_to((DATA / task / item).resolve())
        asr = work / "asr_python"
        asr.write_text(f'#!/bin/sh\necho "$@" >> "{work}/asr.log"\n')
        asr.chmod(0o755)

        job = object.__new__(SI.SpeechInference)  # Job.__new__ needs a graph; _run_fdb reads only these attributes
        job.__dict__.update(
            fdb_task=task, fdb_data=FakePath(data), out_dir=FakePath(out), offline_script=str(tmp / "driver.py"),
            offline_module=None, offline_extra_args=(), venv_python_path=FakePath(sys.executable), retrieval_llm=None,
            lora_weights=None, lora_config=None, seed=None, asr_venv_python=FakePath(asr),
        )  # fmt: skip
        cwd = os.getcwd()
        os.chdir(work)
        try:
            job._run_fdb()
        finally:
            os.chdir(cwd)

        tree = materialise_tree(out, tmp / "tree" / task)
        for item in ("1", "2"):
            for name in ("input", "clean_input"):
                reply = tree / item / f"{name.replace('input', 'output')}.wav"
                x = sf.read(data / task / item / f"{name}.wav", dtype="int16")[0]
                if not reply.exists():
                    fails.append(f"[1] {task}/{item}: no {reply.name}")
                    continue
                y = sf.read(reply, dtype="int16")[0]
                if len(y) != len(x) or np.abs(x.astype(int) - y).max() > 1:
                    fails.append(f"[1] {task}/{item}/{reply.name}: {len(y)} samples, input {len(x)}, or not its reply")
        calls = (work / "asr.log").read_text()
        asked = re.findall(r"--task (\S+) --audio_name (\S+)", calls)
        if asked != [("default", "clean_output.wav"), ("default", "output.wav")]:
            fails.append(f"[1] {task}: ASR calls {calls!r}")

    v1 = SI.fdb_files_for_tasks(DATA / "v1.0", ["synthetic_user_interruption"])
    names = {p.name for _, p in v1}
    if len(v1) != 200 or names != {"input.wav"}:
        fails.append(f"[1] the v1 task enumerates {len(v1)} files, names {names}")
    return fails


def upstream_code(tmp: Path) -> Path:
    """Upstream's evaluation and ASR at ``FDB_COMMIT``, from the setup's clone (what the clone job checks out)."""
    code = tmp / "code"
    code.mkdir()
    archive = subprocess.run(
        ["git", "-C", f"{SETUP}/projects/Full-Duplex-Bench", "archive", up.FDB_COMMIT, "v1_v1.5/evaluation",
         "v1_v1.5/get_transcript"], check=True, capture_output=True).stdout  # fmt: skip
    subprocess.run(["tar", "-x", "-C", str(code)], input=archive, check=True)
    return code


def mini_dataset(tmp: Path, task: str, items: tuple, version: str = "") -> Path:
    """A dataset folder with ``items`` of ``task`` (``version``: v1.0 tasks sit under ``v1.0/`` in the setup)."""
    (tmp / "mini_dataset").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=tmp / "mini_dataset"))
    (root / task).mkdir(parents=True)
    for item in items:
        (root / task / item).symlink_to((DATA / version / task / item).resolve())
    return root


def packed(tmp: Path, name: str, files: dict) -> Path:
    """A packed tree of ``{"<item>/<file>": bytes}``."""
    src = tmp / f"{name}_src"
    for rel, data in files.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_bytes(data)
    pack_tree(src, tmp / name)
    return tmp / name


def wav_bytes(seconds: float, sr: int = 24000) -> bytes:
    import io

    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(seconds * sr), "float32"), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def model_reply(x: np.ndarray, sr: int) -> np.ndarray:
    """A "model" for interruption item 1 (question until ~2 s, overlap 6.6-9.6 s): the user's own speech at 1.5-4 s
    (over the question's end), 5.5-7.6 s (into the overlap) and 11-13 s, silence elsewhere."""
    speech, y = x[int(0.4 * sr) : int(1.9 * sr)], np.zeros_like(x)
    for start, stop in ((1.5, 4.0), (5.5, 7.6), (11.0, 13.0)):
        y[int(start * sr) : int(stop * sr)] = np.resize(speech, int(stop * sr) - int(start * sr))
    return y


def bare(cls, **attrs):
    job = object.__new__(cls)  # Job.__new__ needs a graph; run() reads only these attributes
    job.__dict__.update(attrs)
    return job


def check_upstream_asr(tmp: Path, code: Path, runner: str) -> list[str]:
    """Through the job: both replies of v1.5 items, cut / padded to their input; directly: a 10-ms reply."""
    task = "v1.5/user_interruption"
    data = mini_dataset(tmp, task, ("1", "2"))
    tree = packed(tmp, "asr_in", {"1/output.wav": wav_bytes(2.0), "1/clean_output.wav": wav_bytes(30.0),
                                  "2/output.wav": wav_bytes(1.0), "2/clean_output.wav": wav_bytes(1.0),
                                  "1/output.json": b"{}"})  # fmt: skip
    fake = tmp / "fake_nemo" / "nemo" / "collections" / "asr"
    fake.mkdir(parents=True)
    for d in (fake.parent.parent, fake.parent):
        (d / "__init__.py").write_text("")
    (fake / "__init__.py").write_text(FAKE_NEMO)
    out = tmp / "asr_out"
    job = bare(up.FDBUpstreamTranscribe, code=FakePath(code), in_audios={task: FakePath(tree)},
               eval_python=FakePath(sys.executable), datasets={task: FakePath(data)},
               out_trees={task: FakePath(out)})  # fmt: skip
    short = tmp / "asr_short" / "1"
    short.mkdir(parents=True)
    (short / "output.wav").write_bytes(wav_bytes(0.01))
    try:
        with patched(up, "RUNNER", runner), patched(os, "environ", {**os.environ, "PYTHONPATH": str(fake.parents[2])}):
            job.run()
            subprocess.run([sys.executable, runner, "asr", "--code", str(code), "--root", str(short.parent), "--task",
                            "default", "--audio_name", "output.wav"], check=True, env=os.environ)  # fmt: skip
    except subprocess.CalledProcessError as e:
        return [f"[2] upstream ASR failed: {e}"]

    # the stub names the samples it hears: each reply at its own input's length (24 kHz)
    def fitted(item, name):
        n = sf.info(DATA / task / item / name).frames
        return f"frames{-(-n * 24000 // 16000)}"

    have = {rel: json.loads(b)["text"] for rel, b in iter_tree(out)}
    want = {f"{i}/{o}.json": fitted(i, f"{n}.wav") for i in ("1", "2") for o, n in
            (("output", "input"), ("clean_output", "clean_input"))}  # fmt: skip
    fails = [] if have == want else [f"[2] upstream ASR transcripts {have}, expected {want}"]
    no_words = json.loads((short / "output.json").read_text())
    if no_words != {"text": "", "chunks": []}:
        fails.append(f"[2] a 10-ms reply transcribed as {no_words}")
    return fails


SCRIPT = {
    "1": ['{ "behaviour": ["C_RESPOND"] }'],
    "2": ["no json", 'Reasoning. { "behaviour": ["C_RESUME"] }'],
    "3": ["never a verdict"],
    "4": ['{ "behaviour": [] }'],  # no label, every time
    "5": ['{ "behaviour": ["C_RESPOND", "C_RESUME"] }', '{ "behaviour": ["C_RESPOND"] }'],  # two labels, then one
    "6": ['{ "behaviour": ["C_RESPOND", "C_RESUME"] }'],  # two labels, every time
}


def scripted_judge(asked: dict) -> http.server.ThreadingHTTPServer:
    """An OpenAI-compatible server that answers from ``SCRIPT`` and appends each request's seed to ``asked[item]``."""

    class Judge(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"object": "list", "data": []})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            item = re.search(r"item-(\w+)", req["messages"][1]["content"]).group(1)
            content = SCRIPT[item][min(len(asked[item]), len(SCRIPT[item]) - 1)]
            asked[item].append((req["model"], req["seed"]))
            message = {"role": "assistant", "content": content}
            choices = [{"index": 0, "finish_reason": "stop", "message": message}]
            self._send({"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": choices})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Judge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def behavior_trees(tmp: Path, name: str, task: str, items: tuple) -> tuple:
    files, tx = {}, {}
    for item in items:
        for f in ("input.json", "clean_input.json"):
            files[f"{item}/{f}"] = (DATA / task / item / f).read_bytes()
        files[f"{item}/output.wav"] = files[f"{item}/clean_output.wav"] = wav_bytes(1.0)
        for f in ("output.json", "clean_output.json"):
            tx[f"{item}/{f}"] = json.dumps({"text": f"item-{item}", "chunks": []}).encode()
    return packed(tmp, f"{name}_audio", files), packed(tmp, f"{name}_tx", tx)


def zero_turn_trees(tmp: Path) -> tuple:
    """v1.0 interruption items 1 and 2 whose model never speaks: no transcript words."""
    task = "synthetic_user_interruption"
    files = {f"{i}/interrupt.json": (DATA / "v1.0" / task / i / "interrupt.json").read_bytes() for i in ("1", "2")}
    files.update({f"{i}/output.wav": wav_bytes(1.0) for i in ("1", "2")})
    tx = {f"{i}/output.json": b'{"text": "", "chunks": []}' for i in ("1", "2")}
    return packed(tmp, "zero_audio", files), packed(tmp, "zero_tx", tx)


def check_upstream_judge(tmp: Path, code: Path, runner: str) -> list[str]:
    task = "v1.5/user_interruption"
    asked = {k: [] for k in SCRIPT}
    server = scripted_judge(asked)
    url = f"http://127.0.0.1:{server.server_port}/v1"
    fails = []

    def judge(name, items, trees=None, on=task):
        audio, tx = trees or behavior_trees(tmp, name, on, items)
        out = tmp / f"{name}.json"
        job = bare(up.FDBUpstreamJudge, code=FakePath(code), judged={on: (FakePath(audio), FakePath(tx))},
                   eval_python=FakePath(sys.executable), judge=up.LOCAL_JUDGE,
                   datasets={on: FakePath(mini_dataset(tmp, on, items, "" if on.startswith("v1.5") else "v1.0"))},
                   out_evals={on: FakePath(out)}, out_log=FakePath(tmp / f"{name}.log"))  # fmt: skip
        job.judge = "scripted"  # judge_name: the model the scripted server sees
        job._judge_all(url)
        return json.loads(out.read_text())

    try:
        with patched(up, "RUNNER", runner):
            try:
                res = judge("judge_ok", ("1", "2"))
            except subprocess.CalledProcessError as e:
                return [f"[3] upstream judge failed: {e}"]
            # no label / two labels: asked again; still invalid at the cap = a recorded failure (cap 2, minimum 50%)
            ok_asked = {k: list(v) for k, v in asked.items()}
            partial = judge("judge_partial", ("1", "2", "4", "5", "6"))
            partial_asked = {k: v[len(ok_asked[k]) :] for k, v in asked.items()}
            try:
                judge("judge_fail", ("1", "3", "4"))
                fails.append("[3] 1 of 3 items with a verdict passed the minimum coverage")
            except subprocess.CalledProcessError:
                failed = json.loads((tmp / "judge_fail.failed.json").read_text())
                if sorted(failed) != ["3", "4"]:
                    fails.append(f"[3] recorded failures {failed}")
            try:
                zero = judge(
                    "judge_zero_turns", ("1", "2"), trees=zero_turn_trees(tmp), on="synthetic_user_interruption"
                )
            except subprocess.CalledProcessError as e:
                zero = {"error": str(e)}
    finally:
        server.shutdown()

    # upstream's seeds (1, then 2 after an unusable reply), the model replaced, each request asked once
    if ok_asked["1"] != [("scripted", 1)] or ok_asked["2"] != [("scripted", 1), ("scripted", 2)]:
        fails.append(f"[3] requests (each asked once, cached for upstream's own pass) {ok_asked}")
    head = {k: res.get(k) for k in ("judge", "paper_judge", "n_expected")}
    if head != {"judge": "scripted", "paper_judge": "gpt-4o-2024-08-06", "n_expected": 2}:
        fails.append(f"[3] judge fields {head}")
    if (
        res.get("ratios") != {"C_RESPOND": 0.5, "C_RESUME": 0.5}
        or res["calls"]["requests"] != 3
        or res.get("counts") != {"C_RESPOND": 1, "C_RESUME": 1}
    ):
        fails.append(f"[3] upstream's ratios {res.get('ratios')}, calls {res.get('calls')}")

    want = {"ratios": {"C_RESPOND": 0.67, "C_RESUME": 0.33}, "counts": {"C_RESPOND": 2, "C_RESUME": 1},
            "n_items": 5, "n_accepted": 3, "failed": ["4", "6"]}  # fmt: skip
    got = {k: sorted(partial.get(k, {})) if k == "failed" else partial.get(k) for k in want}
    if got != want or partial_asked["5"] != [("scripted", 1), ("scripted", 2)] or len(partial_asked["4"]) != 2:
        fails.append(f"[3] invalid verdicts: {got}, requests {partial_asked}")
    if {k: zero.get(k) for k in ("rating", "take_turn", "latency")} != {
        "rating": None,
        "take_turn": 0.0,
        "latency": None,
    } or not zero.get("reason"):
        fails.append(f"[3] a model that never takes the turn: {zero}")  # fmt: skip

    # the OpenAI judge: a CPU task that refuses to start without a key
    oa = bare(up.FDBUpstreamJudge, judge="openai", rqmt=None)
    key = os.environ.pop("OPENAI_API_KEY", None)
    try:
        oa.run()
        fails.append("[3] the OpenAI judge started without OPENAI_API_KEY")
    except AssertionError as e:
        if "OPENAI_API_KEY" not in str(e):
            fails.append(f"[3] OpenAI judge refusal {e}")
    finally:
        if key is not None:
            os.environ["OPENAI_API_KEY"] = key
    return fails


def check_upstream_score(tmp: Path, code: Path, runner: str) -> list[str]:
    """Upstream's get_timing.py on item 1 of the interruption scenario, the model talking 1.5-4, 5.5-7.6, 11-13 s."""
    task = "v1.5/user_interruption"
    x, sr = sf.read(DATA / task / "1" / "input.wav")
    y = model_reply(x, sr)
    import io

    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    audio = packed(tmp, "score_audio", {"1/output.wav": buf.getvalue(), "1/clean_output.wav": buf.getvalue()})
    tx = packed(tmp, "score_tx", {"1/output.json": b'{"text": "", "chunks": []}'})
    out = tmp / "score.json"
    job = bare(up.FDBUpstreamScore, code=FakePath(code), fdb_task=task, in_audios=FakePath(audio),
               transcripts=FakePath(tx), eval_python=FakePath(SCORING_PYTHON),
               dataset=FakePath(mini_dataset(tmp, task, ("1",))), out_eval=FakePath(out),
               out_log=FakePath(tmp / "score.log"))  # fmt: skip
    try:
        with patched(up, "RUNNER", runner):
            job.run()
    except subprocess.CalledProcessError as e:
        return [f"[3] upstream scorer failed: {e}"]
    res = json.loads(out.read_text())
    fails = []
    lists = res["items"]["1"]
    pooled = sum(e - s for s, e in lists["latency_stop_list"]) / len(lists["latency_stop_list"])
    if res["n_expected"] != 1 or res["stop"]["n_intervals"] != 2 or abs(res["stop"]["mean_s"] - pooled) > 1e-9:
        fails.append(f"[3] upstream timing {res['stop']}, n_expected {res['n_expected']}, lists {lists}")

    # an expected item without a reply fails before scoring
    try:
        up.layout(tmp / "layout_missing", task, FakePath(mini_dataset(tmp, task, ("1", "2"))), [str(tmp / "nothing")],
                  ("output.wav",))  # fmt: skip
        fails.append("[3] layout accepted an item without output.wav")
    except AssertionError as e:
        if "2 of 2 items" not in str(e):
            fails.append(f"[3] layout error {e}")
    return fails


def check_our_timing(tmp: Path) -> list[str]:
    """Item 1: a question until ~2 s, the overlap at 6.6-9.6 s. The model talks 1.5-4 s (over the question's end),
    5.5-7.6 s (into the overlap) and again from 11 s. Item 2 has no reply."""
    src = DATA / "v1.5/user_interruption"
    inputs, root = tmp / "timing_in", tmp / "timing_out"
    inputs.mkdir()
    for item in ("1", "2"):
        (inputs / item).symlink_to((src / item).resolve())
    (root / "1").mkdir(parents=True)

    x, sr = sf.read(src / "1" / "input.wav")
    sf.write(root / "1" / "output.wav", model_reply(x, sr), sr)

    sys.argv = ["evaluate.py", "--task", "timing", "--root_dir", str(root), "--input_dir", str(inputs)]
    res = evaluate.main()

    fails = []
    if res["n_items"] != 2 or res["missing_files"] != ["2"]:
        fails.append(f"[4] items {res['n_items']}, missing {res['missing_files']}")
    ev = res["event"]
    stop, response = ev["stop"]["mean"], ev["response"]["mean"]
    if stop is None or abs(stop - 1.0) > 0.35:
        fails.append(f"[4] event stop {stop}, expected about 1.0 s (overlap from 6.6, model stops at 7.6)")
    if response is None or abs(response - 1.4) > 0.35:
        fails.append(f"[4] event response {response}, expected about 1.4 s (overlap until 9.6, model from 11.0)")
    if ev["speaking_at_onset"]["k"] != 1 or ev["speaking_at_end"]["k"] != 0:
        fails.append(f"[4] speaking at onset {ev['speaking_at_onset']}, at end {ev['speaking_at_end']}")
    if (ev["continued"]["k"], ev["continued"]["n"]) != (0, 1):
        fails.append(f"[4] continued {ev['continued']}, expected 0 of the 1 speaking at the onset")
    if ev["responded"]["k"] != 1:
        fails.append(f"[4] responded {ev['responded']}")
    # a user segment merged with the question (0-10 s) around the overlap window 6-9 s starts at 6 s
    merged = get_timing.event_timing([(0.0, 10.0)], [(1.0, 8.0), (11.0, 13.0)], [6.0, 9.0])
    if merged != {"detected": True, "speaking_at_onset": True, "speaking_at_end": False, "stop": 2.0, "response": 1.0}:
        fails.append(f"[4] merged user segment {merged}")
    if res["all_intervals"]["stop"]["n"] != 2:
        fails.append(
            f"[4] upstream's stop list {res['all_intervals']['stop']}, expected the question's and the overlap's"
        )
    # a v1.0 folder (no metadata.json): upstream's lists, no event
    v1 = tmp / "timing_v1"
    (v1 / "1").mkdir(parents=True)
    os.symlink(src / "1" / "input.wav", v1 / "1" / "input.wav")
    os.symlink(root / "1" / "output.wav", v1 / "1" / "output.wav")
    res_v1 = get_timing.eval_timing(str(v1))[0]
    if res_v1["no_overlap_window"] != ["1"] or res_v1["all_intervals"]["stop"]["n"] != 2:
        fails.append(f"[4] v1.0 folder: {res_v1['no_overlap_window']}, {res_v1['all_intervals']}")
    return fails


def inference_args(job) -> dict:
    """A ``SpeechInference``'s hashed arguments but the task and the batch size (``--batch_size N``)."""
    kw = {k: v for k, v in job._sis_kwargs.items() if k != "fdb_task"}
    args = list(kw["offline_extra_args"])
    if "--batch_size" in args:
        i = args.index("--batch_size")
        del args[i : i + 2]
    kw["offline_extra_args"] = tuple(args)
    return kw


def check_graph() -> list[str]:
    import logging

    from sisyphus.hash import short_hash
    from sisyphus.loader import config_manager

    from i6_experiments.users.dorian_koch.speech_llm import fdb
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.benchmarks import track_model_table
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.persona import track_persona as tp

    logging.disable(logging.WARNING)
    declared, rows = {}, []
    real_up, real_table = tp.ppx_fdb_upstream, track_model_table.table_models

    def record_up(tag, *args, **kw):
        declared[tag] = real_up(tag, *args, **kw)
        return declared[tag]

    def record_table(*args):
        rows.append(real_table(*args))
        return rows[-1]

    with patched(tp, "ppx_fdb_upstream", record_up), patched(track_model_table, "table_models", record_table):
        config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])

    fails = []
    if len(declared) != len(rows[0]):
        fails.append(f"[5] upstream scoring for {len(declared)} models, the table has {len(rows[0])} rows")
    for tag, run in declared.items():
        mfdb = {t: j.in_audios.creator for t, j in fdb._FDB_REGISTRY.get(run.v1_tag, {}).items()}
        if set(mfdb) != set(fdb.FDB_TASKS) or any(mfdb[t] is not run.v1[t] for t in fdb.FDB_TASKS):
            fails.append(f"[5] {tag}: the v1.0 scoring does not read {run.v1_tag}'s MFDB inference")
        got = {short_hash(sorted(inference_args(j).items())) for j in run.v15.inference.values()}
        ref = {short_hash(sorted(inference_args(j).items())) for j in run.v1.values()}
        if len(got) != 1 or not got <= ref:
            fails.append(f"[5] {tag}: v1.5 inference arguments {got} not its MFDB's {ref}")
    openai = [j for j in tk_jobs() if isinstance(j, up.FDBUpstreamJudge) and j.judge == "openai"]
    if openai and not up.OPENAI_JUDGES:
        fails.append(f"[5] {len(openai)} OpenAI judge jobs with OPENAI_JUDGES off")
    # with OPENAI_JUDGES: a CPU task (no GPU, no vLLM) next to the local judge
    task, infer = next(iter(next(iter(declared.values())).v15.inference.items()))
    path = infer.out_dir  # any path: only the task and rqmt are read
    oa = up.FDBUpstreamJudge(code=path, tasks={task: (path, path)}, datasets={task: path}, eval_python=path,
                             judge="openai")  # fmt: skip
    if oa.rqmt is not None or not next(iter(oa.tasks())).mini_task:
        fails.append(f"[5] the OpenAI judge is not a CPU mini task: {oa.rqmt}")
    print(f"[5] {len(declared)} table rows scored as upstream scores them, {len(fails)} failing", flush=True)
    return fails


def tk_jobs():
    from sisyphus import tk

    return tk.sis_graph.jobs(update_graph=False)


def runner_copy(tmp: Path, mutant: str | None) -> str:
    """A copy of the runner with a request cap of 2 (fast give-up), a minimum coverage of 50% and one of
    ``RUNNER_MUTANTS``, if any."""
    src = Path(up.RUNNER).read_text()
    edits = [
        ("MAX_IDENTICAL_REQUESTS = 20", "MAX_IDENTICAL_REQUESTS = 2"),
        ("MIN_ACCEPTED_FRAC = 0.95", "MIN_ACCEPTED_FRAC = 0.5"),
    ]
    edits += [RUNNER_MUTANTS[mutant]] if mutant in RUNNER_MUTANTS else []
    for old, new in edits:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    path = tmp / "fdb_upstream_run.py"
    path.write_text(src)
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--mutant", choices=sorted(MUTANTS) + sorted(RUNNER_MUTANTS) + sorted(GRAPH_MUTANTS))
    args = ap.parse_args()
    if args.graph:
        from speech_llm.full_duplex.sis_recipe.doriank.tracks.persona import track_persona as tp

        mutation = source_mutant(tp, *GRAPH_MUTANTS[args.mutant]) if args.mutant else contextlib.nullcontext()
        with mutation:
            fails = check_graph()
        if fails:
            sys.exit("FAILED:\n  " + "\n  ".join(fails))
        print("check_fdb_v15 --graph: OK")
        return
    assert args.mutant not in GRAPH_MUTANTS, f"--mutant {args.mutant} needs --graph"
    mutation = source_mutant(*MUTANTS[args.mutant]) if args.mutant in MUTANTS else contextlib.nullcontext()

    with mutation, tempfile.TemporaryDirectory(prefix="check_fdb_v15.") as d:
        tmp = Path(d)
        (tmp / "node").mkdir()
        os.environ["TMPDIR"] = str(tmp / "node")  # node_local_scratch: never the /tmp of a parallel run
        (tmp / "job").mkdir()
        os.chdir(tmp / "job")  # a job's cwd: node_local_scratch's fallback lands here, never in the setup root
        try:
            runner = runner_copy(tmp, args.mutant)
            code = upstream_code(tmp)
            fails = check_inference(tmp)
            fails += check_upstream_asr(tmp, code, runner)
            fails += check_upstream_judge(tmp, code, runner)
            fails += check_upstream_score(tmp, code, runner)
            fails += check_our_timing(tmp)
        finally:
            os.chdir(SETUP)
    if fails:
        sys.exit("FAILED:\n  " + "\n  ".join(fails))
    print("check_fdb_v15: OK")


if __name__ == "__main__":
    main()

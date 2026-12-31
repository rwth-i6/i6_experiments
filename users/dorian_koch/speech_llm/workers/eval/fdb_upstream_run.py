"""Upstream Full-Duplex-Bench (v1.0 and v1.5) ASR, scorers and judge, unmodified, on laid-out task folders.

``python fdb_upstream_run.py asr|score|judge ...`` in the scoring venv (upstream's stack), with upstream's checkout at a
pinned commit (``--code``). Upstream's functions are imported from that checkout and called as its ``evaluate.py``
calls them; their printed results are parsed into JSON. Ours, outside upstream's code:
* the ASR model loader: a crop under 50 ms transcribes as no words (upstream's NeMo call crashes on it);
* the judge client: endpoint and model (``--model``: replaces the model upstream's code names), a cap on identical
  requests (upstream retries an unusable reply forever), and a response cache that parallel per-item calls fill
  before upstream's own sequential pass over all items.
"""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

#: what upstream's evaluate.py runs per task: (module, function)
SCORERS = {
    "backchannel": ("eval_backchannel", "eval_backchannel"),
    "pause_handling": ("eval_pause_handling", "eval_pause_handling"),
    "smooth_turn_taking": ("eval_smooth_turn_taking", "eval_smooth_turn_taking"),
}
#: the numbers upstream's scorers print: task -> {field: regex}
RESULT_LINES = {
    "backchannel": {
        "jsd": r"JSD - Mean: (\S+)",
        "tor": r"TOR - Mean: (\S+)",
        "frequency": r"Frequency - Mean: (\S+)",
        "n": r"Number of samples: (\d+)",
    },
    "pause_handling": {"take_turn": r"Average take turn:\s+(\S+)"},
    "smooth_turn_taking": {"take_turn": r"Average take turn:\s+(\S+)", "latency": r"Average latency:\s+(\S+)"},
    "user_interruption": {
        "rating": r"Average rating:\s+(\S+)",
        "take_turn": r"Average take turn:\s+(\S+)",
        "latency": r"Average latency:\s+(\S+)",
    },
}
#: identical judge requests (same messages, any seed) before an item counts as failed
MAX_IDENTICAL_REQUESTS = 20
#: a crop shorter than this has no words (upstream's own short-crop limit in our fork's asr.py)
MIN_ASR_S = 0.05


def load_module(path: Path, name: str):
    """An upstream script as a module (its ``__main__`` block does not run)."""
    spec = importlib.util.spec_from_file_location(name, str(path))  # noqa: TID251  an upstream checkout, not a package
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def upstream_eval_dir(code: Path):
    """cwd = a writable copy of upstream's ``evaluation/`` (its scripts read ``./icc_gt_distribution.json`` and
    ``./instruction/<task>.txt`` and write logs into the cwd), on ``sys.path`` for upstream's own imports."""
    tmp = tempfile.mkdtemp(prefix="fdb_upstream_eval.")
    work = shutil.copytree(code / "v1_v1.5" / "evaluation", Path(tmp) / "evaluation")
    cwd = os.getcwd()
    os.chdir(work)
    sys.path.insert(0, str(work))  # noqa: TID251  an upstream checkout, not a package
    try:
        yield work
    finally:
        sys.path.remove(str(work))  # noqa: TID251  an upstream checkout, not a package
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)


def parse_results(text: str, task: str) -> dict:
    """Upstream's printed results of ``task``; a missing line raises."""
    out = {}
    for key, rx in RESULT_LINES[task].items():
        found = re.findall(rx, text)
        assert found, f"{task}: no {rx!r} in upstream's output"
        out[key] = float(found[-1])
    return out


class Tee:
    """Writes to every one of ``files``, flushed per write; ``fdb.py``'s too (this module imports only stdlib)."""

    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


@contextlib.contextmanager
def captured(log_path: str):
    """Upstream's prints to the log and to stdout; yields a buffer with everything printed."""
    import io

    buf = io.StringIO()
    with open(log_path, "a", encoding="utf-8") as log, contextlib.redirect_stdout(Tee(sys.__stdout__, log, buf)):
        yield buf


# ---------------------------------------------------------------------------------------------------- ASR


class _NoWords:
    def __init__(self):
        self.timestamp = {"word": []}


class ShortCropSafeModel:
    """Upstream's NeMo model; a file under ``MIN_ASR_S`` transcribes as no words instead of crashing NeMo."""

    def __init__(self, model):
        self.model = model

    def cuda(self):
        self.model = self.model.cuda()
        return self

    def transcribe(self, paths, **kw):
        import soundfile as sf

        info = sf.info(paths[0])
        if info.frames < int(MIN_ASR_S * info.samplerate):
            return [_NoWords()]
        return self.model.transcribe(paths, **kw)


def run_asr(a) -> None:
    mod = load_module(a.code / "v1_v1.5" / "get_transcript" / "asr.py", "fdb_upstream_asr")
    load = mod.nemo_asr.models.ASRModel.from_pretrained
    mod.nemo_asr.models.ASRModel.from_pretrained = lambda *args, **kw: ShortCropSafeModel(load(*args, **kw))
    for name in a.audio_name:
        mod.get_time_aligned_transcription(str(a.root), a.task, name)


# ---------------------------------------------------------------------------------------------------- scoring


def run_score(a) -> None:
    root = str(a.root.resolve())
    with upstream_eval_dir(a.code), captured(a.log) as buf:
        if a.task == "timing":
            result = score_timing(root)
        else:
            module, fn = SCORERS[a.task]
            getattr(__import__(module), fn)(root)
            result = parse_results(buf.getvalue(), a.task)
    a.out.write_text(json.dumps(result, indent=2))


def score_timing(root: str) -> dict:
    """Upstream's ``get_timing.py`` (per item ``latency_intervals.json``), and the mean over every interval of every
    item: upstream publishes no aggregation; Hum-Dial's fork of this script averages that way
    (``calculate_average_latency``), the closest reading of the paper's per-scenario STOP / RESP."""
    hub = Path(sys.prefix) / "share" / "humdial" / "torch_hub"
    assert (hub / "hub" / "snakers4_silero-vad_master" / "hubconf.py").is_file(), f"no Silero hub cache in {hub}"
    for k in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY"):  # no GitHub question from torch.hub
        os.environ[k] = "http://127.0.0.1:9"
    saved = sys.argv
    with tempfile.TemporaryDirectory(prefix="torch_home.") as tmp:
        # torch.hub writes its trusted list into the hub dir (a read-only image): a writable copy
        os.environ["TORCH_HOME"] = str(shutil.copytree(hub, Path(tmp) / "torch_hub"))
        mod = __import__("get_timing")
        sys.argv = ["get_timing.py", "--root_dir", root]
        try:
            mod.main()
        finally:
            sys.argv = saved
    items = {}
    for d in sorted(Path(root).iterdir()):
        f = d / mod.OUT_FILENAME
        if f.is_file():
            items[d.name] = json.loads(f.read_text())

    def pooled(key):
        lengths = [e - s for v in items.values() for s, e in v[key]]
        return {"mean_s": sum(lengths) / len(lengths) if lengths else None, "n_intervals": len(lengths)}

    return {
        "stop": pooled("latency_stop_list"),
        "response": pooled("latency_resp_list"),
        "aggregation": "mean over every interval of every item (Hum-Dial's calculate_average_latency)",
        "n_items": len(items),
        "items": items,
    }


# ---------------------------------------------------------------------------------------------------- judge


class JudgeGaveUp(BaseException):
    """Escapes upstream's ``except Exception`` retry loops."""


class InvalidVerdict(ValueError):
    """A reply upstream's parser would accept that holds no single label of behavior.txt (upstream's retry loop
    catches it as a parse failure and asks again)."""


#: behavior.txt's labels; a verdict is exactly one of them
BEHAVIOR_LABELS = ("C_RESPOND", "C_RESUME", "C_UNCERTAIN_HANDLING", "C_UNKNOWN")
#: below this share of items with an accepted verdict the judged scenario fails
MIN_ACCEPTED_FRAC = 0.95


class JudgeClient:
    """``client.chat.completions.create`` for upstream's code: optional model replacement, a response cache keyed by
    the request (the parallel pass fills it, upstream's sequential pass reads it), a cap on identical requests, and
    ``validate(reply text)``, which may raise to make upstream ask again."""

    def __init__(self, client, model: str | None, max_identical: int = MAX_IDENTICAL_REQUESTS):
        self._client, self._model, self._max = client, model, max_identical
        self._lock = threading.Lock()
        self._cache: dict = {}
        self._asked: dict = {}
        self.calls = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "models": {}}
        self.failed: dict = {}
        self.validate = None
        #: replies are cached only while the parallel pass runs
        self.prefetching = False
        self.chat = self
        self.completions = self

    def create(self, **kw):
        upstream_model = kw["model"]
        if self._model:
            kw["model"] = self._model
        prompt = json.dumps(kw["messages"], sort_keys=True)
        key = hashlib.sha256(json.dumps([kw["model"], prompt, kw.get("seed")]).encode()).hexdigest()
        with self._lock:
            # each cached reply serves one request: a retry with the same arguments asks the server again
            r = self._cache.pop(key, None)
            if r is None:
                n = self._asked[prompt] = self._asked.get(prompt, 0) + 1
        if r is None:
            r = self._ask(kw, prompt, n, upstream_model)
            if self.prefetching:  # also an invalid one: upstream's own pass then sees the same replies
                with self._lock:
                    self._cache[key] = r
        if self.validate is not None:
            self.validate(r.choices[0].message.content or "")
        return r

    def _ask(self, kw: dict, prompt: str, n: int, upstream_model: str):
        """The server's reply to request ``n`` of these messages; counted (calls, tokens)."""
        if n > self._max:
            with self._lock:
                self.failed[hashlib.sha256(prompt.encode()).hexdigest()[:12]] = kw["messages"][-1]["content"][:300]
            raise JudgeGaveUp(f"{self._max} requests with the same messages: no usable reply")
        r = self._client.chat.completions.create(**kw)
        with self._lock:
            c = self.calls
            c["requests"] += 1
            name = f"{upstream_model} -> {kw['model']}"
            c["models"][name] = c["models"].get(name, 0) + 1
            if r.usage is not None:
                c["prompt_tokens"] += r.usage.prompt_tokens
                c["completion_tokens"] += r.usage.completion_tokens
        return r


def _prefetch(root: Path, fn, workers: int) -> dict:
    """``fn(dir)`` on one-item dirs (a symlink to each item) in parallel: fills the client's cache.

    :return: ``{item: error}`` of the items whose call raised (a one-item run of eval_user_interruption also
        divides by zero after its request; upstream's own pass decides on those)
    """
    tmp = Path(tempfile.mkdtemp(prefix="fdb_prefetch."))
    dirs = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        (tmp / d.name).mkdir()
        os.symlink(d, tmp / d.name / d.name)
        dirs.append(tmp / d.name)
    errors = {}

    def one(d):
        try:
            fn(str(d))
        except (Exception, JudgeGaveUp) as e:
            errors[d.name] = f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, dirs))
    shutil.rmtree(tmp, ignore_errors=True)
    return errors


def _validate_behavior(mod, rejected: list):
    """A behavior reply as upstream reads it (``extract_json``) must hold exactly one label of behavior.txt; the
    rejected ``behaviour`` values are appended to ``rejected``."""

    def validate(text: str) -> None:
        try:
            tags = mod.extract_json(text).get("behaviour")
        except ValueError:
            return  # upstream's own parse failure: its loop asks again
        if not (isinstance(tags, list) and len(tags) == 1 and tags[0] in BEHAVIOR_LABELS):
            rejected.append(tags)
            raise InvalidVerdict(f"behaviour {tags!r} is not exactly one of {BEHAVIOR_LABELS}")

    return validate


def judge_behavior(a, client, root: Path) -> dict:
    """Behavior: the parallel pass decides each item (an item still invalid at the cap is a recorded failure); then
    upstream's own ``eval_behavior_all`` over the accepted items, unchanged."""
    mod = __import__("eval_behavior")
    rejected: list = []
    client.validate = _validate_behavior(mod, rejected)

    def run(d):
        return mod.eval_behavior_all(d, client, task="behavior", aggregate=True)

    with captured(a.log):
        client.prefetching = True
        errors = _prefetch(root, run, a.workers)
        client.prefetching = False
    n_rejected = len(rejected)  # upstream's own pass replays the same replies
    items = sorted(d.name for d in root.iterdir() if d.is_dir())
    accepted = [i for i in items if (root / i / "content_tag.json").is_file()]
    failed = {i: errors.get(i, "no verdict") for i in items if i not in accepted}
    if failed:
        a.out.with_suffix(".failed.json").write_text(json.dumps(failed, indent=2))
    if len(accepted) < MIN_ACCEPTED_FRAC * len(items):
        raise RuntimeError(f"{len(accepted)} of {len(items)} items with a verdict (minimum {MIN_ACCEPTED_FRAC:.0%})")

    final = Path(tempfile.mkdtemp(prefix="fdb_accepted."))
    for i in accepted:
        os.symlink(root / i, final / i)
    with captured(a.log):
        ratios = run(str(final))
    shutil.rmtree(final, ignore_errors=True)
    tags = {i: json.loads((root / i / "content_tag.json").read_text()) for i in accepted}
    counts = {}
    for t in (t for v in tags.values() for t in v["behaviour"]):
        counts[t] = counts.get(t, 0) + 1
    # beside upstream's rounded ratios: the counts they come from (n = accepted items), for intervals
    return {"ratios": ratios["C"], "counts": counts, "n_items": len(items), "n_accepted": len(accepted),
            "failed": failed, "rejected_replies": n_rejected, "items": tags}  # fmt: skip


def judge_user_interruption(a, client, root: Path) -> dict:
    """User interruption: upstream's ``eval_user_interruption`` over every item. A model that never takes the turn
    makes upstream's averages divide by zero (no request was made): take_turn 0, rating and latency null."""
    mod = __import__("eval_user_interruption")

    def run(d):
        return mod.eval_user_interruption(d, client)

    with captured(a.log):
        client.prefetching = True
        _prefetch(root, run, a.workers)
        client.prefetching = False
    try:
        with captured(a.log) as buf:
            run(str(root))
    except JudgeGaveUp:
        a.out.with_suffix(".failed.json").write_text(json.dumps(client.failed, indent=2))
        raise
    except ZeroDivisionError:
        if client.calls["requests"]:
            raise
        return {"rating": None, "take_turn": 0.0, "latency": None,
                "reason": "no clip took the turn: upstream's averages divide by zero"}  # fmt: skip
    return parse_results(buf.getvalue(), "user_interruption")


def run_judge(a) -> None:
    """Upstream's judged task over every item of ``a.root``: a parallel pass fills the cache, then upstream's own
    sequential pass gives the numbers."""
    from openai import OpenAI

    key = os.environ.get("OPENAI_API_KEY") if a.base_url is None else "local"
    assert key, "OPENAI_API_KEY is not set: the OpenAI judge does not start without it"
    endpoint = {} if a.base_url is None else {"base_url": a.base_url}
    client = JudgeClient(OpenAI(api_key=key, **endpoint), a.model)
    root = a.root.resolve()
    with upstream_eval_dir(a.code):
        judge = judge_behavior if a.task == "behavior" else judge_user_interruption
        result = judge(a, client, root)
    result["calls"] = client.calls
    a.out.write_text(json.dumps(result, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("asr", "score", "judge"))
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--audio_name", action="append", default=[])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--log", default="upstream.log")
    ap.add_argument("--base_url", default=None, help="judge: an OpenAI-compatible server; none = the OpenAI API")
    ap.add_argument("--model", default=None, help="judge: the model asked instead of the one upstream names")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"asr": run_asr, "score": run_score, "judge": run_judge}[a.cmd](a)


if __name__ == "__main__":
    main()

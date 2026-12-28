"""HumDial-FDBench (ICASSP 2026 HumDial Challenge Track 2, arXiv 2604.21406) for moshi_family models.

The official scorer (github ASLP-lab/Hum-Dial ``Full-Duplex_Interaction/evaluation`` at ``HUMDIAL_CODE_COMMIT``) runs
unmodified; the models answer through their offline drivers (the duplex seam). Runtime code, design and the
deviation list: ``speech_llm/full_duplex/evaluations/humdial`` (``layout.PROTOCOL_NOTES``).

Jobs:
  * ``HumDialData``       -- the test zip at ``HUMDIAL_DATA_REVISION`` (one file; jobs unpack what they need
    node-local).
  * ``HumDialInference``  -- one model, one language: a reply per input wav, cut to the input (packed tree).
  * ``HumDialTranscribe`` -- the scorer minus the LLM judge: ASR, Silero VAD timing, first-response delays, the two
    timestamp-judged rejection rates (``summary.json``, ``counts.json``, the transcripts as a packed tree).
  * ``HumDialJudge``      -- upstream ``eval.py`` on the transcripts with an OpenAI-compatible judge.
  * ``HumDialScore``      -- Int / Rej / Delay / Final per language and combined (``summary.json``).
  * ``humdial_benchmark_py`` -- wiring of one model.
  * ``HumDialStopWindow`` / ``humdial_stop_window_py`` -- stop rates after interruptions and backchannels.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import ClassVar

from sisyphus import Job, Task, tk

from .lib.file_tree_store import materialise_tree, pack_tree
from .lib.scratch import node_local_scratch
from .lib.inference_harness import BackendInferenceMixin, write_pair_manifest

#: the scorer (``evaluations.humdial.layout.CODE_REPO`` / ``CODE_COMMIT``, which the guard clones too; 2026-05-28, head
#: on 2026-11-30)
HUMDIAL_CODE_REPO = "https://github.com/ASLP-lab/Hum-Dial"
HUMDIAL_CODE_COMMIT = "dbbd8adf86bbb459aad6d07f6c8cc1572e267803"
HUMDIAL_DATA_REPO = "ASLP-lab/HumDial-FDBench"
#: the dataset revision (2026-04-24, its head on 2026-11-30)
HUMDIAL_DATA_REVISION = "ed1770a6265ffe9f0e5cd999290936ccab43482b"
HUMDIAL_DATA_FILE = "Humdial-Track2-Test.zip"
HUMDIAL_DATA_SHA256 = "50de11aeb1520301719d8784751ad1843b9764dc052de0b692566f87f9e3d995"


def _humdial_lib(*extra: str):
    """``speech_llm`` on sys.path (absolute, so the worker's cwd does not matter) -> the ``humdial`` package, with
    ``layout`` and the ``extra`` submodules loaded."""
    import importlib

    from .common import speech_llm_src

    lib = speech_llm_src()
    if lib not in sys.path:
        sys.path.insert(0, lib)
    for name in ("layout", *extra):
        importlib.import_module(f"speech_llm.full_duplex.evaluations.humdial.{name}")
    from speech_llm.full_duplex.evaluations import humdial

    return humdial


class HumDialData(Job):
    """The test zip from the HF dataset at a pinned revision (login node, needs internet), sha256-checked."""

    def __init__(self, *, revision: str = HUMDIAL_DATA_REVISION, sha256: str = HUMDIAL_DATA_SHA256):
        self.revision = revision
        self.sha256 = sha256
        self.out_zip = self.output_path(HUMDIAL_DATA_FILE)
        self.out_manifest = self.output_path("manifest.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import collections
        import hashlib
        import urllib.request

        url = f"https://huggingface.co/datasets/{HUMDIAL_DATA_REPO}/resolve/{self.revision}/{HUMDIAL_DATA_FILE}"
        part = self.out_zip.get_path() + ".part"
        h = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=600) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 22):
                h.update(chunk)
                f.write(chunk)
        assert h.hexdigest() == self.sha256, (h.hexdigest(), self.sha256)
        os.replace(part, self.out_zip.get_path())
        counts = collections.Counter(
            "/".join(n.split("/")[1:3])
            for n in zipfile.ZipFile(self.out_zip.get_path()).namelist()
            if n.endswith(".wav")
        )
        with open(self.out_manifest.get_path(), "w") as f:
            json.dump({"url": url, "sha256": self.sha256, "wavs": dict(sorted(counts.items()))}, f, indent=2)


def extract_lang(zip_path: str, lang: str, dst: Path, categories=()) -> Path:
    """The language's category dirs from the test zip into ``dst``; returns ``dst/<lang dir>``."""
    lay = _humdial_lib().layout
    prefix = lay.LANG_DIRS[lang] + "/"
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            if not n.startswith(prefix) or n.endswith("/"):
                continue
            if categories and n[len(prefix) :].split("/")[0] not in categories:
                continue
            z.extract(n, dst)
    return dst / lay.LANG_DIRS[lang]


class HumDialInference(BackendInferenceMixin, Job):
    """Every input wav of one language (``categories`` / ``limit``: a subset) through the backend's offline driver in
    manifest mode; each reply cut / zero-padded to its input (``evaluations.humdial.layout.fit_to_input``). Output: a
    packed tree (``file_tree_store``) of ``<category>/<stem>_output.wav`` + ``fit.json``.

    Backend identity as hashable primitives, as ``SpeechInference``'s offline path takes them: the driver module and
    its arguments, the model venv's python, the overlay, the seed (the drivers seed batch n with seed + its first
    clip's index) and the batch size."""

    __sis_hash_exclude__: ClassVar[dict] = {
        "categories": (),
        "limit": 0,
        "lora_weights": None,
        "lora_config": None,
        "code_version": 1,
    }

    def __init__(
        self,
        *,
        data_zip: tk.Path,
        lang: str,
        venv_python_path,
        offline_module: str,
        offline_extra_args: tuple = (),
        extra_inputs: tuple = (),
        lora_weights: tk.Path | None = None,
        lora_config: tk.Path | None = None,
        seed: int | None = None,
        batch_size: int = 16,
        categories: tuple = (),
        limit: int = 0,
        code_version: int = 1,
    ):
        assert lang in ("en", "zh"), lang
        self.data_zip = data_zip
        self.lang = lang
        self.venv_python_path = venv_python_path
        self.offline_module = offline_module
        self.offline_extra_args = tuple(offline_extra_args)
        self.extra_inputs = tuple(extra_inputs)
        self.lora_weights = lora_weights
        self.lora_config = lora_config
        self.seed = seed
        self.batch_size = batch_size
        self.categories = tuple(categories)
        self.limit = limit
        self.code_version = code_version
        # what BackendInferenceMixin._offline reads; no server, script or retrieval LLM on this path
        self.offline_script = None
        self.retrieval_llm = None
        self.out_dir = self.output_path("replies", directory=True)
        self.out_fit = self.output_path("fit.json")
        self.rqmt = {"gpu": 1, "cpu": 4, "mem": 48, "time": 6}

    @classmethod
    def hash(cls, parsed_args):
        # ``extra_inputs`` (the backend's job outputs its args name) only records dependencies, as in SpeechInference
        return super().hash({k: v for k, v in parsed_args.items() if k != "extra_inputs"})

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """Replies written / clips (``progress_watcher`` over the node-local scratch, in ``progress.json``)."""
        from .common import job_progress_fraction

        return job_progress_fraction(self, ("progress.json",))

    def _python_exe(self):
        return self.venv_python_path.get()

    def run(self):
        """Node-local scratch (``node_local_scratch``): the language's inputs unzipped, the driver's replies; only
        the packed tree reaches /hpcwork. The driver does not resume: a retry starts over."""

        lay = _humdial_lib().layout
        scratch = node_local_scratch("humdial", fresh=True)
        try:
            self._run(lay, scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def _run(self, lay, scratch: Path):
        """Unzip the language, run the driver on the selected clips, fit each reply to its input, pack the replies."""
        from .common import progress_watcher

        data = extract_lang(self.data_zip.get_path(), self.lang, scratch / "data", self.categories)
        replies = scratch / "replies"
        names = self.categories or tuple(c.name for c in lay.CATEGORIES)
        items = [
            (w, replies / name / lay.output_name(w.name))
            for name in names
            for w in lay.select_items(data / name, self.limit)
        ]
        print(f"[humdial] {self.lang}: {len(items)} clips in {len(names)} categories", flush=True)
        manifest = write_pair_manifest(items)
        # the driver writes each reply into node-local scratch; the manager can only read the marker
        with progress_watcher(lambda: (sum(1 for _, o in items if o.exists()), len(items))):
            self._offline(python_exe=self._python_exe(), manifest=manifest, batch_size=self.batch_size)
        stats = [lay.fit_to_input(i, o) for i, o in items]
        fit = {
            "clips": len(stats),
            "audio_h": round(sum(s["in_s"] for s in stats) / 3600, 3),
            "reply_rate": stats[0]["sr"],
            "cut_longer": sum(1 for s in stats if s["cut"] > 0),
            "padded_shorter": sum(1 for s in stats if s["cut"] < 0),
            "max_cut_s": round(max(0, *(s["cut"] for s in stats)) / stats[0]["sr"], 3),
            "max_pad_s": round(max(0, *(-s["cut"] for s in stats)) / stats[0]["sr"], 3),
        }
        print("[humdial]", fit, flush=True)
        Path(self.out_fit.get_path()).write_text(json.dumps(fit, indent=2))
        n = pack_tree(replies, self.out_dir.get_path())
        print(f"[humdial] packed {n} replies", flush=True)


class HumDialStopWindow(BackendInferenceMixin, Job):
    """Stop rate of one model within 2 s of an interruption (I) and of a backchannel (B), arXiv 2610.35581."""

    __sis_hash_exclude__: ClassVar[dict] = {"lora_weights": None, "lora_config": None, "limit": 0, "code_version": 1}

    def __init__(
        self,
        *,
        data_zip: tk.Path,
        venv_python_path,
        offline_module: str,
        offline_extra_args: tuple = (),
        extra_inputs: tuple = (),
        lora_weights: tk.Path | None = None,
        lora_config: tk.Path | None = None,
        seed: int | None = None,
        batch_size: int = 16,
        limit: int = 0,
        threshold_db: float = -45.0,
        code_version: int = 2,  # 2: a stop begins at or after the interjection
    ):
        self.data_zip = data_zip
        self.venv_python_path = venv_python_path
        self.offline_module = offline_module
        self.offline_extra_args = tuple(offline_extra_args)
        self.extra_inputs = tuple(extra_inputs)
        self.lora_weights = lora_weights
        self.lora_config = lora_config
        self.seed = seed
        self.batch_size = batch_size
        self.limit = limit
        # speech = reply frame RMS above this (dBFS): the replies' silence sits near -72, 95% of speech above -65
        self.threshold_db = threshold_db
        self.code_version = code_version
        # what BackendInferenceMixin._offline reads; no server, script or retrieval LLM on this path
        self.offline_script = None
        self.retrieval_llm = None
        self.out_summary = self.output_path("summary.json")
        self.out_rows = self.output_path("rows.json")
        self.out_traces = self.output_path("traces.npz")
        self.out_replies = self.output_path("replies", directory=True)
        self.rqmt = {"gpu": 1, "cpu": 4, "mem": 48, "time": 5}

    @classmethod
    def hash(cls, parsed_args):
        # ``extra_inputs`` only records dependencies, as in HumDialInference
        return super().hash({k: v for k, v in parsed_args.items() if k != "extra_inputs"})

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """Replies written over both passes (``progress_watcher``, in ``progress.json``)."""
        from .common import job_progress_fraction

        return job_progress_fraction(self, ("progress.json",))

    def _python_exe(self):
        return self.venv_python_path.get()

    def run(self):
        """Node-local scratch for both passes; the driver does not resume, so a retry starts over."""
        import numpy as np

        from .common import progress_watcher

        sw = _humdial_lib("stop_window").stop_window
        scratch = node_local_scratch("humdial_stop", fresh=True)
        try:
            data = extract_lang(self.data_zip.get_path(), "en", scratch / "data", sw.CATEGORIES)
            items = sw.plan(data, limit=self.limit)
            print(f"[humdial-stop] {len(items)} items, 2 passes, speech above {self.threshold_db} dBFS", flush=True)
            passes = []  # the pairs of each pass started so far

            def drive(pairs):
                passes.append(pairs)
                manifest = write_pair_manifest(pairs, name=f"offline_manifest_pass{len(passes)}.json")
                self._offline(python_exe=self._python_exe(), manifest=manifest, batch_size=self.batch_size,
                              driver_args=("--text_trace",))  # fmt: skip

            with progress_watcher(lambda: (sum(o.exists() for p in passes for _, o in p), 2 * len(items))):
                rows, traces = sw.measure(items, scratch / "passes", drive, self.threshold_db)
            summary = {**sw.summarise(rows), "threshold_db": self.threshold_db, "limit": self.limit,
                       "partial": bool(self.limit)}  # fmt: skip
            print("[humdial-stop]", {k: summary[k] for k in ("audio", "control", "no_onset")}, flush=True)
            Path(self.out_summary.get_path()).write_text(json.dumps(summary, indent=2))
            Path(self.out_rows.get_path()).write_text(json.dumps(rows))
            np.savez_compressed(self.out_traces.get_path(), **traces)
            n = pack_tree(scratch / "passes" / "p2_out", self.out_replies.get_path())
            print(f"[humdial-stop] packed {n} files of pass 2", flush=True)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


def transcribe_counts(work: Path, categories: list[str]) -> tuple[int, int] | None:
    """``evaluations.humdial.transcribe``'s ASR stage as (wavs with a ``<stem>.json`` beside them, wavs) over the
    category dirs of ``work``, as its own ``missing`` test counts them; None until the dirs are laid out."""
    wavs = [w for c in categories for w in (work / c).glob("*.wav")]
    if not wavs:
        return None
    return sum(1 for w in wavs if w.with_suffix(".json").exists()), len(wavs)


class HumDialTranscribe(Job):
    """``evaluations.humdial.transcribe`` in the scoring venv (upstream's requirements.txt; models in its image,
    ``evaluations.humdial.assets``) on one inference job's replies. Outputs: ``summary.json`` (per category:
    first-response delay, rejection rate, stop / response latency; L and its score without the judge), ``counts.json``
    (per-item values, the judge-free inputs of ``HumDialScore``), ``transcripts`` (every json the scorer wrote, packed:
    the judge reads it)."""

    __sis_hash_exclude__: ClassVar[dict] = {"categories": (), "limit": 0, "code_version": 1}

    def __init__(
        self,
        *,
        code_dir: tk.Path,
        data_zip: tk.Path,
        replies: tk.Path,
        lang: str,
        eval_python,
        categories: tuple = (),
        limit: int = 0,
        code_version: int = 1,
    ):
        self.code_dir = code_dir
        self.data_zip = data_zip
        self.replies = replies
        self.lang = lang
        self.eval_python = eval_python
        self.categories = tuple(categories)
        self.limit = limit
        self.code_version = code_version
        self.out_summary = self.output_path("summary.json")
        self.out_counts = self.output_path("counts.json")
        self.out_tree = self.output_path("transcripts", directory=True)
        # 8 parallel ASR processes + 5 Silero workers (evaluations.humdial.transcribe); the GPU mostly idles: upstream's
        # ASR is one file per call (smoke 2026-11-30: 0.55 s a file with 4 processes)
        self.rqmt = {"gpu": 1, "cpu": 16, "mem": 64, "time": 4}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def completed_fraction(self):
        """Clips transcribed / clips (``progress_watcher`` over the node-local scratch, in ``progress.json``)."""
        from .common import job_progress_fraction

        return job_progress_fraction(self, ("progress.json",))

    def run(self):
        from .common import worker_env

        scratch = node_local_scratch("humdial_score", fresh=True)
        try:
            self._run(scratch, worker_env)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def _run(self, scratch: Path, worker_env):
        """``evaluations.humdial.transcribe`` on the unpacked inputs and replies; every json it wrote is packed for the
        judge."""
        from .common import progress_watcher

        data = extract_lang(self.data_zip.get_path(), self.lang, scratch / "data", self.categories)
        replies = materialise_tree(self.replies.get_path(), scratch / "replies")
        work = scratch / "work"
        cmd = [self.eval_python.get(), "-m", "speech_llm.full_duplex.evaluations.humdial.transcribe",
               "--code", self.code_dir.get_path(),
               "--data", str(data), "--replies", str(replies), "--lang", self.lang, "--work", str(work),
               "--out_counts", self.out_counts.get_path(), "--out_summary", self.out_summary.get_path(),
               "--limit", str(self.limit)]  # fmt: skip
        if self.categories:
            cmd += ["--categories", ",".join(self.categories)]
        print("[humdial]", " ".join(cmd), flush=True)
        lay = _humdial_lib().layout
        with progress_watcher(lambda: transcribe_counts(work, [c.name for c in lay.CATEGORIES])):
            subprocess.run(cmd, env=worker_env(offline=True, pythonpath="lib"), check=True)
        keep = scratch / "transcripts"
        dirs = [c.name for c in lay.CATEGORIES] + ["talk_to_others_for_eval", "timing"]
        for d in dirs:
            for f in (work / d).rglob("*.json") if (work / d).is_dir() else ():
                dst = keep / f.relative_to(work)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
        n = pack_tree(keep, self.out_tree.get_path())
        print(f"[humdial] packed {n} transcripts", flush=True)


class HumDialJudge(Job):
    """``evaluations.humdial.judge``: upstream ``eval.py`` on one ``HumDialTranscribe``'s transcripts. ``judge_model``
    is served by ``vllm_server`` on this job's GPU (``base_url`` None), or reached at ``base_url`` with the key in
    ``$<api_key_env>`` (a mini_task: no GPU needed). ``seed``: per request (+1 per retry of an
    item; the MFDB fork's convention), None sends none (upstream). Output ``judge.json``: per category the tag counts,
    the passed count, judged vs present groups and every item's tags; ``judge.json.tags``: upstream's tag files."""

    __sis_hash_exclude__: ClassVar[dict] = {"base_url": None, "api_key_env": "", "code_version": 1, "categories": ()}

    def __init__(
        self,
        *,
        code_dir: tk.Path,
        transcripts: tk.Path,
        eval_python,
        judge_model: str,
        base_url: str | None = None,
        api_key_env: str = "",
        seed: int | None = 1,
        code_version: int = 1,
        categories: tuple = (),
    ):
        self.code_dir = code_dir
        self.transcripts = transcripts
        self.seed = seed
        self.categories = tuple(categories)  # the transcribe job's subset (judged ones among them); () = all
        self.eval_python = eval_python
        self.judge_model = judge_model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.code_version = code_version
        self.out_judge = self.output_path("judge.json")
        if base_url is None:
            from .common import vllm_gpu_mem_gb

            self.rqmt = {"gpu": 1, "cpu": 4, "mem": 48, "time": 4, "gpu_mem_gb": vllm_gpu_mem_gb(judge_model)}
        else:
            self.rqmt = None

    def tasks(self):
        yield Task("run", mini_task=True) if self.rqmt is None else Task("run", rqmt=self.rqmt)

    def _judge(self, tree: str, url: str) -> None:
        from .common import worker_env

        cmd = [self.eval_python.get(), "-m", "speech_llm.full_duplex.evaluations.humdial.judge",
               "--code", self.code_dir.get_path(), "--tree", tree,
               "--base_url", url, "--model", self.judge_model, "--out", self.out_judge.get_path()]  # fmt: skip
        if self.api_key_env:
            cmd += ["--api_key_env", self.api_key_env]
        if self.categories:
            cmd += ["--categories", ",".join(self.categories)]
        if self.seed is not None:
            cmd += ["--seed", str(self.seed)]
        shutil.rmtree(self.out_judge.get_path() + ".tags", ignore_errors=True)  # a failed attempt's
        print("[humdial]", " ".join(cmd), flush=True)
        subprocess.run(cmd, env=worker_env(offline=False, pythonpath="lib"), check=True)

    def run(self):
        from .common import vllm_server
        from .lib.file_tree_store import tree_root

        # gpt-oss's harmony tokenizer caches its vocab in /tmp/tiktoken-rs-cache, shared by every user of a node: a dir
        # another user created there refuses ours (test node 2026-11-30, HTTP 500 on every request)
        os.environ.setdefault("TIKTOKEN_RS_CACHE_DIR", os.path.abspath("tiktoken_rs_cache"))
        with tree_root(self.transcripts.get_path(), name="transcripts") as tree:
            if self.base_url is not None:
                self._judge(tree, self.base_url)
                return
            with vllm_server(self.judge_model) as url:
                self._judge(tree, url)


class HumDialScore(Job):
    """The leaderboard's numbers (``evaluations.humdial.aggregate.report``) per language and combined as the leaderboard
    does. ``counts``: ``{lang: HumDialTranscribe.out_counts}``; ``judges``: ``{lang: HumDialJudge.out_judge}``.
    ``summary.json``: ``headline`` only for a full run (every category, no limit, every item judged); otherwise
    ``partial_headline`` and the reasons in ``partial``."""

    def __init__(self, *, counts: dict, judges: dict, judge_model: str):
        assert set(counts) == set(judges), (sorted(counts), sorted(judges))
        self.counts = counts
        self.judges = judges
        self.judge_model = judge_model
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        aggregate = _humdial_lib("aggregate").aggregate

        langs = {
            lang: {
                "counts": json.loads(Path(self.counts[lang].get_path()).read_text()),
                "judge": json.loads(Path(self.judges[lang].get_path()).read_text()),
            }
            for lang in self.counts
        }
        out = aggregate.report(langs, self.judge_model)
        with open(self.out_summary.get_path(), "w") as f:
            json.dump(out, f, indent=2)


def humdial_eval_venv() -> tk.AbstractPath:
    from speech_llm.full_duplex.sis_recipe.doriank.venvs import humdial_eval_venv as _v

    return _v()


def humdial_benchmark_py(
    tag: str,
    *,
    backend,
    venv_python,
    langs=("en",),
    seed: int | None = None,
    batch_size: int = 16,
    moshi_checkpoint: tk.Path | None = None,
    checkpoint_step: int | None = None,
    moshi_overlay_kind: str = "lora",
    judge: dict | None = None,
    code_version: int = 1,
) -> dict:
    """One model on HumDial-FDBench: per language inference + transcription (+ judge and score with ``judge``:
    ``HumDialJudge`` keywords). ``backend``: a ``BackendSpec`` with an ``offline_module``; the checkpoint keywords as
    ``fdb_benchmark_py`` (``ppx_ckpt(...).ckpt``). Registers ``humdial/<tag>/<lang>/{replies,transcripts,
    asr/summary.json}`` and, judged, ``humdial/<tag>/summary.json``. Returns ``{lang: HumDialTranscribe}``."""
    from i6_core.tools.git import CloneGitRepositoryJob

    from .knowledge_benchmark import resolve_lora

    assert backend.offline_module and backend.server is None, f"{tag}: HumDial runs offline drivers only"
    lora_weights, lora_config = resolve_lora(moshi_checkpoint, checkpoint_step, moshi_overlay_kind)
    code = CloneGitRepositoryJob(url=HUMDIAL_CODE_REPO, commit=HUMDIAL_CODE_COMMIT, checkout_folder_name="Hum-Dial",
                                 files_to_checkout=["Full-Duplex_Interaction/evaluation"]).out_repository  # fmt: skip
    data = HumDialData()
    tk.register_output("benchmark/humdial/data", data.out_zip)
    # also the guard's checkout (tests/evaluations/humdial/test_humdial.py)
    tk.register_output("benchmark/humdial/code", code)
    eval_python = humdial_eval_venv()
    out = {}
    judges = {}
    for lang in langs:
        inf = HumDialInference(
            data_zip=data.out_zip, lang=lang, venv_python_path=venv_python, offline_module=backend.offline_module,
            offline_extra_args=backend.offline_extra_args, extra_inputs=backend.extra_inputs,
            lora_weights=lora_weights, lora_config=lora_config,
            seed=seed, batch_size=batch_size, code_version=code_version,
        )  # fmt: skip
        # rqmt is not hashed; the backend's memory (PersonaPlex 48 GB for the checkpoint prefetch, Haru 32, ...)
        inf.rqmt = {**inf.rqmt, "mem": max(inf.rqmt["mem"], (backend.rqmt_override or {}).get("mem", 0))}
        tr = HumDialTranscribe(code_dir=code, data_zip=data.out_zip, replies=inf.out_dir, lang=lang,
                               eval_python=eval_python)  # fmt: skip
        tk.register_output(f"humdial/{tag}/{lang}/replies", inf.out_dir)
        tk.register_output(f"humdial/{tag}/{lang}/transcripts", tr.out_tree)
        tk.register_output(f"humdial/{tag}/{lang}/asr/summary.json", tr.out_summary)
        tr.add_alias(f"humdial/{tag}/{lang}/transcribe")
        inf.add_alias(f"humdial/{tag}/{lang}/inference")
        out[lang] = tr
        if judge:
            j = HumDialJudge(code_dir=code, transcripts=tr.out_tree, eval_python=eval_python,
                             categories=tr.categories, **judge)  # fmt: skip
            tk.register_output(f"humdial/{tag}/{lang}/judge.json", j.out_judge)
            j.add_alias(f"humdial/{tag}/{lang}/judge")
            judges[lang] = j.out_judge
    if judge:
        sc = HumDialScore(counts={lang: tr.out_counts for lang, tr in out.items()}, judges=judges,
                          judge_model=judge["judge_model"])  # fmt: skip
        tk.register_output(f"humdial/{tag}/summary.json", sc.out_summary)
        sc.add_alias(f"humdial/{tag}/score")
    return out


def humdial_stop_window_py(
    tag: str,
    *,
    backend,
    venv_python,
    seed: int | None = None,
    batch_size: int = 16,
    limit: int = 0,
    moshi_checkpoint: tk.Path | None = None,
    checkpoint_step: int | None = None,
    moshi_overlay_kind: str = "lora",
    code_version: int = 2,
) -> HumDialStopWindow:
    """One model on the stop window; registers ``humdial_stop/<tag>/``."""
    from .knowledge_benchmark import resolve_lora

    assert backend.offline_module and backend.server is None, f"{tag}: the stop window runs offline drivers only"
    lora_weights, lora_config = resolve_lora(moshi_checkpoint, checkpoint_step, moshi_overlay_kind)
    job = HumDialStopWindow(
        data_zip=HumDialData().out_zip, venv_python_path=venv_python, offline_module=backend.offline_module,
        offline_extra_args=backend.offline_extra_args, extra_inputs=backend.extra_inputs,
        lora_weights=lora_weights, lora_config=lora_config,
        seed=seed, batch_size=batch_size, limit=limit, code_version=code_version,
    )  # fmt: skip
    # rqmt is not hashed; the backend's memory, as humdial_benchmark_py
    job.rqmt = {**job.rqmt, "mem": max(job.rqmt["mem"], (backend.rqmt_override or {}).get("mem", 0))}
    for name, out in (("summary.json", job.out_summary), ("rows.json", job.out_rows),
                      ("traces.npz", job.out_traces), ("replies", job.out_replies)):  # fmt: skip
        tk.register_output(f"humdial_stop/{tag}/{name}", out)
    job.add_alias(f"humdial_stop/{tag}/measure")
    return job

"""Sisyphus jobs: Seamless Interaction (arXiv 2606.11167 data) -> durable audio -> per-axis Mimi codes.

Four-stage pipeline, parameterized by
``(label, split)`` so it scales from ``improvised``/``dev`` to naturalistic + train later:

  SeamlessInteractionIndexJob  -- filelist.csv -> paired interactions -> shards/<k>.json
  SeamlessAudioDownloadJob     -- (sharded) hf download -> extract wav+json -> 24k mono FLAC (durable)
  MergeSeamlessAudio           -- concat shard manifests (records point into the shards)
  SeamlessSegmentEncodeJob     -- (GPU) audio+transcripts -> per-axis mimi.encode -> codes + index.jsonl

Downloads use only HuggingFace (``hf_hub_download``, reachable from compute nodes); tars stream into
node-local ``/tmp`` and are deleted after extraction (only the resampled audio is kept). The encode reuses
the base-Moshi mimi (``kyutai/moshiko-pytorch-bf16``) so codes match the policy. Workers live in the
moshi_family lib (``rl/seamless_*_main.py``) and run in ``moshi_family_venv``.
"""

from __future__ import annotations

from typing import ClassVar
import csv
import hashlib
import io
import json
import math
import os
import random
import urllib.request
from collections import defaultdict

from sisyphus import Job, Task, tk

from .common import MarkerProgress, run_worker_script
from .lib.inference_harness import _moshi_family_pythonpath

FILELIST_URL = "https://raw.githubusercontent.com/facebookresearch/seamless_interaction/main/assets/filelist.csv"
#: What ``FILELIST_URL`` (``main``, hashed as the default) resolves to: the last commit touching the file (2025-08-16),
#: which reproduces every shard of SeamlessInteractionIndexJob.Fn8d3uPvrmdJ (2026-07-01). An upstream change to ``main``
#: no longer changes a rebuild under the same hash.
FILELIST_COMMIT = "29f819d1d6610fabd0e9d9d3bea67afb644dde9e"
FILELIST_SHA256 = "e8ecdfd690286502193489b638208b70d1834dc3e25e2145050618e14dd568dc"

#: One Mimi frame (1920 samples at 24 kHz, 12.5 Hz): the shortest stored silence tail
MIMI_FRAME_S = 0.08


def normalize_silence_tail_s(silence_tail_s) -> float:
    """``silence_tail_s`` as a plain Python float (hashed and put into the alias: 12, 12.0 and np.float64(12) are one
    job). 0 = legacy; otherwise finite and at least one Mimi frame (a shorter value would round to (almost) no
    samples in the worker, a new hash for the legacy output). ValueError otherwise."""
    s = float(silence_tail_s)
    if not (s == 0 or (math.isfinite(s) and s >= MIMI_FRAME_S)):
        raise ValueError(f"silence_tail_s must be 0 or a finite value >= {MIMI_FRAME_S} s (one Mimi frame), got {s}")
    return s


class SeamlessInteractionIndexJob(Job):
    """Select fully-paired interactions for ``(label, split)`` and pack them into ``num_shards`` shards.

    Reads the official ``filelist.csv`` (file_id -> label/split/batch_idx/archive_idx), keeps interactions
    whose BOTH participants are present, caps to ``max_interactions``, and round-robins them into shards.
    Emits ``shards/<k>.json`` (each: label/split + its interactions with per-file archive locations)."""

    __sis_hash_exclude__: ClassVar[dict] = {"seed": 0, "rqmt": None, "filelist_url": FILELIST_URL}

    def __init__(
        self,
        *,
        label: str = "improvised",
        split: str = "dev",
        num_shards: int = 4,
        max_interactions: int | None = None,
        seed: int = 0,
        filelist_url: str = FILELIST_URL,
        rqmt: dict | None = None,
    ):
        self.label = label
        self.split = split
        self.num_shards = num_shards
        self.max_interactions = max_interactions
        self.seed = seed
        self.filelist_url = filelist_url
        self.out_dir = self.output_path("shards", directory=True)
        self.rqmt = rqmt or {"cpu": 1, "mem": 4, "time": 1}

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        url = self.filelist_url
        if url == FILELIST_URL:
            url = url.replace("/main/", f"/{FILELIST_COMMIT}/")
        raw = urllib.request.urlopen(url, timeout=120).read()
        sha = hashlib.sha256(raw).hexdigest()
        if url != self.filelist_url and sha != FILELIST_SHA256:
            raise RuntimeError(f"{url}: sha256 {sha} != pinned {FILELIST_SHA256}")
        data = raw.decode()
        by_key: dict[str, list[dict]] = defaultdict(list)
        for row in csv.DictReader(io.StringIO(data)):
            if row["label"] != self.label or row["split"] != self.split:
                continue
            fid = row["file_id"]
            key = "_".join(fid.split("_")[:3])  # V.._S.._I.. (interaction)
            by_key[key].append(
                {"file_id": fid, "batch_idx": int(row["batch_idx"]), "archive_idx": int(row["archive_idx"])}
            )
        paired = [
            {"key": key, "files": sorted(files, key=lambda f: f["file_id"])[:2]}
            for key, files in by_key.items()
            if len(files) >= 2
        ]
        paired.sort(key=lambda it: it["key"])
        random.Random(self.seed).shuffle(paired)
        if self.max_interactions is not None:
            paired = paired[: self.max_interactions]
        shards: list[list[dict]] = [[] for _ in range(self.num_shards)]
        for i, it in enumerate(paired):
            shards[i % self.num_shards].append(it)
        out = self.out_dir.get()
        for k, interactions in enumerate(shards):
            with open(os.path.join(out, f"{k}.json"), "w") as f:
                json.dump({"label": self.label, "split": self.split, "interactions": interactions}, f)
        with open(os.path.join(out, "summary.json"), "w") as f:
            json.dump(
                {
                    "num_shards": self.num_shards,
                    "n_interactions": len(paired),
                    "per_shard": [len(s) for s in shards],
                    "filelist_url": url,
                    "filelist_sha256": sha,
                },
                f,
            )
        print(f"[index] {self.label}/{self.split}: {len(paired)} paired interactions -> {self.num_shards} shards")


class SeamlessAudioDownloadJob(Job):
    """Download one shard's archives, extract+resample both participants' audio -> durable 24k FLAC + json."""

    __sis_hash_exclude__: ClassVar[dict] = {"sample_rate": 24000, "rqmt": None, "list_empty_audio": True}

    def __init__(
        self,
        *,
        venv_python_path,
        shards_dir: tk.Path,
        shard_index: int,
        sample_rate: int = 24000,
        rqmt: dict | None = None,
        list_empty_audio: bool = False,
    ):
        """``list_empty_audio``: legacy (a pin): a recording with no samples becomes a 0-byte FLAC and its interaction
        is listed in ``manifest.jsonl``; by default neither is written."""
        self.list_empty_audio = list_empty_audio
        self.venv_python_path = venv_python_path
        self.shards_dir = shards_dir
        self.shard_index = shard_index
        self.sample_rate = sample_rate
        self.out_dir = self.output_path("data", directory=True)
        self.rqmt = rqmt or {"cpu": 4, "mem": 16, "time": 12}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        lib_parent = _moshi_family_pythonpath()
        script = os.path.join(lib_parent, "moshi_family", "rl", "legacy", "data", "seamless_download_main.py")
        shard_json = os.path.join(self.shards_dir.get(), f"{self.shard_index}.json")
        args = [
            "--shard_json",
            shard_json,
            "--out_dir",
            self.out_dir.get(),
            "--sample_rate",
            self.sample_rate,
        ]
        if getattr(self, "list_empty_audio", True):  # jobs unpickled from before the knob lack it
            args.append("--list_empty_audio")
        run_worker_script(
            self.venv_python_path.get(),
            script,
            args,
            log_label=f"Seamless download shard {self.shard_index}",
            with_hf_home=True,
            extra_env={"PYTHONPATH": lib_parent},
        )


class MergeSeamlessAudio(Job):
    """Merge sharded download outputs into one corpus dir: ``manifest.jsonl``, the shards' manifests concatenated.

    ``layout``: "manifest" (the default) writes only the manifest, each record naming the shard dir that holds its
    files (``dir``); "symlinks" also symlinks every shard's audio/ + transcripts/ files into this dir (an inode per
    file: 4 per interaction on top of the shards' own 4). The symlink merges are legacy pins.
    Readers: ``transcript_util.seamless_interactions``.
    """

    __sis_hash_exclude__: ClassVar[dict] = {"layout": "symlinks"}

    def __init__(self, *, in_dirs: list[tk.Path], layout: str = "manifest"):
        assert layout in ("manifest", "symlinks"), f"layout must be 'manifest' or 'symlinks', got {layout!r}"
        self.in_dirs = in_dirs
        self.layout = layout
        self.out_dir = self.output_path("data", directory=True)

    def tasks(self):
        yield Task("merge", mini_task=True)

    def merge(self):
        out, in_dirs = self.out_dir.get(), [d.get() for d in self.in_dirs]
        layout = getattr(self, "layout", "symlinks")  # jobs unpickled from before the knob lack it
        n = symlink_merge(in_dirs, out) if layout == "symlinks" else manifest_merge(in_dirs, out)
        print(f"[merge] {n} interactions merged ({layout})")


def _manifest_lines(shard_dir: str) -> list[str]:
    """The non-empty lines of a download shard's ``manifest.jsonl`` (none if it has no manifest)."""
    mf = os.path.join(shard_dir, "manifest.jsonl")
    if not os.path.exists(mf):
        return []
    with open(mf) as f:
        return [ln for ln in f.read().splitlines() if ln.strip()]


def _write_lines(path: str, lines: list[str]) -> None:
    with open(path, "w") as f:
        for ln in lines:
            f.write(ln + "\n")


def symlink_merge(in_dirs: list[str], out: str) -> int:
    """layout="symlinks": link every shard's audio and transcript files into ``out`` (first shard wins on a name
    clash) and concatenate the manifests; returns the number of interactions."""
    lines: list[str] = []
    for sub in ("audio", "transcripts"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    for d in in_dirs:
        for sub in ("audio", "transcripts"):
            sd = os.path.join(d, sub)
            if not os.path.isdir(sd):
                continue
            for name in os.listdir(sd):
                link = os.path.join(out, sub, name)
                if not os.path.exists(link):
                    os.symlink(os.path.join(sd, name), link)
        lines += _manifest_lines(d)
    _write_lines(os.path.join(out, "manifest.jsonl"), lines)
    return len(lines)


def manifest_merge(in_dirs: list[str], out: str) -> int:
    """layout="manifest": only the concatenated manifests, each record naming its shard (``dir``) that holds its
    files; returns the number of interactions."""
    lines = [json.dumps({**json.loads(ln), "dir": os.path.abspath(d)}) for d in in_dirs for ln in _manifest_lines(d)]
    _write_lines(os.path.join(out, "manifest.jsonl"), lines)
    return len(lines)


class SeamlessSegmentEncodeJob(MarkerProgress, Job):
    """Per-axis Mimi-encode the merged Seamless audio -> ``codes/`` + ``index.jsonl`` (the RL data_dir)."""

    __sis_hash_exclude__: ClassVar[dict] = {
        "sample_rate": 24000,
        "vad_backend": "silero",
        "seed": 0,
        "rqmt": None,
        "silence_tail_s": 0.0,
    }

    def __init__(
        self,
        *,
        venv_python_path,
        audio_dir: tk.Path,
        hf_repo: str = "kyutai/moshiko-pytorch-bf16",
        per_axis_cap: int = 2000,
        both_directions: bool = True,
        vad_backend: str = "silero",
        sample_rate: int = 24000,
        seed: int = 0,
        silence_tail_s: float = 0.0,
        rqmt: dict | None = None,
    ):
        self.venv_python_path = venv_python_path
        self.audio_dir = audio_dir
        # > 0: each span is encoded WITH this much trailing silence as one stream, stored for the RL generator
        # (``Segment.tail_codes``); 0 (hash-excluded) = the old fresh-state tail built at run time
        self.silence_tail_s = normalize_silence_tail_s(silence_tail_s)
        self.hf_repo = hf_repo
        self.per_axis_cap = per_axis_cap
        self.both_directions = both_directions
        self.vad_backend = vad_backend
        # seamless_encode_main encodes at Mimi's own rate and takes no --sample_rate
        assert sample_rate == 24000, f"sample_rate={sample_rate}: the encoder always runs at 24 kHz"
        self.sample_rate = sample_rate
        self.seed = seed
        self.out_dir = self.output_path("data", directory=True)
        self.rqmt = rqmt or {"gpu": 1, "cpu": 6, "mem": 32, "time": 8}

    @classmethod
    def hash(cls, parsed_args):
        # sisyphus hashes the raw kwargs before __init__ runs:
        # validate and normalise here too (12 == 12.0 == np.float64)
        if "silence_tail_s" in parsed_args:
            parsed_args = {**parsed_args, "silence_tail_s": normalize_silence_tail_s(parsed_args["silence_tail_s"])}
        return super().hash(parsed_args)

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def progress_root(self):
        """The worker writes its marker into ``out_dir`` (it stops early at the per-axis cap)."""
        return self.out_dir.get_path()

    def run(self):
        lib_parent = _moshi_family_pythonpath()
        script = os.path.join(lib_parent, "moshi_family", "rl", "legacy", "data", "seamless_encode_main.py")
        args = [
            "--audio_dir",
            self.audio_dir.get(),
            "--out_dir",
            self.out_dir.get(),
            "--hf_repo",
            self.hf_repo,
            "--per_axis_cap",
            self.per_axis_cap,
            "--vad_backend",
            self.vad_backend,
            "--seed",
            self.seed,
        ]
        if self.both_directions:
            args.append("--both_directions")
        silence_tail_s = getattr(self, "silence_tail_s", 0.0)  # jobs unpickled from before the arg lack it
        if silence_tail_s:
            args += ["--silence_tail_s", silence_tail_s]
        run_worker_script(
            self.venv_python_path.get(),
            script,
            args,
            log_label="Seamless segment encode",
            with_hf_home=True,
            extra_env={"PYTHONPATH": lib_parent},
        )


def seamless_audio_dir(
    *,
    venv_python_path,
    label: str = "improvised",
    split: str = "dev",
    num_shards: int = 4,
    max_interactions: int | None = None,
) -> tk.Path:
    """Build index -> sharded download -> merge and return the durable per-speaker audio ``data_dir``
    (``audio/<fid>.flac`` 24 kHz mono + ``transcripts/<fid>.json`` + ``manifest.jsonl``; a manifest-only merge leaves
    the files in the shards: read it through ``transcript_util.seamless_interactions``). Shared by the RL
    codes pipeline (``seamless_codes_data_dir``) and the separation benchmark -- same job hashes, so pointing
    a second consumer at it recomputes nothing."""
    index = SeamlessInteractionIndexJob(
        label=label, split=split, num_shards=num_shards, max_interactions=max_interactions
    )
    tk.register_output(f"seamless/{label}_{split}/shards", index.out_dir)
    from .hashing.legacy_pins import pinned_or_default

    # legacy pin: the finished improvised/dev downloads list interactions with empty audio (``list_empty_audio``)
    dls = [
        pinned_or_default(
            SeamlessAudioDownloadJob,
            "list_empty_audio",
            True,
            venv_python_path=venv_python_path,
            shards_dir=index.out_dir,
            shard_index=k,
        )
        for k in range(num_shards)
    ]

    # legacy pin: the improvised/dev merge keeps its symlinks; a new split's merge is manifest-only (the default)
    merged = pinned_or_default(MergeSeamlessAudio, "layout", "symlinks", in_dirs=[d.out_dir for d in dls])
    tk.register_output(f"seamless/{label}_{split}/audio", merged.out_dir)
    return merged.out_dir


def seamless_codes_data_dir(
    *,
    venv_python_path,
    label: str = "improvised",
    split: str = "dev",
    num_shards: int = 4,
    max_interactions: int | None = None,
    per_axis_cap: int = 2000,
    both_directions: bool = True,
    vad_backend: str = "silero",
    hf_repo: str = "kyutai/moshiko-pytorch-bf16",
    silence_tail_s: float = 0.0,
) -> tk.Path:
    """Build index -> sharded download -> merge -> encode and return the per-axis codes ``data_dir``
    (consumed by ``rl.data.segments.CodesSegmentSource`` via ``RLFinetune(segment_source="codes")``)."""
    silence_tail_s = normalize_silence_tail_s(silence_tail_s)
    audio_dir = seamless_audio_dir(
        venv_python_path=venv_python_path,
        label=label,
        split=split,
        num_shards=num_shards,
        max_interactions=max_interactions,
    )
    encode = SeamlessSegmentEncodeJob(
        venv_python_path=venv_python_path,
        audio_dir=audio_dir,
        hf_repo=hf_repo,
        per_axis_cap=per_axis_cap,
        both_directions=both_directions,
        vad_backend=vad_backend,
        silence_tail_s=silence_tail_s,
    )
    # a stored-tail corpus is a different output: its own alias (the legacy alias stays as it was)
    tk.register_output(
        f"seamless/{label}_{split}/codes" + (f"_one_stream_tail_{silence_tail_s!r}s" if silence_tail_s else ""),
        encode.out_dir,
    )
    return encode.out_dir

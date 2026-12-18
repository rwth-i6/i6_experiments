"""
The wav2vec-U feature pipeline as sisyphus jobs, from LibriSpeech FLAC to the
PCA-512 HDF shards the clustering reads.

    get_bliss_corpus_dict(audio_format="flac")     (existing: download + bliss)
      └─ RVadSegmentsJob             speech intervals per utterance       (CPU)
           └─ Wav2Vec2FeaturesJob    cut -> wav2vec2 layer -> PCA -> HDF  (GPU)
    DownloadJob x2                   facebook/wav2vec2-large-lv60 @ pinned revision
    CloneGitRepositoryJob            rVADfast @ pinned commit
    Wav2Vec2MomentsJob -> EstimatePCAJob     the pipeline's own PCA

This replaces a colleague's fairseq run (``Wav2VecUDeleteSilencesInAudioJob`` +
``Wav2VecUFeaturizeAudioJob``) that the features used so far came from; see
:mod:`..lib.guided_kmeans.featurization` for what was verified to match and how
closely. Two things are done differently on purpose:

- **The VAD outputs intervals, not audio.** fairseq writes the silence-removed
  audio back to disk (~60 GB of FLAC for LS-960) and featurizes that. The cut is
  a concatenation of original 16-bit samples, so cutting in memory from the
  intervals gives the identical waveform without the copy.
- **Features are written straight into random shards.** The clustering's chunk
  tasks cache every file they are given, so a training batch has to be a few
  whole files, and a batch should be a random sample of the corpus - which a
  shard written in corpus (speaker) order is not. Sharding here costs nothing
  extra; re-sharding 293 GB afterwards would.

**Audio has to be the original FLAC**, not the OggZip/ogg corpora the decoding
side uses: ogg is lossy, and the features would drift from the ones trained on.
"""

from __future__ import annotations

__all__ = [
    "RVadSegmentsJob",
    "Wav2Vec2FeaturesJob",
    "Wav2Vec2MomentsJob",
    "EstimatePCAJob",
    "HdfSegmentSampleJob",
    "W2V2_LARGE_LV60K",
    "RVAD_URL",
    "RVAD_COMMIT",
    "LS960_CV_SEGMENTS",
    "download_wav2vec2",
    "rvad_repository",
    "librispeech_flac_corpus",
    "vad_intervals",
    "w2vu_features",
    "w2vu_pca",
]

import gzip
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import sisyphus.global_settings as gs
from sisyphus import Job, Task, tk

from i6_core.tools.download import DownloadJob
from i6_core.tools.git import CloneGitRepositoryJob

# ------------------------------------------------------------------ pinned inputs


@dataclass(frozen=True)
class HuggingFaceModelFiles:
    """
    A HuggingFace model repository pinned to a commit, files checked by sha256.

    Downloaded through i6_core's :class:`DownloadJob` from the ``resolve/<revision>``
    URL rather than with ``huggingface_hub``: the download is a mini-task, mini-tasks
    run in the manager's own venv, and that venv has no ``huggingface_hub``. A
    ``DownloadJob`` with a checksum also hashes by the checksum, not the URL, so
    a mirror would be the same job.
    """

    repo_id: str
    revision: str
    sha256: Tuple[Tuple[str, str], ...]

    def url(self, filename: str) -> str:
        return f"https://huggingface.co/{self.repo_id}/resolve/{self.revision}/{filename}"


#: wav2vec 2.0 Large, pretrained on LibriLight 60k h, not fine-tuned: the
#: HuggingFace conversion of fairseq's ``wav2vec_vox_new.pt``, which the
#: features used so far were extracted with. Equality was checked on the
#: features themselves (~2e-6 relative at hidden state 15), not assumed from
#: the model card.
W2V2_LARGE_LV60K = HuggingFaceModelFiles(
    repo_id="facebook/wav2vec2-large-lv60",
    revision="0cde644b64dac88d8416bec1c92a4099b850ba0b",
    sha256=(
        ("pytorch_model.bin", "1d095321ee151b9cbeeb2f325d104bf1813b795c9bbbee58efcde34f701d0386"),
        ("config.json", "89e251162bc1f1dc66cb1d68f5ce3782b3d4bf2e10709bd867122bca47102b9b"),
    ),
)

#: rVADfast before it became a pip package: fairseq's ``vads.py`` expects
#: ``speechproc.py`` at the checkout root, which later layouts moved.
RVAD_URL = "https://github.com/zhenghuatan/rVADfast.git"
RVAD_COMMIT = "0ed4c1246ad5fdb1cead801153f455b9cf6d569b"

#: The 2,786 train-other-960 utterances every cv number so far is measured on
#: (a 1% CV list from a colleague's setup, minus 26 utterances it lacked
#: features for). They lie inside LibriSpeech's training data, so a run over
#: train-other-960 has to exclude them by name to keep cv held out. Frozen
#: here because the list cannot be regenerated: it came from a random split in
#: another setup.
LS960_CV_SEGMENTS = tk.Path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ls960_cv_segments.txt"),
    hash_overwrite="guided_kmeans/data/ls960_cv_segments.txt",
)

# ------------------------------------------------------------------ shared helpers


def _without_rqmt(parsed_args: Dict[str, Any]) -> Dict[str, Any]:
    """Requirements are scheduling, not identity: none of these jobs hashes them."""
    args = dict(parsed_args)
    args.pop("rqmt", None)
    return args


def _work_file(job: Job, name: str) -> str:
    """
    Absolute path of a scratch file in the job's own ``work/`` directory.

    Not ``Job.work_path()``: that is relative to the setup root, while a task
    runs with its working directory set to the job's ``work/``.
    """
    return os.path.join(job._sis_path(gs.JOB_WORK_DIR, abspath=True), name)


def _read_segment_list(path: Optional[tk.Path]) -> Optional[List[str]]:
    if path is None:
        return None
    from i6_core.util import uopen

    with uopen(path.get_path(), "rt") as fp:
        return [line.strip() for line in fp if line.strip() and not line.startswith("#")]


def corpus_audio_entries(
    corpus_path: str,
    segments: Optional[Sequence[str]] = None,
    exclude_segments: Optional[Sequence[str]] = None,
) -> List[Tuple[str, str]]:
    """
    ``[(segment tag, audio path)]`` in corpus order, filtered.

    Only corpora whose segments are whole recordings are accepted (one segment,
    starting at 0 and ending at ``inf`` or later) - LibriSpeech's. That is what
    fairseq's pipeline assumes too: rVAD runs over the whole file, and a VAD
    over a cut-out segment would see different context at its edges.
    """
    from i6_core.lib.corpus import Corpus

    corpus = Corpus()
    corpus.load(corpus_path)
    wanted = set(segments) if segments is not None else None
    excluded = set(exclude_segments) if exclude_segments is not None else set()
    entries: List[Tuple[str, str]] = []
    found = set()
    for recording in corpus.all_recordings():
        for segment in recording.segments:
            tag = segment.fullname()
            found.add(tag)
            if (wanted is not None and tag not in wanted) or tag in excluded:
                continue
            if len(recording.segments) != 1 or segment.start != 0:
                raise ValueError(
                    f"{tag}: only corpora whose segments are whole recordings are supported "
                    f"(this recording has {len(recording.segments)} segment(s), this one starting "
                    f"at {segment.start})"
                )
            entries.append((tag, recording.audio))
    if wanted is not None and not wanted <= found:
        missing = sorted(wanted - found)
        raise ValueError(f"{len(missing)} listed segment(s) are not in {corpus_path}, e.g. {missing[:3]}")
    if not entries:
        raise ValueError(f"no segment of {corpus_path} survives the segment filters")
    return entries


def _write_entries(path: str, entries: Sequence[Tuple[str, str]]) -> None:
    with open(path, "wt") as fp:
        for tag, audio in entries:
            fp.write(f"{tag}\t{audio}\n")


def _read_entries(path: str) -> List[Tuple[str, str]]:
    with open(path, "rt") as fp:
        return [tuple(line.rstrip("\n").split("\t", 1)) for line in fp if line.strip()]


def _write_lines(path: str, lines: Sequence[str]) -> None:
    with open(path, "wt") as fp:
        fp.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------------- VAD


class RVadSegmentsJob(Job):
    """
    rVAD speech intervals for every segment of a corpus, as fairseq's
    wav2vec-U ``prepare_audio.sh`` computes them (``vads.py``).

    ``out_intervals`` holds one ``tag<TAB>start:end start:end ...`` line per
    segment, in corpus order, sample offsets at 16 kHz - fairseq's ``.vads``
    lines keyed by tag. An empty interval list means rVAD found no speech, and
    the featurization then keeps the whole utterance, as fairseq does.

    rVAD is single-threaded numpy at ~2 s per utterance (~160 CPU-h for
    LS-960), so the corpus is striped over ``num_tasks`` one-CPU tasks.

    :param bliss_corpus: whole-recording corpus with 16 kHz audio (the FLAC one)
    :param rvad_root: rVADfast checkout, :func:`rvad_repository`
    :param segments: optional whitelist of segment tags
    :param num_tasks: parallel tasks; hashed, so a re-split re-runs
    :param rqmt: per-task requirements, not hashed
    """

    def __init__(
        self,
        bliss_corpus: tk.Path,
        rvad_root: tk.Path,
        segments: Optional[tk.Path] = None,
        num_tasks: int = 1,
        rqmt: Optional[Dict[str, Any]] = None,
    ):
        self.bliss_corpus = bliss_corpus
        self.rvad_root = rvad_root
        self.segments = segments
        self.num_tasks = num_tasks

        self.out_intervals = self.output_path("vad_intervals.txt.gz")
        self.out_statistics = self.output_path("statistics.json")

        self.rqmt = {"cpu": 1, "mem": 4, "time": 4}
        if rqmt:
            self.rqmt.update(rqmt)

    @classmethod
    def hash(cls, parsed_args):
        return super().hash(_without_rqmt(parsed_args))

    def tasks(self):
        yield Task("prepare", mini_task=True)
        yield Task("run", resume="run", rqmt=self.rqmt, args=range(1, self.num_tasks + 1))
        yield Task("merge", mini_task=True)

    def _list(self) -> str:
        return _work_file(self, "audio_list.tsv")

    def _part(self, task_id: int) -> str:
        return _work_file(self, f"vads.{task_id:04d}.txt.gz")

    def prepare(self):
        entries = corpus_audio_entries(self.bliss_corpus.get_path(), _read_segment_list(self.segments))
        _write_entries(self._list(), entries)
        print(f"{len(entries)} segments over {self.num_tasks} task(s)", flush=True)

    def run(self, task_id: int):
        import soundfile as sf

        from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.featurization import (
            decisions_to_intervals,
            format_intervals,
            load_speechproc,
            rvad_frame_decisions,
        )

        speechproc = load_speechproc(self.rvad_root.get_path())
        mine = _read_entries(self._list())[task_id - 1 :: self.num_tasks]
        stats = {"segments": 0, "samples_in": 0, "samples_kept": 0, "no_speech": 0, "intervals": 0}
        start = time.time()
        part = self._part(task_id)
        with gzip.open(part + ".partial", "wt") as fp:
            for i, (tag, audio) in enumerate(mine):
                data, fs = sf.read(audio)
                intervals = decisions_to_intervals(rvad_frame_decisions(speechproc, data, fs), len(data))
                fp.write(f"{tag}\t{format_intervals(intervals)}\n")
                stats["segments"] += 1
                stats["samples_in"] += len(data)
                stats["samples_kept"] += sum(e - s for s, e in intervals) if intervals else len(data)
                stats["no_speech"] += not intervals
                stats["intervals"] += len(intervals)
                if i % 200 == 0:
                    print(f"[{time.time() - start:7.0f}s] {i}/{len(mine)} {tag}", flush=True)
        os.replace(part + ".partial", part)
        with open(part + ".json", "wt") as fp:
            json.dump(stats, fp)

    def merge(self):
        from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.featurization import (
            read_intervals_file,
        )

        lines: Dict[str, str] = {}
        totals: Dict[str, int] = {}
        for task_id in range(1, self.num_tasks + 1):
            with gzip.open(self._part(task_id), "rt") as fp:
                for line in fp:
                    tag, _, vads = line.rstrip("\n").partition("\t")
                    lines[tag] = vads
            with open(self._part(task_id) + ".json") as fp:
                for k, v in json.load(fp).items():
                    totals[k] = totals.get(k, 0) + v
        order = [tag for tag, _ in _read_entries(self._list())]
        if set(order) != set(lines):
            raise RuntimeError(f"tasks produced {len(lines)} lines for {len(order)} segments")
        with gzip.open(self.out_intervals.get_path(), "wt") as fp:
            for tag in order:
                fp.write(f"{tag}\t{lines[tag]}\n")
        read_intervals_file(self.out_intervals.get_path())  # round-trip check
        totals["kept_fraction"] = totals["samples_kept"] / max(totals["samples_in"], 1)
        totals["hours_in"] = totals["samples_in"] / 16000 / 3600
        totals["hours_kept"] = totals["samples_kept"] / 16000 / 3600
        with open(self.out_statistics.get_path(), "wt") as fp:
            json.dump(totals, fp, indent=2)
        print(json.dumps(totals, indent=2), flush=True)


# --------------------------------------------------------------------- wav2vec2

#: Default requirements of the GPU tasks (not hashed; override per job).
GPU_RQMT = {"gpu": 1, "cpu": 2, "mem": 12, "sbatch_args": ["-p", "gpu_11gb,gpu_32gb"]}



class _Wav2Vec2CorpusJob(Job):
    """
    What the feature and the moments job share: which segments, read from
    where, cut by which intervals, through which model.

    :param bliss_corpus: whole-recording corpus with 16 kHz audio (the FLAC one)
    :param vad_intervals: :class:`RVadSegmentsJob` ``out_intervals`` covering
        every selected segment
    :param model_weights: ``pytorch_model.bin`` of a HuggingFace wav2vec 2.0
    :param model_config: its ``config.json``
    :param hidden_state_index: ``hidden_states[k]`` to extract; fairseq's
        ``--layer 14`` (the wav2vec-U default) is 15
    :param normalize_waveform: fairseq's ``task.normalize`` - true for the
        LV-60 large models, false for base; must match the model
    :param segments: optional whitelist of segment tags
    :param exclude_segments: optional blacklist, applied after the whitelist
    """

    def __init__(
        self,
        bliss_corpus: tk.Path,
        vad_intervals: tk.Path,
        model_weights: tk.Path,
        model_config: tk.Path,
        hidden_state_index: int = 15,
        normalize_waveform: bool = True,
        segments: Optional[tk.Path] = None,
        exclude_segments: Optional[tk.Path] = None,
    ):
        self.bliss_corpus = bliss_corpus
        self.vad_intervals = vad_intervals
        self.model_weights = model_weights
        self.model_config = model_config
        self.hidden_state_index = hidden_state_index
        self.normalize_waveform = normalize_waveform
        self.segments = segments
        self.exclude_segments = exclude_segments

    def _list(self) -> str:
        return _work_file(self, "audio_list.tsv")

    def _entries(self) -> List[Tuple[str, str]]:
        return corpus_audio_entries(
            self.bliss_corpus.get_path(),
            _read_segment_list(self.segments),
            _read_segment_list(self.exclude_segments),
        )

    def _extractor(self, model_dir: str):
        from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.featurization import (
            Wav2Vec2LayerExtractor,
        )

        # from_pretrained wants the two files side by side under fixed names;
        # it also renames the checkpoint's weight-norm keys for the installed
        # torch, which loading the state dict by hand would get wrong. Offline:
        # everything is local, and compute nodes need not reach the Hub.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.symlink(self.model_config.get_path(), os.path.join(model_dir, "config.json"))
        os.symlink(self.model_weights.get_path(), os.path.join(model_dir, "pytorch_model.bin"))
        return Wav2Vec2LayerExtractor(model_dir, self.hidden_state_index, normalize=self.normalize_waveform)

    def _cut_audio(self, entries: Sequence[Tuple[str, str]]):
        """``(tag, samples_in, cut waveform)`` per entry, read ahead on a thread."""
        import soundfile as sf

        from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.featurization import (
            prefetch,
            read_intervals_file,
            remove_silence,
        )

        intervals = read_intervals_file(self.vad_intervals.get_path(), wanted={t for t, _ in entries})
        missing = [t for t, _ in entries if t not in intervals]
        if missing:
            raise ValueError(f"{len(missing)} segment(s) have no VAD intervals, e.g. {missing[:3]}")

        def gen():
            for tag, audio in entries:
                data, fs = sf.read(audio)
                if fs != 16000:
                    raise ValueError(f"{tag}: {fs} Hz, expected 16 kHz")
                yield tag, len(data), remove_silence(data, intervals[tag])

        return prefetch(gen(), size=16)

    @staticmethod
    def _provenance() -> Dict[str, Any]:
        import torch
        import transformers

        return {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }


class Wav2Vec2FeaturesJob(_Wav2Vec2CorpusJob):
    """
    VAD-cut audio -> wav2vec 2.0 hidden state -> optional PCA -> RETURNN HDF
    shards.

    The selected segments are split into ``num_shards`` random shards of equal
    size (:func:`..lib.guided_kmeans.featurization.assign_shards`), one GPU task
    each; shard ``i`` is ``out_shards[i]`` with its tag list in
    ``out_shard_segments[i]``. Tags are the corpus' segment names
    (``train-other-960/<rec>/<seg>``).

    :param pca: directory holding ``{pca_dim}_pca_A.npy`` / ``{pca_dim}_pca_b.npy``
        in fairseq's convention (``x @ A + b``) - a colleague's existing PCA or
        :class:`EstimatePCAJob` ``out_pca``. None writes the raw hidden states.
    :param num_shards: shards (= GPU tasks); hashed, since it changes the files
    :param shard_seed: seed of the random shard assignment
    :param rqmt: per-shard requirements, not hashed

    See :class:`_Wav2Vec2CorpusJob` for the remaining parameters.
    """

    def __init__(
        self,
        bliss_corpus: tk.Path,
        vad_intervals: tk.Path,
        model_weights: tk.Path,
        model_config: tk.Path,
        hidden_state_index: int = 15,
        normalize_waveform: bool = True,
        segments: Optional[tk.Path] = None,
        exclude_segments: Optional[tk.Path] = None,
        pca: Optional[tk.Path] = None,
        pca_dim: int = 512,
        num_shards: int = 1,
        shard_seed: int = 20261208,
        rqmt: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            bliss_corpus, vad_intervals, model_weights, model_config, hidden_state_index,
            normalize_waveform, segments, exclude_segments,
        )
        self.pca = pca
        self.pca_dim = pca_dim
        self.num_shards = num_shards
        self.shard_seed = shard_seed

        self.out_shards = {i: self.output_path(f"features.{i:03d}.hdf") for i in range(num_shards)}
        self.out_shard_segments = {i: self.output_path(f"segments.{i:03d}.txt") for i in range(num_shards)}
        self.out_shard_statistics = {i: self.output_path(f"statistics.{i:03d}.json") for i in range(num_shards)}
        self.out_segments = self.output_path("segments.txt")

        # Any 11 GB card or a V100: the model needs ~2 GB in float32, so the
        # card that frees first is the right one, and naming both partitions
        # also skips settings.py's ladder, which pins gpu_11gb to GTX 1080s.
        # A 2,300-utterance shard takes ~5 min on a GTX 1080.
        self.rqmt = dict(GPU_RQMT, time=2)
        if rqmt:
            self.rqmt.update(rqmt)

    @classmethod
    def hash(cls, parsed_args):
        return super().hash(_without_rqmt(parsed_args))

    @property
    def out_hdf_files(self) -> List[tk.Path]:
        return [self.out_shards[i] for i in range(self.num_shards)]

    def tasks(self):
        yield Task("prepare", mini_task=True)
        yield Task("run", resume="run", rqmt=self.rqmt, args=range(self.num_shards))

    def prepare(self):
        from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.featurization import assign_shards

        entries = self._entries()
        _write_entries(self._list(), entries)
        shards = assign_shards([t for t, _ in entries], self.num_shards, self.shard_seed)
        for i, shard in enumerate(shards):
            _write_lines(self.out_shard_segments[i].get_path(), shard)
        _write_lines(self.out_segments.get_path(), sorted(t for t, _ in entries))
        print(f"{len(entries)} segments in {self.num_shards} shard(s) of {len(shards[0])}-{len(shards[-1])}")

    def run(self, shard: int):
        import tempfile

        import numpy as np
        import torch

        from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.featurization import (
            FeatureHDFWriter,
            load_pca,
        )

        audio = dict(_read_entries(self._list()))
        tags = _read_segment_list(self.out_shard_segments[shard])
        entries = [(t, audio[t]) for t in tags]

        with tempfile.TemporaryDirectory() as model_dir:
            extractor = self._extractor(model_dir)
            if self.pca is not None:
                A, b = load_pca(self.pca.get_path(), self.pca_dim)
                if A.shape[0] != extractor.dim:
                    raise ValueError(f"PCA expects {A.shape[0]}-dim input, the model gives {extractor.dim}")
                A = torch.from_numpy(A).double().to(extractor.device)
                b = torch.from_numpy(b).double().to(extractor.device)
                dim = self.pca_dim
            else:
                dim = extractor.dim

            stats = {"segments": 0, "frames": 0, "samples_in": 0, "samples_cut": 0}
            start = time.time()
            writer = FeatureHDFWriter(self.out_shards[shard].get_path(), dim)
            for i, (tag, samples_in, cut) in enumerate(self._cut_audio(entries)):
                feats = extractor(cut)
                if self.pca is not None:
                    # Projected in float64: fairseq's apply_pca.py projects in
                    # float32, but the difference is below the 1e-6 the
                    # extraction itself varies by, and float64 makes it moot.
                    feats = feats.double() @ A + b
                writer.append(tag, feats.float().cpu().numpy())
                stats["segments"] += 1
                stats["frames"] += feats.shape[0]
                stats["samples_in"] += samples_in
                stats["samples_cut"] += len(cut)
                if i % 250 == 0:
                    print(f"[{time.time() - start:6.0f}s] {i}/{len(entries)} {tag}", flush=True)
            writer.close()

        stats["seconds"] = time.time() - start
        stats["realtime_factor"] = stats["samples_cut"] / 16000 / max(stats["seconds"], 1e-9)
        stats.update(self._provenance())
        with open(self.out_shard_statistics[shard].get_path(), "wt") as fp:
            json.dump(stats, fp, indent=2)
        print(json.dumps(stats), flush=True)


class Wav2Vec2MomentsJob(_Wav2Vec2CorpusJob):
    """
    Count, mean and covariance of the raw hidden states over a corpus - the
    input :class:`EstimatePCAJob` needs, without writing the features.

    Storing 1024-dim LS-960 features to fit a PCA on them would take 586 GB;
    streaming them through costs one more GPU pass (~6-9 GPU-h) and 8 MB.
    Each task accumulates its stripe of the corpus as centred moments
    (:class:`..lib.guided_kmeans.featurization.Moments`), on the GPU in float64,
    and ``merge`` combines them exactly.

    :param num_tasks: parallel GPU tasks; hashed
    :param rqmt: per-task requirements, not hashed

    See :class:`_Wav2Vec2CorpusJob` for the remaining parameters.
    """

    #: frames gathered on the GPU before one float64 scatter update
    FLUSH_FRAMES = 100_000

    def __init__(
        self,
        bliss_corpus: tk.Path,
        vad_intervals: tk.Path,
        model_weights: tk.Path,
        model_config: tk.Path,
        hidden_state_index: int = 15,
        normalize_waveform: bool = True,
        segments: Optional[tk.Path] = None,
        exclude_segments: Optional[tk.Path] = None,
        num_tasks: int = 1,
        rqmt: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            bliss_corpus, vad_intervals, model_weights, model_config, hidden_state_index,
            normalize_waveform, segments, exclude_segments,
        )
        self.num_tasks = num_tasks
        self.out_moments = self.output_path("moments.npz")
        self.out_statistics = self.output_path("statistics.json")
        self.rqmt = dict(GPU_RQMT, time=4)
        if rqmt:
            self.rqmt.update(rqmt)

    @classmethod
    def hash(cls, parsed_args):
        return super().hash(_without_rqmt(parsed_args))

    def tasks(self):
        yield Task("prepare", mini_task=True)
        yield Task("run", resume="run", rqmt=self.rqmt, args=range(1, self.num_tasks + 1))
        yield Task("merge", mini_task=True)

    def _part(self, task_id: int) -> str:
        return _work_file(self, f"moments.{task_id:04d}.npz")

    def prepare(self):
        entries = self._entries()
        _write_entries(self._list(), entries)
        print(f"{len(entries)} segments over {self.num_tasks} task(s)", flush=True)

    def run(self, task_id: int):
        import tempfile

        import torch

        from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.featurization import Moments

        mine = _read_entries(self._list())[task_id - 1 :: self.num_tasks]
        start = time.time()
        with tempfile.TemporaryDirectory() as model_dir:
            extractor = self._extractor(model_dir)
            moments = Moments(extractor.dim)
            buffer, buffered = [], 0

            def flush():
                nonlocal buffer, buffered
                if not buffered:
                    return
                x = torch.cat(buffer).double()
                mean = x.mean(dim=0)
                centred = x - mean
                moments.merge_block(x.shape[0], mean.cpu().numpy(), (centred.T @ centred).cpu().numpy())
                buffer, buffered = [], 0

            for i, (tag, _, cut) in enumerate(self._cut_audio(mine)):
                feats = extractor(cut)
                buffer.append(feats)
                buffered += feats.shape[0]
                if buffered >= self.FLUSH_FRAMES:
                    flush()
                if i % 250 == 0:
                    print(f"[{time.time() - start:6.0f}s] {i}/{len(mine)} {tag}", flush=True)
            flush()
        part = self._part(task_id)
        moments.save(part + ".partial")
        os.replace(part + ".partial", part)
        with open(part + ".json", "wt") as fp:
            json.dump({"segments": len(mine), "frames": moments.n, "seconds": time.time() - start,
                       **self._provenance()}, fp)

    def merge(self):
        from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.featurization import Moments

        total = None
        frames, segments = 0, 0
        for task_id in range(1, self.num_tasks + 1):
            part = Moments.load(self._part(task_id))
            if total is None:
                total = part
            else:
                total.merge(part)
            with open(self._part(task_id) + ".json") as fp:
                info = json.load(fp)
            frames += info["frames"]
            segments += info["segments"]
        total.save(self.out_moments.get_path())
        with open(self.out_statistics.get_path(), "wt") as fp:
            json.dump({"segments": segments, "frames": frames, "dim": total.dim}, fp, indent=2)


class EstimatePCAJob(Job):
    """
    PCA from :class:`Wav2Vec2MomentsJob` statistics, saved where and how
    fairseq's ``pca.py`` saves it, so :class:`Wav2Vec2FeaturesJob` takes either.

    See :func:`..lib.guided_kmeans.featurization.pca_from_moments` for how it
    differs from faiss' ``PCAMatrix`` (full data instead of a 1M-frame sample;
    deterministic eigenvector signs).
    """

    def __init__(self, moments: tk.Path, dim: int = 512):
        self.moments = moments
        self.dim = dim
        self.out_pca = self.output_path("pca", directory=True)
        self.out_eigenvalues = self.output_path("eigenvalues.npy")
        self.out_report = self.output_path("report.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import numpy as np

        from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.featurization import (
            Moments,
            pca_from_moments,
            save_pca,
        )

        moments = Moments.load(self.moments.get_path())
        A, b, eigenvalues = pca_from_moments(moments, self.dim)
        save_pca(self.out_pca.get_path(), A, b)
        np.save(self.out_eigenvalues.get_path(), eigenvalues)
        kept = float(eigenvalues[: self.dim].sum() / eigenvalues.sum())
        report = {"frames": moments.n, "dim_in": moments.dim, "dim_out": self.dim,
                  "variance_kept": kept, "smallest_kept_eigenvalue": float(eigenvalues[self.dim - 1])}
        with open(self.out_report.get_path(), "wt") as fp:
            json.dump(report, fp, indent=2)
        print(json.dumps(report), flush=True)


class HdfSegmentSampleJob(Job):
    """
    A seeded sample of the sequence tags stored in some feature HDF files, as a segment
    list for ``HDFFeatureSource(segments=...)``, which refuses a listed segment that its
    files do not hold - so a sample of a shard has to come from the shard's own tags,
    not from the corpus list.

    The tags are sorted before sampling and the sample is written sorted, so the list
    depends on the files' contents and ``fraction`` / ``seed`` only.
    """

    def __init__(self, hdf_files: Sequence[tk.Path], fraction: float = 1.0, seed: int = 0):
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")
        self.hdf_files = list(hdf_files)
        self.fraction = fraction
        self.seed = seed
        self.out_segments = self.output_path("segments.txt")
        self.out_num_segments = self.output_var("num_segments")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import random

        import h5py

        tags = []
        for path in self.hdf_files:
            with h5py.File(path.get_path(), "r") as hdf:
                tags += [t.decode("utf-8") if isinstance(t, bytes) else str(t)
                         for t in hdf["seqTags"][:]]
        tags = sorted(set(tags))
        count = max(1, round(self.fraction * len(tags)))
        sample = sorted(random.Random(self.seed).sample(tags, count))
        _write_lines(self.out_segments.get_path(), sample)
        self.out_num_segments.set(len(sample))
        print(f"{len(sample)} of {len(tags)} tags", flush=True)


# ----------------------------------------------------------------------- builders


def download_wav2vec2(model: HuggingFaceModelFiles = W2V2_LARGE_LV60K) -> Tuple[tk.Path, tk.Path]:
    """``(pytorch_model.bin, config.json)`` of a pinned HuggingFace model."""
    sha = dict(model.sha256)
    out = []
    for filename in ("pytorch_model.bin", "config.json"):
        job = DownloadJob(model.url(filename), target_filename=filename, checksum=sha[filename])
        job.add_alias(f"datasets/wav2vec2/{model.repo_id.replace('/', '_')}/{filename}")
        out.append(job.out_file)
    return out[0], out[1]


def rvad_repository() -> tk.Path:
    job = CloneGitRepositoryJob(RVAD_URL, commit=RVAD_COMMIT, checkout_folder_name="rVADfast")
    job.add_alias("datasets/rVADfast")
    return job.out_repository


def librispeech_flac_corpus(corpus_key: str) -> tk.Path:
    """The bliss corpus over the original FLAC files (no re-encoding)."""
    from i6_experiments.common.datasets.librispeech.corpus import get_bliss_corpus_dict

    return get_bliss_corpus_dict(audio_format="flac")[corpus_key]


#: VAD tasks per corpus: ~2 s per utterance single-threaded, so ~0.8 h per
#: task for LS-960 and ~25 min for a dev/test set.
VAD_TASKS = {"train-other-960": 200}
VAD_TASKS_DEFAULT = 4


def vad_intervals(corpus_key: str) -> RVadSegmentsJob:
    """rVAD over a whole LibriSpeech corpus; one job per corpus, whatever is featurized from it."""
    job = RVadSegmentsJob(
        librispeech_flac_corpus(corpus_key),
        rvad_repository(),
        num_tasks=VAD_TASKS.get(corpus_key, VAD_TASKS_DEFAULT),
    )
    job.add_alias(f"datasets/w2vu/vad/{corpus_key}")
    return job


def w2vu_features(
    corpus_key: str,
    pca: Optional[tk.Path],
    *,
    segments: Optional[tk.Path] = None,
    exclude_segments: Optional[tk.Path] = None,
    num_shards: int = 1,
    alias: Optional[str] = None,
) -> Wav2Vec2FeaturesJob:
    """wav2vec-U features (wav2vec2 large LV-60k, hidden state 15, rVAD) of a LibriSpeech corpus."""
    weights, config = download_wav2vec2()
    job = Wav2Vec2FeaturesJob(
        librispeech_flac_corpus(corpus_key),
        vad_intervals(corpus_key).out_intervals,
        weights,
        config,
        hidden_state_index=15,
        normalize_waveform=True,
        segments=segments,
        exclude_segments=exclude_segments,
        pca=pca,
        num_shards=num_shards,
    )
    if alias:
        job.add_alias(alias)
    return job


def w2vu_pca(
    corpus_key: str = "train-other-960",
    *,
    exclude_segments: Optional[tk.Path] = LS960_CV_SEGMENTS,
    num_tasks: int = 40,
    dim: int = 512,
    alias: Optional[str] = None,
) -> EstimatePCAJob:
    """The pipeline's own PCA, fitted on the training audio (cv excluded by default)."""
    weights, config = download_wav2vec2()
    moments = Wav2Vec2MomentsJob(
        librispeech_flac_corpus(corpus_key),
        vad_intervals(corpus_key).out_intervals,
        weights,
        config,
        hidden_state_index=15,
        normalize_waveform=True,
        exclude_segments=exclude_segments,
        num_tasks=num_tasks,
    )
    job = EstimatePCAJob(moments.out_moments, dim=dim)
    if alias:
        moments.add_alias(f"{alias}/moments")
        job.add_alias(f"{alias}/estimate")
    return job

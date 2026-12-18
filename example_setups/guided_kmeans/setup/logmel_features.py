"""
Log-mel features of the same rVAD-cut LibriSpeech audio the wav2vec-U features are made
from, as a chain of jobs (2026-12-16):

    librispeech_flac_corpus + vad_intervals            (w2vu_features: FLAC, rVAD)
      └─ VadCutAudioZipJob     cut audio, lossless FLAC, in RETURNN's OggZip layout   (glue)
           └─ ReturnnDumpHDFJob  OggZipDataset -> ExtractAudioFeatures (dB mel) -> HDF   (i6_core)
                └─ ContextStackHDFJob  context arm only: stack +-k frames, subsample (glue)

Why one glue job before the standard dump: no i6_core job cuts an utterance by a list of
speech intervals. RETURNN's ``bliss-to-ogg-zip.py`` (behind ``BlissToOggZipJob``) only copies
files that already end in ``.ogg``; any other input it re-encodes with ffmpeg to Vorbis,
which is lossy, and the w2v features come from lossless audio. ``OggZipDataset`` reads
any format soundfile reads, so the glue job writes the zip itself with FLAC members.

**The log is RETURNN's ``db_mel_filterbank``, not ``log_mel_filterbank``.** Both take the same
librosa mel power spectrum of the peak-normalized waveform; ``log_mel_filterbank`` floors it at
1e-3 before the log, which on this audio clips 61% of all values (most of the upper bands),
``db_mel_filterbank`` at 1e-10 (0.03%). Measured on 800 ls-100h utterances (supervised Gaussian
per phoneme, tied full covariance, held-out speakers): frame accuracy 29.6 -> 36.4% (base),
34.3 -> 40.6% (context9). The dB scale (20 log10) is a linear rescaling of ln and changes nothing
for a full-covariance model.

Arms (all 20 ms, so the alignments and decoders of the w2v setup apply):

* ``base``: 80 mel filters, 25 ms / 10 ms, two frames joined (RETURNN ``join_frames=2``)
  -> 160 dims. Purely standard jobs after the cut.
* ``context9``: the 10 ms frames stacked +-4 around every second frame -> 720 dims,
  centred on the odd 10 ms frames (40 samples from the w2v frame centre; the even ones
  would be 200 samples, more than half a 10 ms frame, off).
* ``mfcc13_context9``: RETURNN's 13 MFCCs (librosa: 128 mel bands, dB with ``top_db`` 80, DCT),
  stacked as ``context9`` -> 117 dims. Under a full covariance the DCT is a linear map and only
  the truncation to 13 coefficients matters: 39.0% frame accuracy against 40.6% for ``context9``
  in the measurement above, at a sixth of the dimensions. Defined, not used by a config yet.

Frame counts: RETURNN's log-mel is ``center=True`` (1 + N // 160 frames at 10 ms), so both
arms have ceil((1 + N // 160) / 2) frames, 1-2 more than wav2vec2's
floor((N - 400) / 320) + 1. Anything aligned at the w2v frame rate (``GMM_ALIGNMENT_CV``)
needs those trailing frames dropped.
"""

from __future__ import annotations

__all__ = [
    "VadCutAudioZipJob",
    "ContextStackHDFJob",
    "stack_context",
    "LOGMEL_ARMS",
    "vad_cut_zip",
    "logmel_dump",
    "logmel_features",
]

import io
import json
import os
import time
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from sisyphus import Job, Task, tk
from sisyphus.delayed_ops import DelayedFormat

from i6_core.returnn.hdf import ReturnnDumpHDFJob

from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.w2vu_features import (
    _read_segment_list,
    _without_rqmt,
    _write_lines,
    corpus_audio_entries,
    librispeech_flac_corpus,
    vad_intervals,
)


def _corpus_free_tag(tag: str) -> str:
    """``train-clean-100/103-1240-0000/103-1240-0000`` -> ``103-1240-0000/103-1240-0000``."""
    return tag.split("/", 1)[1]


class VadCutAudioZipJob(Job):
    """
    The speech intervals of every selected segment, concatenated (fairseq's
    ``remove_silence.py``, as :class:`..w2vu_features.Wav2Vec2FeaturesJob` cuts in memory),
    written as 16-bit FLAC into a zip in RETURNN's OggZip layout: ``audio.txt`` (a list of
    ``{'text', 'speaker_name', 'file', 'seq_name', 'duration'}``) and ``audio/<file>``.
    ``seq_name`` is the corpus' segment tag.

    Intervals are matched by tag *without* its corpus name, so one rVAD run over
    train-other-960 serves train-clean-100 (the same files) too.

    :param bliss_corpus: whole-recording corpus over 16 kHz FLAC
    :param vad_intervals: :class:`..w2vu_features.RVadSegmentsJob` ``out_intervals``
    :param segments: optional whitelist of segment tags
    :param exclude_segments: optional blacklist, applied after the whitelist
    :param rqmt: not hashed
    """

    def __init__(
        self,
        bliss_corpus: tk.Path,
        vad_intervals: tk.Path,
        segments: Optional[tk.Path] = None,
        exclude_segments: Optional[tk.Path] = None,
        rqmt: Optional[Dict[str, Any]] = None,
    ):
        self.bliss_corpus = bliss_corpus
        self.vad_intervals = vad_intervals
        self.segments = segments
        self.exclude_segments = exclude_segments

        self.out_ogg_zip = self.output_path("audio.zip")
        self.out_segments = self.output_path("segments.txt")
        self.out_statistics = self.output_path("statistics.json")

        self.rqmt = {"cpu": 1, "mem": 4, "time": 6}
        if rqmt:
            self.rqmt.update(rqmt)

    @classmethod
    def hash(cls, parsed_args):
        return super().hash(_without_rqmt(parsed_args))

    def tasks(self):
        yield Task("run", resume="run", rqmt=self.rqmt)

    def run(self):
        import soundfile as sf

        from i6_core.lib.corpus import Corpus

        from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.featurization import (
            read_intervals_file,
            remove_silence,
        )

        entries = corpus_audio_entries(
            self.bliss_corpus.get_path(),
            _read_segment_list(self.segments),
            _read_segment_list(self.exclude_segments),
        )
        corpus = Corpus()
        corpus.load(self.bliss_corpus.get_path())
        info = {seg.fullname(): seg for seg in corpus.segments()}

        wanted = {_corpus_free_tag(t) for t, _ in entries}
        intervals = {_corpus_free_tag(t): v for t, v in read_intervals_file(self.vad_intervals.get_path()).items()
                     if _corpus_free_tag(t) in wanted}
        missing = sorted(wanted - set(intervals))
        if missing:
            raise ValueError(f"{len(missing)} segment(s) have no VAD intervals, e.g. {missing[:3]}")

        name = "audio"
        stats = {"segments": 0, "samples_in": 0, "samples_kept": 0, "no_speech": 0}
        meta = []
        start = time.time()
        tmp = self.out_ogg_zip.get_path() + ".partial"
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
            for i, (tag, audio) in enumerate(entries):
                data, fs = sf.read(audio, dtype="int16")
                if fs != 16000:
                    raise ValueError(f"{tag}: {fs} Hz, expected 16 kHz")
                vads = intervals[_corpus_free_tag(tag)]
                cut = remove_silence(data, vads)
                buf = io.BytesIO()
                sf.write(buf, cut, fs, format="FLAC", subtype="PCM_16")
                filename = tag.replace("/", "_") + ".flac"
                zf.writestr(f"{name}/{filename}", buf.getvalue())
                segment = info[tag]
                meta.append({"text": segment.orth or "", "speaker_name": segment.speaker_name,
                             "file": filename, "seq_name": tag, "duration": len(cut) / fs})
                stats["segments"] += 1
                stats["samples_in"] += len(data)
                stats["samples_kept"] += len(cut)
                stats["no_speech"] += not vads
                if i % 1000 == 0:
                    print(f"[{time.time() - start:6.0f}s] {i}/{len(entries)} {tag}", flush=True)
            zf.writestr(f"{name}.txt", "[\n" + "".join(f"{m!r},\n" for m in meta) + "]\n")
        os.replace(tmp, self.out_ogg_zip.get_path())

        _write_lines(self.out_segments.get_path(), [t for t, _ in entries])
        stats["kept_fraction"] = stats["samples_kept"] / max(stats["samples_in"], 1)
        stats["hours_kept"] = stats["samples_kept"] / 16000 / 3600
        with open(self.out_statistics.get_path(), "wt") as fp:
            json.dump(stats, fp, indent=2)
        print(json.dumps(stats), flush=True)


def stack_context(x: np.ndarray, left: int, right: int, stride: int = 1, offset: int = 0) -> np.ndarray:
    """
    ``[T, D] -> [ceil(T / stride), (left + 1 + right) * D]``: output frame ``j`` is input
    frames ``c - left .. c + right`` with ``c = stride * j + offset``, oldest first, indices
    clipped to ``[0, T - 1]`` (edge padding).
    """
    T = x.shape[0]
    centres = np.arange(0, T, stride) + offset
    idx = np.clip(centres[:, None] + np.arange(-left, right + 1)[None, :], 0, T - 1)
    return x[idx].reshape(len(centres), -1)


class ContextStackHDFJob(Job):
    """
    :func:`stack_context` over every sequence of a RETURNN HDF (``inputs`` /
    ``seqLengths[:, 0]`` / ``seqTags``, as ``hdf_dump.py`` writes it), in file order.

    :param rqmt: not hashed
    """

    def __init__(
        self,
        hdf: tk.Path,
        left: int,
        right: int,
        stride: int = 1,
        offset: int = 0,
        rqmt: Optional[Dict[str, Any]] = None,
    ):
        self.hdf = hdf
        self.left = left
        self.right = right
        self.stride = stride
        self.offset = offset
        self.out_hdf = self.output_path("data.hdf")
        self.rqmt = {"cpu": 1, "mem": 8, "time": 4}
        if rqmt:
            self.rqmt.update(rqmt)

    @classmethod
    def hash(cls, parsed_args):
        return super().hash(_without_rqmt(parsed_args))

    def tasks(self):
        yield Task("run", resume="run", rqmt=self.rqmt)

    def run(self):
        import h5py

        from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.featurization import FeatureHDFWriter

        with h5py.File(self.hdf.get_path(), "r") as src:
            inputs = src["inputs"]
            lengths = np.asarray(src["seqLengths"])
            lengths = lengths[:, 0] if lengths.ndim == 2 else lengths
            tags = [t.decode("utf-8") if isinstance(t, bytes) else str(t) for t in src["seqTags"][:]]
            dim = inputs.shape[1] * (self.left + 1 + self.right)
            writer = FeatureHDFWriter(self.out_hdf.get_path(), dim)
            offsets = np.concatenate([[0], np.cumsum(lengths)])
            for i, tag in enumerate(tags):
                x = inputs[offsets[i] : offsets[i + 1]]
                writer.append(tag, stack_context(x, self.left, self.right, self.stride, self.offset))
                if i % 2000 == 0:
                    print(f"{i}/{len(tags)} {tag}", flush=True)
            writer.close()


# ----------------------------------------------------------------------- builders


@dataclass(frozen=True)
class LogMelArm:
    """``features`` / ``num_filters``: RETURNN ``ExtractAudioFeatures`` options; ``join_frames``
    for the dump; ``context`` = (left, right, stride, offset) stacking on the 10 ms dump, or None."""

    join_frames: Optional[int]
    context: Optional[tuple]
    dim: int
    features: str = "db_mel_filterbank"
    num_filters: int = 80


LOGMEL_ARMS = {
    "base": LogMelArm(join_frames=2, context=None, dim=160),
    "context9": LogMelArm(join_frames=None, context=(4, 4, 2, 1), dim=720),
    "mfcc13_context9": LogMelArm(join_frames=None, context=(4, 4, 2, 1), dim=117, features="mfcc", num_filters=13),
}


def vad_cut_zip(
    corpus_key: str,
    *,
    segments: Optional[tk.Path] = None,
    exclude_segments: Optional[tk.Path] = None,
    vad_corpus_key: Optional[str] = None,
    alias: Optional[str] = None,
) -> VadCutAudioZipJob:
    """:param vad_corpus_key: whose rVAD run to take, e.g. ``train-other-960`` for
    ``train-clean-100`` (same files, no second VAD run); default ``corpus_key``."""
    job = VadCutAudioZipJob(
        librispeech_flac_corpus(corpus_key),
        vad_intervals(vad_corpus_key or corpus_key).out_intervals,
        segments=segments,
        exclude_segments=exclude_segments,
    )
    if alias:
        job.add_alias(alias)
    return job


def logmel_dump(
    ogg_zip: tk.Path,
    join_frames: Optional[int] = None,
    features: str = "db_mel_filterbank",
    num_filters: int = 80,
) -> ReturnnDumpHDFJob:
    """RETURNN features (default: 80-filter mel power in dB, floor 1e-10; librosa, 25 ms / 10 ms,
    peak-normalized waveform) of every sequence in an OggZip, dumped to one HDF."""
    audio = {
        "features": features,
        "num_feature_filters": num_filters,
        "window_len": 0.025,
        "step_len": 0.010,
        "peak_normalization": True,
    }
    if join_frames is not None:
        audio["join_frames"] = join_frames
    data = {"class": "OggZipDataset", "path": DelayedFormat("{}", ogg_zip), "audio": audio, "targets": None}
    return ReturnnDumpHDFJob(
        data, cpu=1, mem=8, time=8,
        returnn_python_exe=tools.RETURNN_PYTHON_EXE, returnn_root=tools.RETURNN_ROOT,
    )


@dataclass(frozen=True)
class LogMelFeatures:
    hdf: tk.Path
    segments: tk.Path
    dim: int


def logmel_features(
    corpus_key: str,
    arm: str,
    *,
    segments: Optional[tk.Path] = None,
    exclude_segments: Optional[tk.Path] = None,
    vad_corpus_key: Optional[str] = None,
    alias: Optional[str] = None,
) -> LogMelFeatures:
    """Spectral features of one arm (:data:`LOGMEL_ARMS`) of a VAD-cut LibriSpeech corpus."""
    spec = LOGMEL_ARMS[arm]
    cut = vad_cut_zip(corpus_key, segments=segments, exclude_segments=exclude_segments,
                      vad_corpus_key=vad_corpus_key, alias=alias and f"{alias}/vad_cut")
    dump = logmel_dump(cut.out_ogg_zip, spec.join_frames, spec.features, spec.num_filters)
    if alias:
        join = "" if spec.join_frames is None else f"_join{spec.join_frames}"
        dump.add_alias(f"{alias}/{spec.features}-{spec.num_filters}{join}")
    hdf = dump.out_hdf
    if spec.context is not None:
        left, right, stride, offset = spec.context
        stack = ContextStackHDFJob(hdf, left, right, stride, offset)
        if alias:
            stack.add_alias(f"{alias}/{arm}")
        hdf = stack.out_hdf
    return LogMelFeatures(hdf=hdf, segments=cut.out_segments, dim=spec.dim)

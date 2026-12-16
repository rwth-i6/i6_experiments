"""
wav2vec-U style featurization without fairseq: rVAD speech intervals, a wav2vec 2.0
hidden state, and a PCA - the three steps of fairseq's
``examples/wav2vec/unsupervised/scripts/prepare_audio.sh`` (``vads.py``,
``remove_silence.py``, ``wav2vec_extract_features.py``, ``pca.py``/``apply_pca.py``),
rebuilt on numpy, scipy, torch and transformers so they run inside this setup's
job image.

**Why it is safe to substitute.** Every stage was checked against the features
this setup has trained on so far (a colleague's run of the fairseq scripts,
2026-12-08, one train-clean-100 and one dev-other utterance):

- :func:`rvad_frame_decisions` + :func:`decisions_to_intervals` give the same
  ``start:end`` line as fairseq's ``vads.py``, character for character, and
  :func:`remove_silence` the same samples as ``remove_silence.py`` (which writes
  16-bit FLAC, so the round trip through the file is exact).
- :class:`Wav2Vec2LayerExtractor` on the HuggingFace conversion
  ``facebook/wav2vec2-large-lv60`` matches fairseq's ``wav2vec_vox_new.pt`` at
  ``--layer 14`` to ~2e-6 relative per frame - and the neighbouring hidden states
  are 36-46% away, so the layer index is pinned down, not just plausible.
- Projected with the same PCA, the result matches ``wav2vec2_ls100h.hdf`` to
  ~2e-6 relative.

Nothing in this module imports sisyphus, and torch/transformers are imported
only where a model is built: the sisyphus mini-tasks that plan the work run in a
venv without them.
"""

from __future__ import annotations

__all__ = [
    "VAD_STRIDE",
    "load_speechproc",
    "rvad_frame_decisions",
    "decisions_to_intervals",
    "format_intervals",
    "parse_intervals",
    "read_intervals_file",
    "remove_silence",
    "assign_shards",
    "load_pca",
    "save_pca",
    "pca_from_moments",
    "Moments",
    "FeatureHDFWriter",
    "Wav2Vec2LayerExtractor",
    "prefetch",
]

import gzip
import importlib.util
import os
import queue
import threading
from copy import deepcopy
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, TypeVar

import numpy as np

Interval = Tuple[int, int]
T = TypeVar("T")

#: Samples per rVAD decision: rVADfast works on 10 ms frames, and fairseq's
#: ``vads.py`` turns frame ``i`` into sample ``i * 160``.
VAD_STRIDE = 160


# --------------------------------------------------------------------------- VAD


def load_speechproc(rvad_root: str):
    """
    Import rVADfast's ``speechproc.py`` from a checkout.

    Loaded from its file rather than by putting the checkout on ``sys.path``,
    which is what fairseq does: a module named ``speechproc`` on the path would
    shadow, or be shadowed by, anything else of that name for the rest of the
    process.
    """
    path = os.path.join(rvad_root, "speechproc.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"no speechproc.py in {rvad_root}; expected a checkout of "
            f"https://github.com/zhenghuatan/rVADfast at its pre-package layout"
        )
    spec = importlib.util.spec_from_file_location("_rvadfast_speechproc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rvad_frame_decisions(speechproc, data: np.ndarray, fs: int) -> np.ndarray:
    """
    rVADfast's per-10-ms speech decisions for one waveform.

    fairseq's ``vads.py:rvad`` line for line, with the audio passed in instead
    of read from a path. The constants are fairseq's, which are rVADfast's
    defaults; ``pre_coef`` and ``nfilter`` are unused there too and kept only so
    the two can be diffed.

    :param data: float64 samples as ``soundfile.read`` returns them
    """
    from scipy.signal import lfilter

    if fs != 16_000:
        raise ValueError(f"sample rate must be 16 kHz, got {fs}")
    if data.ndim != 1:
        raise ValueError(f"expected mono audio, got shape {data.shape}")
    winlen, ovrlen, pre_coef, nfilter, nftt = 0.025, 0.01, 0.97, 20, 512  # noqa: F841
    ftThres = 0.5
    vadThres = 0.4
    opts = 1

    ft, flen, fsh10, nfr10 = speechproc.sflux(data, fs, winlen, ovrlen, nftt)

    # --spectral flatness --
    pv01 = np.zeros(ft.shape[0])
    pv01[np.less_equal(ft, ftThres)] = 1
    pitch = deepcopy(ft)
    pvblk = speechproc.pitchblockdetect(pv01, pitch, nfr10, opts)

    # --filtering--
    ENERGYFLOOR = np.exp(-50)
    b = np.array([0.9770, -0.9770])
    a = np.array([1.0000, -0.9540])
    fdata = lfilter(b, a, data, axis=0)

    # --pass 1--
    noise_samp, noise_seg, n_noise_samp = speechproc.snre_highenergy(
        fdata, nfr10, flen, fsh10, ENERGYFLOOR, pv01, pvblk
    )
    # sets noisy segments to zero
    for j in range(n_noise_samp):
        fdata[range(int(noise_samp[j, 0]), int(noise_samp[j, 1]) + 1)] = 0

    return speechproc.snre_vad(fdata, nfr10, flen, fsh10, ENERGYFLOOR, pv01, pvblk, vadThres)


def decisions_to_intervals(
    decisions: Sequence, num_samples: int, stride: int = VAD_STRIDE
) -> List[Interval]:
    """
    Speech runs as ``[start, end)`` sample intervals - fairseq ``vads.py:main``.

    A run still open at the last decision extends to the end of the audio, not
    to ``len(decisions) * stride``: that is fairseq's rule, and the two differ by
    the partial frame at the end.
    """
    start = None
    intervals: List[Interval] = []
    for i, v in enumerate(decisions):
        if start is None and v == 1:
            start = i * stride
        elif start is not None and v == 0:
            intervals.append((start, i * stride))
            start = None
    if start is not None:
        intervals.append((start, num_samples))
    return intervals


def format_intervals(intervals: Sequence[Interval]) -> str:
    """fairseq's ``.vads`` line: ``start:end`` pairs separated by spaces."""
    return " ".join(f"{s}:{e}" for s, e in intervals)


def parse_intervals(line: str) -> List[Interval]:
    """Inverse of :func:`format_intervals`; an empty line is no speech found."""
    out = []
    for token in line.split():
        s, e = token.split(":")
        out.append((int(s), int(e)))
    return out


def read_intervals_file(path: str, wanted: Optional[set] = None) -> Dict[str, List[Interval]]:
    """``{tag: intervals}`` from a ``tag<TAB>vads-line`` file (gzip or plain)."""
    opener = gzip.open if path.endswith(".gz") else open
    out: Dict[str, List[Interval]] = {}
    with opener(path, "rt") as fp:
        for line in fp:
            line = line.rstrip("\n")
            if not line:
                continue
            tag, _, vads = line.partition("\t")
            if wanted is not None and tag not in wanted:
                continue
            if tag in out:
                raise ValueError(f"{path}: tag {tag!r} occurs twice")
            out[tag] = parse_intervals(vads)
    return out


def remove_silence(data: np.ndarray, intervals: Sequence[Interval]) -> np.ndarray:
    """
    The speech intervals concatenated - fairseq ``remove_silence.py``.

    An utterance in which rVAD found no speech at all is kept *whole*, not
    dropped: that is what fairseq does (``if len(intervals) > 0 ... else
    data``), and matching it keeps the utterance count equal to the corpus.
    """
    if not intervals:
        return data
    return np.concatenate([data[s:e] for s, e in intervals])


# ------------------------------------------------------------------ sharding


def assign_shards(tags: Sequence[str], num_shards: int, seed: int) -> List[List[str]]:
    """
    Partition ``tags`` into ``num_shards`` random, equally sized shards.

    Depends only on the *set* of tags, the shard count and the seed - the tags
    are sorted first - so the corpus order a list happens to arrive in cannot
    move an utterance to another shard. ``np.random.RandomState`` is the legacy
    generator whose stream numpy guarantees across versions; the planning
    mini-task and a reproducer's environment may well have different numpys.
    Each shard comes back sorted, which is also the order it is written in.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    ordered = sorted(tags)
    if len(set(ordered)) != len(ordered):
        raise ValueError("duplicate tags in the shard input")
    if len(ordered) < num_shards:
        raise ValueError(f"{len(ordered)} tags cannot fill {num_shards} shards")
    perm = np.random.RandomState(seed).permutation(len(ordered))
    shards: List[List[str]] = [[] for _ in range(num_shards)]
    for rank, index in enumerate(perm):
        shards[rank % num_shards].append(ordered[index])
    return [sorted(shard) for shard in shards]


# ----------------------------------------------------------------------- PCA


def load_pca(pca_dir: str, dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    ``(A, b)`` from a fairseq-style PCA directory: ``{dim}_pca_A.npy`` holding
    ``[D_in, dim]`` (fairseq saves faiss' matrix transposed) and
    ``{dim}_pca_b.npy`` holding ``[dim]``; features are ``x @ A + b``.
    """
    A = np.load(os.path.join(pca_dir, f"{dim}_pca_A.npy"))
    b = np.load(os.path.join(pca_dir, f"{dim}_pca_b.npy"))
    if A.ndim != 2 or A.shape[1] != dim or b.shape != (dim,):
        raise ValueError(f"PCA in {pca_dir} has A {A.shape}, b {b.shape}; expected [D, {dim}] and [{dim}]")
    return A, b


def save_pca(pca_dir: str, A: np.ndarray, b: np.ndarray) -> None:
    """Write ``(A, b)`` under the names :func:`load_pca` and fairseq's ``apply_pca.py`` read."""
    dim = A.shape[1]
    os.makedirs(pca_dir, exist_ok=True)
    np.save(os.path.join(pca_dir, f"{dim}_pca_A.npy"), A.astype(np.float32))
    np.save(os.path.join(pca_dir, f"{dim}_pca_b.npy"), b.astype(np.float32))


class Moments:
    """
    Count, mean and centred scatter of a stream of vectors, mergeable.

    Kept centred (Chan et al.'s pairwise update) rather than as raw sums: the
    wav2vec features reach ~2,700 in magnitude, so over 10^8 frames a raw
    ``sum(x x^T)`` sits near 10^15 and ``S/n - mean mean^T`` cancels most of
    float64's digits. Merging centred blocks keeps the covariance exact to
    rounding no matter how the stream is split, which is what lets the
    statistics come from any number of parallel tasks.
    """

    def __init__(self, dim: int):
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.scatter = np.zeros((dim, dim), dtype=np.float64)

    @property
    def dim(self) -> int:
        return self.mean.shape[0]

    def merge_block(self, n: int, mean: np.ndarray, scatter: np.ndarray) -> None:
        """Fold in a block given by its own count, mean and centred scatter."""
        if n == 0:
            return
        if self.n == 0:
            self.n, self.mean, self.scatter = n, mean.astype(np.float64).copy(), scatter.astype(np.float64).copy()
            return
        total = self.n + n
        delta = mean - self.mean
        self.scatter += scatter + np.outer(delta, delta) * (self.n * n / total)
        self.mean += delta * (n / total)
        self.n = total

    def add(self, x: np.ndarray) -> None:
        """Fold in a ``[N, D]`` block of raw vectors."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] == 0:
            return
        mean = x.mean(axis=0)
        centred = x - mean
        self.merge_block(x.shape[0], mean, centred.T @ centred)

    def merge(self, other: "Moments") -> None:
        self.merge_block(other.n, other.mean, other.scatter)

    @property
    def covariance(self) -> np.ndarray:
        """Maximum-likelihood (1/n) covariance, as faiss' PCAMatrix uses."""
        if self.n == 0:
            raise ValueError("no data")
        return self.scatter / self.n

    def save(self, path: str) -> None:
        with open(path, "wb") as fp:
            np.savez(fp, n=np.int64(self.n), mean=self.mean, scatter=self.scatter)

    @classmethod
    def load(cls, path: str) -> "Moments":
        with np.load(path) as data:
            m = cls(data["mean"].shape[0])
            m.n = int(data["n"])
            m.mean = data["mean"].astype(np.float64)
            m.scatter = data["scatter"].astype(np.float64)
        return m


def pca_from_moments(moments: Moments, dim: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ``(A [D, dim], b [dim], eigenvalues [D])`` - faiss ``PCAMatrix`` with
    ``eigen_power=0``, as fairseq's ``pca.py`` calls it, in fairseq's storage
    convention: ``x @ A + b == (x - mean) @ A``.

    Two deliberate differences from faiss. The covariance is the whole stream's
    rather than faiss' internal subsample (it trains on at most ``1000 * D``
    random points, ~1M frames here). And each eigenvector's sign is fixed so
    that its largest-magnitude component is positive: an eigensolver's signs
    are arbitrary, and leaving them so would let a library update flip a
    feature dimension. Neither changes the geometry - distances are invariant
    under the flips, and the subspace barely moves with the sample - but both
    make the matrix a function of the data alone.
    """
    if not 0 < dim <= moments.dim:
        raise ValueError(f"cannot keep {dim} of {moments.dim} dimensions")
    eigenvalues, eigenvectors = np.linalg.eigh(moments.covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    A = eigenvectors[:, order[:dim]]
    pivot = np.argmax(np.abs(A), axis=0)
    A = A * np.sign(A[pivot, np.arange(dim)])
    b = -moments.mean @ A
    return A, b, eigenvalues


# ----------------------------------------------------------------------- HDF


class FeatureHDFWriter:
    """
    Streams sequences into a RETURNN ``HDFDataset`` file.

    The layout of the feature files this setup already reads
    (``wav2vec2_ls100h.hdf``): float32 ``inputs [T, D]``, ``seqLengths [N, 2]``,
    ``seqTags``, an empty ``labels`` and the ``inputPattSize``/``numLabels``/...
    attributes RETURNN checks. Frames are buffered and appended in blocks, and
    the file is written under a temporary name and renamed on :meth:`close`, so
    a task that dies mid-shard leaves no half file at the output path.

    ``inputs`` is chunked at ``chunk_rows`` frames (2 MB at D=512): small enough
    that reading one utterance touches little more than the utterance, unlike
    100k-row chunks, where every read pulls ~200 MB.
    """

    def __init__(self, path: str, dim: int, chunk_rows: int = 1024, flush_rows: int = 65536):
        import h5py

        self.path = path
        self.dim = dim
        self.flush_rows = flush_rows
        self._tmp = f"{path}.partial"
        self._file = h5py.File(self._tmp, "w")
        self._inputs = self._file.create_dataset(
            "inputs", shape=(0, dim), maxshape=(None, dim), dtype=np.float32, chunks=(chunk_rows, dim)
        )
        self._buffer: List[np.ndarray] = []
        self._buffered = 0
        self.tags: List[str] = []
        self.lengths: List[int] = []

    def append(self, tag: str, features: np.ndarray) -> None:
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != self.dim:
            raise ValueError(f"{tag}: features of shape {features.shape}, expected [T, {self.dim}]")
        if features.shape[0] == 0:
            raise ValueError(f"{tag}: zero frames")
        self._buffer.append(features)
        self._buffered += features.shape[0]
        self.tags.append(tag)
        self.lengths.append(features.shape[0])
        if self._buffered >= self.flush_rows:
            self._flush()

    def _flush(self) -> None:
        if not self._buffer:
            return
        block = np.concatenate(self._buffer)
        start = self._inputs.shape[0]
        self._inputs.resize(start + block.shape[0], axis=0)
        self._inputs[start:] = block
        self._buffer, self._buffered = [], 0

    def close(self) -> None:
        import h5py

        self._flush()
        if len(set(self.tags)) != len(self.tags):
            raise ValueError("duplicate sequence tags")
        n = len(self.tags)
        self._file.create_dataset(
            "seqLengths",
            data=np.stack([np.asarray(self.lengths, np.int32), np.zeros(n, np.int32)], axis=1),
        )
        self._file.create_dataset(
            "seqTags", data=[t.encode() for t in self.tags], dtype=h5py.special_dtype(vlen=bytes)
        )
        self._file.create_dataset("labels", shape=(0,), dtype="S5")
        attrs = self._file.attrs
        attrs["inputPattSize"] = self.dim
        attrs["numDims"] = 1
        attrs["numLabels"] = self.dim
        attrs["numSeqs"] = n
        attrs["numTimesteps"] = int(sum(self.lengths))
        self._file.close()
        os.replace(self._tmp, self.path)


# ------------------------------------------------------------------- wav2vec2


class Wav2Vec2LayerExtractor:
    """
    ``hidden_states[k]`` of a HuggingFace ``Wav2Vec2Model``, without running the
    layers above it.

    Index convention: ``hidden_states[k]`` is the output of encoder block
    ``k - 1``, so fairseq's ``--layer 14`` (0-based block index, as
    ``wav2vec_extract_features.py`` passes it) is ``k = 15``. For a pre-LN model
    (``do_stable_layer_norm``, the large LV-60 models) every ``k`` below the top
    is taken *before* the encoder's final layer norm - which is also what
    fairseq returns for an intermediate layer - so the truncated model has that
    norm replaced by the identity; at ``k = num_layers`` it is kept, as in
    ``hidden_states[-1]``. A post-LN model normalizes before the blocks and not
    after, so truncation alone suffices there.

    Numerics are pinned to fairseq's: one utterance at a time (no padding, so no
    attention mask), float32, the waveform normalized with
    ``F.layer_norm(x, x.shape)`` when ``normalize`` is set (fairseq's
    ``task.cfg.normalize``, true for the LV-60 models), and TF32 disabled - on
    Ampere and later cuDNN would otherwise run the convolutional feature encoder
    in TF32 by default, a ~1e-3 deviation.
    """

    def __init__(
        self,
        model_dir: str,
        hidden_state_index: int,
        normalize: bool = True,
        device: Optional[str] = None,
    ):
        import torch
        from transformers import Wav2Vec2Model

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, info = Wav2Vec2Model.from_pretrained(
            model_dir, local_files_only=True, output_loading_info=True
        )
        if info.get("missing_keys"):
            raise RuntimeError(f"weights for {sorted(info['missing_keys'])[:5]}... missing from {model_dir}")
        num_layers = len(model.encoder.layers)
        if not 1 <= hidden_state_index <= num_layers:
            raise ValueError(f"hidden_state_index {hidden_state_index} outside 1..{num_layers}")
        self.hidden_state_index = hidden_state_index
        model.encoder.layers = model.encoder.layers[:hidden_state_index]
        if model.config.do_stable_layer_norm and hidden_state_index < num_layers:
            model.encoder.layer_norm = torch.nn.Identity()
        self.model = model.eval().to(self.device)
        self.normalize = normalize
        self.dim = model.config.hidden_size

    def __call__(self, audio: np.ndarray):
        """``[T, hidden_size]`` float32 torch tensor on :attr:`device`."""
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(audio)).float().to(self.device)
            if self.normalize:
                x = torch.nn.functional.layer_norm(x, x.shape)
            return self.model(x[None]).last_hidden_state[0]


# ------------------------------------------------------------------- helpers


def prefetch(items: Iterable[T], size: int = 8) -> Iterator[T]:
    """
    Iterate ``items`` on a background thread, at most ``size`` ahead.

    For reading and cutting audio while the GPU works on the previous
    utterance. soundfile releases the GIL inside libsndfile, so the thread does
    run concurrently; the bound keeps memory at ``size`` waveforms rather than a
    whole shard's. Exceptions from ``items`` are re-raised in the consumer.
    """
    q: "queue.Queue" = queue.Queue(maxsize=size)
    done = object()

    def worker():
        try:
            for item in items:
                q.put((False, item))
        except BaseException as exc:  # noqa: BLE001 - handed to the consumer
            q.put((True, exc))
            return
        q.put((False, done))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    while True:
        failed, item = q.get()
        if failed:
            raise item
        if item is done:
            break
        yield item
    thread.join()

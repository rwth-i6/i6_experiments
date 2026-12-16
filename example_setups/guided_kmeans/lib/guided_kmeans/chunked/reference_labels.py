"""
Supervised E-step: the reference alignment's labels in place of a search.

:class:`ReferenceLabelRecognizer` implements :class:`.interfaces.Recognizer`
but does no recognition. For every sequence it returns the reference labels
as hard posteriors, so an ordinary epoch (``GuidedClusteringEpochJob``) with
an ordinary accumulator becomes one supervised M-step over the same model the
unsupervised runs train.

With :class:`.accumulators.MixtureGaussianAccumulator` and a frozen codebook
the accumulated statistic is

    C_lk = sum_{t: l_t = l} p(k | l, x_t),   p(k | l, x) ∝ w_lk N(x | mu_k, Sigma_k)

so from an exactly uniform table (``NormalTableJob(sigma=0)``) the epoch's
E-step is the plain codeword posterior ``p(k | x_t)`` under the codebook
Gaussians, summed per reference label. One pass gives the supervised table.
With :class:`.accumulators.VectorQuantizedAccumulator` it is the hard count
of nearest codewords per label.

Kept in its own module so adding it changes no existing file: running epoch
tasks import ``recognizers`` and ``flavors``, which this leaves alone.
"""

from __future__ import annotations

__all__ = ["ReferenceLabelRecognizer"]

import pickle
import time
from typing import Callable, Dict, Optional

import numpy as np

from .interfaces import RecognitionResult


class ReferenceLabelRecognizer:
    """
    Per-frame reference labels as hard posteriors. No search.

    :param labels: pickle of ``{seq_tag: [T] int}``, aligned 1:1 with the
        features the epoch reads and keyed by the same tags. This is the
        ``out_labels`` of the ``SegmentedFeaturesFromAlignmentJob`` that made
        the features: one label per pooled segment for ``pooling="mean"``, one
        per frame for ``pooling="none"``. Label indices are the setup's
        lexicon order with silence at 0, which is the model's column order.
    :param num_clusters: the model's label count. Checked against the score
        matrix width and the label range, so an inconsistent pairing fails in
        the first sequence and not in the M-step.
    """

    def __init__(self, labels: str, num_clusters: int):
        self.labels = labels
        self.num_clusters = int(num_clusters)
        self._on_result: Optional[Callable[[RecognitionResult], None]] = None
        self._labels: Optional[Dict[str, np.ndarray]] = None

    @property
    def num_labels(self) -> int:
        return self.num_clusters

    def start(self, on_result: Callable[[RecognitionResult], None]) -> None:
        self._on_result = on_result
        t0 = time.perf_counter()
        with open(str(self.labels), "rb") as f:
            self._labels = pickle.load(f)
        print(f"[TIMING] ReferenceLabelRecognizer: {len(self._labels)} reference "
              f"label sequences loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    def submit(self, seq_tag: str, scores: np.ndarray) -> None:
        assert self._on_result is not None and self._labels is not None, \
            "start() must be called before submit()"
        scores = np.asarray(scores)
        if scores.ndim != 2 or scores.shape[1] != self.num_clusters:
            raise ValueError(
                f"{seq_tag}: expected a [T, {self.num_clusters}] score matrix, "
                f"got {scores.shape}")
        labels = self._labels.get(seq_tag)
        if labels is None:
            raise KeyError(
                f"no reference labels for {seq_tag!r} in {self.labels}; the labels "
                f"and the features have to come from the same "
                f"SegmentedFeaturesFromAlignmentJob")
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        if len(labels) != len(scores):
            raise ValueError(
                f"{seq_tag}: {len(labels)} reference labels for {len(scores)} "
                f"feature vectors; frame labels belong to pooling='none' features, "
                f"segment labels to pooled ones")
        if len(labels) and (labels.min() < 0 or labels.max() >= self.num_clusters):
            raise ValueError(
                f"{seq_tag}: reference labels span [{labels.min()}, {labels.max()}], "
                f"outside the model's {self.num_clusters} labels")
        # Synchronous, like ArgmaxRecognizer: run_chunk parks the features
        # before calling submit(), so a result may come back from inside it.
        self._on_result(RecognitionResult(seq_tag=seq_tag, posteriors=labels))

    def drain(self) -> None:
        pass  # submit() is synchronous

    def shutdown(self) -> None:
        self._on_result = None
        self._labels = None

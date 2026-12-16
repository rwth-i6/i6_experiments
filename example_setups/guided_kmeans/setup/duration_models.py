"""Duration models estimated from an alignment (the backoff_fb op's SPEC.md 16.11).

:class:`DurationFromAlignmentJob` fits :meth:`.duration.HeadTailDuration.from_histogram`
to the segment lengths of a frame-level alignment and saves the model, which a search
then reads through :class:`.duration.SavedDuration`::

    fit = DurationFromAlignmentJob(frames.out_labels, fb_lexicon, num_states=3)
    BackoffFBSearch(..., duration_model=SavedDuration(fit.out_model, num_states=3))
"""

from __future__ import annotations

__all__ = ["DurationFromAlignmentJob"]

import dataclasses
import json
import pickle
from typing import Dict, Optional

import numpy as np
from sisyphus import Job, Task, tk


class DurationFromAlignmentJob(Job):
    """A head-tail block fitted to an alignment's segment durations.

    A segment is a maximal run of one label in a sequence's frame labels, the
    same boundaries :class:`.chunked.transitions.OracleBoundaryTransitions` and the
    oracle-segment recognizer read. Its symbol is the forward-backward lexicon's
    label at that column.

    :param frame_labels: pickle of ``{seq_tag: [T] int}`` (``out_labels`` of
        ``SegmentedFeaturesFromAlignmentJob(pooling="none")``)
    :param lexicon: the forward-backward lexicon, which fixes the label order
    :param num_states: S of the head-tail block
    :param tying: ``"phoneme"`` (each symbol on its own, falling back to the pooled
        estimate where it has fewer than ``min_count`` durations reaching a state)
        or ``"global"``
    :param untied: with ``tying="global"``, symbols estimated on their own and
        kept out of the pool, e.g. ``("<SIL>",)``
    :param tail_loop: with ``tying="global"``, replaces the pooled tail loop q
        (the untied symbols keep theirs), so that the hazards come from the
        alignment and the tail's mean, 1 / (1 - q) frames, is set
    :param split_scores: ``{symbol: score, "*": score}``: every tail loop is then
        set so that the block's unscaled split score, its exit bonus per phoneme
        (:meth:`.duration.HeadTailDuration.split_score`), is the score given for its
        symbol, ``"*"`` for the shared block and the symbols not named. The hazards
        stay the alignment's, and the model stays a normalized distribution. Not
        with ``tail_loop``. Hashed only when set.
    """

    __sis_hash_exclude__ = {"split_scores": None}

    def __init__(self, frame_labels: tk.Path, lexicon: tk.Path, num_states: int,
                 tying: str = "phoneme", min_count: int = 1, untied: tuple = (),
                 tail_loop: Optional[float] = None,
                 split_scores: Optional[Dict[str, float]] = None):
        if tying not in ("phoneme", "global"):
            raise ValueError(f"tying must be 'phoneme' or 'global', got {tying!r}")
        if untied and tying != "global":
            raise ValueError("untied symbols only make sense with tying='global'")
        if tail_loop is not None and (tying != "global" or not 0.0 < tail_loop < 1.0):
            raise ValueError("tail_loop needs tying='global' and 0 < tail_loop < 1, "
                             f"got {tying!r} and {tail_loop!r}")
        self.frame_labels = frame_labels
        self.lexicon = lexicon
        self.num_states = num_states
        self.tying = tying
        self.min_count = min_count
        self.untied = tuple(untied)
        self.tail_loop = tail_loop
        if split_scores is not None:
            if tail_loop is not None:
                raise ValueError("give tail_loop or split_scores, not both")
            if "*" not in split_scores:
                raise ValueError("split_scores needs a '*' entry for the shared block")
            split_scores = {str(k): float(v) for k, v in split_scores.items()}
        self.split_scores = split_scores
        self.out_model = self.output_path("model", directory=True)
        self.out_statistics = self.output_path("statistics.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        from ..lib.guided_kmeans.backoff_fb_graph import lexicon_symbols
        from ..lib.guided_kmeans.duration import HeadTailDuration

        symbols = lexicon_symbols(self.lexicon.get_path())
        with open(self.frame_labels.get_path(), "rb") as f:
            alignment = pickle.load(f)
        durations = {}
        for labels in alignment.values():
            labels = np.asarray(labels)
            if labels.size == 0:
                continue
            starts = np.flatnonzero(np.r_[True, np.diff(labels) != 0])
            for k, n in zip(labels[starts], np.diff(np.r_[starts, len(labels)])):
                durations.setdefault(symbols[int(k)], []).append(int(n))
        model = HeadTailDuration.from_histogram(durations, num_states=self.num_states,
                                                tying=self.tying, min_count=self.min_count,
                                                untied=self.untied)
        if self.tail_loop is not None:
            model = dataclasses.replace(model, tail_loop=float(self.tail_loop))
        if getattr(self, "split_scores", None) is not None:
            model = model.with_split_scores(self.split_scores)
        model.save(self.out_model.get_path(), symbols)
        pooled = np.concatenate([np.asarray(d) for d in durations.values()])
        stats = {
            "segments": int(pooled.size),
            "symbols": len(durations),
            "mean_duration": float(pooled.mean()),
            "pmf_1_to_10": [float((pooled == d).mean()) for d in range(1, 11)],
            "segments_per_symbol": {s: len(d) for s, d in sorted(durations.items())},
            "model_mean_duration": dict(zip(symbols, model.mean_duration(symbols).tolist())),
            # What splitting a segment of at least S frames in two changes in the
            # unscaled duration score: sum_j log(1 - h_j) + log(1 - q) - S log q.
            # Negative is a price per extra phoneme; the transition scale
            # multiplies it, and an exit offset adds to it.
            "split_score": dict(zip(symbols, _split_score(model, symbols).tolist())),
        }
        with open(self.out_statistics.get_path(), "w") as f:
            json.dump(stats, f, indent=1)


def _split_score(model, symbols):
    params = model.parameters(symbols)
    h, q = np.asarray(params["hazards"]), np.asarray(params["tail_loop"])
    S = model.num_states
    return np.log1p(-h).sum(axis=1) + np.log1p(-q) - S * np.log(q)

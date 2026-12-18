"""Training the rates of optional silence in the graph (backoff_fb's SPEC.md 17.4).

An :class:`..duration.OptionalSilence` model puts silence in the graph with
three probabilities: s_b at the start of an utterance, s_i after a phoneme that
another phoneme follows, and s_e after the last phoneme. EM re-estimates them
from four counts, read off the posteriors and the (stay, move) transition counts
the op returns for any topology (its milestone O3):

* N_b, leading silences  = sum over utterances of Gamma_0(silence label)
* N_e, end silences      = sum of Gamma_{T-1}(silence label)
* N_sil, trailing silences = sum over speech symbols of move[a, S]
* N_occ, speech occurrences = sum over speech symbols of move[a, S - 1]

with S the speech model's number of states (the trailing state is state S).
Each rate is a Bernoulli parameter, and the update is the closed form

    s_b = N_b / N_U,  s_e = N_e / N_U,  s_i = (N_sil - N_e) / (N_occ - N_U),

over N_U live utterances. It is EM: log Z does not decrease, at any transition
scale, because the placement weights carry none (17.4).

:class:`SilenceAccumulator` holds only sums that do not depend on the model or
the lexicon order - the utterance count, Gamma at the first and last frame, and
the counts - so chunks merge by addition; :meth:`SilenceAccumulator.finalize`
does the indexing, against the model the epoch ran with and the lexicon's
symbols. Runtime logic only, no sisyphus.
"""

from __future__ import annotations

__all__ = ["SilenceAccumulator", "silence_model_of"]

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


def silence_model_of(model):
    """The :class:`..duration.OptionalSilence` behind ``model``: the model
    itself, or the one a :class:`..duration.SavedDuration` holds."""
    from ..duration import OptionalSilence, SavedDuration

    if isinstance(model, SavedDuration):
        model = model._model()
    if not isinstance(model, OptionalSilence):
        raise TypeError(f"training silence needs an OptionalSilence model, got {type(model).__name__}")
    return model


class SilenceAccumulator:
    """Sums for the silence M-step (SPEC.md 17.4), and the M-step.

    :param prior_weight: m >= 0 pseudo-trials of a Beta prior at the rate the
        epoch ran with, per rate (MAP-EM, as the loops' prior in SPEC.md 15.6);
        0 is plain EM.
    :param min_trials: a rate whose trials (N_U, or N_occ - N_U for s_i) fall
        below this keeps the rate it had.
    :param clamp: every updated rate is projected onto this interval; the
        objective is concave in each rate, so the projection keeps EM monotone.
    """

    def __init__(self, prior_weight: float = 0.0, min_trials: float = 0.0,
                 clamp: Tuple[float, float] = (1e-4, 1.0 - 1e-4)):
        if prior_weight < 0.0 or min_trials < 0.0:
            raise ValueError(f"prior_weight and min_trials must be >= 0, got "
                             f"{prior_weight}, {min_trials}")
        lo, hi = clamp
        if not 0.0 < lo < hi < 1.0:
            raise ValueError(f"clamp must satisfy 0 < lo < hi < 1, got {clamp}")
        self.prior_weight = float(prior_weight)
        self.min_trials = float(min_trials)
        self.clamp = (float(lo), float(hi))
        self.num_utterances = 0
        self.gamma_first: Optional[np.ndarray] = None
        self.gamma_last: Optional[np.ndarray] = None
        self.counts: Optional[np.ndarray] = None

    # ------------------------------------------------------------- statistics
    def observe(self, posteriors, transition_counts, sequence_score) -> None:
        """One recognized sequence: posteriors [T, F], counts [V, W, 2]. A dead
        sequence (log Z = -inf) has no posterior and is skipped."""
        if transition_counts is None:
            raise ValueError("the silence accumulator needs transition counts")
        if sequence_score is None or not math.isfinite(sequence_score):
            return
        post = np.asarray(posteriors, dtype=np.float64)
        counts = np.asarray(transition_counts, dtype=np.float64)
        if len(post) == 0:
            return
        if self.counts is None:
            self.gamma_first = np.zeros(post.shape[1])
            self.gamma_last = np.zeros(post.shape[1])
            self.counts = np.zeros(counts.shape)
        if counts.shape != self.counts.shape or post.shape[1] != len(self.gamma_first):
            raise ValueError(f"counts {counts.shape} / posteriors {post.shape} do not match "
                             f"the accumulator's {self.counts.shape} / {self.gamma_first.shape}")
        self.num_utterances += 1
        self.gamma_first += post[0]
        self.gamma_last += post[-1]
        self.counts += counts

    def merge(self, other: "SilenceAccumulator") -> "SilenceAccumulator":
        if other.counts is None:
            return self
        if self.counts is None:
            self.gamma_first = other.gamma_first.copy()
            self.gamma_last = other.gamma_last.copy()
            self.counts = other.counts.copy()
        else:
            if other.counts.shape != self.counts.shape:
                raise ValueError(f"cannot merge counts of shape {other.counts.shape} into "
                                 f"{self.counts.shape}")
            self.gamma_first += other.gamma_first
            self.gamma_last += other.gamma_last
            self.counts += other.counts
        self.num_utterances += other.num_utterances
        return self

    def state_dict(self) -> Dict[str, Any]:
        return {"num_utterances": self.num_utterances, "gamma_first": self.gamma_first,
                "gamma_last": self.gamma_last, "counts": self.counts}

    def load_state_dict(self, state: Dict[str, Any]) -> "SilenceAccumulator":
        self.num_utterances = int(state["num_utterances"])
        for name in ("gamma_first", "gamma_last", "counts"):
            v = state[name]
            setattr(self, name, None if v is None else np.array(v, dtype=np.float64))
        return self

    # ------------------------------------------------------------- the M-step
    def silence_counts(self, model, symbols: Sequence[str]) -> Dict[str, float]:
        """SPEC.md 17.4's N_U, N_b, N_e, N_sil and N_occ for ``model``."""
        model = silence_model_of(model)
        f = list(symbols).index(model.symbol)
        S = model.speech.num_states
        out = {"N_U": float(self.num_utterances), "N_b": 0.0, "N_e": 0.0,
               "N_sil": 0.0, "N_occ": 0.0}
        if self.counts is None:
            return out
        V, W, _ = self.counts.shape
        if (V, W) != (len(symbols), model.num_states):
            raise ValueError(f"the counts are [{V}, {W}] but the model has "
                             f"[{len(symbols)}, {model.num_states}]")
        speech = np.arange(V) != f
        out["N_b"] = float(self.gamma_first[f])
        out["N_e"] = float(self.gamma_last[f])
        out["N_occ"] = float(self.counts[speech, S - 1, 1].sum())
        if model.trailing:
            out["N_sil"] = float(self.counts[speech, S, 1].sum())
        return out

    def _update(self, n: float, trials: float, previous: float) -> float:
        if trials < self.min_trials or trials <= 0.0:
            return previous
        m = self.prior_weight
        rate = (n + m * previous) / (trials + m)
        lo, hi = self.clamp
        return min(max(rate, lo), hi)

    def finalize(self, previous, symbols: Sequence[str]):
        """The updated :class:`..duration.OptionalSilence`: every part that is
        on gets its re-estimated rate, every part that is off stays off, and
        the speech model and the silence loop stay as they were."""
        import dataclasses

        model = silence_model_of(previous)
        n = self.silence_counts(model, symbols)
        changes = {}
        if model.begin is not None:
            changes["begin"] = self._update(n["N_b"], n["N_U"], model.begin)
        if model.end is not None:
            changes["end"] = self._update(n["N_e"], n["N_U"], model.end)
        if model.inside is not None:
            changes["inside"] = self._update(n["N_sil"] - n["N_e"], n["N_occ"] - n["N_U"],
                                             model.inside)
        return dataclasses.replace(model, **changes)

    def summary(self, previous, updated, symbols: Sequence[str]) -> Dict[str, Any]:
        """statistics.json keys: the counts, the posterior rates, and the
        model's rates before and after, for the parts that are on."""
        previous, updated = silence_model_of(previous), silence_model_of(updated)
        n = self.silence_counts(previous, symbols)
        out = {"silence_" + k: v for k, v in n.items()}
        trials = {"begin": (n["N_b"], n["N_U"]), "end": (n["N_e"], n["N_U"]),
                  "inside": (n["N_sil"] - n["N_e"], n["N_occ"] - n["N_U"])}
        for part, (num, den) in trials.items():
            if getattr(previous, part) is None:
                continue
            out[f"silence_{part}_posterior"] = num / den if den > 0 else float("nan")
            out[f"silence_{part}_previous"] = getattr(previous, part)
            out[f"silence_{part}"] = getattr(updated, part)
        if n["N_occ"] > 0:
            out["silence_per_100_phonemes"] = 100.0 * (n["N_b"] + n["N_sil"]) / n["N_occ"]
        return out

"""Duration models: a phoneme's duration distribution as an S-state block.

Runtime logic only -- no sisyphus -- next to :mod:`.backoff_fb_graph`. The
``backoff_fb`` op runs any block with four arcs per (phoneme, state) -- loop,
forward step, exit, entry -- with -inf for an absent arc (the op's SPEC.md
section 16). A :class:`DurationModel` says which arcs a phoneme's states have
and with which probabilities; the search then gets them as the op's
``PhonemeTopology`` tables (:meth:`DurationModel.tables`).

A model is a frozen dataclass of floats, tuples and strings: hashable by
sisyphus when a config passes it to ``BackoffFBSearch(duration_model=...)``,
usable as part of the graph cache key, and independent of the lexicon's symbol
order. The per-phoneme arrays exist only once the search knows its symbols
(:meth:`DurationModel.parameters`).

* :class:`LinearDuration` is the left-to-right topology every run used before:
  each state loops with p or moves on. Its tables are bitwise those of
  :func:`.backoff_fb_graph.build_topology`, which now takes them from here.
* :class:`HeadTailDuration`: states j < S-1 exit with the hazard h_j or move on
  and never loop; state S-1 loops with q or exits. Every duration below S gets
  its own probability and the tail is geometric; with tied emissions each
  duration has one state path, so this is an explicit-duration model up to S-1
  frames inside the frame-synchronous search. At S = 1 it is the linear
  topology with loop q.
* :class:`SavedDuration` loads a saved model from a directory, for a model that
  a job estimated (e.g. :meth:`HeadTailDuration.from_histogram` on an
  alignment).

Training (the slots and the M-step of the op's SPEC.md 16.9) is milestone G6;
:meth:`DurationModel.m_step` raises until then.
"""

from __future__ import annotations

__all__ = ["DurationModel", "LinearDuration", "HeadTailDuration", "SavedDuration",
           "DURATION_MANIFEST", "load_duration_model"]

import json
import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

NEG_INF = float("-inf")
ARCS = ("loop", "fwd", "exit", "entry")
DURATION_MANIFEST = "duration_model.json"


def _log(p: float) -> float:
    return NEG_INF if p == 0.0 else math.log(p)


def _log1m(p: float) -> float:
    # log1p(-p) rather than log(1 - p), as build_topology always did: exact at
    # the small-p end, and -inf at p = 1.
    return NEG_INF if p == 1.0 else math.log1p(-p)


class DurationModel(ABC):
    """A phoneme's duration distribution as an S-state block (the op's SPEC.md 16.1).

    Subclasses give the natural-log arc probabilities (:meth:`log_arc_probs`);
    this class turns them into the search's tables, the duration pmf and the
    mean, and saves and loads them.
    """

    num_states: int

    # ------------------------------------------------------------ subclass API
    @abstractmethod
    def log_arc_probs(self, symbols: Sequence[str]) -> Dict[str, np.ndarray]:
        """``{"loop", "fwd", "exit", "entry"}`` -> float64 [V, S] natural-log
        probabilities in ``symbols``' order, -inf for an absent arc, before
        any transition scale. ``fwd[:, S-1]`` is -inf."""

    @property
    @abstractmethod
    def linear_shape(self) -> bool:
        """Exits only from state S-1 and entries only into state 0 (the op's
        SPEC.md 16.5): the shape whose transition counts the op returns before
        its milestone G3."""

    @abstractmethod
    def parameters(self, symbols: Sequence[str]) -> Dict[str, np.ndarray]:
        """The model's parameters as arrays in ``symbols``' order, for saving
        and for the statistics."""

    # ------------------------------------------------------------ shared
    def tables(self, symbols: Sequence[str], transition_scale: float = 1.0,
               exit_offset=None, zero: bool = False) -> Dict[str, np.ndarray]:
        """The op's ``PhonemeTopology`` tables (SPEC.md 16.4) for ``symbols``.

        ``transition_scale`` multiplies every finite weight and leaves -inf
        alone: it down-weights a prior and must not reopen an arc the model
        forbids. ``exit_offset``, a float or one per symbol, is added to every
        finite exit after the scale; each phoneme occurrence takes exactly one
        exit, so it stays a price (or bonus) per phoneme. ``zero=True`` gives
        the model's arcs at weight 0, for per-frame transition scores that
        carry the whole transition model.
        """
        arcs = self.log_arc_probs(symbols)
        if zero:
            return {k: np.where(np.isfinite(v), 0.0, NEG_INF) for k, v in arcs.items()}
        out = {}
        for name in ARCS:
            w = np.array(arcs[name], dtype=np.float64)
            finite = np.isfinite(w)
            w[finite] = transition_scale * w[finite]
            out[name] = w
        if exit_offset is not None:
            V = len(symbols)
            offset = np.broadcast_to(np.asarray(exit_offset, dtype=np.float64), (V,))
            if not np.isfinite(offset).all():
                raise ValueError("the exit offset must be finite; forbid a phoneme in the LM instead")
            ex = out["exit"]
            finite = np.isfinite(ex)
            ex[finite] = (ex + offset[:, None])[finite]
        return out

    def pmf(self, symbols: Sequence[str], max_frames: int) -> np.ndarray:
        """float64 [V, max_frames]; column d-1 is P(duration = d) under the
        unscaled model, pi^T A^(d-1) e (the op's SPEC.md 16.1)."""
        arcs = self.log_arc_probs(symbols)
        out = np.zeros((len(symbols), max_frames))
        for a in range(len(symbols)):
            A = np.diag(np.exp(arcs["loop"][a])) + np.diag(np.exp(arcs["fwd"][a, :-1]), 1)
            v = np.exp(arcs["entry"][a])
            e = np.exp(arcs["exit"][a])
            for d in range(max_frames):
                out[a, d] = v @ e
                v = v @ A
        return out

    def mean_duration(self, symbols: Sequence[str]) -> np.ndarray:
        """float64 [V]: E[duration] = pi^T (I - A)^-1 1 per phoneme, which is
        the mean of :meth:`pmf` when the block is normalized."""
        arcs = self.log_arc_probs(symbols)
        S = self.num_states
        out = np.empty(len(symbols))
        for a in range(len(symbols)):
            A = np.diag(np.exp(arcs["loop"][a])) + np.diag(np.exp(arcs["fwd"][a, :-1]), 1)
            out[a] = np.exp(arcs["entry"][a]) @ np.linalg.solve(np.eye(S) - A, np.ones(S))
        return out

    def save(self, directory: str, symbols: Sequence[str]) -> None:
        """A manifest with the class, the description and the parameters as
        arrays for ``symbols`` (which :func:`load_duration_model` reads back)."""
        os.makedirs(directory, exist_ok=True)
        manifest = {
            "class": type(self).__name__,
            "num_states": self.num_states,
            "description": _describe(self),
            "symbols": list(symbols),
            "parameters": {k: np.asarray(v).tolist() for k, v in self.parameters(symbols).items()},
            "mean_duration": self.mean_duration(symbols).tolist(),
        }
        tmp = os.path.join(directory, DURATION_MANIFEST + ".tmp")
        with open(tmp, "w") as f:
            json.dump(manifest, f, indent=1)
        os.replace(tmp, os.path.join(directory, DURATION_MANIFEST))

    def slots(self):
        raise NotImplementedError(
            "training a duration model is milestone G6 (the op's SPEC.md 16.9)")

    def m_step(self, *args, **kwargs):
        raise NotImplementedError(
            "training a duration model is milestone G6 (the op's SPEC.md 16.9)")


def _describe(model) -> Dict[str, Any]:
    return {f.name: getattr(model, f.name) for f in fields(model)}


def _check_probability(name: str, p: float, upper_open: bool) -> None:
    ok = 0.0 <= p < 1.0 if upper_open else 0.0 <= p <= 1.0
    if not ok:
        interval = "[0, 1)" if upper_open else "[0, 1]"
        raise ValueError(f"{name} must be in {interval}, got {p}")


# ==================================================================== linear
@dataclass(frozen=True)
class LinearDuration(DurationModel):
    """The left-to-right topology: every state loops with p or moves on, the
    last one by exiting the phoneme. A phoneme's duration is negative binomial
    with r = S and mean S / (1 - p), at least S frames.

    p comes from ``loop_probability`` for every symbol and
    ``silence_loop_probability`` (default: the same) for ``silence_symbol``,
    or from ``loop_table``, ``[V][S]`` probabilities in the lexicon's symbol
    order. Pass the scalars or the table, not both. p = 0 forbids the loop.
    """

    num_states: int = 1
    loop_probability: Optional[float] = None
    silence_loop_probability: Optional[float] = None
    silence_symbol: str = "<SIL>"
    loop_table: Optional[Tuple[Tuple[float, ...], ...]] = None

    def __post_init__(self):
        if self.num_states < 1:
            raise ValueError(f"num_states must be >= 1, got {self.num_states}")
        if self.loop_table is not None:
            if self.loop_probability is not None or self.silence_loop_probability is not None:
                raise ValueError(
                    "a loop table replaces loop_probability and silence_loop_probability; "
                    "pass the table or the scalars, not both")
        elif self.loop_probability is None:
            raise TypeError("LinearDuration needs loop_probability or a loop_table")

    @property
    def linear_shape(self) -> bool:
        return True

    def loop_probabilities(self, symbols: Sequence[str]) -> np.ndarray:
        """float64 [V, S], as build_topology fills it."""
        V, S = len(symbols), self.num_states
        if self.loop_table is not None:
            table = np.asarray(self.loop_table, dtype=np.float64)
            if table.shape != (V, S):
                raise ValueError(f"loop table has shape {table.shape}, expected ({V}, {S}): "
                                 f"one row per symbol, one column per state")
            return table
        silence = (self.loop_probability if self.silence_loop_probability is None
                   else self.silence_loop_probability)
        return np.array(
            [[silence if sym == self.silence_symbol else self.loop_probability] * S
             for sym in symbols], dtype=np.float64).reshape(V, S)

    def parameters(self, symbols):
        return {"loop_probabilities": self.loop_probabilities(symbols)}

    def log_arc_probs(self, symbols):
        table = self.loop_probabilities(symbols)
        V, S = table.shape
        loop = np.empty((V, S))
        fwd = np.full((V, S), NEG_INF)
        exit_ = np.full((V, S), NEG_INF)
        entry = np.full((V, S), NEG_INF)
        entry[:, 0] = 0.0
        for a in range(V):
            for j in range(S):
                p = float(table[a, j])
                _check_probability("loop probability", p, upper_open=True)
                loop[a, j] = _log(p)
                leave = _log1m(p)
                if j < S - 1:
                    fwd[a, j] = leave
                else:
                    exit_[a, j] = leave
        return {"loop": loop, "fwd": fwd, "exit": exit_, "entry": entry}


# ================================================================= head-tail
@dataclass(frozen=True)
class HeadTailDuration(DurationModel):
    """States j < S-1 exit with the hazard h_j or move on, and have no loop;
    state S-1 loops with ``tail_loop`` q or exits (the op's SPEC.md 16.1)::

        P(d) = h_{d-1} prod_{i < d-1} (1 - h_i)                  d < S
        P(d) = prod_{i < S-1} (1 - h_i) * q^(d-S) * (1 - q)       d >= S

    ``hazards`` (S-1 values) and ``tail_loop`` apply to every symbol;
    ``per_symbol``, ``((symbol, hazards, tail_loop), ...)``, overrides them
    for the symbols it names (e.g. silence, or a model estimated per
    phoneme). h in [0, 1] (h_j = 0 forbids lasting j+1 frames, h_j = 1 ends
    every occurrence there), q in [0, 1).
    """

    num_states: int
    hazards: Tuple[float, ...] = ()
    tail_loop: float = 0.5
    per_symbol: Tuple[Tuple[str, Tuple[float, ...], float], ...] = ()

    def __post_init__(self):
        if self.num_states < 1:
            raise ValueError(f"num_states must be >= 1, got {self.num_states}")
        rows = [("every symbol", self.hazards, self.tail_loop)] + list(self.per_symbol)
        for who, h, q in rows:
            if len(h) != self.num_states - 1:
                raise ValueError(f"{who}: {len(h)} hazards for num_states={self.num_states}, "
                                 f"expected {self.num_states - 1}")
            for x in h:
                _check_probability(f"{who}: hazard", float(x), upper_open=False)
            _check_probability(f"{who}: tail_loop", float(q), upper_open=True)
        names = [s for s, _, _ in self.per_symbol]
        if len(set(names)) != len(names):
            raise ValueError(f"per_symbol names a symbol twice: {names}")

    @property
    def linear_shape(self) -> bool:
        return self.num_states == 1

    def parameters(self, symbols):
        known = set(symbols)
        unknown = sorted(s for s, _, _ in self.per_symbol if s not in known)
        if unknown:
            raise ValueError(f"per_symbol names symbols the lexicon does not have: {unknown}")
        override = {s: (h, q) for s, h, q in self.per_symbol}
        h = np.array([override.get(s, (self.hazards, self.tail_loop))[0] for s in symbols],
                     dtype=np.float64).reshape(len(symbols), self.num_states - 1)
        q = np.array([override.get(s, (self.hazards, self.tail_loop))[1] for s in symbols],
                     dtype=np.float64)
        return {"hazards": h, "tail_loop": q}

    def log_arc_probs(self, symbols):
        p = self.parameters(symbols)
        h, q = p["hazards"], p["tail_loop"]
        V, S = len(symbols), self.num_states
        loop = np.full((V, S), NEG_INF)
        fwd = np.full((V, S), NEG_INF)
        exit_ = np.full((V, S), NEG_INF)
        entry = np.full((V, S), NEG_INF)
        entry[:, 0] = 0.0
        for a in range(V):
            for j in range(S - 1):
                exit_[a, j] = _log(float(h[a, j]))
                fwd[a, j] = _log1m(float(h[a, j]))
            loop[a, S - 1] = _log(float(q[a]))
            exit_[a, S - 1] = _log1m(float(q[a]))
        return {"loop": loop, "fwd": fwd, "exit": exit_, "entry": entry}

    @staticmethod
    def split_score(hazards: Sequence[float], tail_loop: float) -> float:
        """What splitting a segment of at least S frames into two such segments
        changes in the unscaled duration score:

            sum_j ln(1 - h_j) + ln(1 - q) - S ln q,   S = len(hazards) + 1

        Over a sequence the tail frames contribute ln q each whatever the
        segmentation, so this is the model's exit bonus per phoneme: positive
        favours more phonemes. For the linear topology with loop p it is
        S ln((1 - p) / p). The transition scale multiplies it."""
        S = len(hazards) + 1
        return (sum(math.log1p(-float(h)) for h in hazards) + math.log1p(-float(tail_loop))
                - S * math.log(float(tail_loop)))

    @classmethod
    def tail_loop_for(cls, hazards: Sequence[float], split_score: float) -> float:
        """The tail loop q at which :meth:`split_score` is ``split_score``. It
        falls strictly in q on (0, 1), so q is unique; bisection in log q."""
        lo, hi = math.log(1e-15), math.log1p(-1e-15)
        if not cls.split_score(hazards, math.exp(hi)) <= split_score <= cls.split_score(
                hazards, math.exp(lo)):
            raise ValueError(f"no tail loop in (1e-15, 1 - 1e-15) gives a split score of "
                             f"{split_score} with hazards {tuple(hazards)}")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if cls.split_score(hazards, math.exp(mid)) > split_score:
                lo = mid
            else:
                hi = mid
        return math.exp(0.5 * (lo + hi))

    def with_split_scores(self, targets: Mapping[str, float]) -> "HeadTailDuration":
        """The same hazards, with each tail loop set so that the block's
        :meth:`split_score` is ``targets[symbol]`` for the per-symbol rows it
        names and ``targets["*"]`` for the shared block and every other row.
        Still a normalized duration distribution: the exit bonus of a linear
        topology, expressed in probabilities."""
        if "*" not in targets:
            raise ValueError("targets needs a '*' entry for the shared block")
        unknown = sorted(set(targets) - {"*"} - {s for s, _, _ in self.per_symbol})
        if unknown:
            raise ValueError(f"targets names symbols without a row of their own: {unknown}")
        rows = tuple((s, h, self.tail_loop_for(h, targets.get(s, targets["*"])))
                     for s, h, _ in self.per_symbol)
        return HeadTailDuration(num_states=self.num_states, hazards=self.hazards,
                                tail_loop=self.tail_loop_for(self.hazards, targets["*"]),
                                per_symbol=rows)

    @classmethod
    def from_histogram(cls, durations: Mapping[str, Sequence[int]], num_states: int,
                       tying: str = "phoneme", min_count: int = 1,
                       untied: Sequence[str] = ()) -> "HeadTailDuration":
        """The maximum-likelihood block for observed durations, e.g. an
        alignment's segment lengths by symbol (the op's SPEC.md 16.11):

            h_j = n(d = j+1) / n(d >= j+1),   q = 1 - 1 / mean(d - S + 1 | d >= S)

        so that P(d) is the empirical frequency of d for every d < S, and the
        tail's mean is the empirical mean of the durations of at least S
        frames. ``tying="global"`` pools every symbol into ``hazards`` /
        ``tail_loop``; ``"phoneme"`` estimates each symbol on its own and
        falls back to the pooled value wherever a symbol has fewer than
        ``min_count`` durations reaching that state. ``untied`` names symbols
        estimated on their own under ``tying="global"`` and left out of the
        pool, e.g. ``("<SIL>",)`` for one speech estimate beside silence's.
        """
        if tying not in ("global", "phoneme"):
            raise ValueError(f"tying must be 'global' or 'phoneme', got {tying!r}")
        S = num_states
        untied = tuple(untied)
        if untied and tying != "global":
            raise ValueError("untied symbols only make sense with tying='global'")
        missing = sorted(set(untied) - set(durations))
        if missing:
            raise ValueError(f"untied symbols without durations: {missing}")
        pool = [np.asarray(d, dtype=np.int64) for s, d in durations.items() if s not in untied]
        pooled = np.concatenate(pool) if pool else np.zeros(0, dtype=np.int64)
        if pooled.size == 0 or pooled.min() < 1:
            raise ValueError("durations must be non-empty and at least one frame each")
        g_h, g_q = _head_tail_mle(pooled, S, None, None, min_count=1)
        if tying == "global":
            rows = []
            for sym in untied:
                d = np.asarray(durations[sym], dtype=np.int64)
                if d.size == 0 or d.min() < 1:
                    raise ValueError(f"durations of {sym!r} must be non-empty and positive")
                h, q = _head_tail_mle(d, S, g_h, g_q, min_count)
                rows.append((sym, tuple(h), q))
            return cls(num_states=S, hazards=tuple(g_h), tail_loop=g_q, per_symbol=tuple(rows))
        rows = []
        for sym in sorted(durations):
            d = np.asarray(durations[sym], dtype=np.int64)
            h, q = _head_tail_mle(d, S, g_h, g_q, min_count)
            rows.append((sym, tuple(h), q))
        return cls(num_states=S, hazards=tuple(g_h), tail_loop=g_q, per_symbol=tuple(rows))


def _head_tail_mle(d, S, fallback_h, fallback_q, min_count):
    h = []
    for j in range(S - 1):
        reach = int((d >= j + 1).sum())
        if reach < min_count:
            h.append(float(fallback_h[j]))
        else:
            h.append(float((d == j + 1).sum()) / reach)
    tail = d[d >= S]
    if tail.size < min_count:
        q = float(fallback_q)
    else:
        q = 1.0 - 1.0 / float((tail - S + 1).mean())
    return h, q


# ===================================================================== saved
@dataclass(frozen=True)
class SavedDuration(DurationModel):
    """A model saved by :meth:`DurationModel.save` -- typically one a job
    estimated -- read from ``model_dir`` when the search starts. ``num_states``
    is stated here because the search needs it before it reads the file; it
    must match."""

    model_dir: Any
    num_states: int

    def _model(self) -> DurationModel:
        model, _ = load_duration_model(str(self.model_dir))
        if model.num_states != self.num_states:
            raise ValueError(f"{self.model_dir} holds a model with {model.num_states} states, "
                             f"not {self.num_states}")
        return model

    @property
    def linear_shape(self) -> bool:
        return self._model().linear_shape

    def parameters(self, symbols):
        return self._model().parameters(symbols)

    def log_arc_probs(self, symbols):
        return self._model().log_arc_probs(symbols)


_CLASSES = {c.__name__: c for c in (LinearDuration, HeadTailDuration)}


def load_duration_model(directory: str) -> Tuple[DurationModel, List[str]]:
    """-> (model, the symbols it was saved for). The model is rebuilt from its
    description, so it is the same object that was saved."""
    with open(os.path.join(directory, DURATION_MANIFEST)) as f:
        manifest = json.load(f)
    cls = _CLASSES.get(manifest["class"])
    if cls is None:
        raise ValueError(f"{directory}: unknown duration model class {manifest['class']!r}")
    desc = manifest["description"]
    if cls is HeadTailDuration:
        desc = dict(desc, hazards=tuple(desc["hazards"]),
                    per_symbol=tuple((s, tuple(h), q) for s, h, q in desc["per_symbol"]))
    if cls is LinearDuration and desc.get("loop_table") is not None:
        desc = dict(desc, loop_table=tuple(tuple(r) for r in desc["loop_table"]))
    return cls(**desc), list(manifest["symbols"])

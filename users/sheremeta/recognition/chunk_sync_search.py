import math
from dataclasses import dataclass
from typing import Any, Generic, Hashable, List, Optional, Tuple, Union

import torch

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.nn_rf.compiled_step import CompiledParts
from i6_experiments.users.sheremeta.nn_rf.graph_step import GraphRecorder, assign
from i6_experiments.users.sheremeta.recognition.ctc_prefix_scorer import CtcPrefixScorer, CtcState
from i6_experiments.users.sheremeta.recognition.decoder_protocol import SearchView, StateT
from i6_experiments.users.sheremeta.recognition.search import (
    initial_scores,
    largest,
    order_beams,
    recombine_candidates,
    recombine_extensions,
    top_k_nd,
    write_at,
)

# the capacity for output labels grows by this number whenever an output label sequence no longer fits
_LABEL_BLOCK = 64


@dataclass(frozen=True)
class JointCtcDecoding:
    """
    The options of joint CTC decoding in :func:`chunk_sync_search`.

    :param scorer: computes the CTC scores of the hypotheses. It needs the same encoder frames as the label scorer.
    :param scale: the positive factor of the CTC score in the joint score. The factor of the model score is 1.
    :param lookahead_frames: the number of encoder frames after the current chunk that the CTC prefix scores cover. With
        None they cover all frames of the utterance.
    :param extension_factor: the search computes the joint scores of this many times ``beam_size`` extensions
    """

    scorer: CtcPrefixScorer
    scale: float
    lookahead_frames: Optional[int] = None
    extension_factor: int = 4

    def __post_init__(self):
        assert self.scale > 0.0, self.scale
        assert self.lookahead_frames is None or self.lookahead_frames >= 0, self.lookahead_frames
        assert self.extension_factor >= 1, self.extension_factor

    def num_frames(self, chunk: Tensor, *, chunk_size: int) -> Tensor:
        """
        :param chunk: [batch...] the current chunk of every utterance
        :param chunk_size: the number of encoder frames per chunk
        :return: [batch...] the number of encoder frames that the CTC prefix scores cover in this chunk
        """
        if self.lookahead_frames is None:
            return self.scorer.lengths

        return rf.clip_by_value(self.scorer.lengths, clip_value_max=(chunk + 1) * chunk_size + self.lookahead_frames)


@dataclass(frozen=True)
class ChunkSyncResult:
    """
    The n-best list of :func:`chunk_sync_search` for every utterance with the best hypothesis first.

    :param labels: [batch..., beam, labels] the output label sequences padded with 0
    :param lengths: [batch..., beam] the lengths
    :param scores: [batch..., beam] the scores with -inf for an entry without a hypothesis. With joint CTC decoding they
        are the joint scores. The joint score is the model score plus the scaled logarithm of the CTC posterior.
    :param model_scores: [batch..., beam] the model scores. Without joint CTC decoding they are the same as ``scores``.
    :param ctc_scores: [batch..., beam] the logarithms of the CTC posteriors. It is None without joint CTC decoding.
    :param cap_hits: [batch...] the number of chunks in which a hypothesis reached the output label cap and had to
        close. A hypothesis that the search drops later counts too. With 0 every larger output label cap gives the same
        n-best list.
    :param beam_dim: the hypotheses of an utterance
    :param labels_dim: the positions of the output labels
    """

    labels: Tensor
    lengths: Tensor
    scores: Tensor
    model_scores: Tensor
    ctc_scores: Optional[Tensor]
    cap_hits: Tensor
    beam_dim: Dim
    labels_dim: Dim


class _Loop(Generic[StateT]):
    """
    Base class of the two loops of :func:`chunk_sync_search`. It holds the output label sequence, its length and the
    decoder state of every hypothesis. With joint CTC decoding it also holds the CTC state. A subclass adds the model
    scores. All these tensors together are the search state.

    The dim for the hypotheses of an utterance has a fixed size. A slot is one entry of this dim.

    A subclass splits its loop into loop functions that can be compiled and recorded (see :meth:`runner`). A loop
    function computes its results from the search state and then updates the tensors of this state in place. It never
    replaces a tensor by a new one because a recorded loop function always uses the memory addresses of its recording.
    """

    def __init__(
        self,
        view: SearchView[StateT],
        *,
        num_slots: int,
        beam_size: int,
        recombination: str,
        joint_ctc: Optional[JointCtcDecoding],
        num_delay_chunks: int,
        num_symbols: Optional[int],
    ):
        """
        :param view: the label scorer
        :param num_slots: the number of slots per utterance
        :param beam_size: the number of hypotheses that a list keeps (see :func:`chunk_sync_search`)
        :param recombination: "none", "max" or "sum"
        :param joint_ctc: the options of joint CTC decoding. With None the hypotheses have only model scores.
        :param num_delay_chunks: the number of chunks at the start of every utterance in which the forced delay allows
            no output label
        :param num_symbols: the number of alignment labels per hypothesis that the search state has capacity for. With
            the monotonic topology the blank or the EOC label does not count. With None the capacity starts small and
            grows with the hypotheses (see :meth:`make_room`).
        """
        self.view = view
        self.beam_size = beam_size
        self.recombination = recombination
        self.joint_ctc = joint_ctc
        self.num_delay_chunks = num_delay_chunks

        num_chunks, device = view.num_chunks, view.num_chunks.device
        self.slots_dim = Dim(num_slots, name="slots")
        self.labels_dim = Dim(_LABEL_BLOCK if num_symbols is None else num_symbols, name="labels")
        slots_dims = [*view.batch_dims, self.slots_dim]

        # whether an alignment label is the blank or the EOC label
        self.closes = rf.compare(rf.range_over_dim(view.vocab_dim, device=device), "==", view.close_id)

        # the output label sequence, its length and the decoder state for every slot
        # an output label sequence is padded with 0
        self.labels = rf.zeros([*slots_dims, self.labels_dim], dtype="int32", device=device, sparse_dim=view.vocab_dim)
        self.lengths = rf.zeros(slots_dims, dtype="int32", device=device)
        self.state = view.start(self.slots_dim, num_symbols=num_symbols)

        self.ctc_state: Optional[CtcState] = None
        if joint_ctc is not None:
            num_ctc_frames = joint_ctc.scorer.num_frames_dim.dimension
            assert num_ctc_frames == view.num_frames + 1, "the CTC head and the label scorer have different frames"
            self.ctc_state = joint_ctc.scorer.start(slots_dims)

        # the index of the last chunk of every utterance (0 for an utterance without chunks)
        # the index of the current chunk (-1 before the first one)
        self.last_chunk = rf.clip_by_value(num_chunks - 1, clip_value_min=0)
        self.index = rf.full(dims=(), fill_value=-1, dtype=num_chunks.dtype, device=device)

    @property
    def program(self) -> Hashable:
        """
        :return: a key of the settings that the operations of the loop functions depend on. Loops with the same key and
            the same tensor sizes share their compiled loop functions (see ``CompiledParts``).
        """
        ctc, ctc_options = self.joint_ctc, None
        if ctc is not None:
            covered = self.view.chunk_size, ctc.lookahead_frames
            ctc_options = ctc.scorer.blank_id, ctc.scale, ctc.extension_factor, covered

        return self.view.program, self.beam_size, self.recombination, self.num_delay_chunks, ctc_options

    def tensors(self) -> List[torch.Tensor]:
        """
        :return: all tensors that the loop functions read or update. The tensors that a loop function makes itself are
            left out.
        """
        holders: List[Any] = [self]
        if self.joint_ctc is not None:
            holders += [self.joint_ctc.scorer, self.ctc_state]

        found: List[torch.Tensor] = []
        for holder in holders:
            for value in vars(holder).values():
                if isinstance(value, Tensor):
                    assert isinstance(value.raw_tensor, torch.Tensor)
                    found.append(value.raw_tensor)

        return [*found, *self.view.tensors(self.state)]

    def runner(self, *, record: bool, compiled: bool) -> Union[GraphRecorder, CompiledParts]:
        """
        :param record: whether to record the loop functions into CUDA graphs
        :param compiled: whether to compile the loop functions
        :return: the object that runs the loop functions
        """
        # made after the search state because it empties the memory cache that the state is allocated from
        recorder = GraphRecorder(record=record)

        return CompiledParts(self.tensors, program=self.program, recorder=recorder) if compiled else recorder

    def make_room(self, *, longest: int = 0, closes: bool = False) -> bool:
        """
        Raises the capacity of the search state if the next alignment label does not fit. The search calls this between
        two loop functions.

        :param longest: an upper bound for the lengths of the output label sequences with the next alignment label. It
            is 0 if no hypothesis gets an output label.
        :param closes: whether the hypotheses close their chunk next (see :meth:`SearchView.close`)
        :return: whether a tensor was replaced by a larger one. The runner then has to forget the old tensors.
        """
        assert self.labels_dim.dimension is not None
        grows = longest > self.labels_dim.dimension
        if grows:
            self.labels, (self.labels_dim,) = rf.pad(
                self.labels, axes=[self.labels_dim], padding=[(0, _LABEL_BLOCK)], value=0
            )

        old, self.state = self.state, self.view.with_room(self.state, closes=closes)
        return grows or self.state is not old

    def _with_forced_delay(self, cand: Tensor, index: Tensor) -> Tensor:
        """
        Allows only the blank or the EOC label in the chunks of the forced delay.

        :param cand: [batch..., hyps, vocab] the model scores of all extensions
        :param index: [] the index of the current chunk
        :return: [batch..., hyps, vocab] the same scores with -inf for every extension that is not allowed
        """
        if self.num_delay_chunks == 0:
            return cand

        allowed = rf.logical_or(self.closes, rf.compare(index, ">=", self.num_delay_chunks))
        return rf.where(allowed, cand, float("-inf"))

    def _best_extensions(
        self, cand: Tensor, chunk: Tensor, ctc_state: Optional[CtcState], *, hyps_dim: Dim, k_dim: Dim
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Picks the best extensions of the hypotheses by one alignment label.

        With joint CTC decoding an extension only counts if the frames that the CTC prefix scores cover have a CTC
        alignment with its output labels. The search first selects ``extension_factor`` times ``beam_size`` extensions
        by their model score plus the scaled CTC prefix score of their parent. It then computes the joint scores of
        these extensions and picks the best ones.

        :param cand: [batch..., hyps, vocab] the model scores of all extensions
        :param chunk: [batch...] the current chunk of every utterance
        :param ctc_state: the CTC state of the hypotheses. It is None without joint CTC decoding.
        :param hyps_dim: the hypotheses
        :param k_dim: the picked extensions
        :return: [batch..., k] the joint scores with the best one first, the model scores, the parents and the alignment
            labels. Both scores are -inf for an entry without an extension. Without joint CTC decoding the joint scores
            are the model scores.
        """
        vocab_dim = self.view.vocab_dim
        if self.joint_ctc is None or ctc_state is None:
            scores, indices, _ = rf.top_k(cand, axis=[hyps_dim, vocab_dim], k_dim=k_dim)
            assert isinstance(indices, (list, tuple)), "top_k over two axes gives an index per axis"
            parent, label = indices
            return scores, scores, parent, label

        # an extension by an alignment label that is no output label always counts
        scorer, scale = self.joint_ctc.scorer, self.joint_ctc.scale
        num_frames = self.joint_ctc.num_frames(chunk, chunk_size=self.view.chunk_size)
        fits = scorer.fits(ctc_state, num_frames, vocab_dim=vocab_dim)
        cand = rf.where(rf.logical_or(fits, rf.logical_not(self.view.extends)), cand, float("-inf"))

        # select the extensions that get a joint score
        assert hyps_dim.dimension is not None and vocab_dim.dimension is not None
        num_selected = min(self.joint_ctc.extension_factor * self.beam_size, hyps_dim.dimension * vocab_dim.dimension)
        with_parent = cand + scale * scorer.scores(ctc_state, num_frames)
        _, (parent, label), selected_dim = top_k_nd(with_parent, axes=[hyps_dim, vocab_dim], k=num_selected)

        # pick the best joint scores
        extends = rf.gather(self.view.extends, indices=label, axis=vocab_dim)
        ctc_scores = scorer.extension_scores(ctc_state.select(parent), label, num_frames, extends=extends)
        scores = rf.gather(rf.gather(cand, indices=label, axis=vocab_dim), indices=parent, axis=hyps_dim)
        joint, order, _ = rf.top_k(scores + scale * ctc_scores, axis=selected_dim, k_dim=k_dim)
        assert isinstance(order, Tensor), "top_k over one axis gives one index"
        scores, parent, label = [
            rf.gather(value, indices=order, axis=selected_dim) for value in (scores, parent, label)
        ]

        return joint, scores, parent, label

    def _final_scores(self, scores: Tensor, ctc_state: Optional[CtcState]) -> Tuple[Tensor, Optional[Tensor]]:
        """
        :param scores: [batch..., hyps] the model scores of hypotheses after their last alignment label
        :param ctc_state: their CTC state. It is None without joint CTC decoding.
        :return: [batch..., hyps] the final scores and the logarithms of the CTC posteriors. With joint CTC decoding the
            final scores are joint scores with the CTC posterior in place of the CTC prefix score. Without it they are
            the model scores and the second value is None.
        """
        if self.joint_ctc is None or ctc_state is None:
            return scores, None

        ctc_scores = self.joint_ctc.scorer.log_posteriors(ctc_state)
        return scores + self.joint_ctc.scale * ctc_scores, ctc_scores


class _ChunkLoop(_Loop[StateT]):
    """
    The loop for models with the monotonic topology.

    The first half of the slots holds the closed hypotheses of the chunk and the second half holds the open ones. The
    closed hypotheses of a chunk are the open ones of the next chunk. :meth:`leave` therefore copies them into the
    second half. The model only runs on the second half.
    """

    def __init__(
        self,
        view: SearchView[StateT],
        *,
        beam_size: int,
        max_labels_per_chunk: int,
        two_lists: bool,
        recombination: str,
        margin: float,
        joint_ctc: Optional[JointCtcDecoding],
        num_delay_chunks: int,
        num_symbols: Optional[int],
    ):
        """
        :param view: the label scorer
        :param beam_size: the number of hypotheses that a list keeps
        :param max_labels_per_chunk: the output label cap
        :param two_lists: whether the closed and the open hypotheses have a list each
        :param recombination: "none", "max" or "sum"
        :param margin: the logarithm of the tolerance with sum recombination and 0 otherwise. The expansion of a chunk
            goes on while the score of the open hypotheses is at least that of the worst closed one plus this value.
        :param joint_ctc: the options of joint CTC decoding. With None the hypotheses have only model scores.
        :param num_delay_chunks: the number of chunks at the start of every utterance in which the forced delay allows
            no output label
        :param num_symbols: the number of alignment labels per hypothesis that the search state has capacity for. The
            blank or the EOC label does not count. With None the capacity starts small.
        """
        super().__init__(
            view,
            num_slots=2 * beam_size,
            beam_size=beam_size,
            recombination=recombination,
            joint_ctc=joint_ctc,
            num_delay_chunks=num_delay_chunks,
            num_symbols=num_symbols,
        )
        self.max_labels_per_chunk = max_labels_per_chunk
        self.two_lists = two_lists
        self.margin = margin

        batch_dims, num_chunks, device = list(view.batch_dims), view.num_chunks, view.num_chunks.device
        self.closed_dim, self.open_dim = Dim(beam_size, name="closed"), Dim(beam_size, name="open")
        closed_dims, open_dims = [[*batch_dims, dim] for dim in (self.closed_dim, self.open_dim)]

        # the current chunk of every utterance and whether the utterance is unfinished
        self.chunk = rf.zeros(batch_dims, dtype=num_chunks.dtype, device=device)
        self.active = rf.zeros(batch_dims, dtype="bool", device=device)

        # the number of alignment labels that the open hypotheses already have in the chunk
        # the number of chunks in which a hypothesis reached the output label cap
        self.step = rf.zeros((), dtype="int32", device=device)
        self.cap_hits = rf.zeros(batch_dims, dtype="int32", device=device)

        # the model scores at the start of the chunk and those of the open and the closed hypotheses in it
        # closed_best is the best model score among the hypotheses that were recombined into a closed one
        self.scores = rf.zeros(open_dims, dtype="float32", device=device)
        self.open_scores = rf.zeros(open_dims, dtype="float32", device=device)
        self.closed_scores = rf.zeros(closed_dims, dtype="float32", device=device)
        self.closed_best = rf.zeros(closed_dims, dtype="float32", device=device)
        assign(self.scores, initial_scores(batch_dims, self.open_dim, device=device))

        # the slots of the closed hypotheses and those of the open ones
        self.closed_half, self.open_half = rf.split(
            rf.range_over_dim(self.slots_dim, dtype="int64", device=device),
            axis=self.slots_dim,
            out_dims=[self.closed_dim, self.open_dim],
        )

        # what score() picks for extend() and leave()
        # the slots of the picked hypotheses and the next alignment label of the open ones
        # an upper bound for the lengths of the open ones with this label
        self.closed_slots = rf.zeros(closed_dims, dtype="int64", device=device, sparse_dim=self.slots_dim)
        self.open_slots = rf.zeros(open_dims, dtype="int64", device=device, sparse_dim=self.slots_dim)
        self.label = rf.zeros(open_dims, dtype="int32", device=device, sparse_dim=view.vocab_dim)
        self.longest = rf.zeros((), dtype="int32", device=device)

    @property
    def program(self) -> Hashable:
        return super().program, self.max_labels_per_chunk, self.two_lists, self.margin

    def _moved(self, slots: Tensor, half: Tensor) -> Tuple[Tensor, Tensor, StateT, Optional[CtcState]]:
        """
        Reads the hypotheses that go into one half of the slots. A finished utterance keeps those it already has there.

        :param slots: [batch..., half] the slots that the hypotheses are in now
        :param half: [half] the slots that they go into
        :return: the output label sequences, their lengths, the decoder state and the CTC state if there is one
        """
        slots = rf.where(self.active, slots, half)
        labels = rf.gather(self.labels, indices=slots, axis=self.slots_dim)
        lengths = rf.gather(self.lengths, indices=slots, axis=self.slots_dim)
        ctc_state = None if self.ctc_state is None else self.ctc_state.select(slots)
        return labels, lengths, self.view.select(self.state, slots), ctc_state

    def _write(
        self, half: Tensor, labels: Tensor, lengths: Tensor, state: StateT, ctc_state: Optional[CtcState]
    ) -> None:
        """
        Writes hypotheses into one half of the slots.

        :param half: [half] the slots of this half
        :param labels: [batch..., half, labels] the output label sequences
        :param lengths: [batch..., half] their lengths
        :param state: the decoder state
        :param ctc_state: the CTC state. It is None without joint CTC decoding.
        """
        assign(self.labels, labels, indices=half)
        assign(self.lengths, lengths, indices=half)
        self.view.assign(self.state, state, slots=half)
        if self.ctc_state is not None and ctc_state is not None:
            self.ctc_state.assign(ctc_state, slots=half)

    def _closed_joint(self, scores: Tensor) -> Tensor:
        """
        :param scores: [batch..., slots] the model scores of all hypotheses with their current chunk closed
        :return: [batch..., slots] the scores that the closed hypotheses compete by. With joint CTC decoding they are
            joint scores. In the last chunk of an utterance they are the final scores (see :meth:`_final_scores`).
        """
        if self.joint_ctc is None or self.ctc_state is None:
            return scores

        num_frames = self.joint_ctc.num_frames(self.chunk, chunk_size=self.view.chunk_size)
        joint = scores + self.joint_ctc.scale * self.joint_ctc.scorer.scores(self.ctc_state, num_frames)
        final, _ = self._final_scores(scores, self.ctc_state)
        is_last = rf.compare(self.chunk, "==", self.last_chunk)
        return rf.where(is_last, final, joint)

    def _one_list(self, closed: Tensor, opened: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Keeps the best ``beam_size`` hypotheses among the closed and the open ones together.

        :param closed: [batch..., closed] the scores of the closed hypotheses
        :param opened: [batch..., open] the scores of the open hypotheses
        :return: both scores with -inf for every hypothesis that is not kept
        """
        scores, dim = rf.concat((closed, self.closed_dim), (opened, self.open_dim))
        scores = rf.where(rf.top_k_mask(scores, axis=dim, k=self.beam_size), scores, float("-inf"))
        closed, opened = rf.split(scores, axis=dim, out_dims=[self.closed_dim, self.open_dim])
        return closed, opened

    def enter(self) -> None:
        """Starts the next chunk of every utterance. Its open hypotheses are the closed ones of the chunk before."""
        index = self.index + 1
        active = rf.compare(self.view.num_chunks, ">", index)
        chunk = rf.clip_by_value(self.last_chunk, clip_value_max=index)
        opened = self.view.select(self.state, self.open_half)
        state = self.view.enter_chunk(opened, chunk, active)

        assign(self.index, index)
        assign(self.active, active)
        assign(self.chunk, chunk)
        if state is not opened:
            self.view.assign(self.state, state, slots=self.open_half)
        assign(self.step, 0)
        assign(self.open_scores, self.scores)
        assign(self.closed_scores, float("-inf"))
        assign(self.closed_best, float("-inf"))

    def score(self) -> None:
        """
        Scores the next alignment label of every open hypothesis and picks the best closed hypotheses and the best open
        ones. An open hypothesis that closes now competes with those that closed earlier in the chunk. This does not
        change the output label sequences, the decoder state or the CTC state.
        """
        closed_dim, open_dim, slots_dim, vocab_dim = self.closed_dim, self.open_dim, self.slots_dim, self.view.vocab_dim
        cand = self.open_scores + self.view.log_probs(self.view.select(self.state, self.open_half), self.chunk)
        cand = self._with_forced_delay(cand, self.index)

        # close every open hypothesis and pick the best closed ones
        closing = rf.gather(cand, indices=self.view.close_id, axis=vocab_dim)
        all_scores, _ = rf.concat((self.closed_scores, closed_dim), (closing, open_dim), out_dim=slots_dim)
        all_best, _ = rf.concat((self.closed_best, closed_dim), (closing, open_dim), out_dim=slots_dim)
        if self.recombination != "none":
            all_scores = recombine_candidates(
                all_scores, [self.labels, self.lengths], axis=slots_dim, mode=self.recombination, rank_by=all_best
            )
            all_best = rf.where(rf.is_finite(all_scores), all_best, float("-inf"))
        closed_joint, closed_slots, _ = rf.top_k(self._closed_joint(all_scores), axis=slots_dim, k_dim=closed_dim)
        assert isinstance(closed_slots, Tensor), "top_k over one axis gives one index"
        closed_best = rf.gather(all_best, indices=closed_slots, axis=slots_dim)

        # pick the best open hypotheses with one more alignment label
        # at the output label cap there are none
        at_cap = rf.compare(self.step, ">=", self.max_labels_per_chunk)
        had_to_close = rf.logical_and(rf.reduce_any(rf.is_finite(self.open_scores), axis=open_dim), at_cap)
        stays_open = rf.logical_not(rf.logical_or(self.closes, at_cap))
        ctc_state = None if self.ctc_state is None else self.ctc_state.select(self.open_half)
        open_joint, open_scores, parent, label = self._best_extensions(
            rf.where(stays_open, cand, float("-inf")), self.chunk, ctc_state, hyps_dim=open_dim, k_dim=open_dim
        )
        if not self.two_lists:
            closed_joint, open_joint = self._one_list(closed_joint, open_joint)
            closed_best = rf.where(rf.is_finite(closed_joint), closed_best, float("-inf"))

        # the expansion goes on while the open hypotheses of an utterance can change the closed ones
        # with one list it goes on while there is an open hypothesis
        reduce_open = rf.reduce_logsumexp if self.recombination == "sum" else rf.reduce_max
        reach = reduce_open(open_joint, axis=open_dim)
        weakest = rf.reduce_min(closed_joint, axis=closed_dim)
        goes_on = rf.logical_and(self.active, reach >= weakest + self.margin)
        open_joint = rf.where(goes_on, open_joint, float("-inf"))

        # the search state holds the model scores of the picked hypotheses
        if self.joint_ctc is None:
            closed_scores, open_scores = closed_joint, open_joint
        else:
            closed_scores = rf.gather(all_scores, indices=closed_slots, axis=slots_dim)
            closed_scores = rf.where(rf.is_finite(closed_joint), closed_scores, float("-inf"))
            open_scores = rf.where(rf.is_finite(open_joint), open_scores, float("-inf"))

        # the open hypotheses are in the second half of the slots
        open_slots = rf.set_sparse_dim(parent + self.beam_size, slots_dim)
        lengths = rf.gather(self.lengths, indices=open_slots, axis=slots_dim) + 1
        lengths = rf.where(rf.is_finite(open_scores), lengths, 0)

        assign(self.closed_scores, closed_scores)
        assign(self.closed_best, closed_best)
        assign(self.closed_slots, closed_slots)
        assign(self.open_scores, open_scores)
        assign(self.open_slots, open_slots)
        assign(self.label, label)
        assign(self.longest, rf.reduce_max(lengths, axis=lengths.dims))
        assign(self.cap_hits, self.cap_hits + rf.cast(had_to_close, "int32"))

    def extend(self) -> None:
        """
        Copies the hypotheses that :meth:`score` picked into their slots and appends the next alignment label to every
        open one. Only an output label changes the output label sequence and the CTC state.
        """
        closed = self._moved(self.closed_slots, self.closed_half)
        labels, lengths, state, ctc_state = self._moved(self.open_slots, self.open_half)
        extended = rf.is_finite(self.open_scores)
        label = rf.where(extended, self.label, 0)
        grows = rf.logical_and(extended, rf.gather(self.view.extends, indices=label, axis=self.view.vocab_dim))
        labels = write_at(labels, axis=self.labels_dim, pos=lengths, value=label, mask=grows)
        state = self.view.advance(state, label, extended, self.chunk)
        if self.joint_ctc is not None and ctc_state is not None:
            ctc_state = self.joint_ctc.scorer.extend(ctc_state, label, extends=grows)

        self._write(self.closed_half, *closed)
        self._write(self.open_half, labels, lengths + rf.cast(grows, "int32"), state, ctc_state)
        assign(self.step, self.step + 1)

    def leave(self) -> None:
        """
        Ends the chunk and copies its closed hypotheses into the second half of the slots. A finished utterance keeps
        the hypotheses it already has there.
        """
        slots, scores = [
            rf.replace_dim(value, in_dim=self.closed_dim, out_dim=self.open_dim)[0]
            for value in (self.closed_slots, self.closed_scores)
        ]
        labels, lengths, state, ctc_state = self._moved(slots, self.open_half)
        state = self.view.close(state, rf.logical_and(rf.is_finite(scores), self.active), self.chunk)

        self._write(self.open_half, labels, lengths, state, ctc_state)
        assign(self.scores, rf.where(self.active, scores, self.scores))

    def result(self) -> ChunkSyncResult:
        """
        :return: the closed hypotheses of the last chunk of every utterance
        """
        # the hypotheses are already in the order of their final scores
        ctc_state = None if self.ctc_state is None else self.ctc_state.select(self.open_half)
        scores, ctc_scores = self._final_scores(self.scores, ctc_state)

        return ChunkSyncResult(
            labels=rf.gather(self.labels, indices=self.open_half, axis=self.slots_dim),
            lengths=rf.gather(self.lengths, indices=self.open_half, axis=self.slots_dim),
            scores=scores,
            model_scores=self.scores,
            ctc_scores=ctc_scores,
            cap_hits=self.cap_hits,
            beam_dim=self.open_dim,
            labels_dim=self.labels_dim,
        )


class _FrameLoop(_Loop[StateT]):
    """
    The loop for models with the strictly monotonic topology. In every frame each hypothesis gets one alignment label
    and the best ``beam_size`` hypotheses of an utterance are kept.
    """

    def __init__(
        self,
        view: SearchView[StateT],
        *,
        beam_size: int,
        recombination: str,
        joint_ctc: Optional[JointCtcDecoding],
        num_delay_chunks: int,
        num_symbols: Optional[int],
    ):
        """
        :param view: the label scorer of a model with the strictly monotonic topology
        :param beam_size: the number of hypotheses kept per utterance
        :param recombination: "none", "max" or "sum"
        :param joint_ctc: the options of joint CTC decoding. With None the hypotheses have only model scores.
        :param num_delay_chunks: the number of frames at the start of every utterance in which the forced delay allows
            no output label
        :param num_symbols: the number of alignment labels per hypothesis that the search state has capacity for. With
            None the capacity starts small.
        """
        super().__init__(
            view,
            num_slots=beam_size,
            beam_size=beam_size,
            recombination=recombination,
            joint_ctc=joint_ctc,
            num_delay_chunks=num_delay_chunks,
            num_symbols=num_symbols,
        )
        batch_dims, device = list(view.batch_dims), view.num_chunks.device
        self.picked_dim = Dim(beam_size, name="picked")

        # the model scores
        self.scores = rf.zeros([*batch_dims, self.slots_dim], dtype="float32", device=device)
        assign(self.scores, initial_scores(batch_dims, self.slots_dim, device=device))

        # the slots that the picked hypotheses are written into
        # an upper bound of the lengths that needs no read from the device
        self.into = rf.set_sparse_dim(rf.range_over_dim(self.picked_dim, dtype="int64", device=device), self.slots_dim)
        self.most_labels = 0

    def step(self) -> None:
        """Extends every hypothesis by every alignment label in the next frame and keeps the best ones."""
        view, slots_dim, vocab_dim = self.view, self.slots_dim, self.view.vocab_dim
        index = self.index + 1
        active = rf.compare(view.num_chunks, ">", index)
        chunk = rf.clip_by_value(self.last_chunk, clip_value_max=index)
        state = view.enter_chunk(self.state, chunk, active)

        # extend every hypothesis by every alignment label and recombine those with the same output label sequence
        cand = self._with_forced_delay(self.scores + view.log_probs(state, chunk), index)
        if self.recombination != "none":
            cand = recombine_extensions(
                cand,
                labels=self.labels,
                lengths=self.lengths,
                extends=view.extends,
                beam_dim=slots_dim,
                labels_dim=self.labels_dim,
                vocab_dim=vocab_dim,
                mode=self.recombination,
            )

        _, scores, parent, symbol = self._best_extensions(
            cand, chunk, self.ctc_state, hyps_dim=slots_dim, k_dim=self.picked_dim
        )

        # a finished utterance keeps its hypotheses
        # in the other utterances every hypothesis with a finite score gets its alignment label
        parent = rf.where(active, parent, self.into)
        scores = rf.where(active, scores, rf.gather(self.scores, indices=parent, axis=slots_dim))
        symbol = rf.set_sparse_dim(rf.cast(symbol, "int32"), vocab_dim)
        takes = rf.logical_and(active, rf.is_finite(scores))
        grows = rf.logical_and(takes, rf.gather(view.extends, indices=symbol, axis=vocab_dim))
        lengths = rf.gather(self.lengths, indices=parent, axis=slots_dim)
        labels = rf.gather(self.labels, indices=parent, axis=slots_dim)
        labels = write_at(labels, axis=self.labels_dim, pos=lengths, value=symbol, mask=grows)
        stepped = view.advance(view.select(state, parent), symbol, takes, chunk)

        if self.joint_ctc is not None and self.ctc_state is not None:
            ctc_state = self.joint_ctc.scorer.extend(self.ctc_state.select(parent), symbol, extends=grows)
            self.ctc_state.assign(ctc_state, slots=self.into)

        assign(self.index, index)
        assign(self.labels, labels, indices=self.into)
        assign(self.lengths, lengths + rf.cast(grows, "int32"), indices=self.into)
        assign(self.scores, scores, indices=self.into)
        view.assign(self.state, stepped, slots=self.into)

    def make_room_for_frame(self) -> bool:
        """
        Raises the capacity of the search state if the next alignment label may not fit. A hypothesis gets at most one
        output label per frame. The lengths are read from the device only when this bound exceeds the capacity for
        output labels.

        :return: whether a tensor was replaced by a larger one
        """
        assert self.labels_dim.dimension is not None

        self.most_labels += 1
        if self.most_labels > self.labels_dim.dimension:
            self.most_labels = largest(self.lengths) + 1

        return self.make_room(longest=self.most_labels)

    def result(self) -> ChunkSyncResult:
        """
        :return: the hypotheses after the last frame of every utterance
        """
        labels, lengths, model_scores, beam_dim = self.labels, self.lengths, self.scores, self.slots_dim
        scores, ctc_scores = self._final_scores(model_scores, self.ctc_state)
        if ctc_scores is not None:
            # the CTC posteriors change the order
            scores, (labels, lengths, model_scores, ctc_scores), beam_dim = order_beams(
                scores, [labels, lengths, model_scores, ctc_scores], axis=beam_dim
            )

        return ChunkSyncResult(
            labels=labels,
            lengths=lengths,
            scores=scores,
            model_scores=model_scores,
            ctc_scores=ctc_scores,
            cap_hits=rf.zeros(self.view.batch_dims, dtype="int32", device=self.scores.device),
            beam_dim=beam_dim,
            labels_dim=self.labels_dim,
        )


def chunk_sync_search(
    view: SearchView[StateT],
    *,
    beam_size: int,
    max_labels_per_chunk: int,
    two_lists: bool,
    recombination: str,
    sum_stop_ratio: float = 1e-3,
    joint_ctc: Optional[JointCtcDecoding] = None,
    forced_delay_frames: int = 0,
    record: bool = False,
    compiled: bool = False,
) -> ChunkSyncResult:
    """
    Runs a chunk-synchronous beam search over a batch of utterances.

    A hypothesis is open until the blank or the EOC label closes its chunk. The search extends every open hypothesis by
    every alignment label and keeps the best hypotheses. With two lists these are the best closed ones and the best open
    ones. With one list they are the best of all closed and open ones together. At the output label cap an open
    hypothesis can only close. Its score still gets the log probability of the blank or the EOC label. The closed
    hypotheses of a chunk are the open ones of the next.

    An alignment label that neither closes a chunk nor is an output label (such as a word token) leaves the hypothesis
    open and its output label sequence unchanged. It counts towards the output label cap like an output label.

    Recombination leaves one of the closed hypotheses with the same output label sequence. The best of them goes on with
    its decoder state. With max recombination it keeps its own score. With sum recombination it gets the logarithm of
    their summed probabilities.

    The expansion of a chunk ends for an utterance once no hypothesis is open. With two lists the stopping rule also
    ends it once the open hypotheses are too unlikely to change the closed ones. Without recombination and with max
    recombination this is when the best open hypothesis has a lower score than the worst closed one. With sum
    recombination it is when the summed probability of the open hypotheses is below ``sum_stop_ratio`` times the
    probability of the worst closed one.

    With the strictly monotonic topology every alignment label closes a chunk. The search extends every hypothesis by
    every alignment label. The best hypotheses stay in one list after every chunk and are recombined like the closed
    ones. The output label cap and the stopping rule are not used.

    With joint CTC decoding the hypotheses compete by their joint score after the recombination. The joint score is the
    model score plus the scaled CTC prefix score of the output labels. After the last alignment label of an utterance
    the CTC posterior takes the place of the CTC prefix score. The stopping rule compares joint scores. An output label
    is only allowed if the encoder frames that the CTC prefix scores cover have a CTC alignment with it.

    A forced delay restricts the search to the hypotheses without an output label in the first chunks. These are the
    chunks that lie completely within the first ``forced_delay_frames`` encoder frames. Every hypothesis closes them
    with the blank or the EOC label. Its score still gets the log probabilities of these labels.

    :param view: the label scorer
    :param beam_size: the number of hypotheses that a list keeps
    :param max_labels_per_chunk: the output label cap. A hypothesis gets at most this many output labels in one chunk.
    :param two_lists: whether the closed and the open hypotheses have a list each. Otherwise they share one.
    :param recombination: "none", "max" or "sum"
    :param sum_stop_ratio: the tolerance of the stopping rule with sum recombination and two lists. With 0 the expansion
        of every chunk goes on up to the output label cap.
    :param joint_ctc: the options of joint CTC decoding. With None the hypotheses compete by their model scores.
    :param forced_delay_frames: the forced delay in encoder frames. With 0 the search allows output labels in every
        chunk.
    :param record: whether to record the loop functions into CUDA graphs and replay them. The model must be on cuda.
    :param compiled: whether to compile the loop functions. The batch should have one of a few sizes (see
        ``fixed_sizes``). With ``record`` the compiled loop functions are recorded.
    :return: the closed hypotheses of the last chunk of every utterance
    """
    assert beam_size >= 1 and max_labels_per_chunk >= 1, (beam_size, max_labels_per_chunk)
    assert recombination in ("none", "max", "sum"), recombination
    assert 0.0 <= sum_stop_ratio <= 1.0, sum_stop_ratio
    assert forced_delay_frames >= 0, forced_delay_frames

    # the chunks that lie completely within the forced delay
    num_delay_chunks = forced_delay_frames // view.chunk_size

    # a compiled loop gets its capacity for the whole search because larger tensors need new compiled loop functions
    if view.strictly_monotonic:
        num_symbols = view.num_frames if compiled else None
        frames = _FrameLoop(
            view,
            beam_size=beam_size,
            recombination=recombination,
            joint_ctc=joint_ctc,
            num_delay_chunks=num_delay_chunks,
            num_symbols=num_symbols,
        )
        runner = frames.runner(record=record, compiled=compiled)
        for _ in range(largest(view.num_chunks)):
            if frames.make_room_for_frame():
                runner.forget()
            runner.run(frames.step)

        return frames.result()

    margin = 0.0
    if recombination == "sum":
        margin = math.log(sum_stop_ratio) if sum_stop_ratio > 0.0 else float("-inf")

    loop = _ChunkLoop(
        view,
        beam_size=beam_size,
        max_labels_per_chunk=max_labels_per_chunk,
        two_lists=two_lists,
        recombination=recombination,
        margin=margin,
        joint_ctc=joint_ctc,
        num_delay_chunks=num_delay_chunks,
        # enough for half as many labels as there are frames
        num_symbols=view.num_frames // 2 if compiled else None,
    )
    runner = loop.runner(record=record, compiled=compiled)
    for _ in range(largest(view.num_chunks)):
        runner.run(loop.enter)

        # expand the chunk until no utterance has an open hypothesis
        while True:
            runner.run(loop.score)
            longest = largest(loop.longest)
            if longest == 0:
                break
            if loop.make_room(longest=longest):
                runner.forget()
            runner.run(loop.extend)

        if loop.make_room(closes=True):
            runner.forget()
        runner.run(loop.leave)

    return loop.result()

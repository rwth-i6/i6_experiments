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
    top_k_nd,
    write_at,
)

# the capacity for output labels grows by this number whenever an output label sequence no longer fits
_LABEL_BLOCK = 64


@dataclass(frozen=True)
class JointCtcDecoding:
    """
    The options of joint CTC decoding in a search.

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
class SearchResult:
    """
    The n-best list of a search for every utterance with the best hypothesis first.

    :param labels: [batch..., beam, labels] the output label sequences padded with 0
    :param lengths: [batch..., beam] the lengths
    :param scores: [batch..., beam] the scores with -inf for an entry without a hypothesis. With joint CTC decoding they
        are the joint scores. The joint score is the model score plus the scaled logarithm of the CTC posterior. With
        length normalization they are the normalized model scores.
    :param model_scores: [batch..., beam] the model scores. Without joint CTC decoding and length normalization they are
        the same as ``scores``.
    :param ctc_scores: [batch..., beam] the logarithms of the CTC posteriors. It is None without joint CTC decoding.
    :param cap_hits: [batch...] the number of chunks in which a hypothesis reached the output label cap and had to
        close. A hypothesis that the search drops later counts too. With 0 every larger output label cap gives the same
        n-best list. The label-synchronous search does not count them and gives None.
    :param beam_dim: the hypotheses of an utterance
    :param labels_dim: the positions of the output labels
    """

    labels: Tensor
    lengths: Tensor
    scores: Tensor
    model_scores: Tensor
    ctc_scores: Optional[Tensor]
    cap_hits: Optional[Tensor]
    beam_dim: Dim
    labels_dim: Dim


class SearchLoop(Generic[StateT]):
    """
    Base class of the loops of a beam search. It holds the output label sequence, its length and the decoder state of
    every hypothesis. With joint CTC decoding it also holds the CTC state. A subclass adds the model scores. All these
    tensors together are the search state.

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
        :param beam_size: the number of hypotheses that a list keeps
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
        self.last_chunk = rf.clip_by_value(num_chunks - 1, clip_value_min=0)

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
        :param closes: whether the decoder state needs capacity for the blank or the EOC label (see
            :meth:`SearchView.with_room`)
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

    def _with_forced_delay(self, scores: Tensor, chunk: Tensor) -> Tensor:
        """
        Allows only the blank or the EOC label in the chunks of the forced delay.

        :param scores: [batch..., hyps, vocab] the scores of all extensions. They can also be in several chunks with the
            dim of ``chunk``.
        :param chunk: [] or [batch..., hyps] the current chunk of all hypotheses or of each one. With [chunks] these are
            the chunks of the scores.
        :return: the same scores with -inf for every extension that is not allowed
        """
        if self.num_delay_chunks == 0:
            return scores

        allowed = rf.combine_bc(self.closes, "logical_or", rf.compare(chunk, ">=", self.num_delay_chunks))
        return rf.where(allowed, scores, float("-inf"))

    def _best_extensions(
        self,
        cand: Tensor,
        chunk: Tensor,
        ctc_state: Optional[CtcState],
        *,
        hyps_dim: Dim,
        k_dim: Dim,
        finishes: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Picks the best extensions of the hypotheses by one alignment label.

        With joint CTC decoding an extension only counts if the frames that the CTC prefix scores cover have a CTC
        alignment with its output labels. The search first selects ``extension_factor`` times ``beam_size`` extensions
        by their model score plus the scaled CTC prefix score of their parent. It then computes the joint scores of
        these extensions and picks the best ones.

        :param cand: [batch..., hyps, vocab] the model scores of all extensions
        :param chunk: [batch...] the current chunk of every utterance or [batch..., hyps] that of every hypothesis. Only
            CTC prefix scores with a lookahead depend on it. They need one chunk per utterance.
        :param ctc_state: the CTC state of the hypotheses. It is None without joint CTC decoding.
        :param hyps_dim: the hypotheses
        :param k_dim: the picked extensions
        :param finishes: [batch..., hyps, vocab] the extensions after which a hypothesis is finished. They add no output
            label. The CTC posterior takes the place of their CTC prefix score. With None there are no such extensions.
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
        parent_scores = scorer.scores(ctc_state, num_frames)
        if finishes is not None:
            parent_scores = rf.where(finishes, scorer.log_posteriors(ctc_state), parent_scores)
        with_parent = cand + scale * parent_scores
        _, (parent, label), selected_dim = top_k_nd(with_parent, axes=[hyps_dim, vocab_dim], k=num_selected)

        # pick the best joint scores
        # an extension that adds no output label has the CTC score of its parent
        extends = rf.gather(self.view.extends, indices=label, axis=vocab_dim)
        ctc_scores = scorer.extension_scores(ctc_state.select(parent), label, num_frames, extends=extends)
        if finishes is not None:
            parent_scores = rf.gather(parent_scores, indices=label, axis=vocab_dim)
            ctc_scores = rf.where(extends, ctc_scores, rf.gather(parent_scores, indices=parent, axis=hyps_dim))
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


class OneListLoop(SearchLoop[StateT]):
    """
    Base class of the loops that keep one list of hypotheses. In every step each hypothesis gets at most one alignment
    label and the best ``beam_size`` hypotheses of an utterance are kept in the slots.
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
        :param view: the label scorer
        :param beam_size: the number of hypotheses kept per utterance
        :param recombination: "none", "max" or "sum"
        :param joint_ctc: the options of joint CTC decoding. With None the hypotheses have only model scores.
        :param num_delay_chunks: the number of chunks at the start of every utterance in which the forced delay allows
            no output label
        :param num_symbols: the number of alignment labels per hypothesis that the search state has capacity for. With
            the monotonic topology the blank or the EOC label does not count. With None the capacity starts small.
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

    def make_room_for_step(self) -> bool:
        """
        Raises the capacity of the search state if the next alignment label may not fit. A hypothesis gets at most one
        output label per step. The lengths are read from the device only when this bound exceeds the capacity for
        output labels.

        :return: whether a tensor was replaced by a larger one
        """
        assert self.labels_dim.dimension is not None

        self.most_labels += 1
        if self.most_labels > self.labels_dim.dimension:
            self.most_labels = largest(self.lengths) + 1

        # with the monotonic topology the decoder may need more capacity for the blank or the EOC label than for others
        closes = self.view.reads_every_symbol and not self.view.strictly_monotonic

        return self.make_room(longest=self.most_labels, closes=closes)

    def _keep(self, parent: Tensor, label: Tensor, *, takes: Tensor, scores: Tensor, state: StateT) -> None:
        """
        Writes the picked hypotheses into the slots. Only an output label changes the output label sequence and the CTC
        state.

        :param parent: [batch..., picked] the slots of their parents
        :param label: [batch..., picked] their new alignment labels
        :param takes: [batch..., picked] the hypotheses that get their alignment label. The others stay like their
            parent.
        :param scores: [batch..., picked] their model scores
        :param state: their decoder state after the alignment labels
        """
        grows = rf.logical_and(takes, rf.gather(self.view.extends, indices=label, axis=self.view.vocab_dim))
        lengths = rf.gather(self.lengths, indices=parent, axis=self.slots_dim)
        labels = rf.gather(self.labels, indices=parent, axis=self.slots_dim)
        labels = write_at(labels, axis=self.labels_dim, pos=lengths, value=label, mask=grows)

        if self.joint_ctc is not None and self.ctc_state is not None:
            ctc_state = self.joint_ctc.scorer.extend(self.ctc_state.select(parent), label, extends=grows)
            self.ctc_state.assign(ctc_state, slots=self.into)

        assign(self.labels, labels, indices=self.into)
        assign(self.lengths, lengths + rf.cast(grows, "int32"), indices=self.into)
        assign(self.scores, scores, indices=self.into)
        self.view.assign(self.state, state, slots=self.into)

    def result(self) -> SearchResult:
        """
        :return: the hypotheses after the last step
        """
        labels, lengths, model_scores, beam_dim = self.labels, self.lengths, self.scores, self.slots_dim
        scores, ctc_scores = self._final_scores(model_scores, self.ctc_state)
        if ctc_scores is not None:
            # the CTC posteriors change the order
            scores, (labels, lengths, model_scores, ctc_scores), beam_dim = order_beams(
                scores, [labels, lengths, model_scores, ctc_scores], axis=beam_dim
            )

        return SearchResult(
            labels=labels,
            lengths=lengths,
            scores=scores,
            model_scores=model_scores,
            ctc_scores=ctc_scores,
            cap_hits=rf.zeros(self.view.batch_dims, dtype="int32", device=self.scores.device),
            beam_dim=beam_dim,
            labels_dim=self.labels_dim,
        )

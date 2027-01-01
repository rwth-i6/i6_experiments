import math
from dataclasses import replace
from typing import Hashable, Optional

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.nn_rf.graph_step import assign
from i6_experiments.users.sheremeta.recognition.decoder_protocol import SearchView, StateT
from i6_experiments.users.sheremeta.recognition.search import (
    LabelSources,
    any_true,
    freeze_ended,
    label_sources,
    largest,
    length_normalized,
    recombine_extensions,
)
from i6_experiments.users.sheremeta.recognition.search_loop import JointCtcDecoding, OneListLoop, SearchResult


class _AlignmentLoop(OneListLoop[StateT]):
    """
    The loop of the alignment-synchronous search.

    The count of an alignment is the number of its alignment labels after the last blank or EOC label. At the output
    label cap the alignment can only close its chunk. With recombination a hypothesis stands for several alignments.
    They have the same output label sequence and the same number of alignment labels. They are therefore in the same
    chunk but their counts can differ. The loop holds a model score for every count. The model score of the hypothesis
    is the maximum or the log-sum-exp of these scores.
    """

    def __init__(
        self,
        view: SearchView[StateT],
        *,
        beam_size: int,
        max_labels_per_chunk: int,
        recombination: str,
        length_norm_exponent: float,
        joint_ctc: Optional[JointCtcDecoding],
        num_delay_chunks: int,
        num_symbols: Optional[int],
    ):
        """
        :param view: the label scorer of a model with the monotonic topology
        :param beam_size: the number of hypotheses kept per utterance
        :param max_labels_per_chunk: the output label cap
        :param recombination: "none", "max" or "sum"
        :param length_norm_exponent: the exponent of the length normalization. With 0 there is none.
        :param joint_ctc: the options of joint CTC decoding. With None the hypotheses have only model scores.
        :param num_delay_chunks: the number of chunks at the start of every utterance in which the forced delay allows
            no output label
        :param num_symbols: the number of alignment labels per hypothesis that the search state has capacity for. The
            blank or the EOC label does not count. With None the capacity starts small.
        """
        super().__init__(
            view,
            beam_size=beam_size,
            recombination=recombination,
            joint_ctc=joint_ctc,
            num_delay_chunks=num_delay_chunks,
            num_symbols=num_symbols,
        )
        self.max_labels_per_chunk = max_labels_per_chunk
        self.length_norm_exponent = length_norm_exponent

        batch_dims, num_chunks, device = list(view.batch_dims), view.num_chunks, view.num_chunks.device
        slots_dims = [*batch_dims, self.slots_dim]
        self.counts_dim = Dim(max_labels_per_chunk + 1, name="counts")
        self.chunks_dim = Dim(math.ceil(view.num_frames / view.chunk_size), name="chunks")

        # the current chunk of every hypothesis and the number of its alignment labels
        # the chunk of a finished hypothesis is the number of chunks of its utterance
        self.chunk = rf.zeros(slots_dims, dtype=num_chunks.dtype, device=device)
        self.num_labels = rf.zeros(slots_dims, dtype="int32", device=device)

        # the model scores by count
        # the count of the alignment that the decoder state comes from
        self.scores_by_count = rf.full(
            dims=[*slots_dims, self.counts_dim], fill_value=float("-inf"), dtype="float32", device=device
        )
        self.state_count = rf.zeros(slots_dims, dtype="int32", device=device)
        assign(self.scores_by_count, self._with_count_zero(self.scores, self.scores_by_count))

        # the chunks in which a hypothesis reached the output label cap
        # the number of unfinished hypotheses in the batch
        self.reached_cap = rf.zeros([*batch_dims, self.chunks_dim], dtype="bool", device=device)
        self.num_unfinished = rf.zeros((), dtype="int32", device=device)

    @property
    def program(self) -> Hashable:
        return super().program, self.max_labels_per_chunk, self.length_norm_exponent

    def _with_count_zero(self, scores: Tensor, others: Tensor) -> Tensor:
        """
        :param scores: [batch..., hyps] the model scores of the alignments with the count 0
        :param others: [batch..., hyps, counts] the model scores of the alignments with any other count
        :return: [batch..., hyps, counts] the model scores of both by count
        """
        is_zero = rf.compare(rf.range_over_dim(self.counts_dim, device=scores.device), "==", 0)
        return rf.where(is_zero, scores, others)

    def _below_cap(self) -> Tensor:
        """
        :return: [batch..., slots, counts] the model scores by count with -inf for every alignment that can only close
            its chunk
        """
        counts = rf.range_over_dim(self.counts_dim, device=self.scores.device)
        scores = rf.where(rf.compare(counts, "<", self.max_labels_per_chunk), self.scores_by_count, float("-inf"))
        if self.view.reads_every_symbol:
            # the decoder has read only one of the alignments
            # the hypothesis can only close its chunk if this one is at the output label cap
            scores = rf.where(rf.compare(self.state_count, "<", self.max_labels_per_chunk), scores, float("-inf"))

        return scores

    def _split_by_count(
        self, parent: Tensor, label: Tensor, *, log_probs: Tensor, below_cap: Tensor, sources: Optional[LabelSources]
    ) -> Tensor:
        """
        Computes the model scores of the picked hypotheses by count.

        A picked hypothesis has the alignments of its parent with the new alignment label. With recombination it also
        has those of the extension that was recombined with it. One of these two extensions closes the chunk and the
        other one adds an output label. Both have the same output label sequence.

        :param parent: [batch..., picked] the slots of the parents
        :param label: [batch..., picked] the new alignment labels
        :param log_probs: [batch..., slots, vocab] the log probabilities of all alignment labels
        :param below_cap: [batch..., slots, counts] the scores of :meth:`_below_cap`
        :param sources: the sources of the hypotheses in the slots. It is None without recombination.
        :return: [batch..., picked, counts] the model scores by count
        """
        slots_dim, vocab_dim, close_id = self.slots_dim, self.view.vocab_dim, self.view.close_id
        closes = rf.compare(label, "==", close_id)

        # whether a picked hypothesis has the alignments of a slot with the blank or the EOC label
        # whether it has the alignments of a slot with another alignment label
        is_parent = rf.compare_bc(rf.range_over_dim(slots_dim, device=parent.device), "==", parent)
        closed = rf.logical_and(is_parent, closes)
        extended = rf.logical_and(is_parent, rf.logical_not(closes))
        if sources is not None:
            # both extensions have the same last output label
            label = rf.where(closes, rf.gather(sources.last, indices=parent, axis=slots_dim), label)
            parent_is_source = rf.gather(sources.is_source, indices=parent, axis=sources.source_dim)
            source_of_parent, _ = rf.replace_dim(
                rf.gather(sources.is_source, indices=parent, axis=slots_dim),
                in_dim=sources.source_dim,
                out_dim=slots_dim,
            )
            same_last = rf.compare_bc(sources.last, "==", label)
            closed = rf.where(closes, is_parent, rf.logical_and(parent_is_source, same_last))
            extended = rf.where(closes, source_of_parent, is_parent)

        # the blank or the EOC label sets the count to 0 and another alignment label raises it by one
        zero = self.scores + rf.gather(log_probs, indices=close_id, axis=vocab_dim)
        zero = rf.reduce_max(rf.where(closed, zero, float("-inf")), axis=slots_dim)
        higher = rf.combine_bc(below_cap, "add", rf.gather(log_probs, indices=label, axis=vocab_dim))
        higher = rf.reduce_max(rf.where(extended, higher, float("-inf")), axis=slots_dim)

        return self._with_count_zero(zero, rf.shift_right(higher, axis=self.counts_dim, pad_value=float("-inf")))

    def step(self) -> None:
        """Extends every hypothesis by every alignment label in its own chunk and keeps the best ones."""
        view, slots_dim, vocab_dim = self.view, self.slots_dim, self.view.vocab_dim
        finished = rf.compare(self.chunk, ">=", view.num_chunks)
        chunk = rf.clip_by_value(self.chunk, clip_value_max=self.last_chunk)

        # a finished hypothesis has a single extension that keeps its score
        log_probs = self._with_forced_delay(view.log_probs(self.state, chunk), chunk)
        log_probs = freeze_ended(log_probs, finished, view.close_id, vocab_dim=vocab_dim)

        # every alignment can close its chunk but only those below the output label cap can get another label
        below_cap = self._below_cap()
        reduce = rf.reduce_logsumexp if self.recombination == "sum" else rf.reduce_max
        stays = reduce(below_cap, axis=self.counts_dim)
        cand = rf.where(self.closes, self.scores, stays, allow_broadcast_all_sources=True) + log_probs

        sources = None
        if self.recombination != "none":
            sources = label_sources(self.labels, self.lengths, beam_dim=slots_dim, labels_dim=self.labels_dim)
            cand = recombine_extensions(
                cand, sources, extends=view.extends, beam_dim=slots_dim, vocab_dim=vocab_dim, mode=self.recombination
            )

        # pick the best extensions
        num_labels = self.num_labels + rf.cast(rf.logical_not(finished), "int32")
        joint, _, parent, label = self._best_extensions(
            length_normalized(cand, num_labels, self.length_norm_exponent),
            chunk,
            self.ctc_state,
            hyps_dim=slots_dim,
            k_dim=self.picked_dim,
            finishes=rf.combine_bc(self.closes, "logical_and", rf.compare(self.chunk, ">=", self.last_chunk)),
        )
        label = rf.set_sparse_dim(rf.cast(label, "int32"), vocab_dim)
        scores = rf.gather(rf.gather(cand, indices=label, axis=vocab_dim), indices=parent, axis=slots_dim)
        scores = rf.where(rf.is_finite(joint), scores, float("-inf"))

        # every picked hypothesis gets its alignment label unless it was finished before
        finished, chunk, new_chunk, state_count, num_labels = [
            rf.gather(value, indices=parent, axis=slots_dim)
            for value in (finished, chunk, self.chunk, self.state_count, num_labels)
        ]
        takes = rf.logical_and(rf.is_finite(scores), rf.logical_not(finished))
        closes = rf.compare(label, "==", view.close_id)
        state = view.advance_or_close(view.select(self.state, parent), label, takes, chunk)
        new_chunk = new_chunk + rf.cast(rf.logical_and(takes, closes), new_chunk.dtype)
        by_count = self._split_by_count(parent, label, log_probs=log_probs, below_cap=below_cap, sources=sources)
        by_count = rf.where(rf.is_finite(scores), by_count, float("-inf"))

        # find the chunks in which a hypothesis is now at the output label cap and the unfinished hypotheses
        at_cap = rf.is_finite(rf.gather(by_count, indices=self.max_labels_per_chunk, axis=self.counts_dim))
        in_chunk = rf.compare_bc(rf.range_over_dim(self.chunks_dim, device=new_chunk.device), "==", new_chunk)
        reached_cap = rf.reduce_any(rf.logical_and(in_chunk, at_cap), axis=self.picked_dim)
        unfinished = rf.logical_and(rf.is_finite(scores), rf.compare(new_chunk, "<", view.num_chunks))

        self._keep(parent, label, takes=takes, scores=scores, state=state)
        assign(self.chunk, new_chunk, indices=self.into)
        assign(self.num_labels, num_labels, indices=self.into)
        assign(self.scores_by_count, by_count, indices=self.into)
        assign(self.state_count, rf.where(closes, 0, state_count + 1), indices=self.into)
        assign(self.reached_cap, rf.logical_or(self.reached_cap, reached_cap))
        assign(self.num_unfinished, rf.reduce_sum(rf.cast(unfinished, "int32"), axis=unfinished.dims))

    def result(self) -> SearchResult:
        """
        :return: the finished hypotheses after the last step
        """
        # with joint CTC decoding the exponent is 0 and the scores stay as they are
        found = super().result()
        scores = length_normalized(found.scores, self.num_labels, self.length_norm_exponent)
        cap_hits = rf.reduce_sum(rf.cast(self.reached_cap, "int32"), axis=self.chunks_dim)

        return replace(found, scores=scores, cap_hits=cap_hits)


def alignment_sync_search(
    view: SearchView[StateT],
    *,
    beam_size: int,
    max_labels_per_chunk: int,
    recombination: str,
    joint_ctc: Optional[JointCtcDecoding] = None,
    forced_delay_frames: int = 0,
    length_norm_exponent: float = 0.0,
    record: bool = False,
    compiled: bool = False,
) -> SearchResult:
    """
    Runs an alignment-synchronous beam search over a batch of utterances.

    In every step each unfinished hypothesis gets one alignment label. The hypotheses of an utterance can therefore be
    in different chunks.

    :param view: the label scorer of a model with the monotonic topology
    :param beam_size: the number of hypotheses kept per utterance
    :param max_labels_per_chunk: the output label cap. A hypothesis gets at most this many output labels in one chunk. A
        word token counts too.
    :param recombination: "none", "max" or "sum". A model with a word token allows only "none".
    :param joint_ctc: the options of joint CTC decoding. The CTC prefix scores must cover all frames of the utterance.
        With None the hypotheses compete by their model scores.
    :param forced_delay_frames: the forced delay in encoder frames. No hypothesis gets an output label in the chunks
        that lie completely within these frames.
    :param length_norm_exponent: the exponent of the length normalization. The length is the number of alignment labels
        of a hypothesis. With 0 there is no length normalization. Joint CTC decoding allows only 0.
    :param record: whether to record the loop function into a CUDA graph and replay it. The model must be on cuda.
    :param compiled: whether to compile the loop function. The batch should have one of a few sizes (see
        ``fixed_sizes``). With ``record`` the compiled loop function is recorded.
    :return: the finished hypotheses of every utterance
    """
    assert beam_size >= 1 and max_labels_per_chunk >= 1, (beam_size, max_labels_per_chunk)
    assert recombination in ("none", "max", "sum"), recombination
    assert forced_delay_frames >= 0, forced_delay_frames
    assert not view.strictly_monotonic, "a model with the strictly monotonic topology has the chunk-synchronous search"
    if joint_ctc is not None:
        assert joint_ctc.lookahead_frames is None, "CTC prefix scores with a lookahead differ between the chunks"
        assert length_norm_exponent == 0.0, "joint CTC decoding has no length normalization"

    loop = _AlignmentLoop(
        view,
        beam_size=beam_size,
        max_labels_per_chunk=max_labels_per_chunk,
        recombination=recombination,
        length_norm_exponent=length_norm_exponent,
        joint_ctc=joint_ctc,
        # the chunks that lie completely within the forced delay
        num_delay_chunks=forced_delay_frames // view.chunk_size,
        # a compiled loop gets its capacity for the whole search because larger tensors need new compiled loop functions
        # it is enough for half as many labels as there are frames
        num_symbols=view.num_frames // 2 if compiled else None,
    )
    if recombination != "none":
        # with a word token hypotheses with the same output labels could be in different chunks
        others = rf.logical_not(rf.logical_or(view.extends, loop.closes))
        assert not any_true(others), "recombination needs a model without a word token"

    # every hypothesis needs at least one step per chunk
    # the first steps therefore need no read from the device
    step, num_steps = 0, largest(view.num_chunks)
    runner = loop.runner(record=record, compiled=compiled)
    while step < num_steps or largest(loop.num_unfinished) > 0:
        if loop.make_room_for_step():
            runner.forget()
        runner.run(loop.step)
        step += 1

    return loop.result()

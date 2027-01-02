import math
from dataclasses import replace
from typing import Optional, Tuple

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.nn_rf.graph_step import assign
from i6_experiments.users.sheremeta.recognition.decoder_protocol import SearchView, StateT
from i6_experiments.users.sheremeta.recognition.search import any_true, largest, length_normalized, log_cumsum_exp
from i6_experiments.users.sheremeta.recognition.search_loop import JointCtcDecoding, OneListLoop, SearchResult

# the number of chunks whose log probabilities are computed at once
_CHUNK_BLOCK = 64


class _LabelLoop(OneListLoop[StateT]):
    """
    The loop of the label-synchronous search.

    A hypothesis stands for all alignments of its output label sequence. The loop holds their forward variables in log
    space for every chunk. A forward variable is split by the number of output labels that the alignments already have
    in the chunk. With max recombination it is the score of the best alignment.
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
    ):
        """
        :param view: the label scorer of a model with the output label history
        :param beam_size: the number of hypotheses kept per utterance
        :param max_labels_per_chunk: the output label cap
        :param recombination: "max" or "sum"
        :param length_norm_exponent: the exponent of the length normalization. With 0 there is none.
        :param joint_ctc: the options of joint CTC decoding. With None the hypotheses have only model scores.
        :param num_delay_chunks: the number of chunks at the start of every utterance in which the forced delay allows
            no output label
        """
        super().__init__(
            view,
            beam_size=beam_size,
            recombination=recombination,
            joint_ctc=joint_ctc,
            num_delay_chunks=num_delay_chunks,
            num_symbols=None,
        )
        self.max_labels_per_chunk = max_labels_per_chunk
        self.length_norm_exponent = length_norm_exponent

        # the positions are the chunks and the end of the utterance
        # with the strictly monotonic topology no alignment stays in a chunk after an output label
        self.end = math.ceil(view.num_frames / view.chunk_size)
        self.chunks_dim = Dim(self.end, name="chunks")
        self.positions_dim = Dim(self.end + 1, name="positions")
        self.counts_dim = Dim(1 if view.strictly_monotonic else max_labels_per_chunk + 1, name="counts")
        self.block_dims = [
            Dim(min(_CHUNK_BLOCK, self.end - first), name="block") for first in range(0, self.end, _CHUNK_BLOCK)
        ]

        # the forward variables and the log probabilities of the next alignment label
        slots_dims, device = [*view.batch_dims, self.slots_dim], self.scores.device
        forward_dims = [*slots_dims, self.positions_dim, self.counts_dim]
        self.forward = rf.full(dims=forward_dims, fill_value=float("-inf"), dtype="float32", device=device)
        self.log_probs = rf.zeros([*slots_dims, self.chunks_dim, view.vocab_dim], dtype="float32", device=device)

        # whether a hypothesis is finished
        # the number of unfinished hypotheses in the batch
        self.finished = rf.zeros(slots_dims, dtype="bool", device=device)
        self.num_unfinished = rf.zeros((), dtype="int32", device=device)

        # the alignments without an output label start in the first chunk
        self._update_log_probs()
        is_first = rf.compare(rf.range_over_dim(self.positions_dim, device=device), "==", 0)
        start = rf.where(is_first, self.scores, float("-inf"), allow_broadcast_all_sources=True)
        self._update_forward(start, self.forward)

    def _in_blocks(self, values: Tensor) -> Tuple[Tensor, ...]:
        """
        :param values: [..., chunks, ...] a tensor over the chunks
        :return: [..., block, ...] its parts for the blocks of chunks. They share the memory of the tensor.
        """
        return rf.split(values, axis=self.chunks_dim, out_dims=self.block_dims)

    def _update_log_probs(self) -> None:
        """Computes the log probabilities of the next alignment label for all hypotheses in all chunks."""
        chunks = rf.range_over_dim(self.chunks_dim, dtype="int32", device=self.log_probs.device)
        for block, log_probs in zip(self._in_blocks(chunks), self._in_blocks(self.log_probs)):
            assign(log_probs, self._with_forced_delay(self.view.log_probs_in_chunks(self.state, block), block))

    def _update_forward(self, entered: Tensor, in_chunk: Tensor) -> None:
        """
        Computes the forward variables from the alignments that have just got their last output label.

        :param entered: [batch..., slots, positions] the scores of the alignments whose last output label is in the
            chunk before the position
        :param in_chunk: [batch..., slots, positions, counts] the scores of the alignments whose last output label is in
            the chunk at the position
        """
        # an alignment can close any number of chunks without an output label
        blank = rf.gather(self.log_probs, indices=self.view.close_id, axis=self.view.vocab_dim)
        blank, _ = rf.pad(blank, axes=[self.chunks_dim], padding=[(1, 0)], out_dims=[self.positions_dim], value=0.0)
        entered = log_cumsum_exp(entered, spatial_dim=self.positions_dim, log_factor=blank, mode=self.recombination)

        is_zero = rf.compare(rf.range_over_dim(self.counts_dim, device=entered.device), "==", 0)
        assign(self.forward, rf.where(is_zero, entered, in_chunk))

    def step(self) -> None:
        """Extends every hypothesis by every output label in any chunk or finishes it and keeps the best ones."""
        view, slots_dim, vocab_dim = self.view, self.slots_dim, self.view.vocab_dim
        reduce = rf.reduce_logsumexp if self.recombination == "sum" else rf.reduce_max

        # only alignments below the output label cap can get another output label
        counts = rf.range_over_dim(self.counts_dim, device=self.scores.device)
        below_cap = rf.where(rf.compare(counts, "<", self.max_labels_per_chunk), self.forward, float("-inf"))
        below_cap, _ = rf.slice(below_cap, axis=self.positions_dim, start=0, size=self.chunks_dim)

        # the new output label can be in any chunk
        in_blocks = []
        blocks = self._in_blocks(reduce(below_cap, axis=self.counts_dim)), self._in_blocks(self.log_probs)
        for block_dim, scores, log_probs in zip(self.block_dims, *blocks):
            in_blocks.append(reduce(scores + log_probs, axis=block_dim))
        cand, blocks_dim = rf.stack(in_blocks)
        cand = reduce(cand, axis=blocks_dim)

        # a hypothesis without a new output label is finished
        # a finished hypothesis has a single extension that keeps its score
        at_end = rf.gather(self.forward, indices=self.end, axis=self.positions_dim)
        at_end = rf.where(self.finished, self.scores, rf.gather(at_end, indices=0, axis=self.counts_dim))
        cand = rf.where(self.closes, at_end, cand)

        # pick the best extensions
        # the end of a finished hypothesis counts for its length
        joint, _, parent, label = self._best_extensions(
            length_normalized(cand, self.lengths + 1, self.length_norm_exponent),
            self.last_chunk,
            self.ctc_state,
            hyps_dim=slots_dim,
            k_dim=self.picked_dim,
            finishes=rf.expand_dims(self.closes, [*view.batch_dims, slots_dim]),
        )
        label = rf.set_sparse_dim(rf.cast(label, "int32"), vocab_dim)
        scores = rf.gather(rf.gather(cand, indices=label, axis=vocab_dim), indices=parent, axis=slots_dim)
        scores = rf.where(rf.is_finite(joint), scores, float("-inf"))
        finished = rf.compare(label, "==", view.close_id)
        grows = rf.logical_and(rf.is_finite(scores), rf.logical_not(finished))

        # the scores of the alignments with the new output label by its chunk and its position there
        log_probs = rf.gather(rf.gather(self.log_probs, indices=label, axis=vocab_dim), indices=parent, axis=slots_dim)
        labelled = rf.gather(below_cap, indices=parent, axis=slots_dim) + log_probs
        labelled, _ = rf.replace_dim(
            rf.where(grows, labelled, float("-inf")), in_dim=self.picked_dim, out_dim=slots_dim
        )

        state = view.advance(view.select(self.state, parent), rf.where(grows, label, 0), grows, self.last_chunk)
        self._keep(parent, label, takes=grows, scores=scores, state=state)
        assign(self.finished, finished, indices=self.into)
        assign(self.num_unfinished, rf.reduce_sum(rf.cast(grows, "int32"), axis=grows.dims))
        self._update_log_probs()

        # with the strictly monotonic topology the output label itself closes the chunk
        entered = reduce(labelled, axis=self.counts_dim)
        if not view.strictly_monotonic:
            entered = entered + rf.gather(self.log_probs, indices=view.close_id, axis=vocab_dim)
        in_chunk = rf.shift_right(labelled, axis=self.counts_dim, pad_value=float("-inf"))
        entered, in_chunk = [
            rf.pad(
                value, axes=[self.chunks_dim], padding=[padding], out_dims=[self.positions_dim], value=float("-inf")
            )[0]
            for value, padding in ((entered, (1, 0)), (in_chunk, (0, 1)))
        ]
        self._update_forward(entered, in_chunk)

    def result(self) -> SearchResult:
        """
        :return: the finished hypotheses after the last step
        """
        # with joint CTC decoding the exponent is 0 and the scores stay as they are
        found = super().result()
        scores = length_normalized(found.scores, found.lengths + 1, self.length_norm_exponent)

        return replace(found, scores=scores, cap_hits=None)


def label_sync_search(
    view: SearchView[StateT],
    *,
    beam_size: int,
    max_labels_per_chunk: int,
    recombination: str,
    joint_ctc: Optional[JointCtcDecoding] = None,
    forced_delay_frames: int = 0,
    length_norm_exponent: float = 0.0,
    record: bool = False,
) -> SearchResult:
    """
    Runs a label-synchronous beam search over a batch of utterances.

    In every step each unfinished hypothesis gets one output label or is finished. Its score combines all alignments of
    its output label sequence.

    :param view: the label scorer of a model with the output label history
    :param beam_size: the number of hypotheses kept per utterance
    :param max_labels_per_chunk: the output label cap. It has no effect with the strictly monotonic topology.
    :param recombination: "max" for the score of the best alignment or "sum" for the sum over all of them
    :param joint_ctc: the options of joint CTC decoding. The CTC prefix scores must cover all frames of the utterance.
        With None the hypotheses compete by their model scores.
    :param forced_delay_frames: the forced delay in encoder frames. No alignment has an output label in the chunks that
        lie completely within these frames.
    :param length_norm_exponent: the exponent of the length normalization. The length is the number of output labels. A
        finished hypothesis has one more for its end. With 0 there is no length normalization. Joint CTC decoding allows
        only 0.
    :param record: whether to record the loop function into a CUDA graph and replay it. The model must be on cuda.
    :return: the finished hypotheses of every utterance without the cap hits
    """
    assert beam_size >= 1 and max_labels_per_chunk >= 1, (beam_size, max_labels_per_chunk)
    assert forced_delay_frames >= 0, forced_delay_frames
    assert not view.reads_every_symbol, "the label-synchronous search needs a model with the output label history"
    assert recombination in ("max", "sum"), f"the label-synchronous search has no recombination {recombination!r}"
    if joint_ctc is not None:
        assert joint_ctc.lookahead_frames is None, "CTC prefix scores with a lookahead differ between the chunks"
        assert length_norm_exponent == 0.0, "joint CTC decoding has no length normalization"

    loop = _LabelLoop(
        view,
        beam_size=beam_size,
        max_labels_per_chunk=max_labels_per_chunk,
        recombination=recombination,
        length_norm_exponent=length_norm_exponent,
        joint_ctc=joint_ctc,
        # the chunks that lie completely within the forced delay
        num_delay_chunks=forced_delay_frames // view.chunk_size,
    )
    others = rf.logical_not(rf.logical_or(view.extends, loop.closes))
    assert not any_true(others), "the label-synchronous search needs a model without a word token"

    runner = loop.runner(record=record, compiled=False)
    unfinished = True
    while unfinished:
        if loop.make_room_for_step():
            runner.forget()
        runner.run(loop.step)
        unfinished = largest(loop.num_unfinished) > 0

    return loop.result()

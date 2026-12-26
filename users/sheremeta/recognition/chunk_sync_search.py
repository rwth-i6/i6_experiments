import math
from dataclasses import dataclass
from typing import Generic, Hashable, List, Optional, Tuple

import torch

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.nn_rf.compiled_step import CompiledParts
from i6_experiments.users.sheremeta.nn_rf.graph_step import GraphRecorder, assign
from i6_experiments.users.sheremeta.recognition.decoder_protocol import SearchView, StateT
from i6_experiments.users.sheremeta.recognition.fixed_sizes import next_num_frames
from i6_experiments.users.sheremeta.recognition.search_rf import (
    initial_scores,
    largest,
    recombine_candidates,
    recombine_extensions,
    write_at,
)

# label positions by which the buffer of the label sequences grows
_LABEL_BLOCK = 64


@dataclass(frozen=True)
class ChunkSyncResult:
    """
    The hypotheses of :func:`chunk_sync_search`, best first.

    :param labels: [batch..., beam, labels] their label sequences, written up to their lengths
    :param lengths: [batch..., beam] the lengths
    :param scores: [batch..., beam] their log scores, -inf for an entry without a hypothesis
    :param cap_hits: [batch...] the chunks in which hypotheses reached the label cap and had to close
    :param beam_dim: the hypotheses of a sequence
    :param labels_dim: the label positions
    """

    labels: Tensor
    lengths: Tensor
    scores: Tensor
    cap_hits: Tensor
    beam_dim: Dim
    labels_dim: Dim


class _ChunkLoop(Generic[StateT]):
    """
    The hypotheses of :func:`chunk_sync_search` on tensors that keep their storage, and the parts of its loop.

    Every hypothesis of a sequence is in a slot. The first half of the slots is for the closed hypotheses of a chunk and
    the second half for the open ones. At the end of the chunk its closed hypotheses go into the second half, since they
    are the open ones of the next, and what is left in the first half has no score any more. The model works on the
    second half alone. A part computes all its values first and then writes them, so it can be recorded once and
    replayed.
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
    ):
        """
        :param view: the model over the encoder output of a batch
        :param beam_size: hypotheses in a list
        :param max_labels_per_chunk: the label cap
        :param two_lists: whether the closed and the open hypotheses have a list each
        :param recombination: "none", "max" or "sum"
        :param margin: a sequence goes on while its open hypotheses score at least its weakest closed one plus this
        """
        self.view = view
        self.beam_size = beam_size
        self.max_labels_per_chunk = max_labels_per_chunk
        self.two_lists = two_lists
        self.recombination = recombination
        self.margin = margin

        batch_dims, num_chunks, device = list(view.batch_dims), view.num_chunks, view.num_chunks.device
        self.closed_dim, self.open_dim = Dim(beam_size, name="closed"), Dim(beam_size, name="open")
        self.slots_dim, self.labels_dim = Dim(2 * beam_size, name="slots"), Dim(_LABEL_BLOCK, name="labels")
        closed_dims, open_dims, slots_dims = [
            [*batch_dims, dim] for dim in (self.closed_dim, self.open_dim, self.slots_dim)
        ]

        # the label sequence of the hypothesis in every slot, 0 past its length, and the state of the model
        self.labels = rf.zeros([*slots_dims, self.labels_dim], dtype="int32", device=device, sparse_dim=view.vocab_dim)
        self.lengths = rf.zeros(slots_dims, dtype="int32", device=device)
        self.state = view.start(self.slots_dim)

        # a sequence that is over stays at its last chunk, one without a chunk at index 0
        self.last_chunk = rf.clip_by_value(num_chunks - 1, clip_value_min=0)
        self.index = rf.full(dims=(), fill_value=-1, dtype=num_chunks.dtype, device=device)
        self.chunk = rf.zeros(batch_dims, dtype=num_chunks.dtype, device=device)
        self.active = rf.zeros(batch_dims, dtype="bool", device=device)

        # the labels the open hypotheses have got in the chunk, and the chunks that ended at the label cap
        self.step = rf.zeros((), dtype="int32", device=device)
        self.cap_hits = rf.zeros(batch_dims, dtype="int32", device=device)

        # the scores between two chunks and in the chunk, without a sum a closed hypothesis is its own best member
        self.scores = rf.zeros(open_dims, dtype="float32", device=device)
        self.open_scores = rf.zeros(open_dims, dtype="float32", device=device)
        self.closed_scores = rf.zeros(closed_dims, dtype="float32", device=device)
        self.closed_best = rf.zeros(closed_dims, dtype="float32", device=device)
        assign(self.scores, initial_scores(batch_dims, self.open_dim, device=device))

        # the slots of both halves
        self.closed_half, self.open_half = rf.split(
            rf.range_over_dim(self.slots_dim, dtype="int64", device=device),
            axis=self.slots_dim,
            out_dims=[self.closed_dim, self.open_dim],
        )

        # the slot every hypothesis comes from, the label an open one gets and the length of the longest one with it
        self.closed_slots = rf.zeros(closed_dims, dtype="int64", device=device, sparse_dim=self.slots_dim)
        self.open_slots = rf.zeros(open_dims, dtype="int64", device=device, sparse_dim=self.slots_dim)
        self.label = rf.zeros(open_dims, dtype="int32", device=device, sparse_dim=view.vocab_dim)
        self.longest = rf.zeros((), dtype="int32", device=device)

    def _moved(self, slots: Tensor, half: Tensor) -> Tuple[Tensor, Tensor, StateT]:
        """
        Finds what goes into one half of the slots, for a sequence that is over what is there already.

        :param slots: [batch..., half] the slot every hypothesis comes from
        :param half: [half] the slot it goes into
        :return: the label sequences of the hypotheses, their lengths and the state of the model
        """
        slots = rf.where(self.active, slots, half)
        labels = rf.gather(self.labels, indices=slots, axis=self.slots_dim)
        lengths = rf.gather(self.lengths, indices=slots, axis=self.slots_dim)
        return labels, lengths, self.view.select(self.state, slots)

    def _write(self, half: Tensor, labels: Tensor, lengths: Tensor, state: StateT) -> None:
        """
        Writes hypotheses into one half of the slots.

        :param half: [half] the slots they go into
        :param labels: [batch..., half, labels] their label sequences
        :param lengths: [batch..., half] the lengths
        :param state: the state of the model
        """
        assign(self.labels, labels, indices=half)
        assign(self.lengths, lengths, indices=half)
        self.view.assign(self.state, state, slots=half)

    def _one_list(self, closed: Tensor, opened: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Leaves the best of the closed and open hypotheses together, as many as one list holds.

        :param closed: [batch..., closed] the scores of the closed hypotheses
        :param opened: [batch..., open] the scores of the open hypotheses
        :return: both scores, -inf for every hypothesis that drops out
        """
        scores, dim = rf.concat((closed, self.closed_dim), (opened, self.open_dim))
        scores = rf.where(rf.top_k_mask(scores, axis=dim, k=self.beam_size), scores, float("-inf"))
        closed, opened = rf.split(scores, axis=dim, out_dims=[self.closed_dim, self.open_dim])
        return closed, opened

    def enter(self) -> None:
        """Moves the sequences on to their next chunk, where the closed hypotheses of the last one are open."""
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
        Finds the best closed hypotheses, after every open one closed too, and the best extensions of the open ones by a
        label. The slots stay as they are.
        """
        closed_dim, open_dim, slots_dim, vocab_dim = self.closed_dim, self.open_dim, self.slots_dim, self.view.vocab_dim
        cand = self.open_scores + self.view.log_probs(self.view.select(self.state, self.open_half), self.chunk)

        # every open hypothesis closes, the best closed hypotheses stay
        closing = rf.gather(cand, indices=self.view.close_id, axis=vocab_dim)
        all_scores, _ = rf.concat((self.closed_scores, closed_dim), (closing, open_dim), out_dim=slots_dim)
        all_best, _ = rf.concat((self.closed_best, closed_dim), (closing, open_dim), out_dim=slots_dim)
        if self.recombination != "none":
            all_scores = recombine_candidates(
                all_scores, [self.labels, self.lengths], axis=slots_dim, mode=self.recombination, rank_by=all_best
            )
            all_best = rf.where(rf.is_finite(all_scores), all_best, float("-inf"))
        closed_scores, closed_slots, _ = rf.top_k(all_scores, axis=slots_dim, k_dim=closed_dim)
        assert isinstance(closed_slots, Tensor), "top_k over one axis gives one index"
        closed_best = rf.gather(all_best, indices=closed_slots, axis=slots_dim)

        # the best extensions by a label stay open, at the label cap there are none
        at_cap = rf.compare(self.step, ">=", self.max_labels_per_chunk)
        had_to_close = rf.logical_and(rf.reduce_any(rf.is_finite(self.open_scores), axis=open_dim), at_cap)
        extends = rf.logical_and(self.view.extends, rf.logical_not(at_cap))
        open_scores, indices, _ = rf.top_k(
            rf.where(extends, cand, float("-inf")), axis=[open_dim, vocab_dim], k_dim=open_dim
        )
        assert isinstance(indices, (list, tuple)), "top_k over two axes gives an index per axis"
        parent, label = indices
        if not self.two_lists:
            closed_scores, open_scores = self._one_list(closed_scores, open_scores)
            closed_best = rf.where(rf.is_finite(closed_scores), closed_best, float("-inf"))

        # a sequence goes on while its open hypotheses can change the closed ones, with one list while it has any
        reduce_open = rf.reduce_logsumexp if self.recombination == "sum" else rf.reduce_max
        reach = reduce_open(open_scores, axis=open_dim)
        weakest = rf.reduce_min(closed_scores, axis=closed_dim)
        goes_on = rf.logical_and(self.active, reach >= weakest + self.margin)
        open_scores = rf.where(goes_on, open_scores, float("-inf"))

        # an open hypothesis comes from the second half of the slots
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
        """Moves the hypotheses that :meth:`score` found into their slots and gives every open one its label."""
        closed = self._moved(self.closed_slots, self.closed_half)
        labels, lengths, state = self._moved(self.open_slots, self.open_half)
        extended = rf.is_finite(self.open_scores)
        label = rf.where(extended, self.label, 0)
        labels = write_at(labels, axis=self.labels_dim, pos=lengths, value=label, mask=extended)
        state = self.view.advance(state, label, extended, self.chunk)

        self._write(self.closed_half, *closed)
        self._write(self.open_half, labels, lengths + rf.cast(extended, "int32"), state)
        assign(self.step, self.step + 1)

    def leave(self) -> None:
        """Ends the chunk with its closed hypotheses in the second half of the slots, a sequence that is over stays."""
        slots, scores = [
            rf.replace_dim(value, in_dim=self.closed_dim, out_dim=self.open_dim)[0]
            for value in (self.closed_slots, self.closed_scores)
        ]
        labels, lengths, state = self._moved(slots, self.open_half)
        state = self.view.close(state, rf.logical_and(rf.is_finite(scores), self.active), self.chunk)

        self._write(self.open_half, labels, lengths, state)
        assign(self.scores, rf.where(self.active, scores, self.scores))

    def make_room(self, *, longest: int = 0, closes: bool = False) -> bool:
        """
        Makes room for the next symbol of the hypotheses, on the host.

        :param longest: the length of the longest hypothesis after the symbol, 0 where they get no label
        :param closes: whether the symbol is the close symbol
        :return: whether a tensor of the loop got other storage
        """
        assert self.labels_dim.dimension is not None
        grows = longest > self.labels_dim.dimension
        if grows:
            self.labels, (self.labels_dim,) = rf.pad(
                self.labels, axes=[self.labels_dim], padding=[(0, _LABEL_BLOCK)], value=0
            )

        old, self.state = self.state, self.view.with_room(self.state, closes=closes)
        return grows or self.state is not old

    def result(self) -> ChunkSyncResult:
        """
        :return: the closed hypotheses of the last chunk of every sequence
        """
        return ChunkSyncResult(
            labels=rf.gather(self.labels, indices=self.open_half, axis=self.slots_dim),
            lengths=rf.gather(self.lengths, indices=self.open_half, axis=self.slots_dim),
            scores=self.scores,
            cap_hits=self.cap_hits,
            beam_dim=self.open_dim,
            labels_dim=self.labels_dim,
        )


class _FrameLoop(Generic[StateT]):
    """
    The hypotheses of :func:`chunk_sync_search` for a strictly monotonic model on tensors that keep their storage, and
    the part of its loop. Every hypothesis of a sequence is in a slot and takes one symbol in every frame, and the best
    hypotheses go into the slots. The part computes all its values first and then writes them, so it can be recorded
    once and replayed.
    """

    def __init__(
        self, view: SearchView[StateT], *, beam_size: int, recombination: str, max_symbols: Optional[int] = None
    ):
        """
        :param view: the model over the encoder output of a batch, strictly monotonic
        :param beam_size: hypotheses of a sequence
        :param recombination: "none", "max" or "sum"
        :param max_symbols: the frames the state of the model has room for from the start, None for a state that grows
        """
        self.view = view
        self.beam_size = beam_size
        self.recombination = recombination

        batch_dims, num_chunks, device = list(view.batch_dims), view.num_chunks, view.num_chunks.device
        self.slots_dim, self.picked_dim = Dim(beam_size, name="slots"), Dim(beam_size, name="picked")
        self.labels_dim = Dim(_LABEL_BLOCK, name="labels")
        slots_dims = [*batch_dims, self.slots_dim]

        # the label sequence of the hypothesis in every slot, 0 past its length, its score and the state of the model
        self.labels = rf.zeros([*slots_dims, self.labels_dim], dtype="int32", device=device, sparse_dim=view.vocab_dim)
        self.lengths = rf.zeros(slots_dims, dtype="int32", device=device)
        self.scores = rf.zeros(slots_dims, dtype="float32", device=device)
        assign(self.scores, initial_scores(batch_dims, self.slots_dim, device=device))
        self.state = view.start(self.slots_dim, max_symbols=max_symbols)

        # a sequence that is over stays at its last frame, one without a frame at index 0
        self.last_chunk = rf.clip_by_value(num_chunks - 1, clip_value_min=0)
        self.index = rf.full(dims=(), fill_value=-1, dtype=num_chunks.dtype, device=device)

        # the slot every picked hypothesis goes into, and on the host the most labels a hypothesis has after the frame
        self.into = rf.set_sparse_dim(rf.range_over_dim(self.picked_dim, dtype="int64", device=device), self.slots_dim)
        self.most_labels = 0

    @property
    def program(self) -> Hashable:
        """
        :return: what the part does besides the sizes of its tensors (see ``CompiledParts``)
        """
        return self.view.program, self.beam_size, self.recombination

    def tensors(self) -> List[torch.Tensor]:
        """
        :return: every tensor the part reads or writes and does not make itself
        """
        found: List[torch.Tensor] = []
        for tensor in (self.labels, self.lengths, self.scores, self.last_chunk, self.index, self.into):
            assert isinstance(tensor.raw_tensor, torch.Tensor)
            found.append(tensor.raw_tensor)

        return [*found, *self.view.tensors(self.state)]

    def step(self) -> None:
        """Gives every hypothesis every symbol of the next frame and keeps the best of them."""
        view, slots_dim, vocab_dim = self.view, self.slots_dim, self.view.vocab_dim
        index = self.index + 1
        active = rf.compare(view.num_chunks, ">", index)
        chunk = rf.clip_by_value(self.last_chunk, clip_value_max=index)
        state = view.enter_chunk(self.state, chunk, active)

        # every hypothesis with every symbol, those with the same label sequence recombined
        cand = self.scores + view.log_probs(state, chunk)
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

        scores, indices, _ = rf.top_k(cand, axis=[slots_dim, vocab_dim], k_dim=self.picked_dim)
        assert isinstance(indices, (list, tuple)), "top_k over two axes gives an index per axis"

        # a sequence that is over keeps its hypotheses, a live hypothesis of the others takes its symbol
        parent, symbol = indices
        parent = rf.where(active, parent, self.into)
        scores = rf.where(active, scores, rf.gather(self.scores, indices=parent, axis=slots_dim))
        symbol = rf.set_sparse_dim(rf.cast(symbol, "int32"), vocab_dim)
        takes = rf.logical_and(active, rf.is_finite(scores))
        grows = rf.logical_and(takes, rf.gather(view.extends, indices=symbol, axis=vocab_dim))
        lengths = rf.gather(self.lengths, indices=parent, axis=slots_dim)
        labels = rf.gather(self.labels, indices=parent, axis=slots_dim)
        labels = write_at(labels, axis=self.labels_dim, pos=lengths, value=symbol, mask=grows)
        stepped = view.advance(view.select(state, parent), symbol, takes, chunk)

        assign(self.index, index)
        assign(self.labels, labels, indices=self.into)
        assign(self.lengths, lengths + rf.cast(grows, "int32"), indices=self.into)
        assign(self.scores, scores, indices=self.into)
        view.assign(self.state, stepped, slots=self.into)

    def make_room(self) -> bool:
        """
        Makes room for the symbols of the next frame, on the host. A hypothesis gets at most one label per frame, so the
        longest label sequence is read only where that bound passes the buffer.

        :return: whether a tensor of the loop got other storage
        """
        assert self.labels_dim.dimension is not None

        self.most_labels += 1
        grows = False
        if self.most_labels > self.labels_dim.dimension:
            self.most_labels = largest(self.lengths) + 1
            grows = self.most_labels > self.labels_dim.dimension

        if grows:
            self.labels, (self.labels_dim,) = rf.pad(
                self.labels, axes=[self.labels_dim], padding=[(0, _LABEL_BLOCK)], value=0
            )

        old, self.state = self.state, self.view.with_room(self.state, closes=False)

        return grows or self.state is not old

    def result(self) -> ChunkSyncResult:
        """
        :return: the hypotheses after the last frame of every sequence
        """
        return ChunkSyncResult(
            labels=self.labels,
            lengths=self.lengths,
            scores=self.scores,
            cap_hits=rf.zeros(self.view.batch_dims, dtype="int32", device=self.scores.device),
            beam_dim=self.slots_dim,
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
    record: bool = False,
    compiled: bool = False,
) -> ChunkSyncResult:
    """
    Searches the chunks of every sequence in their order.

    A hypothesis is open until it closes the chunk. Label step by label step every open hypothesis closes or goes on by
    a label, and the best hypotheses stay. With two lists these are the best closed ones and the best open ones, with
    one list closed and open hypotheses compete for the same places. At the label cap an open hypothesis can only
    close, at the log prob the model gives the close symbol. The closed hypotheses of a chunk are the open ones of the
    next.

    Recombination leaves one of the closed hypotheses with equal label sequences. The best of them goes on with its
    model state, under max with its own score and under sum with the sum of all their scores.

    A sequence leaves the chunk once no hypothesis is open. With two lists it also leaves once the open ones are too
    unlikely to change the closed ones. Without recombination and under max that is when the best open hypothesis is
    below the weakest closed one, and under sum when all open hypotheses together are below ``sum_stop_ratio`` times
    the weakest closed one.

    A strictly monotonic model takes one symbol in every chunk. Every hypothesis goes on by every symbol, and the best
    hypotheses stay in one list after every chunk, recombined as the closed ones, without the label cap and the stop.

    :param view: the model over the encoder output of a batch
    :param beam_size: hypotheses in a list
    :param max_labels_per_chunk: the label cap, the most labels a hypothesis gets in one chunk
    :param two_lists: whether the closed and the open hypotheses have a list each, else they share one
    :param recombination: "none", "max" or "sum"
    :param sum_stop_ratio: the ratio under sum with two lists, with 0 every sequence stays in every chunk up to the
        label cap
    :param record: whether the parts of the loop are recorded into CUDA graphs and replayed, which wants the model on
        cuda
    :param compiled: whether the part of the loop is compiled, for a strictly monotonic model whose batch has one of a
        few sizes (``fixed_sizes``). With ``record`` the compiled part is what is recorded
    :return: the closed hypotheses of the last chunk of every sequence
    """
    assert beam_size >= 1 and max_labels_per_chunk >= 1, (beam_size, max_labels_per_chunk)
    assert recombination in ("none", "max", "sum"), recombination
    assert 0.0 <= sum_stop_ratio <= 1.0, sum_stop_ratio
    assert not compiled or view.strictly_monotonic, "only the frame loop is compiled"

    if view.strictly_monotonic:
        num_frames = largest(view.num_chunks)
        # the state of a compiled loop has room for every frame from the start and keeps its size
        max_symbols = next_num_frames(num_frames) if compiled else None
        frames = _FrameLoop(view, beam_size=beam_size, recombination=recombination, max_symbols=max_symbols)
        # after the state, which takes its memory from the cache that a new recorder empties
        recorder = GraphRecorder(record=record)
        runner = CompiledParts(frames.tensors, program=frames.program, recorder=recorder) if compiled else recorder
        for _ in range(num_frames):
            if frames.make_room():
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
    )
    # after the state, which takes its memory from the cache that a new recorder empties
    recorder = GraphRecorder(record=record)
    for _ in range(largest(view.num_chunks)):
        recorder.run(loop.enter)

        # one label step after another, up to the cap or until no sequence goes on
        while True:
            recorder.run(loop.score)
            longest = largest(loop.longest)
            if longest == 0:
                break
            if loop.make_room(longest=longest):
                recorder.forget()
            recorder.run(loop.extend)

        if loop.make_room(closes=True):
            recorder.forget()
        recorder.run(loop.leave)

    return loop.result()

import math
from dataclasses import dataclass
from typing import Generic, Hashable, List, Optional, Tuple, Union

import torch

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.nn_rf.compiled_step import CompiledParts
from i6_experiments.users.sheremeta.nn_rf.graph_step import GraphRecorder, assign
from i6_experiments.users.sheremeta.recognition.decoder_protocol import SearchView, StateT
from i6_experiments.users.sheremeta.recognition.search_rf import (
    initial_scores,
    largest,
    recombine_candidates,
    recombine_extensions,
    write_at,
)

# the label tensor gets this many more positions whenever a label sequence no longer fits
_LABEL_BLOCK = 64


@dataclass(frozen=True)
class ChunkSyncResult:
    """
    The hypotheses of :func:`chunk_sync_search` with the best one first.

    :param labels: [batch..., beam, labels] the label sequences padded with 0
    :param lengths: [batch..., beam] the lengths
    :param scores: [batch..., beam] the log scores with -inf for an entry without a hypothesis
    :param cap_hits: [batch...] the number of chunks in which a hypothesis reached the label cap and had to close
    :param beam_dim: the hypotheses of a sequence
    :param labels_dim: the label positions
    """

    labels: Tensor
    lengths: Tensor
    scores: Tensor
    cap_hits: Tensor
    beam_dim: Dim
    labels_dim: Dim


class _Loop(Generic[StateT]):
    """
    Base class of the two loops of :func:`chunk_sync_search`. It holds the tensors with the label sequence, its length
    and the model state of every hypothesis.

    The dim for the hypotheses of a sequence has a fixed size. A slot is one entry of this dim.

    A subclass splits its loop into methods that can be compiled and recorded (see :meth:`runner`). Such a method is
    called a part. A part computes its results from the tensors and then overwrites the tensors with them. It never
    replaces a tensor by a new one because a recorded CUDA graph always uses the memory addresses of its recording.
    """

    def __init__(
        self,
        view: SearchView[StateT],
        *,
        num_slots: int,
        beam_size: int,
        recombination: str,
        num_symbols: Optional[int],
    ):
        """
        :param view: the model over the encoder output of a batch
        :param num_slots: the number of slots per sequence
        :param beam_size: the number of hypotheses that a list keeps (see :func:`chunk_sync_search`)
        :param recombination: "none", "max" or "sum"
        :param num_symbols: the number of symbols per hypothesis that the tensors are allocated for. With None they
            start small and are replaced by larger ones when a hypothesis gets more symbols (see :meth:`make_room`).
        """
        self.view = view
        self.beam_size = beam_size
        self.recombination = recombination

        num_chunks, device = view.num_chunks, view.num_chunks.device
        self.slots_dim = Dim(num_slots, name="slots")
        self.labels_dim = Dim(_LABEL_BLOCK if num_symbols is None else num_symbols, name="labels")
        slots_dims = [*view.batch_dims, self.slots_dim]

        # the label sequence, its length and the model state for every slot
        # a label sequence is padded with 0
        self.labels = rf.zeros([*slots_dims, self.labels_dim], dtype="int32", device=device, sparse_dim=view.vocab_dim)
        self.lengths = rf.zeros(slots_dims, dtype="int32", device=device)
        self.state = view.start(self.slots_dim, num_symbols=num_symbols)

        # the index of the last chunk of every sequence (0 for a sequence without chunks)
        # the index of the current chunk (-1 before the first one)
        self.last_chunk = rf.clip_by_value(num_chunks - 1, clip_value_min=0)
        self.index = rf.full(dims=(), fill_value=-1, dtype=num_chunks.dtype, device=device)

    @property
    def program(self) -> Hashable:
        """
        :return: a key of the settings that the operations of the parts depend on. Loops with the same key and the same
            tensor sizes share their compiled parts (see ``CompiledParts``).
        """
        return self.view.program, self.beam_size, self.recombination

    def tensors(self) -> List[torch.Tensor]:
        """
        :return: all tensors that the parts read or overwrite. The tensors that a part makes itself are left out.
        """
        found: List[torch.Tensor] = []
        for value in vars(self).values():
            if isinstance(value, Tensor):
                assert isinstance(value.raw_tensor, torch.Tensor)
                found.append(value.raw_tensor)

        return [*found, *self.view.tensors(self.state)]

    def runner(self, *, record: bool, compiled: bool) -> Union[GraphRecorder, CompiledParts]:
        """
        :param record: whether to record the parts into CUDA graphs
        :param compiled: whether to compile the parts
        :return: the object that runs the parts
        """
        # made after the tensors of the loop because it empties the memory cache that they are allocated from
        recorder = GraphRecorder(record=record)

        return CompiledParts(self.tensors, program=self.program, recorder=recorder) if compiled else recorder

    def make_room(self, *, longest: int = 0, closes: bool = False) -> bool:
        """
        Replaces the tensors of the hypotheses by larger ones if the next symbol does not fit into them. This happens
        between two parts.

        :param longest: the length of the longest label sequence with the next symbol. It is 0 if no hypothesis gets a
            label.
        :param closes: whether the next symbol is the close symbol
        :return: whether a tensor was replaced. The runner then has to forget the old tensors.
        """
        assert self.labels_dim.dimension is not None
        grows = longest > self.labels_dim.dimension
        if grows:
            self.labels, (self.labels_dim,) = rf.pad(
                self.labels, axes=[self.labels_dim], padding=[(0, _LABEL_BLOCK)], value=0
            )

        old, self.state = self.state, self.view.with_room(self.state, closes=closes)
        return grows or self.state is not old


class _ChunkLoop(_Loop[StateT]):
    """
    The loop for models that can take several labels in one chunk.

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
        num_symbols: Optional[int],
    ):
        """
        :param view: the model over the encoder output of a batch
        :param beam_size: the number of hypotheses that a list keeps
        :param max_labels_per_chunk: the label cap
        :param two_lists: whether the closed and the open hypotheses have a list each
        :param recombination: "none", "max" or "sum"
        :param margin: a sequence goes on in a chunk while the score of its open hypotheses is at least the score of its
            worst closed hypothesis plus this margin
        :param num_symbols: the number of symbols per hypothesis that the tensors are allocated for. With None they
            start small.
        """
        super().__init__(
            view, num_slots=2 * beam_size, beam_size=beam_size, recombination=recombination, num_symbols=num_symbols
        )
        self.max_labels_per_chunk = max_labels_per_chunk
        self.two_lists = two_lists
        self.margin = margin

        batch_dims, num_chunks, device = list(view.batch_dims), view.num_chunks, view.num_chunks.device
        self.closed_dim, self.open_dim = Dim(beam_size, name="closed"), Dim(beam_size, name="open")
        closed_dims, open_dims = [[*batch_dims, dim] for dim in (self.closed_dim, self.open_dim)]

        # the current chunk of every sequence and whether the sequence is unfinished
        self.chunk = rf.zeros(batch_dims, dtype=num_chunks.dtype, device=device)
        self.active = rf.zeros(batch_dims, dtype="bool", device=device)

        # the number of labels that the open hypotheses already have in the chunk
        # the number of chunks in which a hypothesis reached the label cap
        self.step = rf.zeros((), dtype="int32", device=device)
        self.cap_hits = rf.zeros(batch_dims, dtype="int32", device=device)

        # the scores at the start of the chunk and those of the open and the closed hypotheses in it
        # closed_best is the best score among the hypotheses that were recombined into a closed one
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
        # the slots of the picked hypotheses, the next label of the open ones and the longest length with this label
        self.closed_slots = rf.zeros(closed_dims, dtype="int64", device=device, sparse_dim=self.slots_dim)
        self.open_slots = rf.zeros(open_dims, dtype="int64", device=device, sparse_dim=self.slots_dim)
        self.label = rf.zeros(open_dims, dtype="int32", device=device, sparse_dim=view.vocab_dim)
        self.longest = rf.zeros((), dtype="int32", device=device)

    @property
    def program(self) -> Hashable:
        return super().program, self.max_labels_per_chunk, self.two_lists, self.margin

    def _moved(self, slots: Tensor, half: Tensor) -> Tuple[Tensor, Tensor, StateT]:
        """
        Reads the hypotheses that go into one half of the slots. A finished sequence keeps those it already has there.

        :param slots: [batch..., half] the slots that the hypotheses are in now
        :param half: [half] the slots that they go into
        :return: the label sequences, their lengths and the model state
        """
        slots = rf.where(self.active, slots, half)
        labels = rf.gather(self.labels, indices=slots, axis=self.slots_dim)
        lengths = rf.gather(self.lengths, indices=slots, axis=self.slots_dim)
        return labels, lengths, self.view.select(self.state, slots)

    def _write(self, half: Tensor, labels: Tensor, lengths: Tensor, state: StateT) -> None:
        """
        Writes hypotheses into one half of the slots.

        :param half: [half] the slots of this half
        :param labels: [batch..., half, labels] the label sequences
        :param lengths: [batch..., half] their lengths
        :param state: the model state
        """
        assign(self.labels, labels, indices=half)
        assign(self.lengths, lengths, indices=half)
        self.view.assign(self.state, state, slots=half)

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
        """Starts the next chunk of every sequence. Its open hypotheses are the closed ones of the chunk before."""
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
        Scores every symbol for the open hypotheses and picks the best closed hypotheses and the best open ones. An open
        hypothesis with the close symbol competes with those that closed earlier in the chunk. This does not change the
        label sequences or the model state.
        """
        closed_dim, open_dim, slots_dim, vocab_dim = self.closed_dim, self.open_dim, self.slots_dim, self.view.vocab_dim
        cand = self.open_scores + self.view.log_probs(self.view.select(self.state, self.open_half), self.chunk)

        # close every open hypothesis and pick the best closed ones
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

        # pick the best open hypotheses with one more label
        # at the label cap there are none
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

        # a sequence goes on while its open hypotheses can change the closed ones
        # with one list it goes on while it has an open hypothesis
        reduce_open = rf.reduce_logsumexp if self.recombination == "sum" else rf.reduce_max
        reach = reduce_open(open_scores, axis=open_dim)
        weakest = rf.reduce_min(closed_scores, axis=closed_dim)
        goes_on = rf.logical_and(self.active, reach >= weakest + self.margin)
        open_scores = rf.where(goes_on, open_scores, float("-inf"))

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
        """Copies the hypotheses that :meth:`score` picked into their slots and appends the label of every open one."""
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
        """
        Ends the chunk and copies its closed hypotheses into the second half of the slots. A finished sequence keeps
        the hypotheses it already has there.
        """
        slots, scores = [
            rf.replace_dim(value, in_dim=self.closed_dim, out_dim=self.open_dim)[0]
            for value in (self.closed_slots, self.closed_scores)
        ]
        labels, lengths, state = self._moved(slots, self.open_half)
        state = self.view.close(state, rf.logical_and(rf.is_finite(scores), self.active), self.chunk)

        self._write(self.open_half, labels, lengths, state)
        assign(self.scores, rf.where(self.active, scores, self.scores))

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


class _FrameLoop(_Loop[StateT]):
    """
    The loop for strictly monotonic models. In every frame each hypothesis takes one symbol and the best ``beam_size``
    hypotheses of a sequence are kept.
    """

    def __init__(self, view: SearchView[StateT], *, beam_size: int, recombination: str, num_symbols: Optional[int]):
        """
        :param view: the strictly monotonic model over the encoder output of a batch
        :param beam_size: the number of hypotheses kept per sequence
        :param recombination: "none", "max" or "sum"
        :param num_symbols: the number of symbols per hypothesis that the tensors are allocated for. With None they
            start small.
        """
        super().__init__(
            view, num_slots=beam_size, beam_size=beam_size, recombination=recombination, num_symbols=num_symbols
        )
        batch_dims, device = list(view.batch_dims), view.num_chunks.device
        self.picked_dim = Dim(beam_size, name="picked")

        self.scores = rf.zeros([*batch_dims, self.slots_dim], dtype="float32", device=device)
        assign(self.scores, initial_scores(batch_dims, self.slots_dim, device=device))

        # the slots that the picked hypotheses are written into
        # an upper bound of the lengths that needs no read from the device
        self.into = rf.set_sparse_dim(rf.range_over_dim(self.picked_dim, dtype="int64", device=device), self.slots_dim)
        self.most_labels = 0

    def step(self) -> None:
        """Extends every hypothesis by every symbol in the next frame and keeps the best ones."""
        view, slots_dim, vocab_dim = self.view, self.slots_dim, self.view.vocab_dim
        index = self.index + 1
        active = rf.compare(view.num_chunks, ">", index)
        chunk = rf.clip_by_value(self.last_chunk, clip_value_max=index)
        state = view.enter_chunk(self.state, chunk, active)

        # extend every hypothesis by every symbol and recombine those with the same label sequence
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

        # a finished sequence keeps its hypotheses
        # in the other sequences every hypothesis with a finite score takes its symbol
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

    def make_room_for_frame(self) -> bool:
        """
        Replaces the tensors of the hypotheses by larger ones if the next symbol may not fit into them. A hypothesis
        gets at most one label per frame. The lengths are read from the device only when this bound exceeds the size of
        the label tensor.

        :return: whether a tensor was replaced
        """
        assert self.labels_dim.dimension is not None

        self.most_labels += 1
        if self.most_labels > self.labels_dim.dimension:
            self.most_labels = largest(self.lengths) + 1

        return self.make_room(longest=self.most_labels)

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
    Runs a beam search over the chunks of every sequence in their order.

    A hypothesis is open until it closes the chunk. In every label step each open hypothesis closes or goes on by a
    label and the best hypotheses stay. With two lists these are the best closed ones and the best open ones. With one
    list they are the best of all closed and open ones together. At the label cap an open hypothesis can only close. It
    closes at the log prob that the model gives the close symbol. The closed hypotheses of a chunk are the open ones of
    the next.

    Recombination leaves one of the closed hypotheses with equal label sequences. The best of them goes on with its
    model state. Under max it keeps its own score. Under sum it gets the sum of all their scores.

    A sequence leaves the chunk once no hypothesis is open. With two lists it also leaves once the open ones are too
    unlikely to change the closed ones. Without recombination and under max this is when the best open hypothesis is
    below the weakest closed one. Under sum it is when all open hypotheses together are below ``sum_stop_ratio`` times
    the weakest closed one.

    A strictly monotonic model takes one symbol in every chunk. Every hypothesis goes on by every symbol. The best
    hypotheses stay in one list after every chunk and are recombined like the closed ones. The label cap and the stop
    are not used.

    :param view: the model over the encoder output of a batch
    :param beam_size: the number of hypotheses that a list keeps
    :param max_labels_per_chunk: the label cap. A hypothesis gets at most this many labels in one chunk.
    :param two_lists: whether the closed and the open hypotheses have a list each. Otherwise they share one.
    :param recombination: "none", "max" or "sum"
    :param sum_stop_ratio: the ratio under sum with two lists. With 0 every sequence stays in every chunk up to the
        label cap.
    :param record: whether to record the parts of the loop into CUDA graphs and replay them. The model must be on cuda.
    :param compiled: whether to compile the parts of the loop. The batch should have one of a few sizes (see
        ``fixed_sizes``). With ``record`` the compiled parts are recorded.
    :return: the closed hypotheses of the last chunk of every sequence
    """
    assert beam_size >= 1 and max_labels_per_chunk >= 1, (beam_size, max_labels_per_chunk)
    assert recombination in ("none", "max", "sum"), recombination
    assert 0.0 <= sum_stop_ratio <= 1.0, sum_stop_ratio

    # the tensors of a compiled loop are allocated for the whole search because larger ones need new compiled parts
    if view.strictly_monotonic:
        num_symbols = view.num_frames if compiled else None
        frames = _FrameLoop(view, beam_size=beam_size, recombination=recombination, num_symbols=num_symbols)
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
        # enough for half as many labels as there are frames
        num_symbols=view.num_frames // 2 if compiled else None,
    )
    runner = loop.runner(record=record, compiled=compiled)
    for _ in range(largest(view.num_chunks)):
        runner.run(loop.enter)

        # take label steps up to the cap or until no sequence goes on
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

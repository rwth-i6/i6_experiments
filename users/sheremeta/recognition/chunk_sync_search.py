import math
from dataclasses import dataclass, replace
from typing import Generic, Tuple

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.recognition.decoder_protocol import SearchView, StateT
from i6_experiments.users.sheremeta.recognition.search_rf import (
    initial_scores,
    largest,
    recombine_candidates,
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


@dataclass(frozen=True)
class _Slots(Generic[StateT]):
    """
    The hypotheses of every sequence without their scores.

    :param dim: the slots, the first half for the closed hypotheses of a chunk and the second half for the open ones
    :param labels: [batch..., slots, labels] the label sequences, 0 past their lengths
    :param lengths: [batch..., slots] the lengths
    :param labels_dim: the label positions
    :param state: the state of the model
    """

    dim: Dim
    labels: Tensor
    lengths: Tensor
    labels_dim: Dim
    state: StateT


def _select(
    view: SearchView[StateT],
    slots: _Slots[StateT],
    *,
    closed: Tuple[Tensor, Dim],
    opened: Tuple[Tensor, Dim],
    active: Tensor,
) -> _Slots[StateT]:
    """
    :param view: the model
    :param slots: the slots
    :param closed: the slot every closed hypothesis comes from, and the dim of the closed hypotheses
    :param opened: the slot every open hypothesis comes from, and the dim of the open hypotheses
    :param active: [batch...] the sequences whose slots change
    :return: the new slots
    """
    dim = Dim(slots.dim.dimension, name="slots")
    sources, _ = rf.concat(closed, opened, out_dim=dim)
    sources = rf.where(active, sources, rf.range_over_dim(dim, dtype=sources.dtype, device=sources.device))
    return _Slots(
        dim=dim,
        labels=rf.gather(slots.labels, indices=sources, axis=slots.dim),
        lengths=rf.gather(slots.lengths, indices=sources, axis=slots.dim),
        labels_dim=slots.labels_dim,
        state=view.select(slots.state, sources),
    )


def _extend(
    view: SearchView[StateT], slots: _Slots[StateT], label: Tensor, extended: Tensor, *, open_dim: Dim, longest: int
) -> _Slots[StateT]:
    """
    Extends the open hypotheses by one label each.

    :param view: the model
    :param slots: the slots
    :param label: [batch..., open] the labels
    :param extended: [batch..., open] the open hypotheses that get their label
    :param open_dim: the open hypotheses
    :param longest: the length of the longest hypothesis with its label
    :return: the slots with the labels, the other hypotheses as they were
    """
    assert open_dim.dimension is not None and slots.labels_dim.dimension is not None
    label, extended = [
        rf.pad(value, axes=[open_dim], padding=[(open_dim.dimension, 0)], value=0, out_dims=[slots.dim])[0]
        for value in (rf.cast(rf.where(extended, label, 0), "int32"), extended)
    ]

    labels, labels_dim = slots.labels, slots.labels_dim
    if longest > slots.labels_dim.dimension:
        labels, (labels_dim,) = rf.pad(labels, axes=[labels_dim], padding=[(0, _LABEL_BLOCK)], value=0)
    return replace(
        slots,
        labels=write_at(labels, axis=labels_dim, pos=slots.lengths, value=label, mask=extended),
        lengths=slots.lengths + rf.cast(extended, "int32"),
        labels_dim=labels_dim,
        state=view.advance(slots.state, label, extended),
    )


def _one_list(closed: Tensor, opened: Tensor, *, closed_dim: Dim, open_dim: Dim) -> Tuple[Tensor, Tensor]:
    """
    Leaves the best of the closed and open hypotheses together, as many as one list holds.

    :param closed: [batch..., closed] the scores of the closed hypotheses
    :param opened: [batch..., open] the scores of the open hypotheses
    :param closed_dim: the closed hypotheses
    :param open_dim: the open hypotheses
    :return: both scores, -inf for every hypothesis that drops out
    """
    assert closed_dim.dimension is not None
    scores, dim = rf.concat((closed, closed_dim), (opened, open_dim))
    scores = rf.where(rf.top_k_mask(scores, axis=dim, k=closed_dim.dimension), scores, float("-inf"))
    closed, opened = rf.split(scores, axis=dim, out_dims=[closed_dim, open_dim])
    return closed, opened


def chunk_sync_search(
    view: SearchView[StateT],
    *,
    beam_size: int,
    max_labels_per_chunk: int,
    two_lists: bool,
    recombination: str,
    sum_stop_ratio: float = 1e-3,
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

    :param view: the model over the encoder output of a batch
    :param beam_size: hypotheses in a list
    :param max_labels_per_chunk: the label cap, the most labels a hypothesis gets in one chunk
    :param two_lists: whether the closed and the open hypotheses have a list each, else they share one
    :param recombination: "none", "max" or "sum"
    :param sum_stop_ratio: the ratio under sum with two lists, with 0 every sequence stays in every chunk up to the
        label cap
    :return: the closed hypotheses of the last chunk of every sequence
    """
    assert beam_size >= 1 and max_labels_per_chunk >= 1, (beam_size, max_labels_per_chunk)
    assert recombination in ("none", "max", "sum"), recombination
    assert 0.0 <= sum_stop_ratio <= 1.0, sum_stop_ratio
    margin = 0.0
    if recombination == "sum":
        margin = math.log(sum_stop_ratio) if sum_stop_ratio > 0.0 else float("-inf")

    batch_dims, vocab_dim, num_chunks = list(view.batch_dims), view.vocab_dim, view.num_chunks
    device = num_chunks.device
    closed_dim, open_dim = Dim(beam_size, name="closed"), Dim(beam_size, name="open")
    slots_dim, labels_dim = Dim(2 * beam_size, name="slots"), Dim(_LABEL_BLOCK, name="labels")
    slots = _Slots(
        dim=slots_dim,
        labels=rf.zeros([*batch_dims, slots_dim, labels_dim], dtype="int32", device=device, sparse_dim=vocab_dim),
        lengths=rf.zeros([*batch_dims, slots_dim], dtype="int32", device=device),
        labels_dim=labels_dim,
        state=view.start(slots_dim),
    )
    scores = initial_scores(batch_dims, open_dim, device=device)
    cap_hits = rf.zeros(batch_dims, dtype="int32", device=device)

    # a sequence that is over stays at its last chunk, one without a chunk at index 0
    last_chunk = rf.clip_by_value(num_chunks - 1, clip_value_min=0)
    for index in range(largest(num_chunks)):
        active = rf.compare(num_chunks, ">", index)
        chunk = rf.clip_by_value(last_chunk, clip_value_max=index)
        slots = replace(slots, state=view.enter_chunk(slots.state, chunk, active))
        open_scores = scores
        # the score of every closed hypothesis and the one of its best member, equal without a sum
        closed_scores = closed_best = rf.full(
            dims=[*batch_dims, closed_dim], fill_value=float("-inf"), dtype=scores.dtype, device=device
        )

        # one label step after another, up to the cap or until no sequence goes on
        step = 0
        while True:
            _, log_probs = rf.split(view.log_probs(slots.state, chunk), axis=slots.dim, out_dims=[closed_dim, open_dim])
            cand = open_scores + log_probs

            # every open hypothesis closes, the best closed hypotheses stay
            closing = rf.gather(cand, indices=view.close_id, axis=vocab_dim)
            all_scores, _ = rf.concat((closed_scores, closed_dim), (closing, open_dim), out_dim=slots.dim)
            all_best, _ = rf.concat((closed_best, closed_dim), (closing, open_dim), out_dim=slots.dim)
            if recombination != "none":
                all_scores = recombine_candidates(
                    all_scores, [slots.labels, slots.lengths], axis=slots.dim, mode=recombination, rank_by=all_best
                )
                all_best = rf.where(rf.is_finite(all_scores), all_best, float("-inf"))
            closed_scores, closed_slots, _ = rf.top_k(all_scores, axis=slots.dim, k_dim=closed_dim)
            assert isinstance(closed_slots, Tensor), "top_k over one axis gives one index"
            closed_best = rf.gather(all_best, indices=closed_slots, axis=slots.dim)
            if step == max_labels_per_chunk:
                had_to_close = rf.reduce_any(rf.is_finite(open_scores), axis=open_dim)
                cap_hits = cap_hits + rf.cast(had_to_close, "int32")
                break

            # the best extensions by a label stay open
            open_scores, indices, _ = rf.top_k(
                rf.where(view.extends, cand, float("-inf")), axis=[open_dim, vocab_dim], k_dim=open_dim
            )
            assert isinstance(indices, (list, tuple)), "top_k over two axes gives an index per axis"
            parent, label = indices
            if not two_lists:
                closed_scores, open_scores = _one_list(
                    closed_scores, open_scores, closed_dim=closed_dim, open_dim=open_dim
                )
                closed_best = rf.where(rf.is_finite(closed_scores), closed_best, float("-inf"))

            # a sequence goes on while its open hypotheses can change the closed ones, with one list while it has any
            reduce_open = rf.reduce_logsumexp if recombination == "sum" else rf.reduce_max
            reach = reduce_open(open_scores, axis=open_dim)
            weakest = rf.reduce_min(closed_scores, axis=closed_dim)
            goes_on = rf.logical_and(active, reach >= weakest + margin)
            open_scores = rf.where(goes_on, open_scores, float("-inf"))
            extended = rf.is_finite(open_scores)

            # an open hypothesis comes from the second half of the slots
            open_slots = rf.set_sparse_dim(parent + beam_size, slots.dim)
            lengths = rf.gather(slots.lengths, indices=open_slots, axis=slots.dim) + 1
            longest = largest(rf.where(extended, lengths, 0))
            if longest == 0:
                break
            slots = _select(
                view, slots, closed=(closed_slots, closed_dim), opened=(open_slots, open_dim), active=active
            )
            slots = _extend(view, slots, label, extended, open_dim=open_dim, longest=longest)
            step += 1

        # both halves of the slots take the closed hypotheses, those of a sequence that is over stay
        closed = (closed_slots, closed_dim)
        slots = _select(view, slots, closed=closed, opened=closed, active=active)
        closes = rf.logical_and(rf.is_finite(closed_scores), active)
        closes, _ = rf.concat((closes, closed_dim), (closes, closed_dim), out_dim=slots.dim)
        slots = replace(slots, state=view.close(slots.state, closes))
        closed_scores, _ = rf.replace_dim(closed_scores, in_dim=closed_dim, out_dim=open_dim)
        scores = rf.where(active, closed_scores, scores)

    _, labels = rf.split(slots.labels, axis=slots.dim, out_dims=[closed_dim, open_dim])
    _, lengths = rf.split(slots.lengths, axis=slots.dim, out_dims=[closed_dim, open_dim])
    return ChunkSyncResult(
        labels=labels,
        lengths=lengths,
        scores=scores,
        cap_hits=cap_hits,
        beam_dim=open_dim,
        labels_dim=slots.labels_dim,
    )

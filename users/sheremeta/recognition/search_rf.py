"""Building blocks shared by the beam searches that run on rf tensors."""

from typing import List, Optional, Sequence, Tuple

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor


def initial_scores(batch_dims: Sequence[Dim], beam_dim: Dim, *, device: Optional[str]) -> Tensor:
    """
    Beam scores before the first step, only beam 0 is alive so the first expansion yields distinct continuations.

    :param batch_dims: the sequences
    :param beam_dim: the beams
    :param device: device of the output
    :return: [batch..., beam] with 0 at beam 0 and -inf elsewhere
    """
    first = rf.compare(rf.range_over_dim(beam_dim, device=device), "==", 0)
    return rf.expand_dims(rf.where(first, 0.0, float("-inf")), list(batch_dims))


def any_true(mask: Tensor) -> bool:
    """
    :param mask: a bool tensor
    :return: whether it holds anywhere, read on the host
    """
    found = rf.reduce_any(mask, axis=mask.dims).raw_tensor
    assert found is not None
    return bool(found)


def write_at(buffer: Tensor, *, axis: Dim, pos: Tensor, value: Tensor, mask: Tensor) -> Tensor:
    """
    Writes one value per row into a buffer at a position of its own, only where the mask holds.

    :param buffer: [..., axis] the buffer
    :param axis: the axis written along
    :param pos: [...] the position of every row
    :param value: [...] the value of every row
    :param mask: [...] the rows to write, the others keep their buffer
    :return: the written buffer
    """
    at = rf.compare(rf.range_over_dim(axis, device=buffer.device), "==", pos)
    return rf.where(rf.logical_and(at, mask), value, buffer)


def recombine_candidates(scores: Tensor, keys: Sequence[Tensor], *, axis: Dim, mode: str) -> Tensor:
    """
    Merges the candidates whose keys all agree, so one of them survives and the others drop to -inf.

    Within a group the surviving member is the highest scoring one, ties go to the lowest index. Its score is the
    group's maximum or its log-sum-exp depending on ``mode``.

    :param scores: [..., axis] candidate scores
    :param keys: the keys of every candidate [..., axis, ...], two candidates agree on a key where it is equal over
        every dim it has beyond those of the scores
    :param axis: the candidates
    :param mode: "max" keeps the best score, "sum" adds the group's probabilities
    :return: [..., axis] the scores with every candidate that does not survive at -inf
    """
    assert mode in ("max", "sum"), mode
    assert axis.dimension is not None, f"the candidates {axis} have no static size"
    other = Dim(axis.dimension, name=f"{axis.name}_other")

    # which candidate shares every key with which other candidate
    same: Optional[Tensor] = None
    for key in keys:
        key_other, _ = rf.replace_dim(key, in_dim=axis, out_dim=other)
        equal = rf.compare(key, "==", key_other)
        spanned = [d for d in key.dims if d not in scores.dims]
        if spanned:
            equal = rf.reduce_all(equal, axis=spanned)
        same = equal if same is None else rf.logical_and(same, equal)
    assert same is not None, "the candidates need a key"

    # every candidate sees the scores of its group, the best member survives with the group's score
    scores_other, _ = rf.replace_dim(scores, in_dim=axis, out_dim=other)
    grouped = rf.where(same, scores_other, float("-inf"))
    best = rf.reduce_max(grouped, axis=other)
    merged = best if mode == "max" else rf.reduce_logsumexp(grouped, axis=other)
    positions = rf.range_over_dim(other, device=scores.device)
    survivor = rf.reduce_min(rf.where(rf.compare(grouped, "==", best), positions, axis.dimension), axis=other)
    keep = rf.compare(survivor, "==", rf.range_over_dim(axis, device=scores.device))
    return rf.where(keep, merged, float("-inf"))


def top_k_nd(source: Tensor, *, axes: Sequence[Dim], k: int) -> Tuple[Tensor, List[Tensor], Dim]:
    """
    Takes the top k over several axes at once, as if they were flattened into one in the given order.

    :param source: the scores
    :param axes: the axes searched jointly
    :param k: the entries kept
    :return: the top k values, one index per axis with that axis as sparse dim, and the dim of the kept entries
    """
    values, indices, k_dim = rf.top_k(source, axis=list(axes), k=k)
    assert isinstance(indices, (list, tuple)), "top_k over several axes gives an index per axis"
    return values, list(indices), k_dim


def order_beams(
    scores: Tensor, tensors: Sequence[Tensor], *, axis: Dim, k: Optional[int] = None
) -> Tuple[Tensor, List[Tensor], Dim]:
    """
    Sorts the beams of every sequence by score, best first, and reorders tensors over the beams alike.

    :param scores: [..., axis]
    :param tensors: tensors over the beams [..., axis, ...]
    :param axis: the beams
    :param k: the number of beams to keep, all when None
    :return: the scores, the tensors and the dim of the kept beams
    """
    keep = axis.dimension if k is None else k
    assert keep is not None, f"the beams {axis} have no static size"
    values, order, kept_dim = rf.top_k(scores, axis=axis, k=keep)
    assert isinstance(order, Tensor), "top_k over one axis gives one index"
    return values, [rf.gather(tensor, indices=order, axis=axis) for tensor in tensors], kept_dim

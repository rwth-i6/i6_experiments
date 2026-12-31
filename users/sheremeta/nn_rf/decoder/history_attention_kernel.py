import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

_BLOCK = 32


@triton.jit
def _history_attention(
    query_ptr,
    keys_ptr,
    values_ptr,
    writers_ptr,
    columns_ptr,
    lengths_ptr,
    out_ptr,
    heads,
    positions,
    capacity,
    scale,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    Computes the attention of one hypothesis and head over the positions of the history. The positions are read block by
    block with a running softmax.
    """
    row = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.arange(0, DIM)
    # the scale may arrive as float64 inside a compiled loop function but the running values have to stay float32
    query = (tl.load(query_ptr + (row * heads + head) * DIM + dims).to(tl.float32) * scale).to(tl.float32)
    length = tl.load(lengths_ptr + row).to(tl.int32)

    # running maximum, normalizer and weighted sum of the values
    best = tl.full((), float("-inf"), tl.float32)
    total = tl.zeros((), tl.float32)
    acc = tl.zeros((DIM,), tl.float32)
    for start in range(0, length, BLOCK):
        # the position table gives the slot and the index of the entry of every position
        pos = start + tl.arange(0, BLOCK)
        valid = pos < length
        writer = tl.load(writers_ptr + row * positions + pos, mask=valid, other=0).to(tl.int64)
        column = tl.load(columns_ptr + row * positions + pos, mask=valid, other=0)
        offsets = ((writer * heads + head) * capacity + column)[:, None] * DIM + dims[None, :]
        keys = tl.load(keys_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
        values = tl.load(values_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)

        scores = tl.where(valid, tl.sum(keys * query[None, :], axis=1), float("-inf"))
        new_best = tl.maximum(best, tl.max(scores, axis=0))
        weights = tl.exp(scores - new_best)
        rescale = tl.exp(best - new_best)
        acc = acc * rescale + tl.sum(weights[:, None] * values, axis=0)
        total = total * rescale + tl.sum(weights, axis=0)
        best = new_best
    tl.store(out_ptr + (row * heads + head) * DIM + dims, (acc / total).to(out_ptr.dtype.element_ty))


@triton_op("sheremeta::history_attention", mutates_args={})
def history_attention_kernel(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    writers: torch.Tensor,
    columns: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """
    Computes the self-attention of R hypotheses over their histories in a KV cache with W slots and a capacity of C
    entries. It reads only as many positions as every hypothesis has.

    :param query: the query of every hypothesis (R, H, D)
    :param keys: the keys in the KV cache (W, H, C, D)
    :param values: the values in the KV cache (W, H, C, D)
    :param writers: the slot that computed the entry of every position of every hypothesis (R, P)
    :param columns: the index of this entry in its slot (R, P)
    :param lengths: the number of positions of every hypothesis (R,). It is at least one. The kernel reads it on the
        device so that a recorded loop function works for histories of any length.
    :return: the attention output of every hypothesis (R, H, D)
    """
    rows, heads, dim = query.shape
    _, key_heads, capacity, key_dim = keys.shape
    assert (key_heads, key_dim) == (heads, dim), "the queries and the keys have the same heads"
    assert values.shape == keys.shape, "the kernel reads keys and values of one width"
    assert dim & (dim - 1) == 0, f"head size {dim} is not a power of two"
    assert writers.shape == columns.shape, "both tables name the same positions"
    assert writers.size(0) == lengths.size(0) == rows, "every row has a history"
    inputs = (query, keys, values, writers, columns, lengths)
    assert all(x.is_contiguous() for x in inputs), "the kernel reads contiguous tensors"
    out = torch.empty_like(query)
    wrap_triton(_history_attention)[(rows, heads)](
        *inputs, out, heads, writers.size(1), capacity, dim**-0.5, DIM=dim, BLOCK=_BLOCK
    )
    return out


def kernel_attention(
    query: Tensor,
    keys: Tensor,
    values: Tensor,
    writers: Tensor,
    columns: Tensor,
    lengths: Tensor,
    *,
    slots_dim: Dim,
    capacity_dim: Dim,
    num_heads: Dim,
    key_dim: Dim,
    value_dim: Dim,
) -> Tensor:
    """
    Runs :func:`history_attention_kernel` on RETURNN tensors (see :func:`.history_attention.history_attention`).

    :param query: the query of every hypothesis [hyps, heads, key dim]
    :param keys: the keys in the KV cache [slots, heads, capacity, key dim]
    :param values: the values in the KV cache [slots, heads, capacity, value dim]. The value dim has the size of the
        key dim.
    :param writers: the slot that computed the entry of every position of every hypothesis [hyps, positions]
    :param columns: the index of this entry in its slot [hyps, positions] or the same for all hypotheses [positions]
    :param lengths: the number of positions of every hypothesis [hyps]. It is at least one.
    :param slots_dim: the slots of the KV cache
    :param capacity_dim: the entries of a slot
    :param num_heads: the heads
    :param key_dim: the key width per head
    :param value_dim: the value width per head
    :return: the attention output of every hypothesis [hyps, heads, value dim]
    """
    (hyps_dim,) = lengths.dims
    (positions_dim,) = writers.remaining_dims(hyps_dim)
    if hyps_dim not in columns.dims:
        columns = rf.expand_dim(columns, hyps_dim)

    # the kernel reads the memory of the tensors in the order of these dims
    out = history_attention_kernel(
        query.copy_compatible_to_dims_raw([hyps_dim, num_heads, key_dim]).contiguous(),
        keys.copy_compatible_to_dims_raw([slots_dim, num_heads, capacity_dim, key_dim]),
        values.copy_compatible_to_dims_raw([slots_dim, num_heads, capacity_dim, value_dim]),
        writers.copy_compatible_to_dims_raw([hyps_dim, positions_dim]).contiguous(),
        columns.copy_compatible_to_dims_raw([hyps_dim, positions_dim]).contiguous(),
        lengths.copy_compatible_to_dims_raw([hyps_dim]).contiguous(),
    )

    return rf.convert_to_tensor(out, dims=[hyps_dim, num_heads, value_dim], name="history_attention")

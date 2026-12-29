import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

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
    The cuda version of :func:`.history_attention.history_attention`. It reads only as many positions as every
    hypothesis has.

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

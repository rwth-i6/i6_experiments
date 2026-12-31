import returnn.frontend as rf
from returnn.tensor import Dim, Tensor


def entries(buffer: Tensor, writers: Tensor, columns: Tensor, *, slots_dim: Dim, capacity_dim: Dim) -> Tensor:
    """
    Reads the KV cache entries that a position table names. It reads only these entries and copies nothing else.

    :param buffer: the keys or the values of a layer [slots, heads, capacity, width] in this order
    :param writers: the slot of every entry [...]
    :param columns: the index of every entry in its slot [...]
    :param slots_dim: the slots of the buffer
    :param capacity_dim: the entries of a slot
    :return: the keys or the values of the entries [..., heads, width]
    """
    slots, heads_dim, capacity, _width_dim = buffer.dims
    assert slots is slots_dim and capacity is capacity_dim, f"{buffer} is not over [slots, heads, capacity, width]"

    # the slots, heads and entries of the buffer are one dim in the order of its memory
    flat, flat_dim = rf.merge_dims(buffer, dims=(slots_dim, heads_dim, capacity_dim))
    heads = rf.range_over_dim(heads_dim, dtype="int64", device=buffer.device)
    rows = rf.combine_bc(rf.cast(writers, "int64") * _size(heads_dim), "+", heads)
    index = rf.combine_bc(rows * _size(capacity_dim), "+", rf.cast(columns, "int64"))

    return rf.gather(flat, indices=index, axis=flat_dim)


def history_attention(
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
    longest: int,
) -> Tensor:
    """
    Computes the self-attention of every hypothesis over its history in the KV cache. On cuda the kernel of
    :mod:`.history_attention_kernel` computes it for keys and values of one power-of-two width.

    :param query: the query of every hypothesis [hyps, heads, key dim]
    :param keys: the keys in the KV cache [slots, heads, capacity, key dim]
    :param values: the values in the KV cache [slots, heads, capacity, value dim]
    :param writers: the slot that computed the entry of every position of every hypothesis [hyps, positions]
    :param columns: the index of this entry in its slot [hyps, positions] or the same for all hypotheses [positions]
    :param lengths: the number of positions of every hypothesis [hyps]. It is at least one.
    :param slots_dim: the slots of the KV cache. There may be more slots than hypotheses.
    :param capacity_dim: the entries of a slot
    :param num_heads: the heads
    :param key_dim: the key width per head
    :param value_dim: the value width per head
    :param longest: a bound of the lengths that is known on the host. It is at most the number of positions of the
        tables. The kernel reads only as many positions as every hypothesis has and does not use it.
    :return: the attention output of every hypothesis [hyps, heads, value dim]
    """
    width = key_dim.dimension
    device = query.device
    if device is not None and device.startswith("cuda") and width == value_dim.dimension and width is not None:
        if width & (width - 1) == 0:
            from i6_experiments.users.sheremeta.nn_rf.decoder.history_attention_kernel import kernel_attention

            return kernel_attention(
                query,
                keys,
                values,
                writers,
                columns,
                lengths,
                slots_dim=slots_dim,
                capacity_dim=capacity_dim,
                num_heads=num_heads,
                key_dim=key_dim,
                value_dim=value_dim,
            )

    (hyps_dim,) = lengths.dims
    (positions_dim,) = writers.remaining_dims(hyps_dim)
    history_dim = Dim(longest, name="history")
    read = rf.range_over_dim(history_dim, dtype="int64", device=device)

    # the entries of the positions up to the bound
    history_writers = rf.gather(writers, indices=read, axis=positions_dim)
    history_columns = rf.gather(columns, indices=read, axis=positions_dim)
    history_keys = entries(keys, history_writers, history_columns, slots_dim=slots_dim, capacity_dim=capacity_dim)
    history_values = entries(values, history_writers, history_columns, slots_dim=slots_dim, capacity_dim=capacity_dim)

    return rf.dot_attention(
        query,
        history_keys,
        history_values,
        key_dim=key_dim,
        axis=history_dim,
        attention_mask=rf.compare_bc(read, "<", lengths),
    )


def _size(dim: Dim) -> int:
    """
    :param dim: a static dim
    :return: its size
    """
    size = dim.dimension
    assert size is not None, f"{dim} is not static"

    return size

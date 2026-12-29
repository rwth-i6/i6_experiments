"""
The KV cache of a decoder that runs step by step. A reorder of the beam copies no keys or values.

All decoder states of one search share one KV cache (:class:`Store`). It has a key and a value tensor of slots x heads x
capacity x dim for every layer. Every decoder step writes one new entry per slot at the next index. The earlier entries
stay as they are and a search may run several steps from one state. The position table of a state (:class:`History`)
gives the entry of every position of every hypothesis. It holds the slot that computed the entry (``writers``) and the
index of the entry in this slot (``columns``). A reorder of the beam changes only this table. The KV cache holds the
keys after the rotary encoding of their position. The decoder then encodes only the newest key in a step.

The attention class of a layer passes the query, key and value of a step and its rotary base to :func:`attend`. The KV
cache needs to know nothing else about the class. The function from :func:`.history_attention.attention_for` computes
the attention over the history with the position table. ``columns`` is not needed while all hypotheses have the same
length and the index of every entry is its position. It is needed once only some hypotheses advance in a step, for a
second step from the same state and for prefixes of different lengths. A step with ``keep=False`` and a history longer
than the attention window take the general path. It gathers the keys and values that the model reads in the step.

A hypothesis advances in a step if the decoder reads a new input for it. A KV cache whose hypotheses all advance in
every step has no unused entries. It doubles its capacity once it is full. A hypothesis that does not advance leaves an
unused entry behind. Once such a KV cache is full the entries in use are copied into a new one. The earlier states keep
the old one.

A step with ``keep=False`` adds no entry. It is for a search that needs only the output of the step.

With an attention window the KV cache is a ring buffer. A new entry replaces one that the model no longer reads. The
search may then run only one step from every state. Hypotheses of different lengths cannot share a ring buffer. The
first step in which not all hypotheses advance turns it into a KV cache that keeps every entry. This is possible only
while no index was written twice.

The option ``fixed`` is for a search with recorded loop functions. The KV cache and the position table are then updated
in place. The index of the next entry is a tensor on the device. After a step :func:`assign` writes the new position
table into the decoder state of the search. A search whose hypotheses all advance in every step gives the whole capacity
at the start. Any other search sets the option ``apart`` and calls :func:`with_room` before its steps. It can then also
run a step for fewer hypotheses than there are slots and write their state into some of the slots. All states made from
the decoder state of the search write at the same index. Only one of them may be stepped before it is written back.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor, single_step_dim
from returnn.torch.util.rope import apply_rope, apply_rope_plain

from i6_experiments.users.sheremeta.nn_rf.decoder.history_attention import attention_for, history_attention

# the number of free entries per slot in a new KV cache when the search gives no capacity
DEFAULT_CAPACITY = 32


class Store:
    """The KV cache that all decoder states of one search share. It also holds the rotary encoding of the positions."""

    def __init__(self, *, rows: int, capacity: int, device: torch.device):
        """
        :param rows: the number of slots of all utterances in the batch
        :param capacity: the number of entries per slot that are allocated up front
        :param device: the device of the keys and values
        """
        self.rows = rows
        self.capacity = capacity
        self.device = device
        # the index of the next entry
        # in a ring buffer it is the next position
        self.next_column = 0
        # the number of indices that a ring buffer overwrites or None without a ring buffer
        self.ring: Optional[int] = None
        # the key and the value tensor (R, H, C, D) of every layer name
        # the keys are stored after the rotary encoding
        self.buffers: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        # the encoding of the positions (P, D) for every rotary base and key width
        self.ropes: Dict[Tuple[float, int], torch.Tensor] = {}
        # the columns of a position table in which the index of every entry is its position (R, C)
        self.in_order = _in_order(rows, capacity, device)

    def take_column(self) -> int:
        """
        Reserves the index of the next entry. The capacity doubles first if the KV cache is full.

        :return: an index that no step wrote before
        """
        if self.next_column == self.capacity:
            self.capacity *= 2
            self.in_order = _in_order(self.rows, self.capacity, self.device)
            for name, (k_buffer, v_buffer) in self.buffers.items():
                self.buffers[name] = (_grown(k_buffer, self.capacity), _grown(v_buffer, self.capacity))
        column = self.next_column
        self.next_column += 1
        return column

    def layer_buffers(self, name: str, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Gives the key and the value tensor of a layer. The first step of the layer allocates them with the heads, widths
        and types of k and v.

        :param name: the layer
        :param k: the keys of P hypotheses at this step (P, H, D)
        :param v: the values of P hypotheses at this step (P, H, V)
        :return: the key and the value tensor of the layer over all slots
        """
        if name not in self.buffers:
            self.buffers[name] = (
                k.new_zeros(self.rows, k.size(1), self.capacity, k.size(2)),
                v.new_zeros(self.rows, v.size(1), self.capacity, v.size(2)),
            )
        return self.buffers[name]

    def rope_rows(self, positions: torch.Tensor, *, base: float, feat_dim: Dim, length: int) -> torch.Tensor:
        """
        :param positions: positions (...) on the device
        :param base: the rotary base of the layer
        :param feat_dim: the key dim per head
        :param length: a bound of the positions that is known on the host
        :return: the rotary encoding of the positions (..., D) in float32
        """
        width = feat_dim.dimension
        assert width is not None, "the key dim per head is static"

        return self._rope_table(base, width, length=length)[positions]

    def _rope_table(self, base: float, width: int, *, length: int) -> torch.Tensor:
        """
        Gives a rotary table. A table that is too short is replaced by a larger one.

        :param base: a rotary base
        :param width: the key width per head
        :param length: the smallest number of positions in the table
        :return: the rotary encoding of the positions (P, D)
        """
        rope = self.ropes.get((base, width))
        if rope is None or rope.size(0) < length:
            # with a ring buffer there are more positions than entries
            size = max(length, self.capacity, 2 * (rope.size(0) if rope is not None else 0))
            positions_dim, feat_dim = Dim(size, name="history_positions"), Dim(width, name="key_dim_per_head")
            table = rf.sinusoidal_positional_encoding(spatial_dim=positions_dim, feat_dim=feat_dim, base=base)
            rope = table.copy_compatible_to_dims_raw([positions_dim, feat_dim]).to(
                device=self.device, dtype=torch.float32
            )
            self.ropes[(base, width)] = rope

        return rope

    def grow_ropes(self) -> None:
        """Makes every rotary table as long as the capacity."""
        for base, width in list(self.ropes):
            self._rope_table(base, width, length=self.capacity)


def _in_order(rows: int, capacity: int, device: torch.device) -> torch.Tensor:
    # the indices of all entries of a slot repeated for every slot
    return torch.arange(capacity, dtype=torch.int32, device=device).repeat(rows, 1)


def _grown(buffer: torch.Tensor, capacity: int) -> torch.Tensor:
    # a larger tensor with the old entries at its front
    new = buffer.new_zeros(buffer.shape[:2] + (capacity,) + buffer.shape[3:])
    new[:, :, : buffer.size(2)] = buffer
    return new


class History:
    """The position table of a decoder state. It gives the KV cache entry of every position of every hypothesis."""

    def __init__(
        self, store: Store, *, window: Optional[int] = None, sink: int = 0, ring: bool = False, fixed: bool = False
    ):
        """
        :param store: the KV cache of the search
        :param window: the number of recent positions the model attends over besides the current one. With None it
            attends over all positions.
        :param sink: the number of first positions the model attends over besides the window
        :param ring: whether the KV cache is a ring buffer. The entries of the sink are never replaced.
        :param fixed: whether the position table and the KV cache are updated in place. The index of the next entry is
            then a counter on the device so that a recorded loop function writes a new entry in every replay.
        """
        assert not (fixed and (window is not None or ring)), "a fixed cache has no attention window"
        self.store = store
        self.fixed = fixed
        self.column_index: Optional[torch.Tensor] = None
        # the slot that gets the next entry of every hypothesis
        self.rows = torch.arange(store.rows, device=store.device)
        # the slot that computed the entry of every position of every hypothesis (R, C)
        self.writers = self.rows.view(-1, 1).repeat(1, store.capacity).int()
        # the index of the entry of every position (R, C)
        # None while it is the position itself or its index in the ring buffer
        self.columns: Optional[torch.Tensor] = None
        # the number of positions of every hypothesis
        self.lengths = torch.zeros(store.rows, dtype=torch.int64, device=store.device)
        # the index of the next entry on the device
        # only a state with fixed uses it
        self.taken = torch.zeros(1, dtype=torch.int64, device=store.device)
        # the number of positions the model attends over for every hypothesis in the current step
        # it is one for a hypothesis whose output is not used
        self.attended = self.lengths
        # the position of the current step in every hypothesis and the index of its entry
        self.positions = self.lengths
        self.column = -1
        # an upper bound of all lengths that is known on the host
        # it is the length itself while all hypotheses have the same length
        self.bound = store.capacity if fixed else 0
        self.window = window
        self.sink = sink
        if ring:
            assert window is not None, "a ring is as wide as the window"
            store.ring = window + 1
        # the hypotheses that advance in a step with keep=False
        # None for a step that adds its entry
        self.peeked: Optional[torch.Tensor] = None

    @property
    def ring(self) -> Optional[int]:
        """
        :return: the number of indices that the ring buffer overwrites or None without a ring buffer
        """
        return self.store.ring

    @property
    def aligned(self) -> bool:
        """
        :return: whether all hypotheses have the same length and the index of every entry is its position
        """
        return self.columns is None and self.ring is None

    def slots(self, positions: torch.Tensor) -> torch.Tensor:
        """
        :param positions: positions of a history
        :return: the index of every position in the ring buffer
        """
        assert self.ring is not None, "only the positions of a ring take slots"
        return torch.where(positions < self.sink, positions, self.sink + (positions - self.sink) % self.ring)

    def _with_capacity(self, table: torch.Tensor, fill: Optional[torch.Tensor]) -> torch.Tensor:
        # widens a table to the capacity of the KV cache and fills the new part with fill or zeros
        capacity = self.store.capacity
        if table.size(1) >= capacity:
            return table
        if fill is not None:
            new = fill.view(-1, 1).repeat(1, capacity).to(table.dtype)
        else:
            new = table.new_zeros(table.size(0), capacity)
        new[:, : table.size(1)] = table
        return new

    def _new(self) -> "History":
        new = History.__new__(History)
        new.__dict__.update(self.__dict__)
        return new

    def stepped(self, active: Optional[torch.Tensor], *, keep: bool = True) -> "History":
        """
        Adds the position of a decoder step to every hypothesis that advances.

        :param active: the hypotheses that advance (R,). With None all hypotheses advance.
        :param keep: whether the step adds an entry to the KV cache
        :return: the position table of the step
        """
        assert self.peeked is None, "a peek is read once and not stepped further"
        new = self._new()
        new.positions = self.lengths
        if self.fixed:
            assert keep, "a fixed cache keeps every step"
            new.column_index, new.taken = self.taken, self.taken + 1
            if self.columns is not None:
                new._append(active, self.taken.int().expand(self.rows.size(0), 1))
                return new
            assert active is None, "a fixed cache with all its columns steps every row"
            new.writers.index_copy_(1, self.taken, self.rows.int().view(-1, 1))
            new.lengths = new.attended = self.lengths + 1
            return new
        new.bound = self.bound + 1
        if not keep:
            # the model reads the key and value of this step without an entry in the KV cache
            new.peeked = torch.ones_like(self.rows, dtype=torch.bool) if active is None else active
            new.lengths = self.lengths + new.peeked.long()
            return new
        if self.ring is not None and active is not None:
            # hypotheses of different lengths cannot share a ring buffer and every entry is kept from now on
            # the index of every entry is its position while no index was written twice
            assert self.bound <= self.sink + self.ring, "rows that advance apart after the window wrapped"
            self.store.ring = None
        if self.ring is not None:
            assert self.bound == self.store.next_column, "a decode under a window steps every state once"
            self.store.next_column += 1
            new.column = int(self.slots(torch.tensor(self.bound)))
            # replaces a position that the model does not read any more
            new.writers[:, new.column] = self.rows.int()
            new.lengths = new.attended = self.lengths + 1
            return new
        if self.columns is not None and self.store.next_column == self.store.capacity:
            return self.moved().stepped(active)
        new.column = self.store.take_column()
        new.writers = self._with_capacity(self.writers, self.rows)
        if active is None and self.aligned and new.column == self.bound:
            # the index is the position and every state writes the same slots there
            new.writers[:, new.column] = self.rows.int()
            new.lengths = new.attended = self.lengths + 1
            return new
        new.columns = self.store.in_order if self.columns is None else self._with_capacity(self.columns, None)
        new._append(active, new.column)
        return new

    def _append(self, active: Optional[torch.Tensor], column: Union[int, torch.Tensor]) -> None:
        """
        Adds the position of the current step to every hypothesis that advances. It writes into copies of the position
        table because a second step from the same state may write the same positions.

        :param active: the hypotheses that advance (R,). With None all hypotheses advance.
        :param column: the index of the new entries as a number or once per hypothesis (R, 1)
        """
        assert self.columns is not None, "the frame of a row is not in the column of its position"
        # for a hypothesis that does not advance this writes past its length
        index = self.lengths.view(-1, 1)
        self.writers = self.writers.scatter(1, index, self.rows.int().view(-1, 1))
        self.columns = self.columns.scatter(1, index, column)
        if active is None:
            active = torch.ones_like(self.rows, dtype=torch.bool)
        self.lengths = self.lengths + active.long()
        self.attended = torch.where(active, self.lengths, 1)

    def _read_in_order(self, buffer: torch.Tensor, longest: int) -> torch.Tensor:
        """
        :param buffer: the key or the value tensor of a layer (R, H, C, D)
        :param longest: the number of positions of the longest hypothesis
        :return: the keys or values of every hypothesis in the order of its positions (R, H, longest, D)
        """
        assert self.columns is not None, "rows that advance together fill every column"
        writers, columns = self.writers[:, :longest].long(), self.columns[:, :longest].long()
        return buffer[writers, :, columns].transpose(1, 2)

    def moved(self) -> "History":
        """
        Copies the entries of every hypothesis into a new KV cache in the order of its positions.

        :return: the position table for the new KV cache
        """
        longest = int(self.lengths.max())
        capacity = longest + max(longest, DEFAULT_CAPACITY)
        store = Store(rows=self.store.rows, capacity=capacity, device=self.store.device)
        store.next_column = longest
        store.ropes = dict(self.store.ropes)
        for name, buffers in self.store.buffers.items():
            k_buffer, v_buffer = [_grown(self._read_in_order(buffer, longest), capacity) for buffer in buffers]
            store.buffers[name] = (k_buffer, v_buffer)
        new = History(store, window=self.window, sink=self.sink)
        new.lengths = new.positions = self.lengths
        new.columns = store.in_order
        new.bound = longest
        return new

    def with_room(self, num_steps: int = 1) -> "History":
        """
        Raises the capacity of a KV cache with ``fixed`` and ``apart`` if the entries of the next decoder steps do not
        fit (see :func:`initial_state`). The steps of an earlier call must all have been run.

        If too few entries are free, the entries of every hypothesis move to the front of its slot. This frees the
        entries behind them. They do not move if the longest hypothesis fills more than three quarters of the capacity.
        If there are still too few free entries, the capacity doubles until every step has one.

        :param num_steps: the number of decoder steps
        :return: the same position table or its replacement for the larger capacity
        """
        store = self.store
        assert self.fixed and self.columns is not None, "only the rows of a fixed cache that advance apart need room"
        assert self.rows.size(0) == store.rows, "the positions of all rows move together"
        if store.next_column + num_steps > store.capacity:
            longest = int(self.lengths.max())
            if 4 * longest <= 3 * store.capacity:
                for buffers in store.buffers.values():
                    for buffer in buffers:
                        buffer[:, :, :longest] = self._read_in_order(buffer, longest)
                self.writers.copy_(self.rows.view(-1, 1))
                self.columns.copy_(store.in_order)
                self.taken.fill_(longest)
                store.next_column = longest
        for _ in range(num_steps):
            store.take_column()
        if store.capacity == self.bound:
            return self

        store.grow_ropes()
        new = self._new()
        new.writers = self._with_capacity(self.writers, self.rows)
        new.columns = self._with_capacity(self.columns, None)
        new.bound = store.capacity
        return new

    def reordered(self, backrefs: torch.Tensor) -> "History":
        """
        Gives every new hypothesis the history of its parent. The KV cache does not change.

        :param backrefs: the slot of the parent of every new hypothesis (P,). There may be fewer new hypotheses than
            slots only with ``fixed`` and ``apart`` (see :func:`initial_state`).
        :return: the position table of the new hypotheses
        """
        assert self.peeked is None, "a peek is read once and not reordered"
        backrefs = backrefs.to(device=self.writers.device, dtype=torch.int64)
        new = self._new()
        if backrefs.size(0) != self.rows.size(0):
            assert self.fixed and self.columns is not None, "only rows of a fixed cache that advance apart are left out"
            assert backrefs.size(0) < self.rows.size(0), "a state has at most the rows of the cache"
            # the entries of fewer hypotheses go into the first slots
            new.rows = self.rows[: backrefs.size(0)]
        new.writers = self.writers.index_select(0, backrefs)
        new.columns = None if self.columns is None else self.columns.index_select(0, backrefs)
        new.lengths = self.lengths.index_select(0, backrefs)
        new.positions = new.lengths
        return new

    def direct(self) -> bool:
        """
        :return: whether the model can attend over the whole history with :func:`.history_attention.attention_for`
        """
        if self.peeked is not None:
            return False
        if self.window is not None and self.bound > self.sink + self.window + 1:
            return False
        return self.ring is None or self.bound <= self.sink + self.ring

    def read_positions(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Lists the V positions that the model reads for every hypothesis. Their ranks in the rotary encoding are 0 to
        V - 1.

        :return: the positions (R, V), whether the model attends over each of them (R, V) and the rank of the current
            position (R,)
        """
        rows = self.lengths.size(0)
        device = self.lengths.device
        lengths = self.lengths.view(-1, 1)
        last = (self.lengths - 1).clamp(min=0)
        if self.window is None or self.bound <= self.sink + self.window + 1:
            positions = torch.arange(self.bound, device=device).expand(rows, -1)
            return positions, positions < lengths, last
        # the first sink positions, the window and the current position
        sink, window = self.sink, self.window
        width = sink + window + 1
        trimmed = lengths > width
        recent = (lengths - window - 1) + torch.arange(window + 1, device=device)
        kept = torch.cat([torch.arange(sink, device=device).expand(rows, -1), recent], dim=1)
        positions = torch.where(trimmed, kept, torch.arange(width, device=device).expand(rows, -1))
        query_rank = torch.where(trimmed.view(-1), torch.full_like(last, width - 1), last)
        return positions, trimmed | (positions < lengths), query_rank

    def locate(self, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        :param positions: positions of every hypothesis (R, V). The result has no meaning for a position past the end of
            the hypothesis.
        :return: the slot that computed the entry of every position (R, V) and the index of the entry (R, V)
        """
        if self.ring is not None:
            columns = self.slots(positions)
            return self.writers.gather(1, columns).long(), columns
        index = positions.clamp(max=self.writers.size(1) - 1)
        writers = self.writers.gather(1, index).long()
        if self.columns is None:
            return writers, index
        return writers, self.columns.gather(1, index).long()


class LayerHistory(rf.CausalSelfAttentionState):
    """
    The decoder state of one layer. It holds the position table that all layers share and the name of the layer in the
    KV cache. An attention class takes it in place of RETURNN's causal self-attention state. It does not have the keys,
    values and history axis of that state.
    """

    def __init__(self, *_args, history: Optional[History] = None, name: Optional[str] = None):
        """
        :param history: the shared position table
        :param name: the layer
        """
        rf.State.__init__(self, *_args)
        if not _args:
            assert history is not None and name is not None, "a new state needs its history and its layer"

            self.history: History = history
            self.name: str = name


def attend(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    state: LayerHistory,
    *,
    num_heads: Dim,
    key_dim: Dim,
    value_dim: Dim,
    rope_base: Optional[float],
) -> Tensor:
    """
    Runs one decoder step of a causal self-attention layer with the KV cache. The attention class of the layer calls it
    when its state is a :class:`LayerHistory`. The class merges the heads and projects the output itself.

    :param query: the query of every hypothesis at this step [batch, num_heads, key_dim]
    :param key: the key of every hypothesis at this step before any rotary encoding [batch, num_heads, key_dim]
    :param value: the value of every hypothesis at this step [batch, num_heads, value_dim]
    :param state: the state of the layer in this step
    :param num_heads: the heads
    :param key_dim: the key width per head
    :param value_dim: the value width per head
    :param rope_base: the base of the layer's rotary encoding as :func:`rf.sinusoidal_positional_encoding` takes it. The
        usual base is ``10_000 ** (1 - 2 / key_dim.dimension)``. A layer without a rotary encoding gives None.
    :return: the attention output of every hypothesis and head [batch, num_heads, value_dim]
    """
    history = state.history
    store = history.store
    (batch_dim,) = query.remaining_dims((num_heads, key_dim))
    q_raw = query.copy_compatible_to_dims_raw([batch_dim, num_heads, key_dim])
    k_raw = key.copy_compatible_to_dims_raw([batch_dim, num_heads, key_dim])
    v_raw = value.copy_compatible_to_dims_raw([batch_dim, num_heads, value_dim])

    # a rotary layer encodes the new key once at its position
    rope = None
    if rope_base is not None:
        rope = store.rope_rows(history.positions, base=rope_base, feat_dim=key_dim, length=history.bound)
        k_raw = _rotated(k_raw, rope[:, None])

    k_buffer, v_buffer = store.layer_buffers(state.name, k_raw, v_raw)
    if history.column_index is not None:
        # the entries of fewer hypotheses go into the first slots
        k_buffer[history.rows, :, history.column_index] = k_raw.to(k_buffer.dtype)
        v_buffer[history.rows, :, history.column_index] = v_raw.to(v_buffer.dtype)
    elif history.peeked is None:
        k_buffer[:, :, history.column] = k_raw
        v_buffer[:, :, history.column] = v_raw

    if history.direct():
        if rope is not None:
            q_raw = _rotated(q_raw, rope[:, None])
        attention = attention_for(q_raw.device, key_dim=q_raw.size(-1), value_dim=v_raw.size(-1))
        writers, columns = history.writers, store.in_order if history.columns is None else history.columns
        if attention is history_attention:
            # the torch version reads every position it is given and gets only the filled ones
            writers, columns = writers[:, : history.bound], columns[:, : history.bound]
        out_raw = attention(q_raw.contiguous(), k_buffer, v_buffer, writers, columns, history.attended)
    else:
        positions, visible, query_rank = history.read_positions()
        writers, columns = history.locate(positions)
        keys = k_buffer[writers, :, columns].transpose(1, 2)
        values = v_buffer[writers, :, columns].transpose(1, 2)
        if history.peeked is not None:
            # a step with keep=False has no entry and the model reads the key and value of the step itself
            own = ((positions == history.positions.view(-1, 1)) & history.peeked.view(-1, 1))[:, None, :, None]
            keys = torch.where(own, k_raw[:, :, None], keys)
            values = torch.where(own, v_raw[:, :, None], values)
        if rope_base is not None:
            rank_rope = store.rope_rows(query_rank, base=rope_base, feat_dim=key_dim, length=history.bound)
            q_raw = apply_rope(q_raw, rank_rope[:, None])
            if history.window is not None:
                # a stored key has the encoding of its position and a window gives the key a new rank
                # the key is rotated back by the distance from its position to its rank
                # the encoding of the distance with the sine negated does this
                distances = positions - torch.arange(positions.size(1), device=positions.device)
                back = store.rope_rows(distances, base=rope_base, feat_dim=key_dim, length=history.bound)
                sin, cos = back.chunk(2, dim=-1)
                keys = apply_rope(keys, torch.cat([-sin, cos], dim=-1)[:, None])
        # for a hypothesis without a position the model reads the first entry and the output is not used
        first = torch.arange(positions.size(1), device=visible.device) == 0
        visible = visible | (history.lengths.view(-1, 1) == 0) & first
        out_raw = F.scaled_dot_product_attention(
            q_raw.unsqueeze(2), keys, values, attn_mask=visible.view(visible.size(0), 1, 1, -1)
        ).squeeze(2)

    return Tensor(
        "att_step", dims=[batch_dim, num_heads, value_dim], dtype=value.dtype, raw_tensor=out_raw.to(v_raw.dtype)
    )


def _rotated(raw: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    # a compiled function cannot run inside the trace of a loop function
    return apply_rope_plain(raw, rope) if rf.is_static_traceable() else apply_rope(raw, rope)


def layer_names(rf_backbone) -> list:
    """
    :param rf_backbone: an rf TransformerDecoder
    :return: the names of its layers
    """
    return [name for name, _ in rf_backbone.layers.items()]


def _state(rf_backbone, batch_dim: Dim, history: History, pos: Any) -> Dict[str, Any]:
    # the decoder state in which all layers share the position table
    rf_state = rf.State()
    for name in layer_names(rf_backbone):
        rf_state[name] = rf.State(self_att=LayerHistory(history=history, name=name))
    rf_state.pos = pos
    return {"batch_dim": batch_dim, "rf_state": rf_state, "history": history}


def initial_state(
    rf_backbone,
    *,
    batch_size: int,
    capacity: Optional[int],
    window: Optional[int] = None,
    sink: int = 0,
    fixed: bool = False,
    apart: bool = False,
) -> Dict[str, Any]:
    """
    :param rf_backbone: an rf TransformerDecoder whose self-attention layers call :func:`attend`
    :param batch_size: the number of slots of all utterances in the batch
    :param capacity: the capacity of the KV cache in decoder steps. With None it starts small and grows once the KV
        cache is full. It is not used with a window because the ring buffer has as many entries as the model can read.
    :param window: the number of recent positions the model attends over besides the current one. With None it attends
        over all positions.
    :param sink: the number of first positions the model attends over besides the window
    :param fixed: whether the position table and the KV cache are updated in place. A search with recorded loop
        functions needs this (see :func:`assign`). Without ``apart`` the capacity must be given and all hypotheses have
        to advance in every step.
    :param apart: whether only some of the hypotheses may advance in a step with ``fixed``. The search then has to call
        :func:`with_room` before its steps.
    :return: the decoder state with the batch dim, the rf state and the position table
    """
    assert fixed or not apart, "only the rows of a fixed cache are told to advance apart"
    assert apart or not fixed or capacity is not None, "a fixed cache whose rows advance together needs its capacity"
    device = next(iter(rf_backbone.parameters())).raw_tensor.device
    if window is not None:
        capacity = sink + window + 1
    store = Store(rows=batch_size, capacity=max(capacity or DEFAULT_CAPACITY, 1), device=device)
    history = History(store, window=window, sink=sink, ring=window is not None, fixed=fixed)
    if apart:
        history.columns = store.in_order.clone()
    return _state(rf_backbone, Dim(batch_size, name="batch"), history, rf.zeros((), dtype="int32"))


def with_room(state: Dict[str, Any], *, num_steps: int = 1) -> Dict[str, Any]:
    """
    Raises the capacity if the next decoder steps do not fit (see :meth:`History.with_room`). The search calls it before
    these steps and outside of its loop functions. An earlier snapshot does not fit the KV cache any more.

    :param state: the decoder state of a search with ``fixed`` and ``apart``
    :param num_steps: the number of decoder steps
    :return: the same state or its replacement with a larger capacity
    """
    history = state["history"].with_room(num_steps)
    return state if history is state["history"] else {**state, "history": history}


def _tables(history: History) -> Dict[str, torch.Tensor]:
    # the tensors of a position table that a step with fixed changes under the names of their attributes
    tables = {"writers": history.writers, "lengths": history.lengths, "taken": history.taken}
    if history.columns is not None:
        tables["columns"] = history.columns
    return tables


def tensors(state: Dict[str, Any]) -> List[torch.Tensor]:
    """
    Lists the tensors of the KV cache and the position table that a step, a reorder or :func:`assign` reads or writes.

    :param state: a decoder state with ``fixed`` that was stepped before
    :return: the tensors in a fixed order
    """
    history, store = state["history"], state["history"].store
    assert history.fixed, "only a fixed cache keeps the storage of its tables"

    # the backbone adds one to the position of the state in every step
    found = [state["rf_state"].pos.raw_tensor, history.rows, store.in_order]
    found += [*_tables(history).values(), *store.ropes.values()]
    for k_buffer, v_buffer in store.buffers.values():
        found += [k_buffer, v_buffer]

    return found


def snapshot(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Copies the position table of a state so that :func:`assign` can write it back into the state.

    :param state: a decoder state with ``fixed``
    :return: the state with the copied position table
    """
    history = state["history"]
    assert history.fixed, "only a fixed cache keeps the storage of its tables"
    copy = history._new()
    copy.__dict__.update({name: table.clone() for name, table in _tables(history).items()})
    return {**state, "history": copy}


def assign(target: Dict[str, Any], source: Dict[str, Any], *, rows: Optional[torch.Tensor] = None) -> None:
    """
    Updates the position table of a decoder state in place with the values of another state. Both states have ``fixed``
    and share one KV cache.

    :param target: the decoder state of the search
    :param source: the state after a step or a snapshot to start again from
    :param rows: the slot of every hypothesis of the source (P,). With None the source has a hypothesis for every slot.
    """
    old, new = target["history"], source["history"]
    assert old.fixed and new.store is old.store, "only states of one fixed cache are written into each other"
    values = _tables(new)
    for name, table in _tables(old).items():
        # the index of the next entry is one number for all slots
        if rows is None or name == "taken":
            table.copy_(values[name])
        else:
            table.index_copy_(0, rows, values[name])


def step(
    rf_backbone,
    source: Tensor,
    state: Dict[str, Any],
    *,
    active: Optional[torch.Tensor] = None,
    keep: bool = True,
    collected_outputs: Optional[Dict[str, Tensor]] = None,
    encoder: Optional[rf.State] = None,
    call: Optional[Callable[..., Tuple[Tensor, rf.State]]] = None,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Runs one decoder step. The given state stays valid.

    :param rf_backbone: an rf TransformerDecoder whose self-attention layers call :func:`attend`
    :param source: the decoder input of every hypothesis at this step [batch, model dim]
    :param state: the decoder state of :func:`initial_state`
    :param active: the hypotheses that advance (R,). The others keep their history and their outputs must not be used.
        With None all hypotheses advance.
    :param keep: whether the step adds an entry to the KV cache. With ``keep=False`` no further step may start from the
        new state.
    :param collected_outputs: filled with the output of every layer when given
    :param encoder: the input of every layer besides the output of the layer before
    :param call: runs the backbone over the step. The default is the call of the backbone itself.
    :return: the backbone output [batch, out dim] and the new decoder state
    """
    history = state["history"].stepped(active, keep=keep)
    pos = state["rf_state"].pos
    if rf_backbone.pos_enc is not None and (history.fixed or not history.aligned):
        # the absolute encoding of the current position of every hypothesis
        pos = Tensor("pos", dims=[state["batch_dim"]], dtype="int64", raw_tensor=history.positions)
    out, new_rf_state = (rf_backbone if call is None else call)(
        source,
        spatial_dim=single_step_dim,
        encoder=encoder,
        state=_state(rf_backbone, state["batch_dim"], history, pos)["rf_state"],
        collected_outputs=collected_outputs,
    )
    return out, {"batch_dim": state["batch_dim"], "rf_state": new_rf_state, "history": history}


def reordered(rf_backbone, state: Dict[str, Any], backrefs: torch.Tensor) -> Dict[str, Any]:
    """
    Gives every new hypothesis the history of its parent. No keys or values are copied.

    :param rf_backbone: the rf TransformerDecoder of the state
    :param state: the decoder state
    :param backrefs: the slot of the parent of every new hypothesis (P,). There may be fewer new hypotheses than slots
        (see :meth:`History.reordered`).
    :return: the decoder state of the new hypotheses. It has a batch dim of its own if there are fewer of them.
    """
    batch_dim, rows = state["batch_dim"], backrefs.size(0)
    rows_dim = batch_dim if rows == batch_dim.dimension else Dim(rows, name="batch")
    pos = state["rf_state"].pos
    if isinstance(pos, Tensor) and batch_dim in pos.dims:
        raw = pos.copy_compatible_to_dims_raw([batch_dim])
        pos = Tensor("pos", dims=[rows_dim], dtype=pos.dtype, raw_tensor=raw[backrefs.to(raw.device).long()])
    return _state(rf_backbone, rows_dim, state["history"].reordered(backrefs), pos)


def from_prefix(
    rf_backbone,
    rf_state: rf.State,
    *,
    batch_dim: Dim,
    prefix_dim: Dim,
    prefix_lens: torch.Tensor,
    beam_size: int,
    capacity: Optional[int],
    window: Optional[int] = None,
    sink: int = 0,
) -> Dict[str, Any]:
    """
    Builds the KV cache of a whole prefix that the backbone read in one pass. The prefix of an utterance is repeated for
    all its slots.

    With a window prefixes of one length go into a ring buffer. It keeps their latest positions. Prefixes of different
    lengths cannot share a ring buffer. Their KV cache keeps every entry.

    :param rf_backbone: the rf TransformerDecoder that read the prefix. Its attention classes derive from RETURNN's and
        give the base of their rotary encoding in ``sinusoid_base`` (see :func:`attend`).
    :param rf_state: the state that the full pass returned. Its layers hold the keys before the rotary encoding.
    :param batch_dim: the batch dim of the pass
    :param prefix_dim: the prefix dim of the pass
    :param prefix_lens: the number of positions of every prefix (B,)
    :param beam_size: the number of slots per utterance
    :param capacity: the capacity in decoder steps after the prefix. With None it starts small and grows once the KV
        cache is full. It is not used with a ring buffer.
    :param window: the number of recent positions the model attends over besides the current one. With None it attends
        over all positions.
    :param sink: the number of first positions the model attends over besides the window
    :return: the decoder state over B times beam_size slots
    """
    names = layer_names(rf_backbone)
    layers = dict(rf_backbone.layers.items())
    first = rf_state[names[0]].self_att.k_accum
    prefix_dims = [batch_dim, prefix_dim]
    longest: int = first.copy_compatible_to_dims_raw(prefix_dims + first.remaining_dims(prefix_dims)).size(1)
    rows = prefix_lens.numel() * beam_size
    device = first.raw_tensor.device
    lens = prefix_lens.to(device=device, dtype=torch.int64).repeat_interleave(beam_size)
    equal = bool((lens == longest).all())
    if window is not None and equal:
        ring, columns_kept = True, sink + window + 1
    else:
        ring, columns_kept = False, longest + max(capacity or DEFAULT_CAPACITY, 1)
    store = Store(rows=rows, capacity=columns_kept, device=device)
    store.next_column = longest

    history = History(store, window=window, sink=sink, ring=ring)
    history.lengths = history.positions = lens
    history.bound = longest
    if not equal:
        history.columns = store.in_order

    # the positions that the KV cache keeps and the indices of their entries
    # a ring buffer keeps the sink and the latest positions
    kept = columns = torch.arange(longest, device=device)
    if store.ring is not None:
        kept = kept[(kept < sink) | (kept >= longest - store.ring)]
        columns = history.slots(kept)

    for name in names:
        att = layers[name].self_att
        accum = rf_state[name].self_att
        k_raw = accum.k_accum.copy_compatible_to_dims_raw([*prefix_dims, att.num_heads, att.key_dim_per_head])
        v_raw = accum.v_accum.copy_compatible_to_dims_raw([*prefix_dims, att.num_heads, att.value_dim_per_head])
        if att.sinusoid_base is not None:
            positions = torch.arange(longest, device=device)
            rope = store.rope_rows(positions, base=att.sinusoid_base, feat_dim=att.key_dim_per_head, length=longest)
            k_raw = apply_rope(k_raw, rope[None, :, None])
        k_rows = k_raw.transpose(1, 2).repeat_interleave(beam_size, dim=0)
        v_rows = v_raw.transpose(1, 2).repeat_interleave(beam_size, dim=0)
        k_buffer, v_buffer = store.layer_buffers(name, k_rows[:, :, 0], v_rows[:, :, 0])
        k_buffer[:, :, columns] = k_rows[:, :, kept]
        v_buffer[:, :, columns] = v_rows[:, :, kept]

    rows_dim = Dim(rows, name="batch")
    pos = rf_state.pos
    if isinstance(pos, Tensor) and batch_dim in pos.dims:
        raw = pos.copy_compatible_to_dims_raw([batch_dim]).repeat_interleave(beam_size)
        pos = Tensor("pos", dims=[rows_dim], dtype=pos.dtype, raw_tensor=raw)
    return _state(rf_backbone, rows_dim, history, pos)

"""
The self-attention cache of step decoding. Every step is written in place and a beam reorder copies no keys or values.

All states of one search share a store. It holds the keys and values of every layer in buffers of rows x heads x
columns x dim. Every step writes a new column once and never changes an earlier state. A search that branches may step
one state more than once. The tables of a state say which buffer row and column hold each position of a row's history.
A beam reorder reorders only these tables. The store holds the keys after the rotary encoding of their position. A step
then encodes one key instead of the whole history.

The attention class of a layer hands the query, key and value of a step and its rotary base to :func:`attend`. The
cache needs to know nothing else about the class. The function from :func:`.history_attention.attention_for` attends
over the history and finds every position through both tables. The column of a position is the position itself while all
rows have the same history length and the steps take the columns in order. The table of columns is needed for rows that
advance apart, for a state that is stepped again and for prefixes of different lengths. A peek and a history longer than
the attention window take the general path. It gathers the positions that the model reads in the step.

Rows that advance together fill every column. Their store doubles once it is full. Rows that advance apart leave unused
columns behind. Once their store is full the positions in use move into a new store. The states before the move keep the
old store.

A peek reads the frame of a step without keeping it. It serves a search that only wants the scores of a frame.

Under an attention window the store holds only the columns that the model can still read. Every position is written to
its slot in a ring. Such a decode steps every state once. Rows that advance apart cannot share the slots. Their first
step leaves the ring and keeps every column from then on. This is possible only while no slot was written twice.

A fixed cache is for a search whose step is recorded into a graph. Its tables and buffers keep their storage. The column
of a step is a number on the device. Every step is written back into the state it started from. Rows that advance
together get all their columns at the start. For rows that advance apart the search makes room before its steps. This
moves the positions of a full store to its front or doubles its columns. A reorder may then also take fewer rows. These
rows are stepped in a state of their own and written back into some rows of the kept state. All states made from the
kept one write the same column. Only one of them may be stepped before it is written back.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor, single_step_dim
from returnn.torch.util.rope import apply_rope, apply_rope_plain

from i6_experiments.users.sheremeta.nn_rf.decoder.history_attention import attention_for, history_attention

# the free columns of a new store when the search gives no capacity
DEFAULT_CAPACITY = 32


class Store:
    """Holds the buffers, the column counter and the rotary tables that all states of one search share."""

    def __init__(self, *, rows: int, capacity: int, device: torch.device):
        """
        :param rows: rows of the search including the beam
        :param capacity: buffer columns allocated up front
        :param device: where the buffers live
        """
        self.rows = rows
        self.capacity = capacity
        self.device = device
        # the next column to hand out
        # in a ring it is the next position of the decode
        self.next_column = 0
        # the number of ring slots past the sink or None without a ring
        self.ring: Optional[int] = None
        # the key and value buffers (R, H, C, D) of every layer name
        # the keys are stored after the rotary encoding
        self.buffers: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        # the encoding of the positions (P, D) for every rotary base and key width
        self.ropes: Dict[Tuple[float, int], torch.Tensor] = {}
        # the table that has every position of every row in the column of its number (R, C)
        self.in_order = _in_order(rows, capacity, device)

    def take_column(self) -> int:
        """
        Hands out the next column. The buffers double when no column is left.

        :return: a column that no step wrote before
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
        Gives the buffers of a layer. They are made in its first step with the heads, widths and types of k and v.

        :param name: the layer
        :param k: a key of this step (P, H, D)
        :param v: a value of this step (P, H, V)
        :return: the key and value buffers of the layer over all rows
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
            # under a window the positions go past the columns
            size = max(length, self.capacity, 2 * (rope.size(0) if rope is not None else 0))
            positions_dim, feat_dim = Dim(size, name="history_positions"), Dim(width, name="key_dim_per_head")
            table = rf.sinusoidal_positional_encoding(spatial_dim=positions_dim, feat_dim=feat_dim, base=base)
            rope = table.copy_compatible_to_dims_raw([positions_dim, feat_dim]).to(
                device=self.device, dtype=torch.float32
            )
            self.ropes[(base, width)] = rope

        return rope

    def grow_ropes(self) -> None:
        """Makes the rotary tables as long as the buffers."""
        for base, width in list(self.ropes):
            self._rope_table(base, width, length=self.capacity)


def _in_order(rows: int, capacity: int, device: torch.device) -> torch.Tensor:
    # a table of columns that counts up in every row
    return torch.arange(capacity, dtype=torch.int32, device=device).repeat(rows, 1)


def _grown(buffer: torch.Tensor, capacity: int) -> torch.Tensor:
    # the buffer with free columns behind the old ones
    new = buffer.new_zeros(buffer.shape[:2] + (capacity,) + buffer.shape[3:])
    new[:, :, : buffer.size(2)] = buffer
    return new


class History:
    """Records in which buffer row and column every position of every row's history lives."""

    def __init__(
        self, store: Store, *, window: Optional[int] = None, sink: int = 0, ring: bool = False, fixed: bool = False
    ):
        """
        :param store: the buffers of the search
        :param window: the number of recent positions the model attends over besides the current one. With None it
            attends over all positions.
        :param sink: leading positions attended over besides the window
        :param ring: whether the positions past the sink take the slots of a ring as wide as the window
        :param fixed: whether the tables and buffers keep their storage. A step then takes its column from a counter on
            the device. A step recorded into a graph writes the next column every time it is replayed.
        """
        assert not (fixed and (window is not None or ring)), "a fixed cache has no attention window"
        self.store = store
        self.fixed = fixed
        self.column_index: Optional[torch.Tensor] = None
        # every row writes the buffer row of its own number
        self.rows = torch.arange(store.rows, device=store.device)
        # the buffer row of every position of every row's history
        self.writers = self.rows.view(-1, 1).repeat(1, store.capacity).int()
        # the buffer column of every position
        # None while it is the position itself or its slot in the ring
        self.columns: Optional[torch.Tensor] = None
        # positions in the history of every row
        self.lengths = torch.zeros(store.rows, dtype=torch.int64, device=store.device)
        # the column the next step of a fixed cache takes
        self.taken = torch.zeros(1, dtype=torch.int64, device=store.device)
        # the number of positions the model attends over in every row at the running step
        # it is one in a row whose output is not used
        self.attended = self.lengths
        # the position the frame of the running step takes in every row and the column it is written to
        self.positions = self.lengths
        self.column = -1
        # an upper bound of every row's length that is known on the host
        # it is the length itself while all rows have the same length
        self.bound = store.capacity if fixed else 0
        self.window = window
        self.sink = sink
        if ring:
            assert window is not None, "a ring is as wide as the window"
            store.ring = window + 1
        # the rows whose frame a peek reads without keeping it
        # None for a kept step
        self.peeked: Optional[torch.Tensor] = None

    @property
    def ring(self) -> Optional[int]:
        """
        :return: the number of ring slots past the sink or None without a ring
        """
        return self.store.ring

    @property
    def aligned(self) -> bool:
        """
        :return: whether every row has the same length and reads position p from column p
        """
        return self.columns is None and self.ring is None

    def slots(self, positions: torch.Tensor) -> torch.Tensor:
        """
        :param positions: positions of the ring's history
        :return: the column every one of them is written to
        """
        assert self.ring is not None, "only the positions of a ring take slots"
        return torch.where(positions < self.sink, positions, self.sink + (positions - self.sink) % self.ring)

    def _with_capacity(self, table: torch.Tensor, fill: Optional[torch.Tensor]) -> torch.Tensor:
        # widens a table to the columns of the store and fills the new ones with fill or zeros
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
        Gives every active row the frame of a step at its next position.

        :param active: the rows that advance (R,). With None all rows advance.
        :param keep: whether to keep the frame. A peek does not keep it.
        :return: the history of the step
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
            # a peek writes nothing and reads the frame from its own key and value
            new.peeked = torch.ones_like(self.rows, dtype=torch.bool) if active is None else active
            new.lengths = self.lengths + new.peeked.long()
            return new
        if self.ring is not None and active is not None:
            # rows that advance apart cannot share the slots and the store leaves the ring for good
            # every position is in the column of its number while no slot was written twice
            assert self.bound <= self.sink + self.ring, "rows that advance apart after the window wrapped"
            self.store.ring = None
        if self.ring is not None:
            assert self.bound == self.store.next_column, "a decode under a window steps every state once"
            self.store.next_column += 1
            new.column = int(self.slots(torch.tensor(self.bound)))
            # overwrites the slot of a position that no state reads any more
            new.writers[:, new.column] = self.rows.int()
            new.lengths = new.attended = self.lengths + 1
            return new
        if self.columns is not None and self.store.next_column == self.store.capacity:
            return self.moved().stepped(active)
        new.column = self.store.take_column()
        new.writers = self._with_capacity(self.writers, self.rows)
        if active is None and self.aligned and new.column == self.bound:
            # the column is the position and every state writes the same entries there
            new.writers[:, new.column] = self.rows.int()
            new.lengths = new.attended = self.lengths + 1
            return new
        new.columns = self.store.in_order if self.columns is None else self._with_capacity(self.columns, None)
        new._append(active, new.column)
        return new

    def _append(self, active: Optional[torch.Tensor], column: Union[int, torch.Tensor]) -> None:
        """
        Puts the frame of the running step behind the history of every active row. It writes into copies of the tables
        because another state stepped from the same one may write the same positions.

        :param active: the rows that advance (R,). With None all rows advance.
        :param column: the column of the step as a number or once per row (R, 1)
        """
        assert self.columns is not None, "the frame of a row is not in the column of its position"
        # in a row that does not advance the entry lies past its length
        index = self.lengths.view(-1, 1)
        self.writers = self.writers.scatter(1, index, self.rows.int().view(-1, 1))
        self.columns = self.columns.scatter(1, index, column)
        if active is None:
            active = torch.ones_like(self.rows, dtype=torch.bool)
        self.lengths = self.lengths + active.long()
        self.attended = torch.where(active, self.lengths, 1)

    def _read_in_order(self, buffer: torch.Tensor, longest: int) -> torch.Tensor:
        """
        :param buffer: a buffer of the store (R, H, C, D)
        :param longest: positions of the longest history
        :return: the entries of every row's positions in their order (R, H, longest, D)
        """
        assert self.columns is not None, "rows that advance together fill every column"
        writers, columns = self.writers[:, :longest].long(), self.columns[:, :longest].long()
        return buffer[writers, :, columns].transpose(1, 2)

    def moved(self) -> "History":
        """
        Copies the positions of every row into a new store in their order.

        :return: the history over the new store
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
        Reserves the columns for the next steps of a fixed cache whose rows advance apart. All steps that an earlier
        call made room for must have been taken.

        If the store has too few free columns, the positions of all histories move to the front of the buffers. This
        frees the columns behind them. The positions do not move if the longest history fills more than three quarters
        of the columns. If there are still too few free columns, the store doubles its columns until every step has one.

        :param num_steps: the number of steps
        :return: the same history or its replacement over larger tables and buffers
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
        Gives every row the history of its parent. The buffers stay untouched.

        :param backrefs: the parent row of every new row (P,). Only a fixed cache whose rows advance apart takes fewer
            rows than it has.
        :return: the reordered history
        """
        assert self.peeked is None, "a peek is read once and not reordered"
        backrefs = backrefs.to(device=self.writers.device, dtype=torch.int64)
        new = self._new()
        if backrefs.size(0) != self.rows.size(0):
            assert self.fixed and self.columns is not None, "only rows of a fixed cache that advance apart are left out"
            assert backrefs.size(0) < self.rows.size(0), "a state has at most the rows of the cache"
            # fewer rows write the first buffer rows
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
        Lists the V positions that the model reads for every row. Their ranks in the rotary encoding are 0 to V - 1.

        :return: the positions (R, V), whether the model attends over each of them (R, V) and the rank of the step's own
            frame (R,)
        """
        rows = self.lengths.size(0)
        device = self.lengths.device
        lengths = self.lengths.view(-1, 1)
        last = (self.lengths - 1).clamp(min=0)
        if self.window is None or self.bound <= self.sink + self.window + 1:
            positions = torch.arange(self.bound, device=device).expand(rows, -1)
            return positions, positions < lengths, last
        # the first sink positions and the window before the step's own frame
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
        :param positions: positions of every row (R, V). The result has no meaning for a position past a row's history.
        :return: the buffer row and column of every one of them (R, V)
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
    The step cache state of one layer. It holds the history that all layers share and the name of the layer in the
    store. An attention class takes it in place of RETURNN's causal self-attention state. It does not have the keys,
    values and history axis of that state.
    """

    def __init__(self, *_args, history: Optional[History] = None, name: Optional[str] = None):
        """
        :param history: the shared history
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
    Runs one decoder step of a causal self-attention layer over its cache. The attention class of the layer calls it
    when its state is a :class:`LayerHistory`. The class merges the heads and projects the output itself.

    :param query: the query of every row at this step [batch, num_heads, key_dim]
    :param key: the key of every row at this step before any rotary encoding [batch, num_heads, key_dim]
    :param value: the value of every row at this step [batch, num_heads, value_dim]
    :param state: the layer's state of the running step
    :param num_heads: the heads
    :param key_dim: the key width per head
    :param value_dim: the value width per head
    :param rope_base: the base of the layer's rotary encoding as :func:`rf.sinusoidal_positional_encoding` takes it. The
        usual base is ``10_000 ** (1 - 2 / key_dim.dimension)``. A layer without a rotary encoding gives None.
    :return: the attention output of every row and head [batch, num_heads, value_dim]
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
        # a state of fewer rows writes the first buffer rows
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
            # the frame of a peek is in no buffer and is read from its own key and value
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
        # a row with no position yet reads its first one and its output is not used
        first = torch.arange(positions.size(1), device=visible.device) == 0
        visible = visible | (history.lengths.view(-1, 1) == 0) & first
        out_raw = F.scaled_dot_product_attention(
            q_raw.unsqueeze(2), keys, values, attn_mask=visible.view(visible.size(0), 1, 1, -1)
        ).squeeze(2)

    return Tensor(
        "att_step", dims=[batch_dim, num_heads, value_dim], dtype=value.dtype, raw_tensor=out_raw.to(v_raw.dtype)
    )


def _rotated(raw: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    # a compiled function cannot run inside the trace of a step
    return apply_rope_plain(raw, rope) if rf.is_static_traceable() else apply_rope(raw, rope)


def layer_names(rf_backbone) -> list:
    """
    :param rf_backbone: an rf TransformerDecoder
    :return: the names of its layers
    """
    return [name for name, _ in rf_backbone.layers.items()]


def _state(rf_backbone, batch_dim: Dim, history: History, pos: Any) -> Dict[str, Any]:
    # the decoder state with every layer on the history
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
    :param rf_backbone: an rf TransformerDecoder whose layers attend through :func:`attend`
    :param batch_size: rows of the search including the beam
    :param capacity: the largest number of steps in the search. With None the buffers grow when they are full. It is not
        used under a window because the store then holds only the columns of the window and the sink.
    :param window: the number of recent positions the model attends over besides the current one. With None it attends
        over all positions.
    :param sink: leading positions attended over besides the window
    :param fixed: whether the tables and buffers keep their storage. A search needs this to record its step into a graph
        and to write the state back (see :func:`assign`). Every step then advances all rows and needs the capacity
        unless ``apart`` holds.
    :param apart: whether the rows of a fixed cache may advance apart. Every step then needs room first (see
        :func:`with_room`).
    :return: the decoder state with the batch dim, the rf state and the history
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
    Makes room for the next steps of a fixed cache whose rows advance apart (see :meth:`History.with_room`). The search
    calls it on the host before these steps. An earlier snapshot does not fit the buffers any more.

    :param state: the decoder state
    :param num_steps: the number of steps
    :return: the same state or its replacement over larger storage
    """
    history = state["history"].with_room(num_steps)
    return state if history is state["history"] else {**state, "history": history}


def _tables(history: History) -> Dict[str, torch.Tensor]:
    # the tables that a step of a fixed cache changes under the names of their attributes
    tables = {"writers": history.writers, "lengths": history.lengths, "taken": history.taken}
    if history.columns is not None:
        tables["columns"] = history.columns
    return tables


def tensors(state: Dict[str, Any]) -> List[torch.Tensor]:
    """
    Lists the tensors of the cache that a step, a reorder or :func:`assign` reads or writes.

    :param state: a decoder state of a fixed cache that was stepped before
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
    Copies the tables of a state so that :func:`assign` can write them back into it.

    :param state: a decoder state of a fixed cache
    :return: the state with the copied tables
    """
    history = state["history"]
    assert history.fixed, "only a fixed cache keeps the storage of its tables"
    copy = history._new()
    copy.__dict__.update({name: table.clone() for name, table in _tables(history).items()})
    return {**state, "history": copy}


def assign(target: Dict[str, Any], source: Dict[str, Any], *, rows: Optional[torch.Tensor] = None) -> None:
    """
    Writes the tables of a state into those of another state. Both belong to one fixed cache and share its buffers.

    :param target: the state that a recorded step starts from. Its tables keep their storage.
    :param source: the state after the step or a snapshot to start over from
    :param rows: the target row of every source row (P,). With None the source covers all rows.
    """
    old, new = target["history"], source["history"]
    assert old.fixed and new.store is old.store, "only states of one fixed cache are written into each other"
    values = _tables(new)
    for name, table in _tables(old).items():
        # the next column is one number for all rows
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
    Advances the decoder by one frame. The given state stays valid.

    :param rf_backbone: an rf TransformerDecoder whose layers attend through :func:`attend`
    :param source: the input of every row at this step [batch, model dim]
    :param state: the decoder state of :func:`initial_state`
    :param active: the rows that advance (R,). The others keep their history and their outputs must not be used. With
        None all rows advance.
    :param keep: whether to keep the frame. A peek does not keep it and its state must not be stepped further.
    :param collected_outputs: filled with the output of every layer when given
    :param encoder: the input of every layer besides the stream
    :param call: runs the backbone over the step. The default is the call of the backbone itself.
    :return: the backbone output [batch, out dim] and the new decoder state
    """
    history = state["history"].stepped(active, keep=keep)
    pos = state["rf_state"].pos
    if rf_backbone.pos_enc is not None and (history.fixed or not history.aligned):
        # the absolute encoding of every row at its own position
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
    Gives every row the history of its parent. No buffer is copied.

    :param rf_backbone: the rf TransformerDecoder of the state
    :param state: the decoder state
    :param backrefs: the parent row of every new row (P,). There may be fewer new rows (see :meth:`History.reordered`).
    :return: the reordered state. It has a batch dim of its own if it has fewer rows.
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
    Builds the cache of a whole prefix that the backbone read in one pass. Every row is repeated for its beam.

    Under a window prefixes of one length go into the slots of a ring. The slots keep the latest positions. Prefixes of
    different lengths leave the rows at different positions. Such rows cannot share the slots. Their cache keeps every
    column.

    :param rf_backbone: the rf TransformerDecoder that read the prefix. Its attention classes derive from RETURNN's and
        give the base of their rotary encoding in ``sinusoid_base`` (see :func:`attend`).
    :param rf_state: the state that the full pass returned. Its layers hold the keys before the rotary encoding.
    :param batch_dim: the batch dim of the pass
    :param prefix_dim: the prefix dim of the pass
    :param prefix_lens: positions of every prefix (B,)
    :param beam_size: hypotheses per sequence
    :param capacity: the largest number of steps after the prefix. With None the buffers grow when they are full. It is
        not used in a ring.
    :param window: the number of recent positions the model attends over besides the current one. With None it attends
        over all positions.
    :param sink: leading positions attended over besides the window
    :return: the decoder state over B times beam_size rows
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

    # the positions the buffers keep and their columns
    # a ring keeps the sink and the latest positions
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

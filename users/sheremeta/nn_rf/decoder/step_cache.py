"""
The KV cache of a decoder that runs step by step. A reorder of the beam copies no keys or values.

All decoder states of one search share one KV cache (:class:`Store`). It has a key and a value tensor of slots x heads x
capacity x dim for every layer. Every decoder step writes one new entry per slot at the next index. The earlier entries
stay as they are and a search may run several steps from one state. The position table of a state (:class:`History`)
gives the entry of every position of every hypothesis. It holds the slot that computed the entry (``writers``) and the
index of the entry in this slot (``columns``). A reorder of the beam changes only this table. The KV cache holds the
keys after the rotary encoding of their position. The decoder then encodes only the newest key in a step.

The attention class of a layer passes the query, key and value of a step and its rotary base to :func:`attend`. The KV
cache needs to know nothing else about the class. :func:`.history_attention.history_attention` computes the attention
over the history with the position table. ``columns`` is not needed while all hypotheses have the same length and the
index of every entry is its position. It is needed once only some hypotheses advance in a step, for a second step from
the same state and for prefixes of different lengths. A step with ``keep=False`` and a history longer than the attention
window take the general path. It gathers the keys and values that the model reads in the step.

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

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import returnn.frontend as rf
from returnn.frontend.attention import _apply_rope
from returnn.tensor import Dim, Tensor, single_step_dim

from i6_experiments.users.sheremeta.nn_rf import graph_step
from i6_experiments.users.sheremeta.nn_rf.decoder.history_attention import _size, entries, history_attention

if TYPE_CHECKING:
    import torch

# the number of free entries per slot in a new KV cache when the search gives no capacity
DEFAULT_CAPACITY = 32


class Store:
    """The KV cache that all decoder states of one search share. It also holds the rotary encoding of the positions."""

    def __init__(self, *, slots_dim: Dim, capacity: int, device: str):
        """
        :param slots_dim: the slots of all utterances in the batch
        :param capacity: the number of entries per slot that are allocated up front
        :param device: the device of the keys and values
        """
        self.slots_dim = slots_dim
        self.capacity = capacity
        self.device = device
        # the entries of a slot and the positions of a position table
        self.capacity_dim = Dim(capacity, name="capacity")
        self.positions_dim = Dim(capacity, name="positions")
        # the index of the next entry
        # in a ring buffer it is the next position
        self.next_column = 0
        # the number of indices that a ring buffer overwrites or None without a ring buffer
        self.ring: Optional[int] = None
        # the keys and the values [slots, heads, capacity, width] of every layer name in this order
        # the keys are stored after the rotary encoding
        self.buffers: Dict[str, Tuple[Tensor, Tensor]] = {}
        # the encoding of the positions [rope positions, key dim] for every rotary base and key dim
        self.ropes: Dict[Tuple[float, Dim], Tensor] = {}

    @property
    def in_order(self) -> Tensor:
        """
        :return: the columns of a position table in which the index of every entry is its position [positions]
        """
        return rf.range_over_dim(self.positions_dim, dtype="int32", device=self.device)

    def take_column(self) -> int:
        """
        Reserves the index of the next entry. The capacity doubles first if the KV cache is full.

        :return: an index that no step wrote before
        """
        if self.next_column == self.capacity:
            old_dim, self.capacity = self.capacity_dim, 2 * self.capacity
            self.capacity_dim = Dim(self.capacity, name="capacity")
            self.positions_dim = Dim(self.capacity, name="positions")
            for name, buffers in self.buffers.items():
                keys, values = [self._grown(buffer, old_dim) for buffer in buffers]
                self.buffers[name] = (keys, values)
        column = self.next_column
        self.next_column += 1
        return column

    def _grown(self, buffer: Tensor, old_dim: Dim) -> Tensor:
        """
        :param buffer: the keys or the values of a layer over the old entries of a slot
        :param old_dim: the old entries of a slot
        :return: a larger tensor with the old entries at its front
        """
        new, _ = rf.pad(
            buffer, axes=[old_dim], padding=[(0, self.capacity - _size(old_dim))], out_dims=[self.capacity_dim]
        )
        return new

    def empty_like(self, buffer: Tensor) -> Tensor:
        """
        :param buffer: the keys or the values of a layer
        :return: zeros with the heads, width and type of the buffer over the slots and the capacity of this KV cache
        """
        _, heads_dim, _, width_dim = buffer.dims
        dims = [self.slots_dim, heads_dim, self.capacity_dim, width_dim]
        return rf.zeros(dims, dtype=buffer.dtype, device=self.device)

    def layer_buffers(
        self, name: str, key: Tensor, value: Tensor, *, num_heads: Dim, key_dim: Dim, value_dim: Dim
    ) -> Tuple[Tensor, Tensor]:
        """
        Gives the keys and the values of a layer. The first step of the layer allocates them with the types of key and
        value.

        :param name: the layer
        :param key: the key of every hypothesis at this step after the rotary encoding
        :param value: the value of every hypothesis at this step
        :param num_heads: the heads
        :param key_dim: the key width per head
        :param value_dim: the value width per head
        :return: the keys and the values of the layer over all slots
        """
        if name not in self.buffers:
            keys = rf.zeros(
                [self.slots_dim, num_heads, self.capacity_dim, key_dim], dtype=key.dtype, device=self.device
            )
            values = rf.zeros(
                [self.slots_dim, num_heads, self.capacity_dim, value_dim], dtype=value.dtype, device=self.device
            )
            self.buffers[name] = (keys, values)
        return self.buffers[name]

    def write(self, buffer: Tensor, new: Tensor, *, hyps_dim: Dim, column: Tensor) -> None:
        """
        Writes the key or the value of every hypothesis into the KV cache in place. Hypothesis i writes into slot i.
        With fewer hypotheses than slots the other slots get zeros at this index.

        :param buffer: the keys or the values of a layer
        :param new: the key or the value of every hypothesis [hyps, heads, width]
        :param hyps_dim: the hypotheses
        :param column: the index of the new entries [] on the device
        """
        part_dim = Dim(1, name="column")
        index = rf.set_sparse_dim(rf.expand_dim(column, part_dim), self.capacity_dim)
        graph_step.assign(buffer, rf.expand_dim(self.over_slots(new, hyps_dim), part_dim), indices=index)

    def over_slots(self, value: Tensor, hyps_dim: Dim) -> Tensor:
        """
        :param value: a value of every hypothesis [hyps, ...]
        :param hyps_dim: the hypotheses. Hypothesis i belongs to slot i.
        :return: the value of every slot [slots, ...]. Slots without a hypothesis get zeros.
        """
        if hyps_dim is self.slots_dim:
            return value
        free = _size(self.slots_dim) - _size(hyps_dim)
        assert free >= 0, f"{hyps_dim} has more hypotheses than {self.slots_dim} has slots"
        padded, _ = rf.pad(value, axes=[hyps_dim], padding=[(0, free)], out_dims=[self.slots_dim])
        return padded

    def rope_rows(self, positions: Tensor, *, base: float, key_dim: Dim, length: int) -> Tensor:
        """
        :param positions: positions [...] on the device
        :param base: the rotary base of the layer
        :param key_dim: the key dim per head
        :param length: a bound of the positions that is known on the host
        :return: the rotary encoding of the positions [..., key dim] in float32
        """
        table = self._rope_table(base, key_dim, length=length)
        (table_dim,) = table.remaining_dims(key_dim)

        return rf.gather(table, indices=positions, axis=table_dim)

    def _rope_table(self, base: float, key_dim: Dim, *, length: int) -> Tensor:
        """
        Gives a rotary table. A table that is too short is replaced by a larger one.

        :param base: a rotary base
        :param key_dim: the key dim per head
        :param length: the smallest number of positions in the table
        :return: the rotary encoding of the positions [rope positions, key dim]
        """
        rope = self.ropes.get((base, key_dim))
        size = 0 if rope is None else _size(rope.remaining_dims(key_dim)[0])
        if rope is None or size < length:
            # with a ring buffer there are more positions than entries
            table_dim = Dim(max(length, self.capacity, 2 * size), name="rope_positions")
            rope = rf.sinusoidal_positional_encoding(
                spatial_dim=table_dim, feat_dim=key_dim, base=base, dtype="float32", device=self.device
            )
            self.ropes[(base, key_dim)] = rope

        return rope

    def grow_ropes(self) -> None:
        """Makes every rotary table as long as the capacity."""
        for base, key_dim in list(self.ropes):
            self._rope_table(base, key_dim, length=self.capacity)


class History:
    """The position table of a decoder state. It gives the KV cache entry of every position of every hypothesis."""

    def __init__(
        self,
        store: Store,
        *,
        hyps_dim: Dim,
        window: Optional[int] = None,
        sink: int = 0,
        ring: bool = False,
        fixed: bool = False,
    ):
        """
        :param store: the KV cache of the search
        :param hyps_dim: the hypotheses of the state. Hypothesis i writes into slot i.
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
        self.hyps_dim = hyps_dim
        # the index of the entries of the current step on the device
        # None for a step that adds no entry
        self.column_index: Optional[Tensor] = None
        # the slot that computed the entry of every position of every hypothesis [hyps, positions]
        self.writers = _materialized(self.rows, [hyps_dim, store.positions_dim])
        # the index of the entry of every position [hyps, positions]
        # None while it is the position itself or its index in the ring buffer
        self.columns: Optional[Tensor] = None
        # the number of positions of every hypothesis [hyps]
        self.lengths = rf.zeros([hyps_dim], dtype="int64", device=store.device)
        # the index of the next entry on the device []
        # only a state with fixed uses it
        self.taken = rf.zeros((), dtype="int64", device=store.device)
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
        self.peeked: Optional[Tensor] = None

    @property
    def rows(self) -> Tensor:
        """
        :return: the slot of every hypothesis [hyps]
        """
        return rf.range_over_dim(self.hyps_dim, dtype="int32", device=self.store.device)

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

    def slots(self, positions: Tensor) -> Tensor:
        """
        :param positions: positions of a history
        :return: the index of every position in the ring buffer
        """
        assert self.ring is not None, "only the positions of a ring take slots"
        return rf.where(positions < self.sink, positions, self.sink + (positions - self.sink) % self.ring)

    def _slot(self, position: int) -> int:
        """
        :param position: a position of a history
        :return: its index in the ring buffer
        """
        assert self.ring is not None, "only the positions of a ring take slots"
        return position if position < self.sink else self.sink + (position - self.sink) % self.ring

    def _with_capacity(self, table: Tensor, fill: Optional[Tensor]) -> Tensor:
        """
        :param table: a position table [hyps, positions]
        :param fill: what the new positions of every hypothesis get [hyps]. With None they get zeros.
        :return: the table over the positions of the KV cache
        """
        store = self.store
        (positions_dim,) = table.remaining_dims(self.hyps_dim)
        if positions_dim is store.positions_dim:
            return table
        old = _size(positions_dim)
        new, _ = rf.pad(
            table, axes=[positions_dim], padding=[(0, store.capacity - old)], out_dims=[store.positions_dim]
        )
        if fill is None:
            return new
        return rf.where(store.in_order >= old, fill, new)

    def _new(self) -> "History":
        new = History.__new__(History)
        new.__dict__.update(self.__dict__)
        return new

    def _write_own_slots(self, writers: Tensor, column: Tensor) -> None:
        """
        Gives every hypothesis the entry of its own slot at an index. It writes into the table in place.

        :param writers: the slot that computed the entry of every position [hyps, positions]
        :param column: the index []
        """
        (positions_dim,) = writers.remaining_dims(self.hyps_dim)
        part_dim = Dim(1, name="column")
        index = rf.set_sparse_dim(rf.expand_dim(column, part_dim), positions_dim)
        graph_step.assign(writers, rf.expand_dim(self.rows, part_dim), indices=index)

    def stepped(self, active: Optional[Tensor], *, keep: bool = True) -> "History":
        """
        Adds the position of a decoder step to every hypothesis that advances.

        :param active: the hypotheses that advance [hyps]. With None all hypotheses advance.
        :param keep: whether the step adds an entry to the KV cache
        :return: the position table of the step
        """
        assert self.peeked is None, "a peek is read once and not stepped further"
        store = self.store
        new = self._new()
        new.positions = self.lengths
        new.column_index = None
        if self.fixed:
            assert keep, "a fixed cache keeps every step"
            new.column_index, new.taken = self.taken, self.taken + 1
            if self.columns is not None:
                new._append(active, self.taken)
                return new
            assert active is None, "a fixed cache with all its columns steps every row"
            self._write_own_slots(new.writers, self.taken)
            new.lengths = new.attended = self.lengths + 1
            return new
        new.bound = self.bound + 1
        if not keep:
            # the model reads the key and value of this step without an entry in the KV cache
            if active is None:
                active = rf.full(dims=[self.hyps_dim], fill_value=True, dtype="bool", device=store.device)
            new.peeked = active
            new.lengths = self.lengths + rf.cast(active, "int64")
            return new
        if self.ring is not None and active is not None:
            # hypotheses of different lengths cannot share a ring buffer and every entry is kept from now on
            # the index of every entry is its position while no index was written twice
            assert self.bound <= self.sink + self.ring, "rows that advance apart after the window wrapped"
            store.ring = None
        if self.ring is not None:
            assert self.bound == store.next_column, "a decode under a window steps every state once"
            store.next_column += 1
            new.column = self._slot(self.bound)
            new.column_index = rf.convert_to_tensor(new.column, dtype="int64", device=store.device)
            # replaces a position that the model does not read any more
            self._write_own_slots(new.writers, new.column_index)
            new.lengths = new.attended = self.lengths + 1
            return new
        if self.columns is not None and store.next_column == store.capacity:
            return self.moved().stepped(active)
        new.column = store.take_column()
        new.column_index = rf.convert_to_tensor(new.column, dtype="int64", device=store.device)
        new.writers = self._with_capacity(self.writers, self.rows)
        if active is None and self.aligned and new.column == self.bound:
            # the index is the position and every state writes the same slots there
            self._write_own_slots(new.writers, new.column_index)
            new.lengths = new.attended = self.lengths + 1
            return new
        new.columns = store.in_order if self.columns is None else self._with_capacity(self.columns, None)
        new._append(active, new.column_index)
        return new

    def _append(self, active: Optional[Tensor], column: Tensor) -> None:
        """
        Adds the position of the current step to every hypothesis that advances. It writes into copies of the position
        table because a second step from the same state may write the same positions.

        :param active: the hypotheses that advance [hyps]. With None all hypotheses advance.
        :param column: the index of the new entries []
        """
        assert self.columns is not None, "the frame of a row is not in the column of its position"
        # for a hypothesis that does not advance this writes past its length
        (positions_dim,) = self.writers.remaining_dims(self.hyps_dim)
        positions = rf.range_over_dim(positions_dim, dtype="int64", device=self.store.device)
        at_end = rf.compare_bc(positions, "==", self.lengths)
        self.writers = rf.where(at_end, self.rows, self.writers)
        self.columns = rf.where(at_end, rf.cast(column, "int32"), self.columns)
        if active is None:
            self.lengths = self.attended = self.lengths + 1
            return
        self.lengths = self.lengths + rf.cast(active, "int64")
        self.attended = rf.where(active, self.lengths, 1)

    def _read_in_order(self, buffer: Tensor, longest_dim: Dim) -> Tensor:
        """
        :param buffer: the keys or the values of a layer
        :param longest_dim: the positions of the longest hypothesis
        :return: the keys or values of every hypothesis in the order of its positions [hyps, longest, heads, width]
        """
        assert self.columns is not None, "rows that advance together fill every column"
        (positions_dim,) = self.writers.remaining_dims(self.hyps_dim)
        read = rf.range_over_dim(longest_dim, dtype="int64", device=self.store.device)
        writers = rf.gather(self.writers, indices=read, axis=positions_dim)
        columns = rf.gather(self.columns, indices=read, axis=positions_dim)
        return entries(buffer, writers, columns, slots_dim=self.store.slots_dim, capacity_dim=self.store.capacity_dim)

    def _write_in_order(self, target: Tensor, buffer: Tensor, *, longest_dim: Dim, capacity_dim: Dim) -> None:
        """
        Writes the entries of every hypothesis in the order of its positions to the front of its slot. It writes into
        the target in place.

        :param target: the keys or the values of a layer that take the entries. It may be the buffer itself.
        :param buffer: the keys or the values of the layer in the KV cache of this state
        :param longest_dim: the positions of the longest hypothesis
        :param capacity_dim: the entries of a slot of the target
        """
        read = self.store.over_slots(self._read_in_order(buffer, longest_dim), self.hyps_dim)
        front = rf.range_over_dim(longest_dim, dtype="int64", device=self.store.device)
        graph_step.assign(target, read, indices=rf.set_sparse_dim(front, capacity_dim))

    def _longest(self) -> int:
        """
        :return: the number of positions of the longest hypothesis. It waits for the device.
        """
        return int(_raw(rf.reduce_max(self.lengths, axis=self.hyps_dim)))

    def moved(self) -> "History":
        """
        Copies the entries of every hypothesis into a new KV cache in the order of its positions.

        :return: the position table for the new KV cache
        """
        longest = self._longest()
        capacity = longest + max(longest, DEFAULT_CAPACITY)
        store = Store(slots_dim=self.store.slots_dim, capacity=capacity, device=self.store.device)
        store.next_column = longest
        store.ropes = dict(self.store.ropes)
        longest_dim = Dim(longest, name="longest")
        for name, (keys, values) in self.store.buffers.items():
            new_keys, new_values = store.empty_like(keys), store.empty_like(values)
            self._write_in_order(new_keys, keys, longest_dim=longest_dim, capacity_dim=store.capacity_dim)
            self._write_in_order(new_values, values, longest_dim=longest_dim, capacity_dim=store.capacity_dim)
            store.buffers[name] = (new_keys, new_values)
        new = History(store, hyps_dim=self.hyps_dim, window=self.window, sink=self.sink)
        new.lengths = new.positions = self.lengths
        new.columns = rf.expand_dim(store.in_order, self.hyps_dim)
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
        assert self.hyps_dim.dimension == store.slots_dim.dimension, "the positions of all rows move together"
        if store.next_column + num_steps > store.capacity:
            longest = self._longest()
            if 4 * longest <= 3 * store.capacity:
                longest_dim = Dim(longest, name="longest")
                for buffers in store.buffers.values():
                    for buffer in buffers:
                        self._write_in_order(buffer, buffer, longest_dim=longest_dim, capacity_dim=store.capacity_dim)
                graph_step.assign(self.writers, self.rows)
                graph_step.assign(self.columns, store.in_order)
                graph_step.assign(self.taken, longest)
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

    def reordered(self, backrefs: Tensor) -> "History":
        """
        Gives every new hypothesis the history of its parent. The KV cache does not change.

        :param backrefs: the hypothesis of the parent of every new hypothesis [new hyps]. There may be fewer new
            hypotheses than slots only with ``fixed`` and ``apart`` (see :func:`initial_state`).
        :return: the position table of the new hypotheses
        """
        assert self.peeked is None, "a peek is read once and not reordered"
        (hyps_dim,) = backrefs.dims
        if hyps_dim.dimension != self.hyps_dim.dimension:
            assert self.fixed and self.columns is not None, "only rows of a fixed cache that advance apart are left out"
            assert _size(hyps_dim) < _size(self.hyps_dim), "a state has at most the rows of the cache"
        new = self._new()
        # the entries of fewer hypotheses go into the first slots
        new.hyps_dim = hyps_dim
        new.writers = rf.gather(self.writers, indices=backrefs, axis=self.hyps_dim)
        new.columns = None if self.columns is None else rf.gather(self.columns, indices=backrefs, axis=self.hyps_dim)
        new.lengths = rf.gather(self.lengths, indices=backrefs, axis=self.hyps_dim)
        new.positions = new.lengths
        return new

    def direct(self) -> bool:
        """
        :return: whether the model can attend over the whole history with
            :func:`.history_attention.history_attention`
        """
        if self.peeked is not None:
            return False
        if self.window is not None and self.bound > self.sink + self.window + 1:
            return False
        return self.ring is None or self.bound <= self.sink + self.ring

    def read_positions(self) -> Tuple[Dim, Tensor, Tensor, Tensor]:
        """
        Lists the positions that the model reads for every hypothesis. Their ranks in the rotary encoding are 0 to the
        number of these positions minus one.

        :return: the read positions, the positions [hyps, read] or the same for all hypotheses [read], whether the
            model attends over each of them [hyps, read] and the rank of the current position [hyps]
        """
        device = self.store.device
        lengths = self.lengths
        last = rf.clip_by_value(lengths - 1, clip_value_min=0)
        if self.window is None or self.bound <= self.sink + self.window + 1:
            read_dim = Dim(self.bound, name="read")
            positions = rf.range_over_dim(read_dim, dtype="int64", device=device)
            return read_dim, positions, rf.compare_bc(positions, "<", lengths), last
        # the first sink positions, the window and the current position
        width = self.sink + self.window + 1
        read_dim = Dim(width, name="read")
        rank = rf.range_over_dim(read_dim, dtype="int64", device=device)
        trimmed = lengths > width
        kept = rf.where(rank < self.sink, rank, rf.combine_bc(lengths - width, "+", rank))
        positions = rf.where(trimmed, kept, rank)
        query_rank = rf.where(trimmed, width - 1, last)
        return read_dim, positions, trimmed | rf.compare_bc(positions, "<", lengths), query_rank

    def locate(self, positions: Tensor) -> Tuple[Tensor, Tensor]:
        """
        :param positions: positions of every hypothesis [hyps, read] or the same for all hypotheses [read]. The result
            has no meaning for a position past the end of the hypothesis.
        :return: the slot that computed the entry of every position [hyps, read] and the index of the entry
        """
        (positions_dim,) = self.writers.remaining_dims(self.hyps_dim)
        if self.ring is not None:
            columns = self.slots(positions)
            return rf.gather(self.writers, indices=columns, axis=positions_dim), columns
        index = rf.clip_by_value(positions, clip_value_max=_size(positions_dim) - 1)
        writers = rf.gather(self.writers, indices=index, axis=positions_dim)
        if self.columns is None:
            return writers, index
        return writers, rf.gather(self.columns, indices=index, axis=positions_dim)


def _materialized(value: Tensor, dims: Sequence[Dim]) -> Tensor:
    """
    :param value: a value over some of the dims
    :param dims: the dims of the table
    :return: a table with storage of its own that holds the value at every place of the other dims
    """
    table = rf.zeros(dims, dtype=value.dtype, device=value.device)
    graph_step.assign(table, value)
    return table


def _raw(value: Tensor) -> "torch.Tensor":
    """
    :param value: a tensor of the torch backend
    :return: its torch tensor
    """
    raw = value.raw_tensor
    assert raw is not None, f"{value} has no values"

    return raw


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
    hyps_dim = history.hyps_dim
    assert hyps_dim in query.dims, f"the query {query} is not over the hypotheses {hyps_dim} of the state"

    # a rotary layer encodes the new key once at its position
    rope = None
    if rope_base is not None:
        rope = store.rope_rows(history.positions, base=rope_base, key_dim=key_dim, length=history.bound)
        key = _apply_rope(key, rope, key_dim)

    keys, values = store.layer_buffers(
        state.name, key, value, num_heads=num_heads, key_dim=key_dim, value_dim=value_dim
    )
    if history.column_index is not None:
        # the entries of fewer hypotheses go into the first slots
        store.write(keys, key, hyps_dim=hyps_dim, column=history.column_index)
        store.write(values, value, hyps_dim=hyps_dim, column=history.column_index)

    if history.direct():
        if rope is not None:
            query = _apply_rope(query, rope, key_dim)
        out = history_attention(
            query,
            keys,
            values,
            history.writers,
            store.in_order if history.columns is None else history.columns,
            history.attended,
            slots_dim=store.slots_dim,
            capacity_dim=store.capacity_dim,
            num_heads=num_heads,
            key_dim=key_dim,
            value_dim=value_dim,
            longest=history.bound,
        )
    else:
        read_dim, positions, visible, query_rank = history.read_positions()
        writers, columns = history.locate(positions)
        read_keys = entries(keys, writers, columns, slots_dim=store.slots_dim, capacity_dim=store.capacity_dim)
        read_values = entries(values, writers, columns, slots_dim=store.slots_dim, capacity_dim=store.capacity_dim)
        if history.peeked is not None:
            # a step with keep=False has no entry and the model reads the key and value of the step itself
            own = rf.compare_bc(positions, "==", history.positions) & history.peeked
            read_keys = rf.where(own, key, read_keys)
            read_values = rf.where(own, value, read_values)
        if rope_base is not None:
            rank_rope = store.rope_rows(query_rank, base=rope_base, key_dim=key_dim, length=history.bound)
            query = _apply_rope(query, rank_rope, key_dim)
            if history.window is not None:
                # a stored key has the encoding of its position and a window gives the key a new rank
                # the key is rotated back by the distance from its position to its rank
                # the encoding of the distance with the sine negated does this
                distances = positions - rf.range_over_dim(read_dim, dtype="int64", device=store.device)
                back = store.rope_rows(distances, base=rope_base, key_dim=key_dim, length=history.bound)
                first_half = rf.range_over_dim(key_dim, device=store.device) < _size(key_dim) // 2
                read_keys = _apply_rope(read_keys, back * rf.where(first_half, -1.0, 1.0), key_dim)
        # for a hypothesis without a position the model reads the first entry and the output is not used
        first = rf.compare(rf.range_over_dim(read_dim, device=store.device), "==", 0)
        visible = visible | rf.combine_bc(rf.compare(history.lengths, "==", 0), "logical_and", first)
        out = rf.dot_attention(query, read_keys, read_values, key_dim=key_dim, axis=read_dim, attention_mask=visible)

    return rf.cast(out, value.dtype)


def layer_names(rf_backbone) -> list:
    """
    :param rf_backbone: an rf TransformerDecoder
    :return: the names of its layers
    """
    return [name for name, _ in rf_backbone.layers.items()]


def _state(rf_backbone, batch_dim: Dim, history: History, pos: Tensor) -> Dict[str, Any]:
    # the decoder state in which all layers share the position table
    rf_state = rf.State()
    for name in layer_names(rf_backbone):
        rf_state[name] = rf.State(self_att=LayerHistory(history=history, name=name))
    rf_state.pos = pos
    return {"batch_dim": batch_dim, "rf_state": rf_state, "history": history}


def _over(value: Union[Tensor, "torch.Tensor"], dim: Dim, *, device: str, dtype: str) -> Tensor:
    """
    :param value: one number for every index of dim. It is a tensor over one dim of the same size or a torch tensor.
    :param dim: the dim of the result
    :param device: the device of the result
    :param dtype: the type of the result
    :return: the value over dim
    """
    if not isinstance(value, Tensor):
        value = rf.convert_to_tensor(value, dims=[dim])
    (own_dim,) = value.dims
    if own_dim is not dim:
        assert own_dim.dimension == dim.dimension, f"{value} does not have the size of {dim}"
        value, _ = rf.replace_dim(value, in_dim=own_dim, out_dim=dim)

    return rf.cast(rf.copy_to_device(value, device), dtype)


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
    device = next(iter(rf_backbone.parameters())).device
    if window is not None:
        capacity = sink + window + 1
    batch_dim = Dim(batch_size, name="batch")
    store = Store(slots_dim=batch_dim, capacity=max(capacity or DEFAULT_CAPACITY, 1), device=device)
    history = History(store, hyps_dim=batch_dim, window=window, sink=sink, ring=window is not None, fixed=fixed)
    if apart:
        history.columns = _materialized(store.in_order, [batch_dim, store.positions_dim])
    return _state(rf_backbone, batch_dim, history, rf.zeros((), dtype="int32"))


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


def _tables(history: History) -> Dict[str, Tensor]:
    # the tensors of a position table that a step with fixed changes under the names of their attributes
    tables = {"writers": history.writers, "lengths": history.lengths, "taken": history.taken}
    if history.columns is not None:
        tables["columns"] = history.columns
    return tables


def state_tensors(state: Dict[str, Any]) -> List[Tensor]:
    """
    Lists the tensors of the KV cache and the position table that a step, a reorder or :func:`assign` reads or writes.

    :param state: a decoder state with ``fixed`` that was stepped before
    :return: the tensors in a fixed order
    """
    history, store = state["history"], state["history"].store
    assert history.fixed, "only a fixed cache keeps the storage of its tables"

    # the backbone adds one to the position of the state in every step
    found = [state["rf_state"].pos, *_tables(history).values(), *store.ropes.values()]
    for keys, values in store.buffers.values():
        found += [keys, values]

    return found


def tensors(state: Dict[str, Any]) -> List["torch.Tensor"]:
    """
    :param state: a decoder state with ``fixed`` that was stepped before
    :return: the torch tensors of :func:`state_tensors` in the same order
    """
    return [_raw(tensor) for tensor in state_tensors(state)]


def snapshot(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Copies the position table of a state so that :func:`assign` can write it back into the state.

    :param state: a decoder state with ``fixed``
    :return: the state with the copied position table
    """
    history = state["history"]
    assert history.fixed, "only a fixed cache keeps the storage of its tables"
    copy = history._new()
    copy.__dict__.update({name: rf.copy(table) for name, table in _tables(history).items()})
    return {**state, "history": copy}


def assign(target: Dict[str, Any], source: Dict[str, Any], *, rows: Union[None, Tensor, "torch.Tensor"] = None) -> None:
    """
    Updates the position table of a decoder state in place with the values of another state. Both states have ``fixed``
    and share one KV cache.

    :param target: the decoder state of the search
    :param source: the state after a step or a snapshot to start again from
    :param rows: the slot of every hypothesis of the source [source hyps]. A torch tensor is taken as well. With None
        the source has a hypothesis for every slot.
    """
    old, new = target["history"], source["history"]
    assert old.fixed and new.store is old.store, "only states of one fixed cache are written into each other"
    if rows is not None:
        rows = _over(rows, new.hyps_dim, device=old.store.device, dtype="int64")
        rows = rf.set_sparse_dim(rows, old.hyps_dim)
    values = _tables(new)
    for name, table in _tables(old).items():
        # the index of the next entry is one number for all slots
        if rows is None or name == "taken":
            graph_step.assign(table, values[name])
        else:
            graph_step.assign(table, values[name], indices=rows)


def step(
    rf_backbone,
    source: Tensor,
    state: Dict[str, Any],
    *,
    active: Union[None, Tensor, "torch.Tensor"] = None,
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
    :param active: the hypotheses that advance [batch]. A torch tensor is taken as well. The others keep their history
        and their outputs must not be used. With None all hypotheses advance.
    :param keep: whether the step adds an entry to the KV cache. With ``keep=False`` no further step may start from the
        new state.
    :param collected_outputs: filled with the output of every layer when given
    :param encoder: the input of every layer besides the output of the layer before
    :param call: runs the backbone over the step. The default is the call of the backbone itself.
    :return: the backbone output [batch, out dim] and the new decoder state
    """
    history = state["history"]
    if active is not None:
        active = _over(active, history.hyps_dim, device=history.store.device, dtype="bool")
    history = history.stepped(active, keep=keep)
    pos = state["rf_state"].pos
    if rf_backbone.pos_enc is not None and (history.fixed or not history.aligned):
        # the absolute encoding of the current position of every hypothesis
        pos = history.positions
    out, new_rf_state = (rf_backbone if call is None else call)(
        source,
        spatial_dim=single_step_dim,
        encoder=encoder,
        state=_state(rf_backbone, state["batch_dim"], history, pos)["rf_state"],
        collected_outputs=collected_outputs,
    )
    return out, {"batch_dim": state["batch_dim"], "rf_state": new_rf_state, "history": history}


def reordered(rf_backbone, state: Dict[str, Any], backrefs: Union[Tensor, "torch.Tensor"]) -> Dict[str, Any]:
    """
    Gives every new hypothesis the history of its parent. No keys or values are copied.

    :param rf_backbone: the rf TransformerDecoder of the state
    :param state: the decoder state
    :param backrefs: the hypothesis of the parent of every new hypothesis [new hyps]. A torch tensor is taken as well.
        There may be fewer new hypotheses than slots (see :meth:`History.reordered`).
    :return: the decoder state of the new hypotheses. It has a batch dim of its own if there are fewer of them.
    """
    batch_dim, history = state["batch_dim"], state["history"]
    if isinstance(backrefs, Tensor):
        (rows_dim,) = backrefs.dims
    else:
        rows_dim = Dim(int(backrefs.shape[0]), name="batch")
    if rows_dim.dimension == batch_dim.dimension:
        rows_dim = batch_dim
    backrefs = _over(backrefs, rows_dim, device=history.store.device, dtype="int64")
    pos = state["rf_state"].pos
    if batch_dim in pos.dims:
        pos = rf.gather(pos, indices=backrefs, axis=batch_dim)
    return _state(rf_backbone, rows_dim, history.reordered(backrefs), pos)


def from_prefix(
    rf_backbone,
    rf_state: rf.State,
    *,
    batch_dim: Dim,
    prefix_dim: Dim,
    prefix_lens: Union[Tensor, "torch.Tensor"],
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
    :param prefix_lens: the number of positions of every prefix [batch]. A torch tensor is taken as well.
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
    device = rf_state[names[0]].self_att.k_accum.device
    longest = int(prefix_dim.get_dim_value())
    beam_dim = Dim(beam_size, name="beam")
    rows_dim = Dim(_size(batch_dim) * beam_size, name="batch")

    def _repeated(value: Tensor) -> Tensor:
        # the value of an utterance for each of its slots
        repeated, _ = rf.merge_dims(rf.expand_dim(value, beam_dim), dims=(batch_dim, beam_dim), out_dim=rows_dim)
        return repeated

    lens = _repeated(_over(prefix_lens, batch_dim, device=device, dtype="int64"))
    equal = int(_raw(rf.reduce_min(lens, axis=rows_dim))) == longest
    if window is not None and equal:
        ring, columns_kept = True, sink + window + 1
    else:
        ring, columns_kept = False, longest + max(capacity or DEFAULT_CAPACITY, 1)
    store = Store(slots_dim=rows_dim, capacity=columns_kept, device=device)
    store.next_column = longest

    history = History(store, hyps_dim=rows_dim, window=window, sink=sink, ring=ring)
    history.lengths = history.positions = lens
    history.bound = longest
    if not equal:
        history.columns = rf.expand_dim(store.in_order, rows_dim)

    # the positions that the KV cache keeps and the indices of their entries
    # a ring buffer keeps the sink and the latest positions
    kept_dim = Dim(longest if store.ring is None else min(longest, sink + store.ring), name="kept")
    rank = rf.range_over_dim(kept_dim, dtype="int64", device=device)
    kept = columns = rf.where(rank < sink, rank, rank + (longest - _size(kept_dim)))
    if store.ring is not None:
        columns = history.slots(kept)
    columns = rf.set_sparse_dim(columns, store.capacity_dim)

    for name in names:
        att = layers[name].self_att
        accum = rf_state[name].self_att
        k_prefix, v_prefix = accum.k_accum, accum.v_accum
        if att.sinusoid_base is not None:
            positions = rf.range_over_dim(prefix_dim, dtype="int64", device=device)
            rope = store.rope_rows(positions, base=att.sinusoid_base, key_dim=att.key_dim_per_head, length=longest)
            k_prefix = _apply_rope(k_prefix, rope, att.key_dim_per_head)
        k_kept = _repeated(rf.gather(k_prefix, indices=kept, axis=prefix_dim))
        v_kept = _repeated(rf.gather(v_prefix, indices=kept, axis=prefix_dim))
        keys, values = store.layer_buffers(
            name,
            k_kept,
            v_kept,
            num_heads=att.num_heads,
            key_dim=att.key_dim_per_head,
            value_dim=att.value_dim_per_head,
        )
        graph_step.assign(keys, k_kept, indices=columns)
        graph_step.assign(values, v_kept, indices=columns)

    pos = rf_state.pos
    if batch_dim in pos.dims:
        pos = _repeated(pos)
    return _state(rf_backbone, rows_dim, history, pos)

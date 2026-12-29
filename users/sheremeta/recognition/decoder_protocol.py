"""Structural types for the decoders and the models the search loops drive."""

from typing import Any, Hashable, Optional, Protocol, Sequence, Tuple, TypeVar

import torch

from returnn.tensor import Dim, Tensor

StateT = TypeVar("StateT")


class KeptStateDecoder(Protocol):
    """Decoder whose state the search keeps in storage that stays (see :class:`SearchView`)."""

    def kept_state_rf(self, *, hyp_dims: Sequence[Dim], num_steps: Optional[int] = None) -> Any:
        """
        :param hyp_dims: the hypotheses
        :param num_steps: the number of decoder steps to reserve room for. With None the state grows.
        :return: the state before the first step in storage of its own
        """
        ...

    def with_room_rf(self, state: Any, *, num_steps: int = 1) -> Any:
        """
        Makes room for the next steps. All steps that an earlier call made room for must have been taken.

        :param state: a kept state
        :param num_steps: the number of steps
        :return: the same state or its replacement in larger storage
        """
        ...

    def assign_state_rf(self, target: Any, source: Any, *, slots: Optional[Tensor] = None) -> None:
        """
        Writes a state into the storage of a kept state.

        :param target: a kept state
        :param source: a state made from it
        :param slots: [hyps] the target hypothesis of every source hypothesis. With None the source covers all of them.
        """
        ...

    def reorder_state_rf(self, state: Any, parent: Tensor) -> Any:
        """
        :param state: a state
        :param parent: [batch..., hyps] the parent of every new hypothesis with the old hypotheses as sparse dim
        :return: the state of the new hypotheses
        """
        ...

    def state_tensors_rf(self, state: Any) -> Sequence[torch.Tensor]:
        """
        Lists the tensors of a state so that a compiled search step can take them as inputs.

        :param state: a kept state
        :return: all tensors of the state in a fixed order
        """
        ...


class LabelSyncDecoder(Protocol[StateT]):
    """
    Decoder that the label-synchronous search steps on rf tensors. It gets everything it reads besides the labels when
    its state is built. A step gives the logits with the vocabulary as feature dim. A reorder takes the parent of every
    hypothesis.
    """

    def initial_state(self, enc: Tensor, *, enc_spatial_dim: Dim, hyp_dims: Sequence[Dim]) -> StateT:
        ...

    def step(self, label: Tensor, state: StateT) -> Tuple[Tensor, StateT]:
        ...

    def reorder_state(self, state: StateT, parent: Tensor) -> StateT:
        ...


class LabelSyncSearchModel(Protocol):
    """Gives the label-synchronous search the start and end ids and the decoder of a model."""

    @property
    def bos_id(self) -> int:
        ...

    @property
    def eos_id(self) -> int:
        ...

    @property
    def decoder(self) -> LabelSyncDecoder[Any]:
        ...


class SearchView(Protocol[StateT]):
    """
    A model over the encoder output of one batch as the chunk-synchronous search uses it.

    A hypothesis goes on by a label or by the close symbol. The close symbol moves it to the next chunk. The chunks of a
    model that works frame by frame are its frames. The search keeps the hypotheses of a sequence in slots. A state of
    the view holds what the model needs to know about each of its hypotheses.

    The search keeps one state over all slots. The storage of this state stays in place so that the parts of the search
    loop can be recorded into graphs. The search selects the hypotheses that the model works on into a state of their
    own (see :meth:`select`). A method that changes a state returns a new one and leaves the given one as it was. The
    search then writes the new state into some slots of the kept one (see :meth:`assign`). Only one of the states made
    from the kept one may get a symbol before it is written back.
    """

    @property
    def batch_dims(self) -> Sequence[Dim]:
        """
        :return: the sequences
        """
        ...

    @property
    def vocab_dim(self) -> Dim:
        """
        :return: all symbols the model scores including the close symbol
        """
        ...

    @property
    def close_id(self) -> int:
        """
        :return: the close symbol. In a transducer it is the blank.
        """
        ...

    @property
    def extends(self) -> Tensor:
        """
        :return: [vocab] whether a symbol is a label. The close symbol is the only other symbol that the search takes
            unless the model is strictly monotonic.
        """
        ...

    @property
    def num_chunks(self) -> Tensor:
        """
        :return: [batch...] the chunks of every sequence
        """
        ...

    @property
    def num_frames(self) -> int:
        """
        :return: the encoder frames that the sequences are padded to
        """
        ...

    @property
    def strictly_monotonic(self) -> bool:
        """
        :return: whether the model takes one symbol in every chunk
        """
        ...

    @property
    def program(self) -> Hashable:
        """
        Tells which views can share the compiled parts of a search.

        :return: a key that is equal only for views whose methods run the same operations with the same constants. The
            key does not contain the sizes of the tensors.
        """
        ...

    def tensors(self, state: StateT) -> Sequence[torch.Tensor]:
        """
        Lists the tensors that the methods read or write so that a compiled search step can take them as inputs.

        :param state: the state the search keeps
        :return: the parameters, the tensors of the state and all other tensors that the methods do not make themselves.
            Their order is fixed.
        """
        ...

    def start(self, slots_dim: Dim, *, num_symbols: Optional[int] = None) -> StateT:
        """
        :param slots_dim: the slots
        :param num_symbols: the number of symbols per hypothesis that the state is allocated for. With None it starts
            small and is replaced by a larger one when a hypothesis gets more symbols (see :meth:`with_room`).
        :return: the state before the first chunk in storage of its own. All slots are equal.
        """
        ...

    def assign(self, target: StateT, source: StateT, *, slots: Tensor) -> None:
        """
        Writes a state into some slots of the kept state.

        :param target: the state the search keeps
        :param source: a state made from it
        :param slots: [hyps] the target slot of every source hypothesis with the slots as sparse dim. All sequences take
            the same slots and no slot is taken twice.
        """
        ...

    def with_room(self, state: StateT, *, closes: bool) -> StateT:
        """
        Makes room for the next symbol. The search calls it on the host before every :meth:`advance` and every
        :meth:`close`.

        :param state: the state the search keeps
        :param closes: whether the next symbol is the close symbol
        :return: the same state or its replacement in larger storage
        """
        ...

    def select(self, state: StateT, slots: Tensor) -> StateT:
        """
        :param state: the state the search keeps
        :param slots: [batch..., hyps] or [hyps] the slot that every hypothesis comes from with the slots as sparse dim.
            Several hypotheses may come from one slot. Without batch dims all sequences take the same slots.
        :return: the state of these hypotheses
        """
        ...

    def enter_chunk(self, state: StateT, chunk: Tensor, active: Tensor) -> StateT:
        """
        Moves the sequences on to a chunk. The search calls it once per chunk before the first symbol of the chunk.

        :param state: the state
        :param chunk: [batch...] the chunk of every sequence. A finished sequence has its last chunk or 0 if it has no
            chunk at all.
        :param active: [batch...] the sequences that are not finished. The others keep their state.
        :return: the state in the chunk
        """
        ...

    def log_probs(self, state: StateT, chunk: Tensor) -> Tensor:
        """
        :param state: the state
        :param chunk: [batch...] the chunk of :meth:`enter_chunk`
        :return: [batch..., hyps, vocab] the log probs of the next symbol in float32
        """
        ...

    def advance(self, state: StateT, label: Tensor, active: Tensor, chunk: Tensor) -> StateT:
        """
        :param state: the state
        :param label: [batch..., hyps] the symbol of every active hypothesis and 0 for the others. The symbol is a label
            unless the model is strictly monotonic.
        :param active: [batch..., hyps] the hypotheses that take their symbol. The others keep their state.
        :param chunk: [batch...] the chunk of :meth:`enter_chunk`
        :return: the state after the symbols
        """
        ...

    def close(self, state: StateT, active: Tensor, chunk: Tensor) -> StateT:
        """
        :param state: the state
        :param active: [batch..., hyps] the hypotheses that close their chunk. The others keep their state.
        :param chunk: [batch...] the chunk of :meth:`enter_chunk`
        :return: the state after the close symbol. It is the given state if the model does not read the close symbol.
        """
        ...

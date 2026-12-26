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
        :param num_steps: the symbols the state has room for from the start, None for a state that grows
        :return: the state before the first symbol, in storage of its own
        """
        ...

    def with_room_rf(self, state: Any) -> Any:
        """
        :param state: a kept state
        :return: the state itself where it has room for one more symbol, else one in other storage that takes its place
        """
        ...

    def assign_state_rf(self, target: Any, source: Any, *, slots: Optional[Tensor] = None) -> None:
        """
        :param target: a kept state
        :param source: a state made from it, written into its storage
        :param slots: [hyps] the hypothesis of the target every hypothesis of the source goes into, None for all of them
        """
        ...

    def reorder_state_rf(self, state: Any, parent: Tensor) -> Any:
        """
        :param state: a state
        :param parent: [batch..., hyps] the hypothesis every new one comes from, with the old ones as sparse dim
        :return: the state of the new hypotheses
        """
        ...

    def state_tensors_rf(self, state: Any) -> Sequence[torch.Tensor]:
        """
        :param state: a kept state, for a search that is compiled
        :return: every tensor of the state, always in the same order
        """
        ...


class LabelSyncDecoder(Protocol[StateT]):
    """
    Decoder the label-synchronous search steps on rf tensors, conditioned on everything it reads when its state is
    built. A step gives the logits with the vocabulary as feature dim, a reorder takes the parent of every hypothesis.
    """

    def initial_state(self, enc: Tensor, *, enc_spatial_dim: Dim, hyp_dims: Sequence[Dim]) -> StateT:
        ...

    def step(self, label: Tensor, state: StateT) -> Tuple[Tensor, StateT]:
        ...

    def reorder_state(self, state: StateT, parent: Tensor) -> StateT:
        ...


class LabelSyncSearchModel(Protocol):
    """What the label-synchronous search reads of a model, its start and end ids and its stepping decoder."""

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
    A model over the encoder output of one batch, as the chunk-synchronous search steps it.

    A hypothesis goes on by a label or by the close symbol, which moves it to the next chunk. The chunks of a model that
    works frame by frame are its frames. The search keeps the hypotheses of a sequence in slots, and a state of the view
    holds what the model needs of every hypothesis it is over.

    The search keeps one state over all slots, whose storage stays where it is, so the parts of its loop can be recorded
    into graphs. It selects the hypotheses the model works on into a state of their own (see :meth:`select`). A method
    that changes the state gives another one and leaves the state it got as it was, and the search writes the new one
    into some slots of its own (see :meth:`assign`). Of all states made from the kept one, only one gets a symbol before
    it is written back.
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
        :return: every symbol the model scores, the close symbol among them
        """
        ...

    @property
    def close_id(self) -> int:
        """
        :return: the close symbol, the blank of a transducer
        """
        ...

    @property
    def extends(self) -> Tensor:
        """
        :return: [vocab] the symbols that are labels, the search takes none of the others besides the close symbol
            unless the model is strictly monotonic
        """
        ...

    @property
    def num_chunks(self) -> Tensor:
        """
        :return: [batch...] the chunks of every sequence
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
        :return: what the methods do besides the sizes of the tensors, for a search that is compiled, equal only for
            views that take the same steps with the same numbers of the host
        """
        ...

    def tensors(self, state: StateT) -> Sequence[torch.Tensor]:
        """
        :param state: the state the search keeps, for a search that is compiled
        :return: every tensor the methods read or write and do not make themselves, always in the same order, the
            parameters and the tensors of the state among them
        """
        ...

    def start(self, slots_dim: Dim, *, max_symbols: Optional[int] = None) -> StateT:
        """
        :param slots_dim: the slots
        :param max_symbols: the most symbols a hypothesis gets, which the state has room for from the start, None for a
            state that grows
        :return: the state before the first chunk, equal in all slots, in storage of its own
        """
        ...

    def assign(self, target: StateT, source: StateT, *, slots: Tensor) -> None:
        """
        :param target: the state the search keeps
        :param source: a state made from it, written into its storage
        :param slots: [hyps] the slot every hypothesis of the source goes into, the same for all sequences and each slot
            once, with the slots as sparse dim
        """
        ...

    def with_room(self, state: StateT, *, closes: bool) -> StateT:
        """
        Makes room for the next symbol, on the host before every :meth:`advance` and every :meth:`close`.

        :param state: the state the search keeps
        :param closes: whether the next symbol is the close symbol
        :return: the state itself where it has room or the model does not read the symbol, else one in other storage
            that takes its place
        """
        ...

    def select(self, state: StateT, slots: Tensor) -> StateT:
        """
        :param state: the state the search keeps
        :param slots: [batch..., hyps] the slot every hypothesis comes from, with the slots as sparse dim, where several
            may come from the same one, or [hyps] where all sequences take the same slots
        :return: the state of these hypotheses
        """
        ...

    def enter_chunk(self, state: StateT, chunk: Tensor, active: Tensor) -> StateT:
        """
        Moves the sequences on to a chunk, once for every chunk and before its first symbol.

        :param state: the state
        :param chunk: [batch...] the chunk of every sequence, its last one where the sequence is over, 0 without a chunk
        :param active: [batch...] the sequences that are not over, the others keep their state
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
        :param label: [batch..., hyps] the symbol every active hypothesis takes, a label unless the model is strictly
            monotonic, 0 for the others
        :param active: [batch..., hyps] the hypotheses that take their symbol, the others keep their state
        :param chunk: [batch...] the chunk of :meth:`enter_chunk`
        :return: the state after the symbols
        """
        ...

    def close(self, state: StateT, active: Tensor, chunk: Tensor) -> StateT:
        """
        :param state: the state
        :param active: [batch..., hyps] the hypotheses that close their chunk, the others keep their state
        :param chunk: [batch...] the chunk of :meth:`enter_chunk`
        :return: the state after the close symbol, the same for a model that does not read it
        """
        ...

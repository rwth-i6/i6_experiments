"""Structural types for the decoders and the models the search loops drive."""

from typing import Any, Protocol, Sequence, Tuple, TypeVar

from returnn.tensor import Dim, Tensor

StateT = TypeVar("StateT")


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
    works frame by frame are its frames. The search keeps the hypotheses of a sequence in slots, and the state of the
    view holds what the model needs of the hypothesis in every slot.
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
        """
        ...

    @property
    def num_chunks(self) -> Tensor:
        """
        :return: [batch...] the chunks of every sequence
        """
        ...

    def start(self, slots_dim: Dim) -> StateT:
        """
        :param slots_dim: the slots
        :return: the state before the first chunk, equal in all slots
        """
        ...

    def select(self, state: StateT, slots: Tensor) -> StateT:
        """
        :param state: a state
        :param slots: [batch..., new slots] the slot whose hypothesis every new slot takes, with the slots of the state
            as sparse dim, several new slots may take the same one
        :return: the state over the new slots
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
        :return: [batch..., slots, vocab] the log probs of the next symbol in float32
        """
        ...

    def advance(self, state: StateT, label: Tensor, active: Tensor) -> StateT:
        """
        :param state: the state
        :param label: [batch..., slots] the label that extends every active hypothesis, 0 for the others
        :param active: [batch..., slots] the hypotheses that are extended, the others keep their state
        :return: the state after the labels
        """
        ...

    def close(self, state: StateT, active: Tensor) -> StateT:
        """
        :param state: the state
        :param active: [batch..., slots] the hypotheses that close their chunk, the others keep their state
        :return: the state after the close symbol, the same for a model that does not read it
        """
        ...

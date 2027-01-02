"""Structural types for the decoders and the models the search loops drive."""

from typing import Any, Hashable, Optional, Protocol, Sequence, Tuple, TypeVar

import torch

from returnn.tensor import Dim, Tensor

StateT = TypeVar("StateT")


class KeptStateDecoder(Protocol):
    """A decoder whose state the search updates in place (see :class:`SearchView`)."""

    def kept_state_rf(self, *, hyp_dims: Sequence[Dim], num_steps: Optional[int] = None) -> Any:
        """
        :param hyp_dims: the batch dims and the slots
        :param num_steps: the capacity of the state in decoder steps. With None it starts small and grows (see
            :meth:`with_room_rf`).
        :return: the state before the first step with tensors that the search can update in place
        """
        ...

    def with_room_rf(self, state: Any, *, num_steps: int = 1) -> Any:
        """
        Raises the capacity if the next decoder steps do not fit. The steps of an earlier call must all have been run.

        :param state: the decoder state of the search
        :param num_steps: the number of decoder steps
        :return: the same state or its replacement with a larger capacity
        """
        ...

    def assign_state_rf(self, target: Any, source: Any, *, slots: Optional[Tensor] = None) -> None:
        """
        Updates the decoder state of the search in place with the values of another state.

        :param target: the decoder state of the search
        :param source: a state made from it
        :param slots: [hyps] the slot of every hypothesis of the source. With None the source has a hypothesis for every
            slot.
        """
        ...

    def reorder_state_rf(self, state: Any, parent: Tensor) -> Any:
        """
        :param state: a decoder state
        :param parent: [batch..., hyps] the parent of every new hypothesis with the old hypotheses as sparse dim
        :return: the decoder state of the new hypotheses
        """
        ...

    def state_tensors_rf(self, state: Any) -> Sequence[torch.Tensor]:
        """
        Lists the tensors of a state so that a compiled loop function can take them as inputs.

        :param state: the decoder state of the search
        :return: all tensors of the state in a fixed order
        """
        ...


class LabelSyncDecoder(Protocol[StateT]):
    """
    Decoder that the label-synchronous search steps on rf tensors. It gets everything it reads besides the output labels
    when its state is built. A step gives the logits with the vocabulary as feature dim. A reorder takes the parent of
    every hypothesis.
    """

    def initial_state(self, enc: Tensor, *, enc_spatial_dim: Dim, hyp_dims: Sequence[Dim]) -> StateT:
        ...

    def step(self, label: Tensor, state: StateT) -> Tuple[Tensor, StateT]:
        ...

    def reorder_state(self, state: StateT, parent: Tensor) -> StateT:
        ...


class LabelSyncSearchModel(Protocol):
    """Gives the label-synchronous search the BOS label, the EOS label and the decoder of a model."""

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
    The label scorer of a search. The search uses a model on the encoder frames of one batch through this object.

    The blank or the EOC label closes the chunk of a hypothesis. Any other alignment label extends the hypothesis in its
    chunk. In a model with the strictly monotonic topology every alignment label closes the chunk. The chunks of a
    frame-based model are single frames.

    The search has one decoder state for the hypotheses in all slots. It updates this state in place because a recorded
    loop function always uses the memory addresses of its recording. The hypotheses that the model processes get a state
    of their own (see :meth:`select`). A method that changes a state returns a new one and leaves the given one as it
    was. The search then writes the new state into some of the slots (see :meth:`assign`). Only one of the states made
    from the decoder state of the search may get an alignment label before it is written back.
    """

    @property
    def batch_dims(self) -> Sequence[Dim]:
        """
        :return: the dims of the utterances
        """
        ...

    @property
    def vocab_dim(self) -> Dim:
        """
        :return: all alignment labels that the model scores
        """
        ...

    @property
    def close_id(self) -> int:
        """
        :return: the blank or the EOC label. With the monotonic topology it is the only alignment label that closes a
            chunk.
        """
        ...

    @property
    def extends(self) -> Tensor:
        """
        :return: [vocab] whether an alignment label is an output label. The other alignment labels are :attr:`close_id`
            and labels such as a word token. They do not change the output label sequence of a hypothesis.
        """
        ...

    @property
    def num_chunks(self) -> Tensor:
        """
        :return: [batch...] the number of chunks of every utterance
        """
        ...

    @property
    def num_frames(self) -> int:
        """
        :return: the number of encoder frames that the utterances are padded to
        """
        ...

    @property
    def chunk_size(self) -> int:
        """
        :return: the number of encoder frames per chunk. The last chunk of an utterance can have fewer.
        """
        ...

    @property
    def strictly_monotonic(self) -> bool:
        """
        :return: whether the model has the strictly monotonic topology
        """
        ...

    @property
    def reads_every_symbol(self) -> bool:
        """
        :return: whether the decoder reads every alignment label. Otherwise it reads only the output labels.
        """
        ...

    @property
    def program(self) -> Hashable:
        """
        Tells which label scorers can share the compiled loop functions of a search.

        :return: a key that is equal only for label scorers whose methods run the same operations with the same
            constants. The key does not contain the sizes of the tensors.
        """
        ...

    def tensors(self, state: StateT) -> Sequence[torch.Tensor]:
        """
        Lists the tensors that the methods read or write so that a compiled loop function can take them as inputs.

        :param state: the decoder state of the search
        :return: the parameters, the tensors of the state and all other tensors that the methods do not make themselves.
            Their order is fixed.
        """
        ...

    def start(self, slots_dim: Dim, *, num_symbols: Optional[int] = None) -> StateT:
        """
        :param slots_dim: the slots of an utterance
        :param num_symbols: the number of alignment labels per hypothesis that the state has capacity for. With the
            monotonic topology the blank or the EOC label does not count. With None the capacity starts small and grows
            with the hypotheses (see :meth:`with_room`).
        :return: the decoder state before the first chunk with tensors that the search can update in place. It is the
            same in all slots.
        """
        ...

    def assign(self, target: StateT, source: StateT, *, slots: Tensor) -> None:
        """
        Updates some slots of the decoder state of the search in place.

        :param target: the decoder state of the search
        :param source: a state made from it
        :param slots: [hyps] the slot of every hypothesis of the source with the slots as sparse dim. The slots are the
            same for all utterances and no slot comes twice.
        """
        ...

    def with_room(self, state: StateT, *, closes: bool) -> StateT:
        """
        Raises the capacity if the next alignment label does not fit. The search calls it before every :meth:`advance`,
        :meth:`close` and :meth:`advance_or_close` and outside of its loop functions.

        :param state: the decoder state of the search
        :param closes: whether :meth:`close` comes next. Before :meth:`advance_or_close` it is
            :attr:`reads_every_symbol`.
        :return: the same state or its replacement with a larger capacity
        """
        ...

    def select(self, state: StateT, slots: Tensor) -> StateT:
        """
        :param state: the decoder state of the search
        :param slots: [batch..., hyps] or [hyps] the slot that every hypothesis comes from with the slots as sparse dim.
            Several hypotheses may come from one slot. Without batch dims the slots are the same for all utterances.
        :return: the decoder state of these hypotheses
        """
        ...

    def enter_chunk(self, state: StateT, chunk: Tensor, active: Tensor) -> StateT:
        """
        Prepares the decoder state for a chunk. The chunk-synchronous search calls it once per chunk before the first
        alignment label of the chunk.

        :param state: the decoder state
        :param chunk: [batch...] the chunk of every utterance. An utterance is finished after its last chunk. It then
            keeps this chunk or has 0 if it has no chunk at all.
        :param active: [batch...] the utterances that are not finished. The others keep their state.
        :return: the decoder state in the chunk
        """
        ...

    def log_probs(self, state: StateT, chunk: Tensor) -> Tensor:
        """
        :param state: the decoder state
        :param chunk: [batch...] the chunk of :meth:`enter_chunk` or [batch..., hyps] the chunk of every hypothesis. A
            finished hypothesis keeps its last chunk.
        :return: [batch..., hyps, vocab] the log probabilities of the next alignment label in float32
        """
        ...

    def log_probs_in_chunks(self, state: StateT, chunks: Tensor) -> Tensor:
        """
        Scores the hypotheses in several chunks at once. Only the label-synchronous search calls it.

        :param state: the decoder state
        :param chunks: [chunks] the int32 indices of the chunks. They are the same for all utterances.
        :return: [batch..., hyps, chunks, vocab] the log probabilities of the next alignment label in float32. After the
            last chunk of an utterance they are 0 for :attr:`close_id` and -inf for the other labels.
        """
        ...

    def advance(self, state: StateT, label: Tensor, active: Tensor, chunk: Tensor) -> StateT:
        """
        :param state: the decoder state
        :param label: [batch..., hyps] the new alignment label of every active hypothesis and 0 for the others. With the
            monotonic topology it is never the blank or the EOC label (see :meth:`close`).
        :param active: [batch..., hyps] the hypotheses that get an alignment label. The others keep their state.
        :param chunk: [batch...] the chunk of :meth:`enter_chunk`. In the label-synchronous search it is the last one of
            every utterance because a hypothesis has alignments in different chunks.
        :return: the decoder state after the new alignment labels
        """
        ...

    def close(self, state: StateT, active: Tensor, chunk: Tensor) -> StateT:
        """
        :param state: the decoder state
        :param active: [batch..., hyps] the hypotheses that close their chunk. The others keep their state.
        :param chunk: [batch...] the chunk of :meth:`enter_chunk`
        :return: the decoder state after the blank or the EOC label. It is the given state if the decoder does not read
            this label.
        """
        ...

    def advance_or_close(self, state: StateT, label: Tensor, active: Tensor, chunk: Tensor) -> StateT:
        """
        Takes the place of :meth:`advance` and :meth:`close` in a search whose hypotheses are in different chunks.

        :param state: the decoder state
        :param label: [batch..., hyps] the new alignment label of every active hypothesis. The blank or the EOC label
            closes the chunk of the hypothesis.
        :param active: [batch..., hyps] the hypotheses that get an alignment label. The others keep their state.
        :param chunk: [batch..., hyps] the chunk of every hypothesis before its new alignment label. A finished
            hypothesis keeps its last chunk.
        :return: the decoder state after the new alignment labels
        """
        ...

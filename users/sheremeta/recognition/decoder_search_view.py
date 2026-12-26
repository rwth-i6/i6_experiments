import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Hashable, List, Optional, Sequence, Tuple

import torch

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.nn_rf.graph_step import assign
from i6_experiments.users.sheremeta.recognition.decoder_protocol import KeptStateDecoder


@dataclass(frozen=True)
class DecoderViewState:
    """
    The decoder after the symbols of every hypothesis.

    :param decoder: the state of the decoder
    :param output: [batch..., hyps, ...] what the decoder gave for the last symbol it read
    """

    decoder: Any
    output: Tensor


class DecoderSearchView(ABC):
    """
    A model as the chunk-synchronous search steps it (``SearchView`` in ``decoder_protocol``), whose decoder reads a
    symbol when a hypothesis takes it. A subclass gives the step of the decoder and the scores of its output.

    The decoder reads a symbol together with what it reads of the chunk the hypothesis goes on in. A label stays in its
    chunk, and the close symbol leads into the next one. So does every symbol of a strictly monotonic model. After the
    last chunk of a sequence the decoder reads that chunk again, and what it then gives is never scored. Before the
    first chunk the decoder reads the start symbol in chunk 0.
    """

    def __init__(
        self,
        decoder: KeptStateDecoder,
        *,
        batch_dims: Sequence[Dim],
        vocab_dim: Dim,
        close_id: int,
        extends: Tensor,
        num_chunks: Tensor,
        start_id: int,
        modules: Sequence[torch.nn.Module],
        strictly_monotonic: bool = False,
        reads_every_symbol: bool = False,
    ):
        """
        :param decoder: the decoder
        :param batch_dims: the sequences
        :param vocab_dim: every symbol the model scores, the close symbol among them
        :param close_id: the close symbol
        :param extends: [vocab] the symbols that are labels
        :param num_chunks: [batch...] the chunks of every sequence
        :param start_id: the symbol the decoder reads first, in the vocab
        :param modules: what a step and its scores run, their options the same in every search
        :param strictly_monotonic: whether the model takes one symbol in every chunk
        :param reads_every_symbol: whether the decoder reads every symbol, else the labels only
        """
        self._decoder = decoder
        self._start_id = start_id
        self.batch_dims = list(batch_dims)
        self.vocab_dim = vocab_dim
        self.close_id = close_id
        self.extends = extends
        self.num_chunks = num_chunks
        self.strictly_monotonic = strictly_monotonic
        self.reads_every_symbol = reads_every_symbol
        self._modules = list(modules)
        self._last_chunk = rf.clip_by_value(num_chunks - 1, clip_value_min=0)

    @abstractmethod
    def _step(self, decoder_state: Any, symbol: Tensor, chunk: Tensor, active: Optional[Tensor]) -> Tuple[Tensor, Any]:
        """
        The decoder reads a symbol in a chunk.

        :param decoder_state: the state of the decoder
        :param symbol: [batch..., hyps] the symbol of every hypothesis, int32 with the vocab as sparse dim
        :param chunk: [batch...] the chunk of every sequence
        :param active: [batch..., hyps] the hypotheses that read their symbol, the others keep their state, None for all
        :return: what the decoder gives and its state after the symbol
        """

    @abstractmethod
    def _scores(self, output: Tensor, chunk: Tensor) -> Tensor:
        """
        :param output: [batch..., hyps, ...] what the decoder gave
        :param chunk: [batch...] the chunk of every sequence
        :return: [batch..., hyps, vocab] the log probs of the next symbol in float32
        """

    def _read_tensors(self) -> List[Tensor]:
        """
        :return: what the step and the scores of a subclass read besides the state, the symbols and the parameters, the
            encoder output and its lengths on the device
        """
        return []

    @property
    def program(self) -> Hashable:
        """
        :return: the classes, the symbols and the modules, which the program does not keep alive
        """
        modules = tuple(weakref.ref(module) for module in self._modules)
        symbols = self.vocab_dim.dimension, self.close_id, self._start_id

        return type(self), type(self._decoder), modules, symbols, self.strictly_monotonic, self.reads_every_symbol

    def tensors(self, state: DecoderViewState) -> List[torch.Tensor]:
        """
        :param state: the state the search keeps
        :return: every tensor the methods read or write and do not make themselves
        """
        found: List[torch.Tensor] = []
        for tensor in (state.output, self.extends, self.num_chunks, self._last_chunk, *self._read_tensors()):
            assert isinstance(tensor.raw_tensor, torch.Tensor)
            found.append(tensor.raw_tensor)

        found += self._decoder.state_tensors_rf(state.decoder)
        for module in self._modules:
            found += [*module.parameters(), *module.buffers()]

        return found

    def start(self, slots_dim: Dim, *, max_symbols: Optional[int] = None) -> DecoderViewState:
        """
        :param slots_dim: the slots
        :param max_symbols: the most symbols a hypothesis gets, None for a state that grows
        :return: the state after the start symbol
        """
        hyp_dims = [*self.batch_dims, slots_dim]
        device = self.num_chunks.device
        start = rf.full(
            dims=hyp_dims, fill_value=self._start_id, dtype="int32", device=device, sparse_dim=self.vocab_dim
        )
        first = rf.zeros(self.batch_dims, dtype=self.num_chunks.dtype, device=device)
        # the decoder reads the start symbol besides those of the search
        num_steps = None if max_symbols is None else max_symbols + 1
        kept = self._decoder.with_room_rf(self._decoder.kept_state_rf(hyp_dims=hyp_dims, num_steps=num_steps))
        output, state = self._step(kept, start, first, None)
        self._decoder.assign_state_rf(kept, state)

        return DecoderViewState(decoder=kept, output=output)

    def assign(self, target: DecoderViewState, source: DecoderViewState, *, slots: Tensor) -> None:
        """
        :param target: the state the search keeps
        :param source: a state made from it, written into its storage
        :param slots: [hyps] the slot every hypothesis of the source goes into
        """
        self._decoder.assign_state_rf(target.decoder, source.decoder, slots=slots)
        assign(target.output, source.output, indices=slots)

    def with_room(self, state: DecoderViewState, *, closes: bool) -> DecoderViewState:
        """
        :param state: the state the search keeps
        :param closes: whether the next symbol is the close symbol
        :return: the state itself, or one whose decoder has larger storage
        """
        if closes and not self.reads_every_symbol:
            return state

        decoder = self._decoder.with_room_rf(state.decoder)

        return state if decoder is state.decoder else replace(state, decoder=decoder)

    def select(self, state: DecoderViewState, slots: Tensor) -> DecoderViewState:
        """
        :param state: the state the search keeps
        :param slots: [batch..., hyps] the slot every hypothesis comes from, or [hyps] where all sequences take the same
        :return: the state of these hypotheses
        """
        assert slots.sparse_dim is not None

        return DecoderViewState(
            decoder=self._decoder.reorder_state_rf(state.decoder, slots),
            output=rf.gather(state.output, indices=slots, axis=slots.sparse_dim),
        )

    def enter_chunk(self, state: DecoderViewState, chunk: Tensor, active: Tensor) -> DecoderViewState:
        """
        :param state: a state
        :param chunk: [batch...] the chunk of every sequence
        :param active: [batch...] the sequences that are not over
        :return: the same state
        """
        return state

    def log_probs(self, state: DecoderViewState, chunk: Tensor) -> Tensor:
        """
        :param state: a state
        :param chunk: [batch...] the chunk of every sequence
        :return: [batch..., hyps, vocab] the log probs of the next symbol
        """
        return self._scores(state.output, chunk)

    def advance(self, state: DecoderViewState, label: Tensor, active: Tensor, chunk: Tensor) -> DecoderViewState:
        """
        :param state: a state
        :param label: [batch..., hyps] the symbol of every active hypothesis, a label unless the model is strictly
            monotonic
        :param active: [batch..., hyps] the hypotheses that take their symbol
        :param chunk: [batch...] the chunk of every sequence
        :return: the state after the symbols the decoder reads, the one before for the other hypotheses
        """
        if self.strictly_monotonic:
            # a decoder of the labels reads only the labels and gets 0 in place of the other symbols
            if not self.reads_every_symbol:
                active = rf.logical_and(active, rf.gather(self.extends, indices=label, axis=self.vocab_dim))
                label = rf.where(active, label, 0)

            chunk = self._next_chunk(chunk)

        return self._stepped(state, label, chunk, active)

    def close(self, state: DecoderViewState, active: Tensor, chunk: Tensor) -> DecoderViewState:
        """
        :param state: a state
        :param active: [batch..., hyps] the hypotheses that close their chunk
        :param chunk: [batch...] the chunk of every sequence
        :return: the state after the close symbol, the same where the decoder reads the labels only
        """
        if not self.reads_every_symbol:
            return state

        close = rf.full(
            dims=active.dims, fill_value=self.close_id, dtype="int32", device=active.device, sparse_dim=self.vocab_dim
        )

        return self._stepped(state, close, self._next_chunk(chunk), active)

    def _next_chunk(self, chunk: Tensor) -> Tensor:
        """
        :param chunk: [batch...] the chunk of every sequence
        :return: the chunk after it, the last one where it is the last
        """
        return rf.clip_by_value(chunk + 1, clip_value_max=self._last_chunk)

    def _stepped(self, state: DecoderViewState, symbol: Tensor, chunk: Tensor, active: Tensor) -> DecoderViewState:
        """
        :param state: a state
        :param symbol: [batch..., hyps] the symbol of every hypothesis
        :param chunk: [batch...] the chunk the decoder reads it in
        :param active: [batch..., hyps] the hypotheses that read their symbol
        :return: the state after the symbols, the one before for the other hypotheses
        """
        output, decoder = self._step(state.decoder, symbol, chunk, active)

        return DecoderViewState(decoder=decoder, output=rf.where(active, output, state.output))

from typing import Any, Iterator, Optional, Union, overload

import numpy as np

from returnn.tensor import TensorDict


class FrameTargetPostprocessorBase:
    """Maps the utterances of RETURNN's PostprocessingDataset one by one, a subclass implements the mapping."""

    # False in a subclass that drops utterances
    preserves_num_seqs = True

    @overload
    def __call__(self, seq_or_seq_iter: TensorDict, *args: Any, **kwargs: Any) -> TensorDict: ...

    @overload
    def __call__(self, seq_or_seq_iter: Iterator[TensorDict], *args: Any, **kwargs: Any) -> Iterator[TensorDict]: ...

    def __call__(
        self, seq_or_seq_iter: Union[TensorDict, Iterator[TensorDict]], *args: Any, **kwargs: Any
    ) -> Union[TensorDict, Iterator[TensorDict]]:
        """
        :param seq_or_seq_iter: one utterance as map_seq passes it, or the utterances as map_seq_stream passes them
        :param args: the further arguments of RETURNN, not read
        :param kwargs: the further arguments of RETURNN, of which the random state of the dataset ``rng`` is read
        :return: the mapped utterance, or the mapped utterances without the dropped ones
        """
        rng = kwargs.get("rng")
        if isinstance(seq_or_seq_iter, TensorDict):
            seq = self._process_single(seq_or_seq_iter, rng=rng)
            assert seq is not None, (
                f"{seq_or_seq_iter.data['seq_tag'].raw_tensor} is dropped, which a map of single utterances cannot do"
            )

            return seq
        elif isinstance(seq_or_seq_iter, Iterator):
            return self._stream(seq_or_seq_iter, rng=rng)

        raise ValueError(f"Expected TensorDict or Iterator[TensorDict], got {type(seq_or_seq_iter).__name__}")

    def _stream(
        self, seq_iter: Iterator[TensorDict], rng: Optional[np.random.RandomState] = None
    ) -> Iterator[TensorDict]:
        """
        :param seq_iter: the utterances of the dataset
        :param rng: random state of the dataset
        :return: the mapped utterances, an utterance mapped to None is left out
        """
        for seq in seq_iter:
            mapped = self._process_single(seq, rng=rng)
            if mapped is not None:
                yield mapped

    def _process_single(self, seq: TensorDict, rng: Optional[np.random.RandomState] = None) -> Optional[TensorDict]:
        """
        :param seq: one utterance
        :param rng: random state of the dataset
        :return: the mapped utterance, None to drop it
        """
        raise NotImplementedError

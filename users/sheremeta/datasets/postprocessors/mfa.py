from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from returnn.tensor import Dim, Tensor, TensorDict

from i6_experiments.users.sheremeta.datasets.alignment_store import MmapAlignmentStore, _path, load_alignment_store
from i6_experiments.users.sheremeta.datasets.fixed_alignment import ALIGNMENT_KEY, SPM_WORD_PREFIX, TRANSCRIPT_KEY
from i6_experiments.users.sheremeta.datasets.postprocessors.transcript import TranscriptPostprocessorV1

# only the annotations need sisyphus
if TYPE_CHECKING:
    from sisyphus import tk

# the words and the sample rate of the times of every word-time HDF, read once per process
_WORD_TABLES: Dict[str, Tuple[List[str], int]] = {}


def _word_table(path: str) -> Tuple[List[str], int]:
    """
    :param path: a word-time HDF
    :return: the words the times point into and the sample rate of the times
    """
    if path not in _WORD_TABLES:
        import h5py

        with h5py.File(path, "r") as f:
            labels, sample_rate = f["labels"], f.attrs["sample_rate"]
            assert isinstance(labels, h5py.Dataset) and isinstance(sample_rate, np.integer), path
            words = [w.decode("utf-8") if isinstance(w, bytes) else str(w) for w in labels[...].tolist()]
            _WORD_TABLES[path] = (words, int(sample_rate))
    return _WORD_TABLES[path]


def _sparse_output(key: str, ids: Union[np.ndarray, Sequence[int]], vocab_size: int) -> Tensor:
    """
    :param key: the key of the output
    :param ids: one id per position
    :param vocab_size: size of the vocabulary of the ids
    :return: the output of one utterance
    """
    return Tensor(
        key,
        dims=[Dim(None, name=f"{key}-T")],
        sparse_dim=Dim(vocab_size, name=f"{key}-Vocab"),
        dtype="int32",
        raw_tensor=np.asarray(ids, dtype=np.int32),
    )


class _AlignedWords(NamedTuple):
    """The words of an utterance with the times MFA gives them."""

    # the labels of the transcript
    labels: List[int]
    # the labels of every word
    pieces: List[List[int]]
    # the start of every word in seconds
    starts: List[float]
    # the end of every word in seconds
    ends: List[float]


class MfaWordTimesPostprocessorBase(TranscriptPostprocessorV1):
    """
    The transcript type plus the MFA times of the words of every utterance, which a subclass turns into its outputs.
    An utterance MFA did not align is dropped, word times of other words than the transcript fail.
    """

    preserves_num_seqs = False

    def __init__(self, *, word_times: Union["tk.Path", Sequence["tk.Path"]], **kwargs: Any):
        """
        :param word_times: the HDF with the start and the end of every transcript word or the list of its shards
            (sisyphus paths, see :func:`i6_experiments.users.sheremeta.alignment.mfa.core.transcript_word_times_hdf`)
        :param kwargs: the options of :class:`TranscriptPostprocessorV1`
        """
        super().__init__(**kwargs)

        vocab_class = self.vocab_options["class"]
        assert vocab_class == "SentencePieces", f"no words of the labels of a {vocab_class}"

        self.word_times = word_times
        # the path and the store of every word-time HDF
        self._stores: Optional[List[Tuple[str, MmapAlignmentStore]]] = None

    def __getstate__(self) -> Dict[str, Any]:
        """
        :return: the state without the stores, every process opens its own
        """
        return {**self.__dict__, "_stores": None}

    def _times(self, tag: str) -> Optional[Tuple[List[str], List[float], List[float]]]:
        """
        :param tag: the seq tag of the utterance
        :return: the words of the utterance and the start and the end of every word in seconds
        """
        if self._stores is None:
            hdfs = self.word_times if isinstance(self.word_times, (list, tuple)) else [self.word_times]
            self._stores = [(_path(hdf), load_alignment_store(hdf, dtype=np.uint32)) for hdf in hdfs]

        # every word-time HDF has its own words and its own sample rate
        for path, store in self._stores:
            record = store.get(tag)
            if record is None:
                continue

            names, rate = _word_table(path)
            values = np.asarray(record, dtype=np.int64).reshape(-1, 3).tolist()
            words = [names[index] for _start, _end, index in values]
            starts = [float(np.float32(start / rate)) for start, _end, _index in values]
            ends = [float(np.float32(end / rate)) for _start, end, _index in values]

            return words, starts, ends

        return None

    def _aligned_words(self, seq: TensorDict) -> Optional[_AlignedWords]:
        """
        :param seq: the utterance as the reader gives it
        :return: the labels of the utterance, cut into its words, and the times of the words
        """
        tag = str(seq.data["seq_tag"].raw_tensor)
        times = self._times(tag)
        if times is None:
            return None

        words, starts, ends = times
        transcript = str(seq.data[TRANSCRIPT_KEY].raw_tensor)
        if words != transcript.split():
            raise ValueError(f"the word times of {tag} hold {words}, its transcript is {transcript!r}")

        # SentencePieces encode the transcript once, cut at the labels that start a word
        vocab = self._sentence_pieces()
        labels = vocab.get_seq(transcript)
        pieces: List[List[int]] = []
        for piece in labels:
            if not pieces or vocab.sp.IdToPiece(piece).startswith(SPM_WORD_PREFIX):
                pieces.append([])
            pieces[-1].append(piece)
        assert len(pieces) == len(words), f"the labels of {tag} start {len(pieces)} words, the transcript {len(words)}"

        return _AlignedWords(labels=labels, pieces=pieces, starts=starts, ends=ends)

    def _frame_position(self, seconds: float, factor: float) -> float:
        """
        :param seconds: a time in the audio as MFA aligned it
        :param factor: the speed factor the audio is resampled by, the times scale with it
        :return: the time in frames of the resampled audio, not rounded
        """
        return seconds * factor * (1000 / self.frame_length_ms)


class MfaAlignmentPostprocessorV1(MfaWordTimesPostprocessorBase):
    """
    The transcript type plus the fixed alignment the MFA word times give, in the word-packed layout. The labels of every
    word go on consecutive frames from its onset frame, behind the delay and after the word token when there is one, a
    word whose onset frame is taken on the next free one. An utterance MFA did not align is dropped, word times of other
    words than the transcript fail.
    """

    def __init__(
        self,
        *,
        alignment_dim: int,
        blank_id: int,
        word_token_id: Optional[int],
        **kwargs: Any,
    ):
        """
        :param alignment_dim: size of the vocabulary of the fixed alignment
        :param blank_id: id of the blank, on the frames without a label
        :param word_token_id: id of the word token before the labels of every word, None for none
        :param kwargs: the options of :class:`MfaWordTimesPostprocessorBase`
        """
        super().__init__(**kwargs)

        self.alignment_dim = alignment_dim
        self.blank_id = blank_id
        self.word_token_id = word_token_id

    def _targets(
        self, seq: TensorDict, factor: float, num_samples: int, delay_frames: int
    ) -> Optional[Tuple[List[int], Dict[str, Tensor]]]:
        """
        :param seq: the utterance as the reader gives it
        :param factor: the speed factor the audio is resampled by, the word times scale with it
        :param num_samples: samples of the resampled audio, the delay pad left out
        :param delay_frames: the delay of the utterance in frames
        :return: the labels and the fixed alignment of the utterance, None for an utterance MFA did not align
        """
        words = self._aligned_words(seq)
        if words is None:
            return None

        # every word from its onset frame or the next free one, a word past the last frame left out
        num_frames = self._num_alignment_frames(num_samples, delay_frames)
        fixed_alignment = np.full(num_frames, self.blank_id, dtype=np.int32)
        free = 0
        for start, word_pieces in zip(words.starts, words.pieces):
            frame = max(int(self._frame_position(start, factor)) + delay_frames, free)
            if frame >= num_frames:
                continue
            for piece in ([] if self.word_token_id is None else [self.word_token_id]) + word_pieces:
                if frame >= num_frames:
                    break
                fixed_alignment[frame] = piece
                frame += 1
            free = frame

        return words.labels, {ALIGNMENT_KEY: _sparse_output(ALIGNMENT_KEY, fixed_alignment, self.alignment_dim)}

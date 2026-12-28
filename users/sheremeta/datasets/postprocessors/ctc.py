from bisect import bisect_right
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from returnn.tensor import Dim, Tensor, TensorDict

from i6_experiments.users.sheremeta.datasets.alignment_store import MmapAlignmentStore, load_alignment_store
from i6_experiments.users.sheremeta.datasets.fixed_alignment import (
    ALIGNMENT_KEY,
    LABEL_ONSET,
    SEGMENT_FIRST,
    SEGMENT_FRAMES,
    SPM_WORD_PREFIX,
    TRANSCRIPT_KEY,
    WORD_PACKED,
    ctc_alignment_segments,
)
from i6_experiments.users.sheremeta.datasets.postprocessors.transcript import TranscriptPostprocessorV1

# only the annotations need sisyphus
if TYPE_CHECKING:
    from sisyphus import tk


class CtcAlignmentPostprocessorV1(TranscriptPostprocessorV1):
    """
    The transcript type plus the fixed alignment built from the CTC Viterbi alignment. Every label of the transcript
    goes on the chosen frame of the segment of the aligned label that holds its first character, in the word-packed
    layout on the onset frame of its word, behind the delay and moved on to the next free frame. A transcript longer
    than its alignment is dropped, a missing alignment or one that spells another text fails.
    """

    preserves_num_seqs = False

    def __init__(
        self,
        *,
        ctc_alignment_hdfs: Union["tk.Path", Sequence["tk.Path"]],
        layout: str,
        alignment_dim: int,
        blank_id: int,
        word_token_id: Optional[int],
        segment_frame: str = SEGMENT_FIRST,
        **kwargs: Any,
    ):
        """
        :param ctc_alignment_hdfs: the HDF with the CTC alignments or the list of its shards (sisyphus paths)
        :param layout: the layout of the fixed alignment, label-onset or word-packed
        :param alignment_dim: size of the vocabulary of the fixed alignment
        :param blank_id: id of the blank in the fixed alignment, on the frames without a label
        :param word_token_id: id of the word token before the labels of every word, None for none
        :param segment_frame: the frame of its segment a label is on, the first or the last
        :param kwargs: the options of :class:`TranscriptPostprocessorV1`
        """
        super().__init__(**kwargs)
        assert layout in (LABEL_ONSET, WORD_PACKED), layout
        assert word_token_id is None or layout == WORD_PACKED, (
            "the word token marks the words of the word-packed layout"
        )
        assert segment_frame in SEGMENT_FRAMES, segment_frame
        assert self.vocab_options["class"] == "SentencePieces", (
            "an alignment is compared with the labels of its transcript"
        )
        self.ctc_alignment_hdfs = ctc_alignment_hdfs
        self.layout = layout
        self.alignment_dim = alignment_dim
        self.blank_id = blank_id
        self.word_token_id = word_token_id
        self.segment_frame = segment_frame
        self._store: Optional[MmapAlignmentStore] = None

    def __getstate__(self) -> Dict[str, Any]:
        """
        :return: the state without the store, every process opens its own
        """
        return {**self.__dict__, "_store": None}

    def _path(self, tag: str) -> np.ndarray:
        """
        :param tag: the seq tag of the utterance
        :return: the CTC Viterbi alignment of the utterance, blank at the vocabulary size
        """
        if self._store is None:
            self._store = load_alignment_store(self.ctc_alignment_hdfs)
        path = self._store.get(tag)
        assert path is not None, f"no CTC alignment of {tag} in {self.ctc_alignment_hdfs}"
        return np.asarray(path, dtype=np.int64)

    def _sampled(self, reference: List[int]) -> List[int]:
        """
        :param reference: the labels of the transcript without subword sampling
        :return: a sampled segmentation of every word, a word with an unknown label keeps its labels
        """
        vocab = self._sentence_pieces()
        sp = vocab.sp
        words: List[List[int]] = []
        for piece in reference:
            if not words or sp.IdToPiece(piece).startswith(SPM_WORD_PREFIX):
                words.append([])
            words[-1].append(piece)

        pieces: List[int] = []
        for word in words:
            if sp.unk_id() in word:
                pieces += word
                continue
            text = "".join(sp.IdToPiece(piece) for piece in word)
            pieces += vocab.get_seq(text.lstrip(SPM_WORD_PREFIX))
        return pieces

    def _targets(
        self, seq: TensorDict, factor: float, num_samples: int, delay_frames: int
    ) -> Optional[Tuple[List[int], Dict[str, Tensor]]]:
        """
        :param seq: the utterance as the reader gives it
        :param factor: the speed factor the audio is resampled by, the frames of the alignment scale with it
        :param num_samples: samples of the resampled audio, the delay pad left out
        :param delay_frames: the delay of the utterance in frames
        :return: the labels and the fixed alignment of the utterance, None for a transcript longer than its alignment
        """
        tag = str(seq.data["seq_tag"].raw_tensor)
        vocab = self._sentence_pieces()
        sp = vocab.sp
        blank = vocab.num_labels
        assert blank is not None, "the vocabulary has no size"
        reference = sp.Encode(str(seq.data[TRANSCRIPT_KEY].raw_tensor), out_type=int, enable_sampling=False)
        path = self._path(tag)
        frames, aligned = ctc_alignment_segments(path, blank, self.segment_frame)

        # the alignment spells the transcript, or none can when the transcript needs more frames than it has
        text = "".join(sp.IdToPiece(piece) for piece in reference)
        aligned_text = "".join(sp.IdToPiece(int(piece)) for piece in aligned)
        if aligned_text != text:
            repeats = sum(int(left == right) for left, right in zip(reference, reference[1:]))
            if len(reference) + repeats > len(path):
                return None
            raise ValueError(f"the CTC alignment of {tag} spells {aligned_text!r}, its transcript {text!r}")

        labels = self._sampled(reference) if self.vocab_options.get("enable_sampling") else reference
        assert "".join(sp.IdToPiece(piece) for piece in labels) == text, f"the labels of {tag} spell another text"

        # the first character of every aligned label and the first aligned label of every word
        starts: List[int] = []
        word_firsts: List[int] = []
        offset = 0
        for index, piece in enumerate(aligned.tolist()):
            starts.append(offset)
            offset += len(sp.IdToPiece(piece))
            starts_word = index == 0 or sp.IdToPiece(piece).startswith(SPM_WORD_PREFIX)
            word_firsts.append(index if starts_word else word_firsts[-1])

        # every label on the frame of its aligned label, or the onset frame of its word, or the next free one
        num_frames = self._num_alignment_frames(num_samples, delay_frames)
        fixed_alignment = np.full(num_frames, self.blank_id, dtype=np.int32)
        free = 0
        offset = 0
        for index, label in enumerate(labels):
            owner = bisect_right(starts, offset) - 1
            offset += len(sp.IdToPiece(label))
            anchor = word_firsts[owner] if self.layout == WORD_PACKED else owner
            frame = max(int(round(int(frames[anchor]) * factor)) + delay_frames, free)
            starts_word = index == 0 or sp.IdToPiece(label).startswith(SPM_WORD_PREFIX)
            for symbol in ([self.word_token_id] if starts_word and self.word_token_id is not None else []) + [label]:
                if frame >= num_frames:
                    break
                fixed_alignment[frame] = symbol
                frame += 1
                free = frame

        output = Tensor(
            ALIGNMENT_KEY,
            dims=[Dim(None, name=f"{ALIGNMENT_KEY}-T")],
            sparse_dim=Dim(self.alignment_dim, name=f"{ALIGNMENT_KEY}-Vocab"),
            dtype="int32",
            raw_tensor=fixed_alignment,
        )
        return labels, {ALIGNMENT_KEY: output}

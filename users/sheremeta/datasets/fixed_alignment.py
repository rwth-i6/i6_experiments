from typing import Sequence, Tuple, Union

import numpy as np

# the keys of the data of an utterance, as a reader and a postprocessor hand it up
AUDIO_KEY = "data"
ALIGNMENT_KEY = "alignment"
DELAY_FRAMES_KEY = "delay_frames"
LABELS_KEY = "labels"
# the transcript as one string, under the key RETURNN's OggZipDataset hands it up with
TRANSCRIPT_KEY = "raw"

# the layouts of a fixed alignment
WORD_PACKED = "word_packed"
LABEL_ONSET = "label_onset"

# the symbol SentencePiece puts in front of a piece that starts a word
SPM_WORD_PREFIX = chr(0x2581)

# the frame of its CTC segment a label goes on
SEGMENT_FIRST = "first"
SEGMENT_LAST = "last"
SEGMENT_FRAMES = (SEGMENT_FIRST, SEGMENT_LAST)


def frame_stride_samples(sample_rate: int, frame_length_ms: int) -> int:
    """
    :param sample_rate: sample rate of the audio
    :param frame_length_ms: length of a frame in ms
    :return: samples per frame
    """
    return sample_rate * frame_length_ms // 1000


def ctc_alignment_segments(
    alignment: Union[Sequence[int], np.ndarray],
    vocab_size: int,
    segment_frame: str = SEGMENT_FIRST,
    merge_repeats: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reads the segments of a CTC alignment, the runs of frames with one label.

    :param alignment: the label or the blank of every frame, the blank at the vocabulary size
    :param vocab_size: size of the vocabulary without the blank
    :param segment_frame: the frame given for a segment, its first or its last
    :param merge_repeats: whether a label on adjacent frames is one segment, else every frame with a label is one
    :return: the frame and the label of every segment
    """
    a = np.asarray(alignment, dtype=np.int64).reshape(-1)
    if a.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    blank = vocab_size
    nonblank = a != blank
    if not merge_repeats:
        seg = nonblank
    elif segment_frame == SEGMENT_LAST:
        nxt = np.empty_like(a)
        nxt[-1] = blank
        nxt[:-1] = a[1:]
        seg = nonblank & (a != nxt)
    else:
        prev = np.empty_like(a)
        prev[0] = blank
        prev[1:] = a[:-1]
        seg = nonblank & (a != prev)
    idx = np.nonzero(seg)[0]

    return idx, a[idx]

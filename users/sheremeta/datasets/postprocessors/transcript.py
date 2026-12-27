import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from returnn.datasets.util.vocabulary import SentencePieces, Vocabulary
from returnn.tensor import Dim, Tensor, TensorDict

from i6_experiments.users.sheremeta.datasets.fixed_alignment import (
    AUDIO_KEY,
    DELAY_FRAMES_KEY,
    LABELS_KEY,
    TRANSCRIPT_KEY,
    frame_stride_samples,
)
from i6_experiments.users.sheremeta.datasets.postprocessors.base import FrameTargetPostprocessorBase

# one vocabulary per process and options
_VOCABS: Dict[str, Vocabulary] = {}

# the entries RETURNN adds to every utterance
_META_KEYS = ("complete_frac", "seq_idx", "seq_tag")


class TranscriptPostprocessorV1(FrameTargetPostprocessorBase):
    """
    Turns an utterance in the format of every reader into the audio and the labels a model reads. The audio becomes
    (time, 1), is resampled by a drawn speed factor in training, peak normalized and padded by the delay and one frame,
    the transcript is tokenized into the labels.
    """

    def __init__(
        self,
        *,
        vocab_options: Dict[str, Any],
        sample_rate: int,
        frame_length_ms: int,
        delay_frames: int,
        speed_factors: Optional[Sequence[float]] = None,
        delay_frames_choices: Optional[Sequence[int]] = None,
        peak_normalization: bool = True,
        audio_delay_pad: bool = True,
    ):
        """
        :param vocab_options: the vocabulary that tokenizes the transcript, sampling included
        :param sample_rate: sample rate of the audio
        :param frame_length_ms: length of a frame in ms
        :param delay_frames: the alignment delay in frames
        :param speed_factors: the speed factors one is drawn from per utterance, None for no resampling
        :param delay_frames_choices: the delays in frames one is drawn from per utterance in place of delay_frames,
            None for the fixed delay
        :param peak_normalization: whether the audio is scaled to a peak of 1 after the resampling
        :param audio_delay_pad: whether the audio is padded by the delay and one frame
        """
        self.vocab_options = vocab_options
        self.sample_rate = sample_rate
        self.frame_length_ms = frame_length_ms
        self.delay_frames = delay_frames
        self.speed_factors = None if speed_factors is None else tuple(speed_factors)
        self.delay_frames_choices = None if delay_frames_choices is None else tuple(delay_frames_choices)
        self.peak_normalization = peak_normalization
        self.audio_delay_pad = audio_delay_pad

    def _vocab(self) -> Vocabulary:
        """
        :return: the RETURNN vocabulary of the options, created once per process
        """
        key = json.dumps(self.vocab_options, sort_keys=True, default=str)
        if key not in _VOCABS:
            _VOCABS[key] = Vocabulary.create_vocab(**self.vocab_options)
        return _VOCABS[key]

    def _sentence_pieces(self) -> SentencePieces:
        """
        :return: the vocabulary of the options, which must be SentencePieces
        """
        vocab = self._vocab()
        assert isinstance(vocab, SentencePieces), type(vocab).__name__
        return vocab

    def _num_alignment_frames(self, num_samples: int, delay_frames: int) -> int:
        """
        :param num_samples: samples of the resampled audio, the delay pad left out
        :param delay_frames: the delay of the utterance in frames
        :return: frames of the fixed alignment, the frames of the audio and the delay
        """
        return math.ceil(num_samples / frame_stride_samples(self.sample_rate, self.frame_length_ms)) + delay_frames

    def _targets(
        self, seq: TensorDict, factor: float, num_samples: int, delay_frames: int
    ) -> Optional[Tuple[List[int], Dict[str, Tensor]]]:
        """
        :param seq: the utterance as the reader gives it
        :param factor: the speed factor the audio is resampled by
        :param num_samples: samples of the resampled audio, the delay pad left out
        :param delay_frames: the delay of the utterance in frames
        :return: the labels and the further outputs of the utterance, None to drop it
        """
        del factor, num_samples, delay_frames
        return self._vocab().get_seq(str(seq.data[TRANSCRIPT_KEY].raw_tensor)), {}

    def _process_single(self, seq: TensorDict, rng: Optional[np.random.RandomState] = None) -> Optional[TensorDict]:
        """
        :param seq: the waveform, the transcript and the entries RETURNN adds
        :param rng: random state of the dataset, the speed factor is drawn from it
        :return: the audio, the labels, the further outputs and the entries RETURNN adds, None for a dropped utterance
        """
        audio = np.asarray(seq.data[AUDIO_KEY].raw_tensor)
        if audio.ndim == 1:
            audio = audio[:, None]
        assert audio.ndim == 2 and audio.shape[1] == 1, f"expected one channel of raw audio, got {audio.shape}"

        # a training resamples by a drawn speed factor
        factor = 1.0
        if self.speed_factors is not None:
            assert rng is not None, "drawing the speed factor needs the random state of the dataset"
            factor = float(rng.choice(self.speed_factors))
            if factor != 1.0:
                import librosa

                audio = librosa.core.resample(
                    audio,
                    orig_sr=self.sample_rate,
                    target_sr=int(self.sample_rate * factor),
                    res_type="kaiser_fast",
                    axis=0,
                ).astype(audio.dtype, copy=False)

        # a training with delay choices draws the delay of every utterance after its speed factor
        delay_frames = self.delay_frames
        if self.delay_frames_choices is not None:
            assert rng is not None, "drawing the delay needs the random state of the dataset"
            delay_frames = int(rng.choice(self.delay_frames_choices))

        if self.peak_normalization:
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            if peak > 0.0:
                audio = (audio / peak).astype(audio.dtype, copy=False)

        targets = self._targets(seq, factor, audio.shape[0], delay_frames)
        if targets is None:
            return None
        labels, outputs = targets

        # the delay and one frame of zeros after the audio
        if self.audio_delay_pad:
            pad = (delay_frames + 1) * frame_stride_samples(self.sample_rate, self.frame_length_ms)
            audio = np.pad(audio, [(0, pad), (0, 0)])

        out = TensorDict({key: seq.data[key] for key in _META_KEYS if key in seq.data})
        out.data[AUDIO_KEY] = Tensor(
            AUDIO_KEY,
            dims=[Dim(None, name=f"{AUDIO_KEY}-T"), Dim(1, name=f"{AUDIO_KEY}-feature")],
            dtype="float32",
            raw_tensor=audio,
        )
        out.data[LABELS_KEY] = Tensor(
            LABELS_KEY,
            dims=[Dim(None, name=f"{LABELS_KEY}-T")],
            sparse_dim=Dim(self._vocab().num_labels, name=f"{LABELS_KEY}-Vocab"),
            dtype="int32",
            raw_tensor=np.asarray(labels, dtype=np.int32),
        )
        if self.delay_frames_choices is not None:
            out.data[DELAY_FRAMES_KEY] = Tensor(
                DELAY_FRAMES_KEY, dims=[], dtype="int32", raw_tensor=np.array(delay_frames, dtype=np.int32)
            )
        out.data.update(outputs)
        return out

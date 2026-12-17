"""Settings and building blocks shared by the configs that train with silence kept
(``gmm_weights/silence`` and everything after it)."""

import math

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    GMM_ALIGNMENT_LS960_FRAME,
    INPUT_DATA as input_data,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import (
    SegmentedFeaturesFromAlignmentJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    EMAConfig,
)
from i6_experiments.example_setups.guided_kmeans.setup import gmm_weights_training as train

#: Output folder of ``gmm_weights/silence``, whose jobs the other configs reuse.
EXP_DIR = "vq_gmm_tau_silence"

#: The converged run of ``gmm_weights/boundary_bonus`` the branch arms start from.
REFERENCE_FRACTION = 0.5
REFERENCE_CODEBOOK = "segments"

#: The speech side of the bonus-0.5 arm, written as loop 0.5 plus an exit offset:
#: S * lambda = 2 * 0.472 nats per phoneme (``train.bonus_lambda``).
SPEECH_LOOP = 0.5
SPEECH_BONUS = -train.NUM_STATES * train.bonus_lambda(REFERENCE_FRACTION)

#: The ARPAbet inventory of the lexicon and the LM; ``<SIL>`` is the 40th symbol.
#: Spelled out because an exit-offset dict leaves every symbol it omits at 0.
PHONEMES = (
    "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T "
    "TH UH UW V W Y Z ZH").split()
SILENCE = "<SIL>"

#: S / (1 - q) = 6.9 frames, the alignment's mean silence run on ls-100h (initial
#: 6.0, internal 7.4, final 4.3; 2026-10-26).
SILENCE_LOOP = 0.71

#: Nats on <SIL>'s exit, after the transition scale. 0: silence pays its loop's own
#: per-segment price, S * ts * ln((1 - q) / q) = -0.63 nats, plus the LM's.
SILENCE_EXIT_OFFSET = 0.0

#: Online EM and over-relaxation, the defaults for new weights-only runs.
BATCHES_PER_EPOCH = 4
EMA = EMAConfig(alpha=0.0)
OVER_RELAXATION = 1.5

#: Unhashed scheduling. Until 2026-11-04 this was gpu_11gb at ``--nice=1600``, behind
#: the S=3 run, which also used the capped A10 / L40S slots. That run finished at 70.
#: The nice then left every task at priority 1, below the backfill depth, and nothing
#: started for 8 h. gpu_24gb (A10, cap 6) now takes the overflow.
RQMT = dict(train.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb,gpu_24gb"])
CHUNKS = 16


def vad_frames():
    """ls-100h frames with silence kept: ``frame_level_ls100()`` with nothing excluded.

    The alignment only packages the frames here (tags, order, per-frame labels for
    the balance measurement); no frame is dropped.
    """
    job = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["ls-100"]["features"],
        alignment=GMM_ALIGNMENT_LS960_FRAME,
        exclude_labels=(),
        pooling="none",
        rqmt={"cpu": 2, "mem": 16, "time": 12},
    )
    job.add_alias(f"guided_kmeans/{EXP_DIR}/features_ls100_frames_vad")
    return job


def simulated_silence_scores(speech_loop, speech_exit_offset, silence_loop,
                             silence_exit_offset, transition_scale=None, num_states=None, *,
                             decode_loop):
    """RASR scores for ``<SIL>`` that decode the op's topology with silence kept.

    The op gives ``<SIL>`` S states looping with ``silence_loop`` and
    ``silence_exit_offset`` on its exit, RASR's blank has one state and no exit
    offsets. The decode writes the speech side as ``decode_loop`` (the exit offset as a
    low loop, as on the oracle cv), which charges every speech frame
    ``ts * ln(speech_loop / decode_loop)`` more than the op does; a silence frame is
    charged the same on top, so only a constant per utterance moves. The silence run's
    own S - 1 forward steps, its exit and its offset all go on its first frame
    (``label-to-blank``, ``initial-blank``), so that an utterance-final run is scored
    in full too, as the op scores the final exit. Then every segmentation whose silence
    runs have >= S frames scores as in training up to one constant per utterance, but
    for ``ts * ln(1 - decode_loop)`` (0.08 nats) between ending in silence and ending
    in a phoneme, whose last exit RASR does not score. What it cannot reproduce is the
    minimum of S frames per silence run. Scores are negative log before the transition
    scale (``librasr_recognition.TRANSITION_SCORE_KEYS``).

    ``transition_scale`` is the training's, when it is not the decode's
    ``train.TRANSITION_SCALE``: every score is then rescaled to the decode's.
    ``num_states`` is the training's S, ``train.NUM_STATES`` when None.
    """
    ts = train.TRANSITION_SCALE
    num_states = train.NUM_STATES if num_states is None else num_states

    def logit(q):
        return math.log(q / (1.0 - q))

    if transition_scale is None or transition_scale == ts:
        # The decode loop has to carry the speech exit offset: S * ts * logit(p) per
        # phoneme.
        carried = num_states * ts * (logit(speech_loop) - logit(decode_loop))
        loop = -math.log(silence_loop) + math.log(speech_loop / decode_loop)
        entry = (loop - num_states * math.log((1.0 - silence_loop) / silence_loop)
                 - silence_exit_offset / ts)
    else:
        # The same in general: training at scale t, the decode at ts, both in nats.
        t = transition_scale
        carried = num_states * (t * logit(speech_loop) - ts * logit(decode_loop))
        speech_frame = t * math.log(speech_loop) - ts * math.log(decode_loop)
        loop = (-t * math.log(silence_loop) + speech_frame) / ts
        entry = loop - (num_states * t * math.log((1.0 - silence_loop) / silence_loop)
                        + silence_exit_offset) / ts
    if abs(carried - speech_exit_offset) > 1e-6:
        raise ValueError(f"decode loop {decode_loop} carries {carried:.6f} nats, not the "
                         f"speech exit offset {speech_exit_offset}")
    return {
        "label_to_blank_score": -math.log(1.0 - decode_loop) + entry,
        "initial_blank_score": entry,
        "blank_loop_score": loop,
        "blank_to_label_score": 0.0,
    }

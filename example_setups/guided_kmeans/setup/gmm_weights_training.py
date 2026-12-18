"""Settings and building blocks shared by the GMM-weights configs
(``config/codebook/gmm_weights``) and the GMM configs built on them: the data, the
boundary bonus, the frame codebook and the decodes."""

import math

from i6_core.corpus.segments import ShuffleAndSplitSegmentsJob
from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    GMM_ALIGNMENT_CV,
    GMM_ALIGNMENT_LS960_FRAME,
    INPUT_DATA as input_data,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import (
    SegmentedFeaturesFromAlignmentJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    RandomCentroidsJob,
    chunked_clustering,
    unguided_flavor,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_recog_rasr_config,
)
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import (
    decode_and_score,
    DecodeConfig,
)
from i6_experiments.example_setups.guided_kmeans.setup.dataset_config import (
    DatasetConfig,
    SegmentFile,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_training import (
    silence_free_cv_features,
)
from i6_experiments.example_setups.guided_kmeans import tools

LM_ORDER = 5
BEAM_SIZE = 1_000
NUM_LABELS = 40
NUM_CODEWORDS = 512
SEED = 42
TAU = 4.0
AM_SCALE = 0.35
LM_SCALE = 1.0
NUM_STATES = 2

#: Exactly uniform: NormalTableJob at sigma=0 writes 1/512 everywhere. The same
#: job vq/unigram_init's forward-backward cross-check builds.
INIT_SIGMA = 0.0

#: Only lambda = ts * logit(p) reaches the posterior (``gmm_weights/boundary_bonus``), so this
#: picks the units the loop probabilities are written in, not an experimental
#: setting: the 0.35 that HMM full-sum practice suggests.
TRANSITION_SCALE = 0.35

#: The LM's cost of one more phoneme on typical histories, in nats at LM scale
#: 1.0: PhonemeLMCostJob.BvnFwAIhWYXl's out_cost (5-gram, 8,000 positions).
#: Hard-coded rather than read from the job because it sets hashed loop
#: probabilities, which have to be known when the graph is built.
LM_PHONEME_COST = 1.888

#: Unguided k-means for the frame-level codebook. Batch Lloyd's over 13.8M
#: frames; codebook_mixture's segment-level runs had flattened well within 10.
#: No search, so a chunk is CPU-only and I/O-bound.
CODEBOOK_EPOCHS = 10
CODEBOOK_CHUNKS = 20

#: Free-segmentation decode, as in gmm_weights/lm_scale: loop 1/2 (zero topology price
#: in RASR's one-state topology), LM 1.0 for every arm, a fixed seeded 10% of cv.
#: The same subset and settings, so these columns compare with that sweep's.
MATCHED_DECODE_LM = 1.0
FREE_SEG_LOOP = 0.5
FREE_SEG_FRACTION = 0.1
BASE_DECODE_SCALE = 1.0

#: Unhashed operational settings, as gmm_weights/lm_scale (see the notes there).
NUM_CHUNKS = 16
NUM_WORKERS = 0
PARENT_THREADS = 4
EPOCH_RQMT = {
    "mem": 12,
    "gpu": 1,
    "cpu": 4,
    "time": 8,
    "sbatch_args": ["-p", "gpu_48gb,gpu_24gb,gpu_11gb,gpu_32gb"],
}

#: S=2 at B=8 fits an 11 GB card (5.04 GB at T=1000).
BATCH_SIZE, MAX_FRAMES = 8, 9_000

#: RASR search processes per decode; the job asks for one more CPU and 4 GB per
#: CPU. Unhashed. The default 7 kept all 8 CPUs busy for ~2h05 on the epoch-100
#: cv decode, while the parent's main thread used ~15% of a core (2026-10-20), so
#: the search scales with workers. A decode uses about 3 GB plus 0.6 GB per worker.
DECODE_WORKERS = 23

#: The same states x frames for S=3.
S3_MAX_FRAMES = MAX_FRAMES * 2 // 3


def frame_level_ls100():
    """ls-100h frames with silence dropped: 28,234 sequences, 13,810,231 frames.

    The same job ``gmm_weights/oracle_segmentation`` and ``vq/frames`` build,
    so the 28.5 GB file and its covariance are shared rather than recomputed.

    Dropping silence uses the alignment, so it *is* oracle information. The raw
    ``wav2vec2_ls100h.hdf`` has 15,160,794 frames, 9% of them silence; keeping it would
    change the presence of silence together with the boundaries, two things that cannot
    be separated afterwards. Training with silence is ``setup/silence_training``'s.
    """
    return SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["ls-100"]["features"],
        alignment=GMM_ALIGNMENT_LS960_FRAME,
        exclude_labels=(0,),
        pooling="none",
        rqmt={"cpu": 2, "mem": 16, "time": 12},
    )


def loop_probability(mean_frames: float, num_states: int) -> float:
    """The loop probability giving a mean phoneme duration of `mean_frames`.

    Duration is negative binomial with ``r = num_states``, mean
    ``num_states / (1 - p)``; inverting gives ``p = 1 - num_states / d``. At
    ``num_states = 1`` this is the geometric MLE.
    """
    p = 1.0 - num_states / float(mean_frames)
    if not 0.0 <= p < 1.0:
        raise ValueError(
            f"mean duration {mean_frames} frames is unreachable with "
            f"{num_states} state(s): it must be >= {num_states} (each state "
            f"consumes at least one frame), and p came out {p}")
    return p


def bonus_lambda(fraction: float, num_states: int = NUM_STATES) -> float:
    """Per-state lambda giving a per-phoneme bonus of ``fraction`` of the LM cost.

    The topology charges ``S * lambda`` per phoneme, so a bonus is a negative
    lambda and a negative fraction (a surcharge) a positive one. Rounded so that the
    hashed loop probability derived from it is reproducible to the bit.
    """
    # + 0.0 turns the zero arm's -0.0 into 0.0.
    return round(-fraction * LM_PHONEME_COST / num_states, 3) + 0.0


def loop_for_lambda(lam: float, transition_scale: float) -> float:
    """``p = sigmoid(lambda / ts)``: the loop probability giving ``lambda`` at ``ts``."""
    return 1.0 / (1.0 + math.exp(-lam / transition_scale))


def frame_codebook(features, base_covs):
    """§6.6: unguided k-means on the training frames, under the model's covariance.

    The ``chunked_clustering`` run; its ``out_centroids[CODEBOOK_EPOCHS]`` is the
    codebook. The alias is always ``boundary_bonus``'s, the config it was made for.

    :param features: the silence-free ls-100h frames, ``frame_level_ls100()``
    :param base_covs: the global covariance duplicated over the codebook,
        unscaled - the k-means metric, not the model's tau-scaled densities
    """
    return chunked_clustering(
        num_epochs=CODEBOOK_EPOCHS,
        features_hdf=features,
        num_clusters=NUM_CODEWORDS,
        flavor=unguided_flavor(
            centroids=RandomCentroidsJob(features, NUM_CODEWORDS, seed=SEED).out_centroids,
            covs=base_covs,
            num_clusters=NUM_CODEWORDS,
        ),
        num_chunks=CODEBOOK_CHUNKS,
        alias_prefix=f"guided_kmeans/vq_gmm_tau_bonus/codebook-frames-{NUM_CODEWORDS}",
    )


def recog_config(lm_scale, loop_prob, transition_scale, use_fb):
    return create_recog_rasr_config(
        lm_scale=lm_scale,
        emission_scale=1.0,
        transition_scale=transition_scale,
        loop_probability=loop_prob,
        silence_loop_probability=loop_prob,
        use_forward_backward_search=use_fb,
        lm_order=LM_ORDER,
        use_eow_phonemes=False,
        max_beam_size=BEAM_SIZE,
    )


def free_seg_dataset(keep_silence=False):
    """The free-segmentation decodes' data: cv frames with the alignment's silence
    removed (or kept), not pooled, a fixed seeded ``FREE_SEG_FRACTION`` of cv."""
    cv_frames = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["cv"]["features"],
        alignment=GMM_ALIGNMENT_CV,
        exclude_labels=() if keep_silence else (0,),
        pooling="none",
    ).out_features
    free_seg_segments = ShuffleAndSplitSegmentsJob(
        silence_free_cv_features().out_segments,
        split={"decode": FREE_SEG_FRACTION, "rest": 1.0 - FREE_SEG_FRACTION},
    ).out_segments["decode"]
    return DatasetConfig(
        audio_hdf_path=cv_frames,
        sampling_method=SegmentFile(free_seg_segments),
        precomputed=True,
    )


def states_recog_config(num_states, loop_prob, tied=True, forbid_blank=True,
                        blank_scores=None, lm_path=None, tree_search=False,
                        num_silence_states=1, sentence_end=False):
    """The free-segmentation decode with a training topology: ``num_states``
    left-to-right states per phoneme, each looping with ``loop_prob`` at
    ``TRANSITION_SCALE``, so the decode charges the minimum duration and the
    boundary bonus the run trained with.

    :param tied: False for a table with one row per state (``gmm_weights/untied_states``)
    :param forbid_blank: ``<SIL>`` off. RASR's blank keeps a single state where the
        op gives it S, so a one-frame ``<SIL>`` would get around the minimum
        duration - and the silence-free cv frames have no silence to find.
    :param blank_scores: raw RASR scores for ``<SIL>`` (``create_recog_rasr_config``'s
        ``transition_score_overrides``) that give it the run's own silence topology on
        cv with silence kept (``silence_training.simulated_silence_scores``). Needs
        ``forbid_blank=False``.
    :param lm_path: an ARPA LM in place of ``phonetic_lm_dict[LM_ORDER]`` (e.g. the
        re-silenced ``config/lm/vad_silence``); None keeps every hash.
    :param tree_search: the tree search with the HMM search tree (``hmm_tree``) instead of
        the linear search: the same topology, each phoneme a word of the tree; it always
        applies the LM sentence-end score. Tied states only.
    :param num_silence_states: left-to-right states of ``<SIL>`` (the blank); 1 keeps
        every hash.
    :param sentence_end: the linear search adds the LM sentence-end score, as the tree
        search does; False keeps every hash.
    """
    if blank_scores is not None and forbid_blank:
        raise ValueError("blank_scores score <SIL>, which forbid_blank switches off")
    if tree_search and not tied:
        raise ValueError("the tree search has tied states only")
    if tree_search and sentence_end:
        raise ValueError("the tree search always applies the sentence-end score")
    return create_recog_rasr_config(
        lm_scale=MATCHED_DECODE_LM,
        emission_scale=1.0,
        transition_scale=TRANSITION_SCALE,
        loop_probability=loop_prob,
        silence_loop_probability=loop_prob,
        lm_order=LM_ORDER,
        use_eow_phonemes=False,
        max_beam_size=BEAM_SIZE,
        forbid_blank=forbid_blank,
        num_hmm_states=num_states,
        tie_hmm_states=tied,
        transition_score_overrides=blank_scores,
        lm_path=lm_path,
        **({} if num_silence_states == 1 else {"num_silence_hmm_states": num_silence_states}),
        **({} if not tree_search else {"use_tree_search": True, "hmm_tree": True}),
        **({} if not sentence_end else {"apply_sentence_end_score": True}),
    )


#: The training-topology decode's AM scale. Decided for the 2026-11 group meeting:
#: decode with the training parameters, but at AM 1.0, the best point of
#: ``gmm_weights/decode_sweep`` (the bonus-0.5 arm's epoch 200: 12.6% against 15.5% at
#: the training scale 0.35). The configs decode it at each run's last decode point
#: only, as the number a run is read by; gmm_weights/silence's from-scratch VAD arms,
#: which never left the plateau, at every one.
STATES_DECODE_AM = 1.0


def states_decode(name, centroids, model_dir, dataset, num_states, loop_prob, tied=True,
                  forbid_blank=True, am_scale=STATES_DECODE_AM, blank_scores=None,
                  lm_path=None, tree_search=False, num_silence_states=1, sentence_end=False):
    """``model_dir`` decoded on ``dataset`` (``free_seg_dataset()``) with
    :func:`states_recog_config`. ``name`` is the run and epoch; the topology is
    appended."""
    dc = DecodeConfig(
        centroids=centroids,
        model_dir=model_dir,
        recog_rasr_config=states_recog_config(num_states, loop_prob, tied, forbid_blank,
                                              blank_scores, lm_path, tree_search,
                                              num_silence_states, sentence_end),
        distance_scale=am_scale,
        num_workers=DECODE_WORKERS,
    )
    decode_name = (f"{name}_states-{num_states}{'' if tied else '-untied'}"
                   f"_loop-{round(loop_prob, 4)}_ts-{TRANSITION_SCALE}_am-{am_scale}"
                   + ("" if forbid_blank else "_sil")
                   + ("" if blank_scores is None else "-simulated")
                   + ("" if num_silence_states == 1 else f"_sil-states-{num_silence_states}")
                   + ("" if not tree_search else "_tree")
                   + ("" if not sentence_end else "_sentence-end"))
    return decode_and_score(
        decode_name, "cv", dc, dataset,
        rasr_path=tools.RASR_PATH_HMM_STATES, device="cpu",
        corpus_key="train-other-960",
    )


def states_columns(res):
    """A :func:`states_decode` result as ``add_row`` values for the ``states_*``
    columns."""
    return {
        "states_per": res.per,
        "states_del": res.deletion,
        "states_ins": res.insertion,
        "states_sub": res.substitution,
        "states_hyp_ref": 1 - res.deletion + res.insertion,
    }


def states_values(name, centroids, model_dir, dataset, num_states, loop_prob, tied=True,
                  forbid_blank=True, blank_scores=None):
    """The ``states_*`` columns for one model, decoded with the topology it trained
    with at ``STATES_DECODE_AM``: what every config of this family adds next to its
    ``matched_*`` ones, at a run's last decode point."""
    return states_columns(
        states_decode(name, centroids, model_dir, dataset, num_states, loop_prob, tied,
                      forbid_blank=forbid_blank, blank_scores=blank_scores))


#: The report columns :func:`states_values` fills.
STATES_COLUMNS = ["states_per", "states_del", "states_ins", "states_sub", "states_hyp_ref"]

"""Building blocks shared by the VQ configs (``config/codebook/vq``): the silence-free
segment features, a training run over the frozen codebook and its decode config."""

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    INPUT_DATA as input_data,
    GMM_ALIGNMENT_CV,
    COLLEAGUE_CENTROIDS_K512,
    GMM_ALIGNMENT_LS960_FRAME,
)
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    NormalTableJob,
    chunked_clustering,
    vq_flavor,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import (
    SegmentedFeaturesFromAlignmentJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_recog_rasr_config,
)
from i6_experiments.example_setups.guided_kmeans import tools

#: Everything held fixed across every VQ run. Changing anything here changes the
#: job hashes and orphans the epochs already computed.
USE_EOW_PHONEMES = False
NUM_LABELS = 40 if not USE_EOW_PHONEMES else 79
NUM_CODEWORDS = 512
LM_ORDER = 3
USE_FORWARD_BACKWARD = True
NUM_WORKERS = 8
SUBSAMPLING = None
LM_SCALE = 1.0
DISTANCE_SCALE = 1.0
LOOP_PROB = 0.0
BEAM_SIZE = 100_000
TABLE_FLOOR = 1e-2


def _resolve_beam_size(beam_size, max_beam_size):
    """``beam_size`` and ``max_beam_size`` name the same knob.

    Both spellings are in use by callers here, so both are accepted; passing
    both with different values is a mistake rather than a precedence question.
    """
    if beam_size is not None and max_beam_size is not None and beam_size != max_beam_size:
        raise ValueError(
            f"beam_size={beam_size} contradicts max_beam_size={max_beam_size}; they are the same knob"
        )
    if beam_size is not None:
        return beam_size
    return BEAM_SIZE if max_beam_size is None else max_beam_size


def build_vq_training(
    *,
    features,
    lm_path,
    num_epochs,
    sigma=None,
    seed=None,
    num_chunks,
    lexicon,
    alias_prefix,
    num_workers=NUM_WORKERS,
    rqmt=None,
    lm_order=None,
    beam_size=None,
    max_beam_size=None,
    lm_scale=None,
    transition_scale=None,
    loop_prob=None,
    silence_loop_prob=None,
    label_to_blank_probability=None,
    forbid_blank=False,
    apply_sentence_end_score=False,
    rasr_path=None,
    subsampling=None,
    pooling_function="maxpool_time_np",
    pooling_kernel_size=None,
    distance_scale=None,
    segments=None,
    batches_per_epoch=1,
    ema=None,
    table=None,
    use_forward_backward=USE_FORWARD_BACKWARD,
):
    """One unsupervised VQ run, as (recognition_config, ChunkedClusteringExpResult).

    **Every scheduling knob here is excluded from the job hash**, which is what
    makes a continuation free to be tuned. ``num_chunks`` is unhashed because
    merging counts is associative, so the partition cannot change the result;
    ``num_workers`` sits in the recognizer spec's ``unhashed_kwargs``; ``rqmt``
    is in ``GuidedClusteringEpochJob.hash``'s exclusion set. ``num_epochs`` is
    not part of an epoch job's identity either - asking for 100 epochs produces
    the same first ten jobs as asking for ten - and ``alias_prefix`` only names
    aliases. So the epochs already computed survive any of these changing.

    Sizing them is a scheduling problem, not a modelling one, and the numbers
    that matter were measured on this cluster rather than guessed:

    * the QOS caps this user at **1100 CPUs** on ``cpu_modern``; nothing else
      binds, and pending tasks report ``QOSMaxCpuPerUserLimit``;
    * **Slurm rounds an allocation up to an even core count.** Requesting
      ``cpu=9`` (``num_workers=8``) yields ``AllocCPUS=10``, so one core per
      task is paid for and never used - 10% of the quota. ``num_workers=9``
      makes the request 10, which is what gets allocated either way;
    * a task's peak RSS is **5 GB**, so the default ``mem=16`` reserves three
      times what it uses. At 110 concurrent tasks that is 1.76 TB against a
      2.2 TB QOS memory cap - not binding today, but the first thing that would
      bind if task count rose;
    * chunks are balanced to ~0.3% by :func:`...chunked.features.plan_chunks`,
      and a measured epoch array runs at 89-90% utilisation with a max/median
      of 1.1x. **There is no straggler problem**; what wastes the quota is the
      gap between one epoch's array finishing and the next being scheduled.

    That last point is why ``num_chunks`` is the knob that matters. An epoch job
    of 100 tasks takes ~1000 of the 1100 CPUs, so only one epoch job runs at a
    time and every run's per-epoch overhead is paid serially. Sizing an epoch
    job to ``1100 / (number of concurrent runs)`` instead lets the runs overlap,
    so one run's scheduling gap is another run's compute.

    :param num_workers: RASR search processes per task. The task requests
        ``num_workers + 1`` CPUs, so this also sets the scheduling granularity;
        larger values amortize that ``+1`` better but make each task chunkier.
    :param rqmt: overrides for the epoch job's requirements, e.g. ``{"mem": 8}``
    :param lm_order, beam_size, lm_scale, transition_scale, loop_prob,
        silence_loop_prob, distance_scale: search-side overrides. Each ``None``
        means the module constant, and the derived defaults reproduce the
        original argument list exactly - ``transition_scale`` follows
        ``lm_scale`` and ``silence_loop_prob`` follows ``loop_prob``, as they
        always did here - so the configs built before these existed keep
        their job hashes. These *are* hashed, unlike the scheduling knobs
        above: they change what the search computes.
    :param segments: the corpus segment list the features were built with.
        Needed only by ``batches_per_epoch > 1``, which splits it into the
        batches; it reaches the features spec, so a run that passes one gets a
        different hash and the runs built before this keep theirs.
    :param batches_per_epoch, ema: re-estimations per pass over the corpus and
        the damping between them (:class:`...chunked_clustering.EMAConfig`).
        These two change the experiment rather than its schedule: B updates per
        pass cost the same compute as one, but are B separate steps.
    :param table: initial ``p(codeword | label)``, overriding the ``sigma``
        draw. Any ``[L, C]`` ``.npy`` will do - the run only ever sees a path -
        which is how
        :func:`...setup.positional_unigram.positional_unigram_table` gets to
        substitute the analytic first M-step for a random initialization
        without anything else in the pipeline changing. ``sigma`` and ``seed``
        are then unused; leave them at their defaults so the name of the run
        does not claim a draw it did not make.
    :param use_forward_backward: False trains with the Viterbi alignment instead
    """
    lm_order = LM_ORDER if lm_order is None else lm_order
    beam_size = _resolve_beam_size(beam_size, max_beam_size)
    lm_scale = LM_SCALE if lm_scale is None else lm_scale
    transition_scale = lm_scale if transition_scale is None else transition_scale
    loop_prob = LOOP_PROB if loop_prob is None else loop_prob
    silence_loop_prob = loop_prob if silence_loop_prob is None else silence_loop_prob
    distance_scale = DISTANCE_SCALE if distance_scale is None else distance_scale
    recognition_config = create_recog_rasr_config(
        lm_scale=lm_scale,
        emission_scale=1.0,
        transition_scale=transition_scale,
        loop_probability=loop_prob,
        silence_loop_probability=silence_loop_prob,
        label_to_blank_probability=label_to_blank_probability,
        forbid_blank=forbid_blank,
        apply_sentence_end_score=apply_sentence_end_score,
        use_forward_backward_search=use_forward_backward,
        lm_order=lm_order,
        use_eow_phonemes=USE_EOW_PHONEMES,
        max_beam_size=beam_size,
        lm_path=lm_path,
    )
    if table is None:
        table = NormalTableJob(
            NUM_LABELS, NUM_CODEWORDS, sigma=sigma, seed=seed
        ).out_table
    flavor = vq_flavor(
        centroids=COLLEAGUE_CENTROIDS_K512,
        table=table,
        recognition_config=recognition_config,
        lexicon=lexicon,
        num_clusters=NUM_LABELS,
        distance_scale=distance_scale,
        use_forward_backward=use_forward_backward,
        table_floor=TABLE_FLOOR,
        num_workers=num_workers,
    )
    exp_result = chunked_clustering(
        num_epochs=num_epochs,
        features_hdf=features,
        recognition_config=recognition_config,
        lexicon=lexicon,
        num_clusters=NUM_LABELS,
        flavor=flavor,
        subsampling=SUBSAMPLING if subsampling is None else subsampling,
        pooling_function=pooling_function,
        pooling_kernel_size=pooling_kernel_size,
        distance_scale=distance_scale,
        use_forward_backward=use_forward_backward,
        rasr_path=(
            rasr_path if rasr_path is not None
            else tools.RASR_PATH_FORWARD_BACKWARD if use_forward_backward
            else tools.RASR_PATH
        ),
        num_chunks=num_chunks,
        num_workers=num_workers,
        rqmt=rqmt,
        alias_prefix=alias_prefix,
        segments=segments,
        batches_per_epoch=batches_per_epoch,
        ema=ema,
    )
    return recognition_config, exp_result


def build_decode_config(
    lm_path, decode_lm_scale, decode_loop_prob, *,
    lm_order=None, beam_size=None, max_beam_size=None, transition_scale=None,
    forbid_blank=False, decode_silence_loop_prob=None, label_to_blank_probability=None,
):
    """The decode-side RASR config, shared for the same reason.

    ``transition_scale=None`` keeps the RASR default of following the LM scale.
    """
    return create_recog_rasr_config(
        lm_scale=decode_lm_scale,
        emission_scale=1.0,
        transition_scale=transition_scale,
        loop_probability=decode_loop_prob,
        silence_loop_probability=decode_loop_prob if decode_silence_loop_prob is None else decode_silence_loop_prob,
        lm_order=LM_ORDER if lm_order is None else lm_order,
        use_eow_phonemes=USE_EOW_PHONEMES,
        max_beam_size=_resolve_beam_size(beam_size, max_beam_size),
        lm_path=lm_path,
        forbid_blank=forbid_blank,
        label_to_blank_probability=label_to_blank_probability,
    )


def silence_free_ls100_features():
    """ls-100h segmented on the 960h frame alignment, silence dropped."""
    job = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["ls-100"]["features"],
        alignment=GMM_ALIGNMENT_LS960_FRAME,
        exclude_labels=(0,),
        pooling="mean",
        rqmt={"cpu": 2, "mem": 16, "time": 8},
    )
    return job


def silence_free_cv_features():
    """cv segmented on its own reference alignment, silence dropped."""
    return SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["cv"]["features"],
        alignment=GMM_ALIGNMENT_CV,
        exclude_labels=(0,),
        pooling="mean",
    )

"""Frame-level (unsegmented) VQ training, at full rate and on subsampled frames.

Like ``vq/frames``, the features are the silence-free ls-100h *frames*: the GMM alignment
removes silence but no longer gives the phoneme boundaries, so the search has to place
them itself via the label loop. Differences to ``vq/frames``:

* the initial table is either supervised, counted from all silence-free ls-100h frames and
  their alignment (``cheat-init``), or exactly uniform, a sigma = 0 draw (``uniform-init``);
* LM, transition and acoustic scale are all 1 and the loop probability is set directly,
  instead of the combined penalty ``lambda = ts * logit(p)``;
* one table update per epoch (no batches / EMA), as in the segment-level runs;
* silence (the blank label) is forbidden in training and decoding, since the features
  contain no silence frames;
* training uses the memory-efficient forward-backward build
  (``tools.RASR_PATH_FORWARD_BACKWARD_MEM_EFFICIENT``): the default build keeps every state
  and arc of an utterance until its backward pass, ~5.3 MB per frame per worker;
* the LM sentence-end score is applied at the end of every training utterance.

``run_full_rate`` (output folders ``vq_frames_cheat_init``, ``vq_frames_uniform_init``)
    Every frame, from both initial tables.

``run_pooling_probe`` (``vq_frames_pooling_probe``)
    Which pooling loses least? Supervised tables counted from pooled frames and the
    reference label at each window's center, no EM: the ceiling each pooling allows, the
    counterpart of epoch 0 of ``cheat-init``. Average pooling won, against 13.3% PER at
    full rate:

    * k=2: 15.6% (non-overlapping) / 16.0% (overlapping), best loop probability 0.25
    * k=4: 35.9% (non-overlapping) / 41.9% (overlapping), best loop probability 0.05

``run_subsampled`` (``vq_frames_sub-{factor}_win-{window}_{init}``)
    The full-rate runs on frames average-pooled by a factor k in training, the initial
    table, decoding and the FER, with overlapping (2k frames) and non-overlapping (k)
    windows and loop probabilities around the probe's optimum.
"""

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    INPUT_DATA as input_data,
    GMM_ALIGNMENT_CV,
    GMM_ALIGNMENT_LS960_FRAME,
    COLLEAGUE_CENTROIDS_K512,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import (
    SegmentedFeaturesFromAlignmentJob,
    SupervisedVQTableJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_lexicon,
    phonetic_lm_dict,
)
from i6_experiments.example_setups.guided_kmeans.setup.statistics_jobs import (
    MixtureDiagnosticsJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import (
    decode_and_score,
    DecodeConfig,
)
from i6_experiments.example_setups.guided_kmeans.setup.dataset_config import (
    DatasetConfig,
    SegmentFile,
)
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    LatexTableReport,
    clustering_statistics_per_epoch,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.score import FrameErrorRateJob
from i6_experiments.example_setups.guided_kmeans.setup.vq_training import (
    TABLE_FLOOR,
    build_decode_config,
    build_vq_training,
)

version = 1

LM_ORDER = 5
LM_PATH = phonetic_lm_dict[LM_ORDER]
LM_SCALE = 1.0
TRANSITION_SCALE = 1.0
ACOUSTIC_SCALE = 1.0
BEAM_SIZE = 1000

#: Self-loop probability of a label (silence uses the same). The mean phoneme
#: duration in silence-free frames is ~4, i.e. p = 0.75. Add more values once the
#: epoch time of the first run is known.
LOOP_PROBS = [0.5, 0.6, 0.75, 0.9]

NUM_EPOCHS = 50
NUM_CHUNKS = 30
NUM_WORKERS = 9
EPOCH_RQMT = {"mem": 12}

DECODE_EPOCHS = [0, 1, 2, 5, 10, 20, 30, 40, 50]
DECODE_BEAM_SIZE = 1000


def frame_features():
    """Silence-free ls-100h and cv *frames* (silence removed, not pooled), as
    ``(ls100, cv)`` SegmentedFeaturesFromAlignmentJobs; the same jobs as in ``vq/frames``."""
    ls100 = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["ls-100"]["features"],
        alignment=GMM_ALIGNMENT_LS960_FRAME,
        exclude_labels=(0,),
        pooling="none",
        rqmt={"cpu": 2, "mem": 16, "time": 12},
    )
    cv = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["cv"]["features"],
        alignment=GMM_ALIGNMENT_CV,
        exclude_labels=(0,),
        pooling="none",
    )
    return ls100, cv


def _for_loop(value, loop_prob, default):
    """``value`` for this loop probability: a per-loop dict, a plain value, or None for the default."""
    if isinstance(value, dict):
        value = value.get(loop_prob)
    return default if value is None else value


def run_frames(
    *,
    exp_dir,
    init_name,
    init_description,
    make_table,
    sigma=None,
    seed=None,
    loop_probs=None,
    subsampling=None,
    pooling_function=None,
    pooling_kernel_size=None,
    num_epochs=None,
    decode_epochs=None,
):
    """All frame-level runs of this setup for one initialization.

    :param init_name: part of every run name, e.g. ``cheat-init``
    :param init_description: how the report caption describes the initial table
    :param make_table: ``(ls100 features job, exp_dir, pooling kwargs) -> initial
        table`` (or None, then the ``sigma``/``seed`` NormalTableJob draw of
        ``build_vq_training`` is used)
    :param loop_probs: defaults to ``LOOP_PROBS``
    :param num_epochs, decode_epochs: default to ``NUM_EPOCHS`` / ``DECODE_EPOCHS``;
        either one value for every loop probability or a ``{loop_prob: value}`` dict.
        The epoch count is not part of an epoch job's hash, so raising it continues
        a run and reuses its finished epochs.
    :param subsampling, pooling_function, pooling_kernel_size: pool the frames
        over time (see :class:`...util.PoolingRegistry`), identically in training,
        the initial table, decoding and the FER; ``None`` keeps the full rate
    """
    if tools.RASR_PATH_FORWARD_BACKWARD_MEM_EFFICIENT is None:
        raise RuntimeError(
            "the frame-level runs need the memory-efficient forward-backward build "
            "(tools.RASR_PATH_FORWARD_BACKWARD_MEM_EFFICIENT), which is not set for this user"
        )
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    ls100, cv = frame_features()

    pooling_kwargs = (
        {"subsampling": subsampling, "pooling_function": pooling_function, "pooling_kernel_size": pooling_kernel_size}
        if subsampling
        else {}
    )
    initial_table = make_table(ls100, exp_dir, pooling_kwargs)

    cv_dataset = DatasetConfig(
        audio_hdf_path=cv.out_features,
        sampling_method=SegmentFile(cv.out_segments),
        precomputed=True,
    )

    latex_report = LatexTableReport(
        columns=[
            "loop", "epoch",
            "mi", "per", "del", "ins", "sub", "fer",
            "log_likelihood", "posterior_entropy", "dead_clusters",
        ],
        sort_by=["loop"],
        epochs=None,
        drop_empty_rows=True,
        caption=(
            f"Frame-level discrete-HMM training on silence-free ls-100h frames, started "
            f"from {init_description}, decoded on silence-free cv frames. LM, "
            f"transition and acoustic scale are all 1; 'loop' is the label self-loop "
            f"probability, used for training and decoding alike. Under-segmentation shows "
            f"as deletions, over-segmentation as insertions."
        ),
    )
    recog_results = []

    for loop_prob in LOOP_PROBS if loop_probs is None else loop_probs:
        exp_name = f"ls100-frames_{init_name}_loop-{loop_prob}"
        _, exp_result = build_vq_training(
            features=ls100.out_features,
            lm_path=LM_PATH,
            sigma=sigma,
            seed=seed,
            num_epochs=_for_loop(num_epochs, loop_prob, NUM_EPOCHS),
            num_chunks=NUM_CHUNKS,
            lexicon=lexicon,
            alias_prefix=f"guided_kmeans/{exp_dir}/{exp_name}",
            num_workers=NUM_WORKERS,
            rqmt=EPOCH_RQMT,
            lm_order=LM_ORDER,
            beam_size=BEAM_SIZE,
            lm_scale=LM_SCALE,
            transition_scale=TRANSITION_SCALE,
            loop_prob=loop_prob,
            forbid_blank=True,
            apply_sentence_end_score=True,
            rasr_path=tools.RASR_PATH_FORWARD_BACKWARD_MEM_EFFICIENT,
            distance_scale=ACOUSTIC_SCALE,
            table=initial_table,
            **pooling_kwargs,
        )
        tk.register_output(
            f"guided_kmeans/{exp_dir}/statistics/{exp_name}.json",
            exp_result.out_statistics,
        )
        statistics = clustering_statistics_per_epoch(
            exp_result.out_epoch_statistics, name=exp_name, epoch_offset=1, lexicon=lexicon
        )

        recognition_config_decode = build_decode_config(
            LM_PATH, LM_SCALE, loop_prob,
            lm_order=LM_ORDER, beam_size=DECODE_BEAM_SIZE, transition_scale=TRANSITION_SCALE,
            forbid_blank=True,
        )
        for epoch in _for_loop(decode_epochs, loop_prob, DECODE_EPOCHS):
            decode_name = f"{exp_name}_ep-{epoch}"
            mi = MixtureDiagnosticsJob(exp_result.out_artifacts["table"][epoch]).out_mi
            decode_config = DecodeConfig(
                centroids=COLLEAGUE_CENTROIDS_K512,
                model_dir=exp_result.out_models[epoch],
                recog_rasr_config=recognition_config_decode,
                distance_scale=ACOUSTIC_SCALE,
                write_frame_labels=True,
                **pooling_kwargs,
            )
            res = decode_and_score(
                decode_name, "cv", decode_config, cv_dataset,
                rasr_path=tools.RASR_PATH, device="cpu", corpus_key="train-other-960",
                alias_prefix=f"guided_kmeans/{exp_dir}",
            )
            res.fwd_job.rqmt["time"] = 8
            # Against the silence-free frame alignment (at the pooled rate if pooled),
            # so positions correspond.
            res.fer = FrameErrorRateJob(
                res.frame_labels, cv.out_labels, lexicon,
                subsampling=subsampling, pooling_kernel_size=pooling_kernel_size,
            ).out_fer
            tk.register_output(f"guided_kmeans/{exp_dir}/per/{decode_name}_per", res.per)
            tk.register_output(f"guided_kmeans/{exp_dir}/eval/{decode_name}_fer", res.fer)
            recog_results.append(res)
            latex_report.add_row(
                result=res,
                params={"loop": loop_prob},
                epoch=epoch,
                statistics=statistics,
                values={"mi": mi, "fer": res.fer},
            )

    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
        values=create_report(recog_results),
        required=True,
    )
    latex_report.register(f"guided_kmeans/{exp_dir}/tex/report_{version}.tex")


def cheat_init_table(ls100, exp_dir, pooling_kwargs):
    """The supervised table counted from ls-100h, pooled like the training features."""
    cheat_init_job = SupervisedVQTableJob(
        features_hdf=ls100.out_features,
        labels=ls100.out_labels,
        centroids=COLLEAGUE_CENTROIDS_K512,
        table_floor=TABLE_FLOOR,
        heldout_fraction=0.0,
        **pooling_kwargs,
    )
    cheat_init_job.add_alias(f"guided_kmeans/{exp_dir}/cheat_init_table")
    tk.register_output(
        f"guided_kmeans/{exp_dir}/cheat_init_table/diagnostics.json",
        cheat_init_job.out_diagnostics,
    )
    return cheat_init_job.out_table


#: ``(init name, report description, make_table, sigma, seed)``
INITS = [
    ("cheat-init", "a supervised frame table", cheat_init_table, None, None),
    ("uniform-init", "an exactly uniform table (sigma=0)", lambda ls100, exp_dir, pooling_kwargs: None, 0.0, 42),
]


def run_full_rate():
    for init_name, init_description, make_table, sigma, seed in INITS:
        run_frames(
            exp_dir=f"vq_frames_{init_name.replace('-', '_')}",
            init_name=init_name,
            init_description=init_description,
            make_table=make_table,
            sigma=sigma,
            seed=seed,
        )


POOLINGS = ["maxpool_time_np", "avg_time_np", "normed_avg_time_np", "cosine_medoid_pool_np"]
#: Also run with non-overlapping windows (window = factor instead of 2 * factor); only
#: for the poolings that did well with overlapping ones.
NON_OVERLAPPING_POOLINGS = ["avg_time_np", "normed_avg_time_np"]
#: ``{factor: loop probabilities}``. Mean phoneme duration ~4 frames: p = 0.75 at full rate,
#: ~2 steps at k=2 (p = 0.5), ~1 step at k=4. The first grid's best values were its lowest
#: ones (0.25 at k=2, 0.1 at k=4), so it extends down to 0, where every pooled step is a
#: new phoneme.
PROBE_LOOP_PROBS = {
    1: [0.75],
    2: [0.0, 0.1, 0.2, 0.25, 0.5, 0.75],
    4: [0.0, 0.01, 0.05, 0.1, 0.25, 0.5],
}


def run_pooling_probe():
    exp_dir = "vq_frames_pooling_probe"
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    ls100, cv = frame_features()
    cv_dataset = DatasetConfig(
        audio_hdf_path=cv.out_features,
        sampling_method=SegmentFile(cv.out_segments),
        precomputed=True,
    )

    latex_report = LatexTableReport(
        columns=["factor", "pooling", "window", "loop", "table_acc", "per", "del", "ins", "sub", "fer"],
        sort_by=["factor", "pooling", "window", "loop"],
        epochs=None,
        drop_empty_rows=True,
        caption=(
            "Supervised tables counted from pooled silence-free ls-100h frames, decoded on "
            "silence-free cv frames with the same pooling. 'table\\_acc' is the counted "
            "table's accuracy on its training data; FER is scored at the pooled rate."
        ),
    )
    recog_results = []

    for factor, loop_probs in PROBE_LOOP_PROBS.items():
        # Pooling does not apply at full rate: a single unpooled arm. kernel None is the
        # default window of 2 * factor, kernel = factor makes the windows non-overlapping.
        arms = (
            [(pooling, None) for pooling in POOLINGS]
            + [(pooling, factor) for pooling in NON_OVERLAPPING_POOLINGS]
            if factor > 1
            else [(None, None)]
        )
        for pooling, kernel in arms:
            subsampling = factor if factor > 1 else None
            name = (
                f"ls100-frames_supervised_sub-{factor}"
                + (f"_{pooling}" if pooling else "")
                + (f"_win-{kernel}" if kernel else "")
            )
            pooling_kwargs = (
                {"subsampling": subsampling, "pooling_function": pooling, "pooling_kernel_size": kernel}
                if subsampling
                else {}
            )
            table_job = SupervisedVQTableJob(
                features_hdf=ls100.out_features,
                labels=ls100.out_labels,
                centroids=COLLEAGUE_CENTROIDS_K512,
                table_floor=TABLE_FLOOR,
                heldout_fraction=0.0,
                **pooling_kwargs,
            )
            table_job.add_alias(f"guided_kmeans/{exp_dir}/tables/{name}")
            tk.register_output(f"guided_kmeans/{exp_dir}/tables/{name}.json", table_job.out_diagnostics)

            for loop_prob in loop_probs:
                decode_name = f"{name}_loop-{loop_prob}"
                decode_config = DecodeConfig(
                    centroids=COLLEAGUE_CENTROIDS_K512,
                    model_dir=table_job.out_model,
                    recog_rasr_config=build_decode_config(
                        LM_PATH, LM_SCALE, loop_prob,
                        lm_order=LM_ORDER, beam_size=DECODE_BEAM_SIZE, transition_scale=TRANSITION_SCALE,
                        forbid_blank=True,
                    ),
                    distance_scale=ACOUSTIC_SCALE,
                    write_frame_labels=True,
                    **pooling_kwargs,
                )
                res = decode_and_score(
                    decode_name, "cv", decode_config, cv_dataset,
                    rasr_path=tools.RASR_PATH, device="cpu", corpus_key="train-other-960",
                    alias_prefix=f"guided_kmeans/{exp_dir}",
                )
                res.fwd_job.rqmt["time"] = 8
                res.fer = FrameErrorRateJob(
                    res.frame_labels, cv.out_labels, lexicon,
                    subsampling=subsampling, pooling_kernel_size=kernel,
                ).out_fer
                tk.register_output(f"guided_kmeans/{exp_dir}/per/{decode_name}_per", res.per)
                tk.register_output(f"guided_kmeans/{exp_dir}/eval/{decode_name}_fer", res.fer)
                recog_results.append(res)
                latex_report.add_row(
                    result=res,
                    params={
                        "factor": factor,
                        "pooling": pooling or "none",
                        "window": kernel or (2 * factor if subsampling else 1),
                        "loop": loop_prob,
                    },
                    epoch=None,
                    values={"table_acc": table_job.out_accuracy, "fer": res.fer},
                )

    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
        values=create_report(recog_results),
        required=True,
    )
    latex_report.register(f"guided_kmeans/{exp_dir}/tex/report_{version}.tex")


SUBSAMPLING_POOLING = "avg_time_np"
#: ``{factor: loop probabilities}``: the probe's optimum and one value on each side.
SUBSAMPLING_LOOP_PROBS = {
    2: [0.1, 0.25, 0.4],
    4: [0.01, 0.05, 0.1],
}

#: Runs continued past the default 50 epochs: (factor, window frames, init name) ->
#: {loop probability: epochs}. k=4 with non-overlapping windows from uniform init was
#: still improving at epoch 50, and loop 0.1 still at epoch 100.
EXTENDED_RUNS = {
    (4, 4, "uniform-init"): {0.01: 100, 0.05: 100, 0.1: 200},
}


def decode_epochs_for(num_epochs):
    """The usual decode epochs, every 10 epochs up to 100, then every 20."""
    return [0, 1, 2, 5] + list(range(10, min(num_epochs, 100) + 1, 10)) + list(range(120, num_epochs + 1, 20))


def run_subsampled():
    for factor, loop_probs in SUBSAMPLING_LOOP_PROBS.items():
        # None: overlapping windows of 2 * factor frames (pipeline default); factor: non-overlapping
        for window in [None, factor]:
            window_frames = window if window is not None else 2 * factor
            for init_name, init_description, make_table, sigma, seed in INITS:
                extended = EXTENDED_RUNS.get((factor, window_frames, init_name))
                run_frames(
                    exp_dir=f"vq_frames_sub-{factor}_win-{window_frames}_{init_name.replace('-', '_')}",
                    init_name=init_name,
                    init_description=f"{init_description}, frames pooled by {factor} with windows of {window_frames}",
                    make_table=make_table,
                    sigma=sigma,
                    seed=seed,
                    loop_probs=loop_probs,
                    subsampling=factor,
                    pooling_function=SUBSAMPLING_POOLING,
                    pooling_kernel_size=window,
                    num_epochs=extended,
                    decode_epochs=(
                        {p: decode_epochs_for(n) for p, n in extended.items()} if extended else None
                    ),
                )


def py():
    run_full_rate()
    run_pooling_probe()
    run_subsampled()

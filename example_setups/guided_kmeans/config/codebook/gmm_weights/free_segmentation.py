"""The tau=4.0 arm on frames, with the segmentation *searched for*.

``gmm_weights/oracle_segmentation`` trains on every frame with a GMM alignment telling
the search where the phoneme boundaries are. This removes that oracle: the HMM has to
find the boundaries itself, through a self-loop. The features stay silence-free (which
takes the alignment), so the boundaries are the only thing that changes against the
oracle run; silence is a separate experiment.

Two experiments, one after the other:

**Durations** (output folder ``vq_gmm_tau_unseg``): states per phoneme and loop
probability, at transition scale 1. A phoneme's duration is negative binomial with mean
``S / (1 - p)``, so ``p = 1 - S / d``. The literature's ~80 ms per phoneme are d = 4
frames, and the alignment agrees (3.99). S = 1 gets d = 3, 4 and 5; S = 2 gets d = 4
only, which asks whether the duration *shape* matters at a matched mean: the geometric
has 25% of its mass on one-frame phonemes, S = 2 cannot emit one at all.

It converged confidently to the wrong answer, with segments 1.3-2.1x too long:

    arm                prior   argmax dur   boundary rate   PER
    S=2, p=1/2           4        5.17          0.194       81.7
    S=1, p=2/3           3        6.78          0.147       82.4
    S=1, p=3/4           4        7.87          0.127       83.5
    S=1, p=4/5           5        8.51          0.118       84.4
    GMM reference        -        3.99          0.251          -

**Transition scale** (output folder ``vq_gmm_tau_ts``): emissions are scaled by
``distance_scale`` (0.35), transitions by ``transition_scale``, and the 1.0 above was
inherited from configs with loop 0, where it does nothing. At 1.0 crossing a boundary
costs 1.099 nats against a median acoustic gap of 0.325 between the two best labels, a
3.4x imbalance. The two best topologies are run with the scale tied to the AM (0.35) and
at zero, a flat duration prior; the durations above are the 1.0 control. The readout is
the duration, which settles within ten epochs, not PER.

At ``transition_scale = 0`` the loop probability drops out of the model, so the S = 1
arm there is *one* arm whatever its ``p``. ``p = 0`` must not be used: that is the
no-loop segment-level model, not a flat prior.

Everything else is ``oracle_segmentation``'s: frozen k512 codebook, tau = 4 on the
frame-level covariance, weights-only updates, the 5-gram, AM scale 0.35 (converged
there at 10.79 PER by epoch 30, against 11.97 at epoch 40 for 0.5), and decoding on
mean-pooled cv with the RASR Viterbi search at loop 0.
"""

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    GMM_ALIGNMENT_CV,
    COLLEAGUE_CENTROIDS_K512,
)
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    DuplicateCovsJob,
    GlobalCovarianceJob,
    NormalTableJob,
    ScaleCovsJob,
    chunked_clustering,
    mixture_flavor,
)
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.flavors import (
    BackoffFBSearch,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_lexicon,
    create_fb_lexicon,
    phonetic_lm_dict,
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
    TextTableReport,
    clustering_statistics_per_epoch,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.score import FrameErrorRateJob
from i6_experiments.example_setups.guided_kmeans.setup.vq_training import (
    silence_free_cv_features,
)
from i6_experiments.example_setups.guided_kmeans.setup.gmm_weights_training import (
    AM_SCALE,
    BASE_DECODE_SCALE,
    EPOCH_RQMT,
    LM_ORDER,
    NUM_CHUNKS,
    NUM_CODEWORDS,
    NUM_LABELS,
    NUM_WORKERS,
    PARENT_THREADS,
    SEED,
    TAU,
    frame_level_ls100,
    loop_probability,
    recog_config,
)

DURATION_EXP_DIR = "vq_gmm_tau_unseg"
SCALE_EXP_DIR = "vq_gmm_tau_ts"
version = 1

SIGMA = 0.02

#: 20 ms per frame, and ~80 ms per phoneme from the literature; the GMM alignment
#: measures 3.99 frames per silence-free segment.
FRAME_RATE_MS = 20
MEAN_PHONEME_MS = 80
MEAN_DURATION_FRAMES = MEAN_PHONEME_MS / FRAME_RATE_MS

#: ``(num_states, mean duration in frames)`` at transition scale 1.0.
DURATION_ARMS = [(1, 3.0), (1, MEAN_DURATION_FRAMES), (1, 5.0), (2, MEAN_DURATION_FRAMES)]
#: ``(num_states, mean duration in frames, transition_scale)``.
SCALE_ARMS = [
    (1, 3.0, 0.35),
    (1, 3.0, 0.0),
    (2, MEAN_DURATION_FRAMES, 0.35),
    (2, MEAN_DURATION_FRAMES, 0.0),
]

#: Decode-side sweep, identical to ``oracle_segmentation`` so PER compares directly.
DECODE_DISTANCE_SCALES = [0.5, 0.7, 1.0, 1.4, 2.0, 3.0]

#: ``(sequences, frames)`` per op call by number of states, so that every arm fits an
#: 11 GB card (5.34 GB for S=1 at 16 x 1000, 5.04 GB for S=2 at 8 x 1000). The longest
#: sequence has 1094 frames, hence 18,000. Unhashed, throughput only.
BATCH = {
    1: (16, 18_000),
    2: (8, 9_000),
}


def run(exp_dir, arms, *, num_epochs, decode_epochs, scale_sweep_epochs, caption):
    """:param arms: ``(name, num_states, mean duration in frames, transition_scale)``"""
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    ls100 = frame_level_ls100()
    ls100.add_alias(f"guided_kmeans/{exp_dir}/features_ls100_frames_nosil")
    cv = silence_free_cv_features()
    cv.add_alias(f"guided_kmeans/{exp_dir}/features_cv_nosil")

    # The frame-level covariance, the same job oracle_segmentation uses, so tau=4
    # means the same thing in both.
    global_cov = GlobalCovarianceJob(ls100.out_features).out_cov
    base_covs = DuplicateCovsJob(global_cov, NUM_CODEWORDS).out_covs
    covs = ScaleCovsJob(base_covs, TAU).out_covs
    init_table = NormalTableJob(
        NUM_LABELS, NUM_CODEWORDS, sigma=SIGMA, seed=SEED
    ).out_table

    cv_dataset = DatasetConfig(
        audio_hdf_path=cv.out_features,
        sampling_method=SegmentFile(cv.out_segments),
        precomputed=True,
    )
    # Inert for training, where the BackoffFBSearch below supplies the search.
    train_config = recog_config(1.0, 0.0, 1.0, use_fb=True)
    decode_config_rasr = recog_config(1.0, 0.0, None, use_fb=False)

    params = ["states", "loop", "mean_dur", "transition_scale", "am_scale"]
    sort_by = ["states", "transition_scale", "loop"]
    latex_report = LatexTableReport(
        columns=params + [
            "epoch", "per", "del", "ins", "sub", "log_likelihood", "log_likelihood_gain",
            "posterior_entropy", "cluster_perplexity", "max_cluster_fraction",
            "loop_frequency", "segment_duration", "segment_duration_argmax",
            "boundary_rate", "dead_clusters", "l1"],
        sort_by=sort_by,
        epochs=None,
        drop_empty_rows=True,
        caption=caption,
    )
    # One row per *recognition pass* instead of per decode, so it fills in as the run
    # goes. epoch_offset=0 here: row k shows pass k, the pass that ran with
    # centroids[k-1]; the table above shows the decoded model's own pass, k + 1.
    progress_report = TextTableReport(
        columns=params + [
            "epoch", "log_likelihood", "log_likelihood_gain", "posterior_entropy",
            "cluster_perplexity", "max_cluster_fraction", "loop_frequency",
            "segment_duration", "segment_duration_argmax", "boundary_rate",
            "dead_clusters", "l1"],
        sort_by=sort_by,
        drop_empty_rows=True,
        title=(
            f"Per-epoch convergence for the tau={TAU} unsegmented arms. One row "
            f"per recognition pass, so it fills in as the run goes rather than "
            f"only at the decoded epochs. Duration columns: the soft estimate is "
            f"an expectation under a frame-independence assumption (an upper "
            f"bound on the boundary rate), the argmax one is the run length of "
            f"the argmax label sequence (a lower bound); the GMM alignment's own "
            f"mean is 3.99 frames at a boundary rate of 0.251. Both are blank for "
            f"passes that ran before the duration counters existed."
        ),
    )
    recog_results = []

    for name, num_states, mean_dur, transition_scale in arms:
        p = loop_probability(mean_dur, num_states)
        batch_size, max_frames = BATCH[num_states]
        flavor = mixture_flavor(
            centroids=COLLEAGUE_CENTROIDS_K512,
            covs=covs,
            mixtures=init_table,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=NUM_LABELS,
            distance_scale=AM_SCALE,
            use_forward_backward=True,
            update_densities=False,
            update_covariances=None,
            mixture_floor=1e-2,
            num_workers=NUM_WORKERS,
            # No frame_labels: the search finds the boundaries instead of being handed
            # them. That single omission is the experiment.
            backoff_fb=BackoffFBSearch(
                backoff_fb_root=tools.BACKOFF_FB,
                arpa_path=phonetic_lm_dict[LM_ORDER],
                lexicon=fb_lexicon,
                lm_scale=1.0,
                emission_scale=1.0,
                loop_probability=p,
                # <SIL> has no frames to win here, so it just follows the phoneme loop.
                silence_loop_probability=None,
                # Multiplies the finite transition log-weights only, so 0.0 is a flat
                # duration prior rather than a broken graph.
                transition_scale=transition_scale,
                num_states=num_states,
                apply_sentence_end=True,
                batch_size=batch_size,
                max_frames=max_frames,
                checkpoint_interval=-1,
                storage_dtype="float32",
            ),
        )
        result = chunked_clustering(
            num_epochs=num_epochs,
            features_hdf=ls100.out_features,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=NUM_LABELS,
            flavor=flavor,
            distance_scale=AM_SCALE,
            use_forward_backward=True,
            rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
            num_chunks=NUM_CHUNKS,
            num_workers=NUM_WORKERS,
            parent_threads=PARENT_THREADS,
            rqmt=EPOCH_RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
        )
        tk.register_output(
            f"guided_kmeans/{exp_dir}/statistics/{name}.json",
            result.out_statistics,
        )
        stats, progress_stats = (
            clustering_statistics_per_epoch(
                result.out_epoch_statistics, name=name, epoch_offset=offset, lexicon=lexicon)
            for offset in (1, 0))
        arm_params = {
            "states": num_states,
            "loop": round(p, 4),
            "mean_dur": mean_dur,
            "transition_scale": transition_scale,
            "am_scale": AM_SCALE,
        }
        for epoch in sorted(int(k) for k in result.out_epoch_statistics):
            progress_report.add_row(params=dict(arm_params), epoch=epoch, statistics=progress_stats)

        for e in decode_epochs:
            for scale in DECODE_DISTANCE_SCALES if e in scale_sweep_epochs else [BASE_DECODE_SCALE]:
                dc = DecodeConfig(
                    centroids=COLLEAGUE_CENTROIDS_K512,
                    model_dir=result.out_models[e],
                    recog_rasr_config=decode_config_rasr,
                    distance_scale=scale,
                    write_frame_labels=True,
                )
                decode_name = f"{name}_ep-{e}_ds-{scale}"
                res = decode_and_score(
                    decode_name, "cv", dc, cv_dataset,
                    rasr_path=tools.RASR_PATH, device="cpu",
                    corpus_key="train-other-960",
                )
                if res.frame_labels is not None:
                    res.fer = FrameErrorRateJob(
                        res.frame_labels, GMM_ALIGNMENT_CV, lexicon
                    ).out_fer
                    tk.register_output(
                        f"guided_kmeans/{exp_dir}/eval/{decode_name}_fer",
                        res.fer,
                    )
                tk.register_output(
                    f"guided_kmeans/{exp_dir}/per/{decode_name}_per",
                    res.per,
                )
                recog_results.append(res)
                if scale == BASE_DECODE_SCALE:
                    latex_report.add_row(
                        result=res,
                        params=dict(arm_params),
                        epoch=e,
                        statistics=stats,
                        values={"fer": res.fer} if res.fer is not None else {},
                    )

    recog_report = create_report(recog_results)
    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
        values=recog_report, required=recog_report, update_frequency=60,
    )
    latex_report.register(
        f"guided_kmeans/{exp_dir}/tex/report_{version}.tex",
        required=latex_report, update_frequency=60,
    )
    # The same table as plain text. The .tex already registered the statistics
    # Variables, so register_dependencies=False.
    text_report = latex_report.as_text()
    text_report.register(
        f"guided_kmeans/{exp_dir}/report_{version}.txt",
        required=text_report, register_dependencies=False, update_frequency=60,
    )
    progress_report.register(
        f"guided_kmeans/{exp_dir}/convergence_{version}.txt",
        required=progress_report, update_frequency=60,
    )


def run_durations():
    run(
        DURATION_EXP_DIR,
        [(f"weights_tau-{TAU}_s-{s}_loop-{round(loop_probability(d, s), 4)}_am-{AM_SCALE}", s, d, 1.0)
         for s, d in DURATION_ARMS],
        num_epochs=40,
        decode_epochs=[5, 10, 20, 30, 40],
        scale_sweep_epochs=[30, 40],
        caption=(
            f"The tau={TAU} arm on silence-free ls-100h frames with the "
            f"segmentation searched for rather than given, over HMM states per "
            f"phoneme and self-loop probability. $p$ is set from a target mean "
            f"duration by $p = 1 - S/d$; $d = 4$ frames ($80$ ms) is the MLE "
            f"anchor, matching both the literature prior and this corpus' "
            f"measured $3.99$. Decoded on mean-pooled cv, unchanged, so PER "
            f"compares directly with vq\\_gmm\\_tau and its oracle-segmented "
            f"counterpart."
        ),
    )


def run_transition_scales():
    run(
        SCALE_EXP_DIR,
        [(f"weights_tau-{TAU}_s-{s}_loop-{round(loop_probability(d, s), 4)}_ts-{ts}_am-{AM_SCALE}", s, d, ts)
         for s, d, ts in SCALE_ARMS],
        num_epochs=20,
        decode_epochs=[5, 10, 15, 20],
        scale_sweep_epochs=[10],
        caption=(
            f"Probing the transition-model scale on silence-free ls-100h "
            f"frames with free segmentation. The emission and transition terms "
            f"are both per-frame but scaled independently, and at "
            f"transition\\_scale 1.0 crossing a boundary costs 1.099 nats "
            f"against a median acoustic gap of 0.325 at am={AM_SCALE} -- a "
            f"3.4x imbalance. Each of the two best topologies from "
            f"vq\\_gmm\\_tau\\_unseg is run with the scale tied to the AM "
            f"and at zero; that run is the 1.0 control. The duration statistics "
            f"rather than PER are the readout. Decoded on mean-pooled cv, unchanged."
        ),
    )


def py():
    run_durations()
    run_transition_scales()

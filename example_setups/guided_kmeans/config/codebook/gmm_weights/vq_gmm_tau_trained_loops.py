"""Trained loop probabilities, again: does the likelihood prefer bad transitions?

Set up 2026-12-10. The only run that trained the loops so far is ``vq_gmm_tau_topology``
(findings doc §6.9): S=2, branched from the zero-bonus *frame*-codebook arm at epoch 20
(a plateau model, 77.8% PER), one global or one per-phoneme p, 6 epochs. EM moved p from
0.5 to 0.624 (lambda +0.18), the argmax durations from 5.29 to 5.71 frames, PER +0.5,
and the log-likelihood rose. That is a statement about a *plateau* model: given its
emissions, longer phonemes fit better. It is not evidence that the likelihood prefers a
bad topology over the good solutions, and no run has compared the two.

**The comparison from finished runs (2026-12-10, measured).** Each frame takes exactly
one transition (stay or move on), so with loop p at transition scale ts the summed score
of every path carries the same factor ``c(p) = p**ts + (1-p)**ts`` per frame:

    log Z_ts(p) = T log c(p) + log Z_1(p_eff),   p_eff = sigmoid(ts * logit p) = sigmoid(lambda)

The posterior is that of a properly normalized topology with loop ``p_eff`` at ts = 1, and
the reported log-likelihood carries an extra ``log c(p)`` per frame, 0.36-0.45 nats here,
largest at p = 0.5. That term is larger than the gaps between the runs. Training-data
LL per frame of each arm's last (or named) model at its own fixed loop, silence-free
ls-100, segment codebook, am = ts = 0.35, LM 1.0; S=3 rows on the online runs' first
quarter:

| arm | model | p_eff | PER | LL at ts 0.35 | LL normalized (ts 1) |
|---|---|---|---|---|---|
| S=2 bonus -0.25 | ep 30 | 0.559 | 81.9 | **-554.3309** | -554.7689 |
| S=2 bonus 0 | ep 30 | 0.500 | 79.8 | -554.3355 | -554.7860 |
| S=2 bonus 0.5 | ep 200 | 0.384 | **11.8** | -554.3537 | **-554.7577** |
| S=2 bonus 0.25 | ep 60 | 0.441 | 73.7 | -554.3651 | -554.8031 |
| S=2 bonus 0.5 | ep 100 | 0.384 | 61.3 | -554.4219 | -554.8259 |
| S=2 bonus 0.75 | ep 60 | 0.330 | 71.1 | -554.4988 | -554.8558 |
| S=3 bonus 1.5 | upd 100 | 0.280 | 73.8 | **-554.5043** | -554.8100 |
| S=3 bonus 2.0 | upd 280 | 0.221 | **11.4** | -554.5235 | **-554.7640** |
| S=3 bonus 2.5 | upd 200 | 0.172 | **11.3** | -554.5993 | -554.7837 |
| S=3 bonus 3.0 / 3.5 | upd 100 | 0.131 / 0.099 | 59.5 / 65.5 | -554.719 / -554.770 | -554.858 / -554.873 |

- At ts = 0.35 the raw LL is monotone in the loop and ranks stuck arms first, in S=2
  and S=3 alike. That ranking is the ``log c`` term.
- Normalized, **every converged model beats every stuck or slow one**, each still at its
  fixed, hand-set loop, not at its own best one. Smallest margin: S=2 0.5 arm against
  the -0.25 arm, 0.011 nats/frame. One EM step on p alone bounds each model's gain from
  below by KL(stay fraction || p_eff) per frame: >= 0.022 for the 0.5 arm (posterior
  ~3.9 frames, so EM p_eff ~0.49), >= 0.015 for the -0.25 arm, >= 0.018 for the
  control. The order holds, but these are bounds, the plateau arms stopped at 30-60
  epochs while still rising ~0.001/epoch, and the S=3 rows are one quarter of the data.
  Part A measures it directly.
- The converged S=2 model's own ML loop is ~0.49: a generative mean of ~3.9 frames,
  against the alignment's 3.99.

**What the raw-p EM of ``vq_gmm_tau_topology`` does at ts != 1.** T6 sets the raw p to
the posterior stay fraction, and the search then uses ``p_eff = sigmoid(ts logit p)``,
which ts < 1 pulls toward 0.5. With uninformative emissions (posterior = prior; the count
calibration measured it at epoch 0) the raw-p update is p -> p_eff(p). It ends at 0.5
from any start, with no data involved: S=3 bonus 2.5 (raw 0.011) -> 0.172 -> 0.37 -> ...
-> 0.5, a generative mean of 6 frames, far into the stuck regime. On the converged S=3
model the first raw-p step already gives p_eff 0.39 (5 frames, against the 2.5 arm's
3.6). Normalized EM, ``train_topology`` at ``transition_scale = 1.0`` and
``loop_probability = p_eff``, has the same posterior as the run it continues, and with
uninformative emissions every p is a fixed point. That is what every run here uses.
With per-phoneme tying, normalization also makes each loop a proper duration model: at
ts < 1 every frame of phoneme a carries an extra ``log c(p_a)``, a label prior that
does not depend on the data (the topology config's docstring warned about it). In S=2
near p = 0.5, as in §6.9, the raw-p update *damps* the drift instead: after the first
step p_eff is 0.531 where normalized EM would set 0.589. So §6.9 understates how fast
normalized EM drifts on a plateau model.

**Part A: profile likelihood, measured (cheap).** One E-step per (model, loop) on the
same fixed 2% of the training data as ``vq_gmm_tau_count_calibration``, at ts = 1 with
``loop_probability = p_eff``, transition counts on. Per model this gives LL(p_eff) on a
7-point grid. Its maximum is the model's profile likelihood, and ``topology_p_global``
is the normalized EM map p_eff -> stay fraction, whose crossing is the fixed point of
EM on the loop alone. Models: S=2 bonus 0.5 at epochs 100 / 160 / 200 (plateau,
mid-takeoff, converged), the control and -0.25 at 30, 0.25 and 0.75 at 60; S=3 1.5 at
update 100 (stuck), 2.0 at 100 / 280 and 2.5 at 60 / 200 (before / after takeoff).
Grids in the familiar bonus fractions (``calibration_lambda``): S=2 +-0.75 in 0.25 steps
(p_eff 0.33-0.67), S=3 0.5-3.5 in 0.5 steps (p_eff 0.10-0.42). Check rows: the 0.5 arm's
epoch 100 and the control's epoch 30 at S=2 fractions 0 / 0.25 / 0.5 also at ts 0.35.
Those are the count calibration's own finished jobs, and they must give the same E[K]
as the ts = 1 rows, with LL lower by exactly ``log c(p)``.

*Reading:* the hypothesis "no bad (topology, emissions) pair beats the good solution" is
falsified if any stuck model's profile maximum exceeds a converged model's.

**Part B: is the good solution a fixed point of joint ML?** Branches from the converged
models with the loop trained (normalized EM, one global p, floor only), full-batch,
exact (``train_topology`` takes no batches, no EMA and no pruning), ``BRANCH_EPOCHS``
epochs, weights-only, eta 1:

- S=2: the bonus-0.5 arm after epoch 200 (11.8%), starting at p_eff 0.384;
- S=3: the bonus-2.5 online arm after update 200 (11.3%), starting at p_eff 0.172.

Next to each, a fixed-loop control: the same branch at the source's own topology (raw p,
ts 0.35, identical posterior) in pruned mode (beam 12.5), cheap, for PER and durations
only (pruned LL is a lower bound and does not compare). The trained branch's first epoch
recognizes at the source's posterior, so its LL is the source's minus ``log c``.

*Prediction:* the first update moves p_eff to the stay fraction, ~0.49 (S=2) and ~0.22
(S=3), generative means ~3.9 and ~3.85. The S=2 stretch (posterior over generative
duration, 1.2-1.27 on the plateau) makes p keep rising. If it settles and PER holds,
the good solution is a joint-ML fixed point and the problem is getting there
(optimization). If p keeps drifting and PER rises, ML on the loop is unstable even
there.

The decodes use RASR's fixed loops, so the trained p reaches them only through the
emissions: the standard decode every ``BRANCH_DECODE_EVERY`` epochs and the
training-topology decode (the source's S and loop, AM 1.0) at the last.

**Not here yet: joint ML from scratch** with several start values. That is the real test
and needs online B=4 to be affordable. ``chunked_clustering`` refuses ``train_topology``
with ``batches_per_epoch > 1``, so it waits on a small pipeline change and on A/B.

Cost: part A 84 new E-steps on ~560 sequences, ~0.5-1 GPU-h each (S=3 ~1.3x), ~70-90
GPU-h. Part B: an exact full-batch epoch with counts is ~35 GPU-h (S=2) / ~50 (S=3), so
6 epochs ~210 + ~300; controls ~20. All on gpu_11gb at ``--nice=1600``. Not launched.
"""

from sisyphus import tk

from i6_core.corpus.segments import ShuffleAndSplitSegmentsJob

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    COLLEAGUE_CENTROIDS_K512,
)
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    DuplicateCovsJob,
    EMAConfig,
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
    param,
    statistic,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_lm import (
    frame_level_ls100,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.vq.vq_unsupervised import (
    silence_free_cv_features,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_s3 as s3
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_s3_calibration import (
    calibration_lambda,
)

exp_dir = "vq_gmm_tau_trained_loops"
version = 1

#: The source runs' transition scale, and the one the normalized topology runs at.
TS = bonus.TRANSITION_SCALE
TS_NORMALIZED = 1.0

# --- part A: profile likelihood --------------------------------------------------------
#: Loop grid per S, as bonus fractions of the LM's phoneme cost (``calibration_lambda``);
#: evaluated at ts 1 with p_eff = sigmoid(lambda).
PROFILE_GRID = {2: [0.75, 0.5, 0.25, 0.0, -0.25, -0.5, -0.75],
                3: [3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5]}
#: vq_gmm_tau_bonus's full-batch S=2 segment-codebook arms: ``{fraction: model epochs}``.
PROFILE_S2_MODELS = {0.5: [100, 160, 200], 0.0: [30], -0.25: [30], 0.25: [60], 0.75: [60]}
#: vq_gmm_tau_s3's online S=3 arms: ``{fraction: model updates}``.
PROFILE_S3_MODELS = {1.5: [100], 2.0: [100, 280], 2.5: [60, 200]}
#: ``(fraction, model epoch)`` of S=2 models also run at ts 0.35, raw p, for the check
#: rows: vq_gmm_tau_count_calibration's finished jobs.
CHECK_S2_MODELS = [(0.5, 100), (0.0, 30)]
CHECK_FRACTIONS = [0.5, 0.25, 0.0]
#: As vq_gmm_tau_count_calibration, so that the sample and the check jobs are its own.
CALIBRATION_FRACTION = 0.02
PROFILE_TYING = "speech_silence"
PROFILE_CHUNKS = 2
MAX_FRAMES = {2: bonus.MAX_FRAMES, 3: s3.S3_MAX_FRAMES}
SIDE_RQMT = dict(bonus.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb", "--nice=1600"])

# --- part B: branches from converged models ----------------------------------------------
#: ``(S, bonus fraction, source model)``: epoch of the full-batch S=2 arm, update of the
#: online S=3 arm.
BRANCHES = [(2, 0.5, 200), (3, 2.5, 200)]
BRANCH_TYING = "global"
#: A group with fewer expected frames keeps its p (only <SIL> comes near it here).
BRANCH_MIN_FRAMES = 1_000.0
#: Unhashed: raising it resumes.
BRANCH_EPOCHS = 6
BRANCH_DECODE_EVERY = 2
CONTROL_BEAM = 12.5
#: Unhashed. A full-batch epoch of the S=2 source ran 64 chunks of ~0.5 h; S=3 is ~1.3x.
BRANCH_CHUNKS = {2: 32, 3: 48}


def p_raw(fraction: float, num_states: int) -> float:
    """The source runs' loop at ts 0.35 for a bonus fraction."""
    return bonus.loop_for_lambda(calibration_lambda(fraction, num_states), TS)


def p_eff(fraction: float, num_states: int) -> float:
    """The same topology normalized: the loop at ts 1 with the same posterior."""
    return bonus.loop_for_lambda(calibration_lambda(fraction, num_states), TS_NORMALIZED)


def run():
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    ls100 = frame_level_ls100()
    cv = silence_free_cv_features()
    centroids = COLLEAGUE_CENTROIDS_K512
    train_config = bonus._recog_config(bonus.LM_SCALE, 0.0, 1.0, use_fb=True)
    decode_config_rasr = bonus._recog_config(1.0, 0.0, None, use_fb=False)
    covs = ScaleCovsJob(
        DuplicateCovsJob(GlobalCovarianceJob(ls100.out_features).out_cov,
                         bonus.NUM_CODEWORDS).out_covs, bonus.TAU).out_covs
    uniform = NormalTableJob(
        bonus.NUM_LABELS, bonus.NUM_CODEWORDS, sigma=bonus.INIT_SIGMA, seed=bonus.SEED
    ).out_table

    def search(num_states, loop_probability, transition_scale=TS, max_frames=None,
               **kwargs):
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=phonetic_lm_dict[bonus.LM_ORDER],
            lexicon=fb_lexicon,
            lm_scale=bonus.LM_SCALE,
            emission_scale=1.0,
            loop_probability=loop_probability,
            silence_loop_probability=None,
            transition_scale=transition_scale,
            num_states=num_states,
            apply_sentence_end=True,
            batch_size=bonus.BATCH_SIZE,
            max_frames=MAX_FRAMES[num_states] if max_frames is None else max_frames,
            checkpoint_interval=-1,
            storage_dtype="float32",
            **kwargs,
        )

    def flavor(mixtures, backoff_fb):
        return mixture_flavor(
            centroids=centroids,
            covs=covs,
            mixtures=mixtures,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=bonus.NUM_LABELS,
            distance_scale=bonus.AM_SCALE,
            use_forward_backward=True,
            update_densities=False,
            update_covariances=None,
            mixture_floor=1e-2,
            num_workers=bonus.NUM_WORKERS,
            over_relaxation=1.0,
            backoff_fb=backoff_fb,
        )

    common = dict(
        features_hdf=ls100.out_features,
        recognition_config=train_config,
        lexicon=lexicon,
        num_clusters=bonus.NUM_LABELS,
        distance_scale=bonus.AM_SCALE,
        use_forward_backward=True,
        rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
        num_workers=bonus.NUM_WORKERS,
        parent_threads=bonus.PARENT_THREADS,
    )

    # --- the source runs, argument for argument, capped at what they finished ---------
    def s2_source(fraction):
        """vq_gmm_tau_bonus's full-batch S=2 segment-codebook arm: (name, run)."""
        p = p_raw(fraction, 2)
        name = (f"weights_tau-{bonus.TAU}_s-2_bonus-{fraction}_loop-{round(p, 4)}"
                f"_ts-{TS}_lm-{bonus.LM_SCALE}_am-{bonus.AM_SCALE}_init-uniform_cb-segments")
        epochs = max(max(PROFILE_S2_MODELS.get(fraction, [0])),
                     max([e for s, f, e in BRANCHES if (s, f) == (2, fraction)], default=0))
        num_chunks = bonus.LONG_ARMS.get((fraction, "segments"), (None, bonus.NUM_CHUNKS))[1]
        return name, chunked_clustering(
            num_epochs=epochs,
            flavor=flavor(uniform, search(2, p)),
            num_chunks=num_chunks,
            rqmt=bonus.EPOCH_RQMT,
            alias_prefix=f"guided_kmeans/{bonus.exp_dir}/{name}",
            **common,
        )

    s3_arms = {fraction: (passes, chunks, max_frames, rqmt)
               for _, num_states, fraction, passes, chunks, max_frames, rqmt in s3.ARMS
               if num_states == 3}

    def s3_source(fraction):
        """vq_gmm_tau_s3's online S=3 arm: (name, run)."""
        p = p_raw(fraction, 3)
        passes, chunks, max_frames, rqmt = s3_arms[fraction]
        name = (f"weights_tau-{bonus.TAU}_s-3_bonus-{fraction}_loop-{round(p, 4)}"
                f"_ts-{TS}_lm-{bonus.LM_SCALE}_am-{bonus.AM_SCALE}"
                f"_init-uniform_cb-segments_online-b{s3.BATCHES_PER_EPOCH}"
                f"_ema-{s3.EMA.alpha:g}")
        return name, chunked_clustering(
            num_epochs=passes,
            flavor=flavor(uniform, search(3, p, max_frames=max_frames)),
            segments=ls100.out_segments,
            batches_per_epoch=s3.BATCHES_PER_EPOCH,
            ema=s3.EMA,
            num_chunks=chunks,
            rqmt=rqmt,
            alias_prefix=f"guided_kmeans/{s3.exp_dir}/{name}",
            **common,
        )

    s2_runs = {f: s2_source(f) for f in PROFILE_S2_MODELS}
    s3_runs = {f: s3_source(f) for f in PROFILE_S3_MODELS}

    def s2_mixtures(fraction, epoch):
        return s2_runs[fraction][1].out_artifacts["mixtures"][epoch]

    def s3_mixtures(fraction, update):
        run_ = s3_runs[fraction][1]
        assert update <= len(run_.jobs), (fraction, update, len(run_.jobs))
        return run_.jobs[update - 1].artifact("mixtures")

    # --- part A ---------------------------------------------------------------------------
    nosil_segments = ShuffleAndSplitSegmentsJob(
        ls100.out_segments,
        split={"calibration": CALIBRATION_FRACTION, "rest": 1.0 - CALIBRATION_FRACTION},
    ).out_segments["calibration"]
    profile_report = TextTableReport(
        columns=[param("states", header=("S",)),
                 param("arm", header=("Source", "arm")),
                 param("update", header=("Model", "upd./ep.")),
                 param("ts", header=("ts",), fmt="{:g}"),
                 param("bonus", header=("Bonus", "frac."), fmt="{:g}"),
                 param("p_eff", header=("Loop", "p_eff"), fmt="{:.4f}"),
                 statistic("topology_mean_duration", ("Frames /", "E[K]"), fmt="{:.3f}"),
                 statistic("topology_p_global", ("EM p", "(stay fr.)"), fmt="{:.4f}"),
                 statistic("speech_duration_argmax", ("Speech dur.", "argmax"),
                           fmt="{:.2f}"),
                 "posterior_entropy", "log_likelihood"],
        sort_by=["states", "arm", "update", "ts", "p_eff"],
        drop_empty_rows=True,
        title=(
            f"Profile likelihood: one E-step per (model, loop) on a fixed "
            f"{CALIBRATION_FRACTION:.0%} of silence-free ls-100h. ts 1 rows run the "
            f"normalized topology (loop p_eff); their LL is the one to compare across "
            f"models and loops. ts {TS:g} rows are vq_gmm_tau_count_calibration's jobs: "
            f"same E[K], LL higher by log c(p). EM p is the normalized update from these "
            f"counts (the stay fraction); EM on the loop alone stops where it equals p_eff."
        ),
    )

    def profile(states, arm_label, update, fraction, mixtures, source_name, ts):
        normalized = ts == TS_NORMALIZED
        p = p_eff(fraction, states) if normalized else p_raw(fraction, states)
        # The ts 0.35 name is the count calibration's, so its jobs keep their aliases.
        name = (f"{source_name}_model-upd{update}_s-{states}_bonus-{fraction}"
                f"_loop-{round(p, 4)}" + ("_ts-1" if normalized else ""))
        prefix = exp_dir if normalized else "vq_gmm_tau_count_calibration"
        calibration = chunked_clustering(
            num_epochs=1,
            flavor=flavor(mixtures, search(states, p, transition_scale=ts,
                                           exit_offset=None, train_topology=PROFILE_TYING)),
            segments=nosil_segments,
            num_chunks=PROFILE_CHUNKS,
            rqmt=SIDE_RQMT,
            alias_prefix=f"guided_kmeans/{prefix}/{name}",
            **common,
        )
        stats = clustering_statistics_per_epoch(
            calibration.out_epoch_statistics, name=name, epoch_offset=0, lexicon=lexicon)
        profile_report.add_row(
            params={"states": states, "arm": arm_label, "update": update, "ts": ts,
                    "bonus": fraction, "p_eff": p_eff(fraction, states)},
            epoch=1, statistics=stats)

    for fraction, epochs in PROFILE_S2_MODELS.items():
        for epoch in epochs:
            for f in PROFILE_GRID[2]:
                profile(2, f"bonus {fraction:g}", epoch, f, s2_mixtures(fraction, epoch),
                        s2_runs[fraction][0], TS_NORMALIZED)
    for fraction, epoch in CHECK_S2_MODELS:
        for f in CHECK_FRACTIONS:
            profile(2, f"bonus {fraction:g}", epoch, f, s2_mixtures(fraction, epoch),
                    s2_runs[fraction][0], TS)
    for fraction, updates in PROFILE_S3_MODELS.items():
        for update in updates:
            for f in PROFILE_GRID[3]:
                profile(3, f"bonus {fraction:g}", update, f, s3_mixtures(fraction, update),
                        s3_runs[fraction][0], TS_NORMALIZED)

    profile_report.register(
        f"guided_kmeans/{exp_dir}/profile_{version}.txt",
        required=profile_report, update_frequency=60,
    )

    # --- part B ---------------------------------------------------------------------------
    cv_dataset = DatasetConfig(
        audio_hdf_path=cv.out_features,
        sampling_method=SegmentFile(cv.out_segments),
        precomputed=True,
    )
    cv_frames_dataset = bonus.free_seg_dataset()

    def decode(name, label, model_dir, states, loop, final):
        """The standard decode, and at ``final`` the training-topology one (the source's
        S and raw loop at ts 0.35, AM ``bonus.STATES_DECODE_AM``)."""
        dc = DecodeConfig(
            centroids=centroids,
            model_dir=model_dir,
            recog_rasr_config=decode_config_rasr,
            distance_scale=bonus.BASE_DECODE_SCALE,
            write_frame_labels=True,
            num_workers=bonus.DECODE_WORKERS,
        )
        decode_name = f"{name}_{label}_ds-{bonus.BASE_DECODE_SCALE}"
        res = decode_and_score(
            decode_name, "cv", dc, cv_dataset,
            rasr_path=tools.RASR_PATH, device="cpu",
            corpus_key="train-other-960",
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{decode_name}_per", res.per)
        values = {}
        if final:
            values = bonus.states_values(f"{name}_{label}", centroids, model_dir,
                                         cv_frames_dataset, states, loop)
        return res, values

    run_columns = [param("states", header=("S",)), param("run", header=("Run",))]
    topology_columns = [
        statistic("topology_p_global", ("EM p", "(p_eff)"), fmt="{:.4f}"),
        statistic("topology_mean_duration", ("Exp. dur.", "(frames)"), fmt="{:.2f}"),
    ]
    branch_report = LatexTableReport(
        columns=run_columns + ["epoch", "per", "del", "ins", "sub"] + bonus.STATES_COLUMNS
                + ["log_likelihood", "posterior_entropy", "segment_duration_argmax",
                   "boundary_rate"] + topology_columns,
        sort_by=["states", "run"],
        epochs=None,
        drop_empty_rows=True,
        caption=(
            f"Converged models continued with the loop trained by normalized EM (ts 1, "
            f"one global p, full-batch, exact), against the same continuation at the "
            f"source's fixed loop (pruned, beam {CONTROL_BEAM:g}) and the source's own "
            f"last decode (epoch 0). Standard decode at LM 1.0 on mean-pooled cv; the "
            f"training-topology columns decode at the source's S and loop (ts {TS:g}), AM "
            f"{bonus.STATES_DECODE_AM:g}, last epoch only: RASR's loop is fixed, so a "
            f"trained p reaches the decodes only through the emissions."
        ),
    )
    branch_progress = TextTableReport(
        columns=run_columns + ["epoch", "log_likelihood", "posterior_entropy",
                               "segment_duration_argmax", "boundary_rate",
                               "dead_clusters"] + topology_columns,
        sort_by=["states", "run"],
        drop_empty_rows=True,
        title=(
            f"Per-epoch convergence of the trained-loop branches (a row is the epoch job, "
            f"which recognizes with the previous epoch's model and loop). EM p is the "
            f"p_eff the epoch's counts set for the next one, Exp. dur. the posterior "
            f"frames per phoneme (alignment 3.99). LL of the trained rows is normalized "
            f"(ts 1); the pruned control's is a lower bound at ts {TS:g} and compares to "
            f"nothing. Predicted first update: p_eff ~0.49 (S=2), ~0.22 (S=3)."
        ),
    )
    recog_results = []

    for states, fraction, source_update in BRANCHES:
        if states == 2:
            source_name, source_run = s2_runs[fraction]
            source_mixtures = s2_mixtures(fraction, source_update)
            source_model = source_run.out_models[source_update]
            source_label = f"ep-{source_update}"
        else:
            source_name, source_run = s3_runs[fraction]
            source_mixtures = s3_mixtures(fraction, source_update)
            source_model = source_run.jobs[source_update - 1].out_model
            source_label = f"upd-{source_update}"
        loop = p_raw(fraction, states)

        # The source's own last decode: the finished jobs of its config.
        res, values = decode(source_name, source_label, source_model, states, loop, True)
        recog_results.append(res)
        branch_report.add_row(result=res, params={"states": states, "run": "source"},
                              epoch=0, values=values)

        arms = [
            ("trained", f"branch-{source_label}_em-{BRANCH_TYING}_ts-1"
                        f"_floor-{int(BRANCH_MIN_FRAMES)}",
             search(states, p_eff(fraction, states), transition_scale=TS_NORMALIZED,
                    train_topology=BRANCH_TYING, topology_min_frames=BRANCH_MIN_FRAMES)),
            ("fixed, pruned", f"branch-{source_label}_fullbatch_pruned-beam-{CONTROL_BEAM:g}",
             search(states, loop, prune_beam=CONTROL_BEAM)),
        ]
        for run_label, suffix, backoff_fb in arms:
            name = f"{source_name}_{suffix}"
            branch = chunked_clustering(
                num_epochs=BRANCH_EPOCHS,
                flavor=flavor(source_mixtures, backoff_fb),
                num_chunks=BRANCH_CHUNKS[states],
                rqmt=SIDE_RQMT,
                alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
                **common,
            )
            params = {"states": states, "run": run_label}
            epoch_statistics = {int(e): p for e, p in branch.out_epoch_statistics.items()}
            stats = clustering_statistics_per_epoch(
                epoch_statistics, name=name, epoch_offset=1, lexicon=lexicon)
            progress = clustering_statistics_per_epoch(
                epoch_statistics, name=name, epoch_offset=0, lexicon=lexicon)
            for e in sorted(epoch_statistics):
                branch_progress.add_row(params=dict(params), epoch=e, statistics=progress)
            decode_epochs = list(range(BRANCH_DECODE_EVERY, BRANCH_EPOCHS + 1,
                                       BRANCH_DECODE_EVERY))
            for e in decode_epochs:
                res, values = decode(name, f"ep-{e}", branch.out_models[e], states, loop,
                                     final=e == decode_epochs[-1])
                recog_results.append(res)
                branch_report.add_row(result=res, params=dict(params), epoch=e,
                                      statistics=stats, values=values)
            if branch.out_topologies:
                for e, topology in branch.out_topologies.items():
                    tk.register_output(
                        f"guided_kmeans/{exp_dir}/topology/{name}/epoch_{e:03d}", topology)
            tk.register_output(f"guided_kmeans/{exp_dir}/statistics/{name}.json",
                               branch.out_statistics)

    recog_report = create_report(recog_results)
    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
        values=recog_report, required=recog_report, update_frequency=60,
    )
    text_report = branch_report.as_text()
    text_report.register(
        f"guided_kmeans/{exp_dir}/report_{version}.txt",
        required=text_report, register_dependencies=False, update_frequency=60,
    )
    branch_report.register(
        f"guided_kmeans/{exp_dir}/tex/report_{version}.tex",
        required=branch_report, update_frequency=60,
    )
    branch_progress.register(
        f"guided_kmeans/{exp_dir}/convergence_{version}.txt",
        required=branch_progress, update_frequency=60,
    )


def py():
    run()

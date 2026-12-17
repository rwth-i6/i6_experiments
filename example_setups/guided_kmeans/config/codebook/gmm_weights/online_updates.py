"""Online EM from the bonus-0.5 arm's epoch 100: can the plateau pass faster?

The one free-segmentation run that broke out (``gmm_weights/boundary_bonus``, S=2, bonus
0.5, segment codebook) needed ~130 epochs to take off, with the objective nearly flat the
whole way: slow EM along a consistent direction, one update per pass over the corpus. Its
model after epoch 100 (61.3% PER, 30 epochs before the takeoff) starts online runs with
four updates per pass, each from its own fixed, shuffled quarter of ls-100h. No damping
(``EMAConfig(alpha=0.0)``): a quarter is ~3.4M frames for a 40x512 table, and an EMA over
one corpus would take the speed back.

**Does progress follow M-steps or data?** (``run_online``, output folder
``vq_gmm_tau_online``) eta = 1, plain online EM for 15 passes. It tracks the full-batch run
update for update (within 0.1 PER points to update 135), so an update costs a quarter of
a pass.

**Can each update also go further?** (``run_over_relaxed``, output folder
``vq_gmm_tau_overrelax``) The M-step steps ``eta`` times along the EM update, in log space
per label row (``MixtureGaussianAccumulator(over_relaxation=eta)``):

    w <- normalize(w_prev**(1 - eta) * w_em**eta)

Linearized, EM shrinks the error along direction i by a factor ``l_i`` per update;
over-relaxation makes it ``1 - eta*(1 - l_i)``. The slow directions move ``eta`` times
faster, and every direction stays stable for ``eta < 2``; above that only those with
``l_i > 1 - 2/eta``. Hence eta = 1.5, inside the guaranteed range, and 3.0, outside it: 3x if
no direction of this table is fast, an oscillation within a few updates if one is.

**Reading it.** By update: the branch's k-th step is update 100 + k, the reference's epoch
e is update e (61.3% at 100, 38.2% at 160, 11.8% at 200). An arm that is ``eta`` times
faster sits at update 100 + k where the reference is at 100 + eta*k. The progress table
also shows each step's proposed and applied size (mean KL from the previous table, nats)
and the share of weights held at the floor. Online rows are measured on that step's
quarter, so they may wobble with the batch index.

The reference is rebuilt with ``boundary_bonus``'s exact arguments and all its 200 epochs
are finished, so nothing of it is submitted here.
"""

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    GMM_ALIGNMENT_CV,
    COLLEAGUE_CENTROIDS_K512,
    INPUT_DATA as input_data,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import (
    SegmentedFeaturesFromAlignmentJob,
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
from i6_core.corpus.segments import ShuffleAndSplitSegmentsJob
from i6_experiments.example_setups.guided_kmeans.setup.dataset_config import (
    DatasetConfig,
    SegmentFile,
)
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    Column,
    LatexTableReport,
    TextTableReport,
    clustering_statistics_per_epoch,
    param,
    relabel,
    statistic,
)
from i6_experiments.example_setups.guided_kmeans.setup.emission_balance import (
    BalanceFramesJob,
    EmissionBalanceJob,
    PhonemeLMCostJob,
    transition_boundary_penalty,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.vq_training import (
    silence_free_cv_features,
)
from i6_experiments.example_setups.guided_kmeans.setup import gmm_weights_training as train
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import boundary_bonus as bonus

ONLINE_EXP_DIR = "vq_gmm_tau_online"
OVER_RELAXED_EXP_DIR = "vq_gmm_tau_overrelax"
version = 1

#: The arm the branches start from, in ``boundary_bonus``'s terms.
REFERENCE_FRACTION = 0.5
REFERENCE_CODEBOOK = "segments"
#: Branch after this epoch's model; the reference's decodes from here on are the
#: comparison rows.
BRANCH_EPOCH = 100

BATCHES_PER_EPOCH = 4
#: Undamped: every quarter replaces the table (module docstring).
EMA = EMAConfig(alpha=0.0)

#: Passes over the corpus, BATCHES_PER_EPOCH updates each: 60 updates for plain online EM
#: (the reference's epochs 101-160), 40 per over-relaxed arm. Epoch chains do not hash
#: their length: extending resumes.
ONLINE_PASSES = 15
OVER_RELAXED_PASSES = 10
#: ``MixtureGaussianAccumulator.over_relaxation`` per arm (module docstring).
OVER_RELAXATIONS = [1.5, 3.0]

#: Unhashed. 16 chunks per step makes a chunk 1/64 of the corpus, the size the reference
#: ran at from epoch 93 (~30 min on a 1080). gpu_11gb only, and a nice above the age
#: weight's maximum (1500), so these tasks stay behind every other pending GPU job.
NUM_CHUNKS = 16
EPOCH_RQMT = dict(train.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb", "--nice=1600"])


def run(exp_dir, etas, *, passes, reference_epochs, last_reference_decode, title, caption):
    """One online run per over-relaxation in ``etas`` (1.0: plain online EM) next to the
    full-batch reference."""
    decode_steps = list(range(5, BATCHES_PER_EPOCH * passes + 1, 5))
    reference_decode_epochs = list(range(BRANCH_EPOCH, last_reference_decode + 1, 5))

    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    ls100 = train.frame_level_ls100()
    cv = silence_free_cv_features()

    # Up to the reference run, gmm_weights/boundary_bonus's jobs argument for argument.
    global_cov = GlobalCovarianceJob(ls100.out_features).out_cov
    base_covs = DuplicateCovsJob(global_cov, train.NUM_CODEWORDS).out_covs
    covs = ScaleCovsJob(base_covs, train.TAU).out_covs
    init_table = NormalTableJob(
        train.NUM_LABELS, train.NUM_CODEWORDS, sigma=train.INIT_SIGMA, seed=train.SEED
    ).out_table
    centroids = COLLEAGUE_CENTROIDS_K512
    train_config = train.recog_config(train.LM_SCALE, 0.0, 1.0, use_fb=True)
    decode_config_rasr = train.recog_config(1.0, 0.0, None, use_fb=False)

    lam = train.bonus_lambda(REFERENCE_FRACTION)
    p = train.loop_for_lambda(lam, train.TRANSITION_SCALE)
    reference_name = (
        f"weights_tau-{train.TAU}_s-{train.NUM_STATES}_bonus-{REFERENCE_FRACTION}"
        f"_loop-{round(p, 4)}_ts-{train.TRANSITION_SCALE}_lm-{train.LM_SCALE}"
        f"_am-{train.AM_SCALE}_init-uniform_cb-{REFERENCE_CODEBOOK}")
    reference_epochs_total, reference_chunks = bonus.LONG_ARMS[
        (REFERENCE_FRACTION, REFERENCE_CODEBOOK)]
    assert reference_epochs <= reference_epochs_total

    def flavor(centroids, covs, mixtures, over_relaxation=1.0):
        return mixture_flavor(
            centroids=centroids,
            covs=covs,
            mixtures=mixtures,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=train.NUM_LABELS,
            distance_scale=train.AM_SCALE,
            use_forward_backward=True,
            update_densities=False,
            update_covariances=None,
            mixture_floor=1e-2,
            num_workers=train.NUM_WORKERS,
            over_relaxation=over_relaxation,
            backoff_fb=BackoffFBSearch(
                backoff_fb_root=tools.BACKOFF_FB,
                arpa_path=phonetic_lm_dict[train.LM_ORDER],
                lexicon=fb_lexicon,
                lm_scale=train.LM_SCALE,
                emission_scale=1.0,
                loop_probability=p,
                silence_loop_probability=None,
                transition_scale=train.TRANSITION_SCALE,
                num_states=train.NUM_STATES,
                apply_sentence_end=True,
                batch_size=train.BATCH_SIZE,
                max_frames=train.MAX_FRAMES,
                checkpoint_interval=-1,
                storage_dtype="float32",
            ),
        )

    common = dict(
        features_hdf=ls100.out_features,
        recognition_config=train_config,
        lexicon=lexicon,
        num_clusters=train.NUM_LABELS,
        distance_scale=train.AM_SCALE,
        use_forward_backward=True,
        rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
        num_workers=train.NUM_WORKERS,
        parent_threads=train.PARENT_THREADS,
    )
    reference = chunked_clustering(
        num_epochs=reference_epochs,
        flavor=flavor(centroids, covs, init_table),
        num_chunks=reference_chunks,
        rqmt=train.EPOCH_RQMT,
        alias_prefix=f"guided_kmeans/{bonus.exp_dir}/{reference_name}",
        **common,
    )
    branch_start = {
        name: reference.out_artifacts[name][BRANCH_EPOCH]
        for name in ("centroids", "covs", "mixtures")
    }

    # Decodes and emission balance as gmm_weights/boundary_bonus builds them, so the
    # reference's are that config's finished jobs.
    cv_dataset = DatasetConfig(
        audio_hdf_path=cv.out_features,
        sampling_method=SegmentFile(cv.out_segments),
        precomputed=True,
    )
    cv_frames = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["cv"]["features"],
        alignment=GMM_ALIGNMENT_CV,
        exclude_labels=(0,),
        pooling="none",
    ).out_features
    free_seg_segments = ShuffleAndSplitSegmentsJob(
        cv.out_segments,
        split={"decode": train.FREE_SEG_FRACTION, "rest": 1.0 - train.FREE_SEG_FRACTION},
    ).out_segments["decode"]
    cv_frames_dataset = DatasetConfig(
        audio_hdf_path=cv_frames,
        sampling_method=SegmentFile(free_seg_segments),
        precomputed=True,
    )
    balance_frames = BalanceFramesJob(
        features_hdf=ls100.out_features,
        frame_labels=ls100.out_labels,
        centroids=centroids,
        covs=covs,
    ).out_frames
    lm_cost = PhonemeLMCostJob(
        arpa_path=phonetic_lm_dict[train.LM_ORDER],
        lexicon=fb_lexicon,
        backoff_fb_root=tools.BACKOFF_FB,
    ).out_cost
    penalty = transition_boundary_penalty(train.NUM_STATES, p, train.TRANSITION_SCALE)

    def decode(name, model_dir, label, final):
        """``final``: the run's last decode point, the only one with the
        training-topology decode (``train.STATES_DECODE_AM``)."""
        dc = DecodeConfig(
            centroids=centroids,
            model_dir=model_dir,
            recog_rasr_config=decode_config_rasr,
            distance_scale=train.BASE_DECODE_SCALE,
            write_frame_labels=True,
            num_workers=train.DECODE_WORKERS,
        )
        decode_name = f"{name}_{label}_ds-{train.BASE_DECODE_SCALE}"
        res = decode_and_score(
            decode_name, "cv", dc, cv_dataset,
            rasr_path=tools.RASR_PATH, device="cpu",
            corpus_key="train-other-960",
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{decode_name}_per", res.per)
        matched = DecodeConfig(
            centroids=centroids,
            model_dir=model_dir,
            recog_rasr_config=train.recog_config(
                train.MATCHED_DECODE_LM, train.FREE_SEG_LOOP, 1.0, use_fb=False),
            distance_scale=train.AM_SCALE,
            num_workers=train.DECODE_WORKERS,
        )
        free = decode_and_score(
            f"{name}_{label}_freeseg-lm-{train.MATCHED_DECODE_LM}", "cv", matched,
            cv_frames_dataset, rasr_path=tools.RASR_PATH, device="cpu",
            corpus_key="train-other-960",
        )
        values = {
            "matched_per": free.per,
            "matched_del": free.deletion,
            "matched_ins": free.insertion,
            "matched_sub": free.substitution,
            "matched_hyp_ref": 1 - free.deletion + free.insertion,
        }
        if final:
            values.update(train.states_values(f"{name}_{label}", centroids, model_dir,
                                              cv_frames_dataset, train.NUM_STATES, p))
        return res, values

    def balance(mixtures):
        job = EmissionBalanceJob(
            frames=balance_frames,
            mixtures=mixtures,
            am_scale=train.AM_SCALE,
            lm_cost=lm_cost,
            lm_scale=train.LM_SCALE,
            transition_penalty=penalty,
        )
        return {
            "segment_gap": job.out_segment_gap,
            "boundary_payback": job.out_payback,
            "boundary_price": job.out_price,
            "payable_boundaries": job.out_payable,
        }

    passes_column = Column("passes", ("Passes", f"since {BRANCH_EPOCH}"),
                           lambda row: row.values.get("passes"), fmt="{:g}")
    update = relabel("epoch", "Update")
    step_columns = [
        statistic("mixture_kl_em_step", ("EM step", "KL [nats]"), fmt="{:.2e}"),
        statistic("mixture_kl_applied_step", ("Applied", "KL [nats]"), fmt="{:.2e}"),
        statistic("mixture_clipped_fraction", ("At floor", "[%]"), fmt="{:.1f}", scale=100),
    ]
    report = LatexTableReport(
        columns=[param("rule", header=("Update", "rule")), update, passes_column, "per", "del",
                 "ins", "sub", "matched_per", "matched_del", "matched_ins",
                 "matched_sub", "matched_hyp_ref"] + train.STATES_COLUMNS
                + ["posterior_entropy", "segment_duration_argmax", "boundary_rate",
                   "segment_gap", "boundary_payback", "payable_boundaries"],
        sort_by=["rule"],
        epochs=None,
        drop_empty_rows=True,
        caption=(
            f"{caption} Full-batch rows are the run's own epochs (one update per pass). "
            f"Decoded on mean-pooled cv at LM scale 1.0; the free-segmentation "
            f"columns decode cv frames with no boundaries given (loop "
            f"{train.FREE_SEG_LOOP}, LM scale {train.MATCHED_DECODE_LM}, a fixed "
            f"{int(100 * train.FREE_SEG_FRACTION)}\\% of cv); the training-topology "
            f"columns decode the same frames with S={train.NUM_STATES} states at loop "
            f"{p:.4f}, ts={train.TRANSITION_SCALE:g}, silence forbidden, at AM "
            f"{train.STATES_DECODE_AM:g}, each run's last update only."
        ),
    )
    progress_report = TextTableReport(
        columns=[param("rule"), update, passes_column, "posterior_entropy", "cluster_perplexity",
                 "segment_duration_argmax", "boundary_rate", "dead_clusters"]
                + step_columns,
        sort_by=["rule"],
        drop_empty_rows=True,
        title=(
            f"Per-update convergence from epoch {BRANCH_EPOCH} of the bonus-"
            f"{REFERENCE_FRACTION} arm: full-batch EM (one update per pass) "
            f"against {title} ({BATCHES_PER_EPOCH} updates per pass). A row is the job of "
            f"that update, measured with the previous update's model - on the whole corpus "
            f"for full-batch rows, on that step's quarter for online ones. The step columns "
            f"are the mean KL(new || previous table) over labels of the step EM proposed and "
            f"the one taken (about eta^2 apart while small), and the share of weights held at "
            f"the plain M-step's floor. An oscillating arm shows a growing EM step. "
            f"Reference at {BRANCH_EPOCH}: 61.3% PER; 160: 38.2%; 200: 11.8%."
        ),
    )
    recog_results = []

    # --- full-batch reference: gmm_weights/boundary_bonus's own epochs --------------------
    rule = {"rule": "full-batch"}
    ref_stats = clustering_statistics_per_epoch(
        reference.out_epoch_statistics, name=reference_name, epoch_offset=1,
        lexicon=lexicon)
    ref_progress = clustering_statistics_per_epoch(
        reference.out_epoch_statistics, name=reference_name, epoch_offset=0,
        lexicon=lexicon)
    for e in range(BRANCH_EPOCH + 1, reference_epochs + 1):
        progress_report.add_row(params=dict(rule), epoch=e, statistics=ref_progress,
                                values={"passes": e - BRANCH_EPOCH})
    for e in reference_decode_epochs:
        res, values = decode(reference_name, reference.out_models[e], f"ep-{e}",
                             final=e == reference_decode_epochs[-1])
        values.update(balance(reference.out_artifacts["mixtures"][e]))
        values["passes"] = e - BRANCH_EPOCH
        recog_results.append(res)
        report.add_row(result=res, params=dict(rule), epoch=e, statistics=ref_stats,
                       values=values)

    # --- online arms ---------------------------------------------------
    for eta in etas:
        name = (f"{reference_name}_branch-{BRANCH_EPOCH}"
                f"_online-b{BATCHES_PER_EPOCH}_ema-{EMA.alpha:g}"
                + ("" if eta == 1.0 else f"_relax-{eta:g}"))
        branch = chunked_clustering(
            num_epochs=passes,
            flavor=flavor(**branch_start, over_relaxation=eta),
            segments=ls100.out_segments,
            batches_per_epoch=BATCHES_PER_EPOCH,
            ema=EMA,
            num_chunks=NUM_CHUNKS,
            rqmt=EPOCH_RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
            **common,
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/statistics/{name}.json",
                           branch.out_statistics)
        # Keyed by update, as the reference's epochs are: step k recognizes with the
        # model of update BRANCH_EPOCH + k - 1 and produces update BRANCH_EPOCH + k.
        jobs = {BRANCH_EPOCH + k: job for k, job in enumerate(branch.jobs, start=1)}
        rule = {"rule": f"online B={BATCHES_PER_EPOCH}" + ("" if eta == 1.0 else f", eta={eta:g}")}
        step_statistics = {u: job.out_statistics for u, job in jobs.items()}
        stats = clustering_statistics_per_epoch(
            step_statistics, name=name, epoch_offset=1, lexicon=lexicon)
        progress = clustering_statistics_per_epoch(
            step_statistics, name=name, epoch_offset=0, lexicon=lexicon)
        for u in jobs:
            progress_report.add_row(
                params=dict(rule), epoch=u, statistics=progress,
                values={"passes": (u - BRANCH_EPOCH) / BATCHES_PER_EPOCH})
        for k in decode_steps:
            u = BRANCH_EPOCH + k
            res, values = decode(name, jobs[u].out_model, f"upd-{u}",
                                 final=k == decode_steps[-1])
            values.update(balance(jobs[u].artifact("mixtures")))
            values["passes"] = k / BATCHES_PER_EPOCH
            recog_results.append(res)
            report.add_row(result=res, params=dict(rule), epoch=u, statistics=stats,
                           values=values)

    recog_report = create_report(recog_results)
    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
        values=recog_report, required=recog_report, update_frequency=60,
    )
    text_report = report.as_text()
    text_report.register(
        f"guided_kmeans/{exp_dir}/report_{version}.txt",
        required=text_report, register_dependencies=False, update_frequency=60,
    )
    report.register(
        f"guided_kmeans/{exp_dir}/tex/report_{version}.tex",
        required=report, update_frequency=60,
    )
    progress_report.register(
        f"guided_kmeans/{exp_dir}/convergence_{version}.txt",
        required=progress_report, update_frequency=60,
    )


def run_online():
    run(
        ONLINE_EXP_DIR, [1.0], passes=ONLINE_PASSES,
        reference_epochs=161, last_reference_decode=160,
        title="online EM",
        caption=(
            f"Online EM against full-batch EM, by update: vq\\_gmm\\_tau\\_bonus's "
            f"bonus-{REFERENCE_FRACTION} arm (S={train.NUM_STATES}, segment codebook), "
            f"branched after epoch {BRANCH_EPOCH} into {BATCHES_PER_EPOCH} undamped "
            f"updates per pass over the corpus, each from its own fixed quarter."),
    )


def run_over_relaxed():
    run(
        OVER_RELAXED_EXP_DIR, OVER_RELAXATIONS, passes=OVER_RELAXED_PASSES,
        reference_epochs=200, last_reference_decode=200,
        title="over-relaxed online EM",
        caption=(
            f"Over-relaxed online EM against full-batch EM, by update: "
            f"vq\\_gmm\\_tau\\_bonus's bonus-{REFERENCE_FRACTION} arm (S="
            f"{train.NUM_STATES}, segment codebook), branched after epoch "
            f"{BRANCH_EPOCH} into {BATCHES_PER_EPOCH} undamped updates "
            f"per pass, each from its own fixed quarter, with the mixture M-step taken "
            f"eta times in log space; online EM at eta = 1 tracks the full-batch rows to "
            f"0.1 points."),
    )


def py():
    run_online()
    run_over_relaxed()

"""Pruned mode in training: the bonus-0.5 run continued with a beam (the op's SPEC.md 7.10).

The op's pruned mode (``BackoffFBSearch(prune_beam=)``) runs the forward-backward on the
states within a beam of each frame's best. Measured on this run's models
(``bench/report_pruning.md`` and ``bench/report_pruned.md`` in the op repo), a 12.5-nat
beam at AM 0.35 costs about 1% of the posteriors per frame, and on an L40S is 4.9x,
11.9x and 21.7x faster than exact mode at epochs 20, 100 and 200. The first epochs
gain nothing (the posterior there is nearly the LM prior), so a run starts exact and
branches into pruning.

**The arms.** vq_gmm_tau_bonus's bonus-0.5 segment-codebook arm (S=2, LM 1.0, am = ts =
0.35, loop 0.2061, uniform initial table, weights only, one EM update per epoch), rebuilt
argument for argument so that its epochs are that config's jobs. Two branches, each with
``prune_beam = PRUNED_BEAM`` and nothing else changed:

- after epoch 20 (the formation phase; 16% of the dense LM work at this beam), and
- after epoch 100 (the plateau; 4%),

for ``BRANCH_EPOCHS`` epochs each, against the run's own epochs 21-30 and 101-110.

**Reading.** The decodes at each branch's last epoch, against the run's at the same
epoch: the standard decode, and the training topology at ``bonus.STATES_DECODE_AM`` (the
decode rule for every new decode). Per epoch: posterior entropy, argmax durations,
boundary rate, and the support the beam kept (``pruned_survivors_per_frame``, and
``pruned_fallback_batches``: batches whose support did not fit the store and ran exact).
Pruned mode's log-likelihood is a lower bound on the exact one, so that column does not
compare across the two. The epoch jobs' run times give the hours per epoch.

Cost: an epoch of this run took ~30 GPU-h in exact mode, 16 chunks; at the measured
speed-ups the two branches together should take well under 100 GPU-h. Not launched.
"""

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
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

exp_dir = "vq_gmm_tau_pruned"
version = 1

#: The arm the branches start from, in vq_gmm_tau_bonus's terms.
REFERENCE_FRACTION = 0.5
REFERENCE_CODEBOOK = "segments"
#: Branch after these epochs' models.
BRANCH_EPOCHS_FROM = [20, 100]
#: Epochs per branch, unhashed: raising it resumes.
BRANCH_EPOCHS = 10
#: The beam, in nats of the AM-scaled scores (measured at AM 0.35). Hashed.
PRUNED_BEAM = 12.5
#: Unhashed operational settings, as vq_gmm_tau_bonus's epochs 1-60.
NUM_CHUNKS = bonus.NUM_CHUNKS
EPOCH_RQMT = bonus.EPOCH_RQMT


def run():
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    ls100 = frame_level_ls100()
    cv = silence_free_cv_features()
    centroids = COLLEAGUE_CENTROIDS_K512
    train_config = bonus._recog_config(bonus.LM_SCALE, 0.0, 1.0, use_fb=True)
    decode_config_rasr = bonus._recog_config(1.0, 0.0, None, use_fb=False)

    lam = bonus.bonus_lambda(REFERENCE_FRACTION)
    p = bonus.loop_for_lambda(lam, bonus.TRANSITION_SCALE)

    def flavor(mixtures, prune_beam=None):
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
            backoff_fb=BackoffFBSearch(
                backoff_fb_root=tools.BACKOFF_FB,
                arpa_path=phonetic_lm_dict[bonus.LM_ORDER],
                lexicon=fb_lexicon,
                lm_scale=bonus.LM_SCALE,
                emission_scale=1.0,
                loop_probability=p,
                silence_loop_probability=None,
                transition_scale=bonus.TRANSITION_SCALE,
                num_states=bonus.NUM_STATES,
                apply_sentence_end=True,
                batch_size=bonus.BATCH_SIZE,
                max_frames=bonus.MAX_FRAMES,
                checkpoint_interval=-1,
                storage_dtype="float32",
                prune_beam=prune_beam,
            ),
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

    # --- the reference: vq_gmm_tau_bonus's run, argument for argument -------------
    global_cov = GlobalCovarianceJob(ls100.out_features).out_cov
    base_covs = DuplicateCovsJob(global_cov, bonus.NUM_CODEWORDS).out_covs
    covs = ScaleCovsJob(base_covs, bonus.TAU).out_covs
    init_table = NormalTableJob(
        bonus.NUM_LABELS, bonus.NUM_CODEWORDS, sigma=bonus.INIT_SIGMA, seed=bonus.SEED
    ).out_table
    reference_name = (
        f"weights_tau-{bonus.TAU}_s-{bonus.NUM_STATES}_bonus-{REFERENCE_FRACTION}"
        f"_loop-{round(p, 4)}_ts-{bonus.TRANSITION_SCALE}_lm-{bonus.LM_SCALE}"
        f"_am-{bonus.AM_SCALE}_init-uniform_cb-{REFERENCE_CODEBOOK}")
    reference_epochs, reference_chunks = bonus.LONG_ARMS[(REFERENCE_FRACTION, REFERENCE_CODEBOOK)]
    last_needed = max(BRANCH_EPOCHS_FROM) + BRANCH_EPOCHS
    assert last_needed <= reference_epochs
    reference = chunked_clustering(
        num_epochs=last_needed,
        flavor=flavor(init_table),
        num_chunks=reference_chunks,
        rqmt=bonus.EPOCH_RQMT,
        alias_prefix=f"guided_kmeans/{bonus.exp_dir}/{reference_name}",
        **common,
    )

    # --- decodes: the standard one, and the training topology at STATES_DECODE_AM ---
    cv_dataset = DatasetConfig(
        audio_hdf_path=cv.out_features,
        sampling_method=SegmentFile(cv.out_segments),
        precomputed=True,
    )
    cv_frames_dataset = bonus.free_seg_dataset()

    def decode(name, model_dir, epoch):
        dc = DecodeConfig(
            centroids=centroids,
            model_dir=model_dir,
            recog_rasr_config=decode_config_rasr,
            distance_scale=bonus.BASE_DECODE_SCALE,
            write_frame_labels=True,
            num_workers=bonus.DECODE_WORKERS,
        )
        decode_name = f"{name}_ep-{epoch}_ds-{bonus.BASE_DECODE_SCALE}"
        res = decode_and_score(
            decode_name, "cv", dc, cv_dataset,
            rasr_path=tools.RASR_PATH, device="cpu",
            corpus_key="train-other-960",
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{decode_name}_per", res.per)
        values = bonus.states_values(f"{name}_ep-{epoch}", centroids, model_dir,
                                     cv_frames_dataset, bonus.NUM_STATES, p)
        return res, values

    # --- reports ----------------------------------------------------------------------
    run_columns = [param("search", header=("Search",)), param("branch", header=("From", "epoch"))]
    pruned_columns = [
        statistic("pruned_survivors_per_frame", ("Pruned", "surv./frame"), fmt="{:.0f}"),
        statistic("pruned_fallback_batches", ("Exact", "fallbacks"), fmt="{:g}"),
    ]
    report = LatexTableReport(
        columns=run_columns + ["epoch", "per", "del", "ins", "sub"] + bonus.STATES_COLUMNS
                + ["posterior_entropy", "segment_duration_argmax", "boundary_rate"],
        sort_by=["branch", "search"],
        epochs=None,
        drop_empty_rows=True,
        caption=(
            f"Pruned mode in training: vq\\_gmm\\_tau\\_bonus's bonus-{REFERENCE_FRACTION} "
            f"segment-codebook arm (S={bonus.NUM_STATES}, LM {bonus.LM_SCALE}, "
            f"am=ts={bonus.AM_SCALE}, loop {p:.4f}) continued after epochs "
            f"{' and '.join(str(e) for e in BRANCH_EPOCHS_FROM)} with a "
            f"{PRUNED_BEAM:g}-nat beam, against the run's own epochs. The standard decode "
            f"at LM scale 1.0 on mean-pooled cv; the training-topology columns at AM "
            f"{bonus.STATES_DECODE_AM:g}."
        ),
    )
    progress_report = TextTableReport(
        columns=run_columns + ["epoch", "posterior_entropy", "segment_duration_argmax",
                               "boundary_rate", "dead_clusters"] + pruned_columns,
        sort_by=["branch", "search"],
        drop_empty_rows=True,
        title=(
            f"Per-epoch convergence, exact against pruned (beam {PRUNED_BEAM:g}). A row is "
            f"the epoch job, which recognizes with the previous epoch's model. Pruned "
            f"surv./frame is the mean support the beam kept, of NQ = 1,864,918 states; "
            f"exact fallbacks are batches whose support did not fit the store."
        ),
    )
    recog_results = []

    def add_rows(params, name, models, epoch_statistics, branch_from):
        stats = clustering_statistics_per_epoch(
            epoch_statistics, name=name, epoch_offset=1, lexicon=lexicon)
        progress = clustering_statistics_per_epoch(
            epoch_statistics, name=name, epoch_offset=0, lexicon=lexicon)
        for e in sorted(epoch_statistics):
            if branch_from < e <= branch_from + BRANCH_EPOCHS:
                progress_report.add_row(params=dict(params), epoch=e, statistics=progress)
        e = branch_from + BRANCH_EPOCHS
        res, values = decode(name, models[e], e)
        recog_results.append(res)
        report.add_row(result=res, params=dict(params), epoch=e, statistics=stats,
                       values=values)

    reference_models = {int(e): path for e, path in reference.out_models.items()}
    reference_statistics = {int(e): path for e, path in reference.out_epoch_statistics.items()}
    for branch_from in BRANCH_EPOCHS_FROM:
        add_rows({"search": "exact", "branch": branch_from}, reference_name,
                 reference_models, reference_statistics, branch_from)
        name = f"{reference_name}_branch-{branch_from}_pruned-beam-{PRUNED_BEAM:g}"
        branch = chunked_clustering(
            num_epochs=BRANCH_EPOCHS,
            flavor=flavor(reference.out_artifacts["mixtures"][branch_from],
                          prune_beam=PRUNED_BEAM),
            num_chunks=NUM_CHUNKS,
            rqmt=EPOCH_RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
            **common,
        )
        # The branch counts its epochs from 1; the rows use the run's numbering.
        models = {branch_from + int(e): path for e, path in branch.out_models.items()}
        epoch_statistics = {branch_from + int(e): path
                            for e, path in branch.out_epoch_statistics.items()}
        add_rows({"search": f"pruned, beam {PRUNED_BEAM:g}", "branch": branch_from}, name,
                 models, epoch_statistics, branch_from)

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


def py():
    run()

"""S=3 from scratch, online EM, at the calibrated loop probability.

``docs/free_segmentation/findings_and_directions.md`` §6.10 and §7 (item 3).

The 0.5 arm of ``gmm_weights/boundary_bonus`` (S=2) converged at 11.8% PER (epoch 200). This is
the same run with three states per phoneme instead of two, and nothing else changed
that can be avoided: exactly uniform table, frozen segment codebook, tied states,
5-gram at LM scale 1.0, am = ts = 0.35, silence-free ls-100h frames.

**The loop probability comes from ``gmm_weights/bonus_calibration``.** One E-step of the
0.5 arm's models with S=3 at seven bonuses showed the posterior duration landing on
the generative mean ``S / (1 - p)`` (ratio 0.97-1.09, where S=2's is ~1.25), and put
the 0.5 arm's own 4.05 frames between a bonus of 1.8 (epoch-20 model) and 2.15
(epoch-160 model). At 2.0 - 3.776 nats per phoneme, twice the LM's cost - the two
models give 3.94 and 4.10. Read against S=2's own one-step numbers, whose runs are
known (0.25: 4.22-4.30 -> plateau; 0.5: 4.05 -> converged; 0.75: 3.82-3.90 -> slower),
1.5 (4.23-4.31) sits in the plateau regime and 3.0 (3.54-3.77) beyond the slow one.
2.0 errs on the short side, which in the S=2 sweep cost speed, while the long side
cost the run.

**Online EM, B=4, undamped.** ``gmm_weights/online_updates`` showed it tracking the full-batch
run update for update from epoch 100 through the takeoff (60.5 / 58.1 / 54.2 against
60.6 / 58.2 / 54.2 at updates 105 / 120 / 135), at a quarter of the compute per
update. It has not been checked from a uniform start, where the classes form, so a
second arm runs S=2 the same way for the first 40 updates: if it tracks the
full-batch 0.5 arm there too, S=3 can be read against that arm's epochs 1-200 by
update throughout.

Rows are by update for all three: the full-batch S=2 reference (its epoch e is
update e; all finished), the S=2 online control and the S=3 run.

Cost: an S=3 pass is ~1.3x an S=2 one by the calibration's task times, ~45 GPU-h;
200 updates are 50 passes, ~2,200 GPU-h, ~4-5 days at 24 chunks a step. S=3 runs at
the bonus run's priority on all four GPU partitions: the 0.5 arm has finished, and
this is the main run now. The control (~330 GPU-h) runs behind the side runs (see
``ARMS``).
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
    loop_probability as loop_probability_column,
    param,
    relabel,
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

exp_dir = "vq_gmm_tau_s3"
version = 1

#: The full-batch reference, in gmm_weights/boundary_bonus's terms. Finished at 200.
REFERENCE_FRACTION = 0.5
REFERENCE_CODEBOOK = "segments"
REFERENCE_EPOCHS = 200

#: The bonus run's own: all four GPU partitions, no nice.
MAIN_RQMT = train.EPOCH_RQMT
#: Was the side runs' gpu_11gb at ``--nice=1600`` (gmm_weights/online_updates,
#: gmm_weights/detector_boundaries). Since 2026-11-04 it has no nice and gpu_24gb is added: the main arm
#: finished at 70, the nice left every task at priority 1, below the backfill depth,
#: and nothing started for 8 h (see gmm_weights/am_scale's ``RQMT``).
SIDE_RQMT = dict(train.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb,gpu_24gb"])

ARMS = [
    ("S=3 online", 3, 2.0, 70, 24, train.S3_MAX_FRAMES, MAIN_RQMT),
    ("S=2 online", 2, REFERENCE_FRACTION, 10, 8, train.MAX_FRAMES, SIDE_RQMT),
    ("S=3 online", 3, 1.5, 25, 16, train.S3_MAX_FRAMES, SIDE_RQMT),
    ("S=3 online", 3, 2.5, 50, 16, train.S3_MAX_FRAMES, SIDE_RQMT),
    ("S=3 online", 3, 3.0, 25, 16, train.S3_MAX_FRAMES, MAIN_RQMT),
    ("S=3 online", 3, 3.5, 25, 16, train.S3_MAX_FRAMES, MAIN_RQMT),
]
BATCHES_PER_EPOCH = 4
#: Undamped, as gmm_weights/online_updates.
EMA = EMAConfig(alpha=0.0)
#: Every five updates, as the reference decodes.
DECODE_EVERY = 5


def run():
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    ls100 = train.frame_level_ls100()
    cv = silence_free_cv_features()

    # Everything up to the reference run is gmm_weights/boundary_bonus's, argument for
    # argument, so that the reference's epochs are that config's jobs.
    global_cov = GlobalCovarianceJob(ls100.out_features).out_cov
    base_covs = DuplicateCovsJob(global_cov, train.NUM_CODEWORDS).out_covs
    covs = ScaleCovsJob(base_covs, train.TAU).out_covs
    init_table = NormalTableJob(
        train.NUM_LABELS, train.NUM_CODEWORDS, sigma=train.INIT_SIGMA, seed=train.SEED
    ).out_table
    centroids = COLLEAGUE_CENTROIDS_K512
    train_config = train.recog_config(train.LM_SCALE, 0.0, 1.0, use_fb=True)
    decode_config_rasr = train.recog_config(1.0, 0.0, None, use_fb=False)

    def search(num_states, loop_probability, max_frames):
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=phonetic_lm_dict[train.LM_ORDER],
            lexicon=fb_lexicon,
            lm_scale=train.LM_SCALE,
            emission_scale=1.0,
            loop_probability=loop_probability,
            silence_loop_probability=None,
            transition_scale=train.TRANSITION_SCALE,
            num_states=num_states,
            apply_sentence_end=True,
            batch_size=train.BATCH_SIZE,
            max_frames=max_frames,
            checkpoint_interval=-1,
            storage_dtype="float32",
        )

    def flavor(backoff_fb):
        return mixture_flavor(
            centroids=centroids,
            covs=covs,
            mixtures=init_table,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=train.NUM_LABELS,
            distance_scale=train.AM_SCALE,
            use_forward_backward=True,
            update_densities=False,
            update_covariances=None,
            mixture_floor=1e-2,
            num_workers=train.NUM_WORKERS,
            backoff_fb=backoff_fb,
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

    reference_lam = train.bonus_lambda(REFERENCE_FRACTION)
    reference_p = train.loop_for_lambda(reference_lam, train.TRANSITION_SCALE)
    reference_name = (
        f"weights_tau-{train.TAU}_s-{train.NUM_STATES}_bonus-{REFERENCE_FRACTION}"
        f"_loop-{round(reference_p, 4)}_ts-{train.TRANSITION_SCALE}_lm-{train.LM_SCALE}"
        f"_am-{train.AM_SCALE}_init-uniform_cb-{REFERENCE_CODEBOOK}")
    reference_epochs_total, reference_chunks = bonus.LONG_ARMS[
        (REFERENCE_FRACTION, REFERENCE_CODEBOOK)]
    assert REFERENCE_EPOCHS <= reference_epochs_total
    reference = chunked_clustering(
        num_epochs=REFERENCE_EPOCHS,
        flavor=flavor(search(train.NUM_STATES, reference_p, train.MAX_FRAMES)),
        num_chunks=reference_chunks,
        rqmt=train.EPOCH_RQMT,
        alias_prefix=f"guided_kmeans/{bonus.exp_dir}/{reference_name}",
        **common,
    )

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

    def decode(name, model_dir, label, num_states, loop_prob, final):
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
                                              cv_frames_dataset, num_states, loop_prob))
        return res, values

    def balance(mixtures, num_states, p):
        job = EmissionBalanceJob(
            frames=balance_frames,
            mixtures=mixtures,
            am_scale=train.AM_SCALE,
            lm_cost=lm_cost,
            lm_scale=train.LM_SCALE,
            transition_penalty=transition_boundary_penalty(
                num_states, p, train.TRANSITION_SCALE),
        )
        return {
            "segment_gap": job.out_segment_gap,
            "boundary_payback": job.out_payback,
            "boundary_price": job.out_price,
            "payable_boundaries": job.out_payable,
        }

    passes = Column("passes", ("Corpus", "passes"),
                    lambda row: row.values.get("passes"), fmt="{:g}")
    update = relabel("epoch", "Update")
    arm_columns = [
        param("run", header=("Run",)),
        param("states", header=("HMM", "states")),
        param("bonus", header=("Bonus", "frac."), fmt="{:g}"),
        loop_probability_column("lambda", train.TRANSITION_SCALE),
    ]
    balance_columns = ["segment_gap", "boundary_payback", "boundary_price",
                       "payable_boundaries"]
    report = LatexTableReport(
        columns=arm_columns + [update, passes, "per", "del", "ins", "sub", "matched_per",
                               "matched_del", "matched_ins", "matched_sub",
                               "matched_hyp_ref"] + train.STATES_COLUMNS
                + ["posterior_entropy", "segment_duration_argmax", "boundary_rate"]
                + balance_columns,
        sort_by=["states", "bonus", "run"],
        epochs=None,
        drop_empty_rows=True,
        caption=(
            f"Three HMM states per phoneme against two, free segmentation on "
            f"silence-free ls-100h frames, LM scale {train.LM_SCALE}, am=ts="
            f"{train.AM_SCALE}, exactly uniform initial table, segment codebook, tied "
            f"states. The S=3 bonus is twice the LM's {train.LM_PHONEME_COST}-nat "
            f"phoneme cost, calibrated so that its posterior duration matches the S=2 "
            f"bonus-{REFERENCE_FRACTION} arm's. Rows by update: the full-batch S=2 run "
            f"(one update per pass) against online EM ({BATCHES_PER_EPOCH} undamped "
            f"updates per pass). Decoded on mean-pooled cv at LM scale 1.0; the "
            f"free-segmentation columns decode cv frames with no boundaries given "
            f"(loop {train.FREE_SEG_LOOP}, LM scale {train.MATCHED_DECODE_LM}, a fixed "
            f"{int(100 * train.FREE_SEG_FRACTION)}\\% of cv); the training-topology "
            f"columns decode the same frames with each run's own S and loop probability "
            f"at ts={train.TRANSITION_SCALE:g}, silence forbidden, at AM "
            f"{train.STATES_DECODE_AM:g}, each run's last update only."
        ),
    )
    progress_report = TextTableReport(
        columns=arm_columns + [update, passes, "posterior_entropy", "cluster_perplexity",
                               "segment_duration_argmax", "boundary_rate",
                               "dead_clusters"],
        sort_by=["states", "bonus", "run"],
        drop_empty_rows=True,
        title=(
            f"Per-update convergence, S=3 against S=2 (bonus-{REFERENCE_FRACTION} arm). "
            f"A row is the job of that update, measured with the previous update's "
            f"model - on the whole corpus for the full-batch rows, on that step's "
            f"quarter for the online ones. Watch the argmax duration against the "
            f"calibration's 3.94 (epoch-20 model) / 4.10 (epoch-160 model) and the "
            f"S=2 run's 4.03-4.13; the alignment has 3.99."
        ),
    )
    recog_results = []

    # --- full-batch S=2 reference: gmm_weights/boundary_bonus's own epochs ----------------
    params = {"run": "S=2 full-batch", "states": train.NUM_STATES,
              "bonus": REFERENCE_FRACTION, "lambda": reference_lam}
    ref_stats = clustering_statistics_per_epoch(
        reference.out_epoch_statistics, name=reference_name, epoch_offset=1,
        lexicon=lexicon)
    ref_progress = clustering_statistics_per_epoch(
        reference.out_epoch_statistics, name=reference_name, epoch_offset=0,
        lexicon=lexicon)
    for e in range(1, REFERENCE_EPOCHS + 1):
        progress_report.add_row(params=dict(params), epoch=e, statistics=ref_progress,
                                values={"passes": e})
    reference_decodes = list(range(DECODE_EVERY, REFERENCE_EPOCHS + 1, DECODE_EVERY))
    for e in reference_decodes:
        res, values = decode(reference_name, reference.out_models[e], f"ep-{e}",
                             train.NUM_STATES, reference_p, final=e == reference_decodes[-1])
        values.update(balance(reference.out_artifacts["mixtures"][e], train.NUM_STATES,
                              reference_p))
        values["passes"] = e
        recog_results.append(res)
        report.add_row(result=res, params=dict(params), epoch=e, statistics=ref_stats,
                       values=values)

    # --- online arms from scratch --------------------------------------------------
    for label, num_states, fraction, num_passes, num_chunks, max_frames, rqmt in ARMS:
        lam = train.bonus_lambda(fraction, num_states)
        p = train.loop_for_lambda(lam, train.TRANSITION_SCALE)
        name = (f"weights_tau-{train.TAU}_s-{num_states}_bonus-{fraction}_loop-{round(p, 4)}"
                f"_ts-{train.TRANSITION_SCALE}_lm-{train.LM_SCALE}_am-{train.AM_SCALE}"
                f"_init-uniform_cb-{REFERENCE_CODEBOOK}_online-b{BATCHES_PER_EPOCH}"
                f"_ema-{EMA.alpha:g}")
        result = chunked_clustering(
            num_epochs=num_passes,
            flavor=flavor(search(num_states, p, max_frames)),
            segments=ls100.out_segments,
            batches_per_epoch=BATCHES_PER_EPOCH,
            ema=EMA,
            num_chunks=num_chunks,
            rqmt=rqmt,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
            **common,
        )
        # Step k recognizes with the model of update k - 1 and produces update k.
        jobs = {k: job for k, job in enumerate(result.jobs, start=1)}
        params = {"run": label, "states": num_states, "bonus": fraction, "lambda": lam}
        statistics = {k: job.out_statistics for k, job in jobs.items()}
        stats = clustering_statistics_per_epoch(
            statistics, name=name, epoch_offset=1, lexicon=lexicon)
        progress = clustering_statistics_per_epoch(
            statistics, name=name, epoch_offset=0, lexicon=lexicon)
        for k in jobs:
            progress_report.add_row(params=dict(params), epoch=k, statistics=progress,
                                    values={"passes": k / BATCHES_PER_EPOCH})
        steps = list(range(DECODE_EVERY, len(jobs) + 1, DECODE_EVERY))
        for k in steps:
            job = jobs[k]
            res, values = decode(name, job.out_model, f"upd-{k}", num_states, p,
                                 final=k == steps[-1])
            values.update(balance(job.artifact("mixtures"), num_states, p))
            values["passes"] = k / BATCHES_PER_EPOCH
            recog_results.append(res)
            report.add_row(result=res, params=dict(params), epoch=k, statistics=stats,
                           values=values)
        tk.register_output(f"guided_kmeans/{exp_dir}/statistics/{name}.json",
                           result.out_statistics)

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

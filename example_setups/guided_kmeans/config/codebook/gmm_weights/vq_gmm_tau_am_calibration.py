"""Calibrating the bonus against the training AM scale, one E-step per setting.

``docs/free_segmentation/findings_and_directions.md`` §6.14 and §7 (item 5).

``vq_gmm_tau_am`` changes the training AM scale and keeps the bonus at 0.5 of the
LM's phoneme cost. The decode grid supports that for the converged model: the best
bonus is 0.5 at every decode scale from 0.25 to 0.5. Training is a different matter.
There the bonus acts through where the *posterior* phoneme duration settles, and the
run that took off is the one whose duration sat at ~4.0-4.1 frames (§6.10). Part of
what stretches the posterior duration past the topology's prior is the LM's
per-phoneme cost. A higher AM scale weakens the LM's pull relative to the acoustics,
so at a fixed bonus the durations should shorten, and the bonus that holds ~4.05
should fall as the scale rises. With sharp posteriors this effect should be small,
and with soft ones larger. So it matters most for an AM schedule, which switches
while the posteriors are still soft.

**One E-step per setting, on a trained model** (``vq_gmm_tau_s3_calibration``'s
method). The bonus-0.5 arm's model recognizes a fixed 2% of the silence-free
ls-100h frames at each (AM scale, bonus), and the epoch job's statistics give the
argmax duration, boundary rate and entropy. Three models, one per use:

* epoch 20: the formation window has just closed; a schedule's earliest switch;
* epoch 100: the plateau; the first schedule branch (§6.14, step 1);
* epoch 200: converged; ``vq_gmm_tau_am``'s branch point.

**The AM 0.35 rows check the method.** At bonus 0.5 they must reproduce the run's
own full-corpus durations with the same model: 4.04 (model 20), 4.12 (model 100),
3.98 (model 199, the last pass). At epoch 20 these rows are
``vq_gmm_tau_s3_calibration``'s S=2 jobs (4.05).

**Reading it.** A one-step number is the response of a model *not* trained at that
setting, and a run amplifies the topology's push 2-3x (§6.10). The S=2 0.25 / 0.75
arms deviated from 4.05 by about +/-0.2 frames in one step; one stalled, the other
was slow. Hence the rule:

* bonus 0.5 within ~+/-0.1 frames of the AM 0.35 row at a scale: keep it there;
* otherwise interpolate the bonus that lands there, and give it its own training
  arm next to the 0.5 one.

Entropy shows the temperature side of the scale directly, so read it across scales
too. Log-likelihoods are in scaled units and left out.

Cost: an S=2 E-step on 2% of the corpus takes well under 1 GPU-h with startup. 27
settings, 3 of them finished in ``vq_gmm_tau_s3_calibration``: ~15-20 GPU-h, on
gpu_11gb at the lowest priority.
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
from i6_core.corpus.segments import ShuffleAndSplitSegmentsJob
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    TextTableReport,
    clustering_statistics_per_epoch,
    loop_probability as loop_probability_column,
    param,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_lm import (
    frame_level_ls100,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_am as am
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_s3_calibration as s3_calibration

exp_dir = "vq_gmm_tau_am_calibration"
version = 1

#: The arm whose models are calibrated on, in vq_gmm_tau_bonus's terms.
REFERENCE_FRACTION = 0.5
REFERENCE_CODEBOOK = "segments"
#: Models after these epochs. The reference chain is rebuilt only up to the last,
#: and all 200 are finished, so this config never submits the bonus run's epochs.
MODEL_EPOCHS = [20, 100, 200]

#: vq_gmm_tau_am's training scales, the control first.
AM_SCALES = am.TRAIN_AM_SCALES
#: The S=2 bonus arms' own settings, as in vq_gmm_tau_s3_calibration.
FRACTIONS = [0.25, 0.5, 0.75]

#: The same fixed split as vq_gmm_tau_s3_calibration, so the rows compare with its.
CALIBRATION_FRACTION = s3_calibration.CALIBRATION_FRACTION

#: Unhashed. Two tasks of ~280 sequences each.
NUM_CHUNKS = 2
#: As vq_gmm_tau_online: gpu_11gb only, behind every other pending GPU job.
EPOCH_RQMT = dict(bonus.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb", "--nice=1600"])


def run():
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    ls100 = frame_level_ls100()

    # The reference chain is vq_gmm_tau_bonus's, argument for argument, so that
    # its epochs are that config's finished jobs.
    global_cov = GlobalCovarianceJob(ls100.out_features).out_cov
    base_covs = DuplicateCovsJob(global_cov, bonus.NUM_CODEWORDS).out_covs
    covs = ScaleCovsJob(base_covs, bonus.TAU).out_covs
    init_table = NormalTableJob(
        bonus.NUM_LABELS, bonus.NUM_CODEWORDS, sigma=bonus.INIT_SIGMA, seed=bonus.SEED
    ).out_table
    train_config = bonus._recog_config(bonus.LM_SCALE, 0.0, 1.0, use_fb=True)

    def search(loop_probability):
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=phonetic_lm_dict[bonus.LM_ORDER],
            lexicon=fb_lexicon,
            lm_scale=bonus.LM_SCALE,
            emission_scale=1.0,
            loop_probability=loop_probability,
            silence_loop_probability=None,
            transition_scale=bonus.TRANSITION_SCALE,
            num_states=bonus.NUM_STATES,
            apply_sentence_end=True,
            batch_size=bonus.BATCH_SIZE,
            max_frames=bonus.MAX_FRAMES,
            checkpoint_interval=-1,
            storage_dtype="float32",
        )

    def flavor(centroids, covs, mixtures, backoff_fb, am_scale):
        return mixture_flavor(
            centroids=centroids,
            covs=covs,
            mixtures=mixtures,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=bonus.NUM_LABELS,
            distance_scale=am_scale,
            use_forward_backward=True,
            update_densities=False,
            update_covariances=None,
            mixture_floor=1e-2,
            num_workers=bonus.NUM_WORKERS,
            backoff_fb=backoff_fb,
        )

    common = dict(
        features_hdf=ls100.out_features,
        recognition_config=train_config,
        lexicon=lexicon,
        num_clusters=bonus.NUM_LABELS,
        use_forward_backward=True,
        rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
        num_workers=bonus.NUM_WORKERS,
        parent_threads=bonus.PARENT_THREADS,
    )

    reference_lam = bonus.bonus_lambda(REFERENCE_FRACTION)
    reference_p = bonus.loop_for_lambda(reference_lam, bonus.TRANSITION_SCALE)
    reference_name = (
        f"weights_tau-{bonus.TAU}_s-{bonus.NUM_STATES}_bonus-{REFERENCE_FRACTION}"
        f"_loop-{round(reference_p, 4)}_ts-{bonus.TRANSITION_SCALE}_lm-{bonus.LM_SCALE}"
        f"_am-{bonus.AM_SCALE}_init-uniform_cb-{REFERENCE_CODEBOOK}")
    reference_epochs_total, reference_chunks = bonus.LONG_ARMS[
        (REFERENCE_FRACTION, REFERENCE_CODEBOOK)]
    assert max(MODEL_EPOCHS) <= reference_epochs_total
    reference = chunked_clustering(
        num_epochs=max(MODEL_EPOCHS),
        flavor=flavor(COLLEAGUE_CENTROIDS_K512, covs, init_table, search(reference_p),
                      bonus.AM_SCALE),
        distance_scale=bonus.AM_SCALE,
        num_chunks=reference_chunks,
        rqmt=bonus.EPOCH_RQMT,
        alias_prefix=f"guided_kmeans/{bonus.exp_dir}/{reference_name}",
        **common,
    )

    calibration_segments = ShuffleAndSplitSegmentsJob(
        ls100.out_segments,
        split={"calibration": CALIBRATION_FRACTION, "rest": 1.0 - CALIBRATION_FRACTION},
    ).out_segments["calibration"]

    report = TextTableReport(
        columns=[param("model", header=("Model", "epoch")),
                 param("am", header=("AM", "scale"), fmt="{:g}"),
                 param("bonus", header=("Bonus", "frac."), fmt="{:g}"),
                 loop_probability_column("lambda", bonus.TRANSITION_SCALE),
                 "segment_duration_argmax", "boundary_rate", "posterior_entropy"],
        sort_by=["model", "am", "bonus"],
        drop_empty_rows=True,
        title=(
            f"Bonus against training AM scale: one E-step of vq_gmm_tau_bonus's bonus-"
            f"{REFERENCE_FRACTION} arm (S={bonus.NUM_STATES}, segment codebook, trained at "
            f"AM {bonus.AM_SCALE}) after epochs {', '.join(map(str, MODEL_EPOCHS))}, on a "
            f"fixed {CALIBRATION_FRACTION:.0%} of silence-free ls-100h, LM "
            f"{bonus.LM_SCALE}, ts={bonus.TRANSITION_SCALE:g}. Bonus = share of the LM's "
            f"{bonus.LM_PHONEME_COST}-nat phoneme cost paid back. The run's own argmax "
            f"durations on the full corpus with the same models: 4.04 (model 20), 4.12 "
            f"(100), 3.98 (199); the AM {bonus.AM_SCALE} / bonus {REFERENCE_FRACTION} rows "
            f"must reproduce them. Keep bonus {REFERENCE_FRACTION} at a scale if it lands "
            f"within ~0.1 frames of that row; the 0.25 / 0.75 arms' one-step offsets were "
            f"~0.2, and a run amplifies them 2-3x."
        ),
    )

    for model_epoch in MODEL_EPOCHS:
        for am_scale in AM_SCALES:
            for fraction in FRACTIONS:
                lam = bonus.bonus_lambda(fraction)
                p = bonus.loop_for_lambda(lam, bonus.TRANSITION_SCALE)
                name = (f"{reference_name}_model-ep{model_epoch}_s-{bonus.NUM_STATES}"
                        f"_bonus-{fraction}_loop-{round(p, 4)}_am-{am_scale:g}")
                calibration = chunked_clustering(
                    num_epochs=1,
                    flavor=flavor(
                        reference.out_artifacts["centroids"][model_epoch],
                        reference.out_artifacts["covs"][model_epoch],
                        reference.out_artifacts["mixtures"][model_epoch],
                        search(p),
                        am_scale,
                    ),
                    distance_scale=am_scale,
                    segments=calibration_segments,
                    num_chunks=NUM_CHUNKS,
                    rqmt=EPOCH_RQMT,
                    alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
                    **common,
                )
                statistics = clustering_statistics_per_epoch(
                    calibration.out_epoch_statistics, name=name, epoch_offset=0,
                    lexicon=lexicon)
                report.add_row(
                    params={"model": model_epoch, "am": am_scale, "bonus": fraction,
                            "lambda": lam},
                    epoch=1,
                    statistics=statistics,
                )

    report.register(
        f"guided_kmeans/{exp_dir}/calibration_{version}.txt",
        required=report, update_frequency=60,
    )


def py():
    run()

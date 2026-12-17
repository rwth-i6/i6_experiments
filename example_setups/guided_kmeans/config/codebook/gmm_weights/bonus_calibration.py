"""Which bonus gives the right phoneme duration? One E-step per setting on trained models.

What decides a free-segmentation run is where its *posterior* phoneme duration settles:
the bonus-0.5 arm of ``gmm_weights/boundary_bonus`` lands at 4.04-4.13 frames against the
alignment's 3.99 and is the one that took off; longer (0.25: 4.61, control: 5.1) plateaus,
shorter (0.75: 3.74) is slower. This measures the duration a setting leads to without
training it: the 0.5 arm's model recognizes a fixed 2% of the silence-free ls-100h frames
(~560 sequences), and the epoch job's statistics give the argmax duration, boundary rate
and entropy. Two grids:

* ``run_three_states`` (output folder ``vq_gmm_tau_s3_calibration``): S = 3 over bonuses,
  before an S = 3 run. Matching the per-phoneme bonus would give 0.94 nats, matching the
  duration ~7.7. Epoch 20 (durations just settled, 78% PER) and epoch 160 (38%).
* ``run_am_scales`` (output folder ``vq_gmm_tau_am_calibration``): S = 2 over training AM
  scales and bonuses, for ``gmm_weights/am_scale``. A higher AM scale weakens the LM's pull
  relative to the acoustics, so the bonus that holds ~4.05 frames should fall as it rises.
  Epoch 20 (earliest switch of a schedule), 100 (the plateau) and 200 (converged).

**Reading it.** The S = 2, AM 0.35 rows check the method: at bonus 0.5 they must reproduce
what the run measured on the full corpus with the same model (4.04 after epochs 20 and
160, 4.12 after 100, 3.98 after 199). At 0.25 / 0.75 they are the response of a model *not*
trained there; the arms themselves settled at 4.48 / 3.88 (epoch 21) and 4.61 / 3.74
(epoch 56), so a run amplifies the one-step push 2-3x. For the AM scales: keep bonus 0.5
where it lands within ~0.1 frames of the AM 0.35 row, otherwise interpolate the bonus that
does and give it its own arm.

Bonuses are fractions of the LM's 1.888-nat phoneme cost; per state the topology then
charges ``lambda = -fraction * 1.888 / S`` at ts = 0.35.
"""

import math

from i6_core.corpus.segments import ShuffleAndSplitSegmentsJob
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
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    Column,
    TextTableReport,
    clustering_statistics_per_epoch,
    loop_probability as loop_probability_column,
    param,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup import gmm_weights_training as train
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import boundary_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import am_scale as am

STATES_EXP_DIR = "vq_gmm_tau_s3_calibration"
AM_EXP_DIR = "vq_gmm_tau_am_calibration"
version = 1

#: The arm whose models are calibrated on, in ``boundary_bonus``'s terms. All its 200
#: epochs are finished, so this config never submits one of them.
REFERENCE_FRACTION = 0.5
REFERENCE_CODEBOOK = "segments"
REFERENCE_EPOCHS = 200

#: ``run_three_states``: models after these epochs and ``{S: bonus fractions}``. S=2 at
#: the bonus arms' own settings (the check); S=3 from the per-phoneme-matched 0.5 up to
#: past the duration-matched estimate (~4).
STATES_MODEL_EPOCHS = [20, 160]
STATES_FRACTIONS = {
    2: [0.25, 0.5, 0.75],
    3: [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0],
}
#: ``run_am_scales``, at S=2.
AM_MODEL_EPOCHS = [20, 100, 200]
AM_SCALES = am.TRAIN_AM_SCALES
AM_FRACTIONS = [0.25, 0.5, 0.75]

#: Share of the silence-free ls-100h sequences recognized, fixed by the split's
#: seed so every setting sees the same ones.
CALIBRATION_FRACTION = 0.02

#: Unhashed. Two tasks of ~280 sequences each, on gpu_11gb only and behind every other
#: pending GPU job.
NUM_CHUNKS = 2
MAX_FRAMES = {2: train.MAX_FRAMES, 3: train.S3_MAX_FRAMES}
EPOCH_RQMT = dict(train.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb", "--nice=1600"])


class _Calibration:
    """The finished reference run and single E-steps with its models."""

    def __init__(self):
        self.lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
        self.fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
        self.ls100 = train.frame_level_ls100()
        self.train_config = train.recog_config(train.LM_SCALE, 0.0, 1.0, use_fb=True)
        self.segments = ShuffleAndSplitSegmentsJob(
            self.ls100.out_segments,
            split={"calibration": CALIBRATION_FRACTION, "rest": 1.0 - CALIBRATION_FRACTION},
        ).out_segments["calibration"]

        # boundary_bonus's chain, argument for argument.
        global_cov = GlobalCovarianceJob(self.ls100.out_features).out_cov
        base_covs = DuplicateCovsJob(global_cov, train.NUM_CODEWORDS).out_covs
        covs = ScaleCovsJob(base_covs, train.TAU).out_covs
        init_table = NormalTableJob(
            train.NUM_LABELS, train.NUM_CODEWORDS, sigma=train.INIT_SIGMA, seed=train.SEED
        ).out_table
        p = train.loop_for_lambda(train.bonus_lambda(REFERENCE_FRACTION), train.TRANSITION_SCALE)
        self.reference_name = (
            f"weights_tau-{train.TAU}_s-{train.NUM_STATES}_bonus-{REFERENCE_FRACTION}"
            f"_loop-{round(p, 4)}_ts-{train.TRANSITION_SCALE}_lm-{train.LM_SCALE}"
            f"_am-{train.AM_SCALE}_init-uniform_cb-{REFERENCE_CODEBOOK}")
        epochs_total, num_chunks = bonus.LONG_ARMS[(REFERENCE_FRACTION, REFERENCE_CODEBOOK)]
        assert REFERENCE_EPOCHS <= epochs_total
        self.reference = self._train(
            COLLEAGUE_CENTROIDS_K512, covs, init_table, num_states=train.NUM_STATES,
            loop_probability=p, am_scale=train.AM_SCALE, num_epochs=REFERENCE_EPOCHS,
            num_chunks=num_chunks, rqmt=train.EPOCH_RQMT,
            alias_prefix=f"guided_kmeans/{bonus.exp_dir}/{self.reference_name}",
        )

    def _train(self, centroids, covs, mixtures, *, num_states, loop_probability, am_scale, **kwargs):
        flavor = mixture_flavor(
            centroids=centroids,
            covs=covs,
            mixtures=mixtures,
            recognition_config=self.train_config,
            lexicon=self.lexicon,
            num_clusters=train.NUM_LABELS,
            distance_scale=am_scale,
            use_forward_backward=True,
            update_densities=False,
            update_covariances=None,
            mixture_floor=1e-2,
            num_workers=train.NUM_WORKERS,
            backoff_fb=BackoffFBSearch(
                backoff_fb_root=tools.BACKOFF_FB,
                arpa_path=phonetic_lm_dict[train.LM_ORDER],
                lexicon=self.fb_lexicon,
                lm_scale=train.LM_SCALE,
                emission_scale=1.0,
                loop_probability=loop_probability,
                silence_loop_probability=None,
                transition_scale=train.TRANSITION_SCALE,
                num_states=num_states,
                apply_sentence_end=True,
                batch_size=train.BATCH_SIZE,
                max_frames=MAX_FRAMES[num_states],
                checkpoint_interval=-1,
                storage_dtype="float32",
            ),
        )
        return chunked_clustering(
            flavor=flavor,
            features_hdf=self.ls100.out_features,
            recognition_config=self.train_config,
            lexicon=self.lexicon,
            num_clusters=train.NUM_LABELS,
            distance_scale=am_scale,
            use_forward_backward=True,
            rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
            num_workers=train.NUM_WORKERS,
            parent_threads=train.PARENT_THREADS,
            **kwargs,
        )

    def add_row(self, report, exp_dir, *, model_epoch, num_states, fraction, params,
                am_scale=train.AM_SCALE, name_suffix=""):
        lam = train.bonus_lambda(fraction, num_states)
        p = train.loop_for_lambda(lam, train.TRANSITION_SCALE)
        name = (f"{self.reference_name}_model-ep{model_epoch}_s-{num_states}"
                f"_bonus-{fraction}_loop-{round(p, 4)}{name_suffix}")
        result = self._train(
            *(self.reference.out_artifacts[a][model_epoch] for a in ("centroids", "covs", "mixtures")),
            num_states=num_states, loop_probability=p, am_scale=am_scale, num_epochs=1,
            segments=self.segments, num_chunks=NUM_CHUNKS, rqmt=EPOCH_RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
        )
        loop_at_ts1 = 1.0 / (1.0 + math.exp(-lam))
        report.add_row(
            params={"model": model_epoch, "bonus": fraction, "lambda": lam, **params},
            epoch=1,
            statistics=clustering_statistics_per_epoch(
                result.out_epoch_statistics, name=name, epoch_offset=0, lexicon=self.lexicon),
            values={"generative_mean": num_states / (1.0 - loop_at_ts1)},
        )


def run_three_states():
    calibration = _Calibration()
    generative_mean = Column(
        "generative_mean", ("Generative", "mean (frames)"),
        lambda row: row.values.get("generative_mean"), fmt="{:.2f}")
    report = TextTableReport(
        columns=[param("model", header=("Model", "epoch")),
                 param("states", header=("HMM", "states")),
                 param("bonus", header=("Bonus", "frac."), fmt="{:g}"),
                 loop_probability_column("lambda", train.TRANSITION_SCALE),
                 loop_probability_column("lambda", 1.0),
                 generative_mean,
                 "segment_duration_argmax", "boundary_rate", "posterior_entropy",
                 "log_likelihood"],
        sort_by=["model", "states", "bonus"],
        drop_empty_rows=True,
        title=(
            f"S=3 calibration: one E-step of vq_gmm_tau_bonus's bonus-{REFERENCE_FRACTION} "
            f"arm (S={train.NUM_STATES}, segment codebook, tied) after epochs "
            f"{' and '.join(map(str, STATES_MODEL_EPOCHS))}, on a fixed "
            f"{CALIBRATION_FRACTION:.0%} of silence-free ls-100h, at each topology. Bonus = "
            f"share of the LM's {train.LM_PHONEME_COST}-nat phoneme cost paid back; "
            f"generative mean = S / (1 - p) at the ts=1 loop. Target: the 0.5 arm's "
            f"argmax duration, 4.04 frames after both epochs on the full corpus. Full "
            f"runs at the S=2 settings (next epoch's job): 0.25 -> 4.48 (ep 21) / 4.61 "
            f"(ep 56), 0.75 -> 3.88 / 3.74; read the S=2 rows' spread against these."
        ),
    )
    for model_epoch in STATES_MODEL_EPOCHS:
        for num_states, fractions in STATES_FRACTIONS.items():
            for fraction in fractions:
                calibration.add_row(
                    report, STATES_EXP_DIR, model_epoch=model_epoch, num_states=num_states,
                    fraction=fraction, params={"states": num_states})
    report.register(
        f"guided_kmeans/{STATES_EXP_DIR}/calibration_{version}.txt",
        required=report, update_frequency=60,
    )


def run_am_scales():
    calibration = _Calibration()
    report = TextTableReport(
        columns=[param("model", header=("Model", "epoch")),
                 param("am", header=("AM", "scale"), fmt="{:g}"),
                 param("bonus", header=("Bonus", "frac."), fmt="{:g}"),
                 loop_probability_column("lambda", train.TRANSITION_SCALE),
                 "segment_duration_argmax", "boundary_rate", "posterior_entropy"],
        sort_by=["model", "am", "bonus"],
        drop_empty_rows=True,
        title=(
            f"Bonus against training AM scale: one E-step of vq_gmm_tau_bonus's bonus-"
            f"{REFERENCE_FRACTION} arm (S={train.NUM_STATES}, segment codebook, trained at "
            f"AM {train.AM_SCALE}) after epochs {', '.join(map(str, AM_MODEL_EPOCHS))}, on a "
            f"fixed {CALIBRATION_FRACTION:.0%} of silence-free ls-100h, LM "
            f"{train.LM_SCALE}, ts={train.TRANSITION_SCALE:g}. Bonus = share of the LM's "
            f"{train.LM_PHONEME_COST}-nat phoneme cost paid back. The run's own argmax "
            f"durations on the full corpus with the same models: 4.04 (model 20), 4.12 "
            f"(100), 3.98 (199); the AM {train.AM_SCALE} / bonus {REFERENCE_FRACTION} rows "
            f"must reproduce them. Keep bonus {REFERENCE_FRACTION} at a scale if it lands "
            f"within ~0.1 frames of that row; the 0.25 / 0.75 arms' one-step offsets were "
            f"~0.2, and a run amplifies them 2-3x."
        ),
    )
    for model_epoch in AM_MODEL_EPOCHS:
        for am_scale in AM_SCALES:
            for fraction in AM_FRACTIONS:
                calibration.add_row(
                    report, AM_EXP_DIR, model_epoch=model_epoch, num_states=train.NUM_STATES,
                    fraction=fraction, am_scale=am_scale, name_suffix=f"_am-{am_scale:g}",
                    params={"am": am_scale})
    report.register(
        f"guided_kmeans/{AM_EXP_DIR}/calibration_{version}.txt",
        required=report, update_frequency=60,
    )


def py():
    run_three_states()
    run_am_scales()

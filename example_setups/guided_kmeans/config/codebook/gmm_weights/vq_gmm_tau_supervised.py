"""Supervised ceiling for the weights-only mixture: one M-step from the GMM alignment.

The model is the one the ``vq_gmm_tau`` family trains: the frozen k512 codebook
as shared densities ``N(x | mu_k, tau * Sigma)`` at tau = 4, and per-label weights
``w_lk = p(k | l)``. The search that normally supplies the label posteriors is
replaced by the reference alignment (``ReferenceLabelRecognizer``), and the epoch
starts from an exactly uniform table, so its E-step is the plain codeword
posterior under the codebook Gaussians, summed per reference label:

    w_lk ∝ sum_{t: l_t = l} p(k | x_t) + floor

One pass over silence-free ls-100h, then one decode on cv. Accumulator, floor,
covariance and codebook are those of the unsupervised arms, so the run differs
from them only in where the label posteriors come from.

Two arms:

``segmented``
    Mean-pooled GMM segments, one vector per phoneme, as ``vq_gmm_tau``'s
    tau = 4 weights arm (10.71% PER at its epoch 60, ds 1.0). Decoded the way that
    arm is: pooled silence-free cv, linear search, LM 1.0, loop 0, distance scale
    1.0.
``unsegmented``
    Silence-free frames with per-frame labels, as ``vq_gmm_tau_bonus``. Decoded
    the way that family's numbers are reported since 2026-11-09: the fixed 10% of
    cv frames, the bonus-0.5 arm's training topology (S = 2, loop 0.206 at
    ts 0.35), AM 1.0 (``bonus.states_decode``). A supervised table has no training
    topology of its own, so this borrows the reference arm's.
"""

import dataclasses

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
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.reference_labels import (
    ReferenceLabelRecognizer,
)
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.spec import Spec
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
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config.codebook.vq.vq_unsupervised import (
    silence_free_cv_features,
    silence_free_ls100_features,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_lm import (
    frame_level_ls100,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau as gmm
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_bonus as bonus

exp_dir = "vq_gmm_tau_supervised"
version = 1

NUM_LABELS = 40
NUM_CODEWORDS = 512
TAU = 4.0
#: As every weights-only arm of the family.
MIXTURE_FLOOR = 1e-2

#: Pooled-cv decode of the segmented arm, as vq_gmm_tau's base point. Its
#: epoch-60 sweep has 1.4 best (10.34); add it here to compare best-against-best.
SEGMENTED_DECODE_SCALES = [1.0]
#: The reference topology of the unsegmented decode: vq_gmm_tau_bonus's 0.5 arm.
REFERENCE_BONUS = 0.5

#: Unhashed. CPU only: no search, so a task is the model's scoring (512 full
#: Mahalanobis distances per vector, done twice - once for the recognizer's score
#: matrix, once in the E-step) plus reading features.
NUM_CHUNKS = {"segmented": 22, "unsegmented": 44}
PARENT_THREADS = 4
EPOCH_RQMT = {"mem": 10, "time": 8}


def supervised_flavor(*, centroids, covs, labels):
    """The family's weights-only mixture flavor from a uniform table, with the
    search replaced by the reference labels."""
    flavor = mixture_flavor(
        centroids=centroids,
        covs=covs,
        mixtures=NormalTableJob(NUM_LABELS, NUM_CODEWORDS, sigma=0.0, seed=gmm.SEED).out_table,
        # Inert: the recognizer spec built from them is replaced below.
        recognition_config=None,
        lexicon=None,
        num_clusters=NUM_LABELS,
        update_densities=False,
        update_covariances=None,
        mixture_floor=MIXTURE_FLOOR,
        num_workers=0,
    )
    return dataclasses.replace(
        flavor,
        recognizer=Spec(ReferenceLabelRecognizer, {"labels": labels, "num_clusters": NUM_LABELS}),
        statistics=None,
    )


def train_supervised(name, features):
    """One supervised pass over ``features`` (a SegmentedFeaturesFromAlignmentJob)
    with its own labels, under the covariance the matching unsupervised arm uses
    (the global covariance of the same features, times tau)."""
    global_cov = GlobalCovarianceJob(features.out_features).out_cov
    covs = ScaleCovsJob(DuplicateCovsJob(global_cov, NUM_CODEWORDS).out_covs, TAU).out_covs
    result = chunked_clustering(
        num_epochs=1,
        features_hdf=features.out_features,
        num_clusters=NUM_LABELS,
        flavor=supervised_flavor(
            centroids=COLLEAGUE_CENTROIDS_K512, covs=covs, labels=features.out_labels),
        num_chunks=NUM_CHUNKS[name],
        num_workers=0,
        parent_threads=PARENT_THREADS,
        rqmt=EPOCH_RQMT,
        alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
    )
    mixtures = result.out_artifacts["mixtures"][1]
    diagnostics = MixtureDiagnosticsJob(mixtures)
    tk.register_output(f"guided_kmeans/{exp_dir}/model/{name}", result.out_models[1])
    tk.register_output(
        f"guided_kmeans/{exp_dir}/diagnostics/{name}.json", diagnostics.out_diagnostics)
    return result.out_models[1]


def run():
    recog_results = []

    # --- segmented: pooled segments, decoded on pooled cv -----------------------
    ls100_pooled = silence_free_ls100_features()
    model = train_supervised("segmented", ls100_pooled)
    cv = silence_free_cv_features()
    cv_dataset = DatasetConfig(
        audio_hdf_path=cv.out_features,
        sampling_method=SegmentFile(cv.out_segments),
        precomputed=True,
    )
    for scale in SEGMENTED_DECODE_SCALES:
        decode_name = f"segmented_tau-{TAU}_ds-{scale}"
        res = decode_and_score(
            decode_name, "cv",
            DecodeConfig(
                centroids=COLLEAGUE_CENTROIDS_K512,
                model_dir=model,
                recog_rasr_config=gmm._recog_config(1.0, 0.0, None, use_fb=False),
                distance_scale=scale,
            ),
            cv_dataset,
            rasr_path=tools.RASR_PATH, device="cpu", corpus_key="train-other-960",
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{decode_name}_per", res.per)
        recog_results.append(res)

    # --- unsegmented: frames, decoded with the reference arm's topology ---------
    ls100_frames = frame_level_ls100()
    model = train_supervised("unsegmented", ls100_frames)
    lam = bonus.bonus_lambda(REFERENCE_BONUS)
    loop = bonus.loop_for_lambda(lam, bonus.TRANSITION_SCALE)
    res = bonus.states_decode(
        f"unsegmented_tau-{TAU}_bonus-{REFERENCE_BONUS}",
        COLLEAGUE_CENTROIDS_K512, model, bonus.free_seg_dataset(),
        bonus.NUM_STATES, loop,
    )
    tk.register_output(f"guided_kmeans/{exp_dir}/per/unsegmented_states_per", res.per)
    recog_results.append(res)

    recog_report = create_report(recog_results)
    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
        values=recog_report, required=recog_report, update_frequency=60,
    )


def py():
    run()

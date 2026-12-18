"""Chunked guided k-means with Gaussian mixtures, Viterbi search on pre-segmented features.

Layouts:

* ``shared-128``: 128 densities shared by all phonemes, with mixture weights per phoneme
* ``per-label-3``: 3 densities of its own for every phoneme
* ``per-label-10-pooled``: 10 densities per phoneme with one covariance for all of them. Pooling makes
  this size affordable: the covariance is estimated from all frames of the phoneme.

Initializations, each with its own output folder:

* ``viterbi_mixture``: random frames and the global covariance
* ``viterbi_mixture_cheat_init``: centroids and covariances of the GMM alignment. Only for the per-label
  layouts, because these centroids belong to phonemes.

With one density per label, this is ``single_gaussian`` with ``cov`` and ``cheat_seg``.
"""

from itertools import product

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    INITIALIZATIONS,
    INPUT_DATA as input_data,
    GMM_ALIGNMENT_CV,
)
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    DuplicateCovsJob,
    GlobalCovarianceJob,
    RandomCentroidsJob,
    RandomMixturesJob,
    RepeatCovsJob,
    SplitCentroidsJob,
    UniformMixturesJob,
    chunked_clustering,
    mixture_flavor,
    per_label_mixture_flavor,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_recog_rasr_config,
    create_lexicon,
)
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import decode_and_score, DecodeConfig
from i6_experiments.example_setups.guided_kmeans.setup.dataset_config import DatasetConfig, SegmentFile
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    LatexTableReport,
    clustering_statistics_per_epoch,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.score import FrameErrorRateJob

VERSION = 1
NUM_PHONEMES = 40
NUM_EPOCHS = 10
NUM_WORKERS = 8
LM_ORDER = 3
SEED = 42
LM_SCALES = [20.0, 30.0, 40.0]
LOOP_PROB = 0.0  # one vector per phoneme segment: no loops
AM_SCALE = 1.0
BEAM_SIZE = 100_000
DECODE_LM_SCALE = 40.0
DECODE_LOOP_PROB = 0.4  # cv is not segmented


def _shared_codebook(num_densities, features, global_cov):
    """Random frames as means, the global covariance for every density, random weights.

    With uniform weights, all labels would get the same scores, and nothing could tell them apart.
    """
    return dict(
        centroids=RandomCentroidsJob(features, num_densities, seed=SEED).out_centroids,
        covs=DuplicateCovsJob(global_cov, num_densities).out_covs,
        mixtures=RandomMixturesJob(NUM_PHONEMES, num_densities, seed=SEED).out_mixtures,
    )


def _split_per_label(num_densities, centroids, covs):
    """Split each label's centroid along the main axis of its covariance, with uniform weights."""
    return dict(
        centroids=SplitCentroidsJob(centroids, num_densities, perturbation=0.2, covs=covs).out_centroids,
        covs=RepeatCovsJob(covs, num_densities).out_covs,
        mixtures=UniformMixturesJob(NUM_PHONEMES, num_densities).out_mixtures,
    )


def _layouts(features, cheat_init):
    """(name, flavor, initial model, extra flavor arguments)"""
    layouts = []
    if cheat_init:
        centroids, covs = INITIALIZATIONS["cheating_centroids"], INITIALIZATIONS["cheating_covs"]
    else:
        global_cov = GlobalCovarianceJob(features, subsampling=None).out_cov
        centroids = RandomCentroidsJob(features, NUM_PHONEMES, seed=SEED).out_centroids
        covs = DuplicateCovsJob(global_cov, NUM_PHONEMES).out_covs
        layouts.append(("shared-128", mixture_flavor, _shared_codebook(128, features, global_cov), {}))
    return layouts + [
        ("per-label-3", per_label_mixture_flavor, _split_per_label(3, centroids, covs), {}),
        (
            "per-label-10-pooled",
            per_label_mixture_flavor,
            _split_per_label(10, centroids, covs),
            {"pool_covariances": True},
        ),
    ]


def run(cheat_init=False):
    exp_dir = "viterbi_mixture" + "_cheat_init" * cheat_init
    features = input_data["ls-100-segmented"]["features"]
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    cv_dataset_config = DatasetConfig(
        audio_hdf_path=input_data["cv"]["features"],
        sampling_method=SegmentFile(input_data["cv"]["segment_file"]),
        precomputed=True,
    )

    latex_report = LatexTableReport(
        columns=[
            "layout", "lm_scale", "epoch",
            "per", "del", "ins", "sub", "fer",
            "silence", "l1", "am_score", "transition_score", "lm_score",
        ],
        sort_by=["layout", "lm_scale"],
        epochs=None,  # all finished epochs
        drop_empty_rows=True,
        caption=(
            f"Chunked k-means with Gaussian mixtures, pre-segmented, {'cheating' if cheat_init else 'random'} init: "
            f"all epochs. Training loop probability {LOOP_PROB} and AM scale {AM_SCALE} throughout; decoded at LM "
            f"scale {DECODE_LM_SCALE}, loop {DECODE_LOOP_PROB}. Statistics columns describe the guiding pass that "
            f"ran with that epoch's model, so the final epoch has none."
        ),
    )
    recog_results = []

    for (layout, flavor_factory, initial, flavor_kwargs), lm_scale in product(
        _layouts(features, cheat_init), LM_SCALES
    ):
        exp_name = (
            f"{layout}_"
            + f"seed-{SEED}_" * (not cheat_init)
            + f"lm-{LM_ORDER}-{lm_scale}_loop-{LOOP_PROB}_am-{AM_SCALE}_beam-{BEAM_SIZE // 1000}k"
        )
        recognition_config = create_recog_rasr_config(
            lm_scale=lm_scale,
            emission_scale=1.0,
            transition_scale=lm_scale,
            loop_probability=LOOP_PROB,
            silence_loop_probability=LOOP_PROB,
            use_forward_backward_search=False,
            lm_order=LM_ORDER,
            use_eow_phonemes=False,
            max_beam_size=BEAM_SIZE,
        )
        flavor = flavor_factory(
            recognition_config=recognition_config,
            lexicon=lexicon,
            num_clusters=NUM_PHONEMES,
            distance_scale=AM_SCALE,
            use_forward_backward=False,
            mixture_floor=1e-6,  # with 0, a density that loses its weight never gets it back
            num_workers=NUM_WORKERS,
            **flavor_kwargs,
            **initial,
        )
        exp_result = chunked_clustering(
            num_epochs=NUM_EPOCHS,
            features_hdf=features,
            recognition_config=recognition_config,
            lexicon=lexicon,
            num_clusters=NUM_PHONEMES,
            flavor=flavor,
            distance_scale=AM_SCALE,
            use_forward_backward=False,
            rasr_path=tools.RASR_PATH,
            num_chunks=20,
            num_workers=NUM_WORKERS,
            alias_prefix=f"guided_kmeans/{exp_dir}/{exp_name}",
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/statistics/{exp_name}.json", exp_result.out_statistics)
        tk.register_output(
            f"guided_kmeans/{exp_dir}/mixtures/{exp_name}_final.npy",
            exp_result.out_artifacts["mixtures"][NUM_EPOCHS],
        )
        # per epoch, because the merged statistics file is only written after the last epoch
        statistics = clustering_statistics_per_epoch(exp_result.out_epoch_statistics, name=exp_name, epoch_offset=1)

        recognition_config_decode = create_recog_rasr_config(
            lm_scale=DECODE_LM_SCALE,
            emission_scale=1.0,
            transition_scale=None,
            loop_probability=DECODE_LOOP_PROB,
            silence_loop_probability=DECODE_LOOP_PROB,
            lm_order=LM_ORDER,
            use_eow_phonemes=False,
            max_beam_size=BEAM_SIZE,
        )
        for epoch in range(NUM_EPOCHS + 1):  # epoch 0 is the initial model
            name = f"{exp_name}_dec-{DECODE_LM_SCALE}_dloop-{DECODE_LOOP_PROB}_ep-{epoch}"
            res = decode_and_score(
                name,
                "cv",
                DecodeConfig(
                    centroids=exp_result.out_centroids[epoch],  # required, but model_dir is used
                    model_dir=exp_result.out_models[epoch],
                    recog_rasr_config=recognition_config_decode,
                    distance_scale=1.0,
                    write_frame_labels=True,
                ),
                cv_dataset_config,
                rasr_path=tools.RASR_PATH,
                device="cpu",
                corpus_key="train-other-960",
            )
            if res.frame_labels is not None:
                res.fer = FrameErrorRateJob(res.frame_labels, GMM_ALIGNMENT_CV, lexicon).out_fer
                tk.register_output(f"guided_kmeans/{exp_dir}/eval/{name}_fer", res.fer)
            tk.register_output(f"guided_kmeans/{exp_dir}/per/{name}_per", res.per)
            recog_results.append(res)
            latex_report.add_row(
                result=res,
                params={"layout": layout, "lm_scale": lm_scale},
                epoch=epoch,
                statistics=statistics,
                values={"fer": res.fer} if res.fer is not None else {},
            )

    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{VERSION}.txt",
        values=create_report(recog_results),
        required=True,
    )
    latex_report.register(f"guided_kmeans/{exp_dir}/tex/report_all_epochs_{VERSION}.tex")


def py():
    run(cheat_init=False)
    run(cheat_init=True)

"""Chunked guided k-means with one centroid or one Gaussian per phoneme.

All 16 combinations of four settings. Each one has its own output folder, named after the settings:

* search: forward-backward (``fb``) or ``viterbi``
* ``cov``: Gaussian with a covariance per phoneme instead of only a centroid (Euclidean distance)
* ``cheat_seg``: features pooled over the phoneme segments of the GMM alignment instead of frames
* ``cheat_init``: start from the centroids (and covariances) of the GMM alignment instead of random
  frames (and identity covariances)

To start a single combination, give the settings in this order (search, cov, cheat_seg, cheat_init), e.g.
``sis m "config/kmeans/single_gaussian.run('fb', True, False, False)"`` for ``fb_cov``.
"""

from itertools import product

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    INPUT_DATA as input_data,
    GMM_ALIGNMENT_CV,
    PHONEME_FREQUENCIES_LS100H,
)
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    IdentityCovsJob,
    RandomCentroidsJob,
    chunked_clustering,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_recog_rasr_config,
    create_lexicon,
)
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import decode_and_score, DecodeConfig
from i6_experiments.example_setups.guided_kmeans.setup.dataset_config import DatasetConfig, SegmentFile
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import LatexTableReport, clustering_statistics
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.centroid_metrics import (
    CentroidCosineSimilarityJob,
    PhonemeL1DistanceJob,
    AverageNamedScoreJob,
)
from i6_experiments.example_setups.guided_kmeans.setup.score import FrameErrorRateJob

VERSION = 1
NUM_PHONEMES = 40
FEATURE_DIM = 512
LM_ORDER = 3
SEED = 42
DECODE_LOOP_PROB = 0.4

#: Training LM scale and AM scales per search
SCALES = {"fb": (1.0, [0.1]), "viterbi": (50.0, [1.0])}

DEFAULTS = dict(num_epochs=10, decode_lm_scale=5000.0, train_beam_size=100_000, decode_beam_size=100_000)
#: Combinations that don't use the default values
OVERRIDES = {
    "fb_cov_cheat_seg_cheat_init": dict(
        num_epochs=5, am_scales=[0.0001, 1.0], decode_lm_scale=40.0, train_beam_size=1000, decode_beam_size=None
    ),
}


def _beam_name(beam_size):
    if beam_size is None:
        return "inf"
    return f"{beam_size // 1000}k" if beam_size >= 1000 else str(beam_size)


def _dataset(key):
    return DatasetConfig(
        audio_hdf_path=input_data[key]["features"],
        sampling_method=SegmentFile(input_data[key]["segment_file"]),
        precomputed=True,
    )


def _initial_model(data, cov, cheat_init):
    """Centroids and covariances (None for the Euclidean model) to start from."""
    if cheat_init:
        return data["cheating_centroids"], data["cheating_covs"] if cov else None
    centroids = RandomCentroidsJob(data["features"], NUM_PHONEMES, seed=SEED).out_centroids
    return centroids, IdentityCovsJob(NUM_PHONEMES, feature_dim=FEATURE_DIM).out_covs if cov else None


def run(search, cov=False, cheat_seg=False, cheat_init=False):
    """Train and decode one combination."""
    forward_backward = search == "fb"
    exp_dir = search + "_cov" * cov + "_cheat_seg" * cheat_seg + "_cheat_init" * cheat_init
    lm_scale, am_scales = SCALES[search]
    settings = {"am_scales": am_scales, **DEFAULTS, **OVERRIDES.get(exp_dir, {})}
    num_epochs, decode_lm_scale = settings["num_epochs"], settings["decode_lm_scale"]

    data = input_data["ls-100-segmented" if cheat_seg else "ls-100"]
    loop_prob = 0.0 if cheat_seg else 0.4  # one vector per phoneme: no loops
    initial_centroids, initial_covs = _initial_model(data, cov, cheat_init)
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)

    def rasr_config(scale, loop, beam_size, **kwargs):
        return create_recog_rasr_config(
            lm_scale=scale,
            emission_scale=1.0,
            loop_probability=loop,
            silence_loop_probability=loop,
            lm_order=LM_ORDER,
            use_eow_phonemes=False,
            max_beam_size=beam_size,
            **kwargs,
        )

    # (output infix, data, decoding config, report). With the given segmentation, cv is also decoded on segments.
    model_name = f"Chunked {'FB' if forward_backward else 'Viterbi'} k-means" + " + cov" * cov
    if not cheat_seg:
        captions = {"": "cheating init" if cheat_init else "random init"}
    elif cheat_init:
        captions = {"": "cheating seg+init", "_seg": "cheating seg+init, seg decode"}
    else:
        captions = {"": "cheating seg, random init", "_seg": "cheating seg decode, random init"}
    params = ["lm_scale"] + ["loop_prob"] * (not cheat_seg) + ["am_scale", "dec_lm"] * forward_backward
    decodings = []
    for infix, caption in captions.items():
        report = LatexTableReport(
            columns=params + ["epoch", "per", "del", "ins", "sub"],
            sort_by=params,
            epochs=(0, num_epochs - 1),
            caption=f"{model_name}, {caption}: epoch 0 vs epoch {num_epochs - 1}.",
        )
        config = rasr_config(
            decode_lm_scale, 0.0 if infix else DECODE_LOOP_PROB, settings["decode_beam_size"], transition_scale=None
        )
        decodings.append((infix, _dataset("cv-segmented" if infix else "cv"), config, report, []))

    for am_scale in settings["am_scales"]:
        exp_name = (
            f"seed-{SEED}_" * (not cheat_init)
            + f"lm-{LM_ORDER}-{lm_scale}_ts-{lm_scale}_loop-{loop_prob}"
            + f"_am-{am_scale}" * forward_backward
            + f"_beam-{_beam_name(settings['train_beam_size'])}"
        )
        exp_result = chunked_clustering(
            num_epochs=num_epochs,
            features_hdf=data["features"],
            recognition_config=rasr_config(
                lm_scale,
                loop_prob,
                settings["train_beam_size"],
                transition_scale=lm_scale,
                use_forward_backward_search=forward_backward,
            ),
            lexicon=lexicon,
            num_clusters=NUM_PHONEMES,
            initial_centroids=initial_centroids,
            initial_covs=initial_covs,
            distance_scale=am_scale,
            use_forward_backward=forward_backward,
            rasr_path=tools.RASR_PATH_FORWARD_BACKWARD if forward_backward else tools.RASR_PATH,
            num_chunks=20,
            num_workers=8,
            alias_prefix=f"guided_kmeans/{exp_dir}/{exp_name}",
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/statistics/{exp_name}.json", exp_result.out_statistics)
        statistics = clustering_statistics(exp_result.out_statistics, name=exp_name, epoch_offset=1)

        decode_name = (
            f"{exp_name}_dec-{decode_lm_scale}_dts-{decode_lm_scale}_dloop-{DECODE_LOOP_PROB}"
            f"_dbeam-{_beam_name(settings['decode_beam_size'])}"
        )
        values = {"lm_scale": lm_scale, "loop_prob": loop_prob, "am_scale": am_scale, "dec_lm": decode_lm_scale}
        for epoch, (infix, dataset, config, report, results) in product(range(num_epochs + 1), decodings):
            name = f"{decode_name}{infix}_ep-{epoch}"
            centroids = exp_result.out_centroids[epoch]
            res = decode_and_score(
                name,
                "cv",
                DecodeConfig(
                    centroids=centroids,
                    covs=exp_result.out_covs[epoch] if cov else None,
                    recog_rasr_config=config,
                    distance_scale=1.0,
                    write_frame_labels=not infix,
                ),
                dataset,
                rasr_path=tools.RASR_PATH,
                device="cpu",
                corpus_key="train-other-960",
            )
            res.mean_cos_sim = CentroidCosineSimilarityJob(centroids).out_mean_cos_sim
            metrics = {"cos_sim": res.mean_cos_sim}
            if not forward_backward:
                res.l1_dist = PhonemeL1DistanceJob(
                    exp_result.out_statistics, epoch, PHONEME_FREQUENCIES_LS100H
                ).out_l1_dist
                metrics["l1_dist"] = res.l1_dist
            for score in ("am_score", "transition_score", "lm_score"):
                average = AverageNamedScoreJob(exp_result.out_statistics, epoch, f"average_{score}").out_avg_score
                setattr(res, f"avg_{score}", average)
                metrics[f"avg_{score}"] = average
            if res.frame_labels is not None:
                res.fer = FrameErrorRateJob(res.frame_labels, GMM_ALIGNMENT_CV, lexicon).out_fer
                metrics["fer"] = res.fer
            for metric, value in metrics.items():
                tk.register_output(f"guided_kmeans/{exp_dir}/eval/{name}_{metric}", value)
            tk.register_output(f"guided_kmeans/{exp_dir}/per/{name}_per", res.per)
            results.append(res)
            report.add_row(result=res, params={p: values[p] for p in params}, epoch=epoch, statistics=statistics)

    for infix, _, _, report, results in decodings:
        tk.register_report(
            f"guided_kmeans/{exp_dir}/recognition/report{infix}_{VERSION}.txt",
            values=create_report(results),
            required=True,
        )
        report.register(f"guided_kmeans/{exp_dir}/tex/report{infix}_first_last_{VERSION}.tex")


def py():
    for search, cov, cheat_seg, cheat_init in product(["fb", "viterbi"], *[[False, True]] * 3):
        run(search, cov, cheat_seg, cheat_init)

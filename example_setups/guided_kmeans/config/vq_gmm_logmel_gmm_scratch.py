"""
The GMM from scratch on log-mel features instead of wav2vec-U (2026-12-16): how much of
the result is the features.

The recipe is ``vq_gmm_960h_gmm_scratch``'s (= a colleague's ``vq_gmm_silence_gmm_scratch``:
random means from the data, one tied full covariance from the data's global covariance,
uniform weights, all re-estimated; loops-only S=2 with silence kept, re-silenced 5-gram,
ts = AM = 0.35, online EM over quarters of ls-100h, EMA 0, mixture floor 1e-2), with the
features swapped out. Her w2v ls-100h model reads (training topology, AM 1.0) 10.6 on cv,
8.6 / 14.2 / 8.8 / 14.0 on dev-clean / dev-other / test-clean / test-other
(``vq_gmm_960h_gmm_scratch``'s ``ref_`` rows) - what these arms are to be read against.

**Features** (``setup/logmel_features``): the rVAD-cut audio the w2v features are made
from, as lossless FLAC, through RETURNN's ``db_mel_filterbank`` (80 filters, 25 / 10 ms, peak-
normalized waveform; not ``log_mel_filterbank``, whose 1e-3 floor clips 61% of the values), at
20 ms so the alignments and decoders apply unchanged:

* ``base``: two 10 ms frames joined, 160 dims;
* ``context9``: +-4 frames around every second 10 ms frame, 720 dims (90 ms of context;
  wav2vec2's layer 15 sees the whole utterance).

No normalization: a full-covariance Gaussian is invariant to an affine map of the
features up to a constant, so mean/variance normalization would change nothing.

**Data**: ls-100h (``SEGMENTS_LS100H``, 28,234 utterances, the w2v runs' set, 287 cv
utterances included as there); cv = the 2,786 train-other-960 cv utterances, dev/test
whole. The log-mel arms have 1-2 frames more per utterance than wav2vec2 (centred
windows), so the cv sets built from the w2v-rate GMM alignment drop them
(``length_tolerance``).

**What to expect, and the AM scale** (measured 2026-12-17 on 800 ls-100h utterances, 48
held-out speakers, the w2v-rate GMM frame alignment as labels; a supervised Gaussian per
phoneme with one tied full covariance - the model family trained here, minus the mixtures):

    features              dims   frame acc.   segment acc.   a*_seg
    w2v PCA-512            512     81.7%         88.8%       0.074
    dB-mel base            160     36.4%         39.1%       0.277
    dB-mel context9        720     40.6%         44.9%       0.258
    MFCC-13 context9       117     39.0%         43.3%       0.277

Segment accuracy classifies the alignment's phoneme segments by their summed frame scores;
``a*_seg`` is the scale on those sums that minimizes the held-out cross-entropy, i.e. how
overconfident the summed Gaussian scores are - what a training AM scale corrects. (The
alignment comes from a GMM on w2v features, which favours w2v, but not by a factor of two.)
So the spectral features separate the phonemes about half as well, and their scores are
about 3.5x *less* overconfident than w2v's: keeping w2v's ratio of training AM to calibrated
scale (0.35 / 0.074) gives ~1.2, not less. The context arm's overlap (7 of 9 input frames
shared with each neighbour) costs only 7% against base (0.258 vs 0.277). ``ARMS`` hence
brackets 0.35 on context9: 0.1 (lower, for the overlap argument) and 1.2 (calibrated).

**Schedule**: exact for ``EXACT_PASSES``, pruned (beam 12.5) from ``PRUNED_BRANCH_UPDATE`` for
``PRUNED_PASSES``; all unhashed. cv every ``DECODE_EVERY`` updates, dev/test at the pruned
chain's last update, as in the 960h config.
"""

import math
from dataclasses import dataclass

from sisyphus import tk

from i6_core.corpus.segments import ShuffleAndSplitSegmentsJob

from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config import vq_gmm_tau_silence as silence
from i6_experiments.example_setups.guided_kmeans.config.vq_gmm_tau_silence_lm import vad_silence_lm
from i6_experiments.example_setups.guided_kmeans.config.vq_unsupervised import silence_free_cv_features
from i6_experiments.example_setups.guided_kmeans.config.w2vu_features import EVAL_SETS
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.flavors import (
    BackoffFBSearch,
    label_covariance_flavor,
)
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    DuplicateCovsJob,
    EMAConfig,
    GlobalCovarianceJob,
    NormalTableJob,
    RandomCentroidsJob,
    chunked_clustering,
)
from i6_experiments.example_setups.guided_kmeans.setup.constants import GMM_ALIGNMENT_CV, SEGMENTS_LS100H
from i6_experiments.example_setups.guided_kmeans.setup.dataset_config import DatasetConfig, SegmentFile
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import DecodeConfig, decode_and_score
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    Column,
    TextTableReport,
    clustering_statistics_per_epoch,
    param,
    relabel,
    statistic,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_fb_lexicon,
    create_lexicon,
)
from i6_experiments.example_setups.guided_kmeans.setup.logmel_features import logmel_features
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import SegmentedFeaturesFromAlignmentJob
from i6_experiments.example_setups.guided_kmeans.setup.w2vu_features import LS960_CV_SEGMENTS

exp_dir = "vq_gmm_logmel_gmm_scratch"
version = 1

# --- the recipe, as vq_gmm_960h_gmm_scratch -----------------------------------------------
SEED = 42
BONUS_FRACTION = 0.5
SILENCE_LOOP = silence.SILENCE_LOOP  # 0.71
EMA = EMAConfig(alpha=0.0)
MIXTURE_FLOOR = 1e-2
PRUNED_BEAM = 12.5


@dataclass(frozen=True)
class Arm:
    features: str  # key of logmel_features.LOGMEL_ARMS
    train_am: float


#: Hashed through the chains; add an arm to try another AM scale or features
#: (``logmel_features.LOGMEL_ARMS``, e.g. ``Arm("mfcc13_context9", ...)``).
#: 1.2 = 0.35 * a*_seg(context9) / a*_seg(w2v) = 0.35 * 0.258 / 0.074 (module docstring).
CALIBRATED_CONTEXT9_AM = 1.2
ARMS = [
    Arm("base", bonus.AM_SCALE),
    Arm("context9", bonus.AM_SCALE),
    Arm("context9", 0.1),
    Arm("context9", CALIBRATED_CONTEXT9_AM),
]

# --- ls-100h, online EM over quarters --------------------------------------------------------
BATCHES_PER_PASS = silence.BATCHES_PER_EPOCH  # 4
#: Chunk tasks per update, as the ls-100h runs. Unhashed.
CHUNKS = 16
#: Unhashed. The 11/24 GB cards, as the ls-100h silence runs.
RQMT = dict(bonus.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb,gpu_24gb"])
#: Chunk tasks read their sequences off the volume instead of copying the whole file to
#: every node first: the context arm's ls-100h file is ~44 GB. Unhashed.
CACHE_FEATURES = False
#: Unhashed: exact 20 updates, pruned from 20 to 140.
EXACT_PASSES = 5
PRUNED_BRANCH_UPDATE = 20
assert PRUNED_BRANCH_UPDATE % BATCHES_PER_PASS == 0
PRUNED_PASSES = 30
DECODE_EVERY = 10
#: Frames the log-mel arms may exceed the w2v-rate alignment by (measured: always 1 or 2).
LENGTH_TOLERANCE = 2


@dataclass(frozen=True)
class _Value:
    """Report column source reading ``row.values[key]`` (module level: reports are hashed)."""

    key: str

    def __call__(self, row):
        return row.values.get(self.key)


def _passes(row):
    return row.values.get("passes")


def training_features(arm: str):
    return logmel_features("train-clean-100", arm, segments=SEGMENTS_LS100H, vad_corpus_key="train-other-960",
                           alias=f"datasets/logmel/train-clean-100_ls100h")


def cv_features(arm: str):
    return logmel_features("train-other-960", arm, segments=LS960_CV_SEGMENTS,
                           alias=f"datasets/logmel/train-other-960_cv")


def eval_features(key: str, arm: str):
    return logmel_features(key, arm, alias=f"datasets/logmel/{key}")


def features_check():
    """The features only, every arm and set: frame counts, sizes, no training."""
    for arm in sorted({a.features for a in ARMS}):
        for name, feats in [("ls100h", training_features(arm)), ("cv", cv_features(arm))] + [
                (key, eval_features(key, arm)) for key in EVAL_SETS]:
            tk.register_output(f"guided_kmeans/{exp_dir}/features/{arm}/{name}.hdf", feats.hdf)


def run():
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    train_config = bonus._recog_config(bonus.LM_SCALE, 0.0, 1.0, use_fb=True)
    ts = bonus.TRANSITION_SCALE
    speech_loop = bonus.loop_for_lambda(bonus.bonus_lambda(BONUS_FRACTION), ts)
    assert abs(speech_loop - 0.2061) < 1e-4, speech_loop
    uniform = NormalTableJob(bonus.NUM_LABELS, bonus.NUM_CODEWORDS, sigma=0.0, seed=bonus.SEED).out_table

    def search(prune_beam=None):
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=vad_silence_lm(bonus.LM_ORDER),
            lexicon=fb_lexicon,
            lm_scale=bonus.LM_SCALE,
            emission_scale=1.0,
            loop_probability=speech_loop,
            silence_loop_probability=SILENCE_LOOP,
            transition_scale=ts,
            num_states=bonus.NUM_STATES,
            apply_sentence_end=True,
            batch_size=bonus.BATCH_SIZE,
            max_frames=bonus.MAX_FRAMES,
            checkpoint_interval=-1,
            storage_dtype="float32",
            exit_offset=None,
            prune_beam=prune_beam,
        )

    def flavor(centroids, covs, mixtures, am, backoff_fb):
        return label_covariance_flavor(
            centroids=centroids,
            covs=covs,
            mixtures=mixtures,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=bonus.NUM_LABELS,
            distance_scale=am,
            use_forward_backward=True,
            mixture_floor=MIXTURE_FLOOR,
            update_means=True,
            covariance="full",
            covariance_relevance=math.inf,
            num_workers=bonus.NUM_WORKERS,
            backoff_fb=backoff_fb,
        )

    def chain(name, feats, chain_flavor, am, passes):
        return chunked_clustering(
            num_epochs=passes,
            features_hdf=feats.hdf,
            segments=feats.segments,
            batches_per_epoch=BATCHES_PER_PASS,
            cache_features=CACHE_FEATURES,
            flavor=chain_flavor,
            ema=EMA,
            num_chunks=CHUNKS,
            rqmt=RQMT,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=bonus.NUM_LABELS,
            distance_scale=am,
            use_forward_backward=True,
            rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
            num_workers=bonus.NUM_WORKERS,
            parent_threads=bonus.PARENT_THREADS,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
        )

    # --- decoding, as vq_gmm_960h_gmm_scratch -------------------------------------------------
    cv_segments = silence_free_cv_features().out_segments
    free_seg_segments = ShuffleAndSplitSegmentsJob(
        cv_segments,
        split={"decode": bonus.FREE_SEG_FRACTION, "rest": 1.0 - bonus.FREE_SEG_FRACTION},
    ).out_segments["decode"]
    decode_config_rasr = bonus._recog_config(1.0, 0.0, None, use_fb=False)
    blank_scores = silence.simulated_silence_scores(
        speech_loop, 0.0, SILENCE_LOOP, 0.0, ts, bonus.NUM_STATES, decode_loop=speech_loop)
    topology_rasr = bonus.states_recog_config(
        bonus.NUM_STATES, speech_loop, forbid_blank=False, blank_scores=blank_scores)
    recog_results = []

    def eval_sets_for(arm):
        cv = cv_features(arm).hdf
        pooled = SegmentedFeaturesFromAlignmentJob(
            features_hdf=cv, alignment=GMM_ALIGNMENT_CV, exclude_labels=(), pooling="mean",
            length_tolerance=LENGTH_TOLERANCE)
        frames = SegmentedFeaturesFromAlignmentJob(
            features_hdf=cv, alignment=GMM_ALIGNMENT_CV, exclude_labels=(), pooling="none",
            length_tolerance=LENGTH_TOLERANCE)
        pooled_set = DatasetConfig(audio_hdf_path=pooled.out_features,
                                   sampling_method=SegmentFile(cv_segments), precomputed=True)
        frames_set = DatasetConfig(audio_hdf_path=frames.out_features,
                                   sampling_method=SegmentFile(free_seg_segments), precomputed=True)
        devtest = {}
        for key in EVAL_SETS:
            feats = eval_features(key, arm)
            devtest[key] = DatasetConfig(audio_hdf_path=feats.hdf, sampling_method=SegmentFile(feats.segments),
                                         precomputed=True)
        return pooled_set, frames_set, devtest

    def cv_decodes(model_name, model_dir, pooled_set, frames_set):
        res = decode_and_score(
            f"{model_name}_ds-{bonus.BASE_DECODE_SCALE}_cv-vad", "cv",
            DecodeConfig(centroids=uniform, model_dir=model_dir, recog_rasr_config=decode_config_rasr,
                         distance_scale=bonus.BASE_DECODE_SCALE, num_workers=bonus.DECODE_WORKERS),
            pooled_set, rasr_path=tools.RASR_PATH, device="cpu", corpus_key="train-other-960")
        recog_results.append(res)
        values = bonus.states_values(f"{model_name}_cv-vad", uniform, model_dir, frames_set,
                                     bonus.NUM_STATES, speech_loop, forbid_blank=False,
                                     blank_scores=blank_scores)
        return res, values

    def devtest_decodes(model_name, model_dir, devtest):
        values = {}
        for key, dataset in devtest.items():
            res = decode_and_score(
                f"{model_name}_states-{bonus.NUM_STATES}_loop-{round(speech_loop, 4)}"
                f"_am-{bonus.STATES_DECODE_AM}_sil-simulated_{key}", key,
                DecodeConfig(centroids=uniform, model_dir=model_dir, recog_rasr_config=topology_rasr,
                             distance_scale=bonus.STATES_DECODE_AM, num_workers=bonus.DECODE_WORKERS),
                dataset, rasr_path=tools.RASR_PATH_HMM_STATES, device="cpu", corpus_key=key)
            recog_results.append(res)
            values[f"{key}_per"] = res.per
            tk.register_output(f"guided_kmeans/{exp_dir}/per/{model_name}_{key}_per", res.per)
        return values

    # --- reports ------------------------------------------------------------------------------
    passes = Column("passes", ("Corpus", "passes"), _passes, fmt="{:g}")
    update = relabel("epoch", "Update")
    silence_columns = [
        statistic("silence_share_soft", ("Sil.", "share [%]"), fmt="{:.1f}", scale=100),
        statistic("silence_share_argmax", ("Sil. share", "argmax [%]"), fmt="{:.1f}", scale=100),
        statistic("silence_duration_argmax", ("Sil. dur.", "(argmax)"), fmt="{:.2f}"),
        statistic("speech_duration_argmax", ("Phon. dur.", "(argmax)"), fmt="{:.2f}"),
    ]
    devtest_columns = [Column(f"{key}_per", (key, "PER [\\%]"), _Value(f"{key}_per"), fmt="{:.1f}",
                              block="devtest") for key in EVAL_SETS]
    report = TextTableReport(
        columns=[param("run", header=("Run",)), param("features", header=("Features",)),
                 param("am", header=("Train", "AM"), fmt="{:g}"), update, passes, "per", "del", "ins", "sub"]
                + bonus.STATES_COLUMNS + devtest_columns + ["posterior_entropy"] + silence_columns,
        sort_by=["features", "am", "run"],
        drop_empty_rows=True,
        title=(
            "GMM from scratch on log-mel features (random means, tied full covariance, all trained; "
            "loops-only S=2, re-silenced 5-gram, ts 0.35, online EM over ls-100h quarters). base = "
            "80 dB-mel x 2 joined frames (160), context9 = +-4 10 ms frames (720), both 20 ms. "
            "PER = cv, mean-pooled oracle segments, AM 1.0; Train-topo. = cv free segmentation "
            "(10%), training topology with simulated 2-state silence, AM 1.0; dev/test = the same, "
            "whole sets. w2v reference (colleague's ls-100h model): 10.6 / 8.6 / 14.2 / 8.8 / 14.0."
        ),
    )
    progress_report = TextTableReport(
        columns=[param("run", header=("Run",)), param("features", header=("Features",)),
                 param("am", header=("Train", "AM"), fmt="{:g}"), update, passes, "posterior_entropy",
                 "cluster_perplexity"] + silence_columns + ["boundary_rate", "dead_clusters"],
        sort_by=["features", "am", "run"],
        drop_empty_rows=True,
        title="Per-update convergence of the log-mel GMM-from-scratch chains (a row: the job of that "
              "update, measured with the previous model on that step's quarter).",
    )

    for arm in ARMS:
        feats = training_features(arm.features)
        init_means = RandomCentroidsJob(feats.hdf, bonus.NUM_CODEWORDS, seed=SEED).out_centroids
        init_covs = DuplicateCovsJob(GlobalCovarianceJob(feats.hdf).out_cov, bonus.NUM_LABELS).out_covs
        pooled_set, frames_set, devtest = eval_sets_for(arm.features)

        name = (f"ls100h_logmel-{arm.features}_gmm-scratch_means-rand{bonus.NUM_CODEWORDS}-seed{SEED}"
                f"_cov-tied-full-init-global_am-{arm.train_am:g}_s-{bonus.NUM_STATES}_loops-ts-{ts:g}"
                f"_p-{round(speech_loop, 4)}_q-{SILENCE_LOOP:g}_online-b{BATCHES_PER_PASS}_ema-{EMA.alpha:g}"
                f"_lm-vadsil")
        result = chain(name, feats, flavor(init_means, init_covs, uniform, arm.train_am, search()),
                       arm.train_am, EXACT_PASSES)
        jobs = {k: job for k, job in enumerate(result.jobs, start=1)}

        start = jobs[PRUNED_BRANCH_UPDATE]
        pruned_name = f"{name}_branch-upd{PRUNED_BRANCH_UPDATE}_pruned-beam-{PRUNED_BEAM:g}"
        pruned_result = chain(
            pruned_name, feats,
            flavor(start.artifact("centroids"), start.artifact("covs"), start.artifact("mixtures"),
                   arm.train_am, search(prune_beam=PRUNED_BEAM)),
            arm.train_am, PRUNED_PASSES,
        )
        pruned_jobs = {PRUNED_BRANCH_UPDATE + k: job for k, job in enumerate(pruned_result.jobs, start=1)}

        chains = [("exact", name, jobs, result, False),
                  (f"pruned from {PRUNED_BRANCH_UPDATE}", pruned_name, pruned_jobs, pruned_result, True)]
        row_params = {"features": arm.features, "am": arm.train_am}
        for run_label, chain_name, chain_jobs, chain_result, with_devtest in chains:
            statistics = {k: job.out_statistics for k, job in chain_jobs.items()}
            stats = clustering_statistics_per_epoch(statistics, name=chain_name, epoch_offset=1, lexicon=lexicon)
            progress = clustering_statistics_per_epoch(statistics, name=chain_name, epoch_offset=0,
                                                       lexicon=lexicon)
            for k in chain_jobs:
                progress_report.add_row(params={"run": run_label, **row_params}, epoch=k, statistics=progress,
                                        values={"passes": k / BATCHES_PER_PASS})
            first, last = min(chain_jobs), max(chain_jobs)
            for k in range(first - 1 + DECODE_EVERY - (first - 1) % DECODE_EVERY, last + 1, DECODE_EVERY):
                model_name = f"{chain_name}_upd-{k}"
                res, values = cv_decodes(model_name, chain_jobs[k].out_model, pooled_set, frames_set)
                if with_devtest and k == last:
                    values.update(devtest_decodes(model_name, chain_jobs[k].out_model, devtest))
                report.add_row(result=res, params={"run": run_label, **row_params}, epoch=k, statistics=stats,
                               values={**values, "passes": k / BATCHES_PER_PASS})
            tk.register_output(f"guided_kmeans/{exp_dir}/statistics/{chain_name}.json",
                               chain_result.out_statistics)

    recog_report = create_report(recog_results)
    tk.register_report(f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
                       values=recog_report, required=recog_report, update_frequency=60)
    report.register(f"guided_kmeans/{exp_dir}/report_{version}.txt", required=report, update_frequency=60)
    progress_report.register(f"guided_kmeans/{exp_dir}/convergence_{version}.txt",
                             required=progress_report, update_frequency=60)


def py():
    run()

"""
The GMM from scratch on LibriSpeech 960 h (2026-12-09).

A colleague's ``vq_gmm_silence_gmm_scratch`` (in her checkout) trains, on the ls-100h
VAD frames with silence kept, a GMM with every parameter estimated from the start:

* means: 512 random VAD frames (``RandomCentroidsJob``, seed 42), re-estimated;
* one full covariance, tied over the labels (``covariance="full"``, relevance inf),
  initialized from the VAD frames' global covariance, re-estimated;
* mixture weights: uniform, re-estimated;

inside the loops-only silence setup of ``gmm_weights/silence_am_scale``'s ``SCRATCH_ARMS``
(re-silenced 5-gram, S=2, speech loop 0.2061, silence loop 0.71 at ts 0.35, AM 0.35,
sentence end, online EM, EMA 0, mixture floor 1e-2, no over-relaxation). Exact to
update 80, pruned (beam 12.5) from update 60: flat at 10.6% free segmentation (her
2-state silence decoder) from update 120 on; supervised topline 9.6%.

This config is that recipe, argument for argument, on the whole training corpus:

**Data.** ``config/features/w2vu``' compat features - the same wav2vec-U features and
PCA as the ls-100h frames, made by this setup's own pipeline - of train-other-960
*minus cv* (cv's 2,786 utterances are LibriSpeech training audio; 287 of them sit in
train-clean-100, i.e. in every ls-100h run so far). 120 random shards, a batch is
``SHARDS_PER_BATCH`` = 3 of them: 40 updates per pass of ~3.6M frames each, the
ls-100h quarter's size (3.8M), so an update costs what it cost there and 160
updates are 4 passes over 960 h.

**Initialization** as hers, from the ls-100h VAD frames (random means, global
covariance): identical starting points, so the corpus is the one difference.

**Schedule.** Exact for ``EXACT_PASSES``, pruned from ``PRUNED_BRANCH_UPDATE`` (a
pass boundary, so the batches stay aligned; hers branched at 60 with 4 batches per
pass, which does not divide here) for ``PRUNED_PASSES``. Both unhashed.

**Decoding**, all at the training topology and AM 1.0 (the decode rule of
2026-11-09), silence kept:

* cv: the mean-pooled oracle segments (``per``) and free segmentation on the fixed
  10% (``states_*``), every ``DECODE_EVERY`` updates;
* dev-clean, dev-other, test-clean, test-other, full sets, at each chain's last
  update - the first numbers of this setup on the standard sets.

S=2 silence is simulated on RASR's one-state blank
(``silence_training.simulated_silence_scores``), as every silence decode in this
setup; her 10.6% comes from a RASR build with real 2-state silence, so the two are
not directly comparable. ``REFERENCES`` decodes two ls-100h models the same way as
the 960h chains - her GMM-scratch model at update 140 and this setup's weights-only
S=2 loops-only scratch model at update 160 (15.2%) - which is what the 960h numbers
are to be read against.

**Word-level decode** (added 2026-12-16): the official sets scored by WER, which needs
no lexicon on the reference side and so scores every utterance (the phoneme references
leave out the 4-6% with an out-of-lexicon word). The tree search with the LibriSpeech
word lexicon on this setup's phoneme inventory (``create_word_lexicon``) and the official
pruned trigram ``tgsmall`` as word LM. Two topologies:

* one state per phoneme and for silence, mean-duration-matched to the training topology
  (the tree search had no others until RASR 4dfd4ead); LM scale 0.7 from the dev grid;
* the training topology itself (added 2026-12-18, RASR's HMM search tree): ``WORD_STATES``
  tied states per phoneme looping with the training's speech loop, silence - the blank
  lemma, between words only, no LM cost - with as many states looping ``SILENCE_LOOP``.
  The step between two silence states is scored blank-to-blank, which RASR leaves free
  unless set; it gets the training's -ln(1 - q).

Stage ``word_check`` decodes ~100 dev-clean utterances with each; ``py`` tunes the LM
scale per topology on dev-clean and dev-other for the 960h model, and once it is set
(``WORD_LM_SCALE``, ``WORD_STATES_LM_SCALE``) decodes every model on all four sets.

What her setup has and this one does not: her commit on ``origin/guided_kmeans``
that reuses the Gaussian scores of the scoring step in the E-step (the full-covariance
Mahalanobis pass is most of the parent process' work, and here it runs twice), and the
supervised topline (it needs per-shard alignment labels).
"""

import math
from dataclasses import dataclass

from sisyphus import tk

from i6_core.corpus.segments import ShuffleAndSplitSegmentsJob
from i6_core.tools.download import DownloadJob

from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup import gmm_weights_training as train
from i6_experiments.example_setups.guided_kmeans.setup import silence_training as silence
from i6_experiments.example_setups.guided_kmeans.config.lm.vad_silence import vad_silence_lm
from i6_experiments.example_setups.guided_kmeans.setup.vq_training import silence_free_cv_features
from i6_experiments.example_setups.guided_kmeans.config.features.w2vu import EVAL_SETS, TRAIN_SHARDS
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
from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    GMM_ALIGNMENT_CV,
    INPUT_DATA as input_data,
    W2VU_PCA_COLLEAGUE,
)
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
    create_recog_rasr_config,
    create_word_lexicon,
)
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import SegmentedFeaturesFromAlignmentJob
from i6_experiments.example_setups.guided_kmeans.setup.w2vu_features import LS960_CV_SEGMENTS, w2vu_features

exp_dir = "vq_gmm_960h_gmm_scratch"
version = 1

# --- the recipe, as hers ----------------------------------------------------------------
SEED = 42
BONUS_FRACTION = 0.5
SILENCE_LOOP = silence.SILENCE_LOOP  # 0.71
EMA = EMAConfig(alpha=0.0)
MIXTURE_FLOOR = 1e-2
PRUNED_BEAM = 12.5

# --- 960 h --------------------------------------------------------------------------------
#: Shards per update step; 120 / 3 = 40 updates per pass of ~3.6M frames.
SHARDS_PER_BATCH = 3
assert TRAIN_SHARDS % SHARDS_PER_BATCH == 0
BATCHES_PER_PASS = TRAIN_SHARDS // SHARDS_PER_BATCH
#: Chunk tasks per update: a step is as large as an ls-100h quarter, so as many.
CHUNKS = 16
#: Unhashed. The 11/24 GB cards, as the ls-100h silence runs.
RQMT = dict(train.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb,gpu_24gb"])
#: Chunk tasks read their ~1/16 of a step's three shards straight off the volume
#: instead of first copying all three (7 GB) to every node - each step's shards are
#: new to every node, so the copy would never be reused. Unhashed.
CACHE_FEATURES = False

#: Passes; unhashed, extend by raising. 40 updates each.
EXACT_PASSES = 1
#: Update the pruned branch starts from; a pass boundary.
PRUNED_BRANCH_UPDATE = 40
assert PRUNED_BRANCH_UPDATE % BATCHES_PER_PASS == 0
#: Passes of the pruned branch, unhashed: to update 160 (= 4 passes over 960 h).
PRUNED_PASSES = 3
DECODE_EVERY = 10

# --- anchors: ls-100h models decoded exactly as the 960h chains ----------------------------
#: (label, model dir). Hers: the pruned branch's update 140 (her pass 20, batch 3), where
#: her table reads 10.6% and flat since 120. Ours: gmm_weights/silence_am_scale's S=2 loops-only
#: scratch arm, pruned branch, update 160 (15.2% training topology, VAD cv).
REFERENCES = [
    ("ls-100h GMM scratch (colleague), upd 140", tk.Path(
        "/work/asr4/lkleppel/experiments/20260520_unsupervised_asr/work/i6_experiments/example_setups"
        "/guided_kmeans/setup/chunked_clustering/GuidedClusteringEpochJob.Nn7J1Loc9w6R/output/model")),
    ("ls-100h weights-only S=2 scratch, upd 160", tk.Path(
        "/work/asr4/mann/experiments/2026-06-09--guided-k-means/work/i6_experiments/example_setups"
        "/guided_kmeans/setup/chunked_clustering/GuidedClusteringEpochJob.ZeGn0MUDe1ZY/output/model")),
]


# --- word-level decode ----------------------------------------------------------------------
#: The official LibriSpeech pruned trigram, "tgsmall" of Kaldi's recipe. The full 4-gram would
#: be loaded by each of the decode's 23 workers, which does not fit; a first-pass LM, as there.
WORD_LM_URL = "https://www.openslr.org/resources/11/3-gram.pruned.1e-7.arpa.gz"
#: One state per phoneme and for silence, keeping the 2-state training topology's mean
#: durations: 2 / (1 - p) frames, i.e. loop 1 - (1 - p) / 2 (speech p 0.2061, silence 0.71).
WORD_SPEECH_LOOP = 1.0 - (1.0 - 0.2061) / 2
WORD_SILENCE_LOOP = 1.0 - (1.0 - 0.71) / 2
#: LM scales tried on dev-clean and dev-other with the 960h model; a word LM's costs do not
#: transfer from the phoneme LM's, so the scale is tuned on dev and the test sets reported at it.
WORD_DEV_LM_SCALES = (0.5, 0.7, 1.0, 1.4, 2.0)
#: The scale picked on dev. None until then; set, every model is decoded on all four sets.
#: 0.7 (2026-12-17): dev-clean 17.5 / dev-other 25.9, against 18.2 / 26.0 at 1.0.
WORD_LM_SCALE = 0.7
WORD_BEAM = 1024
#: The training topology on the word level: states per phoneme and for silence.
WORD_STATES = train.NUM_STATES
#: Its LM scales on dev: the per-phoneme transition costs differ from the 1-state topology's
#: (loops 0.2061 instead of 0.603), so the optimum need not stay at 0.7.
WORD_STATES_DEV_LM_SCALES = (0.5, 0.7, 1.0)
#: Picked on dev; None until then.
WORD_STATES_LM_SCALE = None


def word_lm() -> tk.Path:
    job = DownloadJob(WORD_LM_URL, target_filename="3-gram.pruned.1e-7.arpa.gz")
    job.add_alias("datasets/LibriSpeech/lm/3-gram.pruned.1e-7")
    return job.out_file


def word_recog_config(lm_scale: float, num_states: int = 1) -> tk.Path:
    """The word decode: tree search over the word lexicon, word trigram, AM 1.0, the training's
    transition scale 0.35. ``num_states`` 1: the mean-matched one-state topology; above 1: the
    HMM tree with the training topology (module docstring)."""
    if num_states != 1:
        speech_loop = train.loop_for_lambda(train.bonus_lambda(BONUS_FRACTION), train.TRANSITION_SCALE)
        return create_recog_rasr_config(
            lm_scale=lm_scale,
            emission_scale=1.0,
            transition_scale=train.TRANSITION_SCALE,
            loop_probability=speech_loop,
            silence_loop_probability=SILENCE_LOOP,
            use_tree_search=True,
            hmm_tree=True,
            num_hmm_states=num_states,
            num_silence_hmm_states=num_states,
            # silence state j -> j + 1; raw score, before the transition scale
            transition_score_overrides={"blank_to_blank_score": -math.log(1.0 - SILENCE_LOOP)},
            lexicon_path=create_word_lexicon(),
            lm_path=word_lm(),
            use_eow_phonemes=False,
            max_beam_size=WORD_BEAM,
        )
    return create_recog_rasr_config(
        lm_scale=lm_scale,
        emission_scale=1.0,
        transition_scale=train.TRANSITION_SCALE,
        loop_probability=WORD_SPEECH_LOOP,
        silence_loop_probability=WORD_SILENCE_LOOP,
        use_tree_search=True,
        lexicon_path=create_word_lexicon(),
        lm_path=word_lm(),
        use_eow_phonemes=False,
        max_beam_size=WORD_BEAM,
    )


@dataclass(frozen=True)
class _Value:
    """Report column source reading ``row.values[key]`` (module level: reports are hashed)."""

    key: str

    def __call__(self, row):
        return row.values.get(self.key)


def _passes(row):
    return row.values.get("passes")


def _devtest_columns():
    return [Column(f"{key}_per", (key, "PER [\\%]"), _Value(f"{key}_per"), fmt="{:.1f}", block="devtest")
            for key in EVAL_SETS]


def training_shard_batches():
    """The 960h training features as ``BATCHES_PER_PASS`` batches of ``SHARDS_PER_BATCH`` shards."""
    job = w2vu_features("train-other-960", W2VU_PCA_COLLEAGUE, exclude_segments=LS960_CV_SEGMENTS,
                        num_shards=TRAIN_SHARDS)
    shards = job.out_hdf_files
    return [shards[i : i + SHARDS_PER_BATCH] for i in range(0, len(shards), SHARDS_PER_BATCH)]


def run(word_stage: str = "dev"):
    """:param word_stage: ``"check"`` - one word decode of ~100 dev-clean utterances;
    ``"dev"`` - the LM-scale grid on dev-clean/dev-other, plus all four sets for every
    model once ``WORD_LM_SCALE`` is set."""
    if word_stage not in ("check", "dev"):
        raise ValueError(f"word_stage={word_stage!r}")
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    train_config = train.recog_config(train.LM_SCALE, 0.0, 1.0, use_fb=True)
    ts = train.TRANSITION_SCALE
    speech_loop = train.loop_for_lambda(train.bonus_lambda(BONUS_FRACTION), ts)
    assert abs(speech_loop - 0.2061) < 1e-4, speech_loop

    # Her starting point, built from the same jobs: the ls-100h VAD frames.
    vad = silence.vad_frames()
    init_means = RandomCentroidsJob(vad.out_features, train.NUM_CODEWORDS, seed=SEED).out_centroids
    init_covs = DuplicateCovsJob(GlobalCovarianceJob(vad.out_features).out_cov, train.NUM_LABELS).out_covs
    uniform = NormalTableJob(train.NUM_LABELS, train.NUM_CODEWORDS, sigma=0.0, seed=train.SEED).out_table
    batches = training_shard_batches()

    def search(prune_beam=None):
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=vad_silence_lm(train.LM_ORDER),
            lexicon=fb_lexicon,
            lm_scale=train.LM_SCALE,
            emission_scale=1.0,
            loop_probability=speech_loop,
            silence_loop_probability=SILENCE_LOOP,
            transition_scale=ts,
            num_states=train.NUM_STATES,
            apply_sentence_end=True,
            batch_size=train.BATCH_SIZE,
            max_frames=train.MAX_FRAMES,
            checkpoint_interval=-1,
            storage_dtype="float32",
            exit_offset=None,
            prune_beam=prune_beam,
        )

    def flavor(centroids, covs, mixtures, backoff_fb):
        return label_covariance_flavor(
            centroids=centroids,
            covs=covs,
            mixtures=mixtures,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=train.NUM_LABELS,
            distance_scale=train.AM_SCALE,
            use_forward_backward=True,
            mixture_floor=MIXTURE_FLOOR,
            update_means=True,
            covariance="full",
            covariance_relevance=math.inf,
            num_workers=train.NUM_WORKERS,
            backoff_fb=backoff_fb,
        )

    def chain(name, chain_flavor, passes):
        return chunked_clustering(
            num_epochs=passes,
            batch_files=batches,
            cache_features=CACHE_FEATURES,
            flavor=chain_flavor,
            ema=EMA,
            num_chunks=CHUNKS,
            rqmt=RQMT,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=train.NUM_LABELS,
            distance_scale=train.AM_SCALE,
            use_forward_backward=True,
            rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
            num_workers=train.NUM_WORKERS,
            parent_threads=train.PARENT_THREADS,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
        )

    name = (f"ls960_gmm-scratch_means-rand{train.NUM_CODEWORDS}-seed{SEED}_cov-tied-full-init-global"
            f"_s-{train.NUM_STATES}_loops-ts-{ts:g}_p-{round(speech_loop, 4)}_q-{SILENCE_LOOP:g}"
            f"_online-shards{SHARDS_PER_BATCH}x{BATCHES_PER_PASS}_ema-{EMA.alpha:g}_lm-vadsil")
    result = chain(name, flavor(init_means, init_covs, uniform, search()), EXACT_PASSES)
    jobs = {k: job for k, job in enumerate(result.jobs, start=1)}

    # The pruned branch from the exact chain's model after PRUNED_BRANCH_UPDATE: all
    # three parameter sets, the same search with a beam (no accumulator state - a new
    # search is a branch, not a continuation, and at EMA 0 the state weighs nothing).
    start = jobs[PRUNED_BRANCH_UPDATE]
    pruned_name = f"{name}_branch-upd{PRUNED_BRANCH_UPDATE}_pruned-beam-{PRUNED_BEAM:g}"
    pruned_result = chain(
        pruned_name,
        flavor(start.artifact("centroids"), start.artifact("covs"), start.artifact("mixtures"),
               search(prune_beam=PRUNED_BEAM)),
        PRUNED_PASSES,
    )
    pruned_jobs = {PRUNED_BRANCH_UPDATE + k: job for k, job in enumerate(pruned_result.jobs, start=1)}

    # --- evaluation sets --------------------------------------------------------------------
    # cv with silence kept, exactly the sets gmm_weights/silence decodes on (the old
    # fairseq cv features; this pipeline's agree to ~1e-6).
    cv_segments = silence_free_cv_features().out_segments
    free_seg_segments = ShuffleAndSplitSegmentsJob(
        cv_segments,
        split={"decode": train.FREE_SEG_FRACTION, "rest": 1.0 - train.FREE_SEG_FRACTION},
    ).out_segments["decode"]
    pooled = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["cv"]["features"], alignment=GMM_ALIGNMENT_CV,
        exclude_labels=(), pooling="mean")
    frames = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["cv"]["features"], alignment=GMM_ALIGNMENT_CV,
        exclude_labels=(), pooling="none")
    pooled_set = DatasetConfig(audio_hdf_path=pooled.out_features,
                               sampling_method=SegmentFile(cv_segments), precomputed=True)
    frames_set = DatasetConfig(audio_hdf_path=frames.out_features,
                               sampling_method=SegmentFile(free_seg_segments), precomputed=True)
    # dev/test: whole sets, selected by their own segment lists (decode_and_score's
    # default whitelist names recordings, not segments, and would match nothing).
    eval_jobs = {key: w2vu_features(key, W2VU_PCA_COLLEAGUE) for key in EVAL_SETS}
    eval_sets = {key: DatasetConfig(audio_hdf_path=job.out_shards[0],
                                    sampling_method=SegmentFile(job.out_segments), precomputed=True)
                 for key, job in eval_jobs.items()}

    decode_config_rasr = train.recog_config(1.0, 0.0, None, use_fb=False)
    blank_scores = silence.simulated_silence_scores(
        speech_loop, 0.0, SILENCE_LOOP, 0.0, ts, train.NUM_STATES, decode_loop=speech_loop)
    topology_rasr = train.states_recog_config(
        train.NUM_STATES, speech_loop, forbid_blank=False, blank_scores=blank_scores)
    recog_results = []

    def cv_decodes(model_name, model_dir):
        """The standard decode on cv's oracle segments and the training topology on its
        free-segmentation frames, both with silence kept."""
        res = decode_and_score(
            f"{model_name}_ds-{train.BASE_DECODE_SCALE}_cv-vad", "cv",
            DecodeConfig(centroids=uniform, model_dir=model_dir, recog_rasr_config=decode_config_rasr,
                         distance_scale=train.BASE_DECODE_SCALE, num_workers=train.DECODE_WORKERS),
            pooled_set, rasr_path=tools.RASR_PATH, device="cpu", corpus_key="train-other-960")
        recog_results.append(res)
        values = train.states_values(f"{model_name}_cv-vad", uniform, model_dir, frames_set,
                                     train.NUM_STATES, speech_loop, forbid_blank=False,
                                     blank_scores=blank_scores)
        return res, values

    def devtest_decodes(model_name, model_dir):
        values = {}
        for key, dataset in eval_sets.items():
            res = decode_and_score(
                f"{model_name}_states-{train.NUM_STATES}_loop-{round(speech_loop, 4)}"
                f"_am-{train.STATES_DECODE_AM}_sil-simulated_{key}", key,
                DecodeConfig(centroids=uniform, model_dir=model_dir, recog_rasr_config=topology_rasr,
                             distance_scale=train.STATES_DECODE_AM, num_workers=train.DECODE_WORKERS),
                dataset, rasr_path=tools.RASR_PATH_HMM_STATES, device="cpu", corpus_key=key)
            recog_results.append(res)
            values[f"{key}_per"] = res.per
            tk.register_output(f"guided_kmeans/{exp_dir}/per/{model_name}_{key}_per", res.per)
        return values

    # --- reports ----------------------------------------------------------------------------
    passes = Column("passes", ("Corpus", "passes"), _passes, fmt="{:g}")
    update = relabel("epoch", "Update")
    silence_columns = [
        statistic("silence_share_soft", ("Sil.", "share [%]"), fmt="{:.1f}", scale=100),
        statistic("silence_share_argmax", ("Sil. share", "argmax [%]"), fmt="{:.1f}", scale=100),
        statistic("silence_duration_argmax", ("Sil. dur.", "(argmax)"), fmt="{:.2f}"),
        statistic("speech_duration_argmax", ("Phon. dur.", "(argmax)"), fmt="{:.2f}"),
    ]
    report = TextTableReport(
        columns=[param("run", header=("Run",)), update, passes, "per", "del", "ins", "sub"]
                + train.STATES_COLUMNS + _devtest_columns() + ["posterior_entropy"] + silence_columns,
        sort_by=["run"],
        drop_empty_rows=True,
        title=(
            "GMM from scratch (random means, tied full covariance, all trained; loops-only S=2, "
            "re-silenced 5-gram, ts = AM = 0.35, online EM) on LibriSpeech 960 h minus cv, "
            f"{BATCHES_PER_PASS} updates per pass. Silence kept everywhere. PER = cv, mean-pooled "
            "oracle segments, AM 1.0; Train-topo. = cv free segmentation (10%), training topology "
            "with simulated 2-state silence, AM 1.0; dev/test = the same, whole sets. ls-100h rows: "
            "models trained on ls-100h, decoded identically."
        ),
    )
    progress_report = TextTableReport(
        columns=[param("run", header=("Run",)), update, passes, "posterior_entropy",
                 "cluster_perplexity"] + silence_columns + ["boundary_rate", "dead_clusters"],
        sort_by=["run"],
        drop_empty_rows=True,
        title="Per-update convergence of the 960h GMM-from-scratch chains (a row: the job of that "
              "update, measured with the previous model on that step's three shards).",
    )

    # dev/test at the last update of the pruned chain only: the exact chain stops early
    # and exists to check that the beam tracks it.
    chains = [("960h exact", name, jobs, result, False),
              (f"960h pruned (beam {PRUNED_BEAM:g}) from {PRUNED_BRANCH_UPDATE}", pruned_name,
               pruned_jobs, pruned_result, True)]
    for run_label, chain_name, chain_jobs, chain_result, with_devtest in chains:
        statistics = {k: job.out_statistics for k, job in chain_jobs.items()}
        stats = clustering_statistics_per_epoch(statistics, name=chain_name, epoch_offset=1, lexicon=lexicon)
        progress = clustering_statistics_per_epoch(statistics, name=chain_name, epoch_offset=0, lexicon=lexicon)
        for k in chain_jobs:
            progress_report.add_row(params={"run": run_label}, epoch=k, statistics=progress,
                                    values={"passes": k / BATCHES_PER_PASS})
        first, last = min(chain_jobs), max(chain_jobs)
        for k in range(first - 1 + DECODE_EVERY - (first - 1) % DECODE_EVERY, last + 1, DECODE_EVERY):
            model_name = f"{chain_name}_upd-{k}"
            res, values = cv_decodes(model_name, chain_jobs[k].out_model)
            if with_devtest and k == last:
                values.update(devtest_decodes(model_name, chain_jobs[k].out_model))
            report.add_row(result=res, params={"run": run_label}, epoch=k, statistics=stats,
                           values={**values, "passes": k / BATCHES_PER_PASS})
        tk.register_output(f"guided_kmeans/{exp_dir}/statistics/{chain_name}.json", chain_result.out_statistics)

    for label, model_dir in REFERENCES:
        model_name = "ref_" + label.split(",")[0].replace(" ", "-").replace("(", "").replace(")", "")
        res, values = cv_decodes(model_name, model_dir)
        values.update(devtest_decodes(model_name, model_dir))
        report.add_row(result=res, params={"run": label}, values=values)

    recog_report = create_report(recog_results)
    tk.register_report(f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
                       values=recog_report, required=recog_report, update_frequency=60)
    report.register(f"guided_kmeans/{exp_dir}/report_{version}.txt", required=report, update_frequency=60)
    progress_report.register(f"guided_kmeans/{exp_dir}/convergence_{version}.txt",
                             required=progress_report, update_frequency=60)

    # --- word-level decode: WER on the official sets ------------------------------------
    final_update = max(pruned_jobs)
    final_name = f"{pruned_name}_upd-{final_update}"
    final_model = pruned_jobs[final_update].out_model

    def word_decode(model_name, model_dir, key, dataset, lm_scale, num_states=1):
        if num_states == 1:
            topology, rasr_path, out = "tree-1state", tools.RASR_PATH, f"lm-{lm_scale:g}"
        else:
            topology = f"hmmtree-{num_states}state-train-topology"
            rasr_path, out = tools.RASR_PATH_HMM_STATES, f"states-{num_states}_lm-{lm_scale:g}"
        res = decode_and_score(
            f"{model_name}_words_{topology}_tgsmall-lm-{lm_scale:g}_{key}", key,
            DecodeConfig(centroids=uniform, model_dir=model_dir,
                         recog_rasr_config=word_recog_config(lm_scale, num_states), distance_scale=1.0,
                         num_workers=train.DECODE_WORKERS),
            dataset, rasr_path=rasr_path, device="cpu", corpus_key=key, reference="words")
        tk.register_output(f"guided_kmeans/{exp_dir}/wer/{model_name}_{out}_{key}_wer", res.per)
        return res

    if word_stage == "check":
        check_segments = ShuffleAndSplitSegmentsJob(
            eval_jobs["dev-clean"].out_segments, split={"check": 0.04, "rest": 0.96},
        ).out_segments["check"]
        check_set = DatasetConfig(audio_hdf_path=eval_jobs["dev-clean"].out_shards[0],
                                  sampling_method=SegmentFile(check_segments), precomputed=True)
        word_decode(final_name, final_model, "dev-clean", check_set, 1.0)
        word_decode(final_name, final_model, "dev-clean", check_set, 1.0, num_states=WORD_STATES)
        return

    word_report = TextTableReport(
        columns=[param("run", header=("Run",)), param("topology", header=("Topology",)),
                 param("lm_scale", header=("Word LM", "scale"))]
                + [Column(f"{key}_wer", (key, "WER [\\%]"), _Value(f"{key}_wer"), fmt="{:.1f}")
                   for key in EVAL_SETS],
        sort_by=["topology", "run", "lm_scale"],
        drop_empty_rows=True,
        title=("Word-level decode: tree search with the LibriSpeech word lexicon and the pruned "
               "trigram (tgsmall), AM 1.0, ts "
               f"{train.TRANSITION_SCALE}. 1 state: one state per phoneme and silence with the "
               f"training's mean durations (loops {WORD_SPEECH_LOOP:.3f} / {WORD_SILENCE_LOOP:.3f}); "
               f"{WORD_STATES} states: the training topology on RASR's HMM tree (loops "
               f"{speech_loop:.4f} / {SILENCE_LOOP:g}), silence between words only. WER on whole "
               "sets, OOV words included. LM scale tuned per topology on dev with the 960h model."),
    )
    models = [("960h", final_name, final_model)] + [
        (label, "ref_" + label.split(",")[0].replace(" ", "-").replace("(", "").replace(")", ""), model_dir)
        for label, model_dir in REFERENCES]
    for num_states, dev_scales, final_scale in ((1, WORD_DEV_LM_SCALES, WORD_LM_SCALE),
                                                (WORD_STATES, WORD_STATES_DEV_LM_SCALES, WORD_STATES_LM_SCALE)):
        topology = f"{num_states} state{'s' if num_states > 1 else ''}"
        for lm_scale in dev_scales:
            values = {f"{key}_wer": word_decode(final_name, final_model, key, eval_sets[key], lm_scale,
                                                num_states).per
                      for key in ("dev-clean", "dev-other")}
            word_report.add_row(params={"run": "960h, dev tuning", "topology": topology, "lm_scale": lm_scale},
                                values=values)
        if final_scale is not None:
            for label, model_name, model_dir in models:
                values = {f"{key}_wer": word_decode(model_name, model_dir, key, eval_sets[key], final_scale,
                                                    num_states).per
                          for key in EVAL_SETS}
                word_report.add_row(params={"run": label, "topology": topology, "lm_scale": final_scale},
                                    values=values)
    word_report.register(f"guided_kmeans/{exp_dir}/word_report_{version}.txt", required=word_report,
                         update_frequency=60)


def word_check():
    """One word decode of ~100 dev-clean utterances with the 960h model: the lexicon's
    label mapping, the search's speed and the hypothesis format, before the grid."""
    run(word_stage="check")


def py():
    run()

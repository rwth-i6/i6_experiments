"""Trained loop probabilities with the full GMM on LibriSpeech 960 h: stages 1 and 2.

Set up 2026-12-14. The method for the paper is ``vq_gmm_960h_gmm_scratch``: means,
tied full covariance and mixture weights all trained from scratch, loops-only S=2
silence setup, online over 120 shards (40 updates per pass). It converged at 9.2% free
segmentation on cv (training topology, AM 1.0) from update ~90, and 8.1 / 11.5 / 8.2 /
11.6 on dev-clean / dev-other / test-clean / test-other at update 160.

**Its two loops were set by hand, with supervision.** The speech loop (0.2061 at ts
0.35) is the bonus-0.5 value of a PER sweep on weights-only models, and the silence loop
(0.71) matches the alignment's silence runs. The silence-free ls-100 study
(``vq_gmm_tau_trained_loops``, findings in its docstring) found three things:

- With the topology normalized (ts 1, loop ``p_eff = sigmoid(ts logit p)``),
  likelihood ranks every converged model above every stuck one.
- The raw-p EM of ts 0.35 drifts to p = 0.5 from any start.
- At the converged models the ML loop lands ~10% long: 4.3-4.5 frames per phoneme.

Here the same questions are asked for the full GMM, with silence.

**Normalization with two loops.** Tempering gives every frame a factor ``c(p) = p^ts +
(1-p)^ts`` for its own loop. Speech and silence loops differ, so this is no longer one
constant per path: at the recipe's loops a silence frame gets ``log c(0.71) - log
c(0.2061)`` = +0.025 nats over a speech frame, a silence prior that does not come from
the data. The normalized recipe (speech p_eff 0.3841, silence q_eff 0.5777 at ts 1) drops
it. Its posterior is therefore the recipe's up to that bias, not exactly, which is why
stage 2 has a normalized fixed-loop control.

**Stage 1: profile likelihood (cheap).** One E-step per (model, loop pair), counts on
(``speech_silence`` tying), on a fixed sample: ``PROFILE_FRACTION`` of shard
``PROFILE_SHARD``'s utterances (~300k frames, the ls-100 study's sample size; training
data, as there). Models: the exact chain at updates 20 (classes forming, 78% free-seg.)
and 40 (68%, the pruned branch point); the pruned chain at 60 (mid-takeoff, 47%) and 160
(converged, 9.2%). Loops, at ts 1:

- the speech loop over S=2 bonus fractions +-0.75 (p_eff 0.33-0.67), silence at the
  recipe's 0.5777;
- the silence loop over ``PROFILE_SILENCE_GRID`` (generative means 3.6-12.5 frames),
  speech at the recipe's 0.3841;
- per model one check row at the recipe's own tempered loops (ts 0.35).

Each E-step's ``topology_p_speech`` / ``topology_p_silence`` is the normalized EM update
of both loops from its counts. Its fixed point is where joint EM on the loops alone would
stop, and its LL is the profile along the slice.

**AM 1.0 rows (added 2026-12-16).** The same two grids at training AM 1.0 on the update-40
and converged models (``PROFILE_AM``). With the GMM's normalized densities, LM 1 and ts 1,
that objective is a proper likelihood, the one where ML on the loops should be
consistent. At AM 0.35 the LM's per-phoneme cost weighs 1/0.35 = 2.9 times as much
against the acoustics, and the loop is the free parameter that can absorb that. The
prediction is that the ML loops at AM 1.0 sit nearer the reference durations (speech
3.99 frames).

*v1 failed (2026-12-15):* its sample came from the corpus segment list, and
``HDFFeatureSource`` refuses listed segments that its file lacks. It now comes from the
shard's own tags (``HdfSegmentSampleJob``).

*Reading:* as on ls-100, does the converged model beat the earlier ones once each gets
its best loops? And where does ML put speech and silence for the GMM: 4.3 frames per
phoneme as weights-only did, or nearer 3.99? The recipe's posterior runs 3.98 (speech)
and 8.0 (silence) frames in the argmax.

**Stage 2: is the converged GMM a joint-ML fixed point?** Branches from the pruned
chain's update 160, ``BRANCH_UPDATES`` online updates over the first batches of a new
pass:

- ``trained``: both loops trained by normalized EM (``speech_silence``, floor 1,000
  frames), exact (``train_topology`` refuses pruning), starting at the normalized
  recipe loops;
- ``fixed, normalized``: the same loops held fixed, pruned (beam 12.5), for PER and
  durations only (a pruned LL is a lower bound).

Decodes every ``BRANCH_DECODE_EVERY`` updates (cv standard and training topology, as
the 960h config's), dev/test at the last. They use RASR's fixed loops at the recipe's
values, so trained loops reach them only through the emissions. The source's own decodes
at 160 are the 960h config's finished jobs.

*Stage 2 at AM 0.35, result (2026-12-16):* ML on the loops is not stable there.
- Over 20 updates the speech loop went 0.49 -> 0.56 (posterior 4.2 -> 4.8 frames per
  phoneme) and silence 0.75 -> 0.79.
- Free segmentation went 9.2 -> 12.7 (Del 3.8 -> 7.0), and dev-clean / dev-other /
  test-clean / test-other 8.1 / 11.5 / 8.2 / 11.6 -> 11.5 / 14.6 / 11.4 / 14.8.
- The oracle-segment decode also got worse (10.9 -> 11.6). The fixed normalized control
  held: 9.2, and 8.1 / 11.4 / 8.2 / 11.4.

**Stage 2 at AM 1.0 (added 2026-12-16).** The same two arms at training AM ``BRANCH_AM``
= 1.0, where the objective is a proper likelihood (GMM densities, LM 1, normalized
transitions at ts 1). The fixed arm asks whether AM 1.0 itself is stable for the GMM.
The trained arm asks whether ML on the loops is stable at AM 1.0. The hypothesis is
that AM 0.35 over-weights the LM's per-phoneme cost 2.9x and the loops absorb that,
while at AM 1.0 they settle near the reference durations. The scale jumps 0.35 -> 1.0 at
once (posteriors ~2.9x sharper), so the first updates' mixture step size and the
weights at the floor are worth a look. If it overshoots, the cautious version is a ramp
0.35 -> 0.5 -> 0.7 -> 1.0.

**Checks of AM 1.0 against 0.35 (added 2026-12-18).**
- The fixed AM 1.0 arm again with the beam scaled to the AM, ``CONTROL_BEAM_AM1`` = 36 nats
  (12.5 / 0.35): at 12.5 the AM 1.0 E-step kept ~25 states per frame.
- A decode-scale sweep (``DECODE_SWEEP_AMS`` 0.7 / 1.4, next to the existing 1.0) of the AM
  0.35 source and every AM 1.0 model's last update, cv only, each at its own loops
  (``decode_sweep_1.txt``). A single decode point may favour one training scale.

Cost: an exact 960h update took 7.2 GPU-h (16 chunks, ~30 min each), pruned 1.2, and
counts add ~15%. Stage 1: 76 E-steps on ~1/12 of an update's frames, ~1 GPU-h each with
start-up, ~80 GPU-h. Stage 2: per AM, 20 exact updates ~165 GPU-h and the pruned control
~25. Decodes on CPU.

Stage 3 (from scratch with unsupervised start loops) is ``vq_gmm_960h_trained_loops_scratch``.
"""

import math
from types import SimpleNamespace

from sisyphus import tk

from i6_core.corpus.segments import ShuffleAndSplitSegmentsJob

from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config import vq_gmm_tau_silence as silence
from i6_experiments.example_setups.guided_kmeans.config import vq_gmm_960h_gmm_scratch as l960
from i6_experiments.example_setups.guided_kmeans.config.vq_gmm_tau_silence_lm import vad_silence_lm
from i6_experiments.example_setups.guided_kmeans.config.vq_unsupervised import silence_free_cv_features
from i6_experiments.example_setups.guided_kmeans.config.w2vu_features import EVAL_SETS, TRAIN_SHARDS
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.flavors import (
    BackoffFBSearch,
    label_covariance_flavor,
)
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    DuplicateCovsJob,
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
)
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import SegmentedFeaturesFromAlignmentJob
from i6_experiments.example_setups.guided_kmeans.setup.w2vu_features import (
    LS960_CV_SEGMENTS,
    HdfSegmentSampleJob,
    w2vu_features,
)

exp_dir = "vq_gmm_960h_trained_loops"
version = 1

TS = bonus.TRANSITION_SCALE
TS_NORMALIZED = 1.0
S = bonus.NUM_STATES


def effective(raw_loop: float) -> float:
    """The loop at ts 1 with the same posterior as ``raw_loop`` at ts 0.35 (speech-only)."""
    return 1.0 / (1.0 + math.exp(-TS * math.log(raw_loop / (1.0 - raw_loop))))


def tempered(p_eff: float) -> float:
    """The inverse: the raw loop at ts 0.35 for a normalized ``p_eff`` (RASR's decodes)."""
    return 1.0 / (1.0 + math.exp(-math.log(p_eff / (1.0 - p_eff)) / TS))


#: The 960h recipe's loops, raw at ts 0.35 and normalized.
RECIPE_SPEECH_RAW = bonus.loop_for_lambda(bonus.bonus_lambda(l960.BONUS_FRACTION), TS)
RECIPE_SILENCE_RAW = l960.SILENCE_LOOP
RECIPE_SPEECH = bonus.loop_for_lambda(bonus.bonus_lambda(l960.BONUS_FRACTION), TS_NORMALIZED)
RECIPE_SILENCE = round(effective(RECIPE_SILENCE_RAW), 4)

# --- stage 1 --------------------------------------------------------------------------------
#: ``(chain, update)`` of the 960h config's models.
PROFILE_MODELS = [("exact", 20), ("exact", 40), ("pruned", 60), ("pruned", 160)]
#: Speech grid as S=2 bonus fractions (p_eff = sigmoid(bonus_lambda(f))), silence at the recipe's.
PROFILE_SPEECH_GRID = [0.75, 0.5, 0.25, 0.0, -0.25, -0.5, -0.75]
#: Silence grid as q_eff, speech at the recipe's (generative means 3.6 - 12.5 frames).
PROFILE_SILENCE_GRID = [0.45, 0.65, 0.72, 0.78, 0.84]
PROFILE_SHARD = 0
PROFILE_FRACTION = 0.25
PROFILE_SEED = 1
#: Training AM scales of the profile, and the models each is measured on. AM 1.0 (added
#: 2026-12-16): with the GMM's normalized densities, LM 1 and ts 1 the objective is a
#: proper likelihood, where ML on the loops should be consistent.
PROFILE_AM = {bonus.AM_SCALE: PROFILE_MODELS, 1.0: [("exact", 40), ("pruned", 160)]}
PROFILE_TYING = "speech_silence"
PROFILE_CHUNKS = 2

# --- stage 2 --------------------------------------------------------------------------------
BRANCH_FROM = 160
#: Unhashed: raising it continues (one chain of 40-update passes underneath).
BRANCH_UPDATES = 20
BRANCH_DECODE_EVERY = 5
BRANCH_TYING = "speech_silence"
BRANCH_MIN_FRAMES = 1_000.0
CONTROL_BEAM = l960.PRUNED_BEAM
#: Step 2 of 2026-12-16: the same branch at training AM 1.0, loops fixed (pruned) or
#: trained (exact). The jump 0.35 -> 1.0 is taken in one step; watch the first update.
BRANCH_AM = 1.0
#: Decodes of a branch's last model at the loops it trained with (normalized, ts 1),
#: next to the recipe-loop decodes: ``{run label: (speech p_eff, silence q_eff)}``. The AM 1.0
#: trained branch's update-180 model was trained under update 179's loops (2026-12-17); the
#: fixed AM 1.0 branch's are the normalized recipe loops. Silence is scored exactly for the
#: normalized topology (``simulated_silence_scores`` at training ts 1).
#: The fixed AM 1.0 arm again, with the beam scaled to the AM (2026-12-18): 12.5 nats was
#: calibrated at AM 0.35 and keeps only ~25 states/frame at AM 1.0 (0-2 dead utterances per
#: update); 12.5 / 0.35 = 36 keeps the same relative width.
CONTROL_BEAM_AM1 = 36.0
OWN_LOOP_DECODES = {
    f"AM {BRANCH_AM:g}, trained (normalized EM)": (0.5092, 0.7389),
    f"AM {BRANCH_AM:g}, fixed, normalized (pruned)": (RECIPE_SPEECH, RECIPE_SILENCE),
    f"AM {BRANCH_AM:g}, fixed, normalized (pruned, beam {CONTROL_BEAM_AM1:g})":
        (RECIPE_SPEECH, RECIPE_SILENCE),
}
#: Decode-scale sweep (2026-12-18), cv only, each model at its own loops: does the AM 0.35
#: model beat the AM 1.0 ones at their best decode scale too? AM 1.0 is the existing decode.
DECODE_SWEEP_AMS = [0.7, 1.4]


def build_setup():
    """Everything the 960h config builds, argument for argument (so its chains and decodes
    are its finished jobs), generalized to any loops and transition scale. Shared with
    ``vq_gmm_960h_trained_loops_scratch``."""
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    train_config = bonus._recog_config(bonus.LM_SCALE, 0.0, 1.0, use_fb=True)

    vad = silence.vad_frames()
    init_means = RandomCentroidsJob(vad.out_features, bonus.NUM_CODEWORDS, seed=l960.SEED).out_centroids
    init_covs = DuplicateCovsJob(GlobalCovarianceJob(vad.out_features).out_cov, bonus.NUM_LABELS).out_covs
    uniform = NormalTableJob(bonus.NUM_LABELS, bonus.NUM_CODEWORDS, sigma=0.0, seed=bonus.SEED).out_table
    train_job = w2vu_features("train-other-960", W2VU_PCA_COLLEAGUE, exclude_segments=LS960_CV_SEGMENTS,
                              num_shards=TRAIN_SHARDS)
    batches = l960.training_shard_batches()

    def search(speech, silence_loop, ts=TS, prune_beam=None, train_topology=None,
               min_frames=None, **extra):
        """``extra``: further ``BackoffFBSearch`` fields, e.g. ``topology_count_target``."""
        topology = {} if train_topology is None else dict(
            train_topology=train_topology,
            **({} if min_frames is None else {"topology_min_frames": min_frames}))
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=vad_silence_lm(bonus.LM_ORDER),
            lexicon=fb_lexicon,
            lm_scale=bonus.LM_SCALE,
            emission_scale=1.0,
            loop_probability=speech,
            silence_loop_probability=silence_loop,
            transition_scale=ts,
            num_states=S,
            apply_sentence_end=True,
            batch_size=bonus.BATCH_SIZE,
            max_frames=bonus.MAX_FRAMES,
            checkpoint_interval=-1,
            storage_dtype="float32",
            exit_offset=None,
            prune_beam=prune_beam,
            **topology,
            **extra,
        )

    def flavor(centroids, covs, mixtures, backoff_fb, am=bonus.AM_SCALE):
        return label_covariance_flavor(
            centroids=centroids,
            covs=covs,
            mixtures=mixtures,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=bonus.NUM_LABELS,
            distance_scale=am,
            use_forward_backward=True,
            mixture_floor=l960.MIXTURE_FLOOR,
            update_means=True,
            covariance="full",
            covariance_relevance=math.inf,
            num_workers=bonus.NUM_WORKERS,
            backoff_fb=backoff_fb,
        )

    def flavor_from(job, backoff_fb, am=bonus.AM_SCALE):
        return flavor(job.artifact("centroids"), job.artifact("covs"), job.artifact("mixtures"),
                      backoff_fb, am)

    common = dict(
        recognition_config=train_config,
        lexicon=lexicon,
        num_clusters=bonus.NUM_LABELS,
        distance_scale=bonus.AM_SCALE,
        use_forward_backward=True,
        rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
        num_workers=bonus.NUM_WORKERS,
        parent_threads=bonus.PARENT_THREADS,
    )

    def chain(alias_dir, name, chain_flavor, passes, rqmt=l960.RQMT, am=bonus.AM_SCALE):
        """An online chain over the 960h shard batches, as the 960h config's. ``am`` must
        match the flavor's."""
        return chunked_clustering(
            num_epochs=passes,
            batch_files=batches,
            cache_features=l960.CACHE_FEATURES,
            flavor=chain_flavor,
            ema=l960.EMA,
            num_chunks=l960.CHUNKS,
            rqmt=rqmt,
            alias_prefix=f"guided_kmeans/{alias_dir}/{name}",
            **{**common, "distance_scale": am},
        )

    # The 960h config's chains (all finished: exact to 40, pruned to 160).
    source_name = (
        f"ls960_gmm-scratch_means-rand{bonus.NUM_CODEWORDS}-seed{l960.SEED}_cov-tied-full-init-global"
        f"_s-{S}_loops-ts-{TS:g}_p-{round(RECIPE_SPEECH_RAW, 4)}_q-{RECIPE_SILENCE_RAW:g}"
        f"_online-shards{l960.SHARDS_PER_BATCH}x{l960.BATCHES_PER_PASS}_ema-{l960.EMA.alpha:g}_lm-vadsil")
    exact = chain(l960.exp_dir, source_name,
                  flavor(init_means, init_covs, uniform, search(RECIPE_SPEECH_RAW, RECIPE_SILENCE_RAW)),
                  l960.EXACT_PASSES)
    exact_jobs = {k: job for k, job in enumerate(exact.jobs, start=1)}
    pruned_name = f"{source_name}_branch-upd{l960.PRUNED_BRANCH_UPDATE}_pruned-beam-{l960.PRUNED_BEAM:g}"
    pruned = chain(l960.exp_dir, pruned_name,
                   flavor_from(exact_jobs[l960.PRUNED_BRANCH_UPDATE],
                               search(RECIPE_SPEECH_RAW, RECIPE_SILENCE_RAW, prune_beam=l960.PRUNED_BEAM)),
                   l960.PRUNED_PASSES)
    pruned_jobs = {l960.PRUNED_BRANCH_UPDATE + k: job for k, job in enumerate(pruned.jobs, start=1)}

    # cv with silence kept and dev/test, as the 960h config decodes them.
    cv_segments = silence_free_cv_features().out_segments
    free_seg_segments = ShuffleAndSplitSegmentsJob(
        cv_segments,
        split={"decode": bonus.FREE_SEG_FRACTION, "rest": 1.0 - bonus.FREE_SEG_FRACTION},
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
    eval_jobs = {key: w2vu_features(key, W2VU_PCA_COLLEAGUE) for key in EVAL_SETS}
    eval_sets = {key: DatasetConfig(audio_hdf_path=job.out_shards[0],
                                    sampling_method=SegmentFile(job.out_segments), precomputed=True)
                 for key, job in eval_jobs.items()}
    decode_config_rasr = bonus._recog_config(1.0, 0.0, None, use_fb=False)

    def decode_topology(speech, silence_loop, train_ts):
        """RASR's training-topology decode for loops trained at ``train_ts``: raw loops at
        ts 0.35 as they are, normalized ones (``train_ts`` 1) through their tempered
        speech loop, with silence scored exactly by ``simulated_silence_scores``."""
        decode_loop = speech if train_ts == TS else tempered(speech)
        blank_scores = silence.simulated_silence_scores(
            speech, 0.0, silence_loop, 0.0, train_ts, S, decode_loop=decode_loop)
        return decode_loop, blank_scores, bonus.states_recog_config(
            S, decode_loop, forbid_blank=False, blank_scores=blank_scores)

    def cv_decodes(model_name, model_dir, speech=RECIPE_SPEECH_RAW, silence_loop=RECIPE_SILENCE_RAW,
                   train_ts=TS, am=None):
        """The standard decode (oracle segments) and the training topology (free
        segmentation) on cv, silence kept. The defaults are the recipe's raw loops; ``am``
        sets both decodes' AM scale (None: the decode rule's 1.0, as every config's)."""
        std_am = bonus.BASE_DECODE_SCALE if am is None else am
        res = decode_and_score(
            f"{model_name}_ds-{std_am}_cv-vad", "cv",
            DecodeConfig(centroids=uniform, model_dir=model_dir, recog_rasr_config=decode_config_rasr,
                         distance_scale=std_am, num_workers=bonus.DECODE_WORKERS),
            pooled_set, rasr_path=tools.RASR_PATH, device="cpu", corpus_key="train-other-960")
        decode_loop, blank_scores, _ = decode_topology(speech, silence_loop, train_ts)
        if am is None:
            values = bonus.states_values(f"{model_name}_cv-vad", uniform, model_dir, frames_set,
                                         S, decode_loop, forbid_blank=False, blank_scores=blank_scores)
        else:
            values = bonus.states_columns(bonus.states_decode(
                f"{model_name}_cv-vad", uniform, model_dir, frames_set, S, decode_loop,
                forbid_blank=False, am_scale=am, blank_scores=blank_scores))
        return res, values

    def devtest_decodes(model_name, model_dir, speech=RECIPE_SPEECH_RAW,
                        silence_loop=RECIPE_SILENCE_RAW, train_ts=TS):
        decode_loop, _, topology_rasr = decode_topology(speech, silence_loop, train_ts)
        values, results = {}, []
        for key, dataset in eval_sets.items():
            res = decode_and_score(
                f"{model_name}_states-{S}_loop-{round(decode_loop, 4)}"
                f"_am-{bonus.STATES_DECODE_AM}_sil-simulated_{key}", key,
                DecodeConfig(centroids=uniform, model_dir=model_dir, recog_rasr_config=topology_rasr,
                             distance_scale=bonus.STATES_DECODE_AM, num_workers=bonus.DECODE_WORKERS),
                dataset, rasr_path=tools.RASR_PATH_HMM_STATES, device="cpu", corpus_key=key)
            results.append(res)
            values[f"{key}_per"] = res.per
        return values, results

    return SimpleNamespace(
        lexicon=lexicon, train_config=train_config, common=common, init_means=init_means,
        init_covs=init_covs, uniform=uniform, train_job=train_job, batches=batches,
        search=search, flavor=flavor, flavor_from=flavor_from, chain=chain,
        source_name=source_name, exact_jobs=exact_jobs, pruned_name=pruned_name,
        pruned_jobs=pruned_jobs, cv_decodes=cv_decodes, devtest_decodes=devtest_decodes,
    )


def devtest_columns():
    return [Column(f"{key}_per", (key, "PER [\\%]"), l960._Value(f"{key}_per"), fmt="{:.1f}",
                   block="devtest") for key in EVAL_SETS]


def loop_columns():
    """The loops each update's counts set (normalized EM), and the posterior durations."""
    return [
        statistic("topology_p_speech", ("EM p", "speech"), fmt="{:.4f}"),
        statistic("topology_p_silence", ("EM q", "silence"), fmt="{:.4f}"),
        statistic("topology_mean_duration", ("Frames /", "E[K]"), fmt="{:.2f}"),
    ]


def silence_columns():
    return [
        statistic("silence_share_soft", ("Sil.", "share [%]"), fmt="{:.1f}", scale=100),
        statistic("silence_duration_argmax", ("Sil. dur.", "(argmax)"), fmt="{:.2f}"),
        statistic("speech_duration_argmax", ("Phon. dur.", "(argmax)"), fmt="{:.2f}"),
    ]


def run():
    st = build_setup()
    recog_results = []
    source = {"exact": st.exact_jobs, "pruned": st.pruned_jobs}

    # --- stage 1 ----------------------------------------------------------------------------
    shard = st.train_job.out_hdf_files[PROFILE_SHARD]
    # From the shard's own tags: HDFFeatureSource refuses listed segments its files lack
    # (v1 sampled the corpus list, and every E-step failed on that).
    sample = HdfSegmentSampleJob([shard], PROFILE_FRACTION, seed=PROFILE_SEED).out_segments
    profile_report = TextTableReport(
        columns=[param("model", header=("Model",)), param("am", header=("AM",), fmt="{:g}"),
                 param("ts", header=("ts",), fmt="{:g}"),
                 param("speech", header=("Speech", "p_eff"), fmt="{:.4f}"),
                 param("silence", header=("Silence", "q_eff"), fmt="{:.4f}")]
                + loop_columns() + silence_columns() + ["posterior_entropy", "log_likelihood"],
        sort_by=["model", "am", "ts", "silence", "speech"],
        drop_empty_rows=True,
        title=(
            f"Profile likelihood of the 960h GMM: one E-step per (model, loops) on "
            f"{PROFILE_FRACTION:.0%} of training shard {PROFILE_SHARD}, speech and silence "
            f"counted apart. ts 1 rows: the normalized topology (compare their LL across "
            f"models and loops). ts {TS:g} row: the recipe's own (raw speech "
            f"{RECIPE_SPEECH_RAW:.4f}, silence {RECIPE_SILENCE_RAW:g}). EM p / q: the "
            f"normalized update from these counts; EM on the loops alone stops where they "
            f"equal the row's loops."
        ),
    )

    def profile(chain_label, update, speech, silence_loop, ts, am):
        job = source[chain_label][update]
        name = (f"{st.source_name}_{chain_label}-upd{update}_profile-shard{PROFILE_SHARD}"
                f"-{PROFILE_FRACTION:g}-seed{PROFILE_SEED}_am-{am:g}_p-{round(speech, 4)}"
                f"_q-{round(silence_loop, 4)}_ts-{ts:g}")
        e_step = chunked_clustering(
            num_epochs=1,
            features_hdf=[shard],
            segments=sample,
            flavor=st.flavor_from(job, st.search(speech, silence_loop, ts=ts,
                                                 train_topology=PROFILE_TYING), am),
            num_chunks=PROFILE_CHUNKS,
            rqmt=l960.RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/profile/{name}",
            **{**st.common, "distance_scale": am},
        )
        stats = clustering_statistics_per_epoch(
            e_step.out_epoch_statistics, name=name, epoch_offset=0, lexicon=st.lexicon)
        profile_report.add_row(
            params={"model": f"{chain_label} {update}", "am": am, "ts": ts,
                    "speech": effective(speech) if ts == TS else speech,
                    "silence": effective(silence_loop) if ts == TS else silence_loop},
            epoch=1, statistics=stats)

    for am, models in PROFILE_AM.items():
        for chain_label, update in models:
            for fraction in PROFILE_SPEECH_GRID:
                profile(chain_label, update,
                        bonus.loop_for_lambda(bonus.bonus_lambda(fraction), TS_NORMALIZED),
                        RECIPE_SILENCE, TS_NORMALIZED, am)
            for q in PROFILE_SILENCE_GRID:
                profile(chain_label, update, RECIPE_SPEECH, q, TS_NORMALIZED, am)
            if am == bonus.AM_SCALE:
                profile(chain_label, update, RECIPE_SPEECH_RAW, RECIPE_SILENCE_RAW, TS, am)
    profile_report.register(f"guided_kmeans/{exp_dir}/profile_{version}.txt",
                            required=profile_report, update_frequency=60)

    # --- stage 2 ----------------------------------------------------------------------------
    update_column = relabel("epoch", "Update")
    report = TextTableReport(
        columns=[param("run", header=("Run",)), update_column, "per", "del", "ins", "sub"]
                + bonus.STATES_COLUMNS + devtest_columns() + ["log_likelihood", "posterior_entropy"]
                + silence_columns() + loop_columns(),
        sort_by=["run"],
        drop_empty_rows=True,
        title=(
            f"The converged 960h GMM (pruned chain, update {BRANCH_FROM}) continued with both "
            f"loops trained by normalized EM (ts 1, speech and silence apart, exact), against "
            f"the same loops held fixed (pruned, beam {CONTROL_BEAM:g}) and the source. Decodes "
            f"as the 960h config's, at the recipe's RASR loops (trained loops reach them only "
            f"through the emissions); dev/test at the last update."
        ),
    )
    progress = TextTableReport(
        columns=[param("run", header=("Run",)), update_column, "log_likelihood",
                 "posterior_entropy", "boundary_rate"] + silence_columns() + loop_columns(),
        sort_by=["run"],
        drop_empty_rows=True,
        title=(
            "Per-update convergence of the stage-2 branches (a row: the job of that update, "
            "measured with the previous model and loops on its three shards). LL of the "
            "trained rows is normalized and compares only between rows of the same AM; the "
            "source's (ts 0.35) and the pruned controls' compare to nothing. EM p / q: the "
            "loops the next update uses."
        ),
    )

    source_job = st.pruned_jobs[BRANCH_FROM]
    source_stats = {k: job.out_statistics for k, job in st.pruned_jobs.items()}
    source_progress = clustering_statistics_per_epoch(
        source_stats, name=st.pruned_name, epoch_offset=0, lexicon=st.lexicon)
    for k in range(BRANCH_FROM - 9, BRANCH_FROM + 1):
        progress.add_row(params={"run": "source (recipe loops, pruned)"}, epoch=k,
                         statistics=source_progress)
    # The source's own decodes: the 960h config's finished jobs.
    source_model = f"{st.pruned_name}_upd-{BRANCH_FROM}"
    res, values = st.cv_decodes(source_model, source_job.out_model)
    devtest, results = st.devtest_decodes(source_model, source_job.out_model)
    recog_results += [res] + results
    report.add_row(result=res, params={"run": "source (recipe loops, pruned)"}, epoch=BRANCH_FROM,
                   values={**values, **devtest})

    arms = [
        ("trained (normalized EM)", f"branch-upd{BRANCH_FROM}_em-{BRANCH_TYING}_ts-1"
                                    f"_floor-{int(BRANCH_MIN_FRAMES)}",
         st.search(RECIPE_SPEECH, RECIPE_SILENCE, ts=TS_NORMALIZED, train_topology=BRANCH_TYING,
                   min_frames=BRANCH_MIN_FRAMES)),
        ("fixed, normalized (pruned)", f"branch-upd{BRANCH_FROM}_fixed_ts-1_pruned-beam-{CONTROL_BEAM:g}",
         st.search(RECIPE_SPEECH, RECIPE_SILENCE, ts=TS_NORMALIZED, prune_beam=CONTROL_BEAM)),
    ]
    arms = [arm + (bonus.AM_SCALE,) for arm in arms] + [
        (f"AM {BRANCH_AM:g}, trained (normalized EM)",
         f"branch-upd{BRANCH_FROM}_am-{BRANCH_AM:g}_em-{BRANCH_TYING}_ts-1_floor-{int(BRANCH_MIN_FRAMES)}",
         st.search(RECIPE_SPEECH, RECIPE_SILENCE, ts=TS_NORMALIZED, train_topology=BRANCH_TYING,
                   min_frames=BRANCH_MIN_FRAMES), BRANCH_AM),
        (f"AM {BRANCH_AM:g}, fixed, normalized (pruned)",
         f"branch-upd{BRANCH_FROM}_am-{BRANCH_AM:g}_fixed_ts-1_pruned-beam-{CONTROL_BEAM:g}",
         st.search(RECIPE_SPEECH, RECIPE_SILENCE, ts=TS_NORMALIZED, prune_beam=CONTROL_BEAM),
         BRANCH_AM),
        (f"AM {BRANCH_AM:g}, fixed, normalized (pruned, beam {CONTROL_BEAM_AM1:g})",
         f"branch-upd{BRANCH_FROM}_am-{BRANCH_AM:g}_fixed_ts-1_pruned-beam-{CONTROL_BEAM_AM1:g}",
         st.search(RECIPE_SPEECH, RECIPE_SILENCE, ts=TS_NORMALIZED, prune_beam=CONTROL_BEAM_AM1),
         BRANCH_AM),
    ]
    sweep_models = [("AM 0.35 source (recipe loops)", source_model, source_job.out_model, {})]
    passes = -(-BRANCH_UPDATES // l960.BATCHES_PER_PASS)
    for run_label, suffix, backoff_fb, am in arms:
        name = f"{st.source_name}_{suffix}"
        result = st.chain(exp_dir, name, st.flavor_from(source_job, backoff_fb, am), passes, am=am)
        jobs = {BRANCH_FROM + k: job for k, job in enumerate(result.jobs, start=1)
                if k <= BRANCH_UPDATES}
        statistics = {k: job.out_statistics for k, job in jobs.items()}
        stats = clustering_statistics_per_epoch(statistics, name=name, epoch_offset=1, lexicon=st.lexicon)
        progress_stats = clustering_statistics_per_epoch(statistics, name=name, epoch_offset=0,
                                                         lexicon=st.lexicon)
        last = max(jobs)
        for k, job in jobs.items():
            progress.add_row(params={"run": run_label}, epoch=k, statistics=progress_stats)
            if job.out_topology is not None:
                tk.register_output(f"guided_kmeans/{exp_dir}/topology/{name}/update_{k:03d}",
                                   job.out_topology)
        for k in range(BRANCH_FROM + BRANCH_DECODE_EVERY, last + 1, BRANCH_DECODE_EVERY):
            model_name = f"{name}_upd-{k}"
            res, values = st.cv_decodes(model_name, jobs[k].out_model)
            recog_results.append(res)
            if k == last:
                devtest, results = st.devtest_decodes(model_name, jobs[k].out_model)
                values.update(devtest)
                recog_results += results
            report.add_row(result=res, params={"run": run_label}, epoch=k, statistics=stats,
                           values=values)
        if run_label in OWN_LOOP_DECODES:
            p, q = OWN_LOOP_DECODES[run_label]
            model_name = f"{name}_upd-{last}_own-loops-p-{round(p, 4)}-q-{round(q, 4)}-ts-1"
            loops = dict(speech=p, silence_loop=q, train_ts=TS_NORMALIZED)
            res, values = st.cv_decodes(model_name, jobs[last].out_model, **loops)
            devtest, results = st.devtest_decodes(model_name, jobs[last].out_model, **loops)
            values.update(devtest)
            recog_results += [res] + results
            report.add_row(result=res, params={"run": f"{run_label} @ own loops {p:.4f}/{q:.4f}"},
                           epoch=last, statistics=stats, values=values)
            sweep_models.append((f"{run_label} @ own loops", model_name, jobs[last].out_model, loops))

    # Decode-scale sweep: cv, each model at its own loops, AM 1.0 = the decodes above.
    sweep = TextTableReport(
        columns=[param("model", header=("Model",)), param("am", header=("Decode", "AM"), fmt="{:g}"),
                 "per", "del", "ins", "sub"] + bonus.STATES_COLUMNS,
        sort_by=["model", "am"],
        drop_empty_rows=True,
        title=(
            f"Decode-scale sweep of the final models (update {BRANCH_FROM}, or the branches' "
            f"last), cv only, each at the loops it trained with: PER = oracle segments, "
            f"Train-topo. = free segmentation. Is AM 0.35 training still ahead at each model's "
            f"best decode scale?"
        ),
    )
    for label, model_name, model_dir, loops in sweep_models:
        for am in sorted(DECODE_SWEEP_AMS + [bonus.STATES_DECODE_AM]):
            res, values = st.cv_decodes(model_name, model_dir, **loops,
                                        am=None if am == bonus.STATES_DECODE_AM else am)
            recog_results.append(res)
            sweep.add_row(result=res, params={"model": label, "am": am}, values=values)
    sweep.register(f"guided_kmeans/{exp_dir}/decode_sweep_{version}.txt", required=sweep,
                   update_frequency=60)

    recog_report = create_report(recog_results)
    tk.register_report(f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
                       values=recog_report, required=recog_report, update_frequency=60)
    report.register(f"guided_kmeans/{exp_dir}/report_{version}.txt", required=report,
                    update_frequency=60)
    progress.register(f"guided_kmeans/{exp_dir}/convergence_{version}.txt", required=progress,
                      update_frequency=60)


def py():
    run()

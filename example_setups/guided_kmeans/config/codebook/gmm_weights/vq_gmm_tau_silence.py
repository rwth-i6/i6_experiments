"""Silence without the oracle: training on the VAD frames with their silence kept.

``docs/free_segmentation/findings_and_directions.md`` §0 and §7. The bonus-0.5 arm
converged at 11.8% PER (21.0% free-segmentation) on ls-100h frames whose silence the
GMM alignment had removed - an oracle step. The features themselves are already
VAD-trimmed (the fairseq wav2vec-U pipeline runs rVAD before extraction): 15.16M
frames for ls-100h, ~84% of the audio. On them the alignment still marks 8.9% of the
frames silence: 95% of utterances start with ~6 frames of it, 65% end with ~4, and
5.3 pauses of ~7.4 frames sit inside each (measured 2026-10-26; rVAD cut everything
much longer). This config keeps those frames and lets ``<SIL>`` - label 0, already in
the LM and the table - model them.

**Two pairs of arms, each pair differing only in whether the oracle drops silence**
(``SegmentedFeaturesFromAlignmentJob`` with ``exclude_labels=(0,)`` or ``()``; the
same job otherwise, so the tags, their order and the online quarters coincide):

* *From scratch*: exactly uniform table, a frame codebook fit on the VAD frames with
  silence (unguided k-means under their global covariance, as ``vq_gmm_tau_bonus``'s
  frame codebook but on the silence-kept data), that covariance for the model,
  online EM (B=4, undamped) with over-relaxation 1.5 - the speed-up defaults - for
  ``PASSES`` passes. The oracle-silence arm is the control; it is also the first
  from-scratch run at eta = 1.5.
* *Branch*: the converged bonus-0.5 model (epoch 200, segment codebook, its own
  covariance) continued for ``BRANCH_PASSES`` passes. It asks whether ``<SIL>``
  takes the silence frames once the phoneme classes are good. Its codebook has no
  cells fit to silence, so it is not a preview of the from-scratch arm.

**The LM is the original** (``SilenceModel(between_word=0.1, sentence_bounds=0.1)``:
``<SIL>`` inserted at random, 10% at the sentence bounds, against 95% / 65% in this
data). *Added 2026-10-27:* in the first branch updates ``<SIL>`` settled at ~57% of the
data's silence segments, about the LM's rate relative to the data's, so a branch and a
from-scratch arm on the VAD frames also train with the LM re-silenced to the data
(``vq_gmm_tau_silence_lm``: 0.952 / 0.646 at the sentence begin / end, 0.158 per word
boundary; per-phoneme cost 1.859 against 1.888, so the 0.944-nat bonus stays). Each is
its original-LM VAD arm with only the training LM changed; decodes keep the original LM,
so every arm is evaluated the same way.

*Added 2026-11-02:* two more from-scratch VAD arms with the re-silenced LM pay silence
a bonus from the first update (``SILENCE_BONUS_ARMS``: loop 0.8 with a +3-nat exit
offset, loop 0.9 with +4). At the default, by update 140 the control (oracle-trimmed)
had taken off - 16.4% PER, 24.2% free-segmentation - while both VAD arms stayed on the
plateau with longer speech runs (4.24-4.39 against 4.15-4.19): ``<SIL>`` held 5% of the
frames with this LM and 1.6% with the original, and phoneme classes took the rest of
the silence. ``<SIL>`` had 9% at update 5 and lost it as the classes formed, so the
bonus has to act from the start; at update 20 an offset could no longer win it back
(+4 nats: 7.5%, ``vq_gmm_tau_silence_calibration``).

**The topology changes how the bonus is written, not what it is.** The bonus-0.5 arm
paid its 0.944 nats per phoneme through a low loop (p = 0.2061 at ts = 0.35). That is
equivalent only while every label shares the loop: with a second loop class, each
silence frame would gain ts * ln(q / p) over a speech frame (~0.44 nats at q = 0.71),
more than the converged model's label evidence per frame (~0.3). Here speech loops at
0.5 and the same 0.944 nats is an exit offset per phoneme - the identical speech
posterior (checked to 1e-9 on real data, ``build/silence/silence_check.py`` in the
op's checkout) - and silence gets its own loop, ``SILENCE_LOOP``, from the measured
6.9 frames: S / (1 - q) = 6.9. Its per-frame advantage is then ts * ln(q / 0.5) =
0.12 nats, and its exit carries ``SILENCE_EXIT_OFFSET``. The control runs the same
topology, so the pair differs in the data alone.

**Evaluation on both cv conditions.** Every decode runs on cv as before (silence
removed by the alignment, comparable with every earlier number) and on cv as the VAD
left it (silence kept, the honest condition). RASR's lexicon maps ``[SILENCE]`` to
the ``<SIL>`` LM token with an empty evaluation token, so decoded silence never
scores. The training-topology decode (``bonus.states_values``, added 2026-10-29)
ran on the oracle condition only: RASR has no exit offsets and gives blank a single
state, so the topology with silence in it cannot be decoded as trained. *Since
2026-11-09* the VAD condition gets it too, with the S-state silence simulated on the
one-state blank (``simulated_silence_scores``: exact up to the minimum duration), and
both run at ``bonus.STATES_DECODE_AM``, at each arm's last update - every update for
the from-scratch VAD arms, which stayed on the plateau. The progress table splits the argmax durations into silence and speech
(``FBStatisticsCounter``, added for this config): with silence kept, the pooled
duration no longer compares with the alignment's 3.99 frames per phoneme.

Cost: an S=2 pass ~32 GPU-h (VAD frames ~10% more), 40 passes per from-scratch arm,
~1,300 GPU-h each; the branch arms ~170 GPU-h each. On gpu_11gb at ``--nice=1600``
(since 2026-11-04 gpu_11gb + gpu_24gb, no nice, see ``RQMT``),
next to the S=3 run (24 cards) - 16 chunks a step from scratch, 8 for the branches.
With the re-silenced arms, three from-scratch arms (48 chunks) and S=3's 18 make 66 of
the 70-card cap once the branches are done; until then the extra tasks queue.
"""

import itertools
import math

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    GMM_ALIGNMENT_CV,
    GMM_ALIGNMENT_LS960_FRAME,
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
    RandomCentroidsJob,
    ScaleCovsJob,
    chunked_clustering,
    mixture_flavor,
    unguided_flavor,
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
    model_statistic,
    param,
    relabel,
    statistic,
)
from i6_experiments.example_setups.guided_kmeans.setup.emission_balance import (
    BalanceFramesJob,
    EmissionBalanceJob,
    PhonemeLMCostJob,
    transition_boundary_penalty,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config.codebook.vq.vq_unsupervised import (
    silence_free_cv_features,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_lm import (
    frame_level_ls100,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config.lm.vq_gmm_tau_silence_lm import (
    silence_model_table,
    vad_silence_lm,
)

exp_dir = "vq_gmm_tau_silence"
version = 1

#: The converged run the branch arms start from, in vq_gmm_tau_bonus's terms. All
#: of its 200 epochs are finished, so nothing built here is another manager's.
REFERENCE_FRACTION = 0.5
REFERENCE_CODEBOOK = "segments"
REFERENCE_EPOCHS = 200

#: The speech side of the bonus-0.5 arm, written as loop 0.5 plus an exit offset:
#: S * lambda = 2 * 0.472 nats per phoneme (``bonus.bonus_lambda``).
SPEECH_LOOP = 0.5
SPEECH_BONUS = -bonus.NUM_STATES * bonus.bonus_lambda(REFERENCE_FRACTION)
#: The ARPAbet inventory of the lexicon and the LM; ``<SIL>`` is the 40th symbol.
#: Spelled out because an exit-offset dict leaves every symbol it omits at 0.
PHONEMES = (
    "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T "
    "TH UH UW V W Y Z ZH").split()
SILENCE = "<SIL>"
#: S / (1 - q) = 6.9 frames, the alignment's mean silence run on ls-100h (initial
#: 6.0, internal 7.4, final 4.3; 2026-10-26).
SILENCE_LOOP = 0.71
#: Nats on <SIL>'s exit, after the transition scale. 0: silence pays its loop's own
#: per-segment price, S * ts * ln((1 - q) / q) = -0.63 nats, plus the LM's.
SILENCE_EXIT_OFFSET = 0.0
#: ``(silence loop, silence exit offset)`` of the from-scratch VAD arms with the
#: re-silenced LM that pay silence a bonus from the start (added 2026-11-02). The arm at
#: the default kept only ~5% of the frames as silence: <SIL> had 9% at update 5 and
#: lost half to the phoneme classes as they formed, and at update 20 even +4 nats
#: brought it only to 7.5% (vq_gmm_tau_silence_calibration). These are the strongest
#: calibration settings that keep silence runs above 5 frames: 7.4% / 5.2 frames and
#: 7.2% / 5.6 frames there, with speech runs 4.07-4.08 against 4.12.
SILENCE_BONUS_ARMS = [(0.8, 3.0), (0.9, 4.0)]
#: Stopped 2026-11-06 after 12 passes (48 updates). Training amplified the bonus far
#: past the one-step calibration: silence took 99% of the frames at update 1, then
#: settled at 13.1% / 18.3% in fragments of 3.2 / 3.4 frames (target 8.9% in runs of
#: 6.9), and PER on VAD cv was no better than the default's (80.7 / 82.4% at update 40
#: against 81.5%). The capped chains keep their finished updates in the reports.
SILENCE_BONUS_PASSES = 12

#: Online EM and over-relaxation, the defaults for new weights-only runs.
BATCHES_PER_EPOCH = 4
EMA = EMAConfig(alpha=0.0)
OVER_RELAXATION = 1.5

#: Passes per arm (BATCHES_PER_EPOCH updates each). Epoch chains do not hash their
#: length, so an arm is extended by raising these.
PASSES = 60
#: The from-scratch VAD arms at the default silence, stopped 2026-11-13 at update 220
#: (their last decode): flat since update ~100 at 79.4% (VAD LM) / 81.6% (original LM)
#: PER on VAD cv, their GPUs go to vq_gmm_tau_silence_am's extended loops-only branch.
VAD_SCRATCH_PASSES = 55
BRANCH_PASSES = 5
#: Decodes by update: every tenth from scratch, every fifth for the branches.
DECODE_EVERY = 10
BRANCH_DECODE_EVERY = 5
#: The presentation table (``tex/presentation_{version}.tex``): the from-scratch arms
#: and vq_gmm_tau_silence_am's branches, each at the updates it reaches. The
#: silence-free control, whose training-topology decode is otherwise at its last update
#: only, gets it at these too: the curve the others are read against.
PRESENTATION_UPDATES = [10, 20, 40, 80, 120, 160, 200, 240]

#: Unhashed scheduling. Until 2026-11-04 this was gpu_11gb at ``--nice=1600``, behind
#: the S=3 run, which also used the capped A10 / L40S slots. That run finished at 70.
#: The nice then left every task at priority 1, below the backfill depth, and nothing
#: started for 8 h. gpu_24gb (A10, cap 6) now takes the overflow.
RQMT = dict(bonus.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb,gpu_24gb"])
CHUNKS = 16
BRANCH_CHUNKS = 8


def vad_frames():
    """ls-100h frames with silence kept: ``frame_level_ls100()`` with nothing excluded.

    The alignment only packages the frames here (tags, order, per-frame labels for
    the balance measurement); no frame is dropped.
    """
    job = SegmentedFeaturesFromAlignmentJob(
        features_hdf=input_data["ls-100"]["features"],
        alignment=GMM_ALIGNMENT_LS960_FRAME,
        exclude_labels=(),
        pooling="none",
        rqmt={"cpu": 2, "mem": 16, "time": 12},
    )
    job.add_alias(f"guided_kmeans/{exp_dir}/features_ls100_frames_vad")
    return job


def simulated_silence_scores(speech_loop, speech_exit_offset, silence_loop,
                             silence_exit_offset, transition_scale=None, num_states=None, *,
                             decode_loop):
    """RASR scores for ``<SIL>`` that decode the op's topology with silence kept.

    The op gives ``<SIL>`` S states looping with ``silence_loop`` and
    ``silence_exit_offset`` on its exit, RASR's blank has one state and no exit
    offsets. The decode writes the speech side as ``decode_loop`` (the exit offset as a
    low loop, as on the oracle cv), which charges every speech frame
    ``ts * ln(speech_loop / decode_loop)`` more than the op does; a silence frame is
    charged the same on top, so only a constant per utterance moves. The silence run's
    own S - 1 forward steps, its exit and its offset all go on its first frame
    (``label-to-blank``, ``initial-blank``), so that an utterance-final run is scored
    in full too, as the op scores the final exit. Then every segmentation whose silence
    runs have >= S frames scores as in training up to one constant per utterance, but
    for ``ts * ln(1 - decode_loop)`` (0.08 nats) between ending in silence and ending
    in a phoneme, whose last exit RASR does not score. What it cannot reproduce is the
    minimum of S frames per silence run. Scores are negative log before the transition
    scale (``librasr_recognition.TRANSITION_SCORE_KEYS``).

    ``transition_scale`` is the training's, when it is not the decode's
    ``bonus.TRANSITION_SCALE``: every score is then rescaled to the decode's.
    ``num_states`` is the training's S, ``bonus.NUM_STATES`` when None.
    """
    ts = bonus.TRANSITION_SCALE
    num_states = bonus.NUM_STATES if num_states is None else num_states

    def logit(q):
        return math.log(q / (1.0 - q))

    if transition_scale is None or transition_scale == ts:
        # The decode loop has to carry the speech exit offset: S * ts * logit(p) per
        # phoneme.
        carried = num_states * ts * (logit(speech_loop) - logit(decode_loop))
        loop = -math.log(silence_loop) + math.log(speech_loop / decode_loop)
        entry = (loop - num_states * math.log((1.0 - silence_loop) / silence_loop)
                 - silence_exit_offset / ts)
    else:
        # The same in general: training at scale t, the decode at ts, both in nats.
        t = transition_scale
        carried = num_states * (t * logit(speech_loop) - ts * logit(decode_loop))
        speech_frame = t * math.log(speech_loop) - ts * math.log(decode_loop)
        loop = (-t * math.log(silence_loop) + speech_frame) / ts
        entry = loop - (num_states * t * math.log((1.0 - silence_loop) / silence_loop)
                        + silence_exit_offset) / ts
    if abs(carried - speech_exit_offset) > 1e-6:
        raise ValueError(f"decode loop {decode_loop} carries {carried:.6f} nats, not the "
                         f"speech exit offset {speech_exit_offset}")
    return {
        "label_to_blank_score": -math.log(1.0 - decode_loop) + entry,
        "initial_blank_score": entry,
        "blank_loop_score": loop,
        "blank_to_label_score": 0.0,
    }


def run():
    # Imported here, not at the top: that config imports this one.
    from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_silence_am as silence_am

    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    data = {"oracle": frame_level_ls100(), "VAD": vad_frames()}
    train_config = bonus._recog_config(bonus.LM_SCALE, 0.0, 1.0, use_fb=True)
    decode_config_rasr = bonus._recog_config(1.0, 0.0, None, use_fb=False)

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

    def search(loop_probability, silence_loop_probability=None, exit_offset=None,
               arpa_path=None):
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=phonetic_lm_dict[bonus.LM_ORDER] if arpa_path is None else arpa_path,
            lexicon=fb_lexicon,
            lm_scale=bonus.LM_SCALE,
            emission_scale=1.0,
            loop_probability=loop_probability,
            silence_loop_probability=silence_loop_probability,
            transition_scale=bonus.TRANSITION_SCALE,
            num_states=bonus.NUM_STATES,
            apply_sentence_end=True,
            batch_size=bonus.BATCH_SIZE,
            max_frames=bonus.MAX_FRAMES,
            checkpoint_interval=-1,
            storage_dtype="float32",
            exit_offset=exit_offset,
        )

    def flavor(centroids, covs, mixtures, backoff_fb, over_relaxation=1.0):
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
            over_relaxation=over_relaxation,
            backoff_fb=backoff_fb,
        )

    lm_paths = {"original": None, "VAD silence": vad_silence_lm(bonus.LM_ORDER)}

    def silence_search(lm_name, silence_loop, silence_exit_offset):
        """Speech loop 0.5 with the exit bonus; silence its own loop and exit offset."""
        offsets = {**{phoneme: SPEECH_BONUS for phoneme in PHONEMES}, SILENCE: silence_exit_offset}
        return search(SPEECH_LOOP, silence_loop, offsets, arpa_path=lm_paths[lm_name])

    # --- the branch point: vq_gmm_tau_bonus's run, argument for argument ----------
    nosil = data["oracle"]
    ref_global_cov = GlobalCovarianceJob(nosil.out_features).out_cov
    ref_covs = ScaleCovsJob(
        DuplicateCovsJob(ref_global_cov, bonus.NUM_CODEWORDS).out_covs, bonus.TAU).out_covs
    uniform = NormalTableJob(
        bonus.NUM_LABELS, bonus.NUM_CODEWORDS, sigma=bonus.INIT_SIGMA, seed=bonus.SEED
    ).out_table
    reference_lam = bonus.bonus_lambda(REFERENCE_FRACTION)
    reference_p = bonus.loop_for_lambda(reference_lam, bonus.TRANSITION_SCALE)
    reference_name = (
        f"weights_tau-{bonus.TAU}_s-{bonus.NUM_STATES}_bonus-{REFERENCE_FRACTION}"
        f"_loop-{round(reference_p, 4)}_ts-{bonus.TRANSITION_SCALE}_lm-{bonus.LM_SCALE}"
        f"_am-{bonus.AM_SCALE}_init-uniform_cb-{REFERENCE_CODEBOOK}")
    reference_epochs_total, reference_chunks = bonus.LONG_ARMS[
        (REFERENCE_FRACTION, REFERENCE_CODEBOOK)]
    assert REFERENCE_EPOCHS <= reference_epochs_total
    reference = chunked_clustering(
        num_epochs=REFERENCE_EPOCHS,
        features_hdf=nosil.out_features,
        flavor=flavor(COLLEAGUE_CENTROIDS_K512, ref_covs, uniform, search(reference_p)),
        num_chunks=reference_chunks,
        rqmt=bonus.EPOCH_RQMT,
        alias_prefix=f"guided_kmeans/{bonus.exp_dir}/{reference_name}",
        **common,
    )
    branch_start = {
        name: reference.out_artifacts[name][REFERENCE_EPOCHS]
        for name in ("centroids", "covs", "mixtures")
    }

    # --- the from-scratch codebook and covariance: VAD frames, silence kept -------
    vad = data["VAD"]
    vad_global_cov = GlobalCovarianceJob(vad.out_features).out_cov
    vad_base_covs = DuplicateCovsJob(vad_global_cov, bonus.NUM_CODEWORDS).out_covs
    vad_covs = ScaleCovsJob(vad_base_covs, bonus.TAU).out_covs
    codebook = chunked_clustering(
        num_epochs=bonus.CODEBOOK_EPOCHS,
        features_hdf=vad.out_features,
        num_clusters=bonus.NUM_CODEWORDS,
        flavor=unguided_flavor(
            centroids=RandomCentroidsJob(
                vad.out_features, bonus.NUM_CODEWORDS, seed=bonus.SEED).out_centroids,
            covs=vad_base_covs,
            num_clusters=bonus.NUM_CODEWORDS,
        ),
        num_chunks=bonus.CODEBOOK_CHUNKS,
        alias_prefix=f"guided_kmeans/{exp_dir}/codebook-frames-vad-{bonus.NUM_CODEWORDS}",
    ).out_centroids[bonus.CODEBOOK_EPOCHS]

    # --- evaluation: cv with silence removed by the alignment, and as the VAD left it
    cv_segments = silence_free_cv_features().out_segments
    free_seg_segments = ShuffleAndSplitSegmentsJob(
        cv_segments,
        split={"decode": bonus.FREE_SEG_FRACTION, "rest": 1.0 - bonus.FREE_SEG_FRACTION},
    ).out_segments["decode"]
    cv_sets = {}
    for condition, exclude in (("oracle", (0,)), ("VAD", ())):
        pooled = SegmentedFeaturesFromAlignmentJob(
            features_hdf=input_data["cv"]["features"],
            alignment=GMM_ALIGNMENT_CV,
            exclude_labels=exclude,
            pooling="mean",
        )
        frames = SegmentedFeaturesFromAlignmentJob(
            features_hdf=input_data["cv"]["features"],
            alignment=GMM_ALIGNMENT_CV,
            exclude_labels=exclude,
            pooling="none",
        )
        cv_sets[condition] = (
            DatasetConfig(audio_hdf_path=pooled.out_features,
                          sampling_method=SegmentFile(cv_segments), precomputed=True),
            DatasetConfig(audio_hdf_path=frames.out_features,
                          sampling_method=SegmentFile(free_seg_segments), precomputed=True),
        )

    def topology_values(name, model_dir, label, centroids, condition, topology):
        """The training-topology decode (``states_*`` columns) of one model on one cv
        condition, ``topology`` as :func:`simulated_silence_scores` takes it."""
        frames = cv_sets[condition][1]
        num_states = topology[5] if len(topology) > 5 else bonus.NUM_STATES
        if num_states == bonus.NUM_STATES:
            # On speech-only frames the speech side (loop 0.5 with the 0.944-nat exit
            # offset, or the bonus as a low loop at any transition scale) is the
            # bonus-0.5 arm's loop reference_p at ts 0.35.
            decode_loop = reference_p
        else:
            # Other S: loops only at the decode's transition scale, the speech loop as
            # trained.
            speech_loop, speech_exit, _, _, transition_scale = topology[:5]
            assert speech_exit == 0.0 and transition_scale == bonus.TRANSITION_SCALE
            decode_loop = speech_loop
        if condition == "oracle":
            # The training topology, exactly.
            return bonus.states_values(f"{name}_{label}", centroids, model_dir,
                                       frames, num_states, decode_loop)
        # With silence kept: the S-state silence simulated on RASR's blank.
        return bonus.states_values(
            f"{name}_{label}_cv-vad", centroids, model_dir, frames, num_states,
            decode_loop, forbid_blank=False,
            blank_scores=simulated_silence_scores(*topology, decode_loop=decode_loop))

    def decode(name, model_dir, label, centroids, condition, topology=None, matched=True):
        """vq_gmm_tau_bonus's two decodes, on one cv condition. On the oracle
        condition they are that config's jobs for its own models. ``topology``, the
        model's ``(speech loop, speech exit offset, silence loop, silence exit offset)``,
        adds the training-topology decode; None leaves it out. ``matched=False`` leaves
        out the one-state free-segmentation decode at the training AM 0.35: new decodes
        use the training topology at ``bonus.STATES_DECODE_AM`` (1.0) instead."""
        pooled, frames = cv_sets[condition]
        suffix = "" if condition == "oracle" else "_cv-vad"
        dc = DecodeConfig(
            centroids=centroids,
            model_dir=model_dir,
            recog_rasr_config=decode_config_rasr,
            distance_scale=bonus.BASE_DECODE_SCALE,
            write_frame_labels=True,
            num_workers=bonus.DECODE_WORKERS,
        )
        decode_name = f"{name}_{label}_ds-{bonus.BASE_DECODE_SCALE}{suffix}"
        res = decode_and_score(
            decode_name, "cv", dc, pooled,
            rasr_path=tools.RASR_PATH, device="cpu",
            corpus_key="train-other-960",
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{decode_name}_per", res.per)
        values = {}
        if matched:
            matched_config = DecodeConfig(
                centroids=centroids,
                model_dir=model_dir,
                recog_rasr_config=bonus._recog_config(
                    bonus.MATCHED_DECODE_LM, bonus.FREE_SEG_LOOP, 1.0, use_fb=False),
                distance_scale=bonus.AM_SCALE,
                num_workers=bonus.DECODE_WORKERS,
            )
            free = decode_and_score(
                f"{name}_{label}_freeseg-lm-{bonus.MATCHED_DECODE_LM}{suffix}", "cv",
                matched_config, frames, rasr_path=tools.RASR_PATH, device="cpu",
                corpus_key="train-other-960",
            )
            values.update({
                "matched_per": free.per,
                "matched_del": free.deletion,
                "matched_ins": free.insertion,
                "matched_sub": free.substitution,
                "matched_hyp_ref": 1 - free.deletion + free.insertion,
            })
        if topology is not None:
            values.update(topology_values(name, model_dir, label, centroids, condition,
                                          topology))
        return res, values

    # Emission balance on the alignment's silence-free measurement frames, for each
    # codebook. The price is the same 0.944-nat bonus either way of writing it.
    lm_cost = PhonemeLMCostJob(
        arpa_path=phonetic_lm_dict[bonus.LM_ORDER],
        lexicon=fb_lexicon,
        backoff_fb_root=tools.BACKOFF_FB,
    ).out_cost
    penalty = transition_boundary_penalty(bonus.NUM_STATES, reference_p, bonus.TRANSITION_SCALE)
    balance_frames = {
        "segments": BalanceFramesJob(features_hdf=nosil.out_features, frame_labels=nosil.out_labels,
                                     centroids=COLLEAGUE_CENTROIDS_K512, covs=ref_covs).out_frames,
        "frames-vad": BalanceFramesJob(features_hdf=nosil.out_features,
                                       frame_labels=nosil.out_labels,
                                       centroids=codebook, covs=vad_covs).out_frames,
    }

    def balance(mixtures, codebook_name, transition_penalty=penalty):
        job = EmissionBalanceJob(
            frames=balance_frames[codebook_name],
            mixtures=mixtures,
            am_scale=bonus.AM_SCALE,
            lm_cost=lm_cost,
            lm_scale=bonus.LM_SCALE,
            transition_penalty=transition_penalty,
        )
        return {
            "segment_gap": job.out_segment_gap,
            "boundary_payback": job.out_payback,
            "boundary_price": job.out_price,
            "payable_boundaries": job.out_payable,
        }

    # --- reports ----------------------------------------------------------------
    passes = Column("passes", ("Corpus", "passes"),
                    lambda row: row.values.get("passes"), fmt="{:g}")
    update = relabel("epoch", "Update")
    arm_columns = [param("run", header=("Run",)), param("data", header=("Training", "silence")),
                   param("lm", header=("Training", "LM")),
                   param("silence", header=("Silence", "loop, exit"))]
    silence_columns = [
        statistic("silence_share_soft", ("Sil.", "share [%]"), fmt="{:.1f}", scale=100),
        statistic("silence_share_argmax", ("Sil. share", "argmax [%]"), fmt="{:.1f}", scale=100),
        statistic("silence_duration_argmax", ("Sil. dur.", "(argmax)"), fmt="{:.2f}"),
        statistic("speech_duration_argmax", ("Phon. dur.", "(argmax)"), fmt="{:.2f}"),
    ]
    step_columns = [
        statistic("mixture_kl_em_step", ("EM step", "KL [nats]"), fmt="{:.2e}"),
        statistic("mixture_kl_applied_step", ("Applied", "KL [nats]"), fmt="{:.2e}"),
        statistic("mixture_clipped_fraction", ("At floor", "[%]"), fmt="{:.1f}", scale=100),
    ]
    report = LatexTableReport(
        columns=arm_columns + [param("cv", header=("cv", "silence")), update, passes,
                               "per", "del", "ins", "sub", "matched_per", "matched_del",
                               "matched_ins", "matched_sub", "matched_hyp_ref"]
                + bonus.STATES_COLUMNS + ["posterior_entropy"]
                + silence_columns
                + ["boundary_rate", "segment_gap", "boundary_payback", "payable_boundaries"],
        sort_by=["run", "data", "lm", "silence", "cv"],
        epochs=None,
        drop_empty_rows=True,
        caption=(
            f"Silence kept (VAD) against silence removed by the alignment (oracle), in "
            f"training and in cv. S={bonus.NUM_STATES}, LM scale {bonus.LM_SCALE}; training "
            f"LM the original (random silence) or re-silenced to the VAD frames' "
            f"statistics, every decode with the original; am=ts={bonus.AM_SCALE}; "
            f"speech loop {SPEECH_LOOP} "
            f"with a {SPEECH_BONUS:g}-nat exit bonus per phoneme (the bonus-0.5 arm's), "
            f"silence loop and exit offset per arm (default {SILENCE_LOOP}, "
            f"{SILENCE_EXIT_OFFSET:g} nats). "
            f"From scratch: uniform table, frame codebook fit on the VAD frames, online "
            f"EM ({BATCHES_PER_EPOCH} undamped updates per pass, over-relaxation "
            f"{OVER_RELAXATION:g}). Branch: the bonus-0.5 arm after epoch "
            f"{REFERENCE_EPOCHS} (segment codebook), continued the same way; update 0 is "
            f"that model. Decoded on mean-pooled cv at LM scale 1.0; the "
            f"free-segmentation columns decode cv frames with no boundaries given (loop "
            f"{bonus.FREE_SEG_LOOP}, LM scale {bonus.MATCHED_DECODE_LM}, a fixed "
            f"{int(100 * bonus.FREE_SEG_FRACTION)}\\% of cv). The training-topology "
            f"columns decode the same frames at AM {bonus.STATES_DECODE_AM:g} with "
            f"S={bonus.NUM_STATES} states, the bonus as speech loop {reference_p:.4f} at "
            f"ts={bonus.TRANSITION_SCALE:g}: on oracle cv with silence forbidden (equal "
            f"there), on VAD cv with the arm's S-state silence simulated on RASR's "
            f"one-state blank (exact but for the minimum duration); at each arm's last "
            f"update, at every update for the from-scratch VAD arms."
        ),
    )
    progress_report = TextTableReport(
        columns=arm_columns + [update, passes, "posterior_entropy", "cluster_perplexity"]
                + silence_columns + ["boundary_rate", "dead_clusters"] + step_columns,
        sort_by=["run", "data", "lm", "silence"],
        drop_empty_rows=True,
        title=(
            f"Per-update convergence with silence kept (VAD) or removed (oracle). A row "
            f"is the job of that update, measured with the previous update's model on "
            f"that step's quarter. Targets from the alignment: silence 8.9% of the VAD "
            f"frames in runs of 6.9 frames, phonemes 3.99 frames (the bonus-0.5 arm "
            f"converged at 4.03-4.13). On oracle-trimmed data every silence frame is "
            f"taken from speech; the converged arm gave <SIL> 3.4% there."
        ),
    )
    recog_results = []

    def add_decodes(name, params, model_dir, label, centroids, epoch, statistics, values,
                    topology=None, matched=True):
        """Both cv conditions' decodes as report rows; returns ``{condition: values}``."""
        decoded_by_condition = {}
        for condition in cv_sets:
            res, decoded = decode(name, model_dir, label, centroids, condition, topology,
                                  matched)
            recog_results.append(res)
            report.add_row(result=res, params=dict(params, cv=condition), epoch=epoch,
                           statistics=statistics, values={**values, **decoded})
            decoded_by_condition[condition] = decoded
        return decoded_by_condition

    # --- the presentation table: the from-scratch arms and silence_am's branches ------
    def transitions_label(speech_loop, speech_exit_offset, silence_loop, silence_exit_offset,
                          transition_scale=bonus.TRANSITION_SCALE,
                          num_states=bonus.NUM_STATES):
        if speech_exit_offset == 0.0 and silence_exit_offset == 0.0:
            text = "loops only"
            if silence_loop != SILENCE_LOOP:
                text += f", $q = {silence_loop:g}$"
        elif (silence_loop, silence_exit_offset) == (SILENCE_LOOP, SILENCE_EXIT_OFFSET):
            text = "default"
        else:
            text = f"sil.\\ $q = {silence_loop:g}$, ${silence_exit_offset:+g}$"
        if transition_scale != bonus.TRANSITION_SCALE:
            text += f", $t = {transition_scale:g}$"
        if num_states != bonus.NUM_STATES:
            text += f", $S = {num_states}$"
        return text

    presentation = LatexTableReport(
        columns=[param("start", header=("Start",), raw=True, align="l"),
                 param("data", header=("Training", "silence"), align="l"),
                 param("lm", header=("LM",), align="l"),
                 param("transitions", header=("Transitions",), raw=True, align="l"),
                 param("am", header=("AM", "scale"), fmt="{:g}"),
                 relabel("epoch", "Update"),
                #  Column("per_removed", ("PER [\\%]", "sil. removed"),
                #         lambda row: row.values.get("per_removed"), fmt="{:.1f}",
                #         block="score"),
                 Column("per_kept", ("PER [\\%]", "sil. kept"),
                        lambda row: row.values.get("per_kept"), fmt="{:.1f}", block="score"),
                 Column("silence", ("Silence", "share [\\%]"), lambda row: row.values.get("silence"),
                        raw=True, block="score")],
        sort_by=["order"],
        drop_empty_rows=True,
        group_rule=r"\hline",
        row_rules=False,
        label="tab:silence-from-scratch",
        caption=(
            f"\\textbf{{Silence from scratch, work in progress}}: no run with silence in its training "
            f"data has left the plateau so far."
            f"We trained a new LM (VAD) to account for the higher likelihood of silence in the VAD data."
            f" Loops-only arms from scratch continue in pruned mode (beam "
            f"{silence_am.PRUNED_BEAM:g}) after update {silence_am.PRUNED_BRANCH_UPDATE} "
            f"(S=2; S=3, $q = {silence_am.S3_SILENCE_LOOP:g}$) or "
            f"{silence_am.S3_SWEEP_EXACT_UPDATES} (the other S=3 arms)."
        ),
    )
    presentation_order = itertools.count()
    sil_fmt, sil_fallback = "{:.1f}", "{:.1f}"

    def add_presentation_row(params, update, decoded, statistics, last_update):
        presentation.add_row(epoch=update, params=params, values={
            "per_removed": decoded["oracle"]["states_per"],
            "per_kept": decoded["VAD"]["states_per"],
            "silence": model_statistic(statistics, "silence_share_argmax", update,
                                       last_update, sil_fmt, sil_fallback, scale=100),
        })

    # --- update 0 of the branches: the converged model, on both cv conditions -----
    # Its row shows the reference's last pass (silence-free data, model 199).
    ref_stats = clustering_statistics_per_epoch(
        reference.out_epoch_statistics, name=reference_name, epoch_offset=REFERENCE_EPOCHS,
        lexicon=lexicon)
    add_decodes(reference_name, {"run": "branch", "lm": "original", "silence": "-",
                                 "data": f"epoch {REFERENCE_EPOCHS} (trained without silence)"},
                reference.out_models[REFERENCE_EPOCHS], f"ep-{REFERENCE_EPOCHS}",
                COLLEAGUE_CENTROIDS_K512, 0, ref_stats,
                {**balance(reference.out_artifacts["mixtures"][REFERENCE_EPOCHS], "segments"),
                 "passes": 0},
                topology=(reference_p, 0.0, reference_p, 0.0))

    # --- the arms -------------------------------------------------------------------
    # The original LM on both data conditions; the re-silenced one on the VAD frames,
    # where it is the only difference from the original-LM VAD arm.
    from_scratch_start = {"centroids": codebook, "covs": vad_covs, "mixtures": uniform}
    default_silence = (SILENCE_LOOP, SILENCE_EXIT_OFFSET)
    arms = []
    for condition, frames in data.items():
        arms.append(("branch", condition, frames, branch_start, "segments", BRANCH_PASSES,
                     BRANCH_CHUNKS, BRANCH_DECODE_EVERY, "original", default_silence))
        arms.append(("from scratch", condition, frames, from_scratch_start, "frames-vad",
                     VAD_SCRATCH_PASSES if condition == "VAD" else PASSES, CHUNKS,
                     DECODE_EVERY, "original", default_silence))
    arms.append(("branch", "VAD", vad, branch_start, "segments", BRANCH_PASSES,
                 BRANCH_CHUNKS, BRANCH_DECODE_EVERY, "VAD silence", default_silence))
    arms.append(("from scratch", "VAD", vad, from_scratch_start, "frames-vad",
                 VAD_SCRATCH_PASSES, CHUNKS, DECODE_EVERY, "VAD silence", default_silence))
    for silence_topology in SILENCE_BONUS_ARMS:
        arms.append(("from scratch", "VAD", vad, from_scratch_start, "frames-vad",
                     SILENCE_BONUS_PASSES, CHUNKS, DECODE_EVERY, "VAD silence",
                     silence_topology))
    for (run_name, condition, frames, start, codebook_name, num_passes, num_chunks, every,
         lm_name, (silence_loop, silence_exit_offset)) in arms:
        prefix = (f"{reference_name}_branch-{REFERENCE_EPOCHS}" if run_name == "branch" else
                  f"weights_tau-{bonus.TAU}_s-{bonus.NUM_STATES}_init-uniform"
                  f"_cb-{codebook_name}")
        name = (f"{prefix}_data-{condition.lower()}_speech-{SPEECH_LOOP:g}-exit-{SPEECH_BONUS:g}"
                f"_sil-{silence_loop:g}-exit-{silence_exit_offset:g}"
                f"_online-b{BATCHES_PER_EPOCH}_ema-{EMA.alpha:g}_relax-{OVER_RELAXATION:g}"
                + ("" if lm_name == "original" else "_lm-vadsil"))
        result = chunked_clustering(
            num_epochs=num_passes,
            features_hdf=frames.out_features,
            flavor=flavor(**start,
                          backoff_fb=silence_search(lm_name, silence_loop, silence_exit_offset),
                          over_relaxation=OVER_RELAXATION),
            segments=frames.out_segments,
            batches_per_epoch=BATCHES_PER_EPOCH,
            ema=EMA,
            num_chunks=num_chunks,
            rqmt=RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
            **common,
        )
        # Step k recognizes with the model of update k - 1 and produces update k.
        jobs = {k: job for k, job in enumerate(result.jobs, start=1)}
        params = {"run": run_name, "data": condition, "lm": lm_name,
                  "silence": f"q={silence_loop:g}, b={silence_exit_offset:+g}"}
        statistics = {k: job.out_statistics for k, job in jobs.items()}
        stats = clustering_statistics_per_epoch(
            statistics, name=name, epoch_offset=1, lexicon=lexicon)
        progress = clustering_statistics_per_epoch(
            statistics, name=name, epoch_offset=0, lexicon=lexicon)
        for k in jobs:
            progress_report.add_row(params=dict(params), epoch=k, statistics=progress,
                                    values={"passes": k / BATCHES_PER_EPOCH})
        # The training-topology decode at the last update; at every update for the
        # from-scratch VAD arms, none of which left the ~80% plateau, and at the
        # presentation table's for every from-scratch arm.
        steps = list(range(every, len(jobs) + 1, every))
        every_update = run_name == "from scratch" and condition == "VAD"
        topology = (SPEECH_LOOP, SPEECH_BONUS, silence_loop, silence_exit_offset)
        presented = run_name == "from scratch"
        if presented:
            presentation_params = {
                "order": next(presentation_order), "start": "scratch",
                "data": "removed" if condition == "oracle" else "kept",
                "lm": "original" if lm_name == "original" else "VAD",
                "transitions": transitions_label(*topology), "am": bonus.AM_SCALE}
        for k in steps:
            job = jobs[k]
            in_presentation = presented and k in PRESENTATION_UPDATES
            decoded = add_decodes(
                name, params, job.out_model, f"upd-{k}", start["centroids"], k, stats,
                {**balance(job.artifact("mixtures"), codebook_name),
                 "passes": k / BATCHES_PER_EPOCH},
                topology=topology if every_update or k == steps[-1] or in_presentation
                else None)
            if in_presentation:
                add_presentation_row(presentation_params, k, decoded, stats, len(jobs))
        tk.register_output(f"guided_kmeans/{exp_dir}/statistics/{name}.json",
                           result.out_statistics)

    # --- vq_gmm_tau_silence_am's branches: decodes and the presentation table ------
    # Its chains are the same jobs as that config's. The decodes (added 2026-11-12) run
    # every DECODE_EVERY updates for a branch extended past the short branches' end,
    # and at the last update otherwise: the standard decode and the training topology
    # at bonus.STATES_DECODE_AM (1.0), as every new decode does; not the one-state
    # free-segmentation decode at AM 0.35.
    # The from-scratch loops-only arms (start 0, added 2026-11-15) are decoded the same
    # way, at their own S; their emission balance prices a boundary at that S.
    _, _, am_branches = silence_am.build()
    # A pruned-mode continuation of a from-scratch arm (its name extends the arm's) shares
    # the arm's presentation params, so the arm is one block; an update the arm itself
    # presents keeps the arm's (exact) row. Branches come after the arms they continue.
    presented_params, presented_updates = {}, {}
    for label, am, name, branch, topology, start in am_branches:
        branch_jobs = {start + k: job for k, job in enumerate(branch.jobs, start=1)}
        last = max(branch_jobs)
        branch_stats = clustering_statistics_per_epoch(
            {u: job.out_statistics for u, job in branch_jobs.items()}, name=name,
            epoch_offset=1, lexicon=lexicon)
        parent = next((arm for arm in presented_params
                       if name.startswith(f"{arm}_branch-upd") and "_pruned-" in name), None)
        if parent is not None:
            branch_params = presented_params[parent]
            shown = presented_updates[parent]
        else:
            branch_params = {
                "order": next(presentation_order),
                "start": f"upd.\\ {start}" if start else "scratch", "data": "kept",
                "lm": "VAD", "transitions": transitions_label(*topology), "am": am}
            shown = presented_updates[name] = set()
            if not start:
                presented_params[name] = branch_params
        report_params = {"run": f"branch from update {start}" if start else "from scratch",
                         "data": "VAD", "lm": "VAD silence", "silence": label}
        num_states = topology[5]
        branch_penalty = (penalty if num_states == bonus.NUM_STATES else
                          transition_boundary_penalty(num_states, topology[0], topology[4]))
        decode_steps = (list(range(DECODE_EVERY, last + 1, DECODE_EVERY))
                        if last > silence_am.REFERENCE_UPDATES else [last])
        # A branch from a late update (silence_am's pruned branches, from update 80)
        # has no jobs before it; its decodes start after the branch point.
        decode_steps = [u for u in decode_steps if u in branch_jobs]
        for u in decode_steps:
            decoded = add_decodes(
                name, report_params, branch_jobs[u].out_model, f"upd-{u}", codebook, u,
                branch_stats,
                {**balance(branch_jobs[u].artifact("mixtures"), "frames-vad", branch_penalty),
                 "passes": u / BATCHES_PER_EPOCH},
                topology=topology, matched=False)
            if u in PRESENTATION_UPDATES and u not in shown:
                shown.add(u)
                add_presentation_row(branch_params, u, decoded, branch_stats, last)
        for u in PRESENTATION_UPDATES:
            if u not in branch_jobs or u in decode_steps or u in shown:
                continue
            shown.add(u)
            decoded = {condition: topology_values(name, branch_jobs[u].out_model, f"upd-{u}",
                                                  codebook, condition, topology)
                       for condition in cv_sets}
            add_presentation_row(branch_params, u, decoded, branch_stats, last)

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
    presentation.register(
        f"guided_kmeans/{exp_dir}/tex/presentation_{version}.tex",
        required=presentation, register_dependencies=False, update_frequency=60,
    )
    silence_lms = silence_model_table()
    silence_lms.register(
        f"guided_kmeans/{exp_dir}/tex/presentation_silence_lm_{version}.tex",
        required=silence_lms, register_dependencies=False,
    )


def py():
    run()

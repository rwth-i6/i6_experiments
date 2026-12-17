"""A softer start: does a lower training AM scale keep silence while the classes form?

``docs/free_segmentation/findings_and_directions.md`` §6.12. In ``vq_gmm_tau_silence``'s
from-scratch VAD arm with the re-silenced LM (default topology: speech loop 0.5 with
the 0.944-nat exit bonus, silence loop 0.71, no silence offset, AM 0.35), ``<SIL>`` had
9.1% of the frames (argmax) at update 5 and 4.8% by update 20, and stayed there to
update 160 while phoneme classes - HH most of all - took the rest of the silence. The
arm then sat on the plateau at ~79% PER.

**Deterministic annealing on the acoustics.** A lower AM scale is a higher temperature
on the emission term: softer posteriors, so the phoneme classes commit later, and a
relatively stronger LM, whose silence statistics now match the data (0.952 / 0.646 at
the sentence ends, 0.158 per word boundary). Any setting (AM a, LM 1, transition scale
ts) is a / 0.35 times (AM 0.35, LM 0.35 / a, ts 0.35 / a): AM 0.25 is the default with
the LM and the transitions at 1.4x and the posteriors at 0.71x the sharpness. §6.14
(``vq_gmm_tau_am``) raises the scale after formation; this tests lowering it during
formation. The oracle-segmented sweep learned much more slowly at 0.25 (72% at epoch 20
against 31% at 0.35), so it is meant for the formation phase only.

**One arm, one difference.** The default arm's model after update 4 (a pass boundary,
so the online quarters stay aligned), continued for 16 updates at training AM 0.25 with
everything else unchanged, against the arm's own updates 5-20 at 0.35. Read: ``<SIL>``'s
share through update 20 (the default fell from 9.1% to 4.8%) and the speech runs (the
default: 4.12, the silence-free control: 4.08 at update 20). Entropy is measured at each
arm's own scale and compares only within an arm. If silence holds, the schedule
(0.25 while the classes form, then 0.35) is the from-scratch follow-up.

Cost: 16 updates on the VAD frames, ~140 GPU-h, on gpu_11gb at ``--nice=1600``.
The reference is that config's finished jobs; this config runs under its own manager.

**The standard model: loops and scales only** (added 2026-11-06). Two more branches
from the same model, at AM 0.35, with no exit offsets at all. The speech loop carries
the 0.944-nat per-phoneme bonus as in the converged bonus-0.5 arm (loop 0.2061 at
ts = 0.35, 0.0863 at ts = 0.2), and silence has its own loop 0.71 (S / (1 - q) = 6.9
frames, the measured mean). The per-silence-frame term ts ln(q / p) is then part of
the model: 0.43 nats at ts = 0.35, 0.42 at 0.2. One E-step on the default arm's
update-20 model put both at 7.1% silence (argmax) in runs of 7.1 frames, speech 4.09,
against 4.9% / 5.7 / 4.12 for the default topology (``vq_gmm_tau_silence_calibration``).
Training moved the share far from such one-step values before (the +3 / +4-nat offset
arms), so only these runs tell. ts = 0.35 equals the AM scale, one scale for every
per-frame term; ts = 0.2 tests whether a lower transition weight changes the
formation, since the one-step calibration showed no difference.

*Result at update 20, and what follows (2026-11-12).* Both loops-only branches put
silence at 10.5-10.6% (argmax) in runs of 8.7-8.8 frames - 92-95% of the data's
silence segments, against the default's 65% - with speech runs at 4.07 (the
silence-free control: 4.08). ts 0.2 and 0.35 agree within 0.2 in every column. AM
0.25 delays formation by ~10 updates (entropy 2.95 at update 20, speech runs still 9.2
frames) while its silence share keeps falling. So:

- the ts 0.35 loops-only branch runs on to ``EXTENDED_UPDATES``, decoded every 10
  updates in vq_gmm_tau_silence, against the default (still on the plateau at update
  160) and the silence-free control (takeoff at updates 80-120);
- two more loops-only branches try shorter silence (``EXTRA_SILENCE_LOOPS``), since
  the runs came out ~2 frames long;
- every chain is scored on the training corpus (guided PER), once per pass.

**Loops only from scratch** (added 2026-11-15, ``SCRATCH_ARMS``). By update 50 the
extended branch stood at 70.0% (VAD cv), against the exit-offset arm's 79.4% at update
220 and still falling, but its first four updates were the exit-offset topology's. Two
arms start the loops-only model from the uniform table, as the reference did:

- S=2: the extended branch's topology (speech loop 0.2061, silence 0.71, ts = AM = 0.35);
- S=3: vq_gmm_tau_s3's fastest arm, bonus 2.5 x the LM's phoneme cost (speech loop
  0.011; converged at 11.4% by update 130 on the silence-free frames, at eta 1), with
  silence at q = 0.565, the S=2 loop's generative mean S / (1 - q) = 6.9 frames.

S=3 changes the silence pull: a silence loop frame scores ts ln(q / p) = 1.38 nats
over a speech loop frame (S=2: 0.43), but a 3-frame phoneme has no loop frames at all,
so over a whole stretch the two balance about as at S=2. Watch the silence share in
the first updates. Both use eta 1.5, the VAD frame codebook and 40 passes (unhashed),
decoded every 10 updates in vq_gmm_tau_silence at their own S.

**Pruned mode** (added 2026-11-19, ``PRUNED_*``; the op's SPEC.md 7, ``bench/report_pruned.md``
in the op repo). Both from-scratch arms are slow, at S=3 especially (1.5x the states).
Each arm's model after update ``PRUNED_BRANCH_UPDATE`` (a pass boundary) continues with
``BackoffFBSearch(prune_beam=PRUNED_BEAM)`` and nothing else changed, against the arm's
own updates from there: the forward-backward on the states within the beam of each
frame's best, everything else as before. On the bonus-0.5 run a 12.5-nat beam at AM 0.35
cost ~1% of the posteriors per frame and was 5-12x faster than exact mode from epoch
100 on (L40S), while the first epochs, whose posterior is still nearly the LM prior,
gain nothing - hence the branch rather than pruning from scratch. A batch whose support
does not fit the store runs in exact mode and is counted (``pruned_fallback_batches``).
Read: the guided PER, silence share and durations against the arm's own updates, the
decodes every 10 updates in vq_gmm_tau_silence, and the hours per update.

*Checked before launch (2026-11-19)* on the arms' own models through the pipeline's
recognizer, 71 sequences of a training quarter (``build/m6d/real_check.py`` in the op
repo). At beam 12.5 the search was 13.3x faster at S=2 (after update 80) and 29.6x at
S=3 (after update 71) on an A10, likewise on an L40S. It cost 0.6% and 0.5% of the
posteriors per frame (99.6% and 99.8% argmax agreement), with no fallbacks and no dead
sequences. The graph build (~70 s per task) and the scoring stay, so a 16-chunk update
should come out ~8x (S=2) and ~14x (S=3) cheaper on an A10. Beam 15 cost 0.15% and 0.11%
at about 5x and 10x.

**S=3 silence loops** (added 2026-11-19, ``S3_SILENCE_SWEEP``). The S=2 arm from scratch
took off at updates 80-100 (16.7% standard, 15.4% training-topology PER on VAD cv at
update 110, silence 10.9% in runs of 8.5). The S=3 arm stalled at ~65% from update 50,
with silence at 21.8% (argmax) in runs of 9.8 frames, against the data's 8.9% / 6.9. At
S=3 the speech loop is 0.011, so each silence loop frame gains ts ln(q / p) = 1.38 nats
over a speech loop frame (S=2: 0.43). Three arms lower q, otherwise as the q = 0.565
arm: 0.038 (the S=2 arm's q / p, 0.43 nats), 0.1 and 0.2 (0.77, 1.01 nats). Exact mode
to update 20, then pruned (beam 12.5) to update 160. Pruned training tracked the exact
chains from update 80 within 1 point of guided PER through the S=2 takeoff (20.0 against
20.2 at update 113) and within 0.1 at S=3. Read: the silence share and run length by
update 20, then whether one leaves the plateau.

*Result at update 160 (2026-11-29).* Training-topology PER on VAD cv (standard decode in
brackets), argmax silence share: q = 0.038 76.9% (65.8), 6.7%, still falling; q = 0.1
78.0% (69.6), 9.3%, flat from update 80; q = 0.2 took off at updates 80-100 to 20.9%
(17.2), 12.1% in runs of 7.8; q = 0.565 67.6% (62.5), 21.8%, -0.3 per 10 updates. The
takeoff is not monotone in q: q = 0.1 sits on the target share and stalls. At S=3 the
training-topology decode inserts more than the standard one (5.1% against 1.8%; S=2:
2.4% against 1.8%), so it is the worse of the two there. S=2 from scratch (pruned from
update 80) is converged at 15.2% (16.6): from update ~120 on, every pass repeats the
previous one's statistics (online B=4 with eta 1.5 ends in a 4-update cycle). Only
q = 0.038 runs on, to update 240 (``S3_SWEEP_EXTENDED_UPDATES``).
"""

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    DuplicateCovsJob,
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
)
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    Column,
    TextTableReport,
    clustering_statistics_per_epoch,
    param,
    relabel,
    statistic,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import phoneme_reference
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_lm import (
    frame_level_ls100,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_silence as silence
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_s3 import S3_MAX_FRAMES
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_s3_calibration import (
    calibration_lambda,
)
from i6_experiments.example_setups.guided_kmeans.config.lm.vq_gmm_tau_silence_lm import (
    vad_silence_lm,
)

exp_dir = "vq_gmm_tau_silence_am"
version = 1

#: The reference arm's chain is rebuilt up to here, all finished.
REFERENCE_UPDATES = 20
#: Branch after this update's model; a multiple of the batches per pass.
BRANCH_UPDATE = 4
TRAIN_AM = 0.25
#: Transition scales of the loops-only branches (module docstring), at AM 0.35.
LOOPS_ONLY_SCALES = [bonus.TRANSITION_SCALE, 0.2]
#: Passes from the branch point: 16 updates, numbered 5-20.
BRANCH_PASSES = 4
#: Unhashed. As vq_gmm_tau_silence's branch arms.
NUM_CHUNKS = 8
#: The loops-only branch at ts 0.35 runs on to this update (added 2026-11-12). By
#: update 20 it held 10.5% of the frames as silence in runs of 8.8 (default: 4.8% /
#: 5.7; target 8.9% / 6.9) with speech runs at 4.07, so it is the arm to follow to a
#: takeoff or a plateau. vq_gmm_tau_silence decodes it every 10 updates.
EXTENDED_UPDATES = 160
#: Unhashed: the extended arm on twice the short branches' chunks.
EXTENDED_CHUNKS = 16
#: More silence loops for loops-only branches at ts 0.35 (added 2026-11-12). q = 0.71
#: (generative mean 6.9 frames) put silence runs at 8.8 frames by update 20; these
#: give mean 4 and 5 frames, to bracket the 6.9-frame target from below.
EXTRA_SILENCE_LOOPS = [0.5, 0.6]
#: The S=3 speech bonus, as a fraction of the LM's phoneme cost: vq_gmm_tau_s3's
#: fastest arm (converged at 11.4% by update 130; 3.0 and 3.5 trail it).
S3_BONUS_FRACTION = 2.5
#: Silence at S=3 with the generative mean of q = 0.71 at S=2: S / (1 - q) = 6.9
#: frames, the measured mean.
S3_SILENCE_LOOP = round(1.0 - 3 * (1.0 - silence.SILENCE_LOOP) / bonus.NUM_STATES, 3)
#: Loops-only arms from scratch (added 2026-11-15), ``(S, bonus fraction, silence
#: loop, passes, chunks)``: the standard model from the first update, not branched
#: from the exit-offset arm's update 4. S=2 is the extended branch's topology; S=3
#: is vq_gmm_tau_s3's bonus-2.5 arm with silence on its own loop. Passes and chunks
#: are unhashed. Both stopped 2026-11-19 in favour of their pruned branches, which
#: tracked them from update 80 (S=2 within 0.5 points of guided PER through the
#: takeoff, S=3 within 0.1 on the plateau), to free the GPUs for S3_SILENCE_SWEEP:
#: S=2 at update 116 (converged, 15.4% training-topology PER at 110), S=3 at 92.
SCRATCH_ARMS = [
    (bonus.NUM_STATES, silence.REFERENCE_FRACTION, silence.SILENCE_LOOP, 29, 16),
    (3, S3_BONUS_FRACTION, S3_SILENCE_LOOP, 23, 16),
]
#: Pruned-mode branches of the SCRATCH_ARMS (added 2026-11-19, module docstring):
#: after this update's model, a multiple of the batches per pass.
PRUNED_BRANCH_UPDATE = 80
#: The beam in nats of the AM-scaled scores, as measured at AM 0.35. Hashed.
PRUNED_BEAM = 12.5
#: Passes from the branch point, unhashed: 20 reach update 160, where the arms end.
PRUNED_PASSES = 20
#: Silence loops for more S=3 arms (added 2026-11-19, module docstring). The q = 0.565
#: arm put 21.8% of the frames into silence (target 8.9%) in runs of 9.8 and stalled at
#: ~65% PER. Each silence loop frame gains ts ln(q / p) over a speech loop frame:
#: 1.38 nats there, 0.43 in the S=2 arm that took off. 0.038 matches S=2's ratio q / p
#: (0.43 nats); 0.1 and 0.2 lie between (0.77, 1.01 nats).
S3_SILENCE_SWEEP = [round(bonus.loop_for_lambda(calibration_lambda(S3_BONUS_FRACTION, 3),
                                                bonus.TRANSITION_SCALE)
                          * silence.SILENCE_LOOP
                          / bonus.loop_for_lambda(bonus.bonus_lambda(silence.REFERENCE_FRACTION),
                                                  bonus.TRANSITION_SCALE), 3),
                    0.1, 0.2]
#: The sweep arms run exact while the classes form, then pruned (``PRUNED_BEAM``)
#: from this update on to ``S3_SWEEP_UPDATES``. Both unhashed.
S3_SWEEP_EXACT_UPDATES = 20
S3_SWEEP_UPDATES = 160
#: Sweep arms run on past ``S3_SWEEP_UPDATES``, by silence loop (added 2026-11-29,
#: unhashed). At update 160 q = 0.038 was the one S=3 arm still moving: guided PER -0.25
#: per pass, training-topology PER on VAD cv 81.5 -> 76.9 over updates 80-160. The others
#: had stopped, in a 4-update cycle whose per-pass statistics repeat to 3 digits: q = 0.2
#: after its takeoff (20.9%), q = 0.1 at 78.0%, as had the S=2 arm (15.2%).
S3_SWEEP_EXTENDED_UPDATES = {S3_SILENCE_SWEEP[0]: 240}


def vad_codebook():
    """The from-scratch arms' frame codebook: vq_gmm_tau_silence's unguided k-means on
    the VAD frames, under their global covariance (unscaled)."""
    vad = silence.vad_frames()
    vad_base_covs = DuplicateCovsJob(
        GlobalCovarianceJob(vad.out_features).out_cov, bonus.NUM_CODEWORDS).out_covs
    return chunked_clustering(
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
        alias_prefix=f"guided_kmeans/{silence.exp_dir}/codebook-frames-vad-{bonus.NUM_CODEWORDS}",
    ).out_centroids[bonus.CODEBOOK_EPOCHS]


def build():
    """The reference chain up to ``REFERENCE_UPDATES`` and the branches from
    ``BRANCH_UPDATE``, registering nothing: :func:`run` reports them, and
    ``vq_gmm_tau_silence``'s presentation table decodes them.

    :return: ``(reference_name, reference, branches)``, a branch being ``(label,
        training AM, name, result, topology, start)``, with ``topology`` the transition
        model as ``vq_gmm_tau_silence.simulated_silence_scores`` takes it: speech loop,
        speech exit offset, silence loop, silence exit offset, transition scale, number
        of states; ``start`` is the update the chain continues (0: from scratch). The
        from-scratch loops-only arms (``SCRATCH_ARMS``) are branches with start 0.
    """
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    vad = silence.vad_frames()
    train_config = bonus._recog_config(bonus.LM_SCALE, 0.0, 1.0, use_fb=True)

    def search(loop_probability, transition_scale, exit_offset,
               silence_loop=silence.SILENCE_LOOP, num_states=bonus.NUM_STATES,
               max_frames=bonus.MAX_FRAMES, prune_beam=None):
        """The re-silenced LM, silence on its own loop; ``prune_beam`` for pruned mode."""
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=vad_silence_lm(bonus.LM_ORDER),
            lexicon=fb_lexicon,
            lm_scale=bonus.LM_SCALE,
            emission_scale=1.0,
            loop_probability=loop_probability,
            silence_loop_probability=silence_loop,
            transition_scale=transition_scale,
            num_states=num_states,
            apply_sentence_end=True,
            batch_size=bonus.BATCH_SIZE,
            max_frames=max_frames,
            checkpoint_interval=-1,
            storage_dtype="float32",
            exit_offset=exit_offset,
            prune_beam=prune_beam,
        )

    # vq_gmm_tau_silence's default: speech loop 0.5 with the bonus as an exit offset.
    default_search = search(
        silence.SPEECH_LOOP, bonus.TRANSITION_SCALE,
        {**{phoneme: silence.SPEECH_BONUS for phoneme in silence.PHONEMES},
         silence.SILENCE: silence.SILENCE_EXIT_OFFSET})

    def flavor(centroids, covs, mixtures, am_scale, backoff_fb):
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
            over_relaxation=silence.OVER_RELAXATION,
            backoff_fb=backoff_fb,
        )

    # Guided PER: each pass's first update scored on the training corpus (the
    # training search's argmax, silence dropped); a separate scoring job, so the
    # epoch jobs keep their hashes. The silence-free frames' tag list is the VAD
    # frames' and is what vq_gmm_tau_untied's reference was built from.
    score_reference = phoneme_reference("train-clean-100", frame_level_ls100().out_segments)

    def common(am_scale):
        return dict(
            score_reference=score_reference,
            features_hdf=vad.out_features,
            segments=vad.out_segments,
            recognition_config=train_config,
            lexicon=lexicon,
            num_clusters=bonus.NUM_LABELS,
            distance_scale=am_scale,
            use_forward_backward=True,
            rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
            num_workers=bonus.NUM_WORKERS,
            parent_threads=bonus.PARENT_THREADS,
            batches_per_epoch=silence.BATCHES_PER_EPOCH,
            ema=silence.EMA,
        )

    # vq_gmm_tau_silence's from-scratch VAD arm with the re-silenced LM, argument for
    # argument up to REFERENCE_UPDATES: its covariance, codebook and chain.
    vad_base_covs = DuplicateCovsJob(
        GlobalCovarianceJob(vad.out_features).out_cov, bonus.NUM_CODEWORDS).out_covs
    vad_covs = ScaleCovsJob(vad_base_covs, bonus.TAU).out_covs
    codebook = vad_codebook()
    uniform = NormalTableJob(
        bonus.NUM_LABELS, bonus.NUM_CODEWORDS, sigma=bonus.INIT_SIGMA, seed=bonus.SEED
    ).out_table
    reference_name = (
        f"weights_tau-{bonus.TAU}_s-{bonus.NUM_STATES}_init-uniform_cb-frames-vad_data-vad"
        f"_speech-{silence.SPEECH_LOOP:g}-exit-{silence.SPEECH_BONUS:g}"
        f"_sil-{silence.SILENCE_LOOP:g}-exit-{silence.SILENCE_EXIT_OFFSET:g}"
        f"_online-b{silence.BATCHES_PER_EPOCH}_ema-{silence.EMA.alpha:g}"
        f"_relax-{silence.OVER_RELAXATION:g}_lm-vadsil")
    assert REFERENCE_UPDATES % silence.BATCHES_PER_EPOCH == 0
    assert BRANCH_UPDATE % silence.BATCHES_PER_EPOCH == 0
    reference = chunked_clustering(
        num_epochs=REFERENCE_UPDATES // silence.BATCHES_PER_EPOCH,
        flavor=flavor(codebook, vad_covs, uniform, bonus.AM_SCALE, default_search),
        num_chunks=silence.CHUNKS,
        rqmt=silence.RQMT,
        alias_prefix=f"guided_kmeans/{silence.exp_dir}/{reference_name}",
        **common(bonus.AM_SCALE),
    )

    # (label, training AM, search, job name, topology, passes, chunks) per branch from
    # BRANCH_UPDATE. Passes and chunks are unhashed: extending a chain resumes it.
    extended_passes = (EXTENDED_UPDATES - BRANCH_UPDATE) // silence.BATCHES_PER_EPOCH
    branch_arms = [(f"AM {TRAIN_AM:g} from update {BRANCH_UPDATE}", TRAIN_AM, default_search,
                    f"{reference_name}_branch-upd{BRANCH_UPDATE}_am-{TRAIN_AM:g}",
                    (silence.SPEECH_LOOP, silence.SPEECH_BONUS, silence.SILENCE_LOOP,
                     silence.SILENCE_EXIT_OFFSET, bonus.TRANSITION_SCALE, bonus.NUM_STATES),
                    BRANCH_PASSES, NUM_CHUNKS)]
    reference_lam = bonus.bonus_lambda(silence.REFERENCE_FRACTION)
    loops_only = [(ts, silence.SILENCE_LOOP) for ts in LOOPS_ONLY_SCALES] + [
        (bonus.TRANSITION_SCALE, q) for q in EXTRA_SILENCE_LOOPS]
    for ts, q in loops_only:
        # The per-phoneme bonus as a low speech loop: ts * logit(p) = lambda.
        p = bonus.loop_for_lambda(reference_lam, ts)
        extended = (ts, q) == (bonus.TRANSITION_SCALE, silence.SILENCE_LOOP)
        q_label = "" if q == silence.SILENCE_LOOP else f", q {q:g}"
        branch_arms.append((
            f"loops only, ts {ts:g}{q_label}, from update {BRANCH_UPDATE}", bonus.AM_SCALE,
            search(p, ts, None, silence_loop=q),
            f"{reference_name}_branch-upd{BRANCH_UPDATE}_loops-ts-{ts:g}_p-{round(p, 4)}"
            f"_q-{q:g}",
            (p, 0.0, q, 0.0, ts, bonus.NUM_STATES),
            extended_passes if extended else BRANCH_PASSES,
            EXTENDED_CHUNKS if extended else NUM_CHUNKS))
    branches = []
    for label, am, backoff_fb, name, topology, passes, chunks in branch_arms:
        branch = chunked_clustering(
            num_epochs=passes,
            flavor=flavor(codebook, vad_covs,
                          reference.jobs[BRANCH_UPDATE - 1].artifact("mixtures"), am,
                          backoff_fb),
            num_chunks=chunks,
            rqmt=silence.RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
            **common(am),
        )
        branches.append((label, am, name, branch, topology, BRANCH_UPDATE))

    # The loops-only arms from scratch: the reference's start, the loops-only search.
    ts = bonus.TRANSITION_SCALE
    assert PRUNED_BRANCH_UPDATE % silence.BATCHES_PER_EPOCH == 0
    assert S3_SWEEP_EXACT_UPDATES % silence.BATCHES_PER_EPOCH == 0
    pruned_branches = []

    def scratch_arm(num_states, fraction, q, passes, chunks, pruned_update, pruned_passes):
        """A from-scratch loops-only chain, and its pruned-mode branch: the chain's model
        after ``pruned_update``, the same search with a beam, the same chunks and
        requirements."""
        p = bonus.loop_for_lambda(calibration_lambda(fraction, num_states), ts)
        name = (f"weights_tau-{bonus.TAU}_s-{num_states}_init-uniform_cb-frames-vad_data-vad"
                f"_loops-ts-{ts:g}_p-{round(p, 4)}_q-{q:g}"
                f"_online-b{silence.BATCHES_PER_EPOCH}_ema-{silence.EMA.alpha:g}"
                f"_relax-{silence.OVER_RELAXATION:g}_lm-vadsil")
        states_label = "" if num_states == bonus.NUM_STATES else f", S={num_states}"
        q_label = "" if q == silence.SILENCE_LOOP else f", q {q:g}"
        max_frames = bonus.MAX_FRAMES if num_states == bonus.NUM_STATES else S3_MAX_FRAMES
        chain = chunked_clustering(
            num_epochs=passes,
            flavor=flavor(codebook, vad_covs, uniform, bonus.AM_SCALE,
                          search(p, ts, None, silence_loop=q, num_states=num_states,
                                 max_frames=max_frames)),
            num_chunks=chunks,
            rqmt=silence.RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
            **common(bonus.AM_SCALE),
        )
        topology = (p, 0.0, q, 0.0, ts, num_states)
        branches.append((f"loops only{states_label}{q_label}, from scratch", bonus.AM_SCALE,
                         name, chain, topology, 0))

        pruned_name = f"{name}_branch-upd{pruned_update}_pruned-beam-{PRUNED_BEAM:g}"
        pruned = chunked_clustering(
            num_epochs=pruned_passes,
            flavor=flavor(codebook, vad_covs,
                          chain.jobs[pruned_update - 1].artifact("mixtures"),
                          bonus.AM_SCALE,
                          search(p, ts, None, silence_loop=q, num_states=num_states,
                                 max_frames=max_frames, prune_beam=PRUNED_BEAM)),
            num_chunks=chunks,
            rqmt=silence.RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{pruned_name}",
            **common(bonus.AM_SCALE),
        )
        pruned_branches.append((
            f"loops only{states_label}{q_label}, pruned (beam {PRUNED_BEAM:g}), "
            f"from update {pruned_update}", bonus.AM_SCALE, pruned_name, pruned,
            topology, pruned_update))

    for num_states, fraction, q, passes, chunks in SCRATCH_ARMS:
        scratch_arm(num_states, fraction, q, passes, chunks, PRUNED_BRANCH_UPDATE,
                    PRUNED_PASSES)
    # The S=3 silence sweep: exact to S3_SWEEP_EXACT_UPDATES, pruned from there.
    for q in S3_SILENCE_SWEEP:
        sweep_updates = S3_SWEEP_EXTENDED_UPDATES.get(q, S3_SWEEP_UPDATES)
        assert sweep_updates % silence.BATCHES_PER_EPOCH == 0
        scratch_arm(3, S3_BONUS_FRACTION, q,
                    S3_SWEEP_EXACT_UPDATES // silence.BATCHES_PER_EPOCH, 16,
                    S3_SWEEP_EXACT_UPDATES,
                    (sweep_updates - S3_SWEEP_EXACT_UPDATES) // silence.BATCHES_PER_EPOCH)
    return reference_name, reference, branches + pruned_branches


def run():
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    reference_name, reference, branches = build()

    passes = Column("passes", ("Corpus", "passes"),
                    lambda row: row.values.get("passes"), fmt="{:g}")
    report = TextTableReport(
        columns=[param("run", header=("Run",)),
                 param("am", header=("Train", "AM"), fmt="{:g}"),
                 relabel("epoch", "Update"), passes,
                 "guided_per", "guided_del", "guided_ins",
                 "posterior_entropy", "cluster_perplexity",
                 statistic("silence_share_soft", ("Sil.", "share [%]"), fmt="{:.1f}", scale=100),
                 statistic("silence_share_argmax", ("Sil. share", "argmax [%]"), fmt="{:.1f}",
                           scale=100),
                 statistic("silence_duration_argmax", ("Sil. dur.", "(argmax)"), fmt="{:.2f}"),
                 statistic("speech_duration_argmax", ("Phon. dur.", "(argmax)"), fmt="{:.2f}"),
                 "boundary_rate", "dead_clusters",
                 statistic("mixture_kl_applied_step", ("Applied", "KL [nats]"), fmt="{:.2e}"),
                 statistic("mixture_clipped_fraction", ("At floor", "[%]"), fmt="{:.1f}",
                           scale=100),
                 statistic("pruned_survivors_per_frame", ("Pruned", "surv./frame"),
                           fmt="{:.0f}"),
                 statistic("pruned_fallback_batches", ("Exact", "fallbacks"), fmt="{:g}")],
        sort_by=["run"],
        drop_empty_rows=True,
        title=(
            f"Branches from update {BRANCH_UPDATE} of vq_gmm_tau_silence's from-scratch VAD "
            f"arm with the re-silenced LM (default: AM {bonus.AM_SCALE:g}, speech loop "
            f"{silence.SPEECH_LOOP} with a {silence.SPEECH_BONUS:g}-nat exit bonus, silence "
            f"loop {silence.SILENCE_LOOP}; online EM B={silence.BATCHES_PER_EPOCH}, eta "
            f"{silence.OVER_RELAXATION:g}): training AM {TRAIN_AM:g}, and loops only (the "
            f"bonus as a low speech loop, no offsets) at ts "
            f"{' and '.join(f'{ts:g}' for ts in LOOPS_ONLY_SCALES)}; and loops only from "
            f"scratch at S=2 and S=3 (speech bonus {S3_BONUS_FRACTION:g} x the LM cost, "
            f"silence loop {S3_SILENCE_LOOP:g}). A "
            f"row is the job of that update, measured with the previous update's model on "
            f"that step's quarter. Guided PER scores that job's argmax on its quarter of "
            f"the training corpus, at each pass's first update, with silence dropped; it is "
            f"what the training search believes, not a decode. Entropy is at the arm's own "
            f"scale; silence share and durations compare directly. Targets: silence 8.9% "
            f"in runs of 6.9 frames."
        ),
    )
    # (label, AM, name, chain, update of the chain's first job minus 1)
    arms = [("default", bonus.AM_SCALE, reference_name, reference, 0)]
    for label, am, name, branch, _, start in branches:
        arms.append((label, am, name, branch, start))
    for label, am, name, chain, offset in arms:
        statistics = {offset + k: job.out_statistics
                      for k, job in enumerate(chain.jobs, start=1)}
        progress = clustering_statistics_per_epoch(
            statistics, name=name, epoch_offset=0, lexicon=lexicon)
        for k in statistics:
            # The guided score of pass e belongs to that pass's first job.
            first_of_pass = (k - offset - 1) % silence.BATCHES_PER_EPOCH == 0
            guided = (chain.guided_score_row((k - offset - 1) // silence.BATCHES_PER_EPOCH)
                      if first_of_pass else {})
            report.add_row(params={"run": label, "am": am}, epoch=k, statistics=progress,
                           values={"passes": k / silence.BATCHES_PER_EPOCH, **guided})
    report.register(
        f"guided_kmeans/{exp_dir}/convergence_{version}.txt",
        required=report, update_frequency=60,
    )


def py():
    run()

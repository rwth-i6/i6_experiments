"""Duration models in training: head-tail blocks at S = 3, exact, then pruned.

The op's SPEC.md 16 (general phoneme topologies, G1-G5) and 16.10 (G4: pruned mode for
any topology). Every S > 1 run so far used the linear topology: S states that loop or
move forward, so that a phoneme lasts at least S frames. Its durations are negative
binomial: none below S, and above S a geometric tail.

The alignment disagrees with that. On the VAD frames with their silence kept
(``vq_gmm_tau_silence.vad_frames()``), 3,464,925 speech segments last 3.99 frames on
average, but 8.0% last one frame and 24.4% two. S=3 forbids a third of the segments.
The 195,066 silence segments last 6.92 frames, 3.4% one and 7.7% two.

**The head-tail block** (SPEC.md 16.1, ``HeadTailDuration``) keeps S = 3 states. States
0 and 1 exit with hazards h_0 and h_1 or move forward, and state 2 loops with q. Each
arm's model is a normalized duration distribution, purely probabilities: no exit offsets,
no bonuses. The arms differ only in those probabilities. Like every transition weight,
they enter at the transition scale ts = AM = 0.35.

**What the linear arms' bonus is, in probabilities.** The loops-only arms are also pure
probabilities. The bonus of ``vq_gmm_tau_bonus`` is not a separate term there; it is what
a low loop implies. A d-frame phoneme scores ts ((d - S) ln p + S ln(1 - p)), and summed
over a sequence the d ln p terms are constant. So splitting one segment into two changes
the score by S ts ln((1 - p) / p) and by nothing else: +0.944 nats at S=2 (p = 0.2061) and
+4.72 at S=3 (p = 0.011). That incentive per phoneme offsets the LM's cost per phoneme,
1.888 nats. In duration terms, the S=2 arm's prior expects phonemes of 2.52 frames, where
the data has 3.99. For a head-tail block the same quantity is
ts (ln(1 - h_0) + ln(1 - h_1) + ln(1 - q) - 3 ln q), the ``split_score`` the fit job
reports, unscaled.

The arms (``ARMS``), all fitted to the VAD alignment's segment lengths by
``DurationFromAlignmentJob``:

- ``global``: one block for every speech phoneme, pooled, and silence on its own. That is
  six numbers. Speech: h = (0.080, 0.265), q = 0.672, a mean of 3.99 frames. Silence:
  h = (0.034, 0.080), q = 0.821, 6.92 frames. A split scores -0.11 nats: the data's
  durations carry no incentive to segment.
- ``phoneme``: a block per phoneme and one for silence, 120 numbers. The tail loops range
  over 0.19-0.86. This is the oracle arm: the alignment's own durations.
- ``global, q 0.315``: the global block's hazards and silence, with the speech tail loop
  set to ``SHORT_TAIL_LOOP`` = 0.315. There a split scores +0.944 nats, as in the S=2
  linear arm, at a speech mean of 2.91 frames. This arm is the S=2 arm's incentive with
  the alignment's short durations allowed, still in probabilities.

The silence pull is much weaker. A silence tail frame scores ts ln(q_sil / q_speech) =
0.07 nats over a speech tail frame in the global arm, and 0.33 with the short tail. It was
0.43 in the S=2 loops-only arm, which took off, and 1.38 in the S=3 arm at q = 0.565,
which stalled with 21.8% silence (``vq_gmm_tau_silence_am``).

*Checked before launch (2026-11-29)* with ``build/g5/duration_check.py`` in the op's
clone. Every search ran on one set of emissions, from the converged S=2 loops-only arm
(update 159), on 71 sequences (38,270 frames) of its quarter, and was compared with the
alignment:

=============================  ==========  =========  ============  ===========  ==========
search                         frame acc.  silence    speech run    segments     boundaries
                                           (8.7%)     (4.13)        per ref.     P / R
=============================  ==========  =========  ============  ===========  ==========
linear S=2, p 0.2061, q 0.71   65.2%       11.0%      4.18          0.97         77.8 / 78.6
linear S=3, p 0.011, q 0.2     62.4%       11.6%      4.10          0.98         74.3 / 78.7
head-tail global               65.2%       10.3%      4.38          0.93         79.3 / 75.0
head-tail phoneme              66.5%       10.4%      4.31          0.94         80.8 / 77.4
head-tail global, q 0.315      65.6%       10.9%      4.18          0.97         78.7 / 77.8
=============================  ==========  =========  ============  ===========  ==========

These emissions were trained under the linear S=2 topology, which favours it. All 71
sequences stayed alive in every search. In pruned mode at beam 12.5, the global and
phoneme arms ran 18.7x and 20.3x faster than exact mode. The gap was 0.68 and 0.61
nats per sequence, the TV 0.65% and 0.61%, and the argmax agreed on 99.7% of frames,
with no fallbacks. Peak memory was 7.0 GB at the pipeline's batches. The arms' own
first-update jobs (uniform table, 36 sequences, an A10) kept every sequence alive at
9.2-9.5 ms per frame and at most 6.7 GB. Pruned mode gained nothing there. Its support
did not fit the 4 GB store, so every batch ran in exact mode, 4% slower. That is why the
arms start exact.

**The runs** are ``vq_gmm_tau_silence_am``'s loops-only arms from scratch with only the
transition model changed: VAD frames with silence, the re-silenced LM, the VAD frame
codebook and its covariance, the uniform table, AM = ts = 0.35, online EM with B = 4 and
eta = 1.5, 16 chunks, and the guided PER on the training corpus. Like that config's S=3
silence sweep, each arm runs in exact mode to ``EXACT_UPDATES`` while the posterior is
still nearly the LM prior. From that update's model it continues in pruned mode at
``PRUNED_BEAM`` to ``UPDATES``. The references are ``vq_gmm_tau_silence_am``'s finished
from-scratch arms: S=2 loops-only (15.2% training-topology PER at update 160) and the
S=3 sweep q = 0.038 / 0.1 / 0.2 (76.9 / 78.0 / 20.9%). Their rows are the same jobs, up
to update 160.

**Reading.** Per update: guided PER, the silence share and the argmax durations of speech
and silence, against the targets of 8.9% silence in runs of 6.9 frames and phonemes of
3.99 frames. Also the boundary rate, and the support the beam kept. At ``DECODE_UPDATES``:
the standard decode (mean-pooled cv on the alignment's segments, LM 1.0), on both cv
conditions. These models have no training-topology decode, because RASR has no
head-tail topology yet; a colleague is adding it (SPEC.md 16.12). The references' decodes
are those of ``vq_gmm_tau_silence``, with the same jobs.

Needs the op with G1, G2 and G4 and the pipeline's G5 (``duration.py``,
``setup/duration_models.py``). Launched 2026-12-01; each arm took ~890 GPU-h: 255 for the
20 exact updates (12.7 per update) and 632 for the 140 pruned ones (4.5 per update,
against 2.3 for the linear arms' pruned updates).

*Result at update 160 (2026-12-05).* No arm left the plateau. Guided PER at update 157
was: global 75.8 and phoneme 80.4, both flat since update ~41, and global with q 0.315
66.1, still falling slowly. The standard decode on VAD cv gave 77.4 / 83.8 / 62.6%,
against 16.6% for linear S=2 and 17.2% for linear S=3 at q 0.2. Those two took off at
updates 80-100. The fitted blocks under-segment, at 5.5-5.6 frames per phoneme (argmax)
against the data's 4.0; the short tail gave 4.2. That is what their exit bonus
predicts: -0.11 nats per phoneme, where the linear arms that took off pay +0.944 (S=2)
and +4.72 (S=3).

*Added 2026-12-07*, on the owner's two ideas:

1. **Matched arms** (``MATCHED_ARMS``) give a head-tail block the exit bonus of a linear
   arm that took off, still in probabilities. The hazards stay the alignment's, and every
   tail loop is set so that the block's split score (its exit bonus,
   ``HeadTailDuration.split_score``) is the linear arm's: S ln((1 - p) / p) for speech and
   S ln((1 - q) / q) for silence (``DurationFromAlignmentJob(split_scores=)``):

   - linear S=2 (``s2``): speech +0.944 and silence -0.627 nats at ts 0.35. Global:
     speech q 0.315 (mean 2.91 frames), silence q 0.875 (9.05). Per phoneme: speech q
     0.26-0.35 (2.3-3.5 frames).
   - linear S=3, q 0.2 (``s3``): speech +4.72 and silence +1.46 nats. Global: speech q
     0.0098 (mean 2.60 frames: the tail is all but gone, as with the linear arm's loop of
     0.011, but durations 1 and 2 keep the alignment's frequencies), silence q 0.221
     (3.11). Per phoneme: speech q 0.008-0.011 (2.2-3.0 frames).

   The silence pull per tail frame comes out close to the linear arms' as well: 0.36 nats
   against 0.43 (S=2), and 1.09 against 1.02 (S=3). (global, s2) is not an arm, because
   its speech block is the q 0.315 arm's; only its silence differs, at -0.63 against
   -0.44 nats. The arms run from scratch on the schedule above.

2. **Branches** (``BRANCH_UPDATES``, ``BRANCH_FITS``) put the fitted blocks (global and
   phoneme, no bonus) on the linear S=2 and S=3 arms' models after updates 80 (before
   their takeoff) and 160 (converged). The branches run in pruned mode from the start, for
   10 passes from update 80 and 5 from update 160, and are decoded at their last update.
   They ask whether the data's durations hold or improve a model the linear topology has
   formed, and whether they still take off from update 80.

Estimated cost: three matched arms at ~890 GPU-h each, and 4 x 40 + 4 x 20 branch
updates at ~2.5-4.5 GPU-h, ~600-1,100 GPU-h. Not launched.
"""

import math

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    GMM_ALIGNMENT_CV,
    INPUT_DATA as input_data,
)
from i6_experiments.example_setups.guided_kmeans.setup.vq_baseline import (
    SegmentedFeaturesFromAlignmentJob,
)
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
from i6_experiments.example_setups.guided_kmeans.setup.duration_models import (
    DurationFromAlignmentJob,
)
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.chunked.flavors import (
    BackoffFBSearch,
)
from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.duration import (
    SavedDuration,
)
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import (
    create_lexicon,
    create_fb_lexicon,
)
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import (
    DecodeConfig,
    decode_and_score,
    phoneme_reference,
)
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
    param,
    relabel,
    statistic,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_lm import (
    frame_level_ls100,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.vq.vq_unsupervised import (
    silence_free_cv_features,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_silence as silence
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_silence_am as silence_am
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_s3 import S3_MAX_FRAMES
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_s3_calibration import (
    calibration_lambda,
)
from i6_experiments.example_setups.guided_kmeans.config.lm.vq_gmm_tau_silence_lm import (
    vad_silence_lm,
)

exp_dir = "vq_gmm_tau_duration"
version = 1

#: States of the head-tail block. Hashed.
NUM_STATES = 3
#: The speech tail loop of the short-tail arm: with the global fit's hazards, a split then
#: scores +0.944 nats at ts 0.35, as in the S=2 linear arm (module docstring). Hashed.
SHORT_TAIL_LOOP = 0.315
#: ``(tying, speech tail loop)`` per arm (module docstring); None keeps the fitted one.
#: Pure probabilities, no exit offsets. Hashed.
ARMS = [("global", None), ("phoneme", None), ("global", SHORT_TAIL_LOOP)]
#: The linear arms of vq_gmm_tau_silence_am that took off from scratch, ``{key: (S, speech
#: bonus fraction, silence loop)}``: S=2 loops-only (p 0.2061, q 0.71) and the S=3 sweep
#: arm at q = 0.2 (p 0.011). The matched arms take their exit bonuses, and the branches
#: start from their models.
LINEAR = {
    "s2": (bonus.NUM_STATES, silence.REFERENCE_FRACTION, silence.SILENCE_LOOP),
    "s3": (3, silence_am.S3_BONUS_FRACTION, 0.2),
}
assert LINEAR["s3"][2] in silence_am.S3_SILENCE_SWEEP
#: Matched arms from scratch (added 2026-12-07), ``(tying, linear key)``: the fitted
#: hazards, with every tail loop set so that the block's exit bonus equals the linear
#: arm's, for speech and for silence separately (module docstring). (global, s2) is left
#: out: its speech block is the ``SHORT_TAIL_LOOP`` arm's. Hashed.
MATCHED_ARMS = [("global", "s3"), ("phoneme", "s2"), ("phoneme", "s3")]
#: Branches from the linear arms (added 2026-12-07): the fitted blocks (``BRANCH_FITS``,
#: keys of the pure ``ARMS``) from the model after each of ``BRANCH_UPDATES`` of each
#: arm in ``LINEAR``, in pruned mode from the start. Passes per branch point, unhashed:
#: raising one resumes those branches.
BRANCH_FITS = ["global", "phoneme"]
BRANCH_UPDATES = {80: 10, 160: 5}
#: Exact mode to this update, a pass boundary, then pruned from its model. Unhashed, as
#: is ``UPDATES``. Raising ``UPDATES`` resumes the pruned chain.
EXACT_UPDATES = 20
UPDATES = 160
#: The beam, in nats of the AM-scaled scores, as for the linear arms. Hashed.
PRUNED_BEAM = silence_am.PRUNED_BEAM
#: Unhashed: as the S=3 silence sweep.
CHUNKS = 16
#: Updates with a standard decode, both cv conditions.
DECODE_UPDATES = [80, 160]
#: The last update shown of vq_gmm_tau_silence_am's from-scratch arms, the references.
#: Their chains are that config's jobs, and q = 0.038 runs on to 240 there.
REFERENCE_UPDATES = 160


def build():
    """The arms' chains and the branches, registering nothing.

    :return: ``(codebook, arms, branches, am_branches)``. An arm is ``(label, name,
        chain, pruned)``: the exact chain to ``EXACT_UPDATES`` and its pruned
        continuation from there. A branch is ``(label, name, chain, start)``, its first
        job being update ``start + 1``. ``am_branches`` is
        ``vq_gmm_tau_silence_am.build()``'s.
    """
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    vad = silence.vad_frames()
    train_config = bonus._recog_config(bonus.LM_SCALE, 0.0, 1.0, use_fb=True)
    ts = bonus.TRANSITION_SCALE

    # vq_gmm_tau_silence_am.build()'s model, argument for argument: the same jobs.
    vad_base_covs = DuplicateCovsJob(
        GlobalCovarianceJob(vad.out_features).out_cov, bonus.NUM_CODEWORDS).out_covs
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
        alias_prefix=f"guided_kmeans/{silence.exp_dir}/codebook-frames-vad-{bonus.NUM_CODEWORDS}",
    ).out_centroids[bonus.CODEBOOK_EPOCHS]
    uniform = NormalTableJob(
        bonus.NUM_LABELS, bonus.NUM_CODEWORDS, sigma=bonus.INIT_SIGMA, seed=bonus.SEED
    ).out_table
    score_reference = phoneme_reference("train-clean-100", frame_level_ls100().out_segments)
    common = dict(
        score_reference=score_reference,
        features_hdf=vad.out_features,
        segments=vad.out_segments,
        recognition_config=train_config,
        lexicon=lexicon,
        num_clusters=bonus.NUM_LABELS,
        distance_scale=bonus.AM_SCALE,
        use_forward_backward=True,
        rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
        num_workers=bonus.NUM_WORKERS,
        parent_threads=bonus.PARENT_THREADS,
        batches_per_epoch=silence.BATCHES_PER_EPOCH,
        ema=silence.EMA,
    )

    def search(duration_model, prune_beam=None):
        """vq_gmm_tau_silence_am's search with a duration model in place of the loops."""
        return BackoffFBSearch(
            backoff_fb_root=tools.BACKOFF_FB,
            arpa_path=vad_silence_lm(bonus.LM_ORDER),
            lexicon=fb_lexicon,
            lm_scale=bonus.LM_SCALE,
            emission_scale=1.0,
            duration_model=duration_model,
            transition_scale=ts,
            apply_sentence_end=True,
            batch_size=bonus.BATCH_SIZE,
            max_frames=S3_MAX_FRAMES,
            checkpoint_interval=-1,
            storage_dtype="float32",
            prune_beam=prune_beam,
        )

    def flavor(mixtures, backoff_fb):
        return mixture_flavor(
            centroids=codebook,
            covs=vad_covs,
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
            over_relaxation=silence.OVER_RELAXATION,
            backoff_fb=backoff_fb,
        )

    # (key, label, DurationFromAlignmentJob's tying arguments) per arm from scratch.
    specs = []
    for tying, tail_loop in ARMS:
        key = tying if tail_loop is None else f"{tying}-q{tail_loop:g}"
        label = f"head-tail S={NUM_STATES}, {tying}" + (
            "" if tail_loop is None else f", q {tail_loop:g}")
        specs.append((key, label, dict(tying=tying, tail_loop=tail_loop)))
    for tying, linear in MATCHED_ARMS:
        specs.append((f"{tying}-match-{linear}",
                      f"head-tail S={NUM_STATES}, {tying}, exit bonus of linear {linear.upper()}",
                      dict(tying=tying, split_scores=linear_split_scores(linear))))
    fits = {}
    for key, _, kwargs in specs:
        fit = DurationFromAlignmentJob(
            vad.out_labels, fb_lexicon, num_states=NUM_STATES,
            untied=(silence.SILENCE,) if kwargs["tying"] == "global" else (), **kwargs)
        fit.add_alias(f"guided_kmeans/{exp_dir}/duration_vad_s-{NUM_STATES}_{key}")
        tk.register_output(f"guided_kmeans/{exp_dir}/duration/{key}_statistics.json",
                           fit.out_statistics)
        fits[key] = SavedDuration(fit.out_model, num_states=NUM_STATES)

    assert EXACT_UPDATES % silence.BATCHES_PER_EPOCH == 0
    assert UPDATES % silence.BATCHES_PER_EPOCH == 0
    arms = []
    for key, label, _ in specs:
        name = (f"weights_tau-{bonus.TAU}_s-{NUM_STATES}_init-uniform_cb-frames-vad_data-vad"
                f"_dur-headtail-{key}_ts-{ts:g}"
                f"_online-b{silence.BATCHES_PER_EPOCH}_ema-{silence.EMA.alpha:g}"
                f"_relax-{silence.OVER_RELAXATION:g}_lm-vadsil")
        chain = chunked_clustering(
            num_epochs=EXACT_UPDATES // silence.BATCHES_PER_EPOCH,
            flavor=flavor(uniform, search(fits[key])),
            num_chunks=CHUNKS,
            rqmt=silence.RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
            **common,
        )
        pruned_name = f"{name}_branch-upd{EXACT_UPDATES}_pruned-beam-{PRUNED_BEAM:g}"
        pruned = chunked_clustering(
            num_epochs=(UPDATES - EXACT_UPDATES) // silence.BATCHES_PER_EPOCH,
            flavor=flavor(chain.jobs[EXACT_UPDATES - 1].artifact("mixtures"),
                          search(fits[key], prune_beam=PRUNED_BEAM)),
            num_chunks=CHUNKS,
            rqmt=silence.RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{pruned_name}",
            **common,
        )
        arms.append((label, name, chain, pruned))

    # The fitted blocks branched from the linear arms' models (idea 2 of 2026-12-07).
    _, _, am_branches = silence_am.build()
    linear = linear_chains(am_branches)
    branches = []
    for lin, (lin_label, lin_name, segments) in sorted(linear.items()):
        for start, passes in sorted(BRANCH_UPDATES.items()):
            assert start % silence.BATCHES_PER_EPOCH == 0
            job = job_of_update(segments, start)
            for key in BRANCH_FITS:
                name = f"{lin_name}_branch-upd{start}_dur-headtail-{key}_pruned-beam-{PRUNED_BEAM:g}"
                chain = chunked_clustering(
                    num_epochs=passes,
                    flavor=flavor(job.artifact("mixtures"),
                                  search(fits[key], prune_beam=PRUNED_BEAM)),
                    num_chunks=CHUNKS,
                    rqmt=silence.RQMT,
                    alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
                    **common,
                )
                branches.append((f"head-tail {key} from linear {lin.upper()} upd {start}",
                                 name, chain, start))
    return codebook, arms, branches, am_branches


def linear_split_scores(key):
    """``DurationFromAlignmentJob(split_scores=)`` for the exit bonuses of ``LINEAR[key]``:
    S ln((1 - p) / p) for speech, S ln((1 - q) / q) for silence, unscaled (both arms run
    at the same transition scale). Rounded so that the hashed values reproduce."""
    num_states, fraction, silence_loop = LINEAR[key]
    p = bonus.loop_for_lambda(calibration_lambda(fraction, num_states), bonus.TRANSITION_SCALE)
    return {
        "*": round(num_states * math.log((1.0 - p) / p), 6),
        silence.SILENCE: round(num_states * math.log((1.0 - silence_loop) / silence_loop), 6),
    }


def linear_chains(am_branches):
    """``{key: (label, name, segments)}`` for the arms of ``LINEAR``, from
    ``vq_gmm_tau_silence_am.build()``'s branches: the from-scratch chain and its pruned
    continuation, ``segments`` being ``[(first update - 1, chain)]`` in order."""
    out = {}
    for key, (num_states, _, silence_loop) in LINEAR.items():
        label, name, chain = next(
            (label, name, chain) for label, _, name, chain, top, start in am_branches
            if start == 0 and top[5] == num_states and top[2] == silence_loop)
        start, branch = next(
            (start, branch) for _, _, other, branch, _, start in am_branches
            if other.startswith(f"{name}_branch-upd") and "_pruned-" in other)
        out[key] = (label, name, [(0, _Truncated(chain, start)), (start, branch)])
    return out


def job_of_update(segments, update):
    """The epoch job of ``update`` in ``segments``; its model is the one after it."""
    for offset, chain in reversed(segments):
        if offset < update <= offset + len(chain.jobs):
            return chain.jobs[update - offset - 1]
    raise ValueError(f"no job for update {update}")


def run():
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    codebook, arms, branches, am_branches = build()
    decode_config_rasr = bonus._recog_config(1.0, 0.0, None, use_fb=False)

    # The references: silence_am's from-scratch loops-only arms. Each is the exact chain
    # and its pruned continuation, which silence_am lists after it.
    from_scratch = [(label, name, chain) for label, _, name, chain, _, start in am_branches
                    if start == 0]
    references = []
    for label, name, chain in from_scratch:
        continuation = next(
            ((start, branch) for _, _, other, branch, _, start in am_branches
             if other.startswith(f"{name}_branch-upd") and "_pruned-" in other), None)
        references.append((label, name, chain, continuation))

    # --- the standard decode on both cv conditions, as vq_gmm_tau_silence's ----------
    cv_segments = silence_free_cv_features().out_segments
    cv_sets = {}
    for condition, exclude in (("oracle", (0,)), ("VAD", ())):
        pooled = SegmentedFeaturesFromAlignmentJob(
            features_hdf=input_data["cv"]["features"],
            alignment=GMM_ALIGNMENT_CV,
            exclude_labels=exclude,
            pooling="mean",
        )
        cv_sets[condition] = DatasetConfig(audio_hdf_path=pooled.out_features,
                                           sampling_method=SegmentFile(cv_segments),
                                           precomputed=True)
    recog_results = []

    def decode(name, model_dir, update, condition):
        dc = DecodeConfig(
            centroids=codebook,
            model_dir=model_dir,
            recog_rasr_config=decode_config_rasr,
            distance_scale=bonus.BASE_DECODE_SCALE,
            write_frame_labels=True,
            num_workers=bonus.DECODE_WORKERS,
        )
        suffix = "" if condition == "oracle" else "_cv-vad"
        decode_name = f"{name}_upd-{update}_ds-{bonus.BASE_DECODE_SCALE}{suffix}"
        res = decode_and_score(decode_name, "cv", dc, cv_sets[condition],
                               rasr_path=tools.RASR_PATH, device="cpu",
                               corpus_key="train-other-960")
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{decode_name}_per", res.per)
        recog_results.append(res)
        return res

    # --- reports ------------------------------------------------------------------------
    passes = Column("passes", ("Corpus", "passes"),
                    lambda row: row.values.get("passes"), fmt="{:g}")
    search_column = Column("search", ("Search",), lambda row: row.values.get("search"))
    progress = TextTableReport(
        columns=[param("run", header=("Run",)), relabel("epoch", "Update"), passes,
                 search_column,
                 "guided_per", "guided_del", "guided_ins",
                 "posterior_entropy", "cluster_perplexity",
                 statistic("silence_share_argmax", ("Sil. share", "argmax [%]"),
                           fmt="{:.1f}", scale=100),
                 statistic("silence_duration_argmax", ("Sil. dur.", "(argmax)"), fmt="{:.2f}"),
                 statistic("speech_duration_argmax", ("Phon. dur.", "(argmax)"), fmt="{:.2f}"),
                 "boundary_rate", "dead_clusters",
                 statistic("pruned_survivors_per_frame", ("Pruned", "surv./frame"),
                           fmt="{:.0f}"),
                 statistic("pruned_fallback_batches", ("Exact", "fallbacks"), fmt="{:g}")],
        sort_by=["run"],
        drop_empty_rows=True,
        title=(
            f"Head-tail duration blocks at S={NUM_STATES} against the linear topology, from "
            f"scratch on the VAD frames with the re-silenced LM (AM = ts = "
            f"{bonus.AM_SCALE:g}, online EM B={silence.BATCHES_PER_EPOCH}, eta "
            f"{silence.OVER_RELAXATION:g}). Exact mode to update {EXACT_UPDATES}, then "
            f"pruned at beam {PRUNED_BEAM:g}; the linear S=2 reference switched at update "
            f"{silence_am.PRUNED_BRANCH_UPDATE}. A row is the job of that update, measured "
            f"with the previous update's model. Guided PER scores the training search's "
            f"argmax at each pass's first update, silence dropped. Targets from the "
            f"alignment: silence 8.9% in runs of 6.9 frames, phonemes 3.99 frames."
        ),
    )
    decodes = LatexTableReport(
        columns=[param("run", header=("Run",)), param("cv", header=("cv", "silence")),
                 "epoch", "per", "del", "ins", "sub"],
        sort_by=["run", "cv"],
        epochs=None,
        drop_empty_rows=True,
        caption=(
            f"Head-tail duration blocks at S={NUM_STATES}, the standard decode (LM 1.0, "
            f"mean-pooled on the alignment's segments) on cv with silence removed by the "
            f"alignment (oracle) and kept (VAD)."
        ),
    )

    def add_rows(label, name, segments, last_update=None, decode_updates=DECODE_UPDATES):
        """``segments``: ``[(first update - 1, chain, search label)]`` in order, later
        ones taking over; updates after ``last_update`` are left out."""
        jobs = {}
        for offset, chain, how in segments:
            for k, job in enumerate(chain.jobs, start=1):
                if last_update is None or offset + k <= last_update:
                    jobs[offset + k] = (job, chain, offset, how)
        stats = clustering_statistics_per_epoch(
            {u: job.out_statistics for u, (job, _, _, _) in jobs.items()}, name=name,
            epoch_offset=0, lexicon=lexicon)
        for u, (job, chain, offset, how) in sorted(jobs.items()):
            first_of_pass = (u - offset - 1) % silence.BATCHES_PER_EPOCH == 0
            guided = (chain.guided_score_row((u - offset - 1) // silence.BATCHES_PER_EPOCH)
                      if first_of_pass else {})
            progress.add_row(params={"run": label}, epoch=u, statistics=stats,
                             values={"passes": u / silence.BATCHES_PER_EPOCH, "search": how,
                                     **guided})
        for u in decode_updates:
            if u not in jobs:
                continue
            for condition in cv_sets:
                res = decode(name, jobs[u][0].out_model, u, condition)
                decodes.add_row(result=res, params={"run": label, "cv": condition}, epoch=u)

    beam = f"pruned {PRUNED_BEAM:g}"
    for label, name, chain, pruned in arms:
        add_rows(label, name, [(0, chain, "exact"), (EXACT_UPDATES, pruned, beam)])
    for label, name, chain, continuation in references:
        segments = [(0, chain, "exact")]
        if continuation is not None:
            start, branch = continuation
            # The exact chain up to the branch point, then the continuation.
            segments = [(0, _Truncated(chain, start), "exact"), (start, branch, beam)]
        add_rows(f"linear: {label}", name, segments, last_update=REFERENCE_UPDATES)
    # The branches from the linear arms: decoded at their last update.
    for label, name, chain, start in branches:
        add_rows(label, name, [(start, chain, beam)],
                 decode_updates=[start + len(chain.jobs)])

    recog_report = create_report(recog_results)
    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
        values=recog_report, required=recog_report, update_frequency=60,
    )
    progress.register(
        f"guided_kmeans/{exp_dir}/convergence_{version}.txt",
        required=progress, update_frequency=60,
    )
    text_decodes = decodes.as_text()
    text_decodes.register(
        f"guided_kmeans/{exp_dir}/report_{version}.txt",
        required=text_decodes, register_dependencies=False, update_frequency=60,
    )
    decodes.register(
        f"guided_kmeans/{exp_dir}/tex/report_{version}.tex",
        required=decodes, update_frequency=60,
    )


class _Truncated:
    """A chain's first ``n`` update jobs, with its guided scores."""

    def __init__(self, chain, n):
        self.jobs = chain.jobs[:n]
        self._chain = chain

    def guided_score_row(self, epoch):
        return self._chain.guided_score_row(epoch)


def py():
    run()

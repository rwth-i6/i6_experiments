"""The training AM scale, revisited from the converged bonus-0.5 arm.

Every free-segmentation run trains at AM 0.35, a choice made in
``vq_gmm_tau_oracle_seg``, where the boundaries are given. Three reasons to reopen
it for the unsegmented model:

* the oracle sweep left 0.5 viable: 11.97% at epoch 40 against 0.35's 10.79% at
  30, slower but not stuck, and ahead of 0.35 at epochs 5 and 10;
* ``vq_gmm_tau_states_sweep`` decodes the converged model best at the largest AM
  scale it tried. At the training bonus, AM 0.25 / 0.3 / 0.35 / 0.4 / 0.5 give 19.0 /
  17.1 / 15.5 / 14.5 / 13.4% (training-topology decode), with substitutions,
  deletions and insertions all falling. 0.5 is the edge of that grid, so the decode
  optimum may lie above it;
* the AM scale does a second job here that it cannot do in the oracle run.

**The second job.** With the boundaries given, the AM scale only sets how sharply a
segment's summed frame scores pick its label against the LM. Searching for the
boundaries, it also prices them: a boundary's acoustic payback is in AM-scaled
nats, while its price - the LM's phoneme cost less the topology's bonus - is not.
Write any (AM a, LM 1, transition scale ts) as ``a / 0.35`` times (0.35, 0.35 / a,
ts * 0.35 / a). AM 0.5 is then the training point with the LM at 0.7 and the
bonus at 0.7 of its nats, both at 1.43x sharper posteriors. The decode sweep only
sees the first part: Viterbi with histogram pruning only is invariant to a common
factor. Training sees both, because the factor sets the temperature of the soft
counts.

**Arms.** The converged bonus-0.5 arm after epoch 200 (11.8% standard decode,
15.5% training topology at AM 0.35), continued at three training AM scales:

* ``0.35``, the control. The run is not quite at rest: ``vq_gmm_tau_silence``'s
  oracle branch, the same continuation except for ``<SIL>``'s loop, went 11.8 ->
  11.1 (standard) and 15.5 -> 14.7 (training topology) in 20 updates. An AM arm is
  read against this, not against epoch 200;
* ``0.5``, the oracle sweep's runner-up and the decode sweep's best;
* ``0.7``, past the decode sweep's edge.

Only the AM scale differs between them. The loop probability, the bonus (0.5 of the
LM's 1.888 nats), the LM scale and everything else are vq_gmm_tau_bonus's. The
decode sweep found bonus 0.5 best at every AM scale from 0.25 to 0.5, so the bonus
is not expected to need moving with the scale.

**Decodes.** Every model is decoded with the training topology at each of
``DECODE_AM_SCALES``. Then training at a scale and decoding at it are apart: an arm
changed the model only if its best decode beats the control's best decode, not if
it merely beats the control at the arm's own scale. The standard decode is kept at
its family-wide scale 1.0, as a link to the ladder; the one-state free-segmentation
decode is left out, since the training topology supersedes it (15.5 against 21.0
on the same model).

**Reading the statistics across arms.** Posterior entropy depends on the scale
directly, so compare it within an arm, not across. The emission balance is measured
at each arm's own scale. Segment gap and payback are linear in it, so at update 0
the 0.5 arm's are 1.43x the control's and the 0.7 arm's 2x; read their change from
there. The argmax duration compares directly and is the first thing to watch: the
cheaper boundary could shorten segments below the reference's 3.99 frames.

Online EM with over-relaxation, as for every new weights-only run: 4 undamped
updates per pass, eta = 1.5. Cost: an S=2 pass is ~32 GPU-h, so 5 passes per arm are
~160 GPU-h, ~500 for the three. On gpu_11gb + gpu_24gb, 8 chunks per step (nice'd
on gpu_11gb only until 2026-11-04, see ``RQMT``). Chains do not hash their length:
raising ``BRANCH_PASSES`` resumes.

**After 20 updates (2026-11-02).** The best training-topology decode of the 0.5 arm
was 11.2% (at decode AM 0.7), the control's 11.4% (at 1.0). In the standard decode
they were at 10.5% and 10.9%. The control was still falling ~0.2 points every 5
updates, so whether the end point moved is open. The control and the 0.5 arm
therefore run on to 10 passes. The 0.7 arm stops at 5: it was at its best at update 5
(11.4%) and worse at every decode after (11.8% at 20). 12-15% of its weights sat at
the floor, against 5-7% for the 0.5 arm and 1-2% for the control. The control's best
decode was at the top of the grid (1.0), so the grid gains 1.4.

**The plateau branch (2026-11-02).** This is the first test of an AM schedule (doc
§6.14): the same continuation from the bonus-0.5 arm's epoch 100 (61.3%), at AM 0.5
and 0.7. Its AM 0.35 control is ``vq_gmm_tau_overrelax``'s eta = 1.5 arm, which has the
same branch point, quarters and steps. It finished at 40 updates (39.3%), so here it
costs only its decodes at the new scales.

* *Reading:* update by update. An arm crosses the plateau faster if it reaches the
  control's PER at an earlier update.
* *Bonus:* ``vq_gmm_tau_am_calibration`` measured the epoch-100 model's duration at
  bonus 0.5 as 4.13 / 4.15 / 4.17 frames at AM 0.35 / 0.5 / 0.7, so the bonus stays.
* *Length:* 5 passes per arm to begin with. The control fell from 61.3% to 56.2% in
  its first 20 updates. Extend whichever arm is faster.
* *Watch:* the first update's step size. The converged 0.7 arm put 37% of its weights
  at the floor in its first update.

Cost of both additions: ~320 GPU-h for the extensions and ~320 GPU-h for the plateau
arms, on the same queue.
"""

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    COLLEAGUE_CENTROIDS_K512,
)
from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
    DuplicateCovsJob,
    EMAConfig,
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
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import (
    decode_and_score,
    DecodeConfig,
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
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_online as online
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_overrelax as overrelax

exp_dir = "vq_gmm_tau_am"
version = 1

#: The converged run the arms start from, in vq_gmm_tau_bonus's terms. All of its
#: 200 epochs are finished, so nothing built here is another manager's.
REFERENCE_FRACTION = 0.5
REFERENCE_CODEBOOK = "segments"
REFERENCE_EPOCHS = 200

#: ``{training AM scale: passes}`` from the converged model, BATCHES_PER_EPOCH updates
#: per pass; bonus.AM_SCALE is the control. All three ran 5 passes first
#: (vq_gmm_tau_silence's branches had flattened by update 15-20). The control and 0.5
#: then run on to 10; 0.7 stops (module docstring).
BRANCH_PASSES = {bonus.AM_SCALE: 10, 0.5: 10, 0.7: 5}
TRAIN_AM_SCALES = list(BRANCH_PASSES)
#: Every decoded model gets the training-topology decode at each of these. 0.35 to 0.5
#: repeat points of vq_gmm_tau_states_sweep's grid; 0.7 and 1.0 extend it past the
#: edge it was still improving at, and 1.4 past the control's best at update 20.
DECODE_AM_SCALES = [0.35, 0.5, 0.7, 1.0, 1.4]

#: Online EM and over-relaxation, the defaults for new weights-only runs.
BATCHES_PER_EPOCH = 4
EMA = EMAConfig(alpha=0.0)
OVER_RELAXATION = 1.5
DECODE_EVERY = 5

#: The plateau branch: the bonus-0.5 arm's model after this epoch, the branch point
#: of vq_gmm_tau_online and vq_gmm_tau_overrelax. ``{training AM scale: passes}``;
#: the AM 0.35 arm is vq_gmm_tau_overrelax's, finished, and not listed.
PLATEAU_EPOCH = online.BRANCH_EPOCH
PLATEAU_PASSES = {0.5: 5, 0.7: 5}

# The plateau control is only a control if it differs from the AM arms in the scale
# alone.
assert OVER_RELAXATION in overrelax.ETAS
assert (online.BATCHES_PER_EPOCH, online.EMA.alpha) == (BATCHES_PER_EPOCH, EMA.alpha)
assert bonus.AM_SCALE not in PLATEAU_PASSES

#: Unhashed scheduling, as vq_gmm_tau_silence's branches. Until 2026-11-04 this was
#: gpu_11gb at ``--nice=1600``. Once no un-niced run of this user was left, that put
#: every task at priority 1, below the backfill depth, and nothing started for 8 h
#: although gpu_11gb had free cards. gpu_24gb (A10, cap 6) takes the overflow.
RQMT = dict(bonus.EPOCH_RQMT, sbatch_args=["-p", "gpu_11gb,gpu_24gb"])
BRANCH_CHUNKS = 8


def run():
    lexicon = create_lexicon(use_eow_phonemes=False, add_unknown_phoneme=False)
    fb_lexicon = create_fb_lexicon(use_eow_phonemes=False)
    ls100 = frame_level_ls100()
    cv = silence_free_cv_features()
    centroids = COLLEAGUE_CENTROIDS_K512
    train_config = bonus._recog_config(bonus.LM_SCALE, 0.0, 1.0, use_fb=True)
    decode_config_rasr = bonus._recog_config(1.0, 0.0, None, use_fb=False)

    lam = bonus.bonus_lambda(REFERENCE_FRACTION)
    p = bonus.loop_for_lambda(lam, bonus.TRANSITION_SCALE)

    def flavor(centroids, covs, mixtures, am_scale, over_relaxation=1.0):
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
            over_relaxation=over_relaxation,
            backoff_fb=BackoffFBSearch(
                backoff_fb_root=tools.BACKOFF_FB,
                arpa_path=phonetic_lm_dict[bonus.LM_ORDER],
                lexicon=fb_lexicon,
                lm_scale=bonus.LM_SCALE,
                emission_scale=1.0,
                loop_probability=p,
                silence_loop_probability=None,
                transition_scale=bonus.TRANSITION_SCALE,
                num_states=bonus.NUM_STATES,
                apply_sentence_end=True,
                batch_size=bonus.BATCH_SIZE,
                max_frames=bonus.MAX_FRAMES,
                checkpoint_interval=-1,
                storage_dtype="float32",
            ),
        )

    common = dict(
        features_hdf=ls100.out_features,
        recognition_config=train_config,
        lexicon=lexicon,
        num_clusters=bonus.NUM_LABELS,
        use_forward_backward=True,
        rasr_path=tools.RASR_PATH_FORWARD_BACKWARD,
        num_workers=bonus.NUM_WORKERS,
        parent_threads=bonus.PARENT_THREADS,
    )

    # --- the branch point: vq_gmm_tau_bonus's run, argument for argument ----------
    global_cov = GlobalCovarianceJob(ls100.out_features).out_cov
    base_covs = DuplicateCovsJob(global_cov, bonus.NUM_CODEWORDS).out_covs
    covs = ScaleCovsJob(base_covs, bonus.TAU).out_covs
    init_table = NormalTableJob(
        bonus.NUM_LABELS, bonus.NUM_CODEWORDS, sigma=bonus.INIT_SIGMA, seed=bonus.SEED
    ).out_table
    reference_name = (
        f"weights_tau-{bonus.TAU}_s-{bonus.NUM_STATES}_bonus-{REFERENCE_FRACTION}"
        f"_loop-{round(p, 4)}_ts-{bonus.TRANSITION_SCALE}_lm-{bonus.LM_SCALE}"
        f"_am-{bonus.AM_SCALE}_init-uniform_cb-{REFERENCE_CODEBOOK}")
    reference_epochs_total, reference_chunks = bonus.LONG_ARMS[
        (REFERENCE_FRACTION, REFERENCE_CODEBOOK)]
    assert REFERENCE_EPOCHS <= reference_epochs_total
    reference = chunked_clustering(
        num_epochs=REFERENCE_EPOCHS,
        flavor=flavor(centroids, covs, init_table, bonus.AM_SCALE),
        distance_scale=bonus.AM_SCALE,
        num_chunks=reference_chunks,
        rqmt=bonus.EPOCH_RQMT,
        alias_prefix=f"guided_kmeans/{bonus.exp_dir}/{reference_name}",
        **common,
    )
    def start(epoch):
        return {name: reference.out_artifacts[name][epoch]
                for name in ("centroids", "covs", "mixtures")}

    # --- decodes: the standard one, and the training topology at every decode scale
    cv_dataset = DatasetConfig(
        audio_hdf_path=cv.out_features,
        sampling_method=SegmentFile(cv.out_segments),
        precomputed=True,
    )
    cv_frames_dataset = bonus.free_seg_dataset()

    def decode(name, model_dir, label):
        """The standard decode and the decode-scale grid, ``(result, {am: result})``.
        On the reference model these are vq_gmm_tau_bonus's / vq_gmm_tau_silence's
        jobs where they overlap."""
        dc = DecodeConfig(
            centroids=centroids,
            model_dir=model_dir,
            recog_rasr_config=decode_config_rasr,
            distance_scale=bonus.BASE_DECODE_SCALE,
            write_frame_labels=True,
            num_workers=bonus.DECODE_WORKERS,
        )
        decode_name = f"{name}_{label}_ds-{bonus.BASE_DECODE_SCALE}"
        res = decode_and_score(
            decode_name, "cv", dc, cv_dataset,
            rasr_path=tools.RASR_PATH, device="cpu",
            corpus_key="train-other-960",
        )
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{decode_name}_per", res.per)
        grid = {}
        for am in DECODE_AM_SCALES:
            grid[am] = bonus.states_decode(f"{name}_{label}", centroids, model_dir,
                                           cv_frames_dataset, bonus.NUM_STATES, p,
                                           am_scale=am)
            tk.register_output(f"guided_kmeans/{exp_dir}/per/{grid[am].descriptor}_per",
                               grid[am].per)
        return res, grid

    def grid_values(grid, train_am):
        """The grid's PER at every decode scale, and the full columns at the arm's."""
        values = {f"states_per_am-{am:g}": res.per for am, res in grid.items()}
        values.update(bonus.states_columns(grid[train_am]))
        return values

    # Emission balance at each arm's own AM scale: what its search trades against.
    balance_frames = BalanceFramesJob(
        features_hdf=ls100.out_features,
        frame_labels=ls100.out_labels,
        centroids=centroids,
        covs=covs,
    ).out_frames
    lm_cost = PhonemeLMCostJob(
        arpa_path=phonetic_lm_dict[bonus.LM_ORDER],
        lexicon=fb_lexicon,
        backoff_fb_root=tools.BACKOFF_FB,
    ).out_cost
    penalty = transition_boundary_penalty(bonus.NUM_STATES, p, bonus.TRANSITION_SCALE)

    def balance(mixtures, am_scale):
        job = EmissionBalanceJob(
            frames=balance_frames,
            mixtures=mixtures,
            am_scale=am_scale,
            lm_cost=lm_cost,
            lm_scale=bonus.LM_SCALE,
            transition_penalty=penalty,
        )
        return {
            "segment_gap": job.out_segment_gap,
            "boundary_payback": job.out_payback,
            "boundary_price": job.out_price,
            "payable_boundaries": job.out_payable,
        }

    # --- reports ----------------------------------------------------------------
    branch_column = param("branch", header=("From", "epoch"))
    train_am_column = param("train_am", header=("Train", "AM"), fmt="{:g}")
    update = relabel("epoch", "Update")
    passes = Column("passes", ("Passes", "since branch"),
                    lambda row: row.values.get("passes"), fmt="{:g}")
    grid_columns = [
        Column(f"states_per_am-{am:g}", ("Train-topo. PER [\\%]", f"decode AM {am:g}"),
               lambda row, key=f"states_per_am-{am:g}": row.values.get(key),
               fmt="{:.1f}", block="grid")
        for am in DECODE_AM_SCALES
    ]
    at_train_am = [
        relabel(f"states_{kind}", ("At train AM", header))
        for kind, header in (("del", "Del [\\%]"), ("ins", "Ins [\\%]"),
                             ("sub", "Sub [\\%]"), ("hyp_ref", "hyp/ref"))
    ]
    step_columns = [
        statistic("mixture_kl_em_step", ("EM step", "KL [nats]"), fmt="{:.2e}"),
        statistic("mixture_kl_applied_step", ("Applied", "KL [nats]"), fmt="{:.2e}"),
        statistic("mixture_clipped_fraction", ("At floor", "[%]"), fmt="{:.1f}", scale=100),
    ]
    report = LatexTableReport(
        columns=[branch_column, train_am_column, update, passes, "per", "del", "ins", "sub"]
                + grid_columns + at_train_am
                + ["posterior_entropy", "segment_duration_argmax", "boundary_rate",
                   "segment_gap", "boundary_payback", "payable_boundaries"],
        sort_by=["branch", "train_am"],
        epochs=None,
        drop_empty_rows=True,
        caption=(
            f"Training AM scale, continued from vq\\_gmm\\_tau\\_bonus's bonus-"
            f"{REFERENCE_FRACTION} arm after epoch {REFERENCE_EPOCHS} (converged) or "
            f"{PLATEAU_EPOCH} (plateau; its AM {bonus.AM_SCALE} arm is "
            f"vq\\_gmm\\_tau\\_overrelax's eta={OVER_RELAXATION:g} arm) (S="
            f"{bonus.NUM_STATES}, segment codebook, LM scale {bonus.LM_SCALE}, loop "
            f"{p:.4f} at ts={bonus.TRANSITION_SCALE:g}); update 0 is the model branched "
            f"from, trained at AM {bonus.AM_SCALE}. Online EM, {BATCHES_PER_EPOCH} undamped updates per "
            f"pass, over-relaxation {OVER_RELAXATION:g}. Decoded on mean-pooled cv at "
            f"scale {bonus.BASE_DECODE_SCALE:g}; the training-topology columns decode a "
            f"fixed {int(100 * bonus.FREE_SEG_FRACTION)}\\% of the cv frames with no "
            f"boundaries given, S={bonus.NUM_STATES}, the training loop, silence "
            f"forbidden, at each decode AM scale. Del/Ins/Sub are at the arm's training "
            f"AM. Entropy and the balance columns are at the training AM and compare "
            f"within an arm only."
        ),
    )
    progress_report = TextTableReport(
        columns=[branch_column, train_am_column, update, passes, "posterior_entropy",
                 "cluster_perplexity", "segment_duration_argmax", "boundary_rate",
                 "dead_clusters"]
                + step_columns,
        sort_by=["branch", "train_am"],
        drop_empty_rows=True,
        title=(
            f"Per-update convergence after a change of training AM scale, from the "
            f"bonus-{REFERENCE_FRACTION} arm's epoch {REFERENCE_EPOCHS} or {PLATEAU_EPOCH} "
            f"(trained at {bonus.AM_SCALE}). A row is the job of that update, measured "
            f"with the previous update's model on that step's quarter. Posterior entropy "
            f"scales with the AM scale, so compare it within an arm. Reference durations: "
            f"3.99 frames, boundary rate 0.251; the arm converged at 3.98-4.04. The "
            f"epoch-{PLATEAU_EPOCH} AM {bonus.AM_SCALE} rows are vq_gmm_tau_overrelax's "
            f"eta={OVER_RELAXATION:g} arm."
        ),
    )
    recog_results = []

    def add_update_zero(branch_epoch, train_ams, statistics):
        """The model branched from, as the first row of every arm from it."""
        res, grid = decode(reference_name, reference.out_models[branch_epoch],
                           f"ep-{branch_epoch}")
        recog_results.append(res)
        for train_am in train_ams:
            values = grid_values(grid, train_am)
            values.update(balance(reference.out_artifacts["mixtures"][branch_epoch], train_am))
            values["passes"] = 0
            report.add_row(result=res, params={"branch": branch_epoch, "train_am": train_am},
                           epoch=0, statistics=statistics, values=values)

    def add_arm(branch_epoch, train_am, name, result, decode_updates, label_offset=0):
        """One continuation's rows, by update since the branch. ``label_offset`` numbers
        the decodes from the start of the bonus run instead (vq_gmm_tau_overrelax's
        labels, kept so that its arm's decodes are its own)."""
        # Step k recognizes with the model of update k - 1 and produces update k.
        jobs = {k: job for k, job in enumerate(result.jobs, start=1)}
        params = {"branch": branch_epoch, "train_am": train_am}
        statistics = {k: job.out_statistics for k, job in jobs.items()}
        stats = clustering_statistics_per_epoch(
            statistics, name=name, epoch_offset=1, lexicon=lexicon)
        progress = clustering_statistics_per_epoch(
            statistics, name=name, epoch_offset=0, lexicon=lexicon)
        for k in jobs:
            progress_report.add_row(params=dict(params), epoch=k, statistics=progress,
                                    values={"passes": k / BATCHES_PER_EPOCH})
        for k in decode_updates:
            job = jobs[k]
            res, grid = decode(name, job.out_model, f"upd-{label_offset + k}")
            values = grid_values(grid, train_am)
            values.update(balance(job.artifact("mixtures"), train_am))
            values["passes"] = k / BATCHES_PER_EPOCH
            recog_results.append(res)
            report.add_row(result=res, params=dict(params), epoch=k, statistics=stats,
                           values=values)
        tk.register_output(f"guided_kmeans/{exp_dir}/statistics/{name}.json",
                           result.out_statistics)

    def continuation(branch_epoch, train_am, passes):
        name = (f"{reference_name}_branch-{branch_epoch}_am-{train_am:g}"
                f"_online-b{BATCHES_PER_EPOCH}_ema-{EMA.alpha:g}_relax-{OVER_RELAXATION:g}")
        result = chunked_clustering(
            num_epochs=passes,
            flavor=flavor(**start(branch_epoch), am_scale=train_am,
                          over_relaxation=OVER_RELAXATION),
            distance_scale=train_am,
            segments=ls100.out_segments,
            batches_per_epoch=BATCHES_PER_EPOCH,
            ema=EMA,
            num_chunks=BRANCH_CHUNKS,
            rqmt=RQMT,
            alias_prefix=f"guided_kmeans/{exp_dir}/{name}",
            **common,
        )
        return name, result

    def decode_updates(passes):
        return range(DECODE_EVERY, BATCHES_PER_EPOCH * passes + 1, DECODE_EVERY)

    # --- from the converged model -----------------------------------------------------
    # Update 0's statistics are the reference's last pass (model 199, at AM 0.35).
    add_update_zero(REFERENCE_EPOCHS, TRAIN_AM_SCALES, clustering_statistics_per_epoch(
        reference.out_epoch_statistics, name=reference_name, epoch_offset=REFERENCE_EPOCHS,
        lexicon=lexicon))
    for train_am, passes in BRANCH_PASSES.items():
        name, result = continuation(REFERENCE_EPOCHS, train_am, passes)
        add_arm(REFERENCE_EPOCHS, train_am, name, result, decode_updates(passes))

    # --- from the plateau ---------------------------------------------------------------
    # Update 0's statistics are pass PLATEAU_EPOCH + 1, the one run with model 100.
    add_update_zero(PLATEAU_EPOCH, [bonus.AM_SCALE, *PLATEAU_PASSES],
                    clustering_statistics_per_epoch(
                        reference.out_epoch_statistics, name=reference_name,
                        epoch_offset=PLATEAU_EPOCH + 1, lexicon=lexicon))
    # The control: vq_gmm_tau_overrelax's eta=1.5 arm, argument for argument, so that
    # it resolves to that config's finished jobs. Decoded as far as the AM arms run.
    control_name = (
        f"{reference_name}_branch-{online.BRANCH_EPOCH}_online-b{online.BATCHES_PER_EPOCH}"
        f"_ema-{online.EMA.alpha:g}_relax-{OVER_RELAXATION:g}")
    control = chunked_clustering(
        num_epochs=overrelax.BRANCH_EPOCHS,
        flavor=flavor(**start(PLATEAU_EPOCH), am_scale=bonus.AM_SCALE,
                      over_relaxation=OVER_RELAXATION),
        distance_scale=bonus.AM_SCALE,
        segments=ls100.out_segments,
        batches_per_epoch=online.BATCHES_PER_EPOCH,
        ema=online.EMA,
        num_chunks=online.NUM_CHUNKS,
        rqmt=online.EPOCH_RQMT,
        alias_prefix=f"guided_kmeans/{overrelax.exp_dir}/{control_name}",
        **common,
    )
    longest = max(PLATEAU_PASSES.values())
    assert longest <= overrelax.BRANCH_EPOCHS, "the control has not run that far"
    add_arm(PLATEAU_EPOCH, bonus.AM_SCALE, control_name, control, decode_updates(longest),
            label_offset=PLATEAU_EPOCH)
    for train_am, passes in PLATEAU_PASSES.items():
        name, result = continuation(PLATEAU_EPOCH, train_am, passes)
        add_arm(PLATEAU_EPOCH, train_am, name, result, decode_updates(passes),
                label_offset=PLATEAU_EPOCH)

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


def py():
    run()

"""Trained loop probabilities with the full GMM on 960 h, from scratch: stage 3.

Set up 2026-12-14; stages 1 and 2 (and the reasoning) are ``vq_gmm_960h_trained_loops``.
This is the candidate recipe for the paper: the 960h GMM from scratch
(``vq_gmm_960h_gmm_scratch``) with both loops estimated by maximum likelihood instead
of set by hand.

**The start loops are the only prior, and they are chosen without supervision.** At the
uniform start the likelihood is flat in the loops: the posterior is the topology's own,
so normalized EM leaves any loop where it is (measured on ls-100:
``vq_gmm_tau_count_calibration`` at epoch 0, and the update-1 EM loops of
``vq_gmm_tau_trained_loops_scratch``, which equal their starts to 3 digits). The loops
move once the classes form. Arms (normalized, ts 1, speech and silence trained apart):

| arm | speech p_eff | silence q_eff | |
|---|---|---|---|
| ``d0-4`` | 0.5 | 0.5 | one rough guess for every token: 4 frames (80 ms) at S=2 |
| ``recipe`` | 0.3841 | 0.5777 | the recipe's hand-set loops (normalized), *supervised*: the positive control |

The recipe's fixed-loop run itself is the reference for both.

**Schedule.** Training the loops needs exact mode (pruning refuses ``train_topology``),
and the recipe is exact only for its first pass (40 updates), pruned from there. So:

1. Exact for ``l960.EXACT_PASSES`` passes with both loops trained at every update.
2. Pruned from update ``l960.PRUNED_BRANCH_UPDATE`` for ``l960.PRUNED_PASSES`` passes,
   with the loops *frozen* at the value phase 1 ended with. That is the ML estimate from
   the last exact update. The recipe's takeoff came at updates 50-80, i.e. in phase 2.

Phase 2 needs those values at graph time, so it is built only once ``FROZEN_LOOPS``
holds them. They are the ``EM p`` / ``EM q`` columns of this config's convergence
report at update ``PRUNED_BRANCH_UPDATE``, also in
``output/.../topology/<chain>/update_040``. Until then the config builds phase 1 only.
(Training through phase 2 would need transition counts in the op's pruned kernels, or
an exact phase 2 at ~8.3 GPU-h per update: ~1,000 GPU-h per arm.)

**Reading.** Per update: both EM loops, posterior frames per phoneme, argmax speech and
silence durations, silence share, entropy, LL (normalized, comparable between the two
arms, not to the recipe's ts 0.35 rows). Decodes:

- phase 1, every ``DECODE_EVERY`` updates: cv standard, plus the training topology at the
  recipe's RASR loops, the 960h config's, for comparability with its rows. This is a
  diagnostic only: the trained loops are not known at graph time;
- phase 2: the training topology at each arm's frozen loops, normalized and decoded
  exactly (``simulated_silence_scores`` at training ts 1), and dev/test at the last
  update. This is the honest number, with no hand-set loop anywhere.

Remaining supervision in the recipe, outside the loops: the re-silenced LM's ``<SIL>``
rates (begin 0.952, end 0.646, between words 0.158) come from the GMM alignment
(``vq_gmm_tau_silence_lm``).

Cost: phase 1 is 40 exact updates with counts, ~8.3 GPU-h each, ~330 GPU-h per arm.
Phase 2 is 120 pruned updates at ~1.2, ~145 per arm. Two arms ~950 GPU-h, decodes on CPU.

*Phase 1 result (2026-12-16): trained loops at AM 0.35 collapse from either start.*
- Both arms ended at the same loops, speech 0.74 and silence 0.78: 7.9 frames per phoneme,
  PER ~80 at update 40. The start does not matter once the loops are trained there.
- Phase 2 (loops frozen at those values) is therefore not built.
- ``vq_gmm_960h_trained_loops`` stage 2 shows the same drift from the converged model.

**Step 3: the warmup at fixed loops (added 2026-12-16).** The working hypothesis is that
the loops can only be trained at AM 1.0, so AM 0.35 is a warmup (annealing) with the
loops held. Which held value is safe without supervision? ``WARMUP_ARMS`` runs the recipe
from scratch with the loops fixed at the uninformative 0.5 / 0.5 (normalized: 4 frames
per token at S=2), on the recipe's schedule (exact to update 40, pruned to 160). Decodes
are at those loops, dev/test at 160.

The reference is the recipe at its hand-set loops, which took off at updates 50-80. It is
tempered, so its silence carries the +0.025 nats/frame bias the normalized runs drop.

- *For 0.5:* at the start the posterior is the topology's own, and 4 frames matches the
  text/audio rate (3.94-4.33).
- *Against:* once the classes form, the LM's net per-phoneme cost grows to ~1 nat. On
  ls-100 weights-only, 0.5 then gave ~25% too-long posterior phonemes and the plateau.
- If this run takes off, the AM 1.0 continuation of its converged model is the
  supervision-free recipe.

Cost ~435 GPU-h (40 exact updates at 7.2, 120 pruned at 1.2).

**Count-matched warmup (added 2026-12-18).** ``COUNT_ARMS``: as ``ARMS`` (AM 0.35, ts 1, start
0.5 / 0.5), but the speech loop is not ML. Every update sets it so that the posterior's expected
number of speech phonemes matches the unpaired text rate (0.2303 per frame): one step
``beta' = beta + (K* - K_hat) / V`` on ``beta = S log((1 - p) / p)``. That is posterior
regularization with the single constraint ``E_q[K_speech] = K*``. The silence loop stays EM.
At AM 0.35 the LM's per-phoneme cost is over-weighted 2.9x and grows to ~1 nat as the
classes form; ML then lengthens the loop (the collapse above), a fixed 0.5 under-segments
(``WARMUP_ARMS``, flat at ~82% to update 30), and the count-matched loop follows the price.
Reading: the ``Count ratio`` column should sit at ~1.0 throughout. In the ls-100 runs every one
that took off had ratios of 0.94-1.03. Next, after its takeoff: switch to AM 1.0 with ML loops
(phase 3, not built yet). ~330 GPU-h for phase 1.
"""

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.config import vq_gmm_960h_gmm_scratch as l960
from i6_experiments.example_setups.guided_kmeans.config import vq_gmm_960h_trained_loops as stages
from i6_experiments.example_setups.guided_kmeans.config.vq_gmm_960h_trained_loops import (
    RECIPE_SILENCE,
    RECIPE_SPEECH,
    TS_NORMALIZED,
    devtest_columns,
    loop_columns,
    silence_columns,
)
from i6_experiments.example_setups.guided_kmeans.config import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    TextTableReport,
    clustering_statistics_per_epoch,
    param,
    relabel,
    statistic,
)
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report

exp_dir = "vq_gmm_960h_trained_loops_scratch"
version = 1

#: ``(label, speech p_eff, silence q_eff)`` at the start; see the module docstring.
ARMS = [
    ("d0-4", 0.5, 0.5),
    ("recipe", RECIPE_SPEECH, RECIPE_SILENCE),
]
TYING = "speech_silence"
MIN_FRAMES = 1_000.0
DECODE_EVERY = 10
#: ``{arm label: (speech p_eff, silence q_eff)}`` after phase 1 (update
#: ``l960.PRUNED_BRANCH_UPDATE``), copied from the convergence report. Empty: phase 1 only.
FROZEN_LOOPS = {}
#: Step 3 of 2026-12-16: the recipe from scratch at AM 0.35 with the loops *fixed* at an
#: uninformative guess, ``(label, speech p_eff, silence q_eff)``, on the recipe's own
#: schedule (exact to ``l960.PRUNED_BRANCH_UPDATE``, pruned to 160).
WARMUP_ARMS = [("0.5-0.5", 0.5, 0.5)]
#: The count-matched warmup (2026-12-18): ``(label, start speech p_eff, start silence q_eff,
#: speech phonemes per frame)``. AM 0.35; the speech loop is set every update so that the
#: posterior's expected speech-phoneme count matches the text rate
#: (``TopologyAccumulator.count_match``), the silence loop by EM. Same schedule and freezing
#: as ``ARMS``: exact with the loops updated to update 40, then pruned with ``FROZEN_LOOPS``.
#: 0.2303 = ls-100h VAD frames over clean-360 transcripts (+0.3% against ls-100's own text).
COUNT_ARMS = [("cm-0.2303", 0.5, 0.5, 0.2303)]


def run():
    st = stages.build_setup()
    recog_results = []
    update_column = relabel("epoch", "Update")
    arm_columns = [param("arm", header=("Start",)), param("phase", header=("Phase",))]
    report = TextTableReport(
        columns=arm_columns + [update_column, "per", "del", "ins", "sub"] + bonus.STATES_COLUMNS
                + devtest_columns() + ["log_likelihood", "posterior_entropy"]
                + silence_columns() + loop_columns(),
        sort_by=["arm", "phase"],
        drop_empty_rows=True,
        title=(
            "The 960h GMM from scratch with both loops trained by normalized EM (ts 1, speech "
            "and silence apart): exact with training to update "
            f"{l960.PRUNED_BRANCH_UPDATE}, then pruned (beam {l960.PRUNED_BEAM:g}) with the loops "
            "frozen at their last estimate. Phase-1 training-topology decodes use the recipe's "
            "RASR loops (diagnostic); phase 2 decodes at the frozen loops, dev/test at the last "
            "update. The 960h config's rows are the fixed-loop reference."
        ),
    )
    progress = TextTableReport(
        columns=arm_columns + [update_column, "log_likelihood", "posterior_entropy",
                               "boundary_rate", "dead_clusters"] + silence_columns() + loop_columns()
                + [statistic("topology_count_ratio", ("Count", "ratio"), fmt="{:.3f}")],
        sort_by=["arm", "phase"],
        drop_empty_rows=True,
        title=(
            "Per-update convergence (a row: the job of that update, measured with the previous "
            "model and loops on its three shards). EM p / q: the loops the next update uses "
            "(phase 1). LL is normalized and compares between the arms only."
        ),
    )

    def add_rows(arm, phase, name, jobs, decode_loops, devtest=True):
        """``decode_loops``: None for the recipe's RASR loops, else normalized (p, q);
        dev/test at the last update when given and ``devtest``."""
        params = {"arm": arm, "phase": phase}
        statistics = {k: job.out_statistics for k, job in jobs.items()}
        stats = clustering_statistics_per_epoch(statistics, name=name, epoch_offset=1, lexicon=st.lexicon)
        progress_stats = clustering_statistics_per_epoch(statistics, name=name, epoch_offset=0,
                                                         lexicon=st.lexicon)
        for k in jobs:
            progress.add_row(params=dict(params), epoch=k, statistics=progress_stats)
        loops = {} if decode_loops is None else dict(
            speech=decode_loops[0], silence_loop=decode_loops[1], train_ts=TS_NORMALIZED)
        first, last = min(jobs), max(jobs)
        for k in range(first - 1 + DECODE_EVERY - (first - 1) % DECODE_EVERY, last + 1, DECODE_EVERY):
            model_name = f"{name}_upd-{k}"
            res, values = st.cv_decodes(model_name, jobs[k].out_model, **loops)
            recog_results.append(res)
            if devtest and decode_loops is not None and k == last:
                devtest, results = st.devtest_decodes(model_name, jobs[k].out_model, **loops)
                values.update(devtest)
                recog_results.extend(results)
            report.add_row(result=res, params=dict(params), epoch=k, statistics=stats, values=values)

    def trained_arm(arm, speech, silence_loop, count_target=None):
        """Phase 1 (exact, loops updated every step: EM, or count matching for speech) and,
        once ``FROZEN_LOOPS`` has the arm, phase 2 (pruned, loops frozen)."""
        update = "em" if count_target is None else f"cm-{count_target:g}"
        name = (f"ls960_gmm-scratch_means-rand{bonus.NUM_CODEWORDS}-seed{l960.SEED}"
                f"_cov-tied-full-init-global_s-{stages.S}_start-{arm}_p-{round(speech, 4)}"
                f"_q-{round(silence_loop, 4)}_ts-1_{update}-{TYING}_floor-{int(MIN_FRAMES)}"
                f"_online-shards{l960.SHARDS_PER_BATCH}x{l960.BATCHES_PER_PASS}"
                f"_ema-{l960.EMA.alpha:g}_lm-vadsil")
        extra = {} if count_target is None else {"topology_count_target": count_target}
        exact = st.chain(
            exp_dir, name,
            st.flavor(st.init_means, st.init_covs, st.uniform,
                      st.search(speech, silence_loop, ts=TS_NORMALIZED, train_topology=TYING,
                                min_frames=MIN_FRAMES, **extra)),
            l960.EXACT_PASSES)
        jobs = {k: job for k, job in enumerate(exact.jobs, start=1)}
        for k, job in jobs.items():
            tk.register_output(f"guided_kmeans/{exp_dir}/topology/{name}/update_{k:03d}",
                               job.out_topology)
        add_rows(arm, "1: exact, loops " + ("trained" if count_target is None
                                            else "count-matched (speech)"), name, jobs, None)

        if arm not in FROZEN_LOOPS:
            return
        p, q = FROZEN_LOOPS[arm]
        pruned_name = (f"{name}_branch-upd{l960.PRUNED_BRANCH_UPDATE}_frozen-p-{round(p, 4)}"
                       f"-q-{round(q, 4)}_pruned-beam-{l960.PRUNED_BEAM:g}")
        pruned = st.chain(
            exp_dir, pruned_name,
            st.flavor_from(jobs[l960.PRUNED_BRANCH_UPDATE],
                           st.search(p, q, ts=TS_NORMALIZED, prune_beam=l960.PRUNED_BEAM)),
            l960.PRUNED_PASSES)
        pruned_jobs = {l960.PRUNED_BRANCH_UPDATE + k: job for k, job in enumerate(pruned.jobs, start=1)}
        add_rows(arm, "2: pruned, loops frozen", pruned_name, pruned_jobs, (p, q))

    for arm, speech, silence_loop in ARMS:
        trained_arm(arm, speech, silence_loop)
    for arm, speech, silence_loop, rate in COUNT_ARMS:
        trained_arm(arm, speech, silence_loop, count_target=rate)

    # --- step 3: the AM 0.35 warmup with fixed, uninformative loops ---------------------------
    for arm, speech, silence_loop in WARMUP_ARMS:
        label = f"warmup {arm} (fixed)"
        name = (f"ls960_gmm-scratch_means-rand{bonus.NUM_CODEWORDS}-seed{l960.SEED}"
                f"_cov-tied-full-init-global_s-{stages.S}_warmup-fixed_p-{round(speech, 4)}"
                f"_q-{round(silence_loop, 4)}_ts-1"
                f"_online-shards{l960.SHARDS_PER_BATCH}x{l960.BATCHES_PER_PASS}"
                f"_ema-{l960.EMA.alpha:g}_lm-vadsil")
        exact = st.chain(
            exp_dir, name,
            st.flavor(st.init_means, st.init_covs, st.uniform,
                      st.search(speech, silence_loop, ts=TS_NORMALIZED)),
            l960.EXACT_PASSES)
        jobs = {k: job for k, job in enumerate(exact.jobs, start=1)}
        add_rows(label, "1: exact", name, jobs, (speech, silence_loop), devtest=False)
        pruned_name = f"{name}_branch-upd{l960.PRUNED_BRANCH_UPDATE}_pruned-beam-{l960.PRUNED_BEAM:g}"
        pruned = st.chain(
            exp_dir, pruned_name,
            st.flavor_from(jobs[l960.PRUNED_BRANCH_UPDATE],
                           st.search(speech, silence_loop, ts=TS_NORMALIZED,
                                     prune_beam=l960.PRUNED_BEAM)),
            l960.PRUNED_PASSES)
        pruned_jobs = {l960.PRUNED_BRANCH_UPDATE + k: job for k, job in enumerate(pruned.jobs, start=1)}
        add_rows(label, "2: pruned", pruned_name, pruned_jobs, (speech, silence_loop))

    recog_report = create_report(recog_results)
    tk.register_report(f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
                       values=recog_report, required=recog_report, update_frequency=60)
    report.register(f"guided_kmeans/{exp_dir}/report_{version}.txt", required=report,
                    update_frequency=60)
    progress.register(f"guided_kmeans/{exp_dir}/convergence_{version}.txt", required=progress,
                      update_frequency=60)


def py():
    run()

"""Is S=3's weaker free-segmentation decode a decoding artifact? A decode sweep.

``docs/free_segmentation/findings_and_directions.md`` §6.13. ``vq_gmm_tau_s3``'s
bonus-2.5 arm converged at 11.3% PER with the boundaries given (update 200), better
than the S=2 bonus-0.5 model's 11.8% (``vq_gmm_tau_bonus``, epoch 200). Decoded
with the topology it trained with (S=3, bonus 2.5, AM 1.0), it gives 17.0% (Del 5.8,
Ins 5.1), against S=2's 12.6% at its own decode optimum (S=2, bonus 0.5, AM 1.0;
``vq_gmm_tau_states_sweep``). Better classes, worse free decode: the decode is the
suspect.

**Why the training bonus may be the wrong decode bonus.** Training is full-sum, the
RASR decode Viterbi. In full sum, a phoneme of d frames counts its C(d-1, S-1)
state paths, and at S=3 that multiplicity is what put the posterior durations on
the generative mean (``vq_gmm_tau_s3_calibration``). Viterbi keeps only the best
path, so only the per-phoneme price acts: the LM's 1.888 nats minus the bonus. At
bonus 2.5 that is -2.83 nats, so the decoder is paid for every extra phoneme until
the 3-frame minimum binds. At S=2's decode optimum, bonus 0.5, it is +0.94.
*Prediction:* S=3's decode optimum lies far below its training bonus, around
0.5-1.0 (net price >= 0), at a high AM scale, as for S=2. The ``Net price`` column
gives each row's price.

**Sweeps.** Every decode is ``vq_gmm_tau_bonus.states_decode``: RASR with S tied
states, the bonus as the loop probability at ts = 0.35, ``<SIL>`` forbidden, on the
same 10% of the silence-free cv frames as every free-segmentation decode. As in
``vq_gmm_tau_states_sweep``, the LM scale stays at 1.0; with ``<SIL>`` forbidden the
decode depends only on the AM scale relative to it, the bonus and S.

* S=3 model (bonus 2.5, update 200), the subject:
  - ``grid S=3``: AM scale x bonus with its own S. The training AM 0.35 is added at
    the training bonus only, as the reference point.
  - ``grid S=2``: the same model decoded with S=2, around S=2's optimum (AM 1.0,
    bonus 0.5, as asked). The table is tied, so any S can score it. This drops the
    minimum duration from 3 frames to 2 and leaves the classes alone.
  - ``S=1``: one state at AM 1.0, no minimum at all.
* S=2 model (bonus 0.5, epoch 200), the control for the opposite cross:
  - ``cross S=3``: decoded with S=3 at AM 1.0. If S=3 decoding costs this model about
    as much as it costs the S=3 model, the decode topology is to blame, not the
    model.
  - ``grid S=2``: S=2's own decode at AM 1.0 (finished jobs of the states sweep,
    repeated for the side-by-side), and at AM 1.4 and 2.0. Its optimum sat at the
    grid's edge, AM 1.0.
* S=3 model bonus 2.0 (update 280), a second S=3 model at the main points, to see
  whether whatever the 2.5 model shows is specific to it.

**Reproduction rows.** Three rows repeat decodes the training configs already ran:
S=3 2.5 at (S=3, AM 1.0, bonus 2.5) must give 17.0, S=3 2.0 at (S=3, AM 1.0, bonus
2.0) 16.3, and the S=2 model at (S=2, AM 1.0, bonus 0.5) 12.6. If the decode name is
not part of the hash, they are those configs' own finished jobs.

Cost: CPU only, ~70 RASR decodes on 10% of cv, a few of which already exist.
"""

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    COLLEAGUE_CENTROIDS_K512,
)
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    TextTableReport,
    param,
)
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_states_sweep import (
    MODEL_DIR as S2_MODEL_DIR,
    loop_prob,
)

exp_dir = "vq_gmm_tau_s3_decode_sweep"
version = 1

_WORK = ("/work/asr4/mann/experiments/2026-06-09--guided-k-means/work/i6_experiments/"
         "example_setups/guided_kmeans/setup/chunked_clustering")

#: ``{name: (model dir, epoch or update, training S, training bonus)}``. Paths rather
#: than rebuilt runs, so this config holds no training job. The S=3 directories are
#: ``vq_gmm_tau_s3``'s aliases ``.../bonus-2.5_.../epoch_050/batch_03`` (update 200)
#: and ``.../bonus-2.0_.../epoch_070/batch_03`` (update 280); the S=2 one is the
#: states sweep's.
MODELS = {
    "s3-bonus-2.5_upd-200": (
        tk.Path(f"{_WORK}/GuidedClusteringEpochJob.EpNvwHXzqRAl/output/model"), 200, 3, 2.5),
    "s3-bonus-2.0_upd-280": (
        tk.Path(f"{_WORK}/GuidedClusteringEpochJob.yeMJj9AOFmyj/output/model"), 280, 3, 2.0),
    "s2-bonus-0.5_ep-200": (S2_MODEL_DIR, 200, 2, 0.5),
}

#: Above S=2's grid (0.25-1.0), whose optimum sat at its edge.
AM_SCALES = [0.5, 0.7, 1.0, 1.4, 2.0]
#: S=3: from no bonus through the training value and one step past it.
S3_BONUSES = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
#: S=2: the states sweep's own bonus grid.
S2_BONUSES = [0.0, 0.25, 0.5, 0.75, 1.0]
#: Decodes at S=2 of the S=3 model start at AM 0.7: in the states sweep nothing below
#: it came within 0.5 points of S=2's optimum.
S2_AM_SCALES = [0.7, 1.0, 1.4, 2.0]
#: The S=2-optimal decode, named in the request.
S2_BEST = (2, 1.0, 0.5)


def run():
    dataset = bonus.free_seg_dataset()
    report = TextTableReport(
        columns=[
            param("model", header=("Model",)),
            param("sweep", header=("Sweep",)),
            param("states", header=("HMM", "states")),
            param("am", header=("AM", "scale"), fmt="{:g}"),
            param("bonus", header=("Bonus", "frac."), fmt="{:g}"),
            param("loop", header=("Loop", "prob."), fmt="{:.4f}"),
            param("price", header=("Net price", "(nats)"), fmt="{:+.2f}"),
        ] + bonus.STATES_COLUMNS,
        sort_by=["model", "sweep", "states", "am", "bonus"],
        drop_empty_rows=True,
        title=(
            f"Decode sweep for S=3 against S=2 models: RASR Viterbi with S tied states, "
            f"<SIL> forbidden, LM scale {bonus.MATCHED_DECODE_LM}, ts="
            f"{bonus.TRANSITION_SCALE:g}, {int(100 * bonus.FREE_SEG_FRACTION)}% of the "
            f"silence-free cv frames. Bonus = share of the LM's "
            f"{bonus.LM_PHONEME_COST}-nat phoneme cost paid back; net price = what one "
            f"more phoneme costs a Viterbi path (LM minus bonus). Boundaries given: S=3 "
            f"2.5 11.3, S=3 2.0 11.4, S=2 0.5 11.8. Reproduction rows: S=3 2.5 at its "
            f"training topology 17.0, S=3 2.0 16.3, S=2 0.5 12.6."
        ),
    )
    recog_results = []
    seen = set()

    def add(model, sweep, num_states, am_scale, fraction):
        if (model, num_states, am_scale, fraction) in seen:
            return
        seen.add((model, num_states, am_scale, fraction))
        model_dir, epoch, _, _ = MODELS[model]
        p = loop_prob(fraction, num_states)
        res = bonus.states_decode(model, COLLEAGUE_CENTROIDS_K512, model_dir, dataset,
                                  num_states, p, am_scale=am_scale)
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{res.descriptor}_per", res.per)
        recog_results.append(res)
        report.add_row(
            params={"model": model, "sweep": sweep, "states": num_states,
                    "am": am_scale, "bonus": fraction, "loop": p,
                    "price": (1.0 - fraction) * bonus.LM_PHONEME_COST},
            epoch=epoch, values=bonus.states_columns(res),
        )

    # --- the S=3 bonus-2.5 model ---------------------------------------------------
    subject = "s3-bonus-2.5_upd-200"
    _, _, train_states, train_bonus = MODELS[subject]
    add(subject, "train AM", train_states, bonus.AM_SCALE, train_bonus)
    for am_scale in AM_SCALES:
        for fraction in S3_BONUSES:
            add(subject, "grid S=3", 3, am_scale, fraction)
    for am_scale in S2_AM_SCALES:
        for fraction in S2_BONUSES:
            add(subject, "grid S=2", 2, am_scale, fraction)
    for fraction in (0.0, 0.25):
        add(subject, "S=1", 1, bonus.STATES_DECODE_AM, fraction)

    # --- the S=2 bonus-0.5 model: the opposite cross -----------------------------
    control = "s2-bonus-0.5_ep-200"
    for fraction in (0.5, 1.0, 1.5, 2.0, 2.5):
        add(control, "cross S=3", 3, bonus.STATES_DECODE_AM, fraction)
    for am_scale in (1.0, 1.4, 2.0):
        for fraction in S2_BONUSES:
            add(control, "grid S=2", 2, am_scale, fraction)

    # --- the S=3 bonus-2.0 model at the main points ------------------------------
    second = "s3-bonus-2.0_upd-280"
    add(second, "grid S=2", *S2_BEST)
    for fraction in (0.5, 1.0, 2.0):
        add(second, "grid S=3", 3, bonus.STATES_DECODE_AM, fraction)

    recog_report = create_report(recog_results)
    tk.register_report(
        f"guided_kmeans/{exp_dir}/recognition/report_{version}.txt",
        values=recog_report, required=recog_report, update_frequency=60,
    )
    report.register(
        f"guided_kmeans/{exp_dir}/report_{version}.txt",
        required=report, update_frequency=60,
    )


def py():
    run()

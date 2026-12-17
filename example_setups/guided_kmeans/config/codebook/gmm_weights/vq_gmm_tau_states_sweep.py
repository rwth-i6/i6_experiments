"""Decode parameters around the training topology, on the best model.

The model is ``vq_gmm_tau_bonus``'s bonus-0.5 arm (segment codebook) at epoch 200:
21.0% PER in the free-segmentation decode (one state per phoneme, loop 0.5 at ts=1,
no boundary price) and 11.8% with the boundaries given. Every config of that family
now also decodes its models with the topology they trained with
(``vq_gmm_tau_bonus.states_decode``: S=2, the bonus as loop p=0.2061 at ts=0.35,
``<SIL>`` forbidden). This sweeps that decode around its training point, on the same
10% of the silence-free cv frames.

**Two effective parameters.** With ``<SIL>`` forbidden every frame is a phoneme
frame, so a path's transition score is ``ts * T * log p``, the same for every path,
plus ``-S * lambda`` per phoneme (``vq_gmm_tau_bonus``'s docstring). At a fixed S the
decode depends on the AM scale relative to the LM's and on the boundary bonus, and on
nothing else: pruning is histogram-only (no score threshold), which a common factor
on all scales leaves alone. So the LM scale stays at 1.0, and:

* ``grid``: AM scale x bonus fraction at S=2. The bonus is the share of the LM's
  1.888-nat phoneme cost the topology pays back, as in ``vq_gmm_tau_bonus``: 0.5 is
  the training value, 0 charges nothing (the free decode's price).
* ``states``: S=1 and S=3 at the training AM scale and per-phoneme bonus (lambda =
  bonus / S), next to the grid's S=2 point - the minimum duration apart from the price.
* ``silence``: the training point with ``<SIL>`` allowed, in RASR's single blank state
  at the speech loop: how much a decode uses that way around the minimum duration.
* ``repro``: the free-segmentation decode itself, with frame labels written so that it
  is a new job on the rebuilt RASR (``tools.RASR_PATH``, rebuilt in place with the HMM
  states on 2026-10-29). At one state it must search as before: 21.0%.
"""

from sisyphus import tk

from i6_experiments.example_setups.guided_kmeans.setup.constants import (
    COLLEAGUE_CENTROIDS_K512,
)
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import (
    decode_and_score,
    DecodeConfig,
)
from i6_experiments.example_setups.guided_kmeans.setup.report import create_report
from i6_experiments.example_setups.guided_kmeans.setup.latex_report import (
    TextTableReport,
    param,
)
from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights import vq_gmm_tau_bonus as bonus
from i6_experiments.example_setups.guided_kmeans.config.codebook.gmm_weights.vq_gmm_tau_s3_calibration import (
    calibration_lambda,
)

exp_dir = "vq_gmm_tau_states_sweep"
version = 1

#: Epoch 200 of vq_gmm_tau_bonus's bonus-0.5 segment-codebook arm (its alias
#: ``.../cb-segments/epoch_200``). A path rather than the rebuilt run, so this config
#: holds no training job; the grid's training point repeats the bonus config's own
#: decode of it once.
MODEL_DIR = tk.Path(
    "/work/asr4/mann/experiments/2026-06-09--guided-k-means/work/i6_experiments/"
    "example_setups/guided_kmeans/setup/chunked_clustering/"
    "GuidedClusteringEpochJob.Kgbrdei8HIuC/output/model"
)
MODEL_NAME = "bonus-0.5_cb-segments_ep-200"
MODEL_EPOCH = 200

TRAIN_STATES = bonus.NUM_STATES
TRAIN_FRACTION = 0.5
AM_SCALES = [0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
BONUS_FRACTIONS = [0.0, 0.25, 0.5, 0.75, 1.0]
#: Next to the grid's S=2, at the training point.
OTHER_STATES = [1, 3]


def loop_prob(fraction: float, num_states: int) -> float:
    """The loop probability paying back ``fraction`` of the LM's phoneme cost over
    ``num_states`` states; at S=2 the bonus config's own."""
    return bonus.loop_for_lambda(calibration_lambda(fraction, num_states),
                                 bonus.TRANSITION_SCALE)


def run():
    dataset = bonus.free_seg_dataset()
    report = TextTableReport(
        columns=[
            param("sweep", header=("Sweep",)),
            param("states", header=("HMM", "states")),
            param("am", header=("AM", "scale"), fmt="{:g}"),
            param("bonus", header=("Bonus", "frac."), fmt="{:g}"),
            param("loop", header=("Loop", "prob."), fmt="{:.4f}"),
            param("silence", header=("<SIL>",)),
        ] + bonus.STATES_COLUMNS,
        sort_by=["sweep", "states", "am", "bonus"],
        drop_empty_rows=True,
        title=(
            f"Decode parameters around the training topology: vq_gmm_tau_bonus's "
            f"bonus-{TRAIN_FRACTION} arm (segment codebook) at epoch {MODEL_EPOCH}, "
            f"{int(100 * bonus.FREE_SEG_FRACTION)}% of the silence-free cv frames, LM "
            f"scale {bonus.MATCHED_DECODE_LM}, ts={bonus.TRANSITION_SCALE:g}. Training "
            f"point: S={TRAIN_STATES}, AM {bonus.AM_SCALE}, bonus {TRAIN_FRACTION}, "
            f"<SIL> forbidden. 'repro' is the one-state free-segmentation decode (loop "
            f"{bonus.FREE_SEG_LOOP} at ts=1) on the rebuilt RASR; it must give 21.0."
        ),
    )
    recog_results = []

    def add(sweep, num_states, am_scale, fraction, forbid_blank=True):
        p = loop_prob(fraction, num_states)
        res = bonus.states_decode(MODEL_NAME, COLLEAGUE_CENTROIDS_K512, MODEL_DIR, dataset,
                                  num_states, p, forbid_blank=forbid_blank, am_scale=am_scale)
        tk.register_output(f"guided_kmeans/{exp_dir}/per/{res.descriptor}_per", res.per)
        recog_results.append(res)
        report.add_row(
            params={"sweep": sweep, "states": num_states, "am": am_scale, "bonus": fraction,
                    "loop": p, "silence": "forbidden" if forbid_blank else "allowed"},
            epoch=MODEL_EPOCH, values=bonus.states_columns(res),
        )

    for am_scale in AM_SCALES:
        for fraction in BONUS_FRACTIONS:
            add("grid", TRAIN_STATES, am_scale, fraction)
    for num_states in OTHER_STATES:
        add("states", num_states, bonus.AM_SCALE, TRAIN_FRACTION)
    add("silence", TRAIN_STATES, bonus.AM_SCALE, TRAIN_FRACTION, forbid_blank=False)

    repro = DecodeConfig(
        centroids=COLLEAGUE_CENTROIDS_K512,
        model_dir=MODEL_DIR,
        recog_rasr_config=bonus._recog_config(
            bonus.MATCHED_DECODE_LM, bonus.FREE_SEG_LOOP, 1.0, use_fb=False),
        distance_scale=bonus.AM_SCALE,
        write_frame_labels=True,
        num_workers=bonus.DECODE_WORKERS,
    )
    res = decode_and_score(
        f"{MODEL_NAME}_freeseg-lm-{bonus.MATCHED_DECODE_LM}_repro", "cv", repro, dataset,
        rasr_path=tools.RASR_PATH, device="cpu", corpus_key="train-other-960",
    )
    tk.register_output(f"guided_kmeans/{exp_dir}/per/{res.descriptor}_per", res.per)
    recog_results.append(res)
    report.add_row(
        params={"sweep": "repro", "states": 1, "am": bonus.AM_SCALE, "bonus": 0.0,
                "loop": bonus.FREE_SEG_LOOP, "silence": "allowed"},
        epoch=MODEL_EPOCH, values=bonus.states_columns(res),
    )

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

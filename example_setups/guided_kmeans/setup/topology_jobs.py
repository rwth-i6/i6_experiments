"""Jobs around a trained loop-probability table (2026-12-10).

A run that learns its loops (``BackoffFBSearch(train_topology=...)``) writes the table each job
recognized with next to its model (``GuidedClusteringEpochJob.out_topology``). Its decodes must use
the learned values, which are only known at run time, so the RASR transition costs come out of a
job as :class:`sisyphus.tk.Variable` s that a ``RasrConfig`` resolves when it is written.
"""

import json
import math
import os

from sisyphus import Job, Task, tk

__all__ = ["LoopsOnlyRasrScoresJob"]

#: The RASR transition scorer's score names, in the order of ``_loops_only_scores``.
SCORE_NAMES = (
    "label_loop_score",
    "label_to_label_score",
    "label_to_blank_score",
    "blank_loop_score",
    "blank_to_blank_score",
    "blank_to_label_score",
    "initial_label_score",
    "initial_blank_score",
)


def loops_only_costs(speech_loop: float, silence_loop: float, transition_scale: float) -> dict:
    """RASR transition costs (scale 1) of the loops-only training topology: speech and silence
    loops as trained, no exit offsets, silence as the LM-free blank."""
    ts = transition_scale
    weights = {
        "label_loop_score": ts * math.log(speech_loop),
        "label_to_label_score": ts * math.log1p(-speech_loop),
        "label_to_blank_score": ts * math.log1p(-speech_loop),
        "blank_loop_score": ts * math.log(silence_loop),
        "blank_to_blank_score": ts * math.log1p(-silence_loop),
        "blank_to_label_score": ts * math.log1p(-silence_loop),
        "initial_label_score": 0.0,
        "initial_blank_score": 0.0,
    }
    return {name: -w + 0.0 for name, w in weights.items()}


class LoopsOnlyRasrScoresJob(Job):
    """
    The RASR transition costs of the loops-only topology, from a trained table.

    Reads ``loop_probabilities.npy`` and its manifest (``StationaryTopology.save``) and takes the
    speech loop from the phonemes (they must all agree, as a silence-only or speech/silence tying
    keeps them) and the silence loop from ``silence_symbol``.

    ``speech_loop`` (added 2026-12-11), if given, replaces the table's speech loop (the silence
    loop still comes from the table), e.g. 0.5 for a decode without bonus.

    Outputs: ``out_scores`` ``{score name: tk.Variable}`` for
    ``create_recog_rasr_config(transition_scores=...)``, ``out_speech_loop`` and
    ``out_silence_loop`` (variables), and ``loops.json`` with all of it.
    """

    __sis_hash_exclude__ = {"speech_loop": None}

    def __init__(self, topology: tk.Path, transition_scale: float, silence_symbol: str = "<SIL>",
                 speech_loop: float = None):
        self.topology = topology
        self.speech_loop = speech_loop
        self.transition_scale = transition_scale
        self.silence_symbol = silence_symbol
        self.out_scores = {name: self.output_var(f"{name}") for name in SCORE_NAMES}
        self.out_speech_loop = self.output_var("speech_loop")
        self.out_silence_loop = self.output_var("silence_loop")
        self.out_json = self.output_path("loops.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import numpy as np

        directory = self.topology.get_path()
        with open(os.path.join(directory, "topology.json")) as fp:
            manifest = json.load(fp)
        table = np.load(os.path.join(directory, "loop_probabilities.npy"))
        symbols = manifest["symbols"]
        sil = symbols.index(self.silence_symbol)
        speech = np.delete(table, sil, axis=0)
        if not np.allclose(speech, speech.flat[0]):
            raise ValueError(
                f"the speech loops differ between phonemes ({speech.min()} .. {speech.max()}); "
                "the loops-only RASR topology has one speech loop")
        if not np.allclose(table[sil], table[sil, 0]):
            raise ValueError(f"the silence states loop differently: {table[sil]}")
        speech_loop, silence_loop = float(speech.flat[0]), float(table[sil, 0])
        if self.speech_loop is not None:
            speech_loop = float(self.speech_loop)
        costs = loops_only_costs(speech_loop, silence_loop, self.transition_scale)
        for name, var in self.out_scores.items():
            var.set(costs[name])
        self.out_speech_loop.set(speech_loop)
        self.out_silence_loop.set(silence_loop)
        with open(self.out_json.get_path(), "w") as fp:
            json.dump({"speech_loop": speech_loop, "silence_loop": silence_loop,
                       "mean_silence_frames": table.shape[1] / (1.0 - silence_loop),
                       "transition_scale": self.transition_scale, "costs": costs}, fp, indent=2)

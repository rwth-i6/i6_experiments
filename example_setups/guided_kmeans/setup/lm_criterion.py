"""
The label-free LM criterion as a job (``scripts/lm_criterion_faithfulness.py`` and
``scripts/lm_criterion_stuck_rule.py`` of 2026-12-17, unchanged in substance).

After wav2vec-U's decoding metric (arXiv 2105.11084, eq. 12): how much does the LM have to change
the model's own output? Per model, on the same utterances for every run:

* ``free``: the model's output without LM, best path through a fixed neutral topology (2 states
  per label, all loops 0.5, a label change costs ln 39 more), silence dropped;
* ``dec``: the output of a fixed decode with LM and no bonus (the same decode for every run);
* *changed* = edit distance(free, dec) / length(dec), in %;
* *LM cost* = the LM's cost of ``dec`` in nats per token (end of sentence counted).

Rule (limits read off the runs of 2026-12-17 on 278 cv utterances, then tested on unseen runs;
reliable from update 30 on): changed > 70%: ``no-learn``; changed < 45%: ``stuck`` if the LM cost
is above 2.6, else ``ok``; otherwise ``open``. Uses no labels.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List

import numpy as np

from sisyphus import Job, Task, tk

from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup import gmm_common as train
from i6_experiments.example_setups.guided_kmeans.setup.constants import W2VU_PCA_COLLEAGUE
from i6_experiments.example_setups.guided_kmeans.setup.dataset_config import DatasetConfig, SegmentFile
from i6_experiments.example_setups.guided_kmeans.setup.decode_config import DecodeConfig, decode_and_score
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import create_recog_rasr_config
from i6_experiments.example_setups.guided_kmeans.setup.topology_jobs import loops_only_costs
from i6_experiments.example_setups.guided_kmeans.setup.w2vu_features import LS960_CV_SEGMENTS, w2vu_features

#: Label order of the lexicon (silence first), as the models' score columns.
LABELS = ["<SIL>", "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F",
          "G", "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
          "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH"]

#: The rule's limits (2026-12-17).
NO_LEARN_CHANGED = 70.0
STUCK_CHANGED = 45.0
STUCK_LM_COST = 2.6


def verdict(changed: float, lm_cost: float) -> str:
    if changed > NO_LEARN_CHANGED:
        return "no-learn"
    if changed < STUCK_CHANGED:
        return "stuck" if lm_cost > STUCK_LM_COST else "ok"
    return "open"


def viterbi_neutral(costs_list: List[np.ndarray]) -> List[List[int]]:
    """Batched Viterbi over the neutral topology for a list of [T_u, L] cost arrays.
    States per label: a (first), b (second); loops and a->b at ln 2; b -> a of another label at
    ln 2 + ln(L-1); start in any a; end in any b. Returns one label sequence (runs) per utt."""
    L = costs_list[0].shape[1]
    U, Tmax = len(costs_list), max(len(c) for c in costs_list)
    C = np.zeros((Tmax, U, L))
    for u, c in enumerate(costs_list):
        C[:len(c), u] = c
    ln2, sw = math.log(2), math.log(2) + math.log(L - 1)
    Va = C[0] + math.log(L)
    Vb = np.full((U, L), np.inf)
    from_b = np.zeros((Tmax, U, L), dtype=bool)       # a-state came from b of another label
    other = np.zeros((Tmax, U, L), dtype=np.int16)    # ... which label
    b_from_b = np.zeros((Tmax, U, L), dtype=bool)     # b-state came from b (else from a)
    ar = np.arange(L)
    ends, finals = {}, {}
    for u, c in enumerate(costs_list):
        ends.setdefault(len(c) - 1, []).append(u)
    for t in range(1, Tmax):
        order = np.argsort(Vb, axis=1)[:, :2]          # best and second-best b per utterance
        best, second = order[:, 0], order[:, 1]
        oth = np.where(best[:, None] == ar[None, :], second[:, None], best[:, None])
        cand_b = np.take_along_axis(Vb, oth, axis=1) + sw
        cand_a = Va + ln2
        fb = cand_b < cand_a
        new_a = np.where(fb, cand_b, cand_a) + C[t]
        bb = Vb + ln2 < Va + ln2
        new_b = np.minimum(Vb, Va) + ln2 + C[t]
        from_b[t], other[t], b_from_b[t] = fb, oth, bb
        Va, Vb = new_a, new_b
        for u in ends.get(t, ()):
            finals[u] = Vb[u].copy()
    seqs = []
    for u, c in enumerate(costs_list):
        T = len(c)
        if T < 2:
            seqs.append([int(np.argmin(c[0]))])
            continue
        lab, state = int(np.argmin(finals[u])), "b"
        path = [lab]
        for t in range(T - 1, 0, -1):
            if state == "b":
                state = "b" if b_from_b[t, u, lab] else "a"
            else:  # in a at t: came from a (same label) or from b of another label
                if from_b[t, u, lab]:
                    lab, state = int(other[t, u, lab]), "b"
            path.append(lab)
        path.reverse()
        seqs.append([path[0]] + [y for x, y in zip(path, path[1:]) if y != x])
    return seqs


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def read_hyp(path: str) -> Dict[str, List[str]]:
    return {t: s.split() for t, s in
            (line.rstrip("\n").split("\t", 1) for line in open(path) if "\t" in line)}


class LMCriterionJob(Job):
    """
    The criterion for one model.

    :param model: the model directory (an epoch job's ``out_model``)
    :param features: unsegmented features of the criterion utterances (silence kept)
    :param hypotheses: ``hyp.txt`` of the fixed no-bonus decode of this model on those
        utterances; its tags are the utterances used
    :param lm: the phoneme LM (ARPA, may be gzipped) the LM cost is measured with
    """

    def __init__(self, model: tk.Path, features: tk.Path, hypotheses: tk.Path, lm: tk.Path):
        self.model = model
        self.features = features
        self.hypotheses = hypotheses
        self.lm = lm
        self.out_summary = self.output_path("summary.json")
        self.out_changed = self.output_var("changed")
        self.out_lm_cost = self.output_var("lm_cost")
        self.out_verdict = self.output_var("verdict")

    def tasks(self):
        yield Task("run", rqmt={"cpu": 1, "mem": 8, "time": 1})

    def run(self):
        import h5py
        import kenlm

        from ..lib.guided_kmeans.chunked.models import load_model

        hyp = read_hyp(self.hypotheses.get_path())
        with h5py.File(self.features.get_path(), "r") as f:
            all_tags = [t.decode() for t in f["seqTags"][()]]
            lengths = np.asarray(f["seqLengths"][()]).reshape(len(all_tags), -1)[:, 0]
            offsets = np.concatenate([[0], np.cumsum(lengths)])
            index = {t: i for i, t in enumerate(all_tags)}
            tags = sorted(t for t in hyp if t in index)
            feats = [np.asarray(f["inputs"][offsets[index[t]]:offsets[index[t] + 1]], dtype=np.float32)
                     for t in tags]
        model = load_model(self.model.get_path())
        frames = np.concatenate(feats)
        costs = np.concatenate([np.asarray(model.scores(frames[i:i + 2000]))
                                for i in range(0, len(frames), 2000)]).astype(np.float64)
        bounds = np.concatenate([[0], np.cumsum([len(x) for x in feats])])
        free = [[LABELS[k] for k in s if k]
                for s in viterbi_neutral([costs[i:j] for i, j in zip(bounds[:-1], bounds[1:])])]
        dec = [[x for x in hyp[t] if x in LABELS[1:]] for t in tags]

        lm = kenlm.Model(self.lm.get_path())
        changed = 100 * sum(edit_distance(x, y) for x, y in zip(free, dec)) / sum(map(len, dec))

        def lm_cost(seqs):
            return (-sum(lm.score(" ".join(s)) for s in seqs) * math.log(10)
                    / sum(len(s) + 1 for s in seqs))

        summary = {"utterances": len(tags), "changed": changed, "lm_cost": lm_cost(dec),
                   "lm_cost_free": lm_cost(free), "verdict": verdict(changed, lm_cost(dec))}
        with open(self.out_summary.get_path(), "w") as f:
            json.dump(summary, f, indent=2)
        self.out_changed.set(round(summary["changed"], 2))
        self.out_lm_cost.set(round(summary["lm_cost"], 4))
        self.out_verdict.set(summary["verdict"])
        print(summary)


#: The criterion's fixed decode, the same for every run (its limits were set with it): 2 states,
#: speech loop 0.5 at transition scale 1 (no bonus), silence loop 0.71, AM 1, text-only 5-gram.
LM_ORDER = 5
NUM_STATES = 2
SPEECH_LOOP = 0.5
SILENCE_LOOP = 0.71
TRANSITION_SCALE = 1.0

#: The fixed 10% of cv the criterion decodes: 278 whole utterances, the same as in every
#: criterion result so far (``ShuffleAndSplitSegmentsJob.011ArgofcYa4``, drawn from the order of
#: the old hand-made cv feature file, which the pipeline's sorted cv features do not have).
CV_DECODE_SEGMENTS = tk.Path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lm_criterion_cv_segments.txt"),
    hash_overwrite="guided_kmeans/data/lm_criterion_cv_segments.txt",
)


class LMCriterion:
    """The criterion's data and fixed decode, built once; called per model."""

    def __init__(self, lm: tk.Path):
        """``lm``: the text-only phoneme LM of order ``LM_ORDER``."""
        # cv's wav2vec-U features (the same job as config/features/w2vu.py's), silence kept;
        # decoded on CV_DECODE_SEGMENTS
        cv = w2vu_features("train-other-960", W2VU_PCA_COLLEAGUE, segments=LS960_CV_SEGMENTS)
        self.features = cv.out_shards[0]
        self.dataset = DatasetConfig(audio_hdf_path=self.features,
                                     sampling_method=SegmentFile(CV_DECODE_SEGMENTS), precomputed=True)
        self.lm = lm
        self.rasr_config = create_recog_rasr_config(
            lm_scale=1.0, emission_scale=1.0, lm_order=LM_ORDER, lm_path=lm,
            use_eow_phonemes=False, max_beam_size=train.BEAM_SIZE, num_hmm_states=NUM_STATES,
            num_silence_hmm_states=NUM_STATES,
            transition_scores=loops_only_costs(SPEECH_LOOP, SILENCE_LOOP, TRANSITION_SCALE))

    def __call__(self, model_name: str, model_dir: tk.Path, centroids: tk.Path, alias: str) -> LMCriterionJob:
        """The criterion of one model; ``alias``: its alias and output name."""
        res = decode_and_score(
            f"{model_name}_lm-criterion_s{NUM_STATES}-p{SPEECH_LOOP:g}"
            f"-ts{TRANSITION_SCALE:g}-q{SILENCE_LOOP:g}_textlm{LM_ORDER}_cv-vad", "cv",
            DecodeConfig(centroids=centroids, model_dir=model_dir, recog_rasr_config=self.rasr_config,
                         distance_scale=1.0, num_workers=train.DECODE_WORKERS),
            self.dataset, rasr_path=tools.RASR_PATH_HMM_STATES, device="cpu",
            corpus_key="train-other-960")
        job = LMCriterionJob(model_dir, self.features, res.fwd_job.out_files["hyp.txt"], self.lm)
        job.add_alias(alias)
        tk.register_output(f"{alias}.json", job.out_summary)
        return job

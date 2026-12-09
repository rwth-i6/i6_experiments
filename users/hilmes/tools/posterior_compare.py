"""
Compare per-frame CTC posteriors of a digital model with its simulated memristor deployments.

Notation: lp = digital log-probs, lz_k = device log-probs of cycle (chip) k, delta_k = lz_k - lp.
All dumps are aligned by seq_tag to the sorted digital tag order and re-normalised per frame after
the float16 -> float32 cast.

Two representations of delta are used for all powers (the report labels them):
- "centred":    d~ = delta - mean_c delta (softmax-invariant), power = mean over frames AND classes of d~^2
- "p-weighted": d^ = delta - sum_c p_c delta_c, power = mean over frames of sum_c p_c d^_c^2
  (the digital-probability-weighted variance of the log-ratio, ~ 2 * KL(p||z) for small delta;
  classes with negligible digital probability do not contribute)

Decomposition estimators (section D), K = number of device cycles, E = mean over frames (and classes
for the centred form), d_k = representation of delta_k as above:
- total          T   = mean_k E[d_k^2]
- systematic     m   = mean_k d_k, S = E[m^2] - E[s^2] / K, with s^2 = sum_k (d_k - m)^2 / (K - 1)
  (E[m^2] is biased upward by var/K; subtracting E[s^2]/K is the standard unbiased correction)
- across-chip    V   = E[s^2]  (T = S + V exactly)
- per-class bias b_kc = per-class frame mean of d_k (p-weighted: sum_f p d^ / sum_f p),
  B = mean_c (mean_k b_kc)^2 - var_k(b_kc) / K   (p-weighted: weighted by sum_f p_fc / n_frames)
  The chip-specific per-class offsets do not average out over frames, hence the per-class correction.
- input-dependent systematic = S - B
- readout-off dumps: readout power R = mean_k E[r_k^2] with r_k = rep(lz_k - lz_k_off); the same S/V/B
  split on the off dumps gives the clean programming variability V_off; residual = V - V_off - R
- ideal dumps: E[d^2] of delta(ideal) - reference lines in the same units, divided by T for the share.

Oracle corrections (section E): utterances sorted by tag, even index = half A (fit), odd = half B
(evaluation). Corrected log-probs lz' = log_softmax(lz / T - b):
- bias:      T = 1, b = mean_A[c(lz)] - mean_A[c(lp)]  (c = per-frame centring; closed form as in C)
- bias_pw:   T = 1, b = p-weighted per-class mean of delta on half A (extra variant)
- temp:      b = 0, T = argmin mean_A KL(p || z') (scipy minimize_scalar over log T, frames subsampled)
- bias_temp: T0 = temp fit, b0 = b(T0) = mean_A[c(lz)] / T0 - mean_A[c(lp)], T1 = fit with b0 fixed,
             final (T1, b(T1)).
Per-chip = fitted on that cycle, pooled = one fit over all cycles applied to each cycle.
T > 1 flattens the device posteriors; the implied device temperature is 1 / T.
The KL-optimal T also absorbs random noise (it flattens more than the systematic scale), so a diagnostic
least-squares scale is reported too: slope of c(lz) on c(lp) with per-class intercepts, on half A
(unweighted and p-weighted with p-centring); 1 / slope estimates the systematic device temperature.
"""
import ast
import csv
import json
import math
import os
import pickle
from typing import Dict, List, Optional

import numpy as np

from sisyphus import tk, Job, Task

# recipe imports must be at module level: inside run() the cwd is the job dir and "recipe/" is not found
from i6_core.lib import corpus

LOG_FLOOR = -1.0e4
CHUNK = 16384
LN2 = math.log(2.0)
MARGIN_EDGES = (0.0, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0)
FIT_FRAMES = 60000
MAX_LEN_DIFF = 1  # dumps with different batching differ in the last pooled frame (padding-dependent)
GROUP_COLORS = {"device": "#2a78d6", "readout_off": "#eb6834", "ideal_legacy": "#1baf7a", "ideal_off": "#eda100"}
EXTRA_COLORS = ["#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, INK3, SURFACE, GRID = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e6e5e1"


# ---------------------------------------------------------------- loading


def load_dump(path: str):
    """returns raw float16 logprobs [sum_T, C], seq_tags [N] (str), seq_lens [N] (int64)"""
    with np.load(path, allow_pickle=False) as d:
        logprobs = d["logprobs"]
        seq_lens = np.asarray(d["seq_lens"]).astype(np.int64)
        seq_tags = np.asarray(d["seq_tags"]).astype(str)
    if logprobs.ndim != 2 or logprobs.shape[0] != int(seq_lens.sum()) or len(seq_tags) != len(seq_lens):
        raise ValueError(
            f"{path}: inconsistent dump, logprobs {logprobs.shape}, {len(seq_tags)} tags, sum(seq_lens)={seq_lens.sum()}"
        )
    return logprobs, seq_tags, seq_lens


def alignment_index(tags, lens, ref_tags, ref_lens, name: str = "dump"):
    """frame index into a dump that reorders it to the reference sequence order"""
    pos = {t: i for i, t in enumerate(tags)}
    if len(pos) != len(tags):
        raise ValueError(f"{name}: duplicate seq_tags in dump")
    ref_set = set(ref_tags)
    missing = [t for t in ref_tags if t not in pos]
    extra = [t for t in tags if t not in ref_set]
    if missing or extra:
        raise ValueError(
            f"{name}: seq_tags differ from the digital dump: {len(missing)} missing (e.g. {missing[:3]}), "
            f"{len(extra)} extra (e.g. {extra[:3]})"
        )
    j = np.array([pos[t] for t in ref_tags], dtype=np.int64)
    # if not np.array_equal(lens[j], ref_lens):  # before 2026-10-08: exact lengths required
    extra = lens[j] - ref_lens
    if (extra < 0).any() or (extra > MAX_LEN_DIFF).any():
        bad = [ref_tags[i] for i in np.nonzero((extra < 0) | (extra > MAX_LEN_DIFF))[0][:3]]
        raise ValueError(
            f"{name}: seq_lens not within [common, common + {MAX_LEN_DIFF}] for "
            f"{int(((extra < 0) | (extra > MAX_LEN_DIFF)).sum())} seqs, e.g. {bad}"
        )
    # trailing frames beyond the common length are dropped (the first ref_lens frames are taken)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    ref_offs = np.concatenate([[0], np.cumsum(ref_lens)[:-1]]).astype(np.int64)
    return np.repeat(offs[j] - ref_offs, ref_lens) + np.arange(int(ref_lens.sum()), dtype=np.int64)


def _log_softmax_rows(x):
    m = x.max(axis=1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))


def renormalise_rows(raw_rows, name: str = "dump"):
    """float16 log-probs -> float64, floored, renormalised per frame"""
    x = raw_rows.astype(np.float64)
    if np.isnan(x).any():
        raise ValueError(f"{name}: NaN in logprobs")
    np.maximum(x, LOG_FLOOR, out=x)
    return _log_softmax_rows(x)


def _aligned_float32(raw, tags, lens, ref_tags, ref_lens, name: str):
    idx = alignment_index(tags, lens, ref_tags, ref_lens, name)
    out = np.empty((idx.shape[0], raw.shape[1]), dtype=np.float32)
    for s in range(0, idx.shape[0], CHUNK):
        out[s : s + CHUNK] = renormalise_rows(raw[idx[s : s + CHUNK]], name)
    return out


def load_aligned(path: str, ref_tags, ref_lens, name: str, n_classes: Optional[int] = None):
    raw, tags, lens = load_dump(path)
    if n_classes is not None and raw.shape[1] != n_classes:
        raise ValueError(f"{name}: {raw.shape[1]} classes, digital has {n_classes}")
    return _aligned_float32(raw, tags, lens, ref_tags, ref_lens, name)


def read_lens(path: str) -> Dict[str, int]:
    """seq_tag -> seq_len of a dump, without loading the log-probs"""
    with np.load(path, allow_pickle=False) as d:
        return dict(zip(np.asarray(d["seq_tags"]).astype(str), np.asarray(d["seq_lens"]).astype(np.int64)))


def common_lengths(paths: Dict[str, str]):
    """
    Per seq_tag minimum length over all dumps. The last pooled frame depends on the batch padding, so dumps
    forwarded with different batching may differ by up to MAX_LEN_DIFF frames; longer dumps are trimmed.
    :return: (tag -> common length, number of seqs where some dump is longer)
    """
    all_lens = {name: read_lens(p) for name, p in paths.items()}
    ref_name = next(iter(all_lens))
    ref_tags = set(all_lens[ref_name])
    for name, d in all_lens.items():
        if set(d) != ref_tags:
            missing, extra = sorted(ref_tags - set(d)), sorted(set(d) - ref_tags)
            raise ValueError(f"{name}: seq_tags differ from {ref_name}: {len(missing)} missing (e.g. {missing[:3]}), "
                             f"{len(extra)} extra (e.g. {extra[:3]})")
    common = {t: min(d[t] for d in all_lens.values()) for t in ref_tags}
    trimmed = sum(any(d[t] != common[t] for d in all_lens.values()) for t in ref_tags)
    return common, trimmed


def load_digital(path: str, common: Optional[Dict[str, int]] = None):
    """digital dump in sorted seq_tag order (lengths = common lengths if given): lp float32, tags, lens"""
    raw, tags, lens = load_dump(path)
    order = np.argsort(tags, kind="stable")
    ref_tags = tags[order]
    ref_lens = lens[order] if common is None else np.array([common[t] for t in ref_tags], dtype=np.int64)
    return _aligned_float32(raw, tags, lens, ref_tags, ref_lens, "digital"), ref_tags, ref_lens


# ---------------------------------------------------------------- per-frame statistics


def digital_frame_info(lp, blank_index: int):
    F, C = lp.shape
    am = np.empty(F, dtype=np.int64)
    margin = np.empty(F, dtype=np.float64)
    ent = np.empty(F, dtype=np.float64)
    maxp = np.empty(F, dtype=np.float64)
    sum_p = np.zeros(C, dtype=np.float64)
    for s in range(0, F, CHUNK):
        a = lp[s : s + CHUNK].astype(np.float64)
        p = np.exp(a)
        am[s : s + CHUNK] = a.argmax(axis=1)
        top2 = np.partition(a, C - 2, axis=1)[:, C - 2 :]
        margin[s : s + CHUNK] = top2[:, 1] - top2[:, 0]
        ent[s : s + CHUNK] = -(p * a).sum(axis=1)
        maxp[s : s + CHUNK] = p.max(axis=1)
        sum_p += p.sum(axis=0)
    return {"argmax": am, "margin": margin, "entropy": ent, "maxprob": maxp, "sum_p": sum_p, "is_blank": am == blank_index}


def frame_stats(lp, lz, s1_acc=None):
    """per-frame divergences of z against p and class/power sums of delta; adds centred delta to s1_acc"""
    F, C = lp.shape
    out = {k: np.empty(F, dtype=np.float64) for k in ("kl_pz", "kl_zp", "js", "entropy", "maxprob")}
    out["argmax"] = np.empty(F, dtype=np.int64)
    sums = {k: np.zeros(C, dtype=np.float64) for k in ("sum_delta", "sum_dc", "sum_pdh", "sum_z")}
    sq_dc = sq_pw = 0.0
    for s in range(0, F, CHUNK):
        sl = slice(s, s + CHUNK)
        a = lp[sl].astype(np.float64)
        b = lz[sl].astype(np.float64)
        p, z = np.exp(a), np.exp(b)
        delta = b - a
        out["kl_pz"][sl] = -(p * delta).sum(axis=1)
        out["kl_zp"][sl] = (z * delta).sum(axis=1)
        lm = np.logaddexp(a, b) - LN2
        out["js"][sl] = 0.5 * ((p * (a - lm)).sum(axis=1) + (z * (b - lm)).sum(axis=1))
        out["entropy"][sl] = -(z * b).sum(axis=1)
        out["maxprob"][sl] = z.max(axis=1)
        out["argmax"][sl] = b.argmax(axis=1)
        sums["sum_delta"] += delta.sum(axis=0)
        sums["sum_z"] += z.sum(axis=0)
        dc = delta - delta.mean(axis=1, keepdims=True)
        sums["sum_dc"] += dc.sum(axis=0)
        sq_dc += float((dc * dc).sum())
        dh = delta - (p * delta).sum(axis=1, keepdims=True)
        pdh = p * dh
        sums["sum_pdh"] += pdh.sum(axis=0)
        sq_pw += float((pdh * dh).sum())
        if s1_acc is not None:
            s1_acc[sl] += dc.astype(np.float32)
    for k in ("kl_pz", "kl_zp", "js"):
        np.maximum(out[k], 0.0, out=out[k])
    out.update(sums)
    out["sq_dc"], out["sq_pw"] = sq_dc, sq_pw
    return out


def _dist(x):
    if x.size == 0:
        return {"mean": None, "median": None, "p90": None, "p99": None}
    q = np.percentile(x, [50, 90, 99])
    return {"mean": float(x.mean()), "median": float(q[0]), "p90": float(q[1]), "p99": float(q[2])}


def _mean_or_none(x):
    return float(x.mean()) if x.size else None


def summarize_frames(fs, dig, blank_index: int, mask=None):
    """section A quantities on the frames selected by mask"""
    if mask is None:
        mask = np.ones(fs["argmax"].shape[0], dtype=bool)
    am_p, am_z = dig["argmax"][mask], fs["argmax"][mask]
    pb, zb = am_p == blank_index, am_z == blank_index
    agree = am_p == am_z
    ent_p, ent_z = dig["entropy"][mask], fs["entropy"][mask]
    return {
        "n_frames": int(mask.sum()),
        "kl_pz": _dist(fs["kl_pz"][mask]),
        "kl_zp": _dist(fs["kl_zp"][mask]),
        "js": _dist(fs["js"][mask]),
        "entropy_digital": _mean_or_none(ent_p),
        "entropy_system": _mean_or_none(ent_z),
        "entropy_diff": _mean_or_none(ent_z - ent_p),
        "maxprob_digital": _mean_or_none(dig["maxprob"][mask]),
        "maxprob_system": _mean_or_none(fs["maxprob"][mask]),
        "argmax_agreement": _mean_or_none(agree),
        "blank_to_label": _mean_or_none(pb & ~zb),
        "label_to_blank": _mean_or_none(~pb & zb),
        "label_to_other_label": _mean_or_none(~pb & ~zb & ~agree),
        "blank_frac_digital": _mean_or_none(pb),
        "blank_frac_system": _mean_or_none(zb),
    }


def summarize_system(fs, dig, blank_index: int):
    return {
        "all": summarize_frames(fs, dig, blank_index),
        "digital_label": summarize_frames(fs, dig, blank_index, ~dig["is_blank"]),
        "digital_blank": summarize_frames(fs, dig, blank_index, dig["is_blank"]),
    }


def mean_nested(dicts: List[dict]):
    """leaf-wise mean of identically structured nested dicts (None if any leaf is None)"""
    first = dicts[0]
    if isinstance(first, dict):
        return {k: mean_nested([d[k] for d in dicts]) for k in first}
    if any(d is None for d in dicts):
        return None
    if isinstance(first, (list, tuple)):
        return [mean_nested([d[i] for d in dicts]) for i in range(len(first))]
    if all(isinstance(d, (int, np.integer)) for d in dicts) and len(set(dicts)) == 1:
        return int(first)
    return float(np.mean(dicts))


def margin_flip(margin, am_p, am_z, edges=MARGIN_EDGES):
    """section B: frame share and argmax flip rate per digital-margin bin (last bin open)"""
    bins = np.digitize(margin, edges[1:])
    n = np.bincount(bins, minlength=len(edges)).astype(np.float64)
    flips = np.bincount(bins, weights=(am_p != am_z).astype(np.float64), minlength=len(edges))
    rate = [float(f / c) if c > 0 else None for f, c in zip(flips, n)]
    return {"share": (n / max(n.sum(), 1)).tolist(), "flip_rate": rate, "n": n.astype(int).tolist()}


def margin_labels(edges=MARGIN_EDGES):
    return [f"[{edges[i]:g},{edges[i + 1]:g})" for i in range(len(edges) - 1)] + [f"{edges[-1]:g}+"]


# ---------------------------------------------------------------- per-utterance helpers


def utt_ids(lens):
    return np.repeat(np.arange(len(lens)), lens)


def utt_mean(x, lens, uid):
    return np.bincount(uid, weights=x, minlength=len(lens)) / np.maximum(lens, 1)


def collapse_flags(am, lens):
    """True where a new token starts after CTC repeat collapse (per utterance)"""
    new = np.ones(am.shape[0], dtype=bool)
    new[1:] = am[1:] != am[:-1]
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    new[starts[lens > 0]] = True
    return new


def emitted_labels(am, lens, blank_index: int, uid=None):
    """number of non-blank tokens after collapse, per utterance"""
    if uid is None:
        uid = utt_ids(lens)
    em = collapse_flags(am, lens) & (am != blank_index)
    return np.bincount(uid, weights=em.astype(np.float64), minlength=len(lens))


# ---------------------------------------------------------------- greedy decoding and WER


def read_vocab_labels(path: str) -> List[str]:
    """labels as returnn Vocabulary._parse_vocab builds them (dict literal, pickle or line-based file)"""
    if path.endswith(".pkl"):
        with open(path, "rb") as f:
            d = pickle.load(f)
    else:
        with open(path, "r") as f:
            content = f.read()
        if content.startswith("{"):
            d = ast.literal_eval(content)
        else:
            d = {line: i for (i, line) in enumerate(content.splitlines())}
    labels = {idx: label for (label, idx) in sorted(d.items())}
    assert min(labels) == 0 and len(labels) - 1 == max(labels), f"vocab {path}: indices not contiguous"
    return [labels[i] for i in range(len(labels))]


def greedy_texts(am, lens, labels: List[str]) -> List[str]:
    """greedy_bpe_ctc_quant_v1: collapse, drop idx >= len(labels), drop <..>/[..], join and merge @@"""
    keep = collapse_flags(am, lens)
    out = []
    s = 0
    for n in lens:
        toks = am[s : s + n][keep[s : s + n]]
        s += n
        seq = [labels[i] for i in toks if i < len(labels)]
        seq = [t for t in seq if (not t.startswith("<") and not t.startswith("["))]
        out.append(" ".join(seq).replace("@@ ", ""))
    return out


def edit_distance(ref: List[str], hyp: List[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def word_error_rate(refs: List[List[str]], hyps: List[str]):
    errors = sum(edit_distance(r, h.split()) for r, h in zip(refs, hyps))
    words = sum(len(r) for r in refs)
    return {"errors": int(errors), "words": int(words), "wer": 100.0 * errors / max(words, 1)}


def load_references(corpus_path: str, tags) -> List[List[str]]:
    # from i6_core.lib import corpus  # moved to module level 2026-10-06
    c = corpus.Corpus()
    c.load(corpus_path)
    orth = {seg.fullname(): (seg.orth or "") for seg in c.segments()}
    missing = [t for t in tags if t not in orth]
    if missing:
        raise ValueError(f"{len(missing)} seq_tags not in the reference corpus, e.g. {missing[:3]}")
    return [orth[t].split() for t in tags]


# ---------------------------------------------------------------- decomposition


def centred_class_mean(x, idx=None):
    """mean over frames (optionally the frames idx) of the per-frame centred rows"""
    n = x.shape[0] if idx is None else idx.shape[0]
    acc = np.zeros(x.shape[1], dtype=np.float64)
    for s in range(0, n, CHUNK):
        a = (x[s : s + CHUNK] if idx is None else x[idx[s : s + CHUNK]]).astype(np.float64)
        acc += (a - a.mean(axis=1, keepdims=True)).sum(axis=0)
    return acc / max(n, 1)


def pw_class_bias(lp, lz, idx=None):
    """p-weighted per-class mean of the p-centred delta"""
    n = lp.shape[0] if idx is None else idx.shape[0]
    num = np.zeros(lp.shape[1], dtype=np.float64)
    den = np.zeros(lp.shape[1], dtype=np.float64)
    for s in range(0, n, CHUNK):
        sl = slice(s, s + CHUNK) if idx is None else idx[s : s + CHUNK]
        a = lp[sl].astype(np.float64)
        p = np.exp(a)
        delta = lz[sl].astype(np.float64) - a
        dh = delta - (p * delta).sum(axis=1, keepdims=True)
        num += (p * dh).sum(axis=0)
        den += p.sum(axis=0)
    return num / np.maximum(den, 1e-300)


def scale_regression_stats(lp, lz, idx):
    """per-class sufficient stats [5, C] (S, Sx, Sy, Sxy, Sxx) of centred lz on centred lp, unweighted and p-weighted"""
    C = lp.shape[1]
    st = {"unweighted": np.zeros((5, C)), "pweighted": np.zeros((5, C))}
    for s in range(0, idx.shape[0], CHUNK):
        sl = idx[s : s + CHUNK]
        a = lp[sl].astype(np.float64)
        b = lz[sl].astype(np.float64)
        p = np.exp(a)
        for form, w, x, y in (
            ("unweighted", np.ones_like(a), a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)),
            ("pweighted", p, a - (p * a).sum(axis=1, keepdims=True), b - (p * b).sum(axis=1, keepdims=True)),
        ):
            st[form] += np.stack([w.sum(0), (w * x).sum(0), (w * y).sum(0), (w * x * y).sum(0), (w * x * x).sum(0)])
    return st


def regression_slope(stats_list: List[np.ndarray]):
    """shared slope over the given stats with per-class (and per-stats-item) intercepts"""
    num = den = 0.0
    for S, Sx, Sy, Sxy, Sxx in stats_list:
        S = np.maximum(S, 1e-300)
        num += float((Sxy - Sx * Sy / S).sum())
        den += float((Sxx - Sx * Sx / S).sum())
    return num / den if den > 0 else None


def systematic_sums(s1, K: int, lp):
    """sum of m^2 (centred) and sum_f sum_c p m^2 (p-weighted) with m = s1 / K"""
    sq = sq_pw = 0.0
    for s in range(0, lp.shape[0], CHUNK):
        m = s1[s : s + CHUNK].astype(np.float64) / K
        p = np.exp(lp[s : s + CHUNK].astype(np.float64))
        sq += float((m * m).sum())
        mh = m - (p * m).sum(axis=1, keepdims=True)
        sq_pw += float((p * mh * mh).sum())
    return sq, sq_pw


def readout_sums(lp, lz, lz_off):
    """sum of centred r^2 and p-weighted r^2, r = lz - lz_off"""
    sq = sq_pw = 0.0
    for s in range(0, lp.shape[0], CHUNK):
        r = lz[s : s + CHUNK].astype(np.float64) - lz_off[s : s + CHUNK].astype(np.float64)
        p = np.exp(lp[s : s + CHUNK].astype(np.float64))
        rc = r - r.mean(axis=1, keepdims=True)
        sq += float((rc * rc).sum())
        rh = r - (p * r).sum(axis=1, keepdims=True)
        sq_pw += float((p * rh * rh).sum())
    return sq, sq_pw


def decompose(sq_list, sq_pw_list, sys_sq, sys_sq_pw, b_cent, b_pw, sum_p, n_frames: int):
    """
    systematic / across-chip split for K cycles (see module docstring).
    sq_list/sq_pw_list: per cycle power sums, sys_sq*: systematic_sums, b_cent/b_pw: [K, C] per-cycle bias
    """
    K = len(sq_list)
    C = b_cent.shape[1]
    w = sum_p / n_frames
    res = {"K": K}
    for form, sq, ssq, b, norm, cw in (
        ("centred", sq_list, sys_sq, b_cent, n_frames * C, np.full(C, 1.0 / C)),
        ("pweighted", sq_pw_list, sys_sq_pw, b_pw, n_frames, w),
    ):
        total = float(np.mean(sq)) / norm
        r = {"total": total}
        if K >= 2 and ssq is not None:
            raw_sys = ssq / norm
            var = (K * total - K * raw_sys) / (K - 1)
            sys_c = raw_sys - var / K
            bm = b.mean(axis=0)
            bv = b.var(axis=0, ddof=1)
            bias = float((cw * (bm * bm - bv / K)).sum())
            r.update(
                {
                    "systematic_raw": raw_sys,
                    "systematic": sys_c,
                    "per_class_bias": bias,
                    "input_dependent_systematic": sys_c - bias,
                    "across_chip_variance": var,
                    "chip_per_class_offset": float((cw * bv).sum()),
                }
            )
        else:
            r.update({k: None for k in ("systematic_raw", "systematic", "per_class_bias", "input_dependent_systematic", "across_chip_variance", "chip_per_class_offset")})
            if K == 1:
                bm = b[0]
                r["per_class_bias_uncorrected"] = float((cw * bm * bm).sum())
        res[form] = r
    return res


# ---------------------------------------------------------------- oracle corrections


def corrected_logprobs(lz64, T: float, b):
    return _log_softmax_rows(lz64 / T - b)


def mean_kl_corrected(lp_sub, lz_subs: List, T: float, b_list: List):
    tot, n = 0.0, 0
    for lz_sub, b in zip(lz_subs, b_list):
        for s in range(0, lp_sub.shape[0], CHUNK):
            a = lp_sub[s : s + CHUNK].astype(np.float64)
            c = corrected_logprobs(lz_sub[s : s + CHUNK].astype(np.float64), T, b)
            tot += float((np.exp(a) * (a - c)).sum())
            n += a.shape[0]
    return tot / max(n, 1)


def fit_temperature(lp_sub, lz_subs: List, b_list: Optional[List] = None):
    from scipy.optimize import minimize_scalar

    C = lp_sub.shape[1]
    if b_list is None:
        b_list = [np.zeros(C)] * len(lz_subs)
    res = minimize_scalar(
        lambda lt: mean_kl_corrected(lp_sub, lz_subs, math.exp(lt), b_list),
        bounds=(math.log(0.1), math.log(10.0)),
        method="bounded",
        options={"xatol": 1e-4},
    )
    return float(math.exp(res.x))


def fit_oracle(lp_sub, lz_subs: List, Lp, Lz_list: List, bw_list: List):
    """
    variants {name: (T, b)} for one fit over the given cycles (one cycle = per-chip, all = pooled).
    Lp / Lz_list: half-A centred class means, bw_list: half-A p-weighted biases
    """
    Lz = np.mean(Lz_list, axis=0)
    b_of = lambda T: Lz / T - Lp
    T0 = fit_temperature(lp_sub, lz_subs)
    b0 = b_of(T0)
    T1 = fit_temperature(lp_sub, lz_subs, [b0] * len(lz_subs))
    return {
        "bias": (1.0, b_of(1.0)),
        "bias_pw": (1.0, np.mean(bw_list, axis=0)),
        "temp": (T0, np.zeros_like(Lp)),
        "bias_temp": (T1, b_of(T1)),
    }


def evaluate_variants(lp, lz, idx, variants: Dict):
    """mean KL(p||z'), argmax agreement and frame argmax on the frames idx for every (T, b) variant"""
    n = idx.shape[0]
    out = {k: {"kl": 0.0, "agree": 0, "argmax": np.empty(n, dtype=np.int64)} for k in variants}
    for s in range(0, n, CHUNK):
        sl = idx[s : s + CHUNK]
        a = lp[sl].astype(np.float64)
        p = np.exp(a)
        am_p = a.argmax(axis=1)
        b64 = lz[sl].astype(np.float64)
        for k, (T, b) in variants.items():
            c = corrected_logprobs(b64, T, b)
            am = c.argmax(axis=1)
            out[k]["kl"] += float((p * (a - c)).sum())
            out[k]["agree"] += int((am == am_p).sum())
            out[k]["argmax"][s : s + CHUNK] = am
    for k in out:
        out[k]["kl"] /= max(n, 1)
        out[k]["agree"] /= max(n, 1)
    return out


# ---------------------------------------------------------------- small utilities


def _corr(a, b):
    a = np.asarray(a, dtype=np.float64) - np.mean(a)
    b = np.asarray(b, dtype=np.float64) - np.mean(b)
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else None


def _natural_key(s: str):
    import re

    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _plain(x):
    """json-safe plain python types (NaN -> None)"""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return None if (math.isnan(x) or math.isinf(x)) else x
    return x


# ---------------------------------------------------------------- analysis driver


def analyse_dumps(
    digital_dump: str,
    device_dumps: Dict[str, str],
    readout_off_dumps: Optional[Dict[str, str]] = None,
    ideal_dumps: Optional[Dict[str, str]] = None,
    prior_file: Optional[str] = None,
    reference_corpus: Optional[str] = None,
    vocab: Optional[str] = None,
    blank_index: int = 184,
    fit_frames: int = FIT_FRAMES,
    log=print,
):
    """loads all dumps (one system at a time) and computes sections A-F; returns (stats, arrays)"""
    cycles = sorted(device_dumps, key=_natural_key)
    if readout_off_dumps and set(readout_off_dumps) != set(cycles):
        raise ValueError(f"readout_off_dumps keys {sorted(readout_off_dumps)} != device keys {cycles}")
    ideal_keys = sorted(ideal_dumps or {}, key=_natural_key)
    K = len(cycles)

    all_paths = {"digital": digital_dump}
    all_paths.update({f"device {k}": p for k, p in device_dumps.items()})
    all_paths.update({f"readout-off {k}": p for k, p in (readout_off_dumps or {}).items()})
    all_paths.update({f"ideal {k}": p for k, p in (ideal_dumps or {}).items()})
    common, n_trimmed = common_lengths(all_paths)
    # lp, tags, lens = load_digital(digital_dump)  # before 2026-10-08
    lp, tags, lens = load_digital(digital_dump, common)
    log(f"{n_trimmed} seqs trimmed to the common length (batch-dependent last frame)")
    F, C = lp.shape
    if not 0 <= blank_index < C:
        raise ValueError(f"blank_index {blank_index} outside {C} classes")
    uid = utt_ids(lens)
    log(f"digital: {len(tags)} seqs, {F} frames, {C} classes; device cycles {cycles}")
    dig = digital_frame_info(lp, blank_index)

    train_prior = None
    if prior_file is not None:
        train_prior = np.loadtxt(prior_file, dtype=np.float64).reshape(-1)
        if train_prior.shape[0] != C:
            raise ValueError(f"prior_file has {train_prior.shape[0]} values, expected {C}")

    labels = read_vocab_labels(vocab) if (vocab is not None and reference_corpus is not None) else None
    refs = load_references(reference_corpus, tags) if labels is not None else None

    # half split: sorted tags, even index = A (fit), odd = B (eval)
    half_a = np.arange(len(tags)) % 2 == 0
    frame_a = half_a[uid]
    idx_a, idx_b = np.nonzero(frame_a)[0], np.nonzero(~frame_a)[0]
    step = max(1, int(math.ceil(idx_a.shape[0] / max(fit_frames, 1))))
    idx_a_sub = idx_a[::step]
    lens_b = lens[~half_a]
    lp_sub = lp[idx_a_sub]
    Lp = centred_class_mean(lp, idx_a)

    stats = {
        "n_seqs": int(len(tags)),
        "n_seqs_trimmed_to_common_length": int(n_trimmed),
        "n_frames": int(F),
        "n_classes": int(C),
        "blank_index": int(blank_index),
        "cycles": cycles,
        "ideal_keys": ideal_keys,
        "frame_level": {},
        "margin": {"bins": margin_labels(), "digital_share": None, "systems": {}},
    }
    arrays = {"per_class": {}, "per_utt": {}, "kl_frames": {}}
    pc = arrays["per_class"]
    pu = arrays["per_utt"]
    stats["margin"]["digital_share"] = margin_flip(dig["margin"], dig["argmax"], dig["argmax"])["share"]
    pc["logprior_digital"] = np.log(dig["sum_p"] / F)
    if train_prior is not None:
        pc["train_prior"] = train_prior
    pu["n_frames"] = lens.astype(np.int64)
    pu["labels_digital"] = emitted_labels(dig["argmax"], lens, blank_index, uid)

    def run_system(name, lz, s1_acc=None):
        fs = frame_stats(lp, lz, s1_acc)
        stats["frame_level"][name] = summarize_system(fs, dig, blank_index)
        stats["margin"]["systems"][name] = margin_flip(dig["margin"], dig["argmax"], fs["argmax"])
        arrays["kl_frames"][name] = fs["kl_pz"].astype(np.float32)
        info = {
            "b_raw": fs["sum_delta"] / F,
            "b_centred": fs["sum_dc"] / F,
            "b_pw": fs["sum_pdh"] / np.maximum(dig["sum_p"], 1e-300),
            "logprior": np.log(fs["sum_z"] / F),
            "sq_dc": fs["sq_dc"],
            "sq_pw": fs["sq_pw"],
            "utt_kl": utt_mean(fs["kl_pz"], lens, uid),
            "utt_flip": utt_mean((fs["argmax"] != dig["argmax"]).astype(np.float64), lens, uid),
            "utt_labels": emitted_labels(fs["argmax"], lens, blank_index, uid),
        }
        log(f"{name}: mean KL(p||z) {stats['frame_level'][name]['all']['kl_pz']['mean']:.4f}")
        return info

    # pass 1: noisy device cycles (A, B, C, F, decomposition sums, half-A fit data)
    s1 = np.zeros((F, C), dtype=np.float32) if K >= 2 else None
    dev = {}
    fit = {"lz_sub": {}, "Lz": {}, "bw": {}, "reg": {}}
    for k in cycles:
        lz = load_aligned(device_dumps[k], tags, lens, f"device {k}", C)
        dev[k] = run_system(f"device/{k}", lz, s1)
        fit["lz_sub"][k] = lz[idx_a_sub]
        fit["Lz"][k] = centred_class_mean(lz, idx_a)
        fit["bw"][k] = pw_class_bias(lp, lz, idx_a)
        fit["reg"][k] = scale_regression_stats(lp, lz, idx_a)
        del lz
    sys_sq = systematic_sums(s1, K, lp) if s1 is not None else (None, None)
    del s1

    # oracle fits: per chip and pooled
    log("fitting oracle corrections")
    fits = {"per_chip": {}, "pooled": None}
    for k in cycles:
        fits["per_chip"][k] = fit_oracle(lp_sub, [fit["lz_sub"][k]], Lp, [fit["Lz"][k]], [fit["bw"][k]])
    fits["pooled"] = fit_oracle(
        lp_sub, [fit["lz_sub"][k] for k in cycles], Lp, [fit["Lz"][k] for k in cycles], [fit["bw"][k] for k in cycles]
    )
    reg = {f: {k: regression_slope([fit["reg"][k][f]]) for k in cycles} for f in ("unweighted", "pweighted")}
    for f in reg:
        reg[f]["pooled"] = regression_slope([fit["reg"][k][f] for k in cycles])
    del fit, lp_sub

    # pass 2: half-B evaluation, readout-off systems, readout power
    oracle_eval = {}
    hyps = {}
    off = {}
    s1_off = np.zeros((F, C), dtype=np.float32) if (readout_off_dumps and K >= 2) else None
    readout = []
    for k in cycles:
        lz = load_aligned(device_dumps[k], tags, lens, f"device {k}", C)
        variants = {"none": (1.0, np.zeros(C))}
        for scope in ("per_chip", "pooled"):
            v = fits["per_chip"][k] if scope == "per_chip" else fits["pooled"]
            for name, tb in v.items():
                variants[f"{scope}/{name}"] = tb
        ev = evaluate_variants(lp, lz, idx_b, variants)
        oracle_eval[k] = {n: {"kl": e["kl"], "agree": e["agree"]} for n, e in ev.items()}
        if labels is not None:
            hyps[k] = {n: greedy_texts(e["argmax"], lens_b, labels) for n, e in ev.items()}
        del ev
        if readout_off_dumps:
            lzo = load_aligned(readout_off_dumps[k], tags, lens, f"readout-off {k}", C)
            off[k] = run_system(f"readout_off/{k}", lzo, s1_off)
            readout.append(readout_sums(lp, lz, lzo))
            del lzo
        del lz
    sys_sq_off = systematic_sums(s1_off, K, lp) if s1_off is not None else (None, None)
    del s1_off

    ideal = {}
    for key in ideal_keys:
        lz = load_aligned(ideal_dumps[key], tags, lens, f"ideal {key}", C)
        ideal[key] = run_system(f"ideal/{key}", lz)
        del lz

    # group means (A, B)
    groups = {"device": [f"device/{k}" for k in cycles]}
    if off:
        groups["readout_off"] = [f"readout_off/{k}" for k in cycles]
    for key in ideal_keys:
        groups[f"ideal_{key}"] = [f"ideal/{key}"]
    stats["groups"] = groups
    stats["frame_level_groups"] = {g: mean_nested([stats["frame_level"][s] for s in m]) for g, m in groups.items()}
    stats["margin"]["groups"] = {
        g: mean_nested([stats["margin"]["systems"][s]["flip_rate"] for s in m]) for g, m in groups.items()
    }

    # C: per-class shift
    b_raw = np.stack([dev[k]["b_raw"] for k in cycles])
    b_cent = np.stack([dev[k]["b_centred"] for k in cycles])
    b_pw = np.stack([dev[k]["b_pw"] for k in cycles])
    lpr_dev = np.stack([dev[k]["logprior"] for k in cycles])
    lpr_dev_mean = np.log(np.mean(np.exp(lpr_dev), axis=0))
    pc.update(
        {
            "b_raw": b_raw,
            "b_centred": b_cent,
            "b_pw": b_pw,
            "b_raw_mean": b_raw.mean(axis=0),
            "b_centred_mean": b_cent.mean(axis=0),
            "b_pw_mean": b_pw.mean(axis=0),
            "logprior_device": lpr_dev,
            "logprior_device_mean": lpr_dev_mean,
            "logprior_diff": lpr_dev_mean - pc["logprior_digital"],
        }
    )
    if off:
        pc["b_centred_readout_off"] = np.stack([off[k]["b_centred"] for k in cycles])
        pc["logprior_readout_off"] = np.stack([off[k]["logprior"] for k in cycles])
    for key in ideal_keys:
        pc[f"b_centred_ideal_{key}"] = ideal[key]["b_centred"]
        pc[f"logprior_ideal_{key}"] = ideal[key]["logprior"]
    nb = np.arange(C) != blank_index
    bm = pc["b_centred_mean"]
    cls = {
        "b_raw_blank": float(pc["b_raw_mean"][blank_index]),
        "b_centred_blank": float(bm[blank_index]),
        "b_centred_labels_rms": float(np.sqrt(np.mean(bm[nb] ** 2))),
        "b_centred_labels_maxabs": float(np.abs(bm[nb]).max()),
        "b_pw_blank": float(pc["b_pw_mean"][blank_index]),
        "b_pw_labels_rms": float(np.sqrt(np.mean(pc["b_pw_mean"][nb] ** 2))),
        "b_centred_per_cycle_corr": [_corr(b_cent[i], b_cent[j]) for i in range(K) for j in range(i + 1, K)],
        "logprior_diff_blank": float(pc["logprior_diff"][blank_index]),
        "logprior_diff_labels_rms": float(np.sqrt(np.mean(pc["logprior_diff"][nb] ** 2))),
        "corr_logprior_diff_vs_b": _corr(pc["logprior_diff"], bm),
        "corr_logprior_diff_vs_b_labels": _corr(pc["logprior_diff"][nb], bm[nb]),
        "top_labels_by_abs_b": [int(i) for i in np.argsort(-np.abs(bm * nb))[:10]],
    }
    if train_prior is not None:
        for nm, v in (("digital", pc["logprior_digital"]), ("device", lpr_dev_mean)):
            d = v - train_prior
            cls[f"{nm}_vs_train_prior_blank"] = float(d[blank_index])
            cls[f"{nm}_vs_train_prior_labels_rms"] = float(np.sqrt(np.mean((d[nb] - d[nb].mean()) ** 2)))
            cls[f"corr_{nm}_vs_train_prior_with_b"] = _corr(d, bm)
    stats["per_class"] = cls

    # D: decomposition
    dec = {
        "noisy": decompose(
            [dev[k]["sq_dc"] for k in cycles], [dev[k]["sq_pw"] for k in cycles], sys_sq[0], sys_sq[1], b_cent, b_pw, dig["sum_p"], F
        )
    }
    if off:
        dec["readout_off"] = decompose(
            [off[k]["sq_dc"] for k in cycles],
            [off[k]["sq_pw"] for k in cycles],
            sys_sq_off[0],
            sys_sq_off[1],
            np.stack([off[k]["b_centred"] for k in cycles]),
            np.stack([off[k]["b_pw"] for k in cycles]),
            dig["sum_p"],
            F,
        )
        dec["readout"] = {
            "centred": float(np.mean([r[0] for r in readout])) / (F * C),
            "pweighted": float(np.mean([r[1] for r in readout])) / F,
        }
    for key in ideal_keys:
        dec[f"ideal_{key}"] = {"centred": ideal[key]["sq_dc"] / (F * C), "pweighted": ideal[key]["sq_pw"] / F}
    dec["shares"] = share_table(dec, ideal_keys)
    stats["decomposition"] = dec

    # E: oracle
    orc = {"split": {"n_seqs_a": int(half_a.sum()), "n_seqs_b": int((~half_a).sum()), "n_frames_a": int(idx_a.shape[0]),
                     "n_frames_b": int(idx_b.shape[0]), "fit_subsample_step": step}}
    orc["fits"] = {
        "per_chip": {k: {n: {"T": t, "device_temperature": 1.0 / t} for n, (t, _) in v.items()} for k, v in fits["per_chip"].items()},
        "pooled": {n: {"T": t, "device_temperature": 1.0 / t} for n, (t, _) in fits["pooled"].items()},
    }
    orc["ls_scale"] = {f: {k: {"slope": v, "device_temperature": (1.0 / v) if v else None} for k, v in d.items()} for f, d in reg.items()}
    orc["eval_b"] = oracle_eval
    orc["eval_b_mean"] = {n: {m: float(np.mean([oracle_eval[k][n][m] for k in cycles])) for m in ("kl", "agree")} for n in oracle_eval[cycles[0]]}
    for k in cycles:
        for n, (t, b) in fits["per_chip"][k].items():
            pc[f"oracle_b_{n}_{k}"] = b
    for n, (t, b) in fits["pooled"].items():
        pc[f"oracle_b_{n}_pooled"] = b
    if labels is not None:
        refs_b = [r for r, h in zip(refs, half_a) if not h]
        lp_b_am = dig["argmax"][idx_b]
        wer = {"digital": word_error_rate(refs_b, greedy_texts(lp_b_am, lens_b, labels))}
        wer["device"] = {k: {n: word_error_rate(refs_b, h) for n, h in hyps[k].items()} for k in cycles}
        wer["device_mean"] = {n: float(np.mean([wer["device"][k][n]["wer"] for k in cycles])) for n in hyps[cycles[0]]}
        orc["wer_b"] = wer
        refs_all = refs
        stats["wer_full_digital"] = word_error_rate(refs_all, greedy_texts(dig["argmax"], lens, labels))
    stats["oracle"] = orc
    stats["labels"] = labels

    # F: per utterance
    for k in cycles:
        pu[f"kl_{k}"] = dev[k]["utt_kl"]
    pu["kl_device_mean"] = np.mean([dev[k]["utt_kl"] for k in cycles], axis=0)
    pu["flip_device_mean"] = np.mean([dev[k]["utt_flip"] for k in cycles], axis=0)
    pu["labels_device_mean"] = np.mean([dev[k]["utt_labels"] for k in cycles], axis=0)
    if off:
        pu["kl_readout_off_mean"] = np.mean([off[k]["utt_kl"] for k in cycles], axis=0)
        pu["flip_readout_off_mean"] = np.mean([off[k]["utt_flip"] for k in cycles], axis=0)
        pu["labels_readout_off_mean"] = np.mean([off[k]["utt_labels"] for k in cycles], axis=0)
    for key in ideal_keys:
        pu[f"kl_ideal_{key}"] = ideal[key]["utt_kl"]
        pu[f"flip_ideal_{key}"] = ideal[key]["utt_flip"]
        pu[f"labels_ideal_{key}"] = ideal[key]["utt_labels"]
    arrays["seq_tags"] = tags
    return stats, arrays


def share_table(dec, ideal_keys):
    """rows of the 'share of total perturbation power' table: (name, {form: (power, share)})"""
    rows = []
    noisy = dec["noisy"]

    def row(name, getter):
        cells = {}
        for form in ("centred", "pweighted"):
            tot = noisy[form]["total"]
            v = getter(form)
            cells[form] = [v, (100.0 * v / tot) if (v is not None and tot > 0) else None]
        rows.append([name, cells])

    row("total (device, all cycles)", lambda f: noisy[f]["total"])
    row("per-class bias (systematic)", lambda f: noisy[f]["per_class_bias"])
    row("input-dependent systematic", lambda f: noisy[f]["input_dependent_systematic"])
    row("across-chip variance (programming + readout)", lambda f: noisy[f]["across_chip_variance"])
    if "readout_off" in dec:
        ro = dec["readout_off"]
        row("  chip-specific programming (readout-off)", lambda f: ro[f]["across_chip_variance"])
        row("    of which per-class offset", lambda f: ro[f]["chip_per_class_offset"])
        row("  readout noise (noisy - off)", lambda f: dec["readout"][f])
        row(
            "  residual (cross terms)",
            lambda f: None
            if noisy[f]["across_chip_variance"] is None or ro[f]["across_chip_variance"] is None
            else noisy[f]["across_chip_variance"] - ro[f]["across_chip_variance"] - dec["readout"][f],
        )
        row("  systematic shift caused by readout", lambda f: None if noisy[f]["systematic"] is None else noisy[f]["systematic"] - ro[f]["systematic"])
    else:
        row("  of which chip per-class offset (+readout/frames)", lambda f: noisy[f]["chip_per_class_offset"])
    for key in ideal_keys:
        row(f"reference: ideal-{key} (total power)", lambda f, key=key: dec[f"ideal_{key}"][f])
    return rows


# ---------------------------------------------------------------- report writing


def _fmt(v, nd=4):
    if v is None:
        return "n/a"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, float) and v != 0 and (abs(v) < 10 ** (-nd) or abs(v) >= 1e5):
        return f"{v:.3e}"
    return f"{v:.{nd}f}"


def format_table(header: List[str], rows: List[List], first_left: bool = True) -> str:
    cells = [[str(h) for h in header]] + [[c if isinstance(c, str) else _fmt(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    lines = []
    for n, r in enumerate(cells):
        parts = [r[i].ljust(widths[i]) if (i == 0 and first_left) else r[i].rjust(widths[i]) for i in range(len(r))]
        lines.append("  ".join(parts).rstrip())
        if n == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def build_report(stats, inputs: Dict) -> str:
    out = []
    w = out.append
    w("Posterior comparison: digital vs simulated memristor device")
    w("=" * 60)
    for k, v in inputs.items():
        w(f"{k}: {v}")
    w(f"sequences {stats['n_seqs']}, frames {stats['n_frames']}, classes {stats['n_classes']}, blank {stats['blank_index']}")
    w(f"device cycles: {', '.join(stats['cycles'])}; groups: {', '.join(stats['groups'])}")
    w("")

    w("A. Frame-level divergence against digital (KL in nats; rates are fractions of frames)")
    names = list(stats["frame_level"]) + [f"<{g} mean>" for g in stats["frame_level_groups"]]
    lookup = dict(stats["frame_level"])
    lookup.update({f"<{g} mean>": v for g, v in stats["frame_level_groups"].items()})
    for subset, title in (("all", "all frames"), ("digital_label", "digital argmax = label"), ("digital_blank", "digital argmax = blank")):
        w(f"\n  [{title}]")
        hdr = ["system", "n", "KL(p|z)", "med", "p90", "p99", "KL(z|p)", "JS", "H(p)", "H(z)", "maxp(p)", "maxp(z)",
               "agree", "b->l", "l->b", "l->l'", "blank(p)", "blank(z)"]
        rows = []
        for n in names:
            s = lookup[n][subset]
            rows.append([n, s["n_frames"], s["kl_pz"]["mean"], s["kl_pz"]["median"], s["kl_pz"]["p90"], s["kl_pz"]["p99"],
                         s["kl_zp"]["mean"], s["js"]["mean"], s["entropy_digital"], s["entropy_system"], s["maxprob_digital"],
                         s["maxprob_system"], s["argmax_agreement"], s["blank_to_label"], s["label_to_blank"],
                         s["label_to_other_label"], s["blank_frac_digital"], s["blank_frac_system"]])
        w(format_table(hdr, rows))
    w("")

    w("B. Argmax flip rate vs digital margin (top1 - top2 log-prob), group means over cycles")
    m = stats["margin"]
    hdr = ["margin bin", "frame share"] + list(m["groups"])
    rows = [[b, m["digital_share"][i]] + [m["groups"][g][i] for g in m["groups"]] for i, b in enumerate(m["bins"])]
    w(format_table(hdr, rows))
    w("")

    w("C. Per-class shift (b = frame mean of delta = lz - lp; centred = per-frame centred delta; pw = p-weighted)")
    c = stats["per_class"]
    for k in c:
        if k == "top_labels_by_abs_b":
            lab = stats.get("labels")
            v = [f"{i}:{lab[i]}" if lab and i < len(lab) else str(i) for i in c[k]]
            w(f"  {k}: {', '.join(v)}")
        elif isinstance(c[k], list):
            w(f"  {k}: {', '.join(_fmt(x) for x in c[k]) or 'n/a'}")
        else:
            w(f"  {k}: {_fmt(c[k])}")
    w("  (logprior = log of frame-averaged probability; logprior_diff = device mean - digital; vectors in per_class.npz)")
    w("")

    w("D. Decomposition of the perturbation power (estimators: module docstring)")
    w("  centred   = mean over frames and classes of the per-frame centred delta^2 (nats^2 per class)")
    w("  pweighted = mean over frames of the digital-probability-weighted variance of delta (nats^2)")
    w("  bias/systematic use the unbiased K-cycle correction; n/a where K < 2 or inputs are missing")
    hdr = ["component", "centred", "share %", "pweighted", "share %"]
    rows = [[n, cells["centred"][0], cells["centred"][1], cells["pweighted"][0], cells["pweighted"][1]] for n, cells in stats["decomposition"]["shares"]]
    w(format_table(hdr, rows))
    if "readout_off" in stats["decomposition"]:
        w("\n  readout-off dumps alone (clean programming split):")
        ro = stats["decomposition"]["readout_off"]
        keys = ["total", "per_class_bias", "input_dependent_systematic", "across_chip_variance", "chip_per_class_offset"]
        w(format_table(["component", "centred", "pweighted"], [[k, ro["centred"][k], ro["pweighted"][k]] for k in keys]))
    w("")

    w("E. Oracle corrections, fit on half A, evaluated on half B (z' = softmax(lz / T - b))")
    o = stats["oracle"]
    w(f"  split: {o['split']}")
    w("  fitted T (correction exponent 1/T; device temperature = 1/T):")
    rows = [[f"per-chip {k}"] + [o["fits"]["per_chip"][k][n]["T"] for n in ("temp", "bias_temp")] for k in o["fits"]["per_chip"]]
    rows.append(["pooled"] + [o["fits"]["pooled"][n]["T"] for n in ("temp", "bias_temp")])
    w(format_table(["fit", "T temp", "T bias_temp"], rows))
    w("  least-squares scale (slope of centred lz on centred lp, per-class intercepts, half A; device temperature = 1/slope):")
    ls = o["ls_scale"]
    w(format_table(["fit", "slope", "slope pw"], [[k, ls["unweighted"][k]["slope"], ls["pweighted"][k]["slope"]] for k in ls["unweighted"]]))
    hdr =["variant", "KL(p|z') mean", "agree mean"] + [f"KL {k}" for k in stats["cycles"]]
    has_wer = "wer_b" in o
    if has_wer:
        hdr += ["WER mean"]
    rows = []
    for n, v in o["eval_b_mean"].items():
        r = [n, v["kl"], v["agree"]] + [o["eval_b"][k][n]["kl"] for k in stats["cycles"]]
        if has_wer:
            r.append(o["wer_b"]["device_mean"][n])
        rows.append(r)
    w(format_table(hdr, rows))
    if has_wer:
        w(f"  digital greedy WER on half B: {o['wer_b']['digital']['wer']:.2f} "
          f"({o['wer_b']['digital']['errors']}/{o['wer_b']['digital']['words']}); full set: {stats['wer_full_digital']['wer']:.2f}")
    else:
        w("  WER: n/a (no reference corpus / vocab given)")
    w("")
    w("F. Per-utterance numbers: per_utt.csv")
    return "\n".join(out) + "\n"


def write_per_utt(path: str, tags, pu: Dict):
    cols = list(pu)
    with open(path, "wt", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["seq_tag"] + cols)
        for i, t in enumerate(tags):
            wr.writerow([t] + [(f"{pu[c][i]:.6g}" if np.issubdtype(np.asarray(pu[c]).dtype, np.floating) else int(pu[c][i])) for c in cols])


# ---------------------------------------------------------------- plots


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK3)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def _group_color(g, i):
    return GROUP_COLORS.get(g, EXTRA_COLORS[i % len(EXTRA_COLORS)])


def write_plots(stats, arrays, plot_dir: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(plot_dir, exist_ok=True)
    groups = stats["groups"]

    def save(fig, name):
        fig.patch.set_facecolor(SURFACE)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, name), dpi=150, facecolor=SURFACE)
        plt.close(fig)

    # KL histogram
    fig, ax = plt.subplots(figsize=(8, 4.5))
    allkl = np.concatenate([arrays["kl_frames"][s] for m in groups.values() for s in m])
    hi = max(float(allkl.max()), 1e-4) if allkl.size else 1.0
    edges = np.logspace(-6, math.log10(hi) + 0.05, 61)
    for i, (g, members) in enumerate(groups.items()):
        x = np.clip(np.concatenate([arrays["kl_frames"][s] for s in members]), edges[0], edges[-1])
        h, _ = np.histogram(x, bins=edges)
        ax.step(edges[:-1], h / max(h.sum(), 1), where="post", color=_group_color(g, i), linewidth=2, label=g)
    ax.set_xscale("log")
    ax.set_xlabel("per-frame KL(p || z) [nats], values below 1e-6 in the first bin")
    ax.set_ylabel("fraction of frames")
    ax.set_title("Per-frame divergence from the digital posteriors", loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    save(fig, "kl_hist.png")

    # margin flip
    m = stats["margin"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(m["bins"]))
    for i, (g, rates) in enumerate(m["groups"].items()):
        y = np.array([np.nan if r is None else 100.0 * r for r in rates])
        ax.plot(x, y, color=_group_color(g, i), linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=g)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n{100 * s:.1f}%" for b, s in zip(m["bins"], m["digital_share"])], fontsize=8)
    ax.set_xlabel("digital margin top1 - top2 [nats] (share of frames below)")
    ax.set_ylabel("argmax flip rate [%]")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylim(0, 100)
    ax.set_title("Argmax flip rate per digital-margin bin (mean over cycles)", loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    save(fig, "margin_flip.png")

    # class bias
    pc = arrays["per_class"]
    blank = stats["blank_index"]
    prior = pc.get("train_prior", pc["logprior_digital"])
    order = np.argsort(-prior)
    bmean = pc["b_centred_mean"][order]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    xx = np.arange(len(order))
    ax.bar(xx, bmean, width=0.8, color=GROUP_COLORS["device"], label="mean over cycles")
    if pc["b_centred"].shape[0] > 1:
        for i in range(pc["b_centred"].shape[0]):
            ax.plot(xx, pc["b_centred"][i][order], linestyle="none", marker=".", markersize=3, color=INK3,
                    label="single cycle" if i == 0 else None)
    pos = int(np.nonzero(order == blank)[0][0])
    ax.annotate("blank", xy=(pos, bmean[pos]), xytext=(pos + 6, bmean[pos]), color=INK, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 1})
    ax.axhline(0, color=INK3, linewidth=1)
    ax.set_xlabel("class, sorted by " + ("training prior" if "train_prior" in pc else "digital posterior prior") + " (frequent left)")
    ax.set_ylabel("per-class bias b_c [nats]\n(per-frame centred delta)")
    ax.set_title("Per-class shift of the device log-probs", loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    save(fig, "class_bias.png")

    # decomposition
    rows = [r for r in stats["decomposition"]["shares"][1:] if not r[0].strip().startswith("of which")]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(rows) + 1.6))
    yy = np.arange(len(rows))
    hgt = 0.38
    for j, (form, col) in enumerate((("centred", GROUP_COLORS["device"]), ("pweighted", GROUP_COLORS["readout_off"]))):
        vals = np.array([np.nan if r[1][form][1] is None else r[1][form][1] for r in rows])
        ax.barh(yy + (j - 0.5) * (hgt + 0.02), np.nan_to_num(vals), height=hgt, color=col, label=form)
        for y, v in zip(yy, vals):
            ax.text(0 if np.isnan(v) else max(v, 0), y + (j - 0.5) * (hgt + 0.02), " n/a" if np.isnan(v) else f" {v:.1f}",
                    va="center", fontsize=8, color=INK2)
    ax.set_yticks(yy)
    ax.set_yticklabels([r[0].strip() for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color=INK3, linewidth=1)
    ax.set_xlabel("share of total device perturbation power [%]")
    ax.set_title("Where the perturbation power sits", loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")
    save(fig, "decomposition.png")

    # oracle
    o = stats["oracle"]
    variants = ["bias", "bias_pw", "temp", "bias_temp"]
    has_wer = "wer_b" in o
    fig, axes = plt.subplots(1, 2 if has_wer else 1, figsize=(12 if has_wer else 7, 4), squeeze=False)
    panels = [("kl", "mean KL(p || z') on half B [nats]", lambda n: o["eval_b_mean"][n]["kl"],
               o["eval_b_mean"]["none"]["kl"])]
    if has_wer:
        panels.append(("wer", "greedy WER on half B [%]", lambda n: o["wer_b"]["device_mean"][n], o["wer_b"]["device_mean"]["none"]))
    for ax, (key, xlabel, get, before) in zip(axes[0], panels):
        yy = np.arange(len(variants))
        for j, (scope, col) in enumerate((("per_chip", GROUP_COLORS["device"]), ("pooled", GROUP_COLORS["readout_off"]))):
            vals = [get(f"{scope}/{v}") for v in variants]
            ax.barh(yy + (j - 0.5) * 0.4, vals, height=0.38, color=col, label=scope.replace("_", "-"))
        ax.axvline(before, color=INK, linewidth=1.5, linestyle="--", label="uncorrected")
        if key == "wer":
            ax.axvline(o["wer_b"]["digital"]["wer"], color=INK3, linewidth=1.5, linestyle=":", label="digital")
        ax.set_yticks(yy)
        ax.set_yticklabels(variants)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        _style(ax)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    axes[0][0].set_title("Oracle corrections (fit half A, mean over cycles)", loc="left", fontsize=11)
    save(fig, "oracle.png")


def write_outputs(stats, arrays, inputs, report_path, stats_path, per_class_path, per_utt_path, plot_dir):
    with open(report_path, "wt") as f:
        f.write(build_report(stats, inputs))
    js = dict(stats)
    js["inputs"] = inputs
    js["decomposition"] = dict(stats["decomposition"])
    js["decomposition"]["shares"] = {
        n.strip(): {f: {"power": c[f][0], "share_percent": c[f][1]} for f in c} for n, c in stats["decomposition"]["shares"]
    }
    js.pop("labels", None)
    with open(stats_path, "wt") as f:
        json.dump(_plain(js), f, indent=1)
    np.savez(per_class_path, **{k: np.asarray(v) for k, v in arrays["per_class"].items()})
    write_per_utt(per_utt_path, arrays["seq_tags"], arrays["per_utt"])
    write_plots(stats, arrays, plot_dir)


# ---------------------------------------------------------------- sisyphus job


class ComparePosteriorDumpsJob(Job):
    """
    Compares per-frame CTC log-prob dumps of the digital model with device dumps (one per cycle = chip),
    optional readout-off and ideal-programming dumps: divergences, margin flips, per-class shift,
    systematic / chip-specific / readout decomposition and oracle inverse corrections.
    Formulas: module docstring of posterior_compare.py.
    """

    def __init__(
        self,
        digital_dump: tk.Path,
        device_dumps: Dict[str, tk.Path],
        readout_off_dumps: Optional[Dict[str, tk.Path]] = None,
        ideal_dumps: Optional[Dict[str, tk.Path]] = None,
        prior_file: Optional[tk.Path] = None,
        reference_corpus: Optional[tk.Path] = None,
        vocab: Optional[tk.Path] = None,
        blank_index: int = 184,
    ):
        """
        :param digital_dump: npz with logprobs [sum_T, C] float16, seq_lens [N], seq_tags [N]
        :param device_dumps: cycle name -> device dump (with readout noise)
        :param readout_off_dumps: same chips (same keys) with readout noise disabled
        :param ideal_dumps: ideal programming, keys e.g. "legacy" (readout on) and "off"
        :param prior_file: text file with C log-prior values of the training data
        :param reference_corpus: bliss corpus for greedy WER (needs vocab too)
        :param vocab: RETURNN vocab file of the greedy decoder
        :param blank_index: CTC blank class
        """
        assert len(device_dumps) >= 1, "need at least one device dump"
        self.digital_dump = digital_dump
        self.device_dumps = device_dumps
        self.readout_off_dumps = readout_off_dumps
        self.ideal_dumps = ideal_dumps
        self.prior_file = prior_file
        self.reference_corpus = reference_corpus
        self.vocab = vocab
        self.blank_index = blank_index

        self.out_report = self.output_path("report.txt")
        self.out_stats = self.output_path("stats.json")
        self.out_per_class = self.output_path("per_class.npz")
        self.out_per_utt = self.output_path("per_utt.csv")
        self.out_plots = self.output_path("plots", directory=True)

        self.rqmt = {"cpu": 2, "mem": 24, "time": 2}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        p = lambda x: None if x is None else str(x)
        pd = lambda d: None if d is None else {k: str(v) for k, v in d.items()}
        inputs = {
            "digital": p(self.digital_dump),
            "device": pd(self.device_dumps),
            "readout_off": pd(self.readout_off_dumps),
            "ideal": pd(self.ideal_dumps),
            "prior_file": p(self.prior_file),
            "reference_corpus": p(self.reference_corpus),
            "vocab": p(self.vocab),
            "blank_index": self.blank_index,
        }
        stats, arrays = analyse_dumps(
            inputs["digital"],
            inputs["device"],
            inputs["readout_off"],
            inputs["ideal"],
            inputs["prior_file"],
            inputs["reference_corpus"],
            inputs["vocab"],
            self.blank_index,
        )
        write_outputs(
            stats,
            arrays,
            inputs,
            self.out_report.get_path(),
            self.out_stats.get_path(),
            self.out_per_class.get_path(),
            self.out_per_utt.get_path(),
            self.out_plots.get_path(),
        )

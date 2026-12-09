import csv
import json
import math
import os
import shutil
from collections import Counter
from typing import Dict, List, Optional, Tuple

from sisyphus import tk, Job, Task

# recipe imports must be at module level: inside run() the cwd is the job dir and "recipe/" is not found
from i6_core import util
from i6_core.lib import corpus


def align(ref: List[str], hyp: List[str]) -> List[Tuple[str, int, int]]:
    """
    Word-level Levenshtein alignment (cost 1 for sub/del/ins), pure Python.
    Backtrace from the end; on ties prefer match/sub, then deletion, then insertion.

    :return: ops ("C"|"S"|"D"|"I", ref_idx, hyp_idx) in sequence order; idx is -1 where not applicable
    """
    n, m = len(ref), len(hyp)
    prev = list(range(m + 1))
    rows = [prev]
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        r = ref[i - 1]
        for j in range(1, m + 1):
            v = prev[j - 1] + (r != hyp[j - 1])
            d = prev[j] + 1
            if d < v:
                v = d
            d = cur[j - 1] + 1
            if d < v:
                v = d
            cur[j] = v
        rows.append(cur)
        prev = cur
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        c = rows[i][j]
        if i > 0 and j > 0 and rows[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]) == c:
            ops.append(("C" if ref[i - 1] == hyp[j - 1] else "S", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and rows[i - 1][j] + 1 == c:
            ops.append(("D", i - 1, -1))
            i -= 1
        else:
            ops.append(("I", -1, j - 1))
            j -= 1
    ops.reverse()
    return ops


class Alignment:
    """
    Per reference position status ("C"/"S"/"D"), substituted hyp word (or None) and the inserted words.
    Insertions are attached to the reference position they precede: ins[k] holds the words inserted
    before ref word k, ins[len(ref)] the words inserted after the last reference word.
    """

    def __init__(self, ref: List[str], hyp: List[str]):
        self.n_ref = len(ref)
        self.status = [""] * len(ref)
        self.hyp_word: List[Optional[str]] = [None] * len(ref)
        self.ins: Dict[int, List[str]] = {}
        next_ref = 0
        for op, ri, hi in align(ref, hyp):
            if op == "I":
                self.ins.setdefault(next_ref, []).append(hyp[hi])
            else:
                self.status[ri] = op
                if op in ("C", "S"):
                    self.hyp_word[ri] = hyp[hi]
                next_ref = ri + 1
        c = Counter(self.status)
        self.n_c, self.n_s, self.n_d = c["C"], c["S"], c["D"]
        self.n_i = sum(len(v) for v in self.ins.values())

    @property
    def errors(self) -> int:
        return self.n_s + self.n_d + self.n_i


def _f(x) -> float:
    return float(x)


def _mean_std(vals) -> Tuple[float, float]:
    a = [float(v) for v in vals]
    if not a:
        return 0.0, 0.0
    mean = sum(a) / len(a)
    if len(a) < 2:
        return mean, 0.0
    return mean, math.sqrt(sum((v - mean) ** 2 for v in a) / (len(a) - 1))


def _sys_counts(als: List[Alignment]) -> Dict[str, float]:
    n = sum(a.n_ref for a in als)
    c, s, d, i = (sum(getattr(a, k) for a in als) for k in ("n_c", "n_s", "n_d", "n_i"))
    out = {"n_ref": n, "correct": c, "sub": s, "del": d, "ins": i, "errors": s + d + i}
    for k in ("correct", "sub", "del", "ins", "errors"):
        out["pct_" + k] = 100.0 * out[k] / max(n, 1)
    out["wer"] = out["pct_errors"]
    return {k: (int(v) if isinstance(v, int) else float(v)) for k, v in out.items()}


def _table(headers: List[str], rows: List[List], first_left: bool = True) -> str:
    rows = [[str(c) for c in r] for r in rows]
    w = [max(len(h), *(len(r[k]) for r in rows)) if rows else len(h) for k, h in enumerate(headers)]
    fmt = lambda r: "  ".join(c.ljust(w[k]) if (k == 0 and first_left) else c.rjust(w[k]) for k, c in enumerate(r))
    return "\n".join([fmt(headers), "  ".join("-" * x for x in w)] + [fmt(r) for r in rows])


def _len_class(w: str) -> str:
    n = len(w)
    return "1-2" if n <= 2 else "3-4" if n <= 4 else "5-7" if n <= 7 else "8+"


def _binom_pmf(n: int, p: float, k: int) -> float:
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


def _pearson(a: List[float], b: List[float]) -> float:
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    return cov / math.sqrt(va * vb) if va > 0 and vb > 0 else float("nan")


def compute_error_patterns(
    ref: Dict[str, str],
    digital: Dict[str, str],
    device: Dict[str, Dict[str, str]],
    top_k: int = 40,
) -> Tuple[dict, List[dict], str]:
    """
    :param ref: seq_tag -> reference text
    :param digital: seq_tag -> digital hypothesis
    :param device: cycle label -> (seq_tag -> device hypothesis)
    :return: (stats dict, per-utterance rows, report text)
    """
    labels = list(device.keys())
    N = len(labels)
    for name, hyps in [("digital", digital)] + list(device.items()):
        missing = [t for t in ref if t not in hyps]
        assert not missing, f"{len(missing)} reference segments missing in {name}, e.g. {missing[:3]}"
    tags = list(ref.keys())
    U = len(tags)
    refw = [ref[t].split() for t in tags]
    n_words = sum(len(r) for r in refw)

    dig = [Alignment(refw[u], digital[t].split()) for u, t in enumerate(tags)]
    dev = {l: [Alignment(refw[u], device[l][t].split()) for u, t in enumerate(tags)] for l in labels}
    d2d = {l: [Alignment(digital[t].split(), device[l][t].split()) for t in tags] for l in labels}

    stats: dict = {"n_utts": U, "n_ref_words": n_words, "cycles": labels}
    report: List[str] = []
    P = report.append

    # 1. per-system counts and growth
    sysc = {"digital": _sys_counts(dig)}
    for l in labels:
        sysc[l] = _sys_counts(dev[l])
    stats["systems"] = sysc
    rows = []
    for name, c in sysc.items():
        rows.append([name] + [c[k] for k in ("correct", "sub", "del", "ins")] + [f"{c['pct_correct']:.2f}"]
                    + [f"{c['pct_' + k]:.2f}" for k in ("sub", "del", "ins")] + [f"{c['wer']:.2f}"])
    P(f"Utterances: {U}, reference words: {n_words}, device cycles: {N} ({', '.join(labels)})")
    P("")
    P("1. Error counts per system (reference vs hypothesis)")
    P(_table(["system", "corr", "sub", "del", "ins", "%corr", "%sub", "%del", "%ins", "WER"], rows))
    growth = {}
    grows = []
    for k in ("sub", "del", "ins", "errors"):
        dv = [sysc[l][k] for l in labels]
        dp = [sysc[l]["pct_" + k] for l in labels]
        m, s = _mean_std(dv)
        mp, sp = _mean_std(dp)
        base, basep = sysc["digital"][k], sysc["digital"]["pct_" + k]
        growth[k] = {
            "digital": base, "device_mean": _f(m), "device_std": _f(s),
            "abs_growth_mean": _f(m - base), "abs_growth_std": _f(s),
            "rel_growth_mean": _f((m - base) / max(base, 1)), "rel_growth_std": _f(s / max(base, 1)),
            "pct_digital": basep, "pct_device_mean": _f(mp), "pct_device_std": _f(sp), "pct_growth_mean": _f(mp - basep),
        }
        g = growth[k]
        grows.append([k, base, f"{m:.1f} +- {s:.1f}", f"{m - base:+.1f}", f"{100 * g['rel_growth_mean']:+.1f}%",
                      f"{basep:.2f}", f"{mp:.2f} +- {sp:.2f}", f"{mp - basep:+.2f}"])
    stats["growth"] = growth
    P("")
    P("Growth digital -> device (mean +- std over cycles; std ddof=1)")
    P(_table(["type", "digital", "device", "abs", "rel", "dig %", "dev %", "d pct-pts"], grows))

    # 2. joint outcome per reference position
    joint_keys = ["both_correct", "new_error_sub", "new_error_del", "fixed", "both_wrong_same", "both_wrong_diff"]
    joint_c = {l: Counter() for l in labels}
    ins_c = {l: Counter() for l in labels}
    for l in labels:
        for u in range(U):
            a, b = dig[u], dev[l][u]
            for i in range(a.n_ref):
                sa, sb = a.status[i], b.status[i]
                if sa == "C" and sb == "C":
                    joint_c[l]["both_correct"] += 1
                elif sa == "C":
                    joint_c[l]["new_error_sub" if sb == "S" else "new_error_del"] += 1
                elif sb == "C":
                    joint_c[l]["fixed"] += 1
                elif sa == sb and a.hyp_word[i] == b.hyp_word[i]:
                    joint_c[l]["both_wrong_same"] += 1  # both S with equal word, or both D
                else:
                    joint_c[l]["both_wrong_diff"] += 1
            for k in set(a.ins) | set(b.ins):
                ca, cb = Counter(a.ins.get(k, [])), Counter(b.ins.get(k, []))
                both = sum((ca & cb).values())
                ins_c[l]["both"] += both
                ins_c[l]["only_device"] += sum(cb.values()) - both
                ins_c[l]["only_digital"] += sum(ca.values()) - both
    joint = {}
    jrows = []
    for key in joint_keys:
        vals = [joint_c[l][key] for l in labels]
        m, s = _mean_std(vals)
        joint[key] = {"count_mean": _f(m), "count_std": _f(s), "pct_mean": _f(100 * m / n_words)}
        jrows.append([key, f"{m:.1f} +- {s:.1f}", f"{100 * m / n_words:.2f}"])
    insd = {}
    irows = []
    for key in ("both", "only_digital", "only_device"):
        m, s = _mean_std([ins_c[l][key] for l in labels])
        insd[key] = {"count_mean": _f(m), "count_std": _f(s)}
        irows.append([key, f"{m:.1f} +- {s:.1f}"])
    stats["joint"] = joint
    stats["insertions_joint"] = insd
    P("")
    P("2. Joint outcome per reference position, digital vs device (mean over cycles)")
    P("   both_wrong_same: both substitute with the same word, or both delete the word")
    P("   insertions are attached to the reference position they precede; counted per slot as multiset")
    P(_table(["outcome", "positions", "% of ref words"], jrows))
    P("")
    P("Inserted words (mean over cycles)")
    P(_table(["inserted in", "words"], irows))

    # 3. word-level lists over all cycles
    sub_pairs, del_words, ins_words = Counter(), Counter(), Counter()
    ref_text_counts = Counter(w for r in refw for w in r)
    rank = {w: r + 1 for r, (w, _) in enumerate(sorted(ref_text_counts.items(), key=lambda x: (-x[1], x[0])))}
    fc = lambda w: "top100" if rank[w] <= 100 else "100-1000" if rank[w] <= 1000 else "rest"
    len_new, len_occ, freq_new, freq_occ = Counter(), Counter(), Counter(), Counter()
    for w in (w for r in refw for w in r):
        len_occ[_len_class(w)] += N
        freq_occ[fc(w)] += N
    for l in labels:
        for u in range(U):
            a, b = dig[u], dev[l][u]
            for i in range(a.n_ref):
                if a.status[i] == "C" and b.status[i] != "C":
                    w = refw[u][i]
                    if b.status[i] == "S":
                        sub_pairs[(w, b.hyp_word[i])] += 1
                    else:
                        del_words[w] += 1
                    len_new[_len_class(w)] += 1
                    freq_new[fc(w)] += 1
            for k in set(a.ins) | set(b.ins):
                ins_words.update(Counter(b.ins.get(k, [])) - Counter(a.ins.get(k, [])))
    top = lambda c: [[w if isinstance(w, str) else f"{w[0]} -> {w[1]}", int(n)] for w, n in c.most_common(top_k)]
    stats["new_sub_pairs"] = top(sub_pairs)
    stats["new_deleted_words"] = top(del_words)
    stats["new_inserted_words"] = top(ins_words)
    stats["new_error_totals_all_cycles"] = {
        "sub": int(sum(sub_pairs.values())), "del": int(sum(del_words.values())), "ins": int(sum(ins_words.values())),
    }
    ex = {"by_word_length": {}, "by_ref_frequency": {}}
    for cls in ("1-2", "3-4", "5-7", "8+"):
        ex["by_word_length"][cls] = {"new_errors": int(len_new[cls]), "occurrences": int(len_occ[cls]),
                                     "rate_pct": _f(100 * len_new[cls] / max(len_occ[cls], 1))}
    for cls in ("top100", "100-1000", "rest"):
        ex["by_ref_frequency"][cls] = {"new_errors": int(freq_new[cls]), "occurrences": int(freq_occ[cls]),
                                       "rate_pct": _f(100 * freq_new[cls] / max(freq_occ[cls], 1))}
    stats["new_error_rates"] = ex
    P("")
    P(f"3. Word-level lists over all {N} cycles (top {top_k}); new = digital correct, device wrong")
    for title, key in (("New substitutions REF -> HYP", "new_sub_pairs"), ("Newly deleted words", "new_deleted_words"),
                       ("Newly inserted words", "new_inserted_words")):
        P("")
        P(title)
        P(_table(["word", "count"], stats[key]))
    P("")
    P("New-error rate = new errors (sub+del, all cycles) / reference occurrences (all cycles)")
    for title, key in (("By word length (chars)", "by_word_length"), ("By reference frequency rank", "by_ref_frequency")):
        P(title)
        P(_table(["class", "new errors", "occurrences", "rate %"],
                 [[c, v["new_errors"], v["occurrences"], f"{v['rate_pct']:.2f}"] for c, v in ex[key].items()]))

    # 4. per utterance
    new_pos = {l: set() for l in labels}
    for l in labels:
        for u in range(U):
            a, b = dig[u], dev[l][u]
            for i in range(a.n_ref):
                if a.status[i] == "C" and b.status[i] != "C":
                    new_pos[l].add((u, i))
    err_dig = [dig[u].errors for u in range(U)]
    err_dev = {l: [dev[l][u].errors for u in range(U)] for l in labels}
    err_mean = [sum(err_dev[l][u] for l in labels) / N for u in range(U)]
    delta = [err_mean[u] - err_dig[u] for u in range(U)]
    rows_out = []
    for u, t in enumerate(tags):
        row = {"seq_tag": t, "n_ref_words": len(refw[u]), "err_digital": err_dig[u], "err_device_mean": err_mean[u]}
        for l in labels:
            row["err_" + l] = err_dev[l][u]
        nd = len(digital[t].split())
        row["wer_dev_vs_dig_mean"] = (sum(d2d[l][u].errors for l in labels) / N / nd) if nd else ""
        rows_out.append(row)
    eps = 1e-9
    worse = sum(d > eps for d in delta)
    same = sum(abs(d) <= eps for d in delta)
    better = sum(d < -eps for d in delta)
    edges = list(range(-6, 8))  # integer-width bins, tails clipped into the outer bins
    counts = [0] * (len(edges) - 1)
    for d in delta:
        k = min(max(int(math.floor(d)) + 6, 0), len(counts) - 1)
        counts[k] += 1
    new_per_utt = [sum((u, i) in new_pos[l] for l in labels for i in range(dig[u].n_ref)) / N for u in range(U)]
    tot_new = sum(new_per_utt)
    order = sorted(range(U), key=lambda u: -new_per_utt[u])
    conc = {}
    for q in (0.01, 0.05, 0.20):
        kq = max(1, int(math.ceil(q * U)))
        conc[f"worst_{int(round(q * 100))}pct"] = {
            "n_utts": kq, "share_of_new_errors": _f(sum(new_per_utt[u] for u in order[:kq]) / max(tot_new, 1e-12))}
    buckets = [("1-5", 1, 5), ("6-15", 6, 15), ("16-30", 16, 30), ("31+", 31, 10**9)]
    bk = {}
    for name, lo, hi in buckets:
        idx = [u for u in range(U) if lo <= len(refw[u]) <= hi]
        nw = sum(len(refw[u]) for u in idx)
        ed, em = sum(err_dig[u] for u in idx), sum(err_mean[u] for u in idx)
        bk[name] = {"n_utts": len(idx), "n_ref_words": nw, "wer_digital": _f(100 * ed / max(nw, 1)),
                    "wer_device_mean": _f(100 * em / max(nw, 1)), "delta_wer": _f(100 * (em - ed) / max(nw, 1))}
    stats["per_utt"] = {
        "frac_worse": _f(worse / U), "frac_same": _f(same / U), "frac_better": _f(better / U),
        "delta_mean": _f(sum(delta) / U),
        "hist": {"edges": edges, "counts": counts, "note": "delta = mean device errors - digital errors; outer bins clipped"},
        "concentration": conc, "by_length": bk,
    }
    P("")
    P("4. Per-utterance error delta (mean device errors over cycles - digital errors; errors = S+D+I)")
    P(f"worse: {100 * worse / U:.1f}%   unchanged: {100 * same / U:.1f}%   better: {100 * better / U:.1f}%")
    P(_table(["delta bin", "utterances"],
             [[f"{'<' if k == 0 else ''}{edges[k]}..{edges[k + 1]}{'+' if k == len(counts) - 1 else ''}", c]
              for k, c in enumerate(counts)]))
    P("")
    P("Concentration: share of all new errors (sub+del positions) in the worst utterances")
    P(_table(["worst", "utts", "share %"],
             [[k, v["n_utts"], f"{100 * v['share_of_new_errors']:.1f}"] for k, v in conc.items()]))
    P("")
    P("Delta WER by utterance length (reference words)")
    P(_table(["bucket", "utts", "ref words", "WER dig", "WER dev", "delta"],
             [[k, v["n_utts"], v["n_ref_words"], f"{v['wer_digital']:.2f}", f"{v['wer_device_mean']:.2f}",
               f"{v['delta_wer']:+.2f}"] for k, v in bk.items()]))

    # 5. cross-cycle consistency
    jac = [[0.0] * N for _ in range(N)]
    pj = []
    for x in range(N):
        for y in range(N):
            u_ = len(new_pos[labels[x]] | new_pos[labels[y]])
            jac[x][y] = _f(len(new_pos[labels[x]] & new_pos[labels[y]]) / u_) if u_ else 1.0
            if x < y:
                pj.append(jac[x][y])
    per_pos = Counter()
    for l in labels:
        per_pos.update(new_pos[l])
    obs = Counter(per_pos.values())
    eligible = sum(a.n_c for a in dig)
    p = sum(len(new_pos[l]) for l in labels) / N / max(eligible, 1)
    ncyc = {}
    nrows = []
    for k in range(0, N + 1):
        o = eligible - len(per_pos) if k == 0 else obs.get(k, 0)
        e = eligible * _binom_pmf(N, p, k)
        ncyc[str(k)] = {"observed": int(o), "binomial_expected": _f(e)}
        nrows.append([k, o, f"{e:.1f}", f"{o / max(e, 1e-12):.2f}"])
    dcyc = {l: [err_dev[l][u] - err_dig[u] for u in range(U)] for l in labels}
    corr = [[_f(_pearson(dcyc[a], dcyc[b])) if a != b else 1.0 for b in labels] for a in labels]
    pc = [corr[x][y] for x in range(N) for y in range(x + 1, N)]
    stats["cross_cycle"] = {
        "eligible_positions": int(eligible), "p_new_error_per_cycle": _f(p),
        "new_errors_per_cycle": {l: len(new_pos[l]) for l in labels},
        "jaccard_matrix": jac, "jaccard_mean": _f(sum(pj) / len(pj)) if pj else float("nan"),
        "n_cycles_hist": ncyc, "utt_delta_corr_matrix": corr,
        "utt_delta_corr_mean": _f(sum(pc) / len(pc)) if pc else float("nan"),
    }
    P("")
    P("5. Cross-cycle consistency of new errors (digital correct, device wrong at same ref position)")
    P(_table([""] + labels, [[labels[x]] + [f"{jac[x][y]:.3f}" for y in range(N)] for x in range(N)]))
    P(f"mean pairwise Jaccard: {stats['cross_cycle']['jaccard_mean']:.4f}")
    P("")
    P(f"Positions by number of cycles with a new error; binomial null: independent errors with the per-cycle rate")
    P(f"p = {p:.5f} over {eligible} positions where digital is correct")
    P(_table(["#cycles", "observed", "binomial", "obs/binom"], nrows))
    P("")
    P("Per-utterance error delta (device cycle - digital), Pearson correlation between cycles")
    P(_table([""] + labels, [[labels[x]] + [f"{corr[x][y]:.3f}" for y in range(N)] for x in range(N)]))
    P(f"mean pairwise correlation: {stats['cross_cycle']['utt_delta_corr_mean']:.4f}")

    # 6. device vs digital hypothesis
    d6 = {l: _sys_counts(d2d[l]) for l in labels}
    stats["device_vs_digital"] = d6
    P("")
    P("6. Device hypothesis scored against the digital hypothesis as reference")
    P(_table(["cycle", "ref words", "sub", "del", "ins", "WER"],
             [[l, c["n_ref"], c["sub"], c["del"], c["ins"], f"{c['wer']:.2f}"] for l, c in d6.items()]))
    stats["device_vs_digital_mean"] = {
        k: _f(_mean_std([d6[l][k] for l in labels])[0]) for k in ("sub", "del", "ins", "wer")}
    return stats, rows_out, "\n".join(report) + "\n"


def make_plots(stats: dict, out_dir: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    h = stats["per_utt"]["hist"]
    edges, counts = h["edges"], h["counts"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([e + 0.5 for e in edges[:-1]], counts, width=0.9, color="tab:blue")
    ax.set_yscale("log")
    ax.set_xlabel("per-utterance error delta (mean device - digital), floor to integer, tails clipped")
    ax.set_ylabel("utterances (log)")
    ax.set_title("Per-utterance error delta")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "delta_hist.png"), dpi=150)
    plt.close(fig)

    cc = stats["cross_cycle"]["n_cycles_hist"]
    ks = [k for k in cc if k != "0"]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = list(range(len(ks)))
    ax.bar([i - 0.2 for i in x], [cc[k]["observed"] for k in ks], width=0.4, label="observed")
    ax.bar([i + 0.2 for i in x], [cc[k]["binomial_expected"] for k in ks], width=0.4, label="independent (binomial)")
    ax.set_xticks(x)
    ax.set_xticklabels(ks)
    ax.set_yscale("log")
    ax.set_xlabel("number of cycles in which the position is a new error")
    ax.set_ylabel("reference positions (log)")
    ax.set_title("Cross-cycle consistency of new errors")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "cycle_overlap.png"), dpi=150)
    plt.close(fig)

    g = stats["growth"]
    types = ["sub", "del", "ins"]
    fig, ax = plt.subplots(figsize=(6, 4))
    x = list(range(3))
    ax.bar([i - 0.2 for i in x], [g[t]["pct_digital"] for t in types], width=0.4, label="digital")
    ax.bar([i + 0.2 for i in x], [g[t]["pct_device_mean"] for t in types], width=0.4,
           yerr=[g[t]["pct_device_std"] for t in types], capsize=4, label="device (mean +- std over cycles)")
    ax.set_xticks(x)
    ax.set_xticklabels(["substitutions", "deletions", "insertions"])
    ax.set_ylabel("% of reference words")
    ax.set_title("Error types, digital vs device")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "error_types.png"), dpi=150)
    plt.close(fig)


def _load_hyp(path: str) -> Dict[str, str]:
    # from i6_core import util  # moved to module level 2026-10-06 (not importable inside the task)
    return eval(util.uopen(path, "rt").read(), {"nan": float("nan"), "inf": float("inf")})


def _load_ref(path: str) -> Dict[str, str]:
    # from i6_core.lib import corpus  # moved to module level 2026-10-06
    c = corpus.Corpus()
    c.load(path)
    return {seg.fullname(): seg.orth for seg in c.segments()}


class CompareErrorPatternsJob(Job):
    """
    Compares word-level error patterns of a digital hypothesis and hypotheses of the same model on a
    simulated memristor device (one hypothesis per re-programmed chip / cycle): error types, new vs
    fixed errors, word lists, per-utterance deltas and cross-cycle consistency (systematic vs stochastic).
    """

    def __init__(
        self,
        reference_corpus: tk.Path,
        digital_hyp: tk.Path,
        device_hyps: Dict[str, tk.Path],
        top_k: int = 40,
    ):
        """
        :param reference_corpus: bliss corpus (xml.gz) with the reference orth
        :param digital_hyp: search_out.py of the digital system
        :param device_hyps: cycle label (e.g. "cycle_1") -> search_out.py of that device cycle
        :param top_k: length of the word lists
        """
        self.reference_corpus = reference_corpus
        self.digital_hyp = digital_hyp
        self.device_hyps = device_hyps
        self.top_k = top_k

        self.out_report = self.output_path("report.txt")
        self.out_stats = self.output_path("stats.json")
        self.out_per_utt = self.output_path("per_utt.csv")
        self.out_plots = self.output_path("plots", directory=True)

        self.rqmt = {"cpu": 1, "mem": 4, "time": 1}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        ref = _load_ref(self.reference_corpus.get_path())
        digital = _load_hyp(self.digital_hyp.get_path())
        device = {l: _load_hyp(p.get_path()) for l, p in self.device_hyps.items()}
        stats, rows, report = compute_error_patterns(ref, digital, device, self.top_k)

        with open(self.out_report.get_path(), "wt") as f:
            f.write(report)
        with open(self.out_stats.get_path(), "wt") as f:
            json.dump(stats, f, indent=1)
        cols = ["seq_tag", "n_ref_words", "err_digital", "err_device_mean"] + [
            "err_" + l for l in self.device_hyps] + ["wer_dev_vs_dig_mean"]
        with open(self.out_per_utt.get_path(), "wt", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        out_dir = self.out_plots.get_path()
        shutil.rmtree(out_dir, ignore_errors=True)
        make_plots(stats, out_dir)

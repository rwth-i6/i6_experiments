"""
Greedy vs LM error breakdown of a device model against its digital twin, from finished hypotheses:
non-word rate, substitution classes (dropped pieces vs real-word confusions), gap decomposition and
which new greedy errors the LM hypothesis of the same chip repairs.
"""
import csv
import json
from collections import Counter
from typing import Dict, List, Set, Tuple

from sisyphus import tk, Job, Task

# recipe imports must be at module level: inside run() the cwd is the job dir
from i6_core import util
from i6_core.lib import lexicon

from .error_patterns import Alignment, _load_hyp, _load_ref, _mean_std, _table

SUB_CLASSES = ["drop", "add", "mixed"]
ERROR_CLASSES = ["sub_nonword_drop", "sub_nonword_other", "sub_real", "del"]


def _is_subsequence(short: str, long: str) -> bool:
    it = iter(long)
    return all(ch in it for ch in short)


def sub_class(ref: str, hyp: str) -> str:
    """drop: hyp is ref with characters removed, add: ref is hyp with characters removed, else mixed"""
    if len(hyp) < len(ref) and _is_subsequence(hyp, ref):
        return "drop"
    if len(ref) < len(hyp) and _is_subsequence(ref, hyp):
        return "add"
    return "mixed"


def drop_position(ref: str, hyp: str) -> str:
    """where the lost characters of a "drop" substitution sit in the reference word"""
    if ref.endswith(hyp):
        return "prefix"
    if ref.startswith(hyp):
        return "suffix"
    return "inner"


def error_class(status: str, ref: str, hyp, words: Set[str]) -> str:
    if status == "D":
        return "del"
    if hyp in words:
        return "sub_real"
    return "sub_nonword_drop" if sub_class(ref, hyp) == "drop" else "sub_nonword_other"


def _ms(vals, digits=1) -> str:
    m, s = _mean_std(vals)
    return f"{m:.{digits}f} +- {s:.{digits}f}"


def _pct(a: float, b: float) -> float:
    return 100.0 * a / b if b else 0.0


def _system_counts(als: Dict[str, Alignment], hyps: Dict[str, str], words: Set[str]) -> Dict[str, float]:
    """S/D/I with the substitutions and insertions split by hyp word in / not in the lexicon"""
    c = Counter()
    for tag, al in als.items():
        c["n_ref"] += al.n_ref
        c["del"] += al.n_d
        for st, hw in zip(al.status, al.hyp_word):
            if st == "S":
                c["sub_real" if hw in words else "sub_nonword"] += 1
        for ins in al.ins.values():
            for w in ins:
                c["ins_real" if w in words else "ins_nonword"] += 1
        hyp_words = hyps.get(tag, "").split()
        c["hyp_words"] += len(hyp_words)
        c["hyp_nonwords"] += sum(w not in words for w in hyp_words)
    for k in ("sub_real", "sub_nonword", "del", "ins_real", "ins_nonword", "hyp_words", "hyp_nonwords"):
        c.setdefault(k, 0)
    c["errors"] = c["sub_real"] + c["sub_nonword"] + c["del"] + c["ins_real"] + c["ins_nonword"]
    return dict(c)


def compute_greedy_breakdown(
    ref: Dict[str, str],
    words: Set[str],
    digital_greedy: Dict[str, str],
    digital_lm: Dict[str, str],
    device_greedy: Dict[str, Dict[str, str]],
    device_lm: Dict[str, Dict[str, str]],
    top_k: int = 40,
) -> Tuple[dict, List[dict], str]:
    """
    :param ref: seq tag -> reference orth
    :param words: word list of the LM search (lexicon orths)
    :param digital_greedy / digital_lm: seq tag -> hypothesis of the digital model
    :param device_greedy / device_lm: cycle label -> (seq tag -> hypothesis), same cycle labels in both
    :return: stats (json-able), per-word rows of the new greedy errors, text report
    """
    cycles = list(device_greedy)
    assert cycles and set(cycles) == set(device_lm), "greedy and LM need the same device cycles"
    tags = sorted(ref)
    ref_words = {t: ref[t].split() for t in tags}
    n_ref = sum(len(v) for v in ref_words.values())

    def _align(hyps):
        return {t: Alignment(ref_words[t], hyps.get(t, "").split()) for t in tags}

    systems = {"digital_greedy": digital_greedy, "digital_lm": digital_lm}
    al = {name: _align(h) for name, h in systems.items()}
    counts = {name: _system_counts(al[name], h, words) for name, h in systems.items()}
    dev_al = {mode: {c: _align(h[c]) for c in cycles} for mode, h in (("greedy", device_greedy), ("lm", device_lm))}
    dev_counts = {
        mode: {c: _system_counts(dev_al[mode][c], h[c], words) for c in cycles}
        for mode, h in (("greedy", device_greedy), ("lm", device_lm))
    }

    # new greedy errors (digital greedy correct, device greedy wrong), per cycle
    cls_counts = {c: Counter() for c in cycles}  # substitution class x nonword
    drop_pos = {c: Counter() for c in cycles}
    lm_fate = {c: {k: Counter() for k in ERROR_CLASSES} for c in cycles}
    residual = {c: Counter() for c in cycles}
    top_sub = {k: Counter() for k in ("nonword_drop", "nonword_other", "real")}
    top_residual = Counter()
    rows = []
    for c in cycles:
        for t in tags:
            dg, dl = al["digital_greedy"][t], al["digital_lm"][t]
            vg, vl = dev_al["greedy"][c][t], dev_al["lm"][c][t]
            for k, rw in enumerate(ref_words[t]):
                new_greedy = dg.status[k] == "C" and vg.status[k] != "C"
                new_lm = dl.status[k] == "C" and vl.status[k] != "C"
                if new_lm:
                    residual[c]["greedy_wrong" if vg.status[k] != "C" else "greedy_correct"] += 1
                    if vg.status[k] != "C":
                        top_residual[f"{rw} -> {vl.hyp_word[k] or '<del>'}"] += 1
                if not new_greedy:
                    continue
                hw = vg.hyp_word[k]
                ecls = error_class(vg.status[k], rw, hw, words)
                if vg.status[k] == "S":
                    scls = sub_class(rw, hw)
                    nonword = hw not in words
                    cls_counts[c][(scls, nonword)] += 1
                    if scls == "drop":
                        drop_pos[c][drop_position(rw, hw)] += 1
                    key = "real" if not nonword else ("nonword_drop" if scls == "drop" else "nonword_other")
                    top_sub[key][f"{rw} -> {hw}"] += 1
                fate = "lm_correct" if vl.status[k] == "C" else (
                    "lm_wrong_device" if dl.status[k] == "C" else "lm_wrong_also_digital")
                lm_fate[c][ecls][fate] += 1
                rows.append({
                    "cycle": c, "seq_tag": t, "ref_idx": k, "ref": rw, "greedy_hyp": hw or "", "class": ecls,
                    "lm_status": vl.status[k], "lm_hyp": vl.hyp_word[k] or "", "digital_lm_status": dl.status[k],
                })

    out = [f"Utterances: {len(tags)}, reference words: {n_ref}, lexicon words: {len(words)}, "
           f"device cycles: {len(cycles)} ({', '.join(cycles)})", ""]
    stats = {"n_ref": n_ref, "cycles": cycles, "systems": counts, "device": dev_counts}

    # 1. non-word rate
    ref_oov = sum(w not in words for t in tags for w in ref_words[t])
    out.append("1. Non-words (hypothesis words outside the lexicon of the LM search); device = mean +- std over cycles")
    out.append(f"   reference words outside the lexicon: {ref_oov} ({_pct(ref_oov, n_ref):.2f}%)")
    tab = []
    for mode in ("greedy", "lm"):
        d = counts["digital_" + mode]
        tab.append([f"digital {mode}", d["hyp_nonwords"], f"{_pct(d['hyp_nonwords'], d['hyp_words']):.2f}",
                    f"{_pct(d['errors'], n_ref):.2f}"])
        dc = dev_counts[mode]
        tab.append([f"device {mode}", _ms([dc[c]["hyp_nonwords"] for c in cycles]),
                    _ms([_pct(dc[c]["hyp_nonwords"], dc[c]["hyp_words"]) for c in cycles], 2),
                    _ms([_pct(dc[c]["errors"], n_ref) for c in cycles], 2)])
    out += [_table(["system", "non-words", "% of hyp words", "WER"], tab), ""]

    # 2. substitution classes of the new greedy substitutions
    out.append("2. New greedy substitutions (digital greedy correct, device greedy substitutes), by character class")
    out.append("   drop: hyp = ref with characters removed; add: ref = hyp with characters removed; mixed: other")
    n_new_sub = [sum(cls_counts[c].values()) for c in cycles]
    tab = []
    stats["new_sub_classes"] = {}
    for scls in SUB_CLASSES:
        for nonword in (True, False):
            vals = [cls_counts[c][(scls, nonword)] for c in cycles]
            name = f"{scls} / {'non-word' if nonword else 'real word'}"
            stats["new_sub_classes"][name] = vals
            tab.append([name, _ms(vals), _ms([_pct(v, n) for v, n in zip(vals, n_new_sub)])])
    tab.append(["all new substitutions", _ms(n_new_sub), "100.0"])
    out += [_table(["class", "positions", "% of new subs"], tab), ""]
    tab = [[p, _ms([drop_pos[c][p] for c in cycles])] for p in ("prefix", "inner", "suffix")]
    stats["drop_position"] = {p: [drop_pos[c][p] for c in cycles] for p in ("prefix", "inner", "suffix")}
    out += ["   position of the lost characters in drop substitutions", _table(["lost at", "positions"], tab), ""]

    # 3. gap decomposition
    out.append("3. Device - digital WER by error type, in WER points (mean +- std over cycles)")
    tab = []
    stats["gap"] = {}
    for mode in ("greedy", "lm"):
        d, dc = counts["digital_" + mode], dev_counts[mode]
        stats["gap"][mode] = {}
        for k in ("sub_nonword", "sub_real", "del", "ins_nonword", "ins_real", "errors"):
            vals = [_pct(dc[c][k] - d[k], n_ref) for c in cycles]
            stats["gap"][mode][k] = vals
            tab.append([f"{mode} {k}", f"{_pct(d[k], n_ref):.2f}", _ms([_pct(dc[c][k], n_ref) for c in cycles], 2),
                        _ms(vals, 2)])
    out += [_table(["type", "digital %", "device %", "gap"], tab), ""]

    # 4. fate of the new greedy errors in the LM hypothesis of the same cycle
    out.append("4. New greedy errors: status of the same reference position in the device LM hypothesis (same cycle)")
    out.append("   lm_wrong_device: digital LM correct there; lm_wrong_also_digital: digital LM wrong as well")
    tab = []
    stats["lm_fate"] = {}
    for ecls in ERROR_CLASSES + ["all"]:
        def _n(c, fate=None):
            keys = ERROR_CLASSES if ecls == "all" else [ecls]
            return sum((lm_fate[c][k][fate] if fate else sum(lm_fate[c][k].values())) for k in keys)

        tot = [_n(c) for c in cycles]
        row = [ecls, _ms(tot), _ms([_pct(t, n_ref) for t in tot], 2)]
        stats["lm_fate"][ecls] = {"n": tot}
        for fate in ("lm_correct", "lm_wrong_device", "lm_wrong_also_digital"):
            vals = [_n(c, fate) for c in cycles]
            stats["lm_fate"][ecls][fate] = vals
            row.append(_ms([_pct(v, t) for v, t in zip(vals, tot)]))
        tab.append(row)
    out += [_table(["class", "positions", "WER pts", "% lm_correct", "% lm_wrong_device", "% lm_wrong_also_digital"],
                   tab), ""]

    # 5. residual: new device errors of the LM hypothesis
    out.append("5. New LM errors (digital LM correct, device LM wrong): greedy status of the same position, same cycle")
    tot = [sum(residual[c].values()) for c in cycles]
    tab = [[k, _ms([residual[c][k] for c in cycles]), _ms([_pct(residual[c][k], t) for c, t in zip(cycles, tot)])]
           for k in ("greedy_wrong", "greedy_correct")]
    stats["lm_residual"] = {k: [residual[c][k] for c in cycles] for k in ("greedy_wrong", "greedy_correct")}
    out += [_table(["device greedy", "positions", "% of new LM errors"], tab), ""]

    out.append(f"6. Word lists over all {len(cycles)} cycles (top {top_k}), REF -> HYP")
    for title, counter in [
        ("new greedy substitutions: non-word, dropped characters", top_sub["nonword_drop"]),
        ("new greedy substitutions: non-word, other", top_sub["nonword_other"]),
        ("new greedy substitutions: real word", top_sub["real"]),
        ("new LM errors that are also greedy errors (REF -> LM HYP)", top_residual),
    ]:
        out += ["", title, _table(["word", "count"], [[w, n] for w, n in counter.most_common(top_k)])]
    stats["top"] = {k: v.most_common(top_k) for k, v in top_sub.items()}
    stats["top"]["lm_residual"] = top_residual.most_common(top_k)
    return stats, rows, "\n".join(out) + "\n"


def _load_words(path: str) -> Set[str]:
    lex = lexicon.Lexicon()
    lex.load(path)
    return {orth for lemma in lex.lemmata for orth in lemma.orth}


class GreedyErrorBreakdownJob(Job):
    """
    Breaks the greedy device degradation down by error class and checks which new greedy errors the
    LM hypothesis of the same chip repairs (see compute_greedy_breakdown).
    """

    def __init__(
        self,
        reference_corpus: tk.Path,
        lexicon_file: tk.Path,
        digital_greedy_hyp: tk.Path,
        digital_lm_hyp: tk.Path,
        device_greedy_hyps: Dict[str, tk.Path],
        device_lm_hyps: Dict[str, tk.Path],
        top_k: int = 40,
    ):
        """
        :param reference_corpus: bliss corpus (xml.gz) with the reference orth
        :param lexicon_file: bliss lexicon of the LM search (word list)
        :param digital_greedy_hyp / digital_lm_hyp: search_out.py of the digital system
        :param device_greedy_hyps / device_lm_hyps: cycle label -> search_out.py, same labels in both
        :param top_k: length of the word lists
        """
        self.reference_corpus = reference_corpus
        self.lexicon_file = lexicon_file
        self.digital_greedy_hyp = digital_greedy_hyp
        self.digital_lm_hyp = digital_lm_hyp
        self.device_greedy_hyps = device_greedy_hyps
        self.device_lm_hyps = device_lm_hyps
        self.top_k = top_k

        self.out_report = self.output_path("report.txt")
        self.out_stats = self.output_path("stats.json")
        self.out_per_word = self.output_path("per_word.csv")

        self.rqmt = {"cpu": 1, "mem": 4, "time": 1}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        stats, rows, report = compute_greedy_breakdown(
            ref=_load_ref(self.reference_corpus.get_path()),
            words=_load_words(self.lexicon_file.get_path()),
            digital_greedy=_load_hyp(self.digital_greedy_hyp.get_path()),
            digital_lm=_load_hyp(self.digital_lm_hyp.get_path()),
            device_greedy={l: _load_hyp(p.get_path()) for l, p in self.device_greedy_hyps.items()},
            device_lm={l: _load_hyp(p.get_path()) for l, p in self.device_lm_hyps.items()},
            top_k=self.top_k,
        )
        with open(self.out_report.get_path(), "wt") as f:
            f.write(report)
        with open(self.out_stats.get_path(), "wt") as f:
            json.dump(stats, f, indent=1)
        cols = ["cycle", "seq_tag", "ref_idx", "ref", "greedy_hyp", "class", "lm_status", "lm_hyp",
                "digital_lm_status"]
        with open(self.out_per_word.get_path(), "wt", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

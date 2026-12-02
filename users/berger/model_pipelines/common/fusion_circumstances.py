"""When does fusion beat the strongest standalone? CPU-only analyses of saved Open ASR outputs.

1. Gain cells: every pair, direction and set, with candidate predictors and paired intervals.
2. Calibration selection: per-domain choice from a small labeled budget, standalone versus fusion menus.
3. Null scale oracle: the per-utterance weight oracle with auxiliary costs shuffled inside each list.
"""

import json
import math
import random
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np
from sisyphus import Job, Task, gs, tk

from . import benchmark_scoring as scoring, controlled_comparison as cc, granite_qwen_direction as direction
from .bidirectional_evaluation import LEADERBOARD, PUBLIC_SUITE
from .bidirectional_experiments import N
from .bidirectional_rescoring import pick_candidate
from .experiment_context import ExperimentContext
from .fusion_scale_oracle import GRID, MODELS, positive_weight_winners
from .granite_qwen_direction import QWEN
from .hf_scoring import normalize_hf_english
from .job_reports import register_job_report
from .public_pilots import analysis_version, completed, frozen_protocol, sha


COHERE = "Cohere Transcribe"
RECORDING_LEVEL = {"earnings22-cleaned"}
# Reference words per labeled budget, at an assumed 150 spoken words per minute.
BUDGETS = {"5 min": 750, "15 min": 2250, "30 min": 4500, "60 min": 9000}
REPEATS = 200
MARGINS = (0.10, 0.0)
NULL_SEEDS = (0, 1, 2)


def key(model, lm):
    return f"{model} | {lm}"


def label(name):
    model, lm = split(name)
    return model if lm == "None" else f"{model} + {lm}"


def split(name):
    model, lm = name.split(" | ")
    return model, lm


def ranks(values):
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values))
    values = np.asarray(values, float)[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[j + 1] == values[i]:
            j += 1
        out[order[i : j + 1]] = (i + j) / 2
        i = j + 1
    return out


def spearman(x, y):
    if len(x) < 3:
        return math.nan
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def calibration_mask(cluster_words, budget, rng):
    """Draw whole clusters in random order until the labeled words reach the budget."""
    order = rng.permutation(len(cluster_words))
    mask = np.zeros(len(cluster_words), bool)
    total = 0
    for i in order:
        if total >= budget:
            break
        mask[i] = True
        total += cluster_words[i]
    return mask


def select(calibration_wer, menu, default, margin):
    """Keep the default unless another menu entry is better by more than the margin."""
    best = min(menu, key=lambda i: (calibration_wer[i], i != default))
    return best if calibration_wer[best] < calibration_wer[default] - margin else default


def shuffled(costs, rng):
    """Permute the available auxiliary costs among the candidates that have one."""
    scorable = [i for i, c in enumerate(costs) if c is not None]
    values = [costs[i] for i in scorable]
    rng.shuffle(values)
    out = list(costs)
    for i, v in zip(scorable, values):
        out[i] = v
    return out


def load_systems(paths):
    systems = {name: {r["id"]: r for r in scoring.read_jsonl(p.get_path())} for name, p in paths.items()}
    ids = next(iter(systems.values())).keys()
    if any(rows.keys() != ids for rows in systems.values()):
        raise ValueError("Different scoring units across systems")
    return systems, sorted(ids)


def counts_array(systems, names, ids, clusters):
    """[cluster, system, (errors, reference words)] with clusters in first-seen order."""
    index = {c: i for i, c in enumerate(dict.fromkeys(clusters))}
    out = np.zeros((len(index), len(names), 2))
    for uid, c in zip(ids, clusters):
        for j, name in enumerate(names):
            counts = systems[name][uid]["counts"]
            out[index[c], j] += counts["total"], counts["ref_len"]
    return out


def ratio(counts):
    return 100 * counts[..., 0] / counts[..., 1]


class FusionGainCellsJob(Job):
    """Gain of every fused system over its better constituent, with candidate predictors."""

    def __init__(self, panels, *, version):
        self.panels, self.version = panels, version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=8, time=4))

    def run(self):
        from kaldialign import edit_distance

        cells, per_set = [], {}
        for dataset, paths in self.panels.items():
            systems, ids = load_systems(paths)
            clusters = [cc.cluster_id(dataset, uid) for uid in ids]
            standalone = {split(n)[0]: n for n in paths if split(n)[1] == "None"}
            totals = {n: Counter() for n in paths}
            for n in paths:
                for uid in ids:
                    totals[n].update({k: systems[n][uid]["counts"][k] for k in ("total", "ref_len")})
            wers = {n: direction.wer([totals[n]]) for n in paths}
            best_model = min(standalone, key=lambda m: wers[standalone[m]])
            fused = [n for n in paths if split(n)[1] != "None"]
            best_fused = min(fused, key=lambda n: wers[n])
            per_set[dataset] = dict(
                standalone={m: wers[n] for m, n in standalone.items()},
                best_standalone=dict(model=best_model, wer=wers[standalone[best_model]]),
                best_fusion=dict(system=best_fused, wer=wers[best_fused]),
                qwen_cohere=wers[key(QWEN, COHERE)] if key(QWEN, COHERE) in wers else None,
            )

            @lru_cache(maxsize=None)
            def pair_stats(a, b):
                """Inter-system WER of the two standalones and their reference-routing oracle."""
                dist = words = 0
                routed = Counter()
                for uid in ids:
                    ra, rb = systems[standalone[a]][uid], systems[standalone[b]][uid]
                    dist += edit_distance(ra["hypothesis"].split(), rb["hypothesis"].split())["total"]
                    words += ra["counts"]["ref_len"]
                    win = ra if ra["counts"]["total"] <= rb["counts"]["total"] else rb
                    routed.update({k: win["counts"][k] for k in ("total", "ref_len")})
                return 100 * dist / words, direction.wer([routed])

            for name in fused:
                primary, aux = split(name)
                p, a, f = wers[standalone[primary]], wers[standalone[aux]], wers[name]
                better = min(p, a)
                disagreement, routing = pair_stats(*sorted((primary, aux)))
                arr = counts_array(systems, [name, standalone[primary], standalone[aux]], ids, clusters)
                interval = cc.paired_bootstrap(arr, [[1, 2], [], []])[0]
                cells.append(
                    dict(
                        dataset=dataset, primary=primary, auxiliary=aux, fused=f, primary_wer=p, auxiliary_wer=a,
                        better=better, gain=f - better, gain_ci=interval["delta_ci"], relative_gain=(f - better) / better,
                        vs_primary=f - p, stronger_primary=p <= a, strength_gap=max(p, a) / better,
                        disagreement=disagreement, routing_oracle=routing, oracle_headroom=better - routing,
                        vs_best_standalone=f - per_set[dataset]["best_standalone"]["wer"],
                        recording_level=dataset in RECORDING_LEVEL, clusters=len(arr),
                    )
                )

        predictors = {
            "strength gap (weaker/stronger WER)": [c["strength_gap"] for c in cells],
            "stronger model leads (1/0)": [float(c["stronger_primary"]) for c in cells],
            "inter-system WER of the standalones": [c["disagreement"] for c in cells],
            "relative routing-oracle headroom": [c["oracle_headroom"] / c["better"] for c in cells],
            "better constituent WER": [c["better"] for c in cells],
        }
        target = [c["relative_gain"] for c in cells]
        correlations = {k: spearman(v, target) for k, v in predictors.items()}

        def bucket(c):
            gap = "<1.25" if c["strength_gap"] < 1.25 else "1.25–1.5" if c["strength_gap"] < 1.5 else "≥1.5"
            return ("stronger leads" if c["stronger_primary"] else "weaker leads", gap)

        buckets = defaultdict(list)
        for c in cells:
            buckets[bucket(c)].append(c)

        lines = [
            "# When does fusion beat the better constituent?",
            "",
            "Every fused system in the frozen bidirectional Open ASR study, compared with the better of its two standalone constituents on the same scoring units.",
            "Gain is fused WER minus the better constituent (negative is better), with unadjusted paired 95% source-cluster intervals.",
            "Inter-system WER is the word edit distance between the two standalone transcripts per reference word. The routing oracle picks the better standalone per unit using the reference.",
            "Earnings22 uses six recording-level units, so its intervals and per-unit predictors are coarse.",
            "",
            "## Fusion against the best standalone per set",
            "",
            "| Set | Best standalone | WER % | Best fusion | WER % | Qwen + Cohere two-pass % |",
            "|---|---|---:|---|---:|---:|",
        ]
        for dataset, s in per_set.items():
            lines.append(
                f"| {dataset} | {s['best_standalone']['model']} | {s['best_standalone']['wer']:.3f} | "
                f"{label(s['best_fusion']['system'])} | {s['best_fusion']['wer']:.3f} | "
                + (f"{s['qwen_cohere']:.3f}" if s["qwen_cohere"] is not None else "—")
                + " |"
            )
        lines.append(
            f"| **Equal-weight mean** | per-set choice | {mean(s['best_standalone']['wer'] for s in per_set.values()):.3f} | "
            f"per-set choice | {mean(s['best_fusion']['wer'] for s in per_set.values()):.3f} | "
            f"{mean(s['qwen_cohere'] for s in per_set.values() if s['qwen_cohere'] is not None):.3f} |"
        )
        lines += [
            "",
            "Per-set choices use the test sets themselves and are descriptive upper references, not deployable systems.",
            "",
            "## Candidate predictors of relative gain",
            "",
            f"Spearman correlation with relative gain over {len(cells)} cells (negative means the predictor goes with larger improvements).",
            "",
            "| Predictor | Spearman ρ |",
            "|---|---:|",
            *(f"| {k} | {v:+.2f} |" for k, v in correlations.items()),
            "",
            "| Direction | Strength gap | Cells | Beats better constituent | Mean relative gain |",
            "|---|---|---:|---:|---:|",
        ]
        for (lead, gap), rows in sorted(buckets.items()):
            wins = sum(c["gain_ci"][1] < 0 for c in rows)
            lines.append(
                f"| {lead} | {gap} | {len(rows)} | {wins} significant / {sum(c['gain'] < 0 for c in rows)} point | "
                f"{100 * mean(c['relative_gain'] for c in rows):+.1f}% |"
            )
        lines += [
            "",
            "## All cells",
            "",
            "| Set | Primary | Auxiliary | Primary % | Auxiliary % | Fused % | Gain vs better [95% CI] | vs best standalone | Inter-system WER % | Routing headroom |",
            "|---|---|---|---:|---:|---:|---|---:|---:|---:|",
        ]
        for c in cells:
            lo, hi = c["gain_ci"]
            lines.append(
                f"| {c['dataset']} | {c['primary']} | {c['auxiliary']} | {c['primary_wer']:.3f} | {c['auxiliary_wer']:.3f} | "
                f"{c['fused']:.3f} | {c['gain']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {c['vs_best_standalone']:+.3f} | "
                f"{c['disagreement']:.2f} | {c['oracle_headroom']:.3f} |"
            )
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(
            json.dumps(dict(cells=cells, per_set=per_set, correlations=correlations), indent=2) + "\n"
        )


class CalibrationSelectionJob(Job):
    """Per-domain system choice from a small labeled calibration sample, evaluated on the rest."""

    def __init__(self, panels, *, budgets, repeats, margins, version, seed=20261201):
        self.panels, self.budgets, self.repeats = panels, budgets, repeats
        self.margins, self.version, self.seed = margins, version, seed
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=8, time=4))

    def run(self):
        default_fusion, default_standalone = key(QWEN, COHERE), key(QWEN, "None")
        results = {}
        for dataset, paths in self.panels.items():
            systems, ids = load_systems(paths)
            names = sorted(paths)
            arr = counts_array(systems, names, ids, [cc.cluster_id(dataset, uid) for uid in ids])
            standalone = [i for i, n in enumerate(names) if split(n)[1] == "None"]
            menus = {
                "standalone": (standalone, names.index(default_standalone)),
                "Qwen or Qwen+Cohere": ([names.index(default_standalone), names.index(default_fusion)],
                                        names.index(default_fusion)),
                "all standalone and fused": (list(range(len(names))), names.index(default_fusion)),
            }
            full = ratio(arr.sum(0))
            hindsight = {m: names[min(menu, key=lambda i: full[i])] for m, (menu, _) in menus.items()}
            cluster_words = arr[:, 0, 1]
            rows = {}
            for budget_name, budget in self.budgets.items():
                if budget >= 0.8 * cluster_words.sum():
                    continue
                rng = np.random.default_rng([self.seed, int(sha_bytes(dataset), 16) % 2**32, budget])
                acc = defaultdict(list)
                for _ in range(self.repeats):
                    mask = calibration_mask(cluster_words, budget, rng)
                    cal, ev = ratio(arr[mask].sum(0)), ratio(arr[~mask].sum(0))
                    acc["fixed Qwen"].append((ev[names.index(default_standalone)], 0.0, False))
                    acc["fixed Qwen+Cohere"].append((ev[names.index(default_fusion)], 0.0, False))
                    for menu_name, (menu, default) in menus.items():
                        best_eval = min(ev[i] for i in menu)
                        for margin in self.margins:
                            choice = select(cal, menu, default, margin)
                            acc[f"{menu_name}, margin {margin:g}"].append((ev[choice], ev[choice] - best_eval, choice != default))
                rows[budget_name] = {
                    policy: dict(wer=float(np.mean([v[0] for v in values])), regret=float(np.mean([v[1] for v in values])),
                                 switch_rate=float(np.mean([v[2] for v in values])),
                                 wer_p10_p90=np.quantile([v[0] for v in values], [0.1, 0.9]).tolist())
                    for policy, values in acc.items()
                }
            results[dataset] = dict(budgets=rows, hindsight=hindsight, clusters=len(arr), words=float(cluster_words.sum()))

        lines = [
            "# Per-domain calibration: standalone versus fusion menus",
            "",
            "For each set, whole source clusters are drawn at random until the labeled reference words reach the budget (minutes assume 150 words per minute). Each policy chooses on that calibration sample and is scored on the remaining clusters.",
            f"{self.repeats} random splits per set and budget. A policy keeps its default (standalone Qwen, or fixed Qwen+Cohere two-pass for fusion menus) unless another system is better on calibration by more than the margin in WER points.",
            "Regret is the evaluation WER above the best menu entry on the same evaluation clusters. Earnings22 is excluded because it has six recording-level units. Runtime is not part of the choice.",
            "",
        ]
        budgets = list(self.budgets)
        for budget in budgets:
            sets = [d for d, r in results.items() if budget in r["budgets"]]
            if not sets:
                continue
            policies = list(results[sets[0]]["budgets"][budget])
            lines += [
                f"## Budget {budget} ({len(sets)} sets: {', '.join(sets)})",
                "",
                "| Policy | Mean WER % | Mean regret | Switch rate | " + " | ".join(sets) + " |",
                "|---|---:|---:|---:|" + "---:|" * len(sets),
            ]
            for policy in policies:
                vals = [results[d]["budgets"][budget][policy] for d in sets]
                lines.append(
                    f"| {policy} | {mean(v['wer'] for v in vals):.3f} | {mean(v['regret'] for v in vals):.3f} | "
                    f"{mean(v['switch_rate'] for v in vals):.2f} | " + " | ".join(f"{v['wer']:.3f}" for v in vals) + " |"
                )
            lines.append("")
        lines += ["## Retrospective best per set (full set, uses test references)", "", "| Set | " + " | ".join(next(iter(results.values()))["hindsight"]) + " |", "|---|" + "---|" * 3]
        for dataset, r in results.items():
            lines.append(f"| {dataset} | " + " | ".join(label(v) for v in r["hindsight"].values()) + " |")
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(json.dumps(results, indent=2) + "\n")


def sha_bytes(text):
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()[:8]


class NullScaleOracleJob(Job):
    """Interval scale oracle with real and within-list shuffled auxiliary costs."""

    def __init__(self, panels, *, seeds, version):
        self.panels, self.seeds, self.version = panels, seeds, version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=8, time=8))

    @staticmethod
    def selectable(candidates, weight):
        winners = positive_weight_winners(candidates)
        grid = [pick_candidate(candidates, scale=w, speech_policy=None) for w in GRID]
        fixed = pick_candidate(candidates, scale=weight, speech_policy=None)
        return [candidates[i] for i in (0, *winners)] + grid + [fixed], fixed

    def run(self):
        normalize = lru_cache(maxsize=65536)(normalize_hf_english)
        edit_counts = lru_cache(maxsize=65536)(direction.counts)
        results = {}
        for dataset, panels in self.panels.items():
            results[dataset] = {}
            for model, panel in panels.items():
                refs = direction.keyed(panel["references"])
                totals = defaultdict(Counter)
                sizes = defaultdict(list)
                with open(panel["candidates"].get_path()) as src:
                    for line in src:
                        row = json.loads(line)
                        uid, candidates = row["id"], row["candidates"][:N]
                        ref = normalize(refs[uid]["reference"])
                        edits = {c["text"]: edit_counts(ref, normalize(c["text"])) for c in candidates}

                        def oracle(cands, tag):
                            pool, fixed = self.selectable(cands, panel["weight"])
                            best = min((edits[c["text"]] for c in pool), key=lambda e: e["total"])
                            totals[tag].update({k: best[k] for k in ("total", "ref_len")})
                            totals[tag + " fixed"].update({k: edits[fixed["text"]][k] for k in ("total", "ref_len")})
                            sizes[tag].append(len({c["text"] for c in pool}))

                        oracle(candidates, "real")
                        costs = [c["auxiliary_cost"] for c in candidates]
                        for seed in self.seeds:
                            rng = random.Random(f"{seed}:{dataset}:{model}:{uid}")
                            perm = shuffled(costs, rng)
                            oracle([dict(c, auxiliary_cost=a) for c, a in zip(candidates, perm)], f"null {seed}")
                results[dataset][model] = dict(
                    wer={k: direction.wer([v]) for k, v in totals.items()},
                    selectable={k: mean(v) for k, v in sizes.items()},
                )

        lines = [
            "# Null calibration of the per-utterance scale oracle",
            "",
            "The interval oracle picks, with the reference, among every candidate that wins Qwen cost + weight × auxiliary cost over some positive weight interval, the tested grid winners, standalone Qwen and the frozen fixed weight.",
            "The null rows permute each utterance's auxiliary costs among its scorable candidates, so the auxiliary carries no information about the candidates. A null oracle close to the real oracle means the oracle gain is mostly selection with the reference.",
            "Selectable is the mean number of distinct candidate texts the oracle can choose from.",
            "",
            "| Auxiliary | Fixed weight | Real oracle | Null oracle (mean over seeds) | Null with fixed weight | Selectable real / null |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for _, model in MODELS:
            rows = [r[model] for r in results.values() if model in r]
            null = [mean(r["wer"][f"null {s}"] for s in self.seeds) for r in rows]
            null_fixed = [mean(r["wer"][f"null {s} fixed"] for s in self.seeds) for r in rows]
            sel_null = mean(mean(r["selectable"][f"null {s}"] for s in self.seeds) for r in rows)
            lines.append(
                f"| {model} | {mean(r['wer']['real fixed'] for r in rows):.3f} | {mean(r['wer']['real'] for r in rows):.3f} | "
                f"{mean(null):.3f} | {mean(null_fixed):.3f} | {mean(r['selectable']['real'] for r in rows):.2f} / {sel_null:.2f} |"
            )
        lines += ["", "Equal-weight means over the six utterance-scored sets. Per-set values are in summary.json."]
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(json.dumps(results, indent=2) + "\n")


def run(output_root):
    root = Path(output_root).resolve()
    _, _, digest = frozen_protocol(root)
    run_prefix = f"bidirectional-open-asr-v{LEADERBOARD}/{digest[:16]}"
    data = json.loads(Path(completed(root / run_prefix / "summary.json").get_path()).read_text())["datasets"]

    systems = {}
    for dataset in PUBLIC_SUITE:
        rows = data[dataset]["rows"]
        if len({r["reference_sha256"] for r in rows}) != 1 or len({r["normalizer"] for r in rows}) != 1:
            raise ValueError(f"Different references or normalizers on {dataset}")
        systems[dataset] = {key(r["model"], r["lm"]): completed(r["segments"]) for r in rows}
        if len(systems[dataset]) != len(rows):
            raise ValueError(f"Duplicate system on {dataset}")

    null_panels = {}
    for dataset in PUBLIC_SUITE:
        if dataset in RECORDING_LEVEL:
            continue
        null_panels[dataset] = {}
        rows = {(r["model"], r["lm"]): r for r in data[dataset]["rows"]}
        for slug, model in MODELS:
            src = Path(gs.ALIAS_DIR) / run_prefix / dataset
            aux = cc.parameters_flat(src / f"{slug}-primary/standalone/scoring")
            selection = cc.parameters_flat(src / f"speech-qwen-primary/rescore-with-{slug}/selection")
            refs = completed(aux["references"])
            if sha(refs.get_path()) != rows[QWEN, model]["reference_sha256"]:
                raise ValueError("Different raw references in the null oracle")
            null_panels[dataset][model] = dict(
                references=refs, candidates=completed(selection["candidates"]), weight=rows[QWEN, model]["scale"]
            )

    version = analysis_version(sys.modules[__name__], scoring, cc, direction)
    jobs = {}
    with ExperimentContext(f"fusion-circumstances/{digest[:16]}"):
        jobs["gain-cells"] = FusionGainCellsJob(systems, version=version)
        jobs["calibration"] = CalibrationSelectionJob(
            {d: p for d, p in systems.items() if d not in RECORDING_LEVEL},
            budgets=BUDGETS, repeats=REPEATS, margins=MARGINS, version=version,
        )
        jobs["null-oracle"] = NullScaleOracleJob(null_panels, seeds=NULL_SEEDS, version=version)
        for name, job in jobs.items():
            job.add_alias(name)
            tk.register_output(f"{name}/report.md", job.out_report)
            tk.register_output(f"{name}/summary.json", job.out_summary)
    titles = {
        "gain-cells": "When fusion beats the better constituent",
        "calibration": "Per-domain calibration: standalone versus fusion",
        "null-oracle": "Null-calibrated scale oracle",
    }
    for name, job in jobs.items():
        register_job_report(f"reports/asr-lm/fusion-circumstances-{name}.md", job.out_report, title=titles[name])
    return jobs

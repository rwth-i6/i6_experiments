"""Development-selected rescoring policies over fixed Qwen candidate pools."""

import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from sisyphus import Job, Task, gs, tk

from . import benchmark_scoring as scoring, controlled_comparison as cc
from .bidirectional_evaluation import LEADERBOARD, PUBLIC_SUITE
from .bidirectional_experiments import N
from .experiment_context import ExperimentContext
from .fusion_scale_oracle import MODELS
from .granite_qwen_direction import QWEN, counts, wer
from .hf_scoring import normalize_hf_english
from .job_reports import register_job_report
from .public_pilots import analysis_version, completed, frozen_protocol, sha


FIXED = "Frozen fixed scale"
RETUNED = "Retuned fixed scale"
GATED = "Confidence gate"
LENGTH = "Word-count correction"
NORMALIZED = "Length-normalized score"
METHODS = (FIXED, RETUNED, GATED, LENGTH, NORMALIZED)


def load(path):
    return json.loads(Path(path.get_path()).read_text())


def policy_grid(weight):
    return {
        FIXED: [dict(weight=weight)],
        RETUNED: [dict(weight=w) for w in (0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4)],
        GATED: [
            dict(weight=weight, low=lo, high=hi, threshold=t)
            for lo, hi, t in product((0.25, 0.5, 1), (1, 1.5, 2), (0.5, 1, 2))
            if lo < hi
        ],
        LENGTH: [dict(weight=w, reward=r) for w, r in product((0.5, 1, 1.5, 2), (-1, -0.5, -0.25, 0.25, 0.5, 1))],
        NORMALIZED: [dict(weight=w, power=p) for w, p in product((0.5, 1, 1.5, 2), (0.25, 0.5, 1))],
    }


def confidence_ratio(candidates, finite):
    """Compare the auxiliary's preference for an alternative with Qwen's margin."""
    if candidates[0]["auxiliary_cost"] is None:
        return None
    best_text = candidates[0]["text"].casefold().strip(" .?!,;:")
    competitors = [c["first_pass_cost"] for c in candidates[1:] if c["text"].casefold().strip(" .?!,;:") != best_text]
    if not competitors:
        return None
    qwen_margin = max(0.0, min(competitors) - candidates[0]["first_pass_cost"])
    auxiliary_margin = candidates[0]["auxiliary_cost"] - min(c["auxiliary_cost"] for c in finite)
    return (1 + auxiliary_margin) / (1 + qwen_margin)


def select(candidates, policies):
    finite = [c for c in candidates if c["auxiliary_cost"] is not None]
    if not finite:
        return [candidates[0]["text"]] * len(policies)
    ratio = confidence_ratio(candidates, finite)
    base = np.array([c["first_pass_cost"] for c in finite])
    aux = np.array([c["auxiliary_cost"] for c in finite])
    if not (np.isfinite(base).all() and np.isfinite(aux).all()):
        raise ValueError("Invalid candidate score")
    # Word counts are shared across scorers. Both operate on the same display text.
    length = np.array([max(1, len(c["text"].split())) for c in finite])
    weights = np.array(
        [
            p["weight"]
            * (1 if ratio is None or "threshold" not in p else p["high"] if ratio >= p["threshold"] else p["low"])
            for p in policies
        ]
    )
    reward = np.array([p.get("reward", 0) for p in policies])
    power = np.array([p.get("power", 0) for p in policies])
    combined = (base + weights[:, None] * aux - reward[:, None] * length) / length ** power[:, None]
    return [finite[i]["text"] for i in combined.argmin(axis=1)]


def evaluate(panel, policies, *, name, bootstrap=False):
    """Join reference chunks before scoring and reuse edit counts across policies."""
    refs = scoring.read_jsonl(panel["references"].get_path())
    groups = defaultdict(list)
    for row in refs:
        groups[row["group_id"]].append(row)
    outputs = {}
    with open(panel["candidates"].get_path()) as src:
        for line in src:
            row = json.loads(line)
            key, candidates = row["id"], row["candidates"][:N]
            if not candidates or key in outputs:
                raise ValueError(f"Empty or duplicate candidate list on {key}")
            outputs[key] = select(candidates, policies)
    if len(refs) != len(outputs) or {r["id"] for r in refs} != outputs.keys():
        raise ValueError("Reference and hypothesis IDs differ")

    totals = [Counter() for _ in policies]
    clusters = {}
    normalize = lru_cache(maxsize=4096)(normalize_hf_english)
    for group, rows in groups.items():
        rows.sort(key=lambda r: r["chunk_index"])
        if len({r["chunk_index"] for r in rows}) != len(rows) or len({r["reference"] for r in rows}) != 1:
            raise ValueError(f"Inconsistent scoring group {group}")
        ref = normalize(rows[0]["reference"])
        found = {}
        if bootstrap:
            paired = clusters.setdefault(cc.cluster_id(name, group), np.zeros((len(policies), 2)))
        for i, chunks in enumerate(zip(*(outputs[r["id"]] for r in rows), strict=True)):
            hyp = normalize(" ".join(chunks))
            if hyp not in found:
                current = counts(ref, hyp)
                found[hyp] = {k: current[k] for k in ("ins", "del", "sub", "total", "ref_len")}
            values = found[hyp]
            totals[i].update(values)
            if bootstrap:
                paired[i] += values["total"], values["ref_len"]
    if "fixed_score" in panel:
        if any(v != panel["fixed_score"][k] for k, v in totals[0].items()):
            raise ValueError(f"Frozen baseline does not reproduce on {name}")
    results = [dict(wer=wer([c]), counts=dict(c)) for c in totals]
    if bootstrap:
        intervals = cc.paired_bootstrap(np.stack(list(clusters.values())), [[]] + [[0]] * (len(policies) - 1))
        for result, interval in zip(results, intervals, strict=True):
            if "delta" in interval:
                result.update(delta=interval["delta"], delta_ci=interval["delta_ci"])
    return results, len(clusters)


class TuneAdaptiveRescoringJob(Job):
    def __init__(self, dev, weight, *, version):
        self.dev, self.weight, self.version = dev, weight, version
        self.out_settings = self.output_path("settings.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=4, time=2))

    def run(self):
        grid = policy_grid(self.weight)
        all_trials = [(method, p) for method, trials in grid.items() for p in trials]
        evaluated = {
            name: evaluate(panel, [p for _, p in all_trials], name=name)[0] for name, panel in self.dev.items()
        }
        trials = defaultdict(list)
        for i, (method, policy) in enumerate(all_trials):
            scores = {name: rows[i]["wer"] for name, rows in evaluated.items()}
            trials[method].append(dict(policy=policy, dev_wer=scores, mean_wer=mean(scores.values())))
        selected = {method: min(rows, key=lambda row: row["mean_wer"]) for method, rows in trials.items()}
        winner = min(selected, key=lambda method: selected[method]["mean_wer"])
        Path(self.out_settings.get_path()).write_text(
            json.dumps(dict(selected=selected, winner=winner, trials=trials), indent=2)
        )


class EvalAdaptiveRescoringJob(Job):
    def __init__(self, panel, settings, *, dataset, version):
        self.panel, self.settings, self.dataset, self.version = panel, settings, dataset, version
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=6, time=2))

    def run(self):
        selected = load(self.settings)["selected"]
        results, clusters = evaluate(
            self.panel, [selected[m]["policy"] for m in METHODS], name=self.dataset, bootstrap=True
        )
        Path(self.out_summary.get_path()).write_text(
            json.dumps(dict(clusters=clusters, results=dict(zip(METHODS, results, strict=True))), indent=2)
        )


class AdaptiveRescoringReportJob(Job):
    def __init__(self, settings, panels, *, version):
        self.settings, self.panels, self.version = settings, panels, version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        result = {
            model: dict(settings=load(path), datasets={name: load(v) for name, v in self.panels[model].items()})
            for model, path in self.settings.items()
        }
        lines = [
            "# Adaptive two-pass rescoring pilot",
            "",
            "All methods use the same up-to-16 Qwen candidates and the same cached auxiliary scores. Each method and its settings are selected on the two full development sets. Open ASR WER gives equal weight to all seven sets. These previously inspected test sets provide retrospective evidence.",
            "The gate compares Qwen's margin with the auxiliary's preference for an alternative and picks a lower or higher weight. The word-count method adds a linear word reward or penalty. The length-normalized method divides the summed model cost by a power of word count.",
            "Per-set intervals are unadjusted paired 95% source-cluster intervals. Earnings22 has six recording-level units.",
            "",
            "| Auxiliary | Method | Dev mean WER % | Open ASR mean WER % | Δ vs frozen | Sets improved |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for model, data in result.items():
            scores = data["datasets"]
            baseline = mean(row["results"][FIXED]["wer"] for row in scores.values())
            data["mean_wer"] = means = {m: mean(s["results"][m]["wer"] for s in scores.values()) for m in METHODS}
            for method in METHODS:
                dev = data["settings"]["selected"][method]["mean_wer"]
                wins = sum(r["results"][method]["wer"] < r["results"][FIXED]["wer"] for r in scores.values())
                label = method + (" (dev winner)" if method == data["settings"]["winner"] else "")
                lines.append(
                    f"| {model} | {label} | {dev:.3f} | {means[method]:.3f} | {means[method] - baseline:+.3f} | {wins}/{len(scores)} |"
                )
        for model, data in result.items():
            lines.extend(("", f"## {model}", "", "| Method | Dev-selected parameters |", "|---|---|"))
            for method, row in data["settings"]["selected"].items():
                parameters = ", ".join(f"{key} {value:g}" for key, value in row["policy"].items())
                lines.append(f"| {method} | {parameters} |")
            lines.extend(("", "| Set | Method | WER % | Δ vs frozen [95% CI] | I / D / S |", "|---|---|---:|---|---|"))
            for name, row in data["datasets"].items():
                for method, entry in row["results"].items():
                    delta = "—"
                    if "delta" in entry:
                        low, high = entry["delta_ci"]
                        delta = f"{entry['delta']:+.3f} [{low:+.3f}, {high:+.3f}]"
                    edits = entry["counts"]
                    lines.append(
                        f"| {name} | {method} | {entry['wer']:.3f} | {delta} | {edits['ins']} / {edits['del']} / {edits['sub']} |"
                    )
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(json.dumps(result, indent=2) + "\n")


def run(output_root):
    root = Path(output_root).resolve()
    protocol, _, digest = frozen_protocol(root)
    previous = f"bidirectional-open-asr-v{LEADERBOARD}/{digest[:16]}"
    heldout = load(completed(root / previous / "summary.json"))["datasets"]
    version = analysis_version(sys.modules[__name__], scoring, cc)
    settings, panels = {}, {}
    with ExperimentContext(f"adaptive-rescoring/{digest[:16]}"):
        for slug, model in MODELS:
            dev = {
                name: dict(
                    references=completed(
                        protocol["selected"][QWEN + " | None | standalone | fast"]["dev"][name]["references"]
                    ),
                    candidates=completed(
                        root
                        / "bidirectional-rescoring"
                        / digest[:16]
                        / name
                        / f"speech-qwen-primary/rescore-with-{slug}/rescored-candidates.jsonl"
                    ),
                )
                for name in protocol["dev_datasets"]
            }
            weights = {
                r["scale"]
                for name in PUBLIC_SUITE
                for r in heldout[name]["rows"]
                if (r["model"], r["lm"]) == (QWEN, model)
            }
            (weight,) = weights
            with ExperimentContext(slug):
                tune = TuneAdaptiveRescoringJob(dev, weight, version=version)
                tune.add_alias("development")
                settings[model] = tune.out_settings
                tk.register_output("settings.json", tune.out_settings)
                panels[model] = {}
                for name in PUBLIC_SUITE:
                    (fixed,) = [r for r in heldout[name]["rows"] if (r["model"], r["lm"]) == (QWEN, model)]
                    src = Path(gs.ALIAS_DIR) / previous / name / "speech-qwen-primary" / f"rescore-with-{slug}"
                    refs = completed(cc.parameters_flat(src / "scoring")["references"])
                    if sha(refs.get_path()) != fixed["reference_sha256"]:
                        raise ValueError("Frozen reference changed")
                    inputs = dict(
                        references=refs,
                        candidates=completed(cc.parameters_flat(src / "selection")["candidates"]),
                        fixed_score=fixed["summary"],
                    )
                    with ExperimentContext(name):
                        job = EvalAdaptiveRescoringJob(inputs, tune.out_settings, dataset=name, version=version)
                        job.add_alias("scoring")
                        panels[model][name] = job.out_summary
        report = AdaptiveRescoringReportJob(settings, panels, version=version)
        report.add_alias("report")
        tk.register_output("report.md", report.out_report)
        tk.register_output("summary.json", report.out_summary)
    register_job_report("reports/asr-lm/adaptive-rescoring.md", report.out_report, title="Adaptive rescoring pilot")
    return report

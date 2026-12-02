"""Reference-selected fusion weights from saved scores and one-pass outputs."""

import json
import math
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean

from sisyphus import Job, Task, gs, tk

from . import benchmark_scoring as scoring, granite_qwen_direction as direction
from .acoustic_prefix_experiments import PILOT_SIZE, pilot_references
from .bidirectional_evaluation import LEADERBOARD, PUBLIC_SUITE
from .bidirectional_experiments import N
from .bidirectional_rescoring import pick_candidate
from .controlled_comparison import parameters_flat
from .experiment_context import ExperimentContext
from .hf_scoring import normalize_hf_english
from .job_reports import register_job_report
from .labelsync_fusion_experiments import RASR_COMMIT
from .public_pilots import analysis_version, completed, frozen_protocol, sha


GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0)
MODELS = (("granite-ctc", "Granite CTC"), ("cohere", "Cohere Transcribe"))


def positive_weight_winners(candidates):
    """Return candidates minimizing a + weight*b over a nonzero-width positive interval."""
    slopes = {}
    for i, candidate in enumerate(candidates):
        slope, intercept = candidate["auxiliary_cost"], candidate["first_pass_cost"]
        if slope is None:
            continue
        if not (math.isfinite(slope) and math.isfinite(intercept)):
            raise ValueError("Invalid candidate score")
        slopes[slope] = min((intercept, i), slopes.get(slope, (math.inf, i)))
    hull = []
    for slope in sorted(slopes, reverse=True):
        intercept, i = slopes[slope]
        while hull:
            old_slope, old_intercept, _, old_start = hull[-1]
            start = (intercept - old_intercept) / (old_slope - slope)
            if start > old_start:
                break
            hull.pop()
        hull.append((slope, intercept, i, start if hull else -math.inf))
    ends = [row[-1] for row in hull[1:]] + [math.inf]
    return [i for (_, _, i, start), end in zip(hull, ends) if end > max(start, 0)]


def best(counts):
    return min(counts, key=lambda count: count["total"])


def add(totals, edits):
    totals.update({k: edits[k] for k in ("total", "ref_len", "ins", "del", "sub")})


class FusionScaleOracleJob(Job):
    def __init__(self, panels, one_pass, *, version):
        self.panels, self.one_pass, self.version = panels, one_pass, version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=8, time=2))

    def run(self):
        normalize = lru_cache(maxsize=4096)(normalize_hf_english)
        edit_counts = lru_cache(maxsize=4096)(direction.counts)
        results, one_pass = {}, {}
        for dataset, panels in self.panels.items():
            results[dataset] = {name: self.two_pass(panel, normalize, edit_counts) for name, panel in panels.items()}
        for dataset, panels in self.one_pass.items():
            one_pass[dataset] = {name: self.online(panel, normalize, edit_counts) for name, panel in panels.items()}

        lines = [
            "# Oracle fusion weights and standalone routing",
            "",
            "An oracle chooses the output with the fewest reference edits for each utterance. WER uses the winning output's compound-normalized reference denominator.",
            "The two-pass scale oracle varies the weight in Qwen beam cost + weight × auxiliary cost with the same 16-candidate pool. The interval oracle includes every candidate that wins over a positive-width interval of weights and the tested grid winners, including standalone Qwen at zero.",
            "The grid includes 0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, and 4. N-best uses the entire same pool. Standalone routing can also choose the auxiliary model's own output.",
            "Earnings22 uses reference recordings and is outside this utterance-level oracle comparison.",
            "",
            "## Held-out two-pass averages",
            "",
            "| Auxiliary | Standalone routing | Frozen two-pass | Grid scale oracle | Interval scale oracle | Full n-best oracle | Scale oracle + auxiliary standalone |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        keys = ("routing", "fixed", "grid", "interval", "nbest", "either")
        for _, name in MODELS:
            lines.append(
                f"| {name} | "
                + " | ".join(f"{mean(r[name]['wer'][k] for r in results.values()):.3f}" for k in keys)
                + " |"
            )
        for dataset, panels in results.items():
            lines.extend(
                (
                    "",
                    f"### {dataset}",
                    "",
                    "| Auxiliary | Standalone routing | Frozen two-pass | Grid oracle | Interval oracle | N-best oracle | Scale oracle + auxiliary standalone |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                )
            )
            for name, values in panels.items():
                lines.append(f"| {name} | " + " | ".join(f"{values['wer'][k]:.3f}" for k in keys) + " |")
        lines.extend(
            (
                "",
                "## One-pass scale oracle on development pilots",
                "",
                "The oracle picks among actual saved one-pass outputs at the tested weights, with standalone Qwen at weight zero. Every row uses the same 128-utterance sample as the alignment-fusion pilot.",
                "",
                "| Dataset | Auxiliary | Best fixed tested weight | Best fixed WER % | Scale oracle WER % | Standalone routing WER % |",
                "|---|---|---:|---:|---:|---:|",
            )
        )
        for dataset, panels in one_pass.items():
            for name, row in panels.items():
                lines.append(
                    f"| {dataset} | {name} | {row['best_weight']:g} | {row['best_wer']:.3f} | {row['wer']['oracle']:.3f} | {row['wer']['routing']:.3f} |"
                )
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(
            json.dumps(dict(two_pass=results, one_pass=one_pass), indent=2) + "\n"
        )

    @staticmethod
    def two_pass(panel, normalize, edit_counts):
        refs = direction.keyed(panel["references"])
        aux = direction.keyed(panel["auxiliary"])
        totals = {k: Counter() for k in ("routing", "fixed", "grid", "interval", "nbest", "either")}
        seen = set()
        cells = 0
        with open(panel["candidates"].get_path()) as src:
            for line in src:
                row = json.loads(line)
                key, candidates = row["id"], row["candidates"][:N]
                if key in seen or not candidates:
                    raise ValueError("Duplicate utterance or empty candidate pool")
                seen.add(key)
                ref = normalize(refs[key]["reference"])
                edits = {c["text"]: edit_counts(ref, normalize(c["text"])) for c in candidates}
                aux_edits = edit_counts(ref, normalize(aux[key]["text"]))
                winners = positive_weight_winners(candidates)
                fixed = pick_candidate(candidates, scale=panel["weight"], speech_policy=None)
                grid = [pick_candidate(candidates, scale=w, speech_policy=None) for w in GRID]
                interval = best([edits[candidates[i]["text"]] for i in (0, *winners)])
                grid_best = best([edits[c["text"]] for c in grid])
                # The exact selector hull ignores zero-width intervals. Fixed-grid
                # ties still count as selectable through the tested implementation.
                interval = best((interval, grid_best, edits[fixed["text"]]))
                add(totals["routing"], best((edits[candidates[0]["text"]], aux_edits)))
                add(totals["fixed"], edits[fixed["text"]])
                add(totals["grid"], grid_best)
                add(totals["interval"], interval)
                add(totals["nbest"], best(edits.values()))
                add(totals["either"], best((interval, aux_edits)))
                cells += len(set((0, *winners)))
        if seen != refs.keys() or seen != aux.keys():
            raise ValueError("Different reference, audio or hypothesis coverage")
        if any(totals["fixed"][k] != panel["fixed_score"][k] for k in totals["fixed"]):
            raise ValueError("Frozen two-pass scoring differs from saved result")
        return dict(
            wer={k: direction.wer([r]) for k, r in totals.items()},
            totals=dict(totals),
            mean_interval_candidates=cells / len(seen),
        )

    @staticmethod
    def online(panel, normalize, edit_counts):
        rows = {scale: direction.keyed(path) for scale, path in panel["outputs"].items()}
        aux = direction.keyed(panel["auxiliary"])
        totals = {key: Counter() for key in (*rows, "oracle", "routing")}
        for row in pilot_references(panel["references"], PILOT_SIZE):
            key, ref = row["id"], normalize(row["reference"])
            edits = {scale: edit_counts(ref, normalize(hyp[key]["text"])) for scale, hyp in rows.items()}
            for scale, count in edits.items():
                add(totals[scale], count)
            add(totals["oracle"], best(edits.values()))
            add(totals["routing"], best((edits[0.0], edit_counts(ref, normalize(aux[key]["text"])))))
        wers = {k: direction.wer([r]) for k, r in totals.items()}
        best_weight = min((w for w in rows if w), key=lambda w: wers[w])
        return dict(wer=wers, best_weight=best_weight, best_wer=wers[best_weight])


def run(output_root):
    root = Path(output_root).resolve()
    protocol, _, digest = frozen_protocol(root)
    run_prefix = f"bidirectional-open-asr-v{LEADERBOARD}/{digest[:16]}"
    data = json.loads((root / run_prefix / "summary.json").read_text())["datasets"]
    panels = {}
    for dataset in PUBLIC_SUITE:
        if dataset == "earnings22-cleaned":
            continue
        panel = panels[dataset] = {}
        for slug, model in MODELS:
            rows = {(r["model"], r["lm"]): r for r in data[dataset]["rows"]}
            fixed, aux = rows[direction.QWEN, model], rows[model, "None"]
            src = Path(gs.ALIAS_DIR) / run_prefix / dataset
            aux_params = parameters_flat(src / f"{slug}-primary/standalone/scoring")
            selection = parameters_flat(src / f"speech-qwen-primary/rescore-with-{slug}/selection")
            refs = completed(aux_params["references"])
            if (
                sha(refs.get_path()) != fixed["reference_sha256"]
                or fixed["reference_sha256"] != aux["reference_sha256"]
            ):
                raise ValueError("Different raw references in the routing comparison")
            panel[model] = dict(
                references=refs,
                auxiliary=completed(aux_params["hypotheses"]),
                candidates=completed(selection["candidates"]),
                weight=fixed["scale"],
                fixed_score=fixed["summary"],
            )

    pilots = root / "qwen-acoustic-prefix" / RASR_COMMIT[:8] / digest[:16] / "granite-ctc"
    cohere = root / "labelsync-fusion" / RASR_COMMIT[:8] / digest[:16]
    online = {}
    granite_dev = protocol["selected"]["Granite CTC | None | standalone | fast"]["dev"]
    for dataset in protocol["dev_datasets"]:
        granite = granite_dev[dataset]
        references = completed(granite["references"])
        qwen = completed(cohere / "qwen-primary" / dataset / "scale-0/hypotheses.jsonl")
        online[dataset] = {
            "Granite CTC": dict(
                references=references,
                auxiliary=completed(granite["hypotheses"]),
                outputs={
                    0.0: qwen,
                    **{w: completed(pilots / dataset / f"scale-{w:g}/hypotheses.jsonl") for w in (0.1, 0.25, 0.5, 1.0)},
                },
            ),
            "Cohere Transcribe": dict(
                references=references,
                auxiliary=completed(cohere / "cohere-primary" / dataset / "scale-0/hypotheses.jsonl"),
                outputs={
                    0.0: qwen,
                    **{
                        w: completed(cohere / "qwen-primary" / dataset / f"scale-{w:g}/hypotheses.jsonl")
                        for w in (0.1, 0.25, 0.5)
                    },
                },
            ),
        }
    with ExperimentContext(f"fusion-scale-oracle/{digest[:16]}"):
        report = FusionScaleOracleJob(
            panels, online, version=analysis_version(sys.modules[__name__], scoring, direction)
        )
        report.add_alias("report")
        tk.register_output("report.md", report.out_report)
        tk.register_output("summary.json", report.out_summary)
    register_job_report("reports/asr-lm/fusion-scale-oracle.md", report.out_report, title="Oracle fusion weights")
    return report

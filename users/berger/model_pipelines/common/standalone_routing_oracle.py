"""Reference-routed standalone outputs for the public Open ASR suite."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from sisyphus import Job, Task, tk

from . import benchmark_scoring
from .bidirectional_evaluation import LEADERBOARD, PUBLIC_SUITE
from .experiment_context import ExperimentContext
from .granite_qwen_direction import GRANITE, QWEN, keyed, wer
from .job_reports import register_job_report
from .public_pilots import analysis_version, completed, frozen_protocol


COHERE = "Cohere Transcribe"
PAIRS = ((QWEN, GRANITE), (QWEN, COHERE))


class StandaloneRoutingOracleJob(Job):
    def __init__(self, panels, *, version):
        self.panels, self.version = panels, version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=8, time=2))

    def run(self):
        results = {}
        for dataset, panel in self.panels.items():
            systems = {model: keyed(path) for model, path in panel["standalone"].items()}
            ids = next(iter(systems.values())).keys()
            if any(rows.keys() != ids for rows in systems.values()):
                raise ValueError(f"Different scoring units on {dataset}")
            standalone = {model: wer([row["counts"] for row in rows.values()]) for model, rows in systems.items()}

            def route(models):
                chosen, hits = [], Counter()
                for key in ids:
                    winner = min(models, key=lambda model: systems[model][key]["counts"]["total"])
                    chosen.append(systems[winner][key]["counts"])
                    hits[winner] += 1
                return dict(wer=wer(chosen), selected=dict(hits))

            results[dataset] = dict(
                unit="recording" if dataset == "earnings22-cleaned" else "utterance",
                count=len(ids),
                standalone=standalone,
                full_oracle=route(tuple(systems)),
                pairs={
                    aux: dict(
                        better_standalone=min(standalone[primary], standalone[aux]),
                        two_pass=panel["two_pass"][aux],
                        **route((primary, aux)),
                    )
                    for primary, aux in PAIRS
                },
            )

        lines = [
            "# Open ASR standalone routing oracle",
            "",
            "The oracle picks the standalone transcript with the fewest reference edits for each scoring unit. Ties go to the first model in the pair. It uses reference text and is an upper-bound diagnostic for routing among these outputs.",
            "Two-pass columns use fixed Qwen-first results. All rows use the same prepared data and compound-equivalence scorer. Earnings22 has recording-level references and is shown separately.",
            "",
            "| Dataset | Units | Qwen / Granite standalone (best) | Qwen + Granite two-pass | Qwen / Granite routing oracle | Qwen / Cohere standalone (best) | Qwen + Cohere two-pass | Qwen / Cohere routing oracle | All standalones oracle |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]

        def values(result):
            return [result["pairs"][aux][k] for _, aux in PAIRS for k in ("better_standalone", "two_pass", "wer")] + [
                result["full_oracle"]["wer"]
            ]

        for dataset, result in results.items():
            label = f"{dataset} (recording)" if result["unit"] == "recording" else dataset
            lines.append(f"| {label} | {result['count']:,} | " + " | ".join(f"{w:.3f}" for w in values(result)) + " |")
        average = [mean(v) for v in zip(*(values(r) for r in results.values() if r["unit"] == "utterance"))]
        lines.append(
            "| **Equal-weight mean (six utterance-scored sets)** | — | "
            + " | ".join(f"{w:.3f}" for w in average)
            + " |"
        )
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(json.dumps(results, indent=2) + "\n")


def run(output_root):
    root = Path(output_root).resolve()
    _, _, digest = frozen_protocol(root)
    source = completed(root / f"bidirectional-open-asr-v{LEADERBOARD}" / digest[:16] / "summary.json")
    data = json.loads(Path(source.get_path()).read_text())["datasets"]
    panels = {}
    for dataset in PUBLIC_SUITE:
        rows = data[dataset]["rows"]
        if len({r["reference_sha256"] for r in rows}) != 1 or len({r["normalizer"] for r in rows}) != 1:
            raise ValueError(f"Different references or normalizers on {dataset}")
        standalone = {r["model"]: completed(r["segments"]) for r in rows if r["lm"] == "None"}
        two_pass = {r["lm"]: r["wer"] for r in rows if r["model"] == QWEN and r["lm"] in {aux for _, aux in PAIRS}}
        panels[dataset] = dict(standalone=standalone, two_pass=two_pass)

    from . import granite_qwen_direction

    with ExperimentContext(f"standalone-routing-oracle/{digest[:16]}"):
        report = StandaloneRoutingOracleJob(
            panels, version=analysis_version(sys.modules[__name__], benchmark_scoring, granite_qwen_direction)
        )
        report.add_alias("report")
        tk.register_output("report.md", report.out_report)
        tk.register_output("summary.json", report.out_summary)
    register_job_report(
        "reports/asr-lm/standalone-routing-oracle.md", report.out_report, title="Standalone routing oracle"
    )
    return report

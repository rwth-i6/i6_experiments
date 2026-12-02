"""Backfill Urgent24 for frozen experiments and consolidate seven-set WERs."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from sisyphus import Job, Task, tk

from . import benchmark_scoring, controlled_comparison as cc, possessive_evaluation as possessive
from .bidirectional_evaluation import LEADERBOARD, PUBLIC_SUITE, stage
from .experiment_context import ExperimentContext
from .job_reports import register_job_report
from .possessive_reconstruction import ScorePossessiveEditsJob
from .public_pilots import analysis_version, completed, frozen_protocol, sha


DATASET = "urgent24"


def load(path):
    return json.loads(Path(path.get_path()).read_text())


class OpenAsrOverviewJob(Job):
    def __init__(self, early, backfill, possessives, panel, bidirectional, labelsync, *, version):
        self.early, self.backfill = early, backfill
        self.possessives, self.panel = possessives, panel
        self.bidirectional, self.labelsync, self.version = bidirectional, labelsync, version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")
        self.out_possessive_hypotheses = self.output_path("possessive-hypotheses", directory=True)

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=2, mem=8, time=2))

    def run(self):
        old, new = load(self.early), load(self.backfill)
        if old["partition"] != "evaluation" or new["partition"] != "evaluation":
            raise ValueError("Expected held-out scoring snapshots")
        if {r["dataset"] for r in new["records"]} != {DATASET}:
            raise ValueError("Unexpected Urgent24 backfill coverage")

        tables = []

        def append(primary, auxiliary, method, scores):
            if set(scores) != set(PUBLIC_SUITE):
                raise ValueError(f"Incomplete seven-set coverage for {primary}, {auxiliary}, {method}")
            tables.append(
                dict(
                    primary=primary, auxiliary=auxiliary, method=method, per_set=scores, mean_wer=mean(scores.values())
                )
            )

        early_rows = defaultdict(dict)
        for r in [*old["records"], *new["records"]]:
            name, family = r["dataset"], r["family"]
            if name in PUBLIC_SUITE:
                if name in early_rows[family] or r["status"] != "complete" or r["normalizer"] != cc.NORMALIZER:
                    raise ValueError(f"Invalid frozen score for {family} on {name}")
                early_rows[family][name] = r["summary"]["wer_percent"]
        for family, scores in sorted(early_rows.items()):
            primary, auxiliary, method = family.split(" | ")
            append(primary, auxiliary, f"{method.capitalize()} (controlled)", scores)

        directory = Path(self.out_possessive_hypotheses.get_path())
        directory.mkdir(parents=True, exist_ok=True)
        urgent_possessive = possessive.score_panel(DATASET, self.panel, directory, margin=possessive.MARGIN)
        poss = load(self.possessives)
        if poss["margin_nats"] != possessive.MARGIN or DATASET in poss["panels"]:
            raise ValueError("Unexpected frozen possessive experiment")
        poss_panels = dict(poss["panels"], **{DATASET: urgent_possessive})
        for condition, aux in (
            ("Native Granite", "None"),
            ("Native + text rule", "None"),
            ("Two-pass + reconstruction", "Speech Qwen 1.7B"),
        ):
            append(
                "Granite CTC",
                aux,
                condition,
                {
                    n: next(r["wer"] for r in poss_panels[n]["conditions"] if r["condition"] == condition)
                    for n in PUBLIC_SUITE
                },
            )

        bidir = load(self.bidirectional)["datasets"]
        for row in bidir[PUBLIC_SUITE[0]]["rows"]:
            primary, aux = row["model"], row["lm"]
            method = "Standalone (candidate generation)" if aux == "None" else "Two-pass (bidirectional study)"
            append(
                primary,
                aux,
                method,
                {
                    name: next(r["wer"] for r in bidir[name]["rows"] if (r["model"], r["lm"]) == (primary, aux))
                    for name in PUBLIC_SUITE
                },
            )

        labelsync = load(self.labelsync)["datasets"]
        for row in labelsync[PUBLIC_SUITE[0]]["rows"]:
            primary, aux = row["model"], row["lm"]
            if row["method"] == "Two pass":
                continue  # These are the same bidirectional two-pass results above.
            append(
                primary,
                aux,
                f"{row['method']} (label-synchronous)",
                {
                    n: next(
                        r["wer"] for r in labelsync[n]["rows"] if (r["model"], r["method"]) == (primary, row["method"])
                    )
                    for n in PUBLIC_SUITE
                },
            )

        # Preserve the frozen controlled comparison's paired per-set evidence for the new set.
        urgent = cc.compare_dataset(DATASET, new["records"])
        lines = [
            "# Open ASR seven-set comparison",
            "",
            "WER averages give each of the seven test sets equal weight. Urgent24 uses the same prepared data as the bidirectional study.",
            "The controlled and possessive recipes use their original frozen settings. Standalone rows from different search recipes identify their provenance in the Method column.",
            "",
            "| Primary | Auxiliary | Method | Open ASR mean WER % | Urgent24 WER % |",
            "|---|---|---|---:|---:|",
        ]
        for row in sorted(tables, key=lambda r: (r["auxiliary"] != "None", r["primary"], r["mean_wer"])):
            lines.append(
                f"| {row['primary']} | {row['auxiliary']} | {row['method']} | {row['mean_wer']:.3f} | {row['per_set'][DATASET]:.3f} |"
            )
        lines.extend(
            (
                "",
                "## Urgent24 possessive reconstruction",
                "",
                "| Condition | WER % | Restored possessives | Damaged correct ‘is’ |",
                "|---|---:|---:|---:|",
            )
        )
        for row in urgent_possessive["conditions"]:
            attrs = row["attribution"]
            lines.append(
                f"| {row['condition']} | {row['wer']:.3f} | {attrs.get('restored_s', 0)} | {attrs.get('damaged_is', 0)} |"
            )
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(
            json.dumps(
                dict(
                    datasets=PUBLIC_SUITE,
                    rows=tables,
                    urgent24_controlled=urgent,
                    urgent24_possessive=urgent_possessive,
                ),
                indent=2,
            )
            + "\n"
        )


def run(output_root):
    from i6_experiments.users.berger.configs.model_combination.experiments.open_asr import (
        controlled_evaluation,
        scoring_version,
    )

    root = Path(output_root).resolve()
    protocol, frozen, digest = frozen_protocol(root)
    short_digest = digest[:16]
    earlier = root / "controlled-evaluation" / short_digest
    bidir = root / f"bidirectional-open-asr-v{LEADERBOARD}" / short_digest
    manifest = completed(bidir / DATASET / "dataset-manifest.json")
    prepared = Path(manifest.get_path()).parent
    data = SimpleNamespace(
        out_dataset=completed(prepared / "dataset"),
        out_references=completed(prepared / "references.jsonl"),
        out_manifest=manifest,
    )
    reviewed = completed(earlier / "evaluation.json")
    frozen_possessives = completed(root / "possessive-evaluation" / short_digest / "summary.json")
    if load(frozen_possessives)["frozen_comparison_sha256"] != sha(earlier / "comparison.json"):
        raise ValueError("The controlled and possessive results use different frozen comparisons")

    prefix = f"urgent24-backfill/{short_digest}"
    evaluation = controlled_evaluation.run(
        protocol_file=frozen.get_path(),
        datasets={DATASET: data},
        output_root=root,
        backfill_prefix=f"{prefix}/controlled",
    )
    entries = {row["family"]: row for row in evaluation["entries"]}
    expected = {choice["family"] for name, choice in protocol["selected"].items() if name.endswith(" | fast")}
    if entries.keys() != expected:
        raise ValueError("Incomplete frozen controlled backfill")
    literal, speech = entries[possessive.GRANITE], entries[possessive.SPEECH]
    source = protocol["selected"][possessive.GRANITE + " | fast"]["dev"][cc.DEV[0]]
    selection = stage(source, "SelectSpeechNbestJob")["parameters"]
    scoring = stage(source, "ScoreSpeechNbestJob")["parameters"]

    version = analysis_version(sys.modules[__name__], possessive, cc, benchmark_scoring)
    audit = load(completed(root / "convention-audit" / short_digest / "summary.json"))
    native_record = next(
        r
        for r in audit["sources"]
        if r["family"] == "Granite CTC | None | native" and r["dataset"] == "librispeech-test-other"
    )
    native_args = cc.parameters_flat(Path(native_record["files"]["hypotheses"]["path"]).parents[1])
    with ExperimentContext(f"{prefix}/possessive"):
        native = controlled_evaluation.instantiate(
            dict(job_type="HfBenchmarkRecogJob", parameters=native_args), dataset=data.out_dataset
        )
        native.rqmt.update(gpu_mem=48, sbatch_args=["-p", "gpu_48gb"])
        native.add_alias("native-granite")
        native_score = benchmark_scoring.ScoreBenchmarkJob(
            data.out_references, native.out_hypotheses, code_version=scoring_version()
        )
        native_score.add_alias("native-scoring")
        edits = ScorePossessiveEditsJob(
            data.out_dataset,
            literal["hypotheses"],
            completed(scoring["speech_repo"]),
            policy=selection["policy"],
            batch_size=scoring["batch_size"],
            code_version=version,
        )
        edits.add_alias("edit-scoring")
        tk.register_output("edits.jsonl", edits.out_scores)
        panel = dict(
            references=data.out_references,
            native=native.out_hypotheses,
            literal=literal["hypotheses"],
            speech=speech["hypotheses"],
            edits=edits.out_scores,
            controls={0: native_score.out_summary, 2: literal["score"], 4: speech["score"]},
        )

    with ExperimentContext(prefix):
        report = OpenAsrOverviewJob(
            reviewed,
            evaluation["evidence"].out_snapshot,
            frozen_possessives,
            panel,
            completed(bidir / "summary.json"),
            completed(root / "qwen-cohere-comparison" / short_digest / "summary.json"),
            version=version,
        )
        report.add_alias("report")
        tk.register_output("summary.json", report.out_summary)
        tk.register_output("report.md", report.out_report)
    register_job_report(
        "reports/asr-lm/open-asr-seven-set.md", report.out_report, title="Open ASR seven-set comparison"
    )
    return report

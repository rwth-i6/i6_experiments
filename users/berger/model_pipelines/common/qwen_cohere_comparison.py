"""Paired public comparison of the completed Qwen–Cohere runs."""

import json
import math
import sys
from pathlib import Path

from sisyphus import Job, Task, tk

from . import audio_provenance, controlled_comparison as comparison
from .bidirectional_evaluation import LEADERBOARD, PUBLIC_SUITE
from .experiment_context import ExperimentContext
from .job_reports import register_job_report
from .labelsync_fusion_evaluation import HELDOUT, NAMES, RASR_COMMIT, SCALES
from .public_pilots import analysis_version, completed, frozen_protocol


def load(path):
    return json.loads(Path(path.get_path()).read_text())


def timing(paths):
    stages = [load(path) for path in paths]
    duration = stages[0]["audio_seconds"]
    if not all(math.isclose(row["audio_seconds"], duration, abs_tol=0.01) for row in stages):
        raise ValueError("Timing stages cover different audio durations")
    return dict(
        rtf=sum(row["rtf"] for row in stages),
        audio_seconds=duration,
        elapsed_seconds=sum(row["elapsed_seconds"] for row in stages),
        split_segments=stages[0].get("split_segments"),
        unterminated=stages[0].get("unterminated"),
    )


class QwenCohereComparisonJob(Job):
    def __init__(self, panels, *, version):
        self.panels, self.version = panels, version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=2, mem=8, time=2))

    def run(self):
        datasets = {}
        for name, panel in self.panels.items():
            records = []
            for row in panel:
                score = load(row["score"])
                records.append(
                    dict(
                        row,
                        score=row["score"].get_path(),
                        segments=row["segments"].get_path(),
                        summary=score,
                        reference_sha256=comparison.sha256(row["references"].get_path()),
                        references=row["references"].get_path(),
                        dataset_paths=[row["audio"].get_path()],
                        audio=row["audio"].get_path(),
                        normalizer=score["normalizer_revision"],
                        timing=timing(row["timing"]),
                    )
                )
            datasets[name] = comparison.compare_dataset(name, records)

        lines = [
            "# Qwen-ASR 1.7B and Cohere Transcribe on public held-out data",
            "",
            "The seven Open ASR sets have equal weight in the mean WER. Pooled RTF divides summed recognition seconds by summed audio seconds.",
            "Standalone and one-pass runs use beam 8. Two-pass runs use up to 16 candidates and their respective dev-frozen weights.",
            "Two-pass RTF sums candidate generation and rescoring. The recorded timings have different scopes across recipes and are hardware-dependent.",
            "The paired 95% intervals use shared cluster resamples. Each resample compares fusion with the lower WER of the two beam-8 controls.",
            "Intervals are exploratory and unadjusted. Earnings22 has six recording-level units. Unknown recording IDs are resampled by scoring unit.",
            "",
            "| Primary | Method | Weight | Open ASR mean WER % | Pooled RTF |",
            "|---|---|---:|---:|---:|",
        ]
        means = []
        for prototype in datasets[PUBLIC_SUITE[0]]["rows"]:
            matching = [
                next(
                    r
                    for r in datasets[name]["rows"]
                    if (r["model"], r["method"]) == (prototype["model"], prototype["method"])
                )
                for name in PUBLIC_SUITE
            ]
            mean = sum(r["wer"] for r in matching) / len(matching)
            rtf = sum(r["timing"]["elapsed_seconds"] for r in matching) / sum(
                r["timing"]["audio_seconds"] for r in matching
            )
            means.append(
                dict(model=prototype["model"], method=prototype["method"], scale=prototype["scale"], wer=mean, rtf=rtf)
            )
            lines.append(
                f"| {prototype['model']} | {prototype['method']} | {prototype['scale']:g} | {mean:.3f} | {rtf:.3f} |"
            )

        for name, result in datasets.items():
            lines.extend(
                (
                    "",
                    f"## {name}",
                    "",
                    f"{result['n_scoring_units']} scoring units, {result['n_clusters']} clusters.",
                    result["uncertainty_warning"] or "",
                    "",
                    "| Primary | Method | Weight | WER % | Δ vs better standalone [95% CI] | RTF |",
                    "|---|---|---:|---:|---|---:|",
                )
            )
            for row in result["rows"]:
                delta = "—"
                if "delta" in row:
                    lo, hi = row["delta_ci"]
                    delta = f"{row['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                lines.append(
                    f"| {row['model']} | {row['method']} | {row['scale']:g} | {row['wer']:.3f} | {delta} | {row['timing']['rtf']:.3f} |"
                )
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(
            json.dumps(dict(open_asr=means, datasets=datasets), indent=2) + "\n"
        )


def run(output_root):
    root = Path(output_root).resolve()
    _, _, digest = frozen_protocol(root)
    evaluation = root / f"labelsync-fusion-evaluation/{RASR_COMMIT[:8]}/{digest[:16]}"
    two_pass = root / f"bidirectional-open-asr-v{LEADERBOARD}/{digest[:16]}"
    prior = load(completed(two_pass / "summary.json"))["datasets"]
    panels = {}

    def row(primary, auxiliary, method, scale, score, timings, audio):
        score = completed(score)
        job = Path(score.get_path()).parents[1]
        return dict(
            model=primary,
            lm=auxiliary,
            method=method,
            scale=scale,
            score=score,
            segments=completed(job / "output/segments.jsonl"),
            timing=[completed(p) for p in timings],
            audio=completed(audio),
            references=completed(comparison.parameters_flat(job)["references"]),
        )

    for dataset in (*PUBLIC_SUITE, *HELDOUT):
        panels[dataset] = panel = []
        for primary, scale in SCALES.items():
            model = NAMES[primary]
            auxiliary = next(m for m in NAMES.values() if m != model)
            for weight in (0.0, scale):
                source = evaluation / dataset / f"{primary}-primary/scale-{weight:g}"
                score, speed = source / "wer.json", source / "runtime.json"
                audio = comparison.parameters_flat(speed.resolve(strict=True).parents[1])["dataset"]
                panel.append(
                    row(
                        model,
                        auxiliary if weight else "None",
                        "One pass" if weight else "Standalone",
                        weight,
                        score,
                        [speed],
                        audio,
                    )
                )
            if dataset in PUBLIC_SUITE:
                source = two_pass / dataset / ("speech-qwen-primary" if primary == "qwen" else "cohere-primary")
                rescore = source / ("rescore-with-cohere" if primary == "qwen" else "fusion")
                rescore_time = (rescore if primary == "qwen" else source) / "rescoring-runtime.json"
                generation_time = source / "generation-runtime.json"
                generator_audio = comparison.parameters_flat(generation_time.resolve(strict=True).parents[1])["dataset"]
                (result,) = [r for r in prior[dataset]["rows"] if (r["model"], r["lm"]) == (model, auxiliary)]
                panel.append(
                    row(
                        model,
                        auxiliary,
                        "Two pass",
                        result["scale"],
                        rescore / "summary.json",
                        [generation_time, rescore_time],
                        generator_audio,
                    )
                )

    version = analysis_version(sys.modules[__name__], audio_provenance, comparison)
    with ExperimentContext(f"qwen-cohere-comparison/{digest[:16]}"):
        report = QwenCohereComparisonJob(panels, version=version)
        report.add_alias("report")
        tk.register_output("summary.json", report.out_summary)
        tk.register_output("report.md", report.out_report)
    register_job_report(
        "reports/asr-lm/qwen-cohere-comparison.md", report.out_report, title="Public Qwen–Cohere comparison"
    )
    return report

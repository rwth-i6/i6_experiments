"""Transfer the completed Qwen and Cohere one-pass settings to held-out audio."""

import json
import sys
from pathlib import Path

from sisyphus import Job, Task, gs, tk

from ...data.loquacious_benchmark import FILTERS, LoquaciousSubsetJob
from . import benchmark_scoring, labelsync_fusion
from .bidirectional_evaluation import LEADERBOARD, PUBLIC_SUITE, stage
from .controlled_comparison import parameters_flat
from .experiment_context import ExperimentContext
from .job_reports import register_job_report
from .labelsync_fusion_experiments import NAMES, RASR_COMMIT
from .public_pilots import analysis_version, completed, frozen_protocol


SCALES = {"qwen": 0.5, "cohere": 0.1}
HOURS = {"gigaspeech-cleaned": 72, "spgispeech": 150}
HELDOUT = ("librispeech-test-clean", "librispeech-test-other", "loquacious-test")
# The first held-out graph hashed report code into the decode and score jobs.
# Reuse those jobs only for the exact unchanged recognition and scoring sources.
COMPLETED_RUNTIME = "f91850801737546ae926455cd9c57a040b5b5847764a5176b549ea74840a8762"
COMPLETED_JOB_VERSION = "fcd9cebd2272d74f1f6c2c839ca5918aa38e0fb95b7d401c3d1645edda58f285"


class EvalLabelsyncFusionJob(labelsync_fusion.LabelsyncFusionJob):
    max_audio_samples = 40 * 16000

    def __init__(self, *, hours, **kwargs):
        super().__init__(**kwargs)
        self.hours = hours

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=2, mem=48, gpu=1, gpu_mem=48, time=self.hours, sbatch_args=["-p", "gpu_48gb"]))


def load(path):
    return json.loads(Path(path.get_path()).read_text())


class LabelsyncEvaluationReportJob(Job):
    def __init__(self, panels, previous, *, version):
        self.panels, self.previous, self.version = panels, previous, version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        prior = load(self.previous)["datasets"]
        data = {}
        for name, panel in self.panels.items():
            rows = [
                dict(row, score=load(row["score"]), timing=load(row["timing"]) if row["timing"] else None)
                for row in panel
            ]
            # ScoreBenchmarkJob verifies matched reference and hypothesis IDs.
            # Compound equivalence can change ref_len for the same scored units.
            if len(rows) != 4 or len({row["score"]["num_scoring_units"] for row in rows}) != 1:
                raise ValueError(f"Inconsistent evaluation coverage for {name}")
            best = min(row["score"]["wer_percent"] for row in rows if row["scale"] == 0)
            previous = {(r["model"], r["lm"]): r["wer"] for r in prior[name]["rows"]} if name in prior else {}
            for row in rows:
                primary = NAMES[row["primary"]]
                auxiliary = next(model for model in NAMES.values() if model != primary)
                row["two_pass_wer"] = previous.get((primary, auxiliary)) if row["scale"] else None
                row["delta_vs_best_standalone"] = row["score"]["wer_percent"] - best
            data[name] = rows

        average = []
        for key in ((p, s) for p, scale in SCALES.items() for s in (0.0, scale)):
            rows = [next(r for r in data[name] if (r["primary"], r["scale"]) == key) for name in PUBLIC_SUITE]
            trials = [r["two_pass_wer"] for r in rows]
            average.append(
                dict(
                    primary=key[0],
                    scale=key[1],
                    wer=sum(r["score"]["wer_percent"] for r in rows) / len(rows),
                    two_pass_wer=sum(trials) / len(trials) if key[1] else None,
                )
            )

        def fmt(value):
            return "—" if value is None else f"{value:.3f}"

        lines = [
            "# Qwen and Cohere one-pass fusion on held-out data",
            "",
            f"RASR `{RASR_COMMIT}`. Beam 8. Cohere-first uses weight 0.1 and Qwen-first uses weight 0.5 on every set.",
            "The Open ASR mean weights the seven sets equally. Loquacious subsets reuse the full-test hypotheses.",
            "Clips over 40 seconds use the same balanced windows in all one-pass conditions. No EOS counts input segments with at least one unfinished window.",
            "Two-pass columns use the saved bidirectional Open ASR runs.",
            "Compound normalization can yield slightly different word counts over the same reference utterances.",
            "",
            "| Open ASR primary | Weight | Mean WER % | Two-pass mean WER % |",
            "|---|---:|---:|---:|",
        ]
        for row in average:
            lines.append(
                f"| {NAMES[row['primary']]} | {row['scale']:g} | {row['wer']:.3f} | {fmt(row['two_pass_wer'])} |"
            )
        for name, rows in data.items():
            lines.extend(
                (
                    "",
                    f"## {name}",
                    "",
                    "| Primary | Weight | WER % | Δ vs best standalone | I / D / S | RTF | No EOS | Split | Two-pass WER % |",
                    "|---|---:|---:|---:|---|---:|---:|---:|---:|",
                )
            )
            for row in rows:
                s, t = row["score"], row["timing"] or {}
                lines.append(
                    f"| {NAMES[row['primary']]} | {row['scale']:g} | {s['wer_percent']:.3f} | {row['delta_vs_best_standalone']:+.3f} "
                    f"| {s['ins']} / {s['del']} / {s['sub']} | {fmt(t.get('rtf'))} | {t.get('unterminated', '—')} "
                    f"| {t.get('split_segments', '—')} | {fmt(row['two_pass_wer'])} |"
                )
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(
            json.dumps(dict(rasr_commit=RASR_COMMIT, scales=SCALES, open_asr_mean=average, datasets=data), indent=2)
            + "\n"
        )


def run(output_root):
    root = Path(output_root).resolve()
    alias_root = Path(gs.ALIAS_DIR).resolve()
    _, _, digest = frozen_protocol(root)
    runtime_version = analysis_version(labelsync_fusion, benchmark_scoring)
    version = COMPLETED_JOB_VERSION if runtime_version == COMPLETED_RUNTIME else runtime_version
    report_version = analysis_version(sys.modules[__name__])
    dev_alias = alias_root / f"labelsync-fusion/{RASR_COMMIT[:8]}/{digest[:16]}"
    evaluation_prefix = f"labelsync-fusion-evaluation/{RASR_COMMIT[:8]}/{digest[:16]}"
    previous_root = root / f"bidirectional-open-asr-v{LEADERBOARD}/{digest[:16]}"
    prior = completed(previous_root / "summary.json")
    templates = {}
    for primary, tuned in SCALES.items():
        for scale in (None, tuned):
            condition = f"{primary}-primary/scale-{scale or 0:g}/recognition"
            saved = parameters_flat(alias_root / evaluation_prefix / "ami-cleaned" / condition)
            dev = dev_alias / f"{primary}-primary/loquacious-dev.short/scale-{scale or 0:g}/recognition"
            params = saved if saved.get("version") == version else parameters_flat(dev)
            params.pop("hours", None)
            if params["primary"] != primary or params["scale"] != scale or params["probe_size"] is not None:
                raise ValueError(f"Unexpected development template at {dev}")
            for key in ("qwen_repo", "cohere_repo", "binary", "config", "vocab", "policy", "gate"):
                params[key] = completed(params[key])
            if not load(params["gate"])["passed"]:
                raise ValueError(f"Failed development gate at {dev}")
            templates[primary, scale] = params

    heldout = load(completed(root / f"controlled-evaluation/{digest[:16]}/evaluation.json"))["records"]
    datasets = {}
    for name in PUBLIC_SUITE:
        registered = previous_root / name / "dataset-manifest.json"
        manifest = completed(registered if registered.exists() else root / f"open-asr/data/{name}/manifest")
        parent = Path(manifest.get_path()).parent
        datasets[name] = completed(parent / "dataset"), completed(parent / "references.jsonl")
    for name in HELDOUT:
        (record,) = [
            r
            for r in heldout
            if r["dataset"] == name
            and r["model"] == NAMES["qwen"]
            and r["stages"][0]["job_type"] == "SpeechQwenBeamJob"
        ]
        datasets[name] = (
            completed(stage(record, "SpeechQwenBeamJob")["parameters"]["dataset"]),
            completed(record["references"]),
        )

    panels = {}
    with ExperimentContext(evaluation_prefix):

        def score(name, refs, hyps, *, primary, scale, timing=None):
            job = benchmark_scoring.ScoreBenchmarkJob(refs, hyps, code_version=version)
            job.add_alias("scoring")
            tk.register_output("wer.json", job.out_summary)
            panels.setdefault(name, []).append(
                dict(primary=primary, scale=scale or 0.0, score=job.out_summary, timing=timing)
            )

        for name, (audio, refs) in datasets.items():
            for (primary, scale), frozen in templates.items():
                with ExperimentContext(f"{name}/{primary}-primary/scale-{scale or 0:g}"):
                    job = EvalLabelsyncFusionJob(
                        **dict(frozen, dataset=audio, version=version), hours=HOURS.get(name, 48)
                    )
                    job.add_alias("recognition")
                    tk.register_output("hypotheses.jsonl", job.out_hypotheses)
                    tk.register_output("runtime.json", job.out_runtime)
                    tk.register_output("rasr.log", job.out_log)
                    score(name, refs, job.out_hypotheses, primary=primary, scale=scale, timing=job.out_runtime)
                    if name == "loquacious-test":
                        for split in FILTERS:
                            with ExperimentContext(split):
                                subset = LoquaciousSubsetJob(refs, job.out_hypotheses, split)
                                score(
                                    f"{name}.{split}",
                                    subset.out_references,
                                    subset.out_hypotheses,
                                    primary=primary,
                                    scale=scale,
                                )
        report = LabelsyncEvaluationReportJob(panels, prior, version=report_version)
        report.add_alias("report")
        tk.register_output("summary.json", report.out_summary)
        tk.register_output("report.md", report.out_report)
    register_job_report(
        "reports/asr-lm/labelsync-fusion-evaluation.md", report.out_report, title="One-pass fusion on held-out data"
    )
    return report

"""Pruning, candidate-coverage and common-score diagnostics for Granite and Qwen."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from sisyphus import Job, Task, tk

from . import benchmark_scoring as scoring, bidirectional_rescoring as runtime
from .acoustic_prefix_experiments import PILOT_SIZE, pilot_references
from .experiment_context import ExperimentContext
from .hf_scoring import normalize_compound_pair, normalize_hf_english
from .job_reports import register_job_report
from .public_pilots import analysis_version, completed, frozen_protocol
from .speech_qwen_round import ScoreSpeechNbestJob


WIDTHS = ((32, 128, 10), (128, 512, 10), (128, 512, 14))
QWEN = "Speech Qwen 1.7B"
GRANITE = "Granite CTC"


def keyed(path):
    rows = scoring.read_jsonl(path.get_path())
    data = {row["id"]: row for row in rows}
    if len(rows) != len(data):
        raise ValueError(f"Duplicate ID in {path}")
    return data


def counts(reference, hypothesis):
    from kaldialign import edit_distance

    reference, hypothesis = normalize_compound_pair(reference, hypothesis)
    return edit_distance(reference.split(), hypothesis.split())


def wer(rows):
    return 100 * sum(r["total"] for r in rows) / sum(r["ref_len"] for r in rows)


def equivalent(first, second):
    first, second = normalize_compound_pair(first, second)
    return first == second


class PruningConfigJob(Job):
    def __init__(self, base, *, beam, pre_beam, threshold):
        self.base, self.beam, self.pre_beam, self.threshold = base, beam, pre_beam, threshold
        self.out_config = self.output_path("rasr.config")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        text = Path(self.base.get_path()).read_text()
        if "llm-timesync-beam-search" not in text:
            raise ValueError("Expected the frozen Granite-first search")
        for key, value in {
            "max-beam-size": self.beam,
            "pre-llm-max-beam-size": self.pre_beam,
            "score-threshold": self.threshold,
            "pre-llm-score-threshold": self.threshold,
        }.items():
            text, n = re.subn(rf"(?m)^([ \t]*{key}[ \t]*=)[^\n]*$", rf"\g<1> {value}", text)
            if n != 1:
                raise ValueError(f"Expected a single {key} in the frozen config")
        Path(self.out_config.get_path()).write_text(text)


class DirectionSubsetJob(Job):
    def __init__(self, audio, references, *, count, version):
        self.audio, self.references, self.count, self.version = audio, references, count, version
        self.out_dataset = self.output_path("dataset", directory=True)
        self.out_ids = self.output_path("ids.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=8, time=2))

    def run(self):
        from datasets import load_from_disk

        wanted = {r["id"] for r in pilot_references(self.references, self.count)}
        data = load_from_disk(self.audio.get_path())
        ids = list(map(str, data["id"]))
        indices = [i for i, key in enumerate(ids) if key in wanted]
        if len(indices) != len(wanted) or not wanted:
            raise ValueError("Missing or duplicate pilot audio")
        data.select(indices).save_to_disk(self.out_dataset.get_path())
        Path(self.out_ids.get_path()).write_text(json.dumps([ids[i] for i in indices]))


class DirectionCandidatesJob(Job):
    def __init__(self, ids, decodes):
        self.ids, self.decodes = ids, decodes
        self.out_candidates = self.output_path("candidates.jsonl")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        systems = {name: keyed(path) for name, path in self.decodes.items()}
        with open(self.out_candidates.get_path(), "w") as dst:
            for key in json.loads(Path(self.ids.get_path()).read_text()):
                candidates = {}
                for name, rows in systems.items():
                    text = rows[key]["text"]
                    candidates.setdefault(text, []).append(name)
                runtime.write_row(
                    dst, dict(id=key, candidates=[dict(text=t, systems=v) for t, v in candidates.items()])
                )


class DirectionReportJob(Job):
    def __init__(self, panels, *, version):
        self.panels, self.version = panels, version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=6, time=2))

    def run(self):
        lines = [
            "# Granite–Qwen search direction diagnostics",
            "",
            "The matched sample is the same 128 utterances per corpus as the Qwen-first alignment-fusion pilot.",
            "N-best oracle and coverage measure the saved candidate pools. The Granite n-best pool uses the frozen tree generator. Wider one-pass runs hold the original Granite-first scoring fixed.",
            "The common score is teacher-forced Qwen NLL plus Granite CTC sum-alignment NLL at weight 1. It is an offline audit objective. The online systems use their own tokenization, prior, and alignment rules.",
            "",
        ]
        summaries = {}
        for dataset, p in self.panels.items():
            refs = pilot_references(p["references"], PILOT_SIZE)
            decodes = {name: keyed(path) for name, path in p["decodes"].items()}
            pools = {name: keyed(path) for name, path in p["pools"].items()}
            edits = {name: [] for name in (*decodes, *pools, "Union oracle", "Standalone routing oracle")}
            coverage = Counter()
            for row in refs:
                key, reference = row["id"], normalize_hf_english(row["reference"])
                texts = {name: normalize_hf_english(values[key]["text"]) for name, values in decodes.items()}
                evaluated = {name: counts(reference, value) for name, value in texts.items()}
                for name, value in evaluated.items():
                    edits[name].append(value)
                edits["Standalone routing oracle"].append(
                    min((evaluated["Granite standalone"], evaluated["Qwen standalone"]), key=lambda x: x["total"])
                )
                union = []
                for name, values in pools.items():
                    candidates = [normalize_hf_english(c["text"]) for c in values[key]["candidates"]]
                    scored = [counts(reference, text) for text in candidates]
                    edits[name].append(min(scored, key=lambda x: x["total"]))
                    union.extend(scored)
                    if name == "Granite pool oracle":
                        target = texts["Qwen first"]
                        coverage["matching_qwen_first"] += any(equivalent(target, t) for t in candidates)
                        coverage["matches_or_beats_qwen_errors"] += (
                            min(c["total"] for c in scored) <= evaluated["Qwen first"]["total"]
                        )
                edits["Union oracle"].append(min(union, key=lambda x: x["total"]))

            speeds = {name: json.loads(Path(path.get_path()).read_text())["rtf"] for name, path in p["runtime"].items()}
            wers = {name: wer(values) for name, values in edits.items()}
            lines.extend((f"## {dataset}", "", "| System | WER % | Pilot RTF |", "|---|---:|---:|"))
            for name, value in wers.items():
                speed = f"{speeds[name]:.3f}" if name in speeds else "—"
                lines.append(f"| {name} | {value:.3f} | {speed} |")
            lines.extend(
                (
                    "",
                    f"Granite's saved n-best pool contains a normalized match for Qwen-first on {coverage['matching_qwen_first']} of {len(refs)} utterances. Its oracle matches or beats the Qwen-first error count on {coverage['matches_or_beats_qwen_errors']}.",
                    "",
                )
            )
            audit = self.audit(p, refs, decodes) if "shared" in p else {}
            if audit:
                lines.extend(
                    (
                        "| Granite-first condition | Both outputs scoreable | Same normalized text | Qwen-first lower shared cost | Lower shared cost and fewer errors |",
                        "|---|---:|---:|---:|---:|",
                    )
                )
                for name, values in audit.items():
                    lines.append(
                        f"| {name} | {values['both']} | {values['same']} | {values['qwen_cheaper']} | {values['qwen_cheaper_and_better']} |"
                    )
                lines.append("")
            summaries[dataset] = dict(wer=wers, runtime=speeds, coverage=dict(coverage), common_score=audit)
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(json.dumps(summaries, indent=2) + "\n")

    @staticmethod
    def audit(panel, refs, decodes):
        granite = keyed(panel["shared"][0])
        qwen = keyed(panel["shared"][1])
        comparisons = {name: Counter() for name in panel["runtime"]}
        comparisons["Granite first (32 / 128 / 6)"] = Counter()
        for ref in refs:
            key = ref["id"]
            ref_text = normalize_hf_english(ref["reference"])
            first, second = granite[key]["candidates"], qwen[key]["candidates"]
            costs = {}
            for g, q in zip(first, second, strict=True):
                if g["text"] != q["text"] or g["systems"] != q["systems"]:
                    raise ValueError("Common-score candidate mismatch")
                if g["auxiliary_cost"] is not None:
                    cost = g["auxiliary_cost"] + q["speech"]["original"]["nll"]
                    costs.update({name: cost for name in g["systems"]})
            for name, stat in comparisons.items():
                if "Qwen first" not in costs or name not in costs:
                    continue
                stat["both"] += 1
                a = normalize_hf_english(decodes["Qwen first"][key]["text"])
                b = normalize_hf_english(decodes[name][key]["text"])
                stat["same"] += equivalent(a, b)
                wins = costs["Qwen first"] < costs[name] - 0.01
                stat["qwen_cheaper"] += wins
                stat["qwen_cheaper_and_better"] += wins and counts(ref_text, a)["total"] < counts(ref_text, b)["total"]
        return {
            name: dict(stat) | {k: stat[k] for k in ("both", "same", "qwen_cheaper", "qwen_cheaper_and_better")}
            for name, stat in comparisons.items()
        }


def run(output_root, *, wide=True):
    from i6_experiments.users.berger.configs.model_combination.experiments.open_asr.controlled_evaluation import (
        instantiate,
    )

    root = Path(output_root).resolve()
    protocol, _, digest = frozen_protocol(root)
    prefix = f"granite-qwen-direction/{digest[:16]}"
    version = analysis_version(sys.modules[__name__], scoring, runtime)
    panels = {}
    for name in protocol["dev_datasets"]:
        selected = protocol["selected"]
        granite = selected[GRANITE + " | " + QWEN + " | one-pass | fast"]["dev"][name]
        standalone = selected[GRANITE + " | None | standalone | fast"]["dev"][name]
        speech = selected[QWEN + " | None | standalone | fast"]["dev"][name]
        if len({r["reference_sha256"] for r in (granite, standalone, speech)}) != 1:
            raise ValueError("The frozen source systems use different references")
        stage = granite["stages"][0]
        args = stage["parameters"]
        references = completed(granite["references"])
        qwen_first = (
            root / "qwen-acoustic-prefix/9256216f" / digest[:16] / "granite-ctc" / name / "scale-1/hypotheses.jsonl"
        )
        p = panels[name] = dict(
            references=references,
            runtime={},
            decodes={
                "Granite standalone": completed(standalone["hypotheses"]),
                "Qwen standalone": completed(speech["hypotheses"]),
                "Qwen first": completed(qwen_first),
                "Granite first (32 / 128 / 6)": completed(granite["hypotheses"]),
            },
            pools={},
        )
        past = selected[GRANITE + " | " + QWEN + " | two-pass | fast"]["dev"][name]
        (gen,) = [s for s in past["stages"] if s["job_type"] == "CompactGraniteNbestJob"]
        p["pools"] = {
            "Granite pool oracle": completed(Path(gen["job"]) / "output/candidates.jsonl"),
            "Qwen pool oracle": completed(
                root / "bidirectional-rescoring" / digest[:16] / name / "speech-qwen-primary/candidates.jsonl"
            ),
        }
        if not wide:
            continue
        with ExperimentContext(f"{prefix}/{name}"):
            subset = DirectionSubsetJob(completed(args["dataset"]), references, count=PILOT_SIZE, version=version)
            for beam, pre_beam, threshold in WIDTHS:
                with ExperimentContext(f"beam-{beam}-pre-{pre_beam}-thr-{threshold}"):
                    config = PruningConfigJob(
                        completed(args["rasr_config"]), beam=beam, pre_beam=pre_beam, threshold=threshold
                    )
                    job = instantiate(stage, dataset=subset.out_dataset, rasr_config=config.out_config)
                    job.rqmt.update(gpu_mem=48, time=48, sbatch_args=["-p", "gpu_48gb"])
                    job.add_alias("recognition")
                    tk.register_output("hypotheses.jsonl", job.out_hypotheses)
                    tk.register_output("runtime.json", job.out_runtime)
                    condition = f"Granite first ({beam} / {pre_beam} / {threshold})"
                    p["decodes"][condition], p["runtime"][condition] = job.out_hypotheses, job.out_runtime
            candidates = DirectionCandidatesJob(subset.out_ids, {k: v for k, v in p["decodes"].items() if "first" in k})
            ctc = runtime.ScoreFixedFusionJob(
                subset.out_dataset,
                candidates.out_candidates,
                completed(args["granite_repo"]),
                family="ctc",
                code_version=version,
            )
            qwen = ScoreSpeechNbestJob(
                subset.out_dataset,
                candidates.out_candidates,
                completed(args["speech_repo"]),
                policies=("original",),
                code_version=version,
            )
            ctc.add_alias("score-with-granite")
            qwen.add_alias("score-with-qwen")
            p["shared"] = ctc.out_scores, qwen.out_scores
    kind = "wide" if wide else "cached"
    with ExperimentContext(f"{prefix}/{kind}"):
        report = DirectionReportJob(panels, version=version)
        report.add_alias("report")
        tk.register_output("summary.json", report.out_summary)
        tk.register_output("report.md", report.out_report)
    register_job_report(
        f"reports/asr-lm/granite-qwen-direction-{kind}.md", report.out_report, title="Granite–Qwen search direction"
    )
    return report

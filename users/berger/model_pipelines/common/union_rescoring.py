"""Source-independent scoring of merged Speech Qwen and Cohere candidate lists."""

import json
import math
from pathlib import Path

from sisyphus import Job, Task, tk

from . import benchmark_scoring, bidirectional_rescoring as runtime
from .benchmark_scoring import ScoreBenchmarkJob
from .bidirectional_evaluation import LEADERBOARD, PUBLIC_SUITE, EvalFixedScoreJob
from .controlled_comparison import parameters_flat
from .experiment_context import ExperimentContext
from .job_reports import register_job_report
from .public_pilots import analysis_version, completed, frozen_protocol, sha
from .speech_qwen_round import OracleSpeechNbestJob, ScoreSpeechNbestJob


BUDGETS = {"8+8": 8, "16+16": 16}
SCALES = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
QWEN_POLICY = "initial-capital-period"


def merge_candidates(qwen, cohere, limit=16):
    """Deduplicate exact transcript surfaces and keep each generator's rank."""
    merged = {}
    for source, candidates in (("qwen", qwen), ("cohere", cohere)):
        if not candidates:
            raise ValueError(f"Empty {source} candidate list")
        for rank, candidate in enumerate(candidates[:limit]):
            text = " ".join(candidate["text"].split())
            merged.setdefault(text, {"text": text, "ranks": {}})["ranks"].setdefault(source, rank)
    return list(merged.values())


def in_budget(candidate, limit):
    return min(candidate["ranks"].values()) < limit


def paired_rows(left, right):
    with open(left.get_path()) as a, open(right.get_path()) as b:
        for left_line, right_line in zip(a, b, strict=True):
            first, second = json.loads(left_line), json.loads(right_line)
            if first["id"] != second["id"]:
                raise ValueError(f"Mismatched candidate IDs {first['id']!r} and {second['id']!r}")
            yield first["id"], first["candidates"], second["candidates"]


class MergeNbestJob(Job):
    def __init__(self, qwen, cohere, *, version):
        self.qwen, self.cohere, self.version = qwen, cohere, version
        self.out_pools = {key: self.output_path(f"pool-{key}.jsonl") for key in BUDGETS}
        self.out_stats = self.output_path("pool-stats.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=4, time=4))

    def run(self):
        from contextlib import ExitStack

        total = {key: 0 for key in BUDGETS}
        overlap = {key: 0 for key in BUDGETS}
        count = 0
        with ExitStack() as stack:
            streams = {key: stack.enter_context(open(value.get_path(), "w")) for key, value in self.out_pools.items()}
            for seq_id, qwen, cohere in paired_rows(self.qwen, self.cohere):
                merged = merge_candidates(qwen, cohere)
                for key, limit in BUDGETS.items():
                    candidates = [c for c in merged if in_budget(c, limit)]
                    total[key] += len(candidates)
                    overlap[key] += sum(sum(rank < limit for rank in c["ranks"].values()) == 2 for c in candidates)
                    runtime.write_row(streams[key], dict(id=seq_id, candidates=candidates))
                count += 1
        if not count:
            raise ValueError("No candidate segments to merge")
        stats = {
            key: dict(num_segments=count, mean_distinct=total[key] / count, mean_overlap=overlap[key] / count)
            for key in BUDGETS
        }
        Path(self.out_stats.get_path()).write_text(json.dumps(stats, indent=2) + "\n")


class CombineScoresJob(Job):
    def __init__(self, speech, cohere, *, policy, version):
        self.speech, self.cohere, self.policy, self.version = speech, cohere, policy, version
        self.out_candidates = self.output_path("scored-pool.jsonl")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=4, time=6))

    def run(self):
        with open(self.out_candidates.get_path(), "w") as dst:
            for seq_id, speech, cohere in paired_rows(self.speech, self.cohere):
                items = []
                for q, c in zip(speech, cohere, strict=True):
                    if q["text"] != c["text"] or q["ranks"] != c["ranks"]:
                        raise ValueError(f"Scorer candidate mismatch for {seq_id}")
                    qwen_cost, cohere_cost = q["speech"][self.policy]["nll"], c["auxiliary_cost"]
                    if not math.isfinite(qwen_cost) or (cohere_cost is not None and not math.isfinite(cohere_cost)):
                        raise ValueError(f"Invalid score for {seq_id}")
                    items.append(dict(text=q["text"], ranks=q["ranks"], qwen_cost=qwen_cost, cohere_cost=cohere_cost))
                runtime.write_row(dst, dict(id=seq_id, candidates=items))


def ranked_pool(candidates, budget, scale):
    limit = BUDGETS[budget]
    scored = []
    for candidate in candidates:
        if not in_budget(candidate, limit):
            continue
        cohere_cost = candidate["cohere_cost"]
        cost = candidate["qwen_cost"]
        if scale != 0:
            cost = None if cohere_cost is None else cost + scale * cohere_cost
        scored.append(dict(candidate, combined_cost=cost))
    eligible = [c for c in scored if c["combined_cost"] is not None]
    if eligible:
        return min(eligible, key=lambda c: c["combined_cost"]), scored
    return next(c for c in scored if c["ranks"].get("qwen") == 0), scored


class SelectUnionJob(Job):
    def __init__(self, candidates, *, version, scales=None, frozen=None):
        if (scales is None) == (frozen is None):
            raise ValueError("Provide a dev scale grid or frozen choices")
        self.candidates, self.version, self.scales, self.frozen = candidates, version, scales, frozen
        self.out_hypotheses = {
            (budget, scale): self.output_path(f"{budget}-scale-{scale}.jsonl")
            for budget in BUDGETS
            for scale in (scales if scales is not None else ("frozen",))
        }
        self.out_combined = self.output_path("combined-scores.jsonl") if frozen is not None else None
        self.out_stats = self.output_path("selection-stats.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=4, time=6))

    def run(self):
        from contextlib import ExitStack

        settings = json.loads(Path(self.frozen.get_path()).read_text())["selected"] if self.frozen else {}
        stats = {
            f"{budget}:{scale}": {"fallback": 0, "qwen_only": 0, "cohere_only": 0, "both": 0}
            for budget, scale in self.out_hypotheses
        }
        with ExitStack() as stack, open(self.candidates.get_path()) as src:
            streams = {
                key: stack.enter_context(open(value.get_path(), "w")) for key, value in self.out_hypotheses.items()
            }
            audit = stack.enter_context(open(self.out_combined.get_path(), "w")) if self.out_combined else None
            for line in src:
                row = json.loads(line)
                detail = {}
                for (budget, scale), dst in streams.items():
                    value = settings[budget]["scale"] if scale == "frozen" else scale
                    best, scored = ranked_pool(row["candidates"], budget, value)
                    runtime.write_row(dst, dict(id=row["id"], text=best["text"]))
                    counts = stats[f"{budget}:{scale}"]
                    counts["fallback"] += best["combined_cost"] is None
                    sources = [name for name, rank in best["ranks"].items() if rank < BUDGETS[budget]]
                    counts["both" if len(sources) == 2 else f"{sources[0]}_only"] += 1
                    if audit is not None:
                        detail[budget] = dict(scale=value, selected=best["text"], candidates=scored)
                if audit is not None:
                    runtime.write_row(audit, dict(id=row["id"], budgets=detail))
        Path(self.out_stats.get_path()).write_text(json.dumps(stats, indent=2) + "\n")


def load_json(path):
    return json.loads(Path(path.get_path()).read_text())


class FreezeUnionScalesJob(Job):
    def __init__(self, results, *, version):
        self.results, self.version = results, version
        self.out_frozen = self.output_path("frozen-scales.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        trials = {
            budget: [
                dict(
                    scale=scale,
                    mean_wer=sum(load_json(results[budget, scale])["wer_percent"] for results in self.results.values())
                    / len(self.results),
                )
                for scale in SCALES
            ]
            for budget in BUDGETS
        }
        selected = {b: min(v, key=lambda x: (x["mean_wer"], x["scale"])) for b, v in trials.items()}
        data = dict(dev_datasets=list(self.results), trials=trials, selected=selected)
        Path(self.out_frozen.get_path()).write_text(json.dumps(data, indent=2) + "\n")


class UnionReportJob(Job):
    def __init__(self, panels, baseline, frozen, *, version):
        self.panels, self.baseline, self.frozen, self.version = panels, baseline, frozen, version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        frozen = load_json(self.frozen)
        previous = load_json(self.baseline)["datasets"]
        qwen, cohere = "Speech Qwen 1.7B", "Cohere Transcribe"
        results = {}
        for name, panel in self.panels.items():
            wer = {(r["model"], r["lm"]): r["wer"] for r in previous[name]["rows"]}
            results[name] = dict(
                qwen=wer[qwen, "None"],
                cohere=wer[cohere, "None"],
                qwen_first=wer[qwen, cohere],
                cohere_first=wer[cohere, qwen],
                best_standalone=min(w for (_, lm), w in wer.items() if lm == "None"),
                prior_oracles={
                    key: previous[name]["oracles"][key]["wer_percent"]
                    for key in (qwen, cohere)
                    if key in previous[name]["oracles"]
                },
                pool_stats=load_json(panel["pools"]),
                selection_stats=load_json(panel["selection"]),
                qwen_rescoring=load_json(panel["qwen_runtime"]),
                cohere_rescoring=load_json(panel["cohere_runtime"]),
                scores={budget: load_json(path) for budget, path in panel["scores"].items()},
                oracles={budget: load_json(path)["wer_percent"] for budget, path in panel["oracles"].items()},
            )
        lines = [
            "# Merged Speech Qwen and Cohere n-best rescoring",
            "",
            "Both models score every candidate using the same per-model transcript policy for both sources.",
            "Joint cost is Qwen NLL plus a weighted Cohere NLL, with weights frozen on the two dev sets.",
            "Earnings22 WER uses whole recordings. Utterance oracles are shown on the other datasets.",
            "",
            "| Dataset | Best standalone | Qwen first | Cohere first | Union 8+8 | Union 16+16 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, values in results.items():
            a, b = (values["scores"][budget]["wer_percent"] for budget in BUDGETS)
            lines.append(
                f"| {name} | {values['best_standalone']:.3f} | {values['qwen_first']:.3f} | "
                f"{values['cohere_first']:.3f} | {a:.3f} | {b:.3f} |"
            )
        means = [
            sum(r[key] for r in results.values()) / len(results)
            for key in ("best_standalone", "qwen_first", "cohere_first")
        ]
        means += [
            sum(r["scores"][budget]["wer_percent"] for r in results.values()) / len(results) for budget in BUDGETS
        ]
        lines.append("| **Equal-weight mean** | " + " | ".join(f"{v:.3f}" for v in means) + " |")
        lines.extend(
            (
                "",
                "| Dataset | Qwen oracle | Cohere oracle | 8+8 oracle | 16+16 oracle | Mean unique 8+8 / 16+16 |",
                "|---|---:|---:|---:|---:|---|",
            )
        )
        for name, values in results.items():
            oracles = [values["prior_oracles"].get(m) for m in (qwen, cohere)]
            oracles.extend(values["oracles"].get(b) for b in BUDGETS)
            counts = " / ".join(f"{values['pool_stats'][b]['mean_distinct']:.2f}" for b in BUDGETS)
            oracle_text = " | ".join("—" if o is None else f"{o:.3f}" for o in oracles)
            lines.append(f"| {name} | {oracle_text} | {counts} |")
        lines.extend(
            ("", "Frozen scales " + ", ".join(f"{b} at {r['scale']:g}" for b, r in frozen["selected"].items()) + ".")
        )
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(json.dumps(dict(scales=frozen, datasets=results), indent=2) + "\n")


def run(output_root):
    import sys

    root = Path(output_root).resolve()
    protocol, _, digest = frozen_protocol(root)
    dev_root = root / f"bidirectional-rescoring/{digest[:16]}"
    test_root = root / f"bidirectional-open-asr-v{LEADERBOARD}/{digest[:16]}"
    baseline = completed(test_root / "summary.json")
    baseline_data = load_json(baseline)["datasets"]
    version = analysis_version(sys.modules[__name__], runtime, benchmark_scoring)
    score_version = analysis_version(benchmark_scoring)
    dev_refs = protocol["selected"]["Speech Qwen 1.7B | None | standalone | fast"]["dev"]
    training, panels = {}, {}
    frozen = None
    with ExperimentContext(f"union-rescoring-v{LEADERBOARD}/{digest[:16]}"):
        for partition, datasets, source in (
            ("dev", protocol["dev_datasets"], dev_root),
            ("test", PUBLIC_SUITE, test_root),
        ):
            for dataset in datasets:
                with ExperimentContext(f"{partition}/{dataset}"):
                    qwen = completed(source / dataset / "speech-qwen-primary/candidates.jsonl")
                    cohere = completed(source / dataset / "cohere-primary/candidates.jsonl")
                    configs = [parameters_flat(Path(p.get_path()).parents[1]) for p in (qwen, cohere)]
                    if [c["family"] for c in configs] != ["qwen", "aed"]:
                        raise ValueError(f"Unexpected candidate generator on {dataset}")
                    (audio,) = {completed(config["dataset"]) for config in configs}
                    if partition == "dev":
                        references = completed(dev_refs[dataset]["references"])
                    else:
                        references = completed(Path(audio.get_path()).with_name("references.jsonl"))
                        (expected,) = {row["reference_sha256"] for row in baseline_data[dataset]["rows"]}
                        if sha(references.get_path()) != expected:
                            raise ValueError(f"References differ from the matched baseline on {dataset}")

                    merge = MergeNbestJob(qwen, cohere, version=version)
                    merge.add_alias("merge")
                    tk.register_output("pool-stats.json", merge.out_stats)
                    hours = {"spgispeech": 168, "gigaspeech-cleaned": 72}.get(dataset, 48)
                    speech_score = ScoreSpeechNbestJob(
                        audio,
                        merge.out_pools["16+16"],
                        completed(configs[0]["repo"]),
                        code_version=version,
                        batch_size=4,
                        policies=(QWEN_POLICY,),
                    )
                    speech_score.rqmt.update(time=hours, sbatch_args=["-p", "gpu_48gb"])
                    speech_score.add_alias("score-with-qwen")
                    cohere_score = EvalFixedScoreJob(
                        dataset=audio,
                        candidates=merge.out_pools["16+16"],
                        repo=completed(configs[1]["repo"]),
                        family="aed",
                        hours=hours,
                        code_version=version,
                    )
                    cohere_score.add_alias("score-with-cohere")
                    scores = CombineScoresJob(
                        speech_score.out_scores, cohere_score.out_scores, policy=QWEN_POLICY, version=version
                    )
                    scores.add_alias("join-scores")

                    def score(hyp, alias):
                        job = ScoreBenchmarkJob(references, hyp, code_version=score_version)
                        job.add_alias(f"{alias}/scoring")
                        tk.register_output(f"{alias}/hypotheses.jsonl", hyp)
                        tk.register_output(f"{alias}/wer.json", job.out_summary)
                        return job.out_summary

                    if partition == "dev":
                        job = SelectUnionJob(scores.out_candidates, version=version, scales=SCALES)
                        training[dataset] = {
                            key: score(path, f"{key[0]}/scale-{key[1]:g}") for key, path in job.out_hypotheses.items()
                        }
                    else:
                        job = SelectUnionJob(scores.out_candidates, version=version, frozen=frozen.out_frozen)
                        tk.register_output("combined-scores.jsonl", job.out_combined)
                        scored = {
                            budget: score(path, f"{budget}/selected")
                            for (budget, _), path in job.out_hypotheses.items()
                        }
                        oracles = {}
                        if dataset != "earnings22-cleaned":
                            for budget, pool in merge.out_pools.items():
                                oracle = OracleSpeechNbestJob(
                                    references, pool, n=BUDGETS[budget] * 2, code_version=version
                                )
                                oracles[budget] = score(oracle.out_hypotheses, f"{budget}/oracle")
                        panels[dataset] = dict(
                            scores=scored,
                            oracles=oracles,
                            pools=merge.out_stats,
                            selection=job.out_stats,
                            qwen_runtime=speech_score.out_runtime,
                            cohere_runtime=cohere_score.out_runtime,
                        )
                    job.add_alias("selection")
                    tk.register_output("selection-stats.json", job.out_stats)
            if partition == "dev":
                frozen = FreezeUnionScalesJob(training, version=version)
        frozen.add_alias("freeze-scales")
        tk.register_output("frozen-scales.json", frozen.out_frozen)
        report = UnionReportJob(panels, baseline, frozen.out_frozen, version=version)
        report.add_alias("report")
        tk.register_output("summary.json", report.out_summary)
        tk.register_output("report.md", report.out_report)
    register_job_report(
        "reports/asr-lm/union-rescoring.md", report.out_report, title="Merged Qwen and Cohere rescoring"
    )
    return report

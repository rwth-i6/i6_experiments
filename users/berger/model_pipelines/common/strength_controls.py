"""Does the fusion gain shrink as the standalone gets stronger? GPU controls for the Open ASR study.

1. Size ladder: Speech-Qwen 0.6B instead of 1.7B, in both directions with every auxiliary.
2. Same-family second opinion: Qwen 1.7B pools rescored by Qwen 0.6B, and the reverse.
3. Compute control: standalone Qwen 1.7B with a 32-wide beam instead of 16.

Every fusion condition selects its weight on the two frozen development sets (equal-weight mean WER)
and carries it unchanged to the seven public test sets, as in the bidirectional study.
"""

import json
import sys
from pathlib import Path
from statistics import mean

from sisyphus import Job, Task, gs, tk

from . import benchmark_scoring, bidirectional_rescoring as runtime, controlled_comparison as cc, speech_qwen_round
from .benchmark_scoring import ScoreBenchmarkJob
from .bidirectional_evaluation import LEADERBOARD, PUBLIC_SUITE, EvalFixedScoreJob, EvalGenerateNbestJob
from .bidirectional_experiments import MODELS, N
from .experiment_context import ExperimentContext
from .job_reports import register_job_report
from .public_pilots import analysis_version, completed, frozen_protocol
from .speech_qwen_round import ScoreSpeechNbestJob


Q17, Q06 = "Speech Qwen 1.7B", "Speech Qwen 0.6B"
SCALES = (0.1, 0.25, 0.5, 0.75, 1.0)
WIDE_BEAM = 32
HOURS = {"gigaspeech-cleaned": 72, "spgispeech": 168}
# Speech-Qwen scoring surface for each generator, matching the bidirectional study.
POLICY = {"cohere": "initial-capital-period", "parakeet-tdt": "original", "fluid-speech": "original"}


def load(path):
    return json.loads(Path(path.get_path()).read_text())


class FreezeConditionScalesJob(Job):
    """Pick each condition's weight by equal-weight mean development WER; ties go to the smaller weight."""

    def __init__(self, scores, *, version):
        self.scores, self.version = scores, version
        self.out_scales = self.output_path("frozen-scales.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        result = {}
        for condition, per_dataset in self.scores.items():
            scales = sorted({float(s) for runs in per_dataset.values() for s in runs})
            trials = []
            for scale in scales:
                wers = {d: load(runs[f"{scale:g}"])["wer_percent"] for d, runs in per_dataset.items()}
                trials.append(dict(scale=scale, mean_wer=mean(wers.values()), dev_wer=wers))
            winner = min(trials, key=lambda t: (t["mean_wer"], t["scale"]))
            result[condition] = dict(scale=winner["scale"], mean_wer=winner["mean_wer"], trials=trials)
        Path(self.out_scales.get_path()).write_text(json.dumps(result, indent=2) + "\n")


class ApplyFrozenScaleJob(Job):
    def __init__(self, candidates, scales, condition, *, n, policy, version):
        self.candidates, self.scales, self.condition = candidates, scales, condition
        self.n, self.policy, self.version = n, policy, version
        self.out_hypotheses = self.output_path("hypotheses.jsonl")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=4, time=6))

    def run(self):
        scale = load(self.scales)[self.condition]["scale"]
        with open(self.candidates.get_path()) as src, open(self.out_hypotheses.get_path(), "w") as dst:
            for line in src:
                row = json.loads(line)
                best = runtime.pick_candidate(row["candidates"][: self.n], scale=scale, speech_policy=self.policy)
                runtime.write_row(dst, dict(id=row["id"], text=best["text"]))


class StrengthControlsReportJob(Job):
    def __init__(self, conditions, scores, reference_summary, runtimes, scales, *, version):
        self.conditions, self.scores, self.reference_summary = conditions, scores, reference_summary
        self.runtimes, self.scales, self.version = runtimes, scales, version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        reference = load(self.reference_summary)["datasets"]
        frozen = load(self.scales)
        wer = {(c, d): load(path)["wer_percent"] for c, runs in self.scores.items() for d, path in runs.items()}
        datasets = list(PUBLIC_SUITE)
        standalone = {d: {r["model"]: r["wer"] for r in reference[d]["rows"] if r["lm"] == "None"} for d in datasets}
        for d in datasets:
            standalone[d][Q06] = wer["qwen06", d]
        fused17 = {d: {(r["model"], r["lm"]): r["wer"] for r in reference[d]["rows"] if r["lm"] != "None"}
                   for d in datasets}

        def gain(generator, rescorer, values):
            per_set = [values[d] - min(standalone[d][generator], standalone[d][rescorer]) for d in datasets]
            return mean(values[d] for d in datasets), mean(per_set), sum(g < 0 for g in per_set)

        rows = []
        for c in self.conditions:
            if c["rescorer"] is None:
                continue
            values = {d: wer[c["slug"], d] for d in datasets}
            rows.append(dict(c, scale=frozen[c["slug"]]["scale"], dev=frozen[c["slug"]]["mean_wer"],
                             result=gain(c["generator"], c["rescorer"], values), per_set=values))

        lines = [
            "# Fusion gain against standalone strength",
            "",
            "Weights are selected on LibriSpeech dev-other and Loquacious dev.short and frozen for the seven public sets.",
            "Gain is fused WER minus the better constituent, averaged over sets (negative is better).",
            "Qwen 1.7B rows and all auxiliary standalones come from the frozen bidirectional study.",
            "",
            "## Size ladder and same-family second opinion",
            "",
            "| Generator | Rescorer | Dev-selected weight | Mean WER % | Mean gain vs better | Sets better | Matching Qwen 1.7B condition |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            mean_wer, mean_gain, wins = r["result"]
            match = "—"
            g, a = r["generator"].replace(Q06, Q17), r["rescorer"].replace(Q06, Q17)
            if (g, a) in fused17[datasets[0]] and Q06 in (r["generator"], r["rescorer"]):
                ref = {d: fused17[d][g, a] for d in datasets}
                m, mg, w = gain(g, a, ref)
                match = f"{m:.3f} % (gain {mg:+.3f}, {w}/{len(datasets)})"
            lines.append(
                f"| {r['generator']} | {r['rescorer']} | {r['scale']:g} | {mean_wer:.3f} | {mean_gain:+.3f} | "
                f"{wins}/{len(datasets)} | {match} |"
            )

        def rtf(key):
            values = [load(p)["rtf"] for p in self.runtimes.get(key, {}).values()]
            return f"{mean(values):.3f}" if values else "—"

        lines += [
            "",
            "## Standalones and compute control",
            "",
            "| System | Mean WER % | Mean generation RTF |",
            "|---|---:|---:|",
            f"| {Q06} beam {N} | {mean(wer['qwen06', d] for d in datasets):.3f} | {rtf('qwen06')} |",
            f"| {Q17} beam {N} | {mean(standalone[d][Q17] for d in datasets):.3f} | — (bidirectional study) |",
            f"| {Q17} beam {WIDE_BEAM} | {mean(wer['qwen17-wide', d] for d in datasets):.3f} | {rtf('qwen17-wide')} |",
            f"| {Q17} + Cohere Transcribe two-pass (frozen) | "
            f"{mean(fused17[d][Q17, 'Cohere Transcribe'] for d in datasets):.3f} | — (bidirectional study) |",
            "",
            "Rescoring RTF per auxiliary on the Qwen 0.6B pools: "
            + ", ".join(f"{k} {rtf(k)}" for k in self.runtimes if k.startswith("score:")),
            "",
            "## Per-set WER %",
            "",
            "| Condition | " + " | ".join(datasets) + " |",
            "|---|" + "---:|" * len(datasets),
        ]
        for c in self.conditions:
            label = c["generator"] + (f" + {c['rescorer']}" if c["rescorer"] else "")
            lines.append(f"| {label} | " + " | ".join(f"{wer[c['slug'], d]:.3f}" for d in datasets) + " |")
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(
            json.dumps(dict(rows=rows, wer={f"{c} | {d}": v for (c, d), v in wer.items()}), indent=2) + "\n"
        )


def conditions():
    """Each condition: pool generator, rescorer and how the rescorer scores the pool."""
    out = [
        dict(slug="qwen06", generator=Q06, rescorer=None, pool="qwen06", scorer=None),
        dict(slug="qwen17-wide", generator=Q17, rescorer=None, pool="qwen17-wide", scorer=None),
        dict(slug="qwen17-by-qwen06", generator=Q17, rescorer=Q06, pool="qwen17", scorer=("speech", "qwen06")),
        dict(slug="qwen06-by-qwen17", generator=Q06, rescorer=Q17, pool="qwen06", scorer=("speech", "qwen17")),
    ]
    for slug, model, _ in MODELS:
        out.append(dict(slug=f"qwen06-by-{slug}", generator=Q06, rescorer=model, pool="qwen06", scorer=("fixed", slug)))
        out.append(dict(slug=f"{slug}-by-qwen06", generator=model, rescorer=Q06, pool=slug, scorer=("speech", "qwen06")))
    return out


def run(output_root, alias_root=None):
    root = Path(output_root).resolve()
    aliases = Path(alias_root or gs.ALIAS_DIR).resolve()
    protocol, _, digest = frozen_protocol(root)
    version = analysis_version(sys.modules[__name__], runtime, benchmark_scoring, speech_qwen_round)
    selected = protocol["selected"]

    def speech_repo(model):
        record = next(iter(selected[f"{model} | None | standalone | fast"]["dev"].values()))
        (stage,) = [s for s in record["stages"] if s["job_type"] == "SpeechQwenBeamJob"]
        return completed(stage["parameters"]["speech_repo"])

    repos = {"qwen06": speech_repo(Q06), "qwen17": speech_repo(Q17)}
    dev_records = selected[f"{Q17} | None | standalone | fast"]["dev"]
    test_prefix = aliases / f"bidirectional-open-asr-v{LEADERBOARD}/{digest[:16]}"
    dev_prefix = aliases / f"bidirectional-rescoring/{digest[:16]}"

    def sources(dataset, dev):
        """Audio, references, cached Qwen 1.7B pool, auxiliary scorers and auxiliary pools for one set."""
        base = (dev_prefix if dev else test_prefix) / dataset
        generate = cc.parameters_flat(base / "speech-qwen-primary/generate")
        out = dict(audio=completed(generate["dataset"]),
                   qwen17=completed(base / "speech-qwen-primary/generate/output/candidates.jsonl"))
        if dev:
            out["references"] = completed(dev_records[dataset]["references"])
        else:
            out["references"] = completed(cc.parameters_flat(base / "cohere-primary/standalone/scoring")["references"])
        out["scorers"], out["pools"] = {}, {}
        for slug, _, family in MODELS:
            params = cc.parameters_flat(base / f"speech-qwen-primary/rescore-with-{slug}/rescore")
            if params["family"] != family:
                raise ValueError(f"Unexpected auxiliary family for {slug}")
            out["scorers"][slug] = completed(params["repo"])
            if family in ("ctc", "rnnt"):
                selection = cc.parameters_flat(base / f"{slug}-primary/{'selection' if dev else 'fusion/selection'}")
                policy = selection["speech_policy" if dev else "policy"]
                out["pools"][slug] = (completed(selection["candidates"]), policy)
            else:
                out["pools"][slug] = (completed(base / f"{slug}-primary/generate/output/candidates.jsonl"), POLICY[slug])
        return out

    plan = conditions()
    families = {slug: family for slug, _, family in MODELS}
    dev_scores = {c["slug"]: {} for c in plan if c["rescorer"]}
    test_scores = {c["slug"]: {} for c in plan}
    scored_pools, runtimes, pending = {}, {}, []
    prefix = f"strength-controls/{digest[:16]}"

    for dev, datasets in ((True, protocol["dev_datasets"]), (False, PUBLIC_SUITE)):
        for dataset in datasets:
            src = sources(dataset, dev)
            hours = 48 if dev else HOURS.get(dataset, 48)
            split = "dev" if dev else "test"
            with ExperimentContext(f"{prefix}/{split}/{dataset}"):
                pools = {slug: path for slug, (path, _) in src["pools"].items()}
                policies = {slug: policy for slug, (_, policy) in src["pools"].items()}
                pools["qwen17"], policies["qwen17"] = src["qwen17"], "original"
                generators = [("qwen06", repos["qwen06"], N)]
                if not dev:  # The wide-beam control has no weight to select.
                    generators.append(("qwen17-wide", repos["qwen17"], WIDE_BEAM))
                for slug, repo, n in generators:
                    with ExperimentContext(slug):
                        job = EvalGenerateNbestJob(dataset=src["audio"], repo=repo, family="qwen", n=n,
                                                   code_version=version, rasr=None, hours=hours)
                        job.add_alias("generate")
                        tk.register_output("candidates.jsonl", job.out_candidates)
                        pools[slug], policies[slug] = job.out_candidates, "original"
                        if not dev:
                            runtimes.setdefault(slug, {})[dataset] = job.out_runtime

                def score(hypotheses, condition, scale=None):
                    job = ScoreBenchmarkJob(src["references"], hypotheses, code_version=version)
                    job.add_alias("scoring")
                    tk.register_output("summary.json", job.out_summary)
                    if dev:
                        dev_scores[condition].setdefault(dataset, {})[f"{scale:g}"] = job.out_summary
                    else:
                        test_scores[condition][dataset] = job.out_summary

                for c in plan:
                    with ExperimentContext(c["slug"]):
                        if c["rescorer"] is None:
                            if not dev:
                                n = WIDE_BEAM if c["slug"] == "qwen17-wide" else N
                                select = runtime.SelectBidirectionalJob(pools[c["pool"]], n=n, scales=(0.0,),
                                                                        code_version=version)
                                score(select.out_hypotheses[0.0], c["slug"])
                            continue
                        kind, scorer = c["scorer"]
                        key = (dataset, c["pool"], kind, scorer)
                        if key not in scored_pools:
                            if kind == "fixed":
                                job = EvalFixedScoreJob(dataset=src["audio"], candidates=pools[c["pool"]],
                                                        repo=src["scorers"][scorer], family=families[scorer],
                                                        hours=hours, code_version=version)
                                job.add_alias("rescore")
                            else:
                                job = ScoreSpeechNbestJob(src["audio"], pools[c["pool"]], repos[scorer],
                                                          code_version=version, batch_size=4,
                                                          policies=(policies[c["pool"]],))
                                job.rqmt.update(time=hours, sbatch_args=["-p", "gpu_48gb"])
                                job.add_alias("rescore")
                            scored_pools[key] = job.out_scores
                            if not dev and c["pool"] == "qwen06":
                                runtimes.setdefault(f"score:{scorer}", {})[dataset] = job.out_runtime
                        scored = scored_pools[key]
                        policy = policies[c["pool"]] if kind == "speech" else None
                        if dev:
                            select = runtime.SelectBidirectionalJob(scored, n=N, scales=SCALES, speech_policy=policy,
                                                                    code_version=version)
                            select.add_alias("selection")
                            for scale in SCALES:
                                with ExperimentContext(f"scale-{scale:g}"):
                                    score(select.out_hypotheses[scale], c["slug"], scale)
                        else:
                            pending.append((c["slug"], dataset, scored, policy, src["references"]))

            if dev and dataset == protocol["dev_datasets"][-1]:
                with ExperimentContext(prefix):
                    frozen = FreezeConditionScalesJob(dev_scores, version=version)
                    frozen.add_alias("freeze-scales")
                    tk.register_output("frozen-scales.json", frozen.out_scales)

    for condition, dataset, scored, policy, references in pending:
        with ExperimentContext(f"{prefix}/test/{dataset}/{condition}"):
            job = ApplyFrozenScaleJob(scored, frozen.out_scales, condition, n=N, policy=policy, version=version)
            job.add_alias("selection")
            score_job = ScoreBenchmarkJob(references, job.out_hypotheses, code_version=version)
            score_job.add_alias("scoring")
            tk.register_output("summary.json", score_job.out_summary)
            test_scores[condition][dataset] = score_job.out_summary

    with ExperimentContext(prefix):
        reference = completed(Path(output_root).resolve() / f"bidirectional-open-asr-v{LEADERBOARD}/{digest[:16]}/summary.json")
        report = StrengthControlsReportJob(
            [{k: v for k, v in c.items() if k in ("slug", "generator", "rescorer")} for c in plan],
            test_scores, reference, runtimes, frozen.out_scales, version=version,
        )
        report.add_alias("report")
        tk.register_output("report.md", report.out_report)
        tk.register_output("summary.json", report.out_summary)
    register_job_report("reports/asr-lm/strength-controls.md", report.out_report, title="Fusion gain against standalone strength")
    return report


"""Evaluate both directions of development-tuned Speech Qwen rescoring."""

import json
import math
from pathlib import Path

from sisyphus import Job, Task, gs, tk

from . import benchmark_scoring, bidirectional_rescoring as runtime, controlled_comparison as comparison
from .benchmark_scoring import ScoreBenchmarkJob
from .bidirectional_experiments import MODELS, N
from .experiment_context import ExperimentContext
from .job_reports import register_job_report
from .public_pilots import analysis_version, completed, frozen_protocol, sha
from .speech_qwen_round import OracleSpeechNbestJob, ScoreSpeechNbestJob


PUBLIC_SUITE = (
    "ami-cleaned",
    "earnings22-cleaned",
    "gigaspeech-cleaned",
    "spgispeech",
    "urgent24",
    "monsoon-en-in",
    "voxpopuli-cleaned",
)
LEADERBOARD = "1.16.1"
URGENT_REVISION = "de79e57adf9983993bcc72586d7313460825f5eb"
SPEECH_QWEN = "Speech Qwen 1.7B"
EXTRA_SCALES = (0.75, 1.0)
CACHE_MODELS = {"ctc": "CompactGraniteNbestJob", "rnnt": "RnntSpeechNbestJob"}


def load(path):
    return json.loads(Path(path.get_path()).read_text())


def select_scales(rows, datasets):
    """Minimize equally weighted dev-set WER per direction, breaking ties by scale."""
    grouped = {}
    for row in rows:
        scale = float(row["condition"])
        wer = float(row["score"]["wer_percent"])
        if not (math.isfinite(wer) and math.isfinite(scale) and wer >= 0 and scale > 0):
            raise ValueError("Invalid development scale or WER")
        direction = row["generator"], row["rescorer"]
        scores = grouped.setdefault(direction, {}).setdefault(scale, {})
        dataset = row["dataset"]
        if dataset in scores:
            raise ValueError(f"Duplicate development result for {direction} at {scale:g} on {dataset}")
        scores[dataset] = wer
    expected = {(a, b) for _, model, _ in MODELS for a, b in ((model, SPEECH_QWEN), (SPEECH_QWEN, model))}
    if grouped.keys() != expected or not datasets:
        raise ValueError("Development results do not cover the intended model pairs")
    selected = []
    for (generator, rescorer), scores in grouped.items():
        if any(wer.keys() != set(datasets) for wer in scores.values()):
            raise ValueError(f"Incomplete development coverage for {generator} → {rescorer}")
        trials = [
            dict(scale=scale, mean_wer=sum(wer.values()) / len(datasets), dev_wer=wer)
            for scale, wer in sorted(scores.items())
        ]
        winner = min(trials, key=lambda t: (t["mean_wer"], t["scale"]))
        selected.append(dict(generator=generator, rescorer=rescorer, **winner, trials=trials))
    return selected


class FreezeScalesJob(Job):
    def __init__(self, original, extra, datasets, *, version):
        self.original, self.extra, self.datasets, self.version = original, extra, datasets, version
        self.out_scales = self.output_path("frozen-scales.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        original = load(self.original)
        rows = [r for r in original["rows"] if r["condition"] not in ("0", "Oracle")]
        rows.extend(dict(r, score=load(r["score"])) for r in self.extra)
        selected = select_scales(rows, self.datasets)
        value = dict(dev_datasets=self.datasets, dev_report_sha256=sha(self.original.get_path()), selected=selected)
        Path(self.out_scales.get_path()).write_text(json.dumps(value, indent=2) + "\n")


class SelectFrozenRescoringJob(Job):
    def __init__(self, candidates, scales, generator, rescorer, *, policy=None, version):
        self.candidates, self.scales = candidates, scales
        self.generator, self.rescorer = generator, rescorer
        self.policy, self.version = policy, version
        self.out_hypotheses = self.output_path("hypotheses.jsonl")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=4, time=6))

    def run(self):
        (choice,) = [
            choice
            for choice in load(self.scales)["selected"]
            if (choice["generator"], choice["rescorer"]) == (self.generator, self.rescorer)
        ]
        with open(self.candidates.get_path()) as src, open(self.out_hypotheses.get_path(), "w") as dst:
            for line in src:
                row = json.loads(line)
                best = runtime.pick_candidate(row["candidates"][:N], scale=choice["scale"], speech_policy=self.policy)
                runtime.write_row(dst, dict(id=row["id"], text=best["text"]))


class EvalGenerateNbestJob(runtime.GenerateFusionNbestJob):
    def __init__(self, *, hours, **kwargs):
        self.hours = hours
        super().__init__(**kwargs)

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=2, mem=32, gpu=1, gpu_mem=48, time=self.hours, sbatch_args=["-p", "gpu_48gb"]))


class EvalFixedScoreJob(runtime.ScoreFixedFusionJob):
    def __init__(self, *, hours, **kwargs):
        self.hours = hours
        super().__init__(**kwargs)

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=2, mem=32, gpu=1, gpu_mem=48, time=self.hours, sbatch_args=["-p", "gpu_48gb"]))


class EnglishSuiteReportJob(Job):
    def __init__(self, rows, scales, coverage, manifests, *, version):
        self.rows, self.scales, self.coverage, self.manifests = rows, scales, coverage, manifests
        self.version = version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=2, mem=16, time=6))

    def run(self):
        scales = load(self.scales)
        settings = {(r["generator"], r["rescorer"]): r["scale"] for r in scales["selected"]}
        manifests = {name: load(value) for name, value in self.manifests.items()}
        coverage = {
            name: {model: load(path) for model, path in values.items()} for name, values in self.coverage.items()
        }
        lines = [
            "# Bidirectional rescoring on Open ASR English short-form",
            "",
            f"Seven public defaults from leaderboard v{LEADERBOARD}. Scales were selected on the two development sets.",
            "Beam first-best is the matched standalone control. Each fusion is compared with the better of its two standalone models.",
            "Earnings22 scores are grouped by recording. Utterance n-best oracles are reported on the other six sets.",
            "Paired 95% intervals are exploratory. The public mean gives equal weight to each of the seven sets.",
            "All rows use the same study normalizer and prepared audio.",
            "",
            "| Generator | Rescorer | Frozen scale | Public mean WER % |",
            "|---|---|---:|---:|",
        ]
        details, averages = {}, {}
        for dataset, rows in self.rows.items():
            records, oracles = [], {}
            for row in rows:
                stats = load(row["score"])
                if row["rescorer"] == "oracle":
                    oracles[row["generator"]] = stats
                    continue
                model, rescorer = row["generator"], row["rescorer"]
                records.append(
                    dict(
                        model=model,
                        lm=rescorer or "None",
                        timing={},
                        dataset_paths=[],
                        reference_sha256=sha(row["references"].get_path()),
                        normalizer=comparison.NORMALIZER,
                        segments=row["segments"].get_path(),
                        summary=stats,
                        scale=settings.get((model, rescorer), 0.0),
                    )
                )
            result = comparison.compare_dataset(dataset, records)
            result["oracles"] = oracles
            details[dataset] = result
            for row in result["rows"]:
                averages.setdefault((row["model"], row["lm"]), []).append(row["wer"])
        for (generator, rescorer), wers in averages.items():
            if len(wers) != len(PUBLIC_SUITE):
                raise ValueError(f"Incomplete evaluation for {generator} → {rescorer}")
            scale = settings.get((generator, rescorer), 0.0)
            lines.append(f"| {generator} | {rescorer} | {scale:g} | {sum(wers) / len(wers):.3f} |")
        for dataset, result in details.items():
            lines.extend(
                (
                    "",
                    f"## {dataset}",
                    "",
                    f"{result['n_scoring_units']} scoring units, {result['n_clusters']} bootstrap clusters.",
                    result["uncertainty_warning"] or "",
                    "",
                    "| Generator | Rescorer | Scale | WER % | Δ vs better standalone [95% CI] | I / D / S |",
                    "|---|---|---:|---:|---|---|",
                )
            )
            for row in result["rows"]:
                stats = row["summary"]
                delta = "—"
                if "delta" in row:
                    lo, hi = row["delta_ci"]
                    delta = f"{row['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                lines.append(
                    f"| {row['model']} | {row['lm']} | {row['scale']:g} | {row['wer']:.3f} | "
                    f"{delta} | {stats['ins']} / {stats['del']} / {stats['sub']} |"
                )
            for generator, oracle in result["oracles"].items():
                lines.append(f"| {generator} | Oracle | — | {oracle['wer_percent']:.3f} | — | — |")
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        payload = dict(leaderboard=LEADERBOARD, scales=scales, manifests=manifests, coverage=coverage, datasets=details)
        Path(self.out_summary.get_path()).write_text(json.dumps(payload, indent=2) + "\n")


def stage(record, kind):
    (result,) = [s for s in record["stages"] if s["job_type"] == kind]
    return result


def cached_forward(record, dev_generation, family, audio, references, speech_repo, policy):
    """Reuse a completed scored pool only when its generator and audio match dev."""
    generation = stage(record, CACHE_MODELS[family])
    scorer = stage(record, "ScoreSpeechNbestJob")
    selection = stage(record, "SelectSpeechNbestJob")
    args = generation["parameters"]
    score_args = scorer["parameters"]
    options = {k: v for k, v in args.items() if k != "dataset"}
    expected = {k: v for k, v in dev_generation["parameters"].items() if k != "dataset"}
    if (
        record["status"] != "complete"
        or options != expected
        or completed(args["dataset"]) != audio
        or completed(score_args["dataset"]) != audio
        or completed(record["references"]) != references
        or completed(score_args["speech_repo"]) != speech_repo
        or policy not in score_args["policies"]
        or completed(score_args["candidates"]) != completed(Path(generation["job"]) / "output/candidates.jsonl")
    ):
        raise ValueError(f"Cached {family} scores differ from the frozen recipe on {record['dataset']}")
    output = completed(Path(scorer["job"]) / "output/speech_candidates.jsonl")
    if output != completed(selection["parameters"]["candidates"]):
        raise ValueError("Cached selection points to a different scorer")
    return output


def replay_primary(template, family, audio):
    from .qwen_benchmark import CompactGraniteNbestJob
    from .speech_qwen_round import RnntSpeechNbestJob

    cls = CompactGraniteNbestJob if family == "ctc" else RnntSpeechNbestJob
    for file in template["files"].values():
        if sha(file["path"]) != file["sha256"]:
            raise ValueError("Frozen generator config or vocabulary changed")
    args = dict(template["parameters"], dataset=audio)
    for key in ("repo", "binary", "rasr_config", "config", "vocabulary", "gate"):
        if args.get(key) is not None:
            args[key] = completed(args[key])
    return cls(**args)


def freeze_dev(root, alias_root, protocol, digest, version):
    summary = completed(root / f"bidirectional-rescoring/{digest[:16]}/summary.json")
    original = load(summary)
    rows = [r for r in original["rows"] if r["condition"] not in ("0", "Oracle")]
    boundary = [r for r in select_scales(rows, protocol["dev_datasets"]) if r["scale"] == 0.5]
    dev = protocol["selected"][f"{SPEECH_QWEN} | None | standalone | fast"]["dev"]
    extra = []
    for dataset in protocol["dev_datasets"]:
        for row in boundary:
            speech_first = row["generator"] == SPEECH_QWEN
            model = row["rescorer"] if speech_first else row["generator"]
            slug = next(slug for slug, label, _ in MODELS if label == model)
            path = f"speech-qwen-primary/rescore-with-{slug}" if speech_first else f"{slug}-primary"
            params = comparison.parameters_flat(
                alias_root / f"bidirectional-rescoring/{digest[:16]}/{dataset}/{path}/selection"
            )
            if tuple(params["scales"])[-1] != 0.5 or params["n"] != N:
                raise ValueError("Cached development candidates differ from the completed sweep")
            with ExperimentContext(f"dev-scales/{dataset}/{path}"):
                candidates = completed(params["candidates"])
                job = runtime.SelectBidirectionalJob(
                    candidates,
                    n=N,
                    scales=EXTRA_SCALES,
                    speech_policy=params["speech_policy"],
                    code_version=version,
                )
                job.add_alias("selection")
                for scale, path in job.out_hypotheses.items():
                    score = ScoreBenchmarkJob(completed(dev[dataset]["references"]), path, code_version=version)
                    score.add_alias(f"scale-{scale:g}/scoring")
                    extra.append(
                        dict(
                            dataset=dataset,
                            generator=row["generator"],
                            rescorer=row["rescorer"],
                            condition=f"{scale:g}",
                            score=score.out_summary,
                        )
                    )
    job = FreezeScalesJob(summary, extra, tuple(protocol["dev_datasets"]), version=version)
    job.add_alias("freeze-scales")
    tk.register_output("frozen-scales.json", job.out_scales)
    return job.out_scales


def run(output_root, alias_root=None):
    import sys

    from ...data import open_asr

    root = Path(output_root).resolve()
    aliases = Path(alias_root or gs.ALIAS_DIR).resolve()
    protocol, _, digest = frozen_protocol(root)
    version = analysis_version(sys.modules[__name__], runtime, benchmark_scoring, comparison)
    dev = {
        family: protocol["selected"][f"{model} | {SPEECH_QWEN} | two-pass | fast"]["dev"]["librispeech-dev-other"]
        for _, model, family in MODELS
        if family in CACHE_MODELS
    }
    heldout = json.loads((root / f"controlled-evaluation/{digest[:16]}/evaluation.json").read_text())
    cache = {(r["family"], r["dataset"]): r for r in heldout["records"]}
    dev_templates = {
        slug: comparison.parameters_flat(
            aliases / f"bidirectional-rescoring/{digest[:16]}/librispeech-dev-other/{slug}-primary/generate"
        )
        for slug in ("speech-qwen", "cohere", "parakeet-tdt", "fluid-speech")
    }
    for params in dev_templates.values():
        if params["n"] != N:
            raise ValueError("Development generator used a different pool size")
    speech_repo = completed(dev_templates["speech-qwen"]["repo"])
    prefix = f"bidirectional-open-asr-v{LEADERBOARD}/{digest[:16]}"
    rows, coverage, manifests = {}, {}, {}
    with ExperimentContext(prefix):
        scales = freeze_dev(root, aliases, protocol, digest, version)
        for dataset in PUBLIC_SUITE:
            with ExperimentContext(dataset):
                if dataset == "urgent24":
                    spec = open_asr.BenchmarkDataset(dataset, open_asr.DATASET_REPO, URGENT_REVISION, "urgent2024")
                    prepared = open_asr.PrepareOpenAsrDatasetJob(spec, code_version=analysis_version(open_asr))
                    prepared.add_alias("prepare")
                    audio, refs, manifest = prepared.out_dataset, prepared.out_references, prepared.out_manifest
                else:
                    manifest = completed(root / f"open-asr/data/{dataset}/manifest")
                    parent = Path(manifest.get_path()).parent
                    audio, refs = completed(parent / "dataset"), completed(parent / "references.jsonl")
                manifests[dataset] = manifest
                tk.register_output("dataset-manifest.json", manifest)
                rows[dataset], coverage[dataset] = [], {}
                hours = {"gigaspeech-cleaned": 72, "spgispeech": 168}.get(dataset, 48)

                def score(hypotheses, generator, rescorer=None):
                    job = ScoreBenchmarkJob(refs, hypotheses, code_version=version)
                    job.add_alias("scoring")
                    tk.register_output("summary.json", job.out_summary)
                    tk.register_output("hypotheses.jsonl", hypotheses)
                    rows[dataset].append(
                        dict(
                            generator=generator,
                            rescorer=rescorer,
                            score=job.out_summary,
                            segments=job.out_segments,
                            references=refs,
                        )
                    )

                def generate(slug):
                    params = dev_templates[slug]
                    rasr = params["rasr"]
                    if rasr is not None:
                        rasr = {k: v if k == "eos" else completed(v) for k, v in rasr.items()}
                    job = EvalGenerateNbestJob(
                        dataset=audio,
                        repo=completed(params["repo"]),
                        family=params["family"],
                        n=N,
                        code_version=params["code_version"],
                        rasr=rasr,
                        hours=hours,
                    )
                    job.add_alias("generate")
                    tk.register_output("candidates.jsonl", job.out_candidates)
                    tk.register_output("generation-runtime.json", job.out_runtime)
                    return job.out_candidates

                def baseline_and_oracle(generator, candidates):
                    with ExperimentContext("standalone"):
                        select = runtime.SelectBidirectionalJob(candidates, n=N, scales=(0.0,), code_version=version)
                        score(select.out_hypotheses[0.0], generator)
                    # Its scoring unit is the recording, whereas candidate lists
                    # are produced per supplied chunk.
                    if dataset != "earnings22-cleaned":
                        with ExperimentContext("oracle"):
                            oracle = OracleSpeechNbestJob(refs, candidates, n=N, code_version=version)
                            score(oracle.out_hypotheses, generator, "oracle")

                def rescore(generator, rescorer, scored, policy=None):
                    job = SelectFrozenRescoringJob(scored, scales, generator, rescorer, policy=policy, version=version)
                    job.add_alias("selection")
                    score(job.out_hypotheses, generator, rescorer)

                with ExperimentContext("speech-qwen-primary"):
                    qwen = generate("speech-qwen")
                    baseline_and_oracle(SPEECH_QWEN, qwen)

                for slug, model, family in MODELS:
                    with ExperimentContext(f"{slug}-primary"):
                        scored = None
                        if family in CACHE_MODELS:
                            template = stage(dev[family], CACHE_MODELS[family])
                            policy = stage(dev[family], "SelectSpeechNbestJob")["parameters"]["policy"]
                            repo = completed(template["parameters"]["repo"])
                            if dataset == "urgent24":
                                generation = replay_primary(template, family, audio)
                                generation.add_alias("generate")
                                candidates = generation.out_candidates
                            else:
                                record = cache[(dev[family]["family"], dataset)]
                                scored = candidates = cached_forward(
                                    record, template, family, audio, refs, speech_repo, policy
                                )
                        else:
                            repo = completed(dev_templates[slug]["repo"])
                            policy = "initial-capital-period" if family == "aed" else "original"
                            candidates = generate(slug)
                        if scored is None:
                            # The old CTC/RNN-T generators return up to 50;
                            # score the same first 16 used by all selections.
                            if family in CACHE_MODELS:
                                trim = TrimNbestJob(candidates, N)
                                candidates = trim.out_candidates
                            job = ScoreSpeechNbestJob(
                                audio, candidates, speech_repo, code_version=version, batch_size=4, policies=(policy,)
                            )
                            job.rqmt.update(time=hours, sbatch_args=["-p", "gpu_48gb"])
                            job.add_alias("rescore-with-speech-qwen")
                            tk.register_output("rescoring-runtime.json", job.out_runtime)
                            scored = job.out_scores
                        baseline_and_oracle(model, candidates)
                        with ExperimentContext("fusion"):
                            rescore(model, SPEECH_QWEN, scored, policy)
                    with ExperimentContext(f"speech-qwen-primary/rescore-with-{slug}"):
                        fixed = EvalFixedScoreJob(
                            dataset=audio,
                            candidates=qwen,
                            repo=repo,
                            family=family,
                            hours=hours,
                            code_version=version,
                        )
                        fixed.add_alias("rescore")
                        coverage[dataset][model] = fixed.out_runtime
                        tk.register_output("rescoring-runtime.json", fixed.out_runtime)
                        rescore(SPEECH_QWEN, model, fixed.out_scores)
        report = EnglishSuiteReportJob(rows, scales, coverage, manifests, version=version)
        report.add_alias("report")
        tk.register_output("summary.json", report.out_summary)
        tk.register_output("report.md", report.out_report)
    register_job_report(
        "reports/asr-lm/bidirectional-open-asr.md", report.out_report, title="Open ASR bidirectional rescoring"
    )
    return report


class TrimNbestJob(Job):
    def __init__(self, candidates, n):
        self.candidates, self.n = candidates, n
        self.out_candidates = self.output_path("candidates.jsonl")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=4, time=2))

    def run(self):
        with open(self.candidates.get_path()) as src, open(self.out_candidates.get_path(), "w") as dst:
            for line in src:
                row = json.loads(line)
                row["candidates"] = row["candidates"][: self.n]
                runtime.write_row(dst, row)

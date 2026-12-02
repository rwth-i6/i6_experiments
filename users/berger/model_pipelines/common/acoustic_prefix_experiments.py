"""Development pilots for Qwen-first fusion with alignment-based auxiliaries."""

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from sisyphus import Job, Task, gs, tk

from . import acoustic_prefix_fusion, benchmark_scoring, labelsync_fusion as fusion
from .bidirectional_experiments import MODELS, N
from .controlled_comparison import parameters_flat
from .experiment_context import ExperimentContext
from .job_reports import register_job_report
from .labelsync_fusion_experiments import RASR_COMMIT
from .public_pilots import analysis_version, completed, frozen_protocol


SCALES = (0.1, 0.25, 0.5)
PILOT_SIZE = 128
QWEN = "Speech Qwen 1.7B"


def load_json(path):
    return json.loads(Path(path.get_path()).read_text())


def pilot_references(path, count):
    rows = benchmark_scoring.read_jsonl(path.get_path())
    return sorted(rows, key=lambda row: hashlib.sha256(row["id"].encode()).digest())[:count]


class AcousticPrefixRecogJob(Job):
    def __init__(
        self,
        dataset,
        references,
        qwen,
        auxiliary,
        binary,
        config,
        vocab,
        policy,
        *,
        family,
        scale,
        count,
        version,
        gate=None,
        validate=False,
    ):
        self.dataset, self.references, self.qwen, self.auxiliary = dataset, references, qwen, auxiliary
        self.binary, self.config, self.vocab, self.policy = binary, config, vocab, policy
        self.family, self.scale, self.count, self.version, self.gate, self.validate = (
            family,
            scale,
            count,
            version,
            gate,
            validate,
        )
        self.out_hypotheses = self.output_path("hypotheses.jsonl")
        self.out_stats = self.output_path("stats.json")
        self.out_log = self.output_path("rasr.log")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=2, mem=48, gpu=1, gpu_mem=48, time=48, sbatch_args=["-p", "gpu_48gb"]))

    @torch.inference_mode()
    def run(self):
        from datasets import load_from_disk

        from .bidirectional_rescoring import score_fixed, write_row
        from .hf_benchmark import audio_array, check_transformers_version, register_hf_scorer

        check_transformers_version()
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        if self.gate is not None and not load_json(self.gate)["passed"]:
            raise ValueError("Alignment cost parity gate failed")
        qwen = fusion.QwenLabelScorer(self.qwen.get_path(), batch_size=4)
        auxiliary = acoustic_prefix_fusion.AcousticWordScorer(self.auxiliary.get_path(), self.family)
        vocabulary = {label: i for i, label in enumerate(Path(self.vocab.get_path()).read_text().splitlines())}
        labels = fusion.MaskedPrimary(qwen, vocabulary, load_json(self.policy))
        sys.path.insert(0, self.binary.get_path())
        import librasr

        register_hf_scorer(librasr, labels)
        fusion.register_auxiliary(librasr, auxiliary)
        cfg = librasr.Configuration()
        if not cfg.set_from_file(self.config.get_path()):
            raise ValueError("Invalid Qwen-first recognition configuration")
        for channel in ("log", "warning", "error", "statistics"):
            cfg.set(f"*.{channel}.channel", self.out_log.get_path())
        librasr.init_logging(cfg)
        search = librasr.SearchAlgorithm(config=cfg)

        dataset = load_from_disk(self.dataset.get_path())
        wanted = {r["id"] for r in pilot_references(self.references, self.count)}
        indices = [i for i, seq_id in enumerate(dataset["id"]) if str(seq_id) in wanted]
        if len(indices) != len(wanted) or not indices:
            raise ValueError("Pilot references did not match the dataset")
        elapsed = seconds = max_delta = 0.0
        checked = unterminated = rejected = requests = 0
        with open(self.out_hypotheses.get_path(), "w") as dst:
            for index, row in enumerate(dataset.select(indices)):
                waveform = audio_array(row["audio"])
                torch.cuda.synchronize()
                start = time.perf_counter()
                qwen.set_audio(qwen.prepare(waveform))
                auxiliary.set_audio(waveform)
                trace = search.recognize_segment(np.zeros((1, 1), dtype=np.float32))
                torch.cuda.synchronize()
                elapsed += time.perf_counter() - start
                seconds += len(waveform) / 16000
                ids = [vocabulary[item.lemma] for item in trace if item.lemma]
                ended = labels.eos in ids
                text = qwen.processor.decode(
                    [i for i in ids if i != labels.eos], return_format="transcription_only"
                ).strip()
                lm_cost = float(trace[-1].lm_score) if trace else 0.0
                if not math.isfinite(lm_cost):
                    raise ValueError(f"Non-finite alignment cost on {row['id']}")
                if self.validate and text and ended:
                    (reference,) = score_fixed(auxiliary.backend, self.family, waveform, [text])
                    if reference is not None:
                        delta = abs(reference - lm_cost / self.scale)
                        if not math.isclose(reference, lm_cost / self.scale, abs_tol=0.05, rel_tol=1e-4):
                            raise ValueError(
                                f"Completed-path cost mismatch on {row['id']}: {reference} vs {lm_cost / self.scale}"
                            )
                        checked += 1
                        max_delta = max(max_delta, delta)
                unterminated += not ended
                rejected += auxiliary.rejected
                requests += auxiliary.requests
                write_row(dst, dict(id=str(row["id"]), text=text, ended=ended, auxiliary_cost=lm_cost / self.scale))
                if index % 20 == 0:
                    print(f"{index + 1}/{len(indices)} RTF={elapsed / seconds:.3f}", flush=True)
        if self.validate and checked < 3:
            raise ValueError(f"Only {checked} nonempty complete alignments matched")
        Path(self.out_stats.get_path()).write_text(
            json.dumps(
                dict(
                    passed=True,
                    checked=checked,
                    max_delta=max_delta,
                    rtf=elapsed / seconds,
                    requests=requests,
                    rejected=rejected,
                    unterminated=unterminated,
                    segments=len(indices),
                )
            )
        )


class AcousticPrefixReportJob(Job):
    def __init__(self, pilots, references, validations, *, version):
        self.pilots, self.references, self.validations, self.version = pilots, references, validations, version
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=4, time=2))

    def run(self):
        from kaldialign import edit_distance

        rows = []
        for row in self.pilots:
            refs = pilot_references(self.references[row["dataset"]], row["count"])
            wanted = {r["id"] for r in refs}
            hyps = [r for r in benchmark_scoring.read_jsonl(row["hypotheses"].get_path()) if r["id"] in wanted]
            counts = [
                edit_distance(p["reference"].split(), p["hypothesis"].split())
                for p in benchmark_scoring.scoring_pairs(refs, hyps)
            ]
            wer = 100 * sum(c["total"] for c in counts) / sum(c["ref_len"] for c in counts)
            rows.append(
                dict(
                    {k: row[k] for k in ("dataset", "model", "method", "weight", "count")},
                    wer=wer,
                    errors={key: sum(c[key] for c in counts) for key in ("ins", "del", "sub")},
                    timing=load_json(row["stats"]) if row.get("stats") is not None else None,
                )
            )
        validations = {model: load_json(path) for model, path in self.validations.items()}
        lines = [
            "# Qwen-first alignment fusion development pilot",
            "",
            "All rows use the same deterministic 128-utterance sample per set. One-pass alignment costs use prefix mass for CTC and best arrival for transducers. EOS reconciles them to the complete two-pass cost.",
            "Baselines use the same IDs. Two-pass selections use the saved candidate costs and the weights previously frozen on the two full dev sets.",
            "",
            "| Auxiliary | Complete cost checks | Maximum absolute cost difference |",
            "|---|---:|---:|",
        ]
        for model, gate in validations.items():
            lines.append(f"| {model} | {gate['checked']} | {gate['max_delta']:.5f} |")
        grouped = {}
        for row in rows:
            key = row["model"], row["method"], row["weight"]
            grouped.setdefault(key, []).append(row["wer"])
        lines.extend(
            ("", "## Equal-weight dev mean", "", "| Auxiliary | Method | Weight | Mean WER % |", "|---|---|---:|---:|")
        )
        for (model, method, weight), wers in grouped.items():
            if len(wers) != len(self.references):
                raise ValueError(f"Incomplete paired development comparison for {model}, {method}, {weight}")
            lines.append(f"| {model} | {method} | {weight:g} | {mean(wers):.3f} |")
        for name in self.references:
            lines.extend(
                (
                    "",
                    f"## {name}",
                    "",
                    "| Auxiliary | Method | Weight | WER % | I / D / S | Pilot RTF | No EOS |",
                    "|---|---|---:|---:|---|---:|---:|",
                )
            )
            for row in rows:
                if name != row["dataset"]:
                    continue
                stats = row["timing"]
                speed = f"{stats['rtf']:.3f} | {stats['unterminated']}" if stats else "— | —"
                edits = " / ".join(str(row["errors"][key]) for key in ("ins", "del", "sub"))
                lines.append(
                    f"| {row['model']} | {row['method']} | {row['weight']:g} | {row['wer']:.3f} | {edits} | {speed} |"
                )
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(
            json.dumps(dict(validation=validations, rows=rows), indent=2) + "\n"
        )


def run(output_root):
    from . import bidirectional_rescoring, hf_benchmark, parakeet_tdt, qwen_speech

    root = Path(output_root).resolve()
    protocol, _, digest = frozen_protocol(root)
    version = analysis_version(
        sys.modules[__name__],
        acoustic_prefix_fusion,
        fusion,
        bidirectional_rescoring,
        hf_benchmark,
        parakeet_tdt,
        qwen_speech,
        benchmark_scoring,
    )
    names = protocol["dev_datasets"]
    source = root / "bidirectional-rescoring" / digest[:16]
    from .bidirectional_evaluation import LEADERBOARD

    frozen = load_json(completed(root / f"bidirectional-open-asr-v{LEADERBOARD}" / digest[:16] / "frozen-scales.json"))
    weights = {row["rescorer"]: row["scale"] for row in frozen["selected"] if row["generator"] == QWEN}
    one_pass = root / "labelsync-fusion" / RASR_COMMIT[:8] / digest[:16] / "qwen-primary"
    alias = Path(gs.ALIAS_DIR) / "labelsync-fusion" / RASR_COMMIT[:8] / digest[:16] / "qwen-primary"
    template = parameters_flat(alias / "librispeech-dev-other/scale-0.5/recognition")
    qwen, binary, vocab, policy, base_config = (
        completed(template[key]) for key in ("qwen_repo", "binary", "vocab", "policy", "config")
    )
    refs, audio = {}, {}
    qwen_dev = protocol["selected"][QWEN + " | None | standalone | fast"]["dev"]
    for name in names:
        refs[name] = completed(qwen_dev[name]["references"])
        (stage,) = [s for s in qwen_dev[name]["stages"] if s["job_type"] == "SpeechQwenBeamJob"]
        audio[name] = completed(stage["parameters"]["dataset"])

    def add_saved(panels, name, model, method, weight, hyp):
        panels.append(
            dict(dataset=name, model=model, method=method, weight=weight, count=PILOT_SIZE, hypotheses=completed(hyp))
        )

    prefix = f"qwen-acoustic-prefix/{RASR_COMMIT[:8]}/{digest[:16]}"
    panels, validations = [], {}
    for name in names:
        add_saved(panels, name, "—", "Qwen standalone", 0.0, one_pass / name / "scale-0/hypotheses.jsonl")
        add_saved(panels, name, "Cohere Transcribe", "One pass", 0.5, one_pass / name / "scale-0.5/hypotheses.jsonl")
    # Keep every RASR pruning setting of the completed Cohere prototype. The
    # scale is the only setting changed in its configuration file.
    configs = {
        scale: ScaleLabelsyncConfigJob(base_config, scale).out_config for scale in set(SCALES) | set(weights.values())
    }
    for slug, model, family in MODELS:
        if family != "aed":
            fixed = source / names[0] / "speech-qwen-primary" / f"rescore-with-{slug}/rescored-candidates.jsonl"
            params = parameters_flat(fixed.resolve(strict=True).parents[1])
            if params["family"] != family:
                raise ValueError(f"Unexpected fixed scorer for {model}")
            repo = completed(params["repo"])

            def recog(name, scale, *, count, gate=None, validate=False):
                job = AcousticPrefixRecogJob(
                    audio[name],
                    refs[name],
                    qwen,
                    repo,
                    binary,
                    configs[scale],
                    vocab,
                    policy,
                    family=family,
                    scale=scale,
                    count=count,
                    version=version,
                    validate=validate,
                    gate=gate,
                )
                job.add_alias("recognition")
                tk.register_output("hypotheses.jsonl", job.out_hypotheses)
                tk.register_output("stats.json", job.out_stats)
                tk.register_output("rasr.log", job.out_log)
                return job

            with ExperimentContext(f"{prefix}/{slug}/parity"):
                probe = recog(names[0], 0.1, count=8, validate=True)
                validations[model] = probe.out_stats
            for name in names:
                for scale in sorted(set(SCALES) | {weights[model]}):
                    with ExperimentContext(f"{prefix}/{slug}/{name}/scale-{scale:g}"):
                        job = recog(name, scale, count=PILOT_SIZE, gate=probe.out_stats)
                        panels.append(
                            dict(
                                dataset=name,
                                model=model,
                                method="One pass",
                                weight=scale,
                                count=PILOT_SIZE,
                                hypotheses=job.out_hypotheses,
                                stats=job.out_stats,
                            )
                        )
        for name in names:
            weight = weights[model]
            candidates = source / name / "speech-qwen-primary" / f"rescore-with-{slug}/rescored-candidates.jsonl"
            with ExperimentContext(f"{prefix}/{slug}/{name}/two-pass-control"):
                selection = bidirectional_rescoring.SelectBidirectionalJob(
                    completed(candidates), n=N, scales=(weight,), code_version=version
                )
                selection.add_alias("selection")
                panels.append(
                    dict(
                        dataset=name,
                        model=model,
                        method="Two pass",
                        weight=weight,
                        count=PILOT_SIZE,
                        hypotheses=selection.out_hypotheses[weight],
                    )
                )
    with ExperimentContext(prefix):
        report = AcousticPrefixReportJob(panels, refs, validations, version=version)
        report.add_alias("report")
        tk.register_output("report.md", report.out_report)
        tk.register_output("summary.json", report.out_summary)
    register_job_report(
        "reports/asr-lm/qwen-acoustic-prefix.md", report.out_report, title="Qwen-first alignment fusion"
    )
    return report


class ScaleLabelsyncConfigJob(Job):
    def __init__(self, config, scale):
        self.config, self.scale = config, scale
        self.out_config = self.output_path("rasr.config")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        import re

        config = Path(self.config.get_path()).read_text()
        config, count = re.subn(r"(?m)^(\s*llm-scale\s*=).*$", rf"\g<1> {self.scale:g}", config)
        if count != 1 or "llm-labelsync-beam-search" not in config:
            raise ValueError("Expected one LLM scale in the frozen label-synchronous config")
        Path(self.out_config.get_path()).write_text(config)

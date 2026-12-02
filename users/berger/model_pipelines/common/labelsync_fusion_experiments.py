"""Development-only searches for both directions of Qwen and Cohere fusion."""

import json
from pathlib import Path

from sisyphus import Job, Task, tk

from . import labelsync_fusion as fusion
from .experiment_context import ExperimentContext
from .job_reports import register_job_report
from .public_pilots import analysis_version, completed, frozen_protocol


RASR_COMMIT = "9256216f592ee8e8f54cb661c4dad3ae11ad5f0d"
SCALES = (0.1, 0.25, 0.5)
NAMES = {"qwen": "Speech Qwen 1.7B", "cohere": "Cohere Transcribe"}


def search_config(inventory, *, primary, beam, scale, parity=False):
    from i6_core.rasr.config import RasrConfig
    from sisyphus.delayed_ops import DelayedFormat

    config = RasrConfig()
    root = config.lib_rasr
    root.lexicon.file = DelayedFormat("vocab-text:{}", inventory.out_vocab)
    root.label_scorer.type = "hf-benchmark"
    search = root.search_algorithm
    search.type = "lexiconfree-labelsync-beam-search" if scale is None else "llm-labelsync-beam-search"
    search.sentence_end_label_index = inventory.out_eos
    search.max_labels_per_timestep = fusion.MAX_TOKENS
    search.max_beam_size = [beam]
    search.score_threshold = [16.0 if parity else 10.0]
    search.length_norm_scale = 0.0
    search.pruning_strategy_type = "joint"
    search.recombination_mode = "on"
    search.log_stepwise_statistics = False
    if scale is not None:
        search.llm.type = "audio-conditioned-word"
        search.llm_scale = scale
        search.word_piece_convention = "word-start-marked"
        search.word_piece_marker = fusion.MARKERS[primary]
        search.pre_llm_max_beam_size = 4096 if parity else 4 * beam
    return config


class LabelsyncReportJob(Job):
    def __init__(self, panels, validations, benchmark, *, version, rasr_commit):
        self.panels, self.validations, self.benchmark = panels, validations, benchmark
        self.version, self.rasr_commit = version, rasr_commit
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        def load(path):
            return json.loads(Path(path.get_path()).read_text())

        validations = {model: load(path) for model, path in self.validations.items()}
        rows = [dict(r, score=load(r["score"]), timing=load(r["timing"])) for r in self.panels]
        prior = load(self.benchmark)["rows"]
        lines = [
            "# Qwen and Cohere one-pass fusion",
            "",
            f"RASR commit `{self.rasr_commit}`. Development only.",
            "Both directions use the primary model vocabulary and score completed words with the other model.",
            "Scale 0 is the ordinary RASR label-synchronous baseline at the same beam.",
            "The parity probes compare that search with the new search at zero auxiliary weight.",
            "Both searches mask non-text labels. Qwen's two EOS alternatives share one RASR EOS label.",
            "",
            "| Primary | Nonempty parity cases | Matched native greedy | Positive-weight cases with auxiliary cost |",
            "|---|---:|---:|---:|",
        ]
        for model, result in validations.items():
            lines.append(
                f"| {model} | {result['nonempty']} | {result['native_greedy_matches']} | {result['fused_scored']} |"
            )
        for name in dict.fromkeys(r["dataset"] for r in rows):
            lines.extend(
                (
                    "",
                    f"## {name}",
                    "",
                    "| Primary | Method | Beam | Scale | WER % | I / D / S | RTF | No EOS |",
                    "|---|---|---:|---:|---:|---|---:|---:|",
                )
            )
            for row in rows:
                if row["dataset"] != name:
                    continue
                score = row["score"]
                lines.append(
                    f"| {row['primary']} | One pass | {row['beam']} | {row['scale']:g} | "
                    f"{score['wer_percent']:.3f} | {score['ins']} / {score['del']} / {score['sub']} | "
                    f"{row['timing']['rtf']:.3f} | {row['timing']['unterminated']} |"
                )
            for model in NAMES.values():
                relevant = [
                    r
                    for r in prior
                    if r["dataset"] == name and r["generator"] == model and r["rescorer"] in NAMES.values()
                ]
                r = min(relevant, key=lambda row: row["score"]["wer_percent"])
                score = r["score"]
                lines.append(
                    f"| {model} | Best saved two pass | 16 | {r['condition']} | {score['wer_percent']:.3f} "
                    f"| {score['ins']} / {score['del']} / {score['sub']} | — | — |"
                )
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(
            json.dumps(
                dict(
                    rasr_commit=self.rasr_commit,
                    validation=validations,
                    rows=rows,
                ),
                indent=2,
            )
            + "\n"
        )


def run(output_root):
    import sys

    from i6_core.rasr.config import WriteRasrConfigJob
    from i6_core.tools.compile import CMakeJob
    from i6_core.tools.git import CloneGitRepositoryJob

    from ...data.huggingface import DownloadHuggingFaceRepoJob
    from . import benchmark_scoring, bidirectional_rescoring, hf_benchmark, qwen_speech, rnnt_llm
    from .bidirectional_experiments import COHERE

    protocol, _, digest = frozen_protocol(output_root)
    previous = completed(Path(output_root) / f"bidirectional-rescoring/{digest[:16]}/summary.json")
    version = analysis_version(
        sys.modules[__name__], fusion, bidirectional_rescoring, hf_benchmark, qwen_speech, rnnt_llm
    )
    score_version = analysis_version(benchmark_scoring)
    speech = protocol["selected"]["Speech Qwen 1.7B | None | standalone | fast"]["dev"]
    stages = {
        name: next(s["parameters"] for s in row["stages"] if s["job_type"] == "SpeechQwenBeamJob")
        for name, row in speech.items()
    }
    (qwen_repo,) = {completed(s["speech_repo"]) for s in stages.values()}
    prefix = f"labelsync-fusion/{RASR_COMMIT[:8]}/{digest[:16]}"
    with ExperimentContext(f"{prefix}/tools"):
        cohere_repo = DownloadHuggingFaceRepoJob(
            COHERE[0],
            revision=COHERE[1],
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
        ).out_repo_dir
        src = CloneGitRepositoryJob(
            "https://github.com/rwth-i6/rasr.git", commit=RASR_COMMIT, checkout_folder_name="rasr"
        )
        src.add_alias("rasr-source")
        build = CMakeJob(
            source_folder=src.out_repository,
            num_processes=8,
            mem_rqmt=8,
            cmake_opts=["-DMODULE_TENSORFLOW=Off", "-DMODULE_LM_TFRNN=Off", "-DMODULE_ONNX=On", "-DMARCH=x86-64-v3"],
        )
        build.add_alias("rasr-cmake")
    panels, validations = [], {}
    for primary, repo in (("qwen", qwen_repo), ("cohere", cohere_repo)):
        with ExperimentContext(f"{prefix}/{primary}-primary"):
            inventory = fusion.LabelsyncInventoryJob(repo, family=primary, version=version)
            inventory.add_alias("inventory")
            tk.register_output("token-policy.json", inventory.out_policy)

            def recog(audio, *, scale, beam, parity=False, probe_size=None, gate=None):
                rasr = search_config(inventory, primary=primary, beam=beam, scale=scale, parity=parity)
                config = WriteRasrConfigJob(rasr, None)
                job = fusion.LabelsyncFusionJob(
                    audio,
                    qwen_repo,
                    cohere_repo,
                    build.out_install_dir,
                    config.out_config,
                    inventory.out_vocab,
                    inventory.out_policy,
                    primary=primary,
                    scale=scale,
                    version=version,
                    probe_size=probe_size,
                    gate=gate,
                )
                job.add_alias("recognition")
                tk.register_output("hypotheses.jsonl", job.out_hypotheses)
                tk.register_output("runtime.json", job.out_runtime)
                tk.register_output("rasr.log", job.out_log)
                return job

            audio = completed(stages["librispeech-dev-other"]["dataset"])
            probes = []
            for label, scale, beam, parity in (
                ("plain", None, 1, True),
                ("zero", 0.0, 1, True),
                ("fused", 0.25, 8, False),
            ):
                with ExperimentContext(f"probe/{label}"):
                    probes.append(recog(audio, scale=scale, beam=beam, parity=parity, probe_size=8))
            gate = fusion.LabelsyncParityJob(*(job.out_hypotheses for job in probes), version=version)
            gate.add_alias("parity")
            validations[NAMES[primary]] = gate.out_validation
            tk.register_output("validation.json", gate.out_validation)
            for name in protocol["dev_datasets"]:
                audio = completed(stages[name]["dataset"])
                refs = completed(speech[name]["references"])
                for scale in (None, *SCALES):
                    with ExperimentContext(f"{name}/scale-{scale or 0:g}"):
                        job = recog(audio, scale=scale, beam=8, gate=gate.out_validation)
                        score = benchmark_scoring.ScoreBenchmarkJob(
                            refs, job.out_hypotheses, code_version=score_version
                        )
                        score.add_alias("scoring")
                        tk.register_output("wer.json", score.out_summary)
                        panels.append(
                            dict(
                                dataset=name,
                                primary=NAMES[primary],
                                beam=8,
                                scale=scale or 0.0,
                                score=score.out_summary,
                                timing=job.out_runtime,
                            )
                        )
    with ExperimentContext(prefix):
        report = LabelsyncReportJob(panels, validations, previous, version=version, rasr_commit=RASR_COMMIT)
        report.add_alias("report")
        tk.register_output("summary.json", report.out_summary)
        tk.register_output("report.md", report.out_report)
    register_job_report(
        "reports/asr-lm/labelsync-fusion.md", report.out_report, title="Qwen and Cohere one-pass fusion"
    )
    return report

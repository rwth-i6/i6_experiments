"""Minimum Bayes risk and scale-oracle diagnostics on frozen Qwen candidate pools."""

import json
import math
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np
from sisyphus import Job, Task, gs, tk

from . import benchmark_scoring as scoring, bidirectional_rescoring, controlled_comparison as cc
from . import fusion_scale_oracle as oracle, granite_qwen_direction as direction
from .bidirectional_evaluation import LEADERBOARD, PUBLIC_SUITE
from .bidirectional_experiments import N
from .experiment_context import ExperimentContext
from .hf_scoring import normalize_hf_english
from .job_reports import register_job_report
from .public_pilots import analysis_version, completed, frozen_protocol, sha

TEMPERATURES = (0.25, 0.5, 1, 2, 4, 8, 16)
MBR = ("qwen_consensus", "fused_consensus")


def consensus(texts, costs, temperatures):
    """Choose original candidate indices, with one vote per normalized wording."""
    from kaldialign import edit_distance

    representatives = {}
    for i, (words, cost) in enumerate(zip(texts, costs, strict=True)):
        if math.isfinite(cost) and (words not in representatives or cost < costs[representatives[words]]):
            representatives[words] = i
    indices = sorted(representatives.values(), key=lambda i: (costs[i], i))
    if len(indices) <= 1:
        return [indices[0] if indices else 0] * len(temperatures)

    words = [texts[i].split() for i in indices]
    distances = np.zeros((len(words), len(words)))
    for i, first in enumerate(words):
        for j in range(i):
            distances[i, j] = distances[j, i] = edit_distance(first, words[j])["total"]
    relative_costs = np.array([costs[i] - costs[indices[0]] for i in indices])
    # The posterior denominator is common to all candidates at a given temperature.
    mass = np.exp(-relative_costs[:, None] / np.array(temperatures))
    return [indices[i] for i in (distances @ mass).argmin(axis=0)]


def fused_cost(candidate, scale):
    aux = candidate["auxiliary_cost"]
    return math.inf if aux is None else candidate["first_pass_cost"] + scale * aux


def interval(candidate, candidates):
    """Intersect the linear cost inequalities with positive weights."""
    slope = candidate["auxiliary_cost"]
    if slope is None:
        return None
    low, high = 0.0, math.inf
    for other in candidates:
        other_slope = other["auxiliary_cost"]
        if other_slope is None:
            continue
        diff = other_slope - slope
        offset = candidate["first_pass_cost"] - other["first_pass_cost"]
        if diff > 0:
            low = max(low, offset / diff)
        elif diff < 0:
            high = min(high, offset / diff)
        elif offset > 0:
            return None
    return (low, high) if high > low else None


def error_events(reference, hypothesis):
    """Key edit events by reference position; insertions attach to the next position."""
    from kaldialign import align

    gap = "\0"
    position = 0
    events = Counter()
    for ref, hyp in align(reference.split(), hypothesis.split(), gap):
        if ref != hyp:
            operation = "ins" if ref == gap else "del" if hyp == gap else "sub"
            events[position, operation, ref, hyp] += 1
        position += ref != gap
    return events


def event_types(events, name_words):
    types = Counter()
    for (_, operation, ref, hyp), multiplicity in events.items():
        types[operation] += multiplicity
        if any(c.isdigit() for c in ref + hyp):
            types["number"] += multiplicity
        if ref in name_words or hyp in name_words:
            types["possible_name"] += multiplicity
    return types


def audit_row(reference, normalized, candidates, fixed, best, normalize):
    words = set()
    for text in (reference, candidates[fixed]["text"], candidates[best]["text"]):
        if text.isupper():
            continue
        for token in re.findall(r"(?<!\w)[^\W\d_]+", text)[1:]:
            if len(token) > 1 and token[0].isupper() and (token[1:].islower() or token.isupper()):
                words.update(normalize(token).split())
    ref = normalize(reference)
    original, alternate = [error_events(ref, normalized[i]) for i in (fixed, best)]
    bounds = interval(candidates[best], candidates)
    practical_width = max(0.0, min(oracle.GRID[-1], bounds[1]) - bounds[0]) if bounds else 0.0
    first = candidates[best]["first_pass_cost"]
    aux = candidates[best]["auxiliary_cost"]
    return dict(
        fixed_edits=dict(event_types(original - alternate, words)),
        new_edits=dict(event_types(alternate - original, words)),
        qwen_rank=1 + sum(c["first_pass_cost"] < first for c in candidates),
        auxiliary_rank=None
        if aux is None
        else 1 + sum(c["auxiliary_cost"] is not None and c["auxiliary_cost"] < aux for c in candidates),
        weight_interval=None if bounds is None else [x if math.isfinite(x) else None for x in bounds],
        width_in_grid_range=practical_width,
    )


def evaluate(panel, policies, *, dataset, audit_file=None):
    """Select per chunk, score after joining chunks, and audit single-chunk units."""
    refs = direction.keyed(panel["references"])
    groups = defaultdict(list)
    for row in refs.values():
        groups[row["group_id"]].append(row)
    normalize = lru_cache(maxsize=8192)(normalize_hf_english)
    candidates_by_id = direction.keyed(panel["candidates"])
    if refs.keys() != candidates_by_id.keys():
        raise ValueError(f"{dataset}: different reference and candidate coverage")
    totals = defaultdict(Counter)
    paired = defaultdict(lambda: np.zeros((len(policies) + 1, 2)))
    audit_totals = defaultdict(Counter)
    audit_counts = Counter()
    for group, rows in groups.items():
        rows.sort(key=lambda r: r["chunk_index"])
        if len({r["reference"] for r in rows}) != 1 or len({r["chunk_index"] for r in rows}) != len(rows):
            raise ValueError(f"{dataset}: inconsistent chunk metadata for {group}")
        reference = rows[0]["reference"]
        ref = normalize(reference)
        selections = []
        for row in rows:
            candidates = candidates_by_id[row["id"]]["candidates"][:N]
            if not candidates or any(
                not math.isfinite(c["first_pass_cost"])
                or (c["auxiliary_cost"] is not None and not math.isfinite(c["auxiliary_cost"]))
                for c in candidates
            ):
                raise ValueError(f"{dataset}: invalid candidate pool for {row['id']}")
            fixed = bidirectional_rescoring.pick_candidate(candidates, scale=panel["weight"], speech_policy=None)
            fixed_index = next(i for i, c in enumerate(candidates) if c is fixed)
            normalized = [normalize(c["text"]) for c in candidates]
            qwen_costs = [c["first_pass_cost"] for c in candidates]
            fused_costs = [fused_cost(c, panel["weight"]) for c in candidates]
            chosen = {"fixed": fixed_index}
            for method, costs in zip(MBR, (qwen_costs, fused_costs), strict=True):
                names = [name for name, (m, _) in policies.items() if m == method]
                chosen.update(
                    zip(names, consensus(normalized, costs, [policies[name][1] for name in names]), strict=True)
                )
            selections.append([candidates[i]["text"] for i in chosen.values()])
        found = {}

        def edits(hyp):
            if hyp not in found:
                found[hyp] = direction.counts(ref, hyp)
            return found[hyp]

        for i, (name, chunks) in enumerate(zip(chosen, zip(*selections, strict=True), strict=True)):
            count = edits(normalize(" ".join(chunks)))
            oracle.add(totals[name], count)
            if audit_file is not None:
                paired[cc.cluster_id(dataset, group)][i] += count["total"], count["ref_len"]
        if audit_file is None or len(rows) != 1:
            continue

        reachable = {0, fixed_index, *oracle.positive_weight_winners(candidates)}
        for w in oracle.GRID:
            selected = bidirectional_rescoring.pick_candidate(candidates, scale=w, speech_policy=None)
            reachable.add(next(i for i, c in enumerate(candidates) if c is selected))

        def key(i):
            # Keep the fixed winner when there is no reference-edit improvement.
            return edits(normalized[i])["total"], i != fixed_index, i

        best = min(reachable, key=key)
        oracle.add(audit_totals["scale_oracle"], edits(normalized[best]))
        oracle.add(audit_totals["pool_oracle"], edits(normalized[min(range(len(candidates)), key=key)]))
        audit_counts["units"] += 1
        for method in MBR:
            change = edits(normalized[chosen[method]])["total"] - edits(normalized[fixed_index])["total"]
            audit_counts[f"{method}_errors_fixed"] += max(0, -change)
            audit_counts[f"{method}_errors_introduced"] += max(0, change)
        if best != fixed_index:
            detail = audit_row(reference, normalized, candidates, fixed_index, best, normalize)
            audit_counts["improved_units"] += 1
            for field in ("fixed_edits", "new_edits"):
                audit_totals[field].update(detail[field])
            for model in ("qwen_rank", "auxiliary_rank"):
                rank = detail[model]
                bucket = "unscorable" if rank is None else "1" if rank == 1 else "2–4" if rank <= 4 else "5+"
                audit_totals[model][bucket] += 1
            width = detail["width_in_grid_range"]
            audit_totals["width"]["0" if width == 0 else "(0, 0.25)" if width < 0.25 else "≥0.25"] += 1
            detail.update(
                id=rows[0]["id"],
                reference=reference,
                fixed=fixed["text"],
                oracle=candidates[best]["text"],
                fixed_counts=edits(normalized[fixed_index]),
                oracle_counts=edits(normalized[best]),
            )
            audit_file.write(json.dumps(detail, ensure_ascii=False) + "\n")

    if "fixed_score" in panel and any(n != panel["fixed_score"][k] for k, n in totals["fixed"].items()):
        raise ValueError(f"{dataset}: frozen system does not reproduce")
    results = {name: dict(wer=direction.wer([count]), counts=dict(count)) for name, count in totals.items()}
    if audit_file is not None:
        intervals = cc.paired_bootstrap(np.stack(list(paired.values())), [[]] + [[0]] * len(policies))
        for row, confidence in zip(results.values(), intervals, strict=True):
            if "delta" in confidence:
                row.update(delta=confidence["delta"], delta_ci=confidence["delta_ci"])
    return dict(
        results=results,
        audit=dict(audit_counts, **{k: dict(v) for k, v in audit_totals.items()}),
        all_single_chunk=len(groups) == len(refs),
    )


def read(path):
    return json.loads(Path(path.get_path()).read_text())


class TuneConsensusJob(Job):
    def __init__(self, dev, *, version):
        self.dev = dev
        self.out_settings = self.output_path("settings.json")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=6, time=2))

    def run(self):
        policies = {f"{m}/{t:g}": (m, t) for m in MBR for t in TEMPERATURES}
        results = {name: evaluate(panel, policies, dataset=name)["results"] for name, panel in self.dev.items()}
        selected = {}
        for m in MBR:
            best = min(
                (k for k in policies if policies[k][0] == m), key=lambda k: mean(d[k]["wer"] for d in results.values())
            )
            selected[m] = policies[best]
        Path(self.out_settings.get_path()).write_text(
            json.dumps(dict(selected=selected, development=results), indent=2)
        )


class EvalConsensusJob(Job):
    def __init__(self, panel, settings, *, dataset, version):
        self.panel, self.settings, self.dataset = panel, settings, dataset
        self.out_summary = self.output_path("summary.json")
        self.out_audit = self.output_path("oracle-changes.jsonl")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=6, time=2))

    def run(self):
        with open(self.out_audit.get_path(), "w", encoding="utf-8") as audit:
            result = evaluate(self.panel, read(self.settings)["selected"], dataset=self.dataset, audit_file=audit)
        Path(self.out_summary.get_path()).write_text(json.dumps(result, indent=2))


class ConsensusReportJob(Job):
    def __init__(self, runs, settings, *, version):
        self.runs, self.settings = runs, settings
        self.out_report = self.output_path("report.md")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        data = {
            model: dict(
                settings=read(self.settings[model]),
                **{part: {name: read(path) for name, path in panel.items()} for part, panel in partitions.items()},
            )
            for model, partitions in self.runs.items()
        }
        lines = [
            "# Consensus rescoring and scale-oracle audit",
            "",
            "All systems use the same up-to-16 Speech Qwen 1.7B candidates. Consensus minimizes expected word edit distance with softmax weights over the best-cost representative of each HF-normalized wording. The only tuning parameter is the temperature, selected separately for each consensus condition by mean development WER.",
            "The public test sets were inspected in earlier experiments. WER averages weight each set equally. Per-set intervals are unadjusted paired 95% source-cluster intervals.",
            "",
            "| Auxiliary | Evaluation sets | Fixed WER % | Qwen consensus % | Fused consensus % | Scale oracle % | Pool oracle % | Fused share of scale gap |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for model, row in data.items():
            tests = row["open_asr"]
            for names in (list(tests), [k for k, v in tests.items() if v["all_single_chunk"]]):
                scores = [mean(tests[k]["results"][m]["wer"] for k in names) for m in ("fixed", *MBR)]
                tail = "— | — | —"
                if all(tests[k]["all_single_chunk"] for k in names):
                    scale, pool = [
                        mean(direction.wer([tests[k]["audit"][m]]) for k in names)
                        for m in ("scale_oracle", "pool_oracle")
                    ]
                    gap = scores[0] - scale
                    recovered = f"{(scores[0] - scores[2]) / gap:.1%}" if gap > 0 else "—"
                    tail = f"{scale:.3f} | {pool:.3f} | {recovered}"
                lines.append(f"| {model} | {len(names)} | " + " | ".join(f"{n:.3f}" for n in scores) + f" | {tail} |")
        for model, row in data.items():
            temperatures = ", ".join(f"{m} {t:g}" for m, t in row["settings"]["selected"].values())
            lines.extend(["", f"## {model}", "", f"Development-selected temperatures were {temperatures}."])
            for part in ("development", "open_asr"):
                lines.extend(
                    [
                        "",
                        f"### {part.replace('_', ' ').title()}",
                        "",
                        "| Set | Fixed WER % | Qwen consensus % | Fused consensus % | Fused Δ [95% CI] | Errors fixed / introduced |",
                        "|---|---:|---:|---:|---|---|",
                    ]
                )
                for name, entry in row[part].items():
                    r, audit = entry["results"], entry["audit"]
                    fused = r[MBR[1]]
                    lo, hi = fused["delta_ci"]
                    change = (
                        f"{audit.get('fused_consensus_errors_fixed', 0)} / {audit.get('fused_consensus_errors_introduced', 0)}"
                        if entry["all_single_chunk"]
                        else "—"
                    )
                    lines.append(
                        f"| {name} | {r['fixed']['wer']:.3f} | {r[MBR[0]]['wer']:.3f} | {fused['wer']:.3f} | {fused['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {change} |"
                    )
                lines.extend(
                    [
                        "",
                        "| Set | Scale oracle % | Pool oracle % | Improved units | Fixed edits S/D/I | New edits S/D/I | Number edits fixed/new | Possible-name edits fixed/new |",
                        "|---|---:|---:|---:|---|---|---|---|",
                    ]
                )
                for name, entry in row[part].items():
                    if not entry["all_single_chunk"]:
                        continue
                    a = entry["audit"]
                    fixed, new = a.get("fixed_edits", {}), a.get("new_edits", {})
                    sdi = [" / ".join(str(c.get(k, 0)) for k in ("sub", "del", "ins")) for c in (fixed, new)]
                    lines.append(
                        f"| {name} | {direction.wer([a['scale_oracle']]):.3f} | {direction.wer([a['pool_oracle']]):.3f} | {a.get('improved_units', 0)} / {a['units']} | {sdi[0]} | {sdi[1]} | {fixed.get('number', 0)} / {new.get('number', 0)} | {fixed.get('possible_name', 0)} / {new.get('possible_name', 0)} |"
                    )
                lines.extend(
                    [
                        "",
                        "| Set | Qwen rank 1 / 2–4 / 5+ | Auxiliary rank 1 / 2–4 / 5+ / unscorable | Winning width 0 / <0.25 / ≥0.25 |",
                        "|---|---|---|---|",
                    ]
                )
                for name, entry in row[part].items():
                    if not entry["all_single_chunk"]:
                        continue
                    fields = {
                        "qwen_rank": ("1", "2–4", "5+"),
                        "auxiliary_rank": ("1", "2–4", "5+", "unscorable"),
                        "width": ("0", "(0, 0.25)", "≥0.25"),
                    }
                    buckets = [
                        " / ".join(str(entry["audit"].get(k, {}).get(v, 0)) for v in group)
                        for k, group in fields.items()
                    ]
                    lines.append(f"| {name} | " + " | ".join(buckets) + " |")
        lines.extend(
            [
                "",
                "Oracle audit tables use single-chunk units so a per-utterance oracle never sees the reference for only part of a recording. The two-pass WER still scores all sets, joining chunks where needed.",
                "Oracle edit events use HF-normalized words and reference-position alignment. Ties in alignment and compound equivalence can make event counts differ from the official WER counts. Possible names use non-initial title case or acronyms in references or hypotheses with mixed case. Numeric edits use digits. The rank and interval tables cover only oracle improvements. Interval widths are clipped to weights 0–4. A width of zero includes candidates reached only at weight zero, at a grid tie, or above weight 4.",
            ]
        )
        Path(self.out_report.get_path()).write_text("\n".join(lines) + "\n")
        Path(self.out_summary.get_path()).write_text(json.dumps(data, indent=2) + "\n")


def run(output_root):
    root = Path(output_root).resolve()
    protocol, _, digest = frozen_protocol(root)
    previous = f"bidirectional-open-asr-v{LEADERBOARD}/{digest[:16]}"
    heldout = read(completed(root / previous / "summary.json"))["datasets"]
    version = analysis_version(sys.modules[__name__], scoring, cc, oracle, direction, bidirectional_rescoring)
    runs, settings = {}, {}
    with ExperimentContext(f"consensus-rescoring/{digest[:16]}"):
        for slug, model in oracle.MODELS:
            fixed_rows = {
                name: next(r for r in heldout[name]["rows"] if (r["model"], r["lm"]) == (direction.QWEN, model))
                for name in PUBLIC_SUITE
            }
            (weight,) = {r["scale"] for r in fixed_rows.values()}
            dev = {}
            dev_records = protocol["selected"][direction.QWEN + " | None | standalone | fast"]["dev"]
            for name in protocol["dev_datasets"]:
                refs = completed(dev_records[name]["references"])
                if sha(refs.get_path()) != dev_records[name]["reference_sha256"]:
                    raise ValueError(f"{name}: frozen development reference changed")
                dev[name] = dict(
                    references=refs,
                    weight=weight,
                    candidates=completed(
                        root
                        / "bidirectional-rescoring"
                        / digest[:16]
                        / name
                        / f"speech-qwen-primary/rescore-with-{slug}/rescored-candidates.jsonl"
                    ),
                )
            test = {}
            for name, fixed in fixed_rows.items():
                src = Path(gs.ALIAS_DIR) / previous / name / "speech-qwen-primary" / f"rescore-with-{slug}"
                refs = completed(cc.parameters_flat(src / "scoring")["references"])
                if sha(refs.get_path()) != fixed["reference_sha256"]:
                    raise ValueError(f"{name}: frozen evaluation reference changed")
                test[name] = dict(
                    references=refs,
                    weight=weight,
                    fixed_score=fixed["summary"],
                    candidates=completed(cc.parameters_flat(src / "selection")["candidates"]),
                )
            with ExperimentContext(slug):
                tune = TuneConsensusJob(dev, version=version)
                tune.add_alias("tune")
                settings[model] = tune.out_settings
                tk.register_output("settings.json", tune.out_settings)
                runs[model] = {}
                for part, panels in (("development", dev), ("open_asr", test)):
                    runs[model][part] = {}
                    for name, panel in panels.items():
                        with ExperimentContext(f"{part}/{name}"):
                            job = EvalConsensusJob(panel, tune.out_settings, dataset=name, version=version)
                            job.add_alias("scoring")
                            runs[model][part][name] = job.out_summary
                            tk.register_output("oracle-changes.jsonl", job.out_audit)
        report = ConsensusReportJob(runs, settings, version=version)
        report.add_alias("report")
        tk.register_output("summary.json", report.out_summary)
    register_job_report("reports/asr-lm/consensus-rescoring.md", report.out_report, title="Consensus rescoring")
    return report

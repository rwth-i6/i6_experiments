"""Trivia self-play rows from the written asker prompts: the leak filter, the answerer's prompt, the roles, the task
spec and the judge's notes (no LLM). The grading path: the only job here that reads the answers."""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path

from sisyphus import Job, Task, tk

# module level: a Sisyphus worker cannot import a recipe package lazily after its chdir (check_worker_lazy_imports)
from speech_llm.full_duplex.common.tasks.comprehension import TriviaAsk, answer_forms, gold_forms, mentions

#: the answerer's persona prompts: side B of these self-play set categories (listeners and explainers who know nothing
#: of A's topic); the other half of the rows take a general assistant prompt (``system_prompts``)
ANSWERER_CATEGORIES = ("listener_curious", "listener_advice")
#: the share of rows whose answerer gets a persona (the rest: a general assistant prompt)
PERSONA_SHARE = 0.5
CATEGORY, PROBE_CATEGORY = "trivia_ask", "trivia_ask_probe"
LEVEL = "general"


def probe_names(n_probe: int) -> list:
    """The probe pool's scenario names (fixed: the arms' ``probe_ids`` name them before the job runs)."""
    return [f"trivia_probe_{i:02d}" for i in range(int(n_probe))]


def load_answerer_personas(scenarios: str) -> list:
    """Side B's prompts of the ``ANSWERER_CATEGORIES`` rows of a self-play training set, unique, in set order."""
    from datasets import load_from_disk

    ds = load_from_disk(scenarios).select_columns(["category", "context_other"])
    return list(dict.fromkeys(r["context_other"][0] for r in ds if r["category"] in ANSWERER_CATEGORIES))


def leak(prompt: str, golds: list, questions: list) -> bool:
    """Whether ``prompt`` holds a gold answer or one of its specific aliases (``answer_forms``: normalised whole tokens,
    no broader or other names such as "United States" for "Connecticut"; not the ones its question's text holds) of
    any of ``golds`` (aligned with ``questions``)."""
    return any(mentions(prompt, answer_forms(g["answer"], g["aliases"], q)) for g, q in zip(golds, questions))


def filter_and_assign(
    written: list, gold: dict, personas: list, assistants: list, seed: int
) -> tuple[list, dict, list]:
    """Each written row's answerer prompt (persona on ``PERSONA_SHARE`` of the rows, else an assistant prompt; drawn for
    every row from ``seed``), then the leak filter: a row is dropped when a question's own text holds its gold answer
    (not an alias: asking it says the answer), or the asker or answerer prompt holds the answer (``leak``).
    -> (kept rows, drop counts by reason and variant, the dropped rows verbatim)."""
    rng = random.Random(seed)
    kept, drops, dropped = [], Counter(), []
    for r in written:
        persona = rng.random() < PERSONA_SHARE
        answerer = personas[rng.randrange(len(personas))] if persona else assistants[rng.randrange(len(assistants))]
        golds = [gold[i] for i in r["ids"]]
        side = (
            "question"
            if any(mentions(q, gold_forms(g["answer"], [])) for q, g in zip(r["questions"], golds))
            else "asker"
            if leak(r["prompt"], golds, r["questions"])
            else "answerer"
            if leak(answerer, golds, r["questions"])
            else None
        )
        if side:
            drops[f"{side}_{r['variant']}"] += 1
            dropped.append({**r, "leak": side, "answerer_prompt": answerer, "gold": golds})
            continue
        kept.append({**r, "answerer_prompt": answerer, "answerer_source": "persona" if persona else "assistant"})
    return kept, dict(sorted(drops.items())), dropped


def write_pool(d: str, category: str, rows: list, names: list, gold: dict, cap, seed: int) -> list:
    """``rows`` as a ``ComprehensionScenarioPool``-layout pool in ``d`` (``TriviaAsk.make``: the asker's side drawn
    from ``seed``); ``cap``: the judge's alias cap (``knowledge_reward.cap_aliases``) -> the provenance rows."""
    rng = random.Random(seed)
    os.makedirs(d, exist_ok=True)
    scen, names_j, grader, tasks, prov = [], {}, {}, {}, []
    for name, r in zip(names, rows):
        qs = [
            {**gold[i], "id": i, "question": q, "shown_aliases": cap(gold[i]["aliases"])}
            for i, q in zip(r["ids"], r["questions"])
        ]
        spec, pa, pb, info = TriviaAsk.make(
            rng, questions=qs, asker_prompt=r["prompt"], answerer_prompt=r["answerer_prompt"], variant=r["variant"]
        )
        scen.append([category, name, pa, pb, LEVEL])
        names_j[name], grader[name], tasks[name] = [None, None], info, json.dumps(spec)
        prov.append(
            {
                "name": name,
                "row": r["row"],
                "variant": r["variant"],
                "asker": "AB"[spec["sender"]],
                "answerer_source": r["answerer_source"],
                "persona_id": r["persona_id"],
                "ids": r["ids"],
            }
        )
    for fn, obj in (
        ("scenarios.json", scen),
        ("names.json", names_j),
        ("grader_info.json", grader),
        ("tasks.json", tasks),
        ("pool.json", {"minimal_prefix": False}),
    ):
        Path(os.path.join(d, fn)).write_text(json.dumps(obj, indent=1))
    with open(os.path.join(d, "provenance.jsonl"), "w") as f:
        for p in prov:
            f.write(json.dumps(p) + "\n")
    return prov


def build_trivia_pool(
    prompts: str,
    answers: str,
    scenarios: str,
    system_prompts: str,
    out_dir: str,
    out_probe: str,
    out_stats: str,
    out_leaks: str,
    *,
    n: int,
    n_probe: int,
    seed: int,
) -> dict:
    """``TriviaScenarioPool.run`` on plain paths: the probe pool is the first ``n_probe / 2`` kept rows of each
    variant (writer order), the training pool the first ``n`` of the rest -> stats."""
    import sys

    from ..common import speech_llm_src

    sys.path.insert(0, speech_llm_src())  # the worker's cwd is the job dir: ``speech_llm`` is not importable
    from speech_llm.full_duplex.moshi_family.rl.data.system_prompts import load_pool
    from speech_llm.full_duplex.moshi_family.rl.rewards.knowledge_reward import cap_aliases

    with open(prompts) as f:
        written = [json.loads(line) for line in f if line.strip()]
    with open(answers) as f:
        gold = {g["id"]: g for g in (json.loads(line) for line in f if line.strip())}
    # the knowledge task's v10 assistant prompts: the pool's train split without the prompts that forbid questions
    assistants = load_pool(system_prompts, split="train", exclude_forbidding=True)
    kept, drops, dropped = filter_and_assign(written, gold, load_answerer_personas(scenarios), assistants, seed)
    assert n_probe % len(TriviaAsk.variants) == 0, f"n_probe {n_probe}: the same number of rows per variant"
    per_variant = n_probe // len(TriviaAsk.variants)
    by_variant = {v: [j for j, r in enumerate(kept) if r["variant"] == v] for v in TriviaAsk.variants}
    probe_at = sorted(j for at in by_variant.values() for j in at[:per_variant])
    taken = set(probe_at)
    rest = [r for j, r in enumerate(kept) if j not in taken]
    if len(probe_at) < n_probe or len(rest) < n:
        raise RuntimeError(f"{len(kept)} rows survive the leak filter, {n_probe} (balanced) + {n} wanted ({drops})")
    probe_rows = [kept[j] for j in probe_at]
    probe = write_pool(out_probe, PROBE_CATEGORY, probe_rows, probe_names(n_probe), gold, cap_aliases, seed + 1)
    names = [f"trivia_{i:05d}" for i in range(n)]
    train = write_pool(out_dir, CATEGORY, rest[:n], names, gold, cap_aliases, seed + 2)
    with open(out_leaks, "w") as f:
        for r in dropped:
            f.write(json.dumps(r) + "\n")
    rows = probe + train
    stats = {
        "written": len(written),
        "leak_dropped": drops,
        "leak_dropped_total": sum(drops.values()),
        "kept": len(kept),
        "probe": len(probe),
        "train": len(train),
        "variant": dict(Counter(p["variant"] for p in rows)),
        "asker": dict(Counter(p["asker"] for p in rows)),
        "answerer_source": dict(Counter(p["answerer_source"] for p in rows)),
        "questions_per_row": dict(Counter(len(p["ids"]) for p in rows)),
        "assistant_prompts": len(assistants),
    }
    Path(out_stats).write_text(json.dumps(stats, indent=1))
    print(f"[trivia-pool] {stats}", flush=True)
    return stats


class TriviaScenarioPool(Job):
    """Trivia self-play pools from ``TriviaAskerPrompts.out_prompts`` and ``TriviaAnswers.out_answers``
    (``build_trivia_pool``): ``pool/`` (``n`` rows, category ``trivia_ask``) and ``probe_pool/`` (``n_probe`` rows,
    category ``trivia_ask_probe``, names ``probe_names``), each in ``ComprehensionScenarioPool``'s layout plus
    ``provenance.jsonl``; ``stats.json`` (leak filter drops by side and variant, variants, roles, answerer sources);
    ``leaks.jsonl`` (the dropped rows verbatim). ``scenarios``: the self-play set whose listener B personas answer;
    ``system_prompts``: the ``SystemPromptPool`` whose train prompts (without the ones forbidding questions) answer."""

    def __init__(
        self,
        *,
        prompts: tk.Path,
        answers: tk.Path,
        scenarios: tk.Path,
        system_prompts: tk.Path,
        n: int,
        n_probe: int,
        seed: int = 0,
    ):
        self.prompts, self.answers, self.scenarios, self.system_prompts = prompts, answers, scenarios, system_prompts
        self.n, self.n_probe, self.seed = int(n), int(n_probe), int(seed)
        self.out_dir = self.output_path("pool", directory=True)
        self.out_probe_dir = self.output_path("probe_pool", directory=True)
        self.out_stats = self.output_path("stats.json")
        self.out_leaks = self.output_path("leaks.jsonl")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        build_trivia_pool(
            self.prompts.get_path(),
            self.answers.get_path(),
            self.scenarios.get_path(),
            self.system_prompts.get_path(),
            self.out_dir.get_path(),
            self.out_probe_dir.get_path(),
            self.out_stats.get_path(),
            self.out_leaks.get_path(),
            n=self.n,
            n_probe=self.n_probe,
            seed=self.seed,
        )

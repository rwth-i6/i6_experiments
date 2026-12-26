"""Print the system prompts an arm trained under, so a live talk (``!voice`` / ``!meet``) can use its own distribution.

Reads the run's own files, no config load: ``output/run_names.json`` -> the job -> its ``output/config.json`` (RL V2)
or ``output/config.yaml`` (SFT), then seeded samples of the prompt pools and datasets they name: the knowledge
task's prompts (a pool, else the family's default prompt), the self-play scenarios' two sides, the partner mix's
open / generic prompts, the SFT anchor's and an SFT run's corpus prompts (``system_prompt_key``). Run from the setup
root:
    .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tools/arm_prompts.py "MT v10" [-n 5] [--seed 0]
``arm``: a short name, an output name, or a unique substring of either (case ignored).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import sys

RUN_NAMES = "output/run_names.json"
ENGINE = "recipe/speech_llm/full_duplex/internal_models/personaplex/engine.py"
KNOWLEDGE_KINDS = ("knowledge_questions", "knowledge_episodes")
PROMPT_COLUMNS = ("context", "system_prompt")  # PersonaPlex / base-Moshi rows, Haru rows


def resolve(arm: str) -> tuple[str, dict]:
    """(job id, its run_names entry) of ``arm``; exits with the candidates when it is not unique."""
    with open(RUN_NAMES) as f:
        names = json.load(f)
    a = arm.lower()
    for match in (
        lambda r: a in (r["short"].lower(), r["output"].lower(), r["output"].rsplit("/", 1)[-1].lower()),
        lambda r: a in r["short"].lower() or a in r["output"].lower(),
    ):
        hits = [(j, r) for j, r in names.items() if match(r)]
        if len(hits) == 1:
            return hits[0]
        if hits:
            sys.exit(f"{arm!r} matches {len(hits)} arms: " + "; ".join(sorted(r["short"] for _, r in hits)))
    sys.exit(f"{arm!r}: no arm in {RUN_NAMES} (short names: !voice list)")


def default_prompt() -> str:
    """PersonaPlex's ``DEFAULT_SYSTEM_PROMPT`` (read from the engine's source: no torch import)."""
    with open(ENGINE) as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "DEFAULT_SYSTEM_PROMPT":
            return ast.literal_eval(node.value)
    return "?"


def sample(items: list, n: int, rng: random.Random) -> list:
    return rng.sample(items, min(n, len(items)))


def pool_prompts(pool: dict, n: int, rng: random.Random) -> list[str]:
    """``n`` seeded texts of a ``PromptPool`` (its split, minus the question-forbidding rows if it excludes them)."""
    path = os.path.join(pool["path"], "prompts.jsonl") if os.path.isdir(pool["path"]) else pool["path"]
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    rows = [r for r in rows if r["split"] == pool.get("split", "train")]
    if pool.get("exclude_forbidding"):
        rows = [r for r in rows if not r.get("forbids_questions")]
    return [r["text"] for r in sample(rows, n, rng)]


def _dataset(path: str):
    """An HF dataset on disk (a DatasetDict: its train split, else the first), None when it is gone."""
    from datasets import load_from_disk

    if not os.path.isdir(path):
        return None
    ds = load_from_disk(path)
    if hasattr(ds, "keys"):
        ds = ds["train"] if "train" in ds else ds[next(iter(ds))]
    return ds


def column(path: str, key: str | None, n: int, rng: random.Random) -> list[str]:
    """``n`` seeded distinct prompts of an HF dataset on disk: column ``key`` (None: ``context``, else
    ``system_prompt``); a list value (prompt levels): one item, drawn."""
    ds = _dataset(path)
    if ds is None:
        return [f"(dataset gone: {path})"]
    key = key or next((k for k in PROMPT_COLUMNS if k in ds.column_names), PROMPT_COLUMNS[0])
    if key not in ds.column_names:
        return [f"(no column {key!r}; columns {ds.column_names})"]
    ds = ds.select_columns([key])  # no audio decoding
    out = []
    for i in sample(range(len(ds)), 4 * n, rng):
        v = ds[i][key]
        v = str(rng.choice(v)) if isinstance(v, list) and v else str(v)
        if v not in out:
            out.append(v)
        if len(out) == n:
            break
    return out


def show(title: str, prompts: list[str]) -> None:
    print(f"\n## {title}")
    for p in prompts:
        print(f"- {p!r}")


def rl_v2(cfg: dict, n: int, rng: random.Random) -> None:
    """Per task of an RL V2 ``config.json``: its knowledge / self-play / partner-mix prompts; then the SFT anchor's
    corpus prompts and the prompt augmentation every training prompt gets."""
    family = cfg["model"].get("kind", "?")
    for t in cfg["tasks"]:
        src, ro, name = t["source"], t["rollout"], t.get("name") or t["source"]["kind"]
        if src["kind"] in KNOWLEDGE_KINDS:
            sp = (src.get("inner") or src).get("system_prompts")
            if sp:
                show(f"{name}: knowledge prompts (pool, {sp.get('empty_share', 0.2):g} of draws empty)",
                     pool_prompts(sp, n, rng))  # fmt: skip
            else:
                own = [default_prompt()] if family == "personaplex_model" else ["(the family's default prompt)"]
                show(f"{name}: knowledge prompt (no pool: the run's prompt, {family})", own)
        elif src["kind"] == "selfplay_scenarios":
            show(f"{name}: self-play scenarios, side A (context)", column(src["scenarios"], "context", n, rng))
            show(f"{name}: self-play scenarios, side B (context_other)",
                 column(src["scenarios"], "context_other", n, rng))  # fmt: skip
        else:
            print(f"\n## {name}: source kind {src['kind']!r}: no system prompt read")
        mix = ro.get("partner_mix") or {}
        for side in ("open", "generic"):
            if mix.get(f"{side}_prompts"):
                show(f"{name}: partner mix {side} prompts", sample(list(mix[f"{side}_prompts"]), n, rng))
            if mix.get(f"{side}_pool"):
                show(f"{name}: partner mix {side} prompts (pool)", pool_prompts(mix[f"{side}_pool"], n, rng))
        if ro.get("duration_prompt"):
            print(f"\n{name}: every prompt gets the duration line {ro['duration_prompt']!r}")
    anchor = (cfg.get("train") or {}).get("sft_anchor") or {}
    for i, part in enumerate(anchor.get("parts") or ([anchor] if anchor.get("data") else [])):
        key = part.get("system_prompt_key")
        if key and part.get("data"):
            show(f"SFT anchor part {i}: {key} (strip prefix {part.get('strip_prompt_prefix')!r})",
                 column(part["data"], key, n, rng))  # fmt: skip
    aug = (cfg.get("train") or {}).get("prompt_augment")
    if aug:
        print(f"\nprompt augmentation on every training prompt: {aug}")


def sft(cfg_path: str, n: int, rng: random.Random) -> None:
    """An SFT ``config.yaml``: its prompt keys, then each corpus's prompt column (a mix: ``n`` draws by weight)."""
    import yaml

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    key = cfg.get("system_prompt_key")
    for k, v in cfg.items():
        if "prompt" in k and k != "system_prompt_key" and isinstance(v, str):
            show(k, [v])
    for k in ("train_data", "knowledge_data", "aux_data"):
        if cfg.get(k):
            show(f"{k} ({cfg[k].rsplit('/', 3)[-3]})", column(cfg[k], key, n, rng))
    mix = cfg.get("train_data_mix") or []
    if mix:  # n draws by the mix weights, one prompt each
        picks = rng.choices(range(len(mix)), weights=[m.get("weight", 1.0) for m in mix], k=n)
        prompts = [p for i in picks for p in column(mix[i]["path"], key, 1, rng)]
        show(f"train_data_mix ({len(mix)} datasets, {n} draws by weight)", prompts)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("arm")
    a.add_argument("-n", type=int, default=5, help="prompts per source")
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args()
    jid, entry = resolve(args.arm)
    out = os.path.join("work", jid, "output")
    print(f"# {entry['short']} ({entry['category']}): output/{entry['output']}")
    card = os.path.join(out, "experiment_card.json")
    if os.path.exists(card):
        with open(card) as f:
            print(f"change: {json.load(f).get('change', '')[:300]}")
    rng = random.Random(args.seed)
    if os.path.exists(os.path.join(out, "config.json")):
        with open(os.path.join(out, "config.json")) as f:
            cfg = json.load(f)
        if "tasks" in cfg:
            return rl_v2(cfg, args.n, rng)
    if os.path.exists(os.path.join(out, "config.yaml")):
        return sft(os.path.join(out, "config.yaml"), args.n, rng)
    sys.exit(f"{out}: neither an RL V2 config.json nor an SFT config.yaml (RL V1 runs, or write_config not run yet)")


if __name__ == "__main__":
    main()

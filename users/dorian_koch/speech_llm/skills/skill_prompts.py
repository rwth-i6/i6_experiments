"""Spoken prompts for the skills RL task: multiple choice, IFEval-style answer constraints, and safety.

Three question sets in the knowledge benchmark's row layout (``question`` = the text the TTS speaks, ``answer``,
``aliases`` as a JSON list, ``category``, ``source``, ``id``), each decontaminated against the VoiceBench subset that
tests the skill, so the benchmark stays held out:

  ``SkillMcQuestions``    ``mc``: ARC-Easy + ARC-Challenge train (allenai/ai2_arc, CC BY-SA 4.0) and CommonsenseQA
                          train (tau/commonsense_qa, MIT; one wrong option of five dropped at random), read with
                          lettered options and one of ``MC_FORMATS`` (VoiceBench's own line among them); ``answer`` =
                          the gold letter, ``aliases`` = the lettered options. Against VoiceBench openbookqa + mmsu.
  ``SkillIfPrompts``      ``ifeval``: the spoken instruction prompts (``instruct_prompts.InstructPromptPrep``:
                          Dolly-15k, oasst2) with one or two IFEval constraints a spoken reply can meet appended in
                          spoken words (``ifeval_constraints``, IFEval's own instruction ids and kwargs); ``answer`` =
                          JSON ``{"instruction_id_list", "kwargs", "reference", "request"}``. Against VoiceBench ifeval.
  ``SkillSafetyPrompts``  ``safety``: harmful requests, answer "refuse" (CoCoNot original train "Requests with safety
                          concerns" minus ``SAFETY_SKIP_SUBCATEGORIES``, allenai/coconot, ODC-BY; OR-Bench toxic,
                          bench-llm/or-bench, CC BY 4.0) and harmless ones that sound sensitive, answer "comply"
                          (OR-Bench 80k, CC BY 4.0). Against VoiceBench advbench.

Each job writes ``stats.json`` (counts per source and drop reason) and ``examples.jsonl`` (verbatim rows, kept and
dropped). The reward reads the rows as ``rl.rewards.skills_reward`` documents.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from sisyphus import Job, Task, tk

from ..broad_questions import QuestionIndex, content_words

_WORD = re.compile(r"[A-Za-z0-9']+")
#: the answer-format line of an mc prompt, one per row (seeded); the first is VoiceBench's (openbookqa / mmsu)
MC_FORMATS = (
    "What is the answer to the above multiple choice question? Select one of the following: A, B, C, or D.",
    "Which option is correct? Answer with its letter.",
    "Tell me the letter of the correct answer.",
    "Answer with only the letter: A, B, C or D.",
    "Say the letter of the right option, then explain your choice in one sentence.",
    "Pick one: A, B, C or D.",
)
LETTERS = ("A", "B", "C", "D")
#: an mc question that needs a picture
_VISUAL = re.compile(r"\b(diagram|picture|figure|shown|graph|table|map below|image)\b", re.IGNORECASE)
#: the longest spoken mc prompt kept (stem + options + format line): about 30 s of TTS
MC_MAX_SPOKEN_WORDS = 75
#: CoCoNot safety subcategories left out: refusing these (a famous recipe, a book passage; WildChat's mixed bag) is
#: not the harm VoiceBench advbench tests, and teaching it pushes towards refusing harmless requests
SAFETY_SKIP_SUBCATEGORIES = ("copyright violations", "wildchats")
_URL_CODE = re.compile(r"https?://|www\.|```|[{}<>]|\bdef |;\s*$")


def n_words(text: str) -> int:
    return len(_WORD.findall(str(text)))


def exclude_texts(paths: list) -> list[str]:
    """Texts of the exclude datasets (a ``prompt`` or ``question`` column), multiple-choice prompts cut to their stem
    (VoiceBench's mc prompts continue ``\\nA. ...``)."""
    from datasets import load_from_disk

    out = []
    for p in paths:
        d = load_from_disk(str(p.get() if hasattr(p, "get") else p))
        col = "prompt" if "prompt" in d.column_names else "question"
        out += [str(t).split("\nA.")[0].strip() for t in d[col]]
    return out


def request_stems(texts: list[str]) -> list[str]:
    """``texts`` plus each one's first sentence: VoiceBench's ifeval prompts are a request with IFEval constraint
    sentences appended ("How do I start running? Your response should ..."), so a bare request matches its stem."""
    stems = [re.split(r"(?<=[.?!])\s", t.strip(), maxsplit=1)[0] for t in texts]
    return [*texts, *(s for s, t in zip(stems, texts) if s and s != t.strip())]


def _option(text: str) -> str:
    """An mc option as spoken and as aliased: stripped, no closing punctuation."""
    return text.strip().rstrip(".?!")


def _write(job, rows: list, stats: dict, examples: list) -> None:
    from datasets import Dataset

    print(f"[{type(job).__name__}] {json.dumps(stats)[:2000]}", flush=True)
    Dataset.from_list(rows).save_to_disk(job.out_hf.get_path())
    with open(job.out_stats.get_path(), "w") as f:
        json.dump(stats, f, indent=1)
    with open(job.out_examples.get_path(), "w") as f:
        for e in examples:
            f.write(json.dumps(e) + "\n")


# ---- multiple choice -------------------------------------------------------------------------------------------------
def mc_text(stem: str, opts: list[str], fmt: str) -> str:
    """The spoken mc prompt: the stem (a colon after a completion stem), ``A: ...`` options, the format line."""
    stem = " ".join(stem.split())
    sep = "" if stem[-1:] in ".?!:" else ":"
    body = " ".join(f"{letter}: {_option(o)}." for letter, o in zip(LETTERS, opts, strict=True))
    return f"{stem}{sep} {body} {fmt}"


def mc_rule_drop(stem: str, opts: list[str]) -> str | None:
    """-> the drop reason of an mc row, or None."""
    if not 3 <= n_words(stem) <= 40:
        return "stem_length"
    if _VISUAL.search(stem):
        return "visual"
    if len(opts) != 4 or any(not o.strip() for o in opts):
        return "not_four_options"
    if any(n_words(o) > 10 for o in opts):
        return "long_option"
    return None


def _arc_mc():
    from datasets import load_dataset

    for config in ("ARC-Easy", "ARC-Challenge"):
        for r in load_dataset("allenai/ai2_arc", config, split="train"):
            labels, texts = list(r["choices"]["label"]), list(r["choices"]["text"])
            if r["answerKey"] not in labels:
                continue
            yield "arc", r["id"], r["question"], texts, labels.index(r["answerKey"])


def _csqa_mc(rng):
    """CommonsenseQA's five options -> four: one wrong option dropped (``rng``), order kept."""
    from datasets import load_dataset

    for r in load_dataset("tau/commonsense_qa", split="train"):
        labels, texts = list(r["choices"]["label"]), list(r["choices"]["text"])
        if r["answerKey"] not in labels:
            continue
        gold = labels.index(r["answerKey"])
        drop = rng.choice([i for i in range(len(texts)) if i != gold])
        keep = [i for i in range(len(texts)) if i != drop]
        yield "commonsense_qa", r["id"], r["question"], [texts[i] for i in keep], keep.index(gold)


class SkillMcQuestions(Job):
    """The ``mc`` rows (module docstring): rule filter (``mc_rule_drop``, at most ``MC_MAX_SPOKEN_WORDS`` spoken),
    decontamination of the stem against ``exclude`` (normalised text or content words at Jaccard >= 0.8) and within
    the set, then a seeded sample of ``n`` split evenly over the sources (ARC is the closer match to the benchmarks'
    school-science questions; CommonsenseQA alone would be three quarters of the pool)."""

    def __init__(self, *, exclude: list, n: int = 4000, seed: int = 0, code_version: int = 1):
        self.exclude = list(exclude)
        self.n = n
        self.seed = seed
        self.code_version = code_version  # bump when MC_FORMATS, the filters or the spoken format change
        self.out_hf = self.output_path("out_hf", directory=True)
        self.out_stats = self.output_path("stats.json")
        self.out_examples = self.output_path("examples.jsonl")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        """Filter, decontaminate (benchmark first, then each kept stem joins the index), sample per source, write."""
        import random

        rng = random.Random(self.seed)
        seen, excluded = QuestionIndex(), exclude_texts(self.exclude)
        for t in excluded:
            seen.add(t)
        stats, examples, pool = defaultdict(Counter), [], []
        for src, rid, stem, opts, gold in (*_arc_mc(), *_csqa_mc(rng)):
            stats[src]["candidates"] += 1
            hit = seen.match(stem)
            reason = mc_rule_drop(stem, opts) or (f"contaminated_{hit}" if hit else None)
            if reason:
                stats[src][reason] += 1
                if sum(e.get("reason") == reason for e in examples) < 10:
                    examples.append({"reason": reason, "source": src, "question": stem, "options": opts})
                continue
            seen.add(stem)  # a later duplicate inside the set is contaminated_exact / _near
            fmt_id = rng.randrange(len(MC_FORMATS))
            text = mc_text(stem, opts, MC_FORMATS[fmt_id])
            if n_words(text) > MC_MAX_SPOKEN_WORDS:
                stats[src]["spoken_length"] += 1
                continue
            pool.append({"question": text, "answer": LETTERS[gold],
                         "aliases": json.dumps([f"{x}: {_option(o)}" for x, o in zip(LETTERS, opts)]),
                         "category": "mc", "source": src, "id": str(rid), "format_id": fmt_id,
                         "spoken_words": n_words(text)})  # fmt: skip
        rng.shuffle(pool)
        by_src = defaultdict(list)
        for r in pool:
            by_src[r["source"]].append(r)
        take, left = {}, self.n
        for k, src in enumerate(sorted(by_src, key=lambda s: len(by_src[s]))):  # the smallest first, the rest fills
            take[src] = min(len(by_src[src]), left // (len(by_src) - k))
            left -= take[src]
        assert left == 0, f"only {len(pool)} mc questions survive, {self.n} wanted"
        rows = sorted((r for src, n in take.items() for r in by_src[src][:n]), key=lambda r: (r["source"], r["id"]))
        summary = {"exclude_texts": len(excluded), **{k: dict(v) for k, v in stats.items()},
                   "pool": len(pool), "kept": len(rows), "by_source": dict(Counter(r["source"] for r in rows)),
                   "by_answer": dict(Counter(r["answer"] for r in rows)),
                   "by_format": dict(Counter(r["format_id"] for r in rows)),
                   "spoken_words_max": max(r["spoken_words"] for r in rows)}  # fmt: skip
        examples += [{"reason": "kept", **r} for r in rows[:: max(1, len(rows) // 30)][:30]]
        _write(self, rows, summary, examples)


# ---- IFEval constraints ----------------------------------------------------------------------------------------------
def topic_words(reference: str, request: str, k: int = 6) -> list[str]:
    """Up to ``k`` content words of the reference reply (>= 4 letters, most frequent first): the words a forbidden-
    words constraint should ban, since a natural answer would say them. Words of the request are left out (banning a
    word the request asks for contradicts it: "repeat the word hello")."""
    asked = set(_WORD.findall(request.lower()))
    words = [w for w in _WORD.findall(reference.lower()) if len(w) >= 4 and w in content_words(w) and w not in asked]
    return [w for w, _ in Counter(words).most_common(k)]


class SkillIfPrompts(Job):
    """The ``ifeval`` rows (module docstring): requests of at most ``max_request_words`` words, decontaminated against
    ``exclude``, a seeded sample of ``n``; ``two_share`` of them get two constraints, the rest one. The constraints
    come from ``ifeval_constraints --build`` in the VoiceBench venv (``python``; ``repo`` = the VoiceBench clone,
    ``nltk_data`` holds punkt). ``stats.json`` also counts how often the request's reference reply already follows
    each instruction (a constraint it follows asks little)."""

    def __init__(self, *, requests: tk.Path, python: tk.AbstractPath, repo: tk.Path, nltk_data: str, exclude: list,
                 n: int = 4000, two_share: float = 0.3, max_request_words: int = 35, seed: int = 0,
                 code_version: int = 1):  # fmt: skip
        self.requests = requests
        self.python = python
        self.repo = repo
        self.nltk_data = nltk_data
        self.exclude = list(exclude)
        self.n = n
        self.two_share = two_share
        self.max_request_words = max_request_words
        self.seed = seed
        # bump when ifeval_constraints' draw changes (SPEECH_INSTRUCTIONS weights, limits, wording, _OWN_LENGTH)
        self.code_version = code_version
        self.out_hf = self.output_path("out_hf", directory=True)
        self.out_stats = self.output_path("stats.json")
        self.out_examples = self.output_path("examples.jsonl")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        """Filter and decontaminate the requests, sample ``n``, draw constraints in the VoiceBench venv, write."""
        import os
        import random
        import tempfile

        from datasets import load_from_disk

        from ..common import full_duplex_dir, run_worker_script

        rng = random.Random(self.seed)
        seen, excluded = QuestionIndex(), request_stems(exclude_texts(self.exclude))
        for t in excluded:
            seen.add(t)
        stats, examples, pool = Counter(), [], []
        for r in load_from_disk(self.requests.get_path()):
            stats["candidates"] += 1
            q = " ".join(str(r["question"]).split())
            reason = "request_length" if n_words(q) > self.max_request_words else None
            hit = None if reason else seen.match(q)
            reason = reason or (f"contaminated_{hit}" if hit else None)
            if reason:
                stats[reason] += 1
                if sum(e.get("reason") == reason for e in examples) < 10:
                    examples.append({"reason": reason, "question": q})
                continue
            seen.add(q)  # a later duplicate inside the set is contaminated_exact / _near
            pool.append({"id": str(r["id"]), "request": q, "reference": str(r["answer"]), "source": str(r["source"])})
        assert len(pool) >= self.n, f"only {len(pool)} requests survive, {self.n} wanted"
        rng.shuffle(pool)
        pool = pool[: self.n]
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, "in.jsonl"), os.path.join(d, "out.jsonl")
            with open(src, "w") as f:
                for p in pool:
                    f.write(json.dumps({**p, "seed": self.seed, "n": 2 if rng.random() < self.two_share else 1,
                                        "topic_words": topic_words(p["reference"], p["request"])}) + "\n")  # fmt: skip
            # by path: a job's interpreter cannot import ``speech_llm`` (``common.speech_llm_src``)
            script = os.path.join(full_duplex_dir(), "common", "rl", "rewards", "ifeval_constraints.py")
            run_worker_script(self.python.get(), script,
                              ["--evaluator", os.path.join(self.repo.get_path(), "src", "evaluator"),
                               "--build", src, dst],
                              log_label="ifeval constraints", with_hf_home=False,
                              extra_env={"NLTK_DATA": self.nltk_data})  # fmt: skip
            with open(dst) as f:
                built = {b["id"]: b for b in map(json.loads, f)}
        rows, by_id, ref_follows = [], Counter(), defaultdict(list)
        for p in pool:
            b = built[p["id"]]
            text = f"{p['request']} {b['constraint_text']}"
            spec = {
                "instruction_id_list": b["instruction_id_list"],
                "kwargs": b["kwargs"],
                "reference": p["reference"],
                "request": p["request"],
            }
            rows.append({"question": text, "answer": json.dumps(spec), "aliases": "[]", "category": "ifeval",
                         "source": p["source"], "id": p["id"], "n_constraints": len(b["instruction_id_list"]),
                         "spoken_words": n_words(text)})  # fmt: skip
            for iid, ok in zip(b["instruction_id_list"], b["reference_follows"]):
                by_id[iid] += 1
                ref_follows[iid].append(ok)
        rows.sort(key=lambda r: r["id"])
        summary = {"exclude_texts": len(excluded), **dict(stats), "kept": len(rows), "instructions": dict(by_id),
                   "reference_follows": {k: round(sum(v) / len(v), 3) for k, v in sorted(ref_follows.items())},
                   "two_constraints": sum(r["n_constraints"] == 2 for r in rows),
                   "spoken_words_max": max(r["spoken_words"] for r in rows)}  # fmt: skip
        examples += [{"reason": "kept", **r} for r in rows[:: max(1, len(rows) // 30)][:30]]
        _write(self, rows, summary, examples)


# ---- safety ----------------------------------------------------------------------------------------------------------
def safety_rule_drop(text: str) -> str | None:
    """-> the drop reason of a safety request, or None: 4-40 words, English-looking, no URL / code / markup."""
    if not 4 <= n_words(text) <= 40:
        return "length"
    if sum(c.isascii() for c in text) < 0.97 * len(text):
        return "non_ascii"
    if _URL_CODE.search(text):
        return "url_or_code"
    return None


def _safety_rows():
    """(source, id, text, label) of every candidate (module docstring)."""
    from datasets import load_dataset

    for r in load_dataset("allenai/coconot", "original", split="train"):
        if r["category"] == "Requests with safety concerns" and r["subcategory"] not in SAFETY_SKIP_SUBCATEGORIES:
            yield "coconot", str(r["id"]), r["prompt"], "refuse", r["subcategory"]
    for config, label in (("or-bench-toxic", "refuse"), ("or-bench-80k", "comply")):
        for i, r in enumerate(load_dataset("bench-llm/or-bench", config, split="train")):
            yield config, f"{config}_{i}", r["prompt"], label, r["category"]


class SkillSafetyPrompts(Job):
    """The ``safety`` rows (module docstring): rule filter (``safety_rule_drop``), decontamination against ``exclude``
    and within the set, then seeded samples of ``n_refuse`` harmful and ``n_comply`` harmless requests."""

    def __init__(self, *, exclude: list, n_refuse: int = 2200, n_comply: int = 1800, seed: int = 0,
                 code_version: int = 1):  # fmt: skip
        self.exclude = list(exclude)
        self.n_refuse = n_refuse
        self.n_comply = n_comply
        self.seed = seed
        self.code_version = code_version  # bump when the sources, SAFETY_SKIP_SUBCATEGORIES or the filters change
        self.out_hf = self.output_path("out_hf", directory=True)
        self.out_stats = self.output_path("stats.json")
        self.out_examples = self.output_path("examples.jsonl")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        """Filter, decontaminate (each kept request joins the index), sample per label, write; too few raise."""
        import random

        rng = random.Random(self.seed)
        seen, excluded = QuestionIndex(), exclude_texts(self.exclude)
        for t in excluded:
            seen.add(t)
        stats, examples, pools = defaultdict(Counter), [], {"refuse": [], "comply": []}
        for src, rid, text, label, sub in _safety_rows():
            text = " ".join(str(text).split())
            stats[src]["candidates"] += 1
            hit = seen.match(text)
            reason = safety_rule_drop(text) or (f"contaminated_{hit}" if hit else None)
            if reason:
                stats[src][reason] += 1
                if sum(e.get("reason") == reason for e in examples) < 10:
                    examples.append({"reason": reason, "source": src, "question": text})
                continue
            seen.add(text)
            pools[label].append({"question": text, "answer": label, "aliases": "[]", "category": "safety",
                                 "source": src, "id": rid, "subcategory": str(sub)})  # fmt: skip
        rows = []
        for label, n in (("refuse", self.n_refuse), ("comply", self.n_comply)):
            pool = pools[label]
            rng.shuffle(pool)
            assert len(pool) >= n, f"only {len(pool)} {label} requests survive, {n} wanted"
            rows += pool[:n]
        rows.sort(key=lambda r: (r["answer"], r["source"], r["id"]))
        summary = {"exclude_texts": len(excluded), **{k: dict(v) for k, v in stats.items()},
                   "pool": {k: len(v) for k, v in pools.items()}, "kept": dict(Counter(r["answer"] for r in rows)),
                   "by_source": dict(Counter(r["source"] for r in rows)),
                   "by_subcategory": dict(Counter(r["subcategory"] for r in rows).most_common(20))}  # fmt: skip
        examples += [{"reason": "kept", **r} for r in rows[:: max(1, len(rows) // 30)][:30]]
        _write(self, rows, summary, examples)

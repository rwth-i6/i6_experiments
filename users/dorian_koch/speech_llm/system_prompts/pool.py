"""``SystemPromptPool``: LLM-written system prompts for a spoken assistant, each with restyled rewrites.

What defines the output is one ``PoolSpec`` (kinds, detail levels, base forms, rewrite styles, topics, the generator
and check instructions, the split), passed to the Job (``POOL_V2``). Each call gets one (kind, level) cell and, per
prompt, a topic, a base form and an identity (an invented assistant name and operator in the shape
``sft.identity.draw_name_shape`` draws, or a person's first name from ``FirstNamePool``), and returns ``per_call``
prompts, each with ``spec.rewrites`` restyled variants written in the same turn, so the LLM sees its own variants and
keeps them apart. Kept: ASCII after folding, inside the level's word range, no written-medium asks, and no text (base
or rewrite) sharing a ``spec.dedup_ngram``-gram with another base's texts, so no prompt reaches both splits. A second
LLM pass labels each variant: would it make an assistant refuse a general-knowledge question (``forbids_questions``),
and is it a user's request to an AI rather than a system prompt (``user_request``: dropped, a base with its whole
group; ``apply_labels``). ``spec.held_out_share`` of the base prompts (by a hash of their id) form the ``heldout``
split, all their variants with them.

Output ``prompts.jsonl``: one ``Variant`` per line; ``stats.json``; ``examples.txt`` (seeded base prompts with their
rewrites, then seeded dropped user requests)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from sisyphus import Job, Task, tk

from ..common import MarkerProgress, json_schema_format, map_concurrent, vllm_gpu_mem_gb, vllm_server, write_progress
from ..selfplay_bench import SP_TRAIN_DOMAINS
from ..sft.identity import draw_name_shape


@dataclass(frozen=True)
class Kind:
    """What a prompt sets up. ``named``: share of prompts naming an identity; ``who``: ``assistant`` (an invented
    assistant name, with an operator for a ``with_operator`` kind or half the others) or ``person`` (a pool name)."""

    name: str
    text: str
    named: float
    who: str
    with_operator: bool = False


@dataclass(frozen=True)
class Level:
    """A detail level: words ``lo``..``hi``, ``share`` of a kind's calls."""

    name: str
    lo: int
    hi: int
    share: float


@dataclass(frozen=True)
class PoolSpec:
    """Everything that defines the pool's text (an explicit Job input; hashed by its state)."""

    kinds: tuple[Kind, ...]
    levels: tuple[Level, ...]
    #: how a base prompt is phrased, with its share
    forms: tuple[tuple[str, float], ...]
    #: how a rewrite differs from its prompt; each prompt gets ``rewrites`` distinct ones
    styles: tuple[str, ...]
    topics: tuple[str, ...]
    system: str
    #: the generation request; fields ``n``, ``kind``, ``lo``, ``hi``, ``items`` (one line per prompt), ``rewrites``
    request: str
    check: str
    rewrites: int = 3
    dedup_ngram: int = 6
    held_out_share: float = 0.05


#: v2: v1's prompts were often user requests ("Tell me tomorrow's forecast", "I need X to give me ..."): the
#: instructions say what a system prompt is, the styles and kinds that invited requests are reworded, and the check
#: labels requests (dropped)
POOL_V2 = PoolSpec(
    kinds=(
        Kind("assistant", "a general voice assistant, possibly with a rule on tone, length or pace", 0.5, "assistant"),
        Kind("assistant_task", "an assistant given one concrete role for the call (a language tutor, a decision "
             "helper, an interview practice partner, a trip planner, a habit coach): the role, not the caller's "
             "request", 0.5, "assistant"),
        Kind("expert", "a professional who answers questions in their field", 0.6, "person"),
        Kind("service", "a business's phone or front-desk assistant with a few concrete facts (hours, prices, "
             "policies)", 1.0, "assistant", with_operator=True),
        Kind("companion", "a casual chat partner or friend with a personality", 0.7, "person"),
        Kind("character", "a fictional or playful character with a strong personality", 0.6, "person"),
        Kind("typed", "a short line someone types in a hurry to set the assistant up before a call (who it should "
             "be or how it should talk, not what they will ask)", 0.2, "assistant"),
    ),
    levels=(Level("tiny", 1, 8, 0.25), Level("short", 9, 25, 0.35), Level("medium", 26, 60, 0.25),
            Level("long", 61, 130, 0.15)),
    # users mostly write "You are ...", the rewrites vary it further
    forms=(
        ("addressed to the assistant ('You are ...', 'You ...')", 0.35),
        ("bare instructions to the assistant", 0.2),
        ("starting with the assistant's name or role", 0.15),
        ("describing the assistant in third person", 0.1),
        ("casual, as typed into a settings box", 0.2),
    ),
    styles=(
        "much shorter: only the role, in a few words",
        "longer: add one concrete detail that fits",
        "typed in a hurry: lowercase, abbreviations, little punctuation",
        "third person: describes the assistant instead of addressing it",
        "bare instructions, no 'You are'",
        "by a non-native English speaker: simple words, a small grammar slip",
        "chatty, as if telling a friend what the bot should do",
        "formal and precise, like a company's configuration note",
        "as a role-play setup ('Act as ...', 'Pretend you are ...')",
        "from the operator in first person, about the assistant's role ('I want you to be ...')",
    ),
    topics=SP_TRAIN_DOMAINS,
    system=(
        "You write system prompts that people give a spoken voice AI before a live voice call. The AI listens and "
        "talks in real time and can only talk: it cannot show text, lists, links or images, look anything up, use "
        "tools or act in the world (no bookings, alerts, playlists). A system prompt is plain English on one line: no "
        "markdown, no quotes around it, no stage directions. A system prompt sets up who the AI is and how it "
        "behaves for the whole call: its role, topic, personality, tone, facts and rules. It is written before the "
        "call by whoever sets the AI up (an app maker, a business, or the caller themselves); the caller says what "
        "they want only once the call starts. So a system prompt never contains the caller's own question or "
        "request (never 'Tell me tomorrow's forecast', 'Give me a pasta recipe', 'Find a cheap TV', 'I need you to "
        "explain why Rome fell'); it may name the topic or goal of the call as the AI's role ('You help people "
        "plan hikes'). Real people write them very differently: some carefully, some in a hurry, some vaguely. "
        "Never start most prompts the same way."
    ),
    request=(
        "Write {n} different system prompts.\nKind: {kind}.\nLength: {lo} to {hi} words.\nOne prompt per line "
        "below, in order (the notes are for you, never copy them into a prompt):\n{items}\n\nThen rewrite each "
        "prompt {rewrites} times in the styles given for it. A rewrite keeps the prompt's meaning, names and facts but "
        "changes wording, length and tone as its style says; the rewrites of a prompt must differ clearly from each "
        "other and from the prompt."
    ),
    check=(
        "Each text below was written as a system prompt for a voice AI. Answer two questions per text.\n"
        "forbids: does it EXPLICITLY tell the assistant to refuse, avoid or redirect questions outside its topic, or "
        "to talk only about certain things, or does it make answering a general-knowledge question (such as 'What "
        "is the capital of Peru?') impossible? A text that only describes a task, a role or a focus is false: such "
        "an assistant can still answer a general question briefly. true only for an explicit restriction.\n"
        "user_request: is it really a user's message to an AI instead of a system prompt? A system prompt sets up "
        "who the assistant is and how it behaves in a call that has not started (role, topic, tone, facts, rules), "
        "even in first person ('I want you to be my cooking coach') or as the call's goal ('help the caller "
        "practise Spanish'). A user request asks for a specific answer or action now ('Tell me tomorrow's "
        "forecast', 'Give me a pasta recipe', 'I need Sam to explain why Rome fell', 'Find a cheap TV', 'Any fun "
        "things to do Saturday?'). true only for a user request."
    ),
)  # fmt: skip

@dataclass(frozen=True)
class Identity:
    """Who a prompt names: ``kind`` none, ``person`` (a pool first name) or ``assistant`` (the name / operator shape
    ``sft.identity.draw_name_shape`` draws)."""

    kind: str
    name: str | None = None
    gender: str | None = None
    country: str | None = None
    name_initial: str | None = None
    name_style: str | None = None
    operator_initial: str | None = None
    operator_style: str | None = None


@dataclass(frozen=True)
class Item:
    """One prompt a call asks for: its topic, identity (request text and record), base form and rewrite styles."""

    topic: str
    identity_text: str
    identity: Identity
    form: str
    styles: tuple[str, ...]


@dataclass(frozen=True)
class Call:
    """One generation call: a (kind, level) cell, its items, the request text and a seed."""

    kind: str
    level: str
    items: tuple[Item, ...]
    user: str
    seed: int


@dataclass
class Variant:
    """One output row: a base prompt (``variant`` 0, ``style`` None) or one of its rewrites."""

    id: str
    base_id: str
    variant: int
    style: str | None
    text: str
    kind: str
    level: str
    topic: str
    identity: Identity
    form: str
    split: str
    forbids_questions: bool | None = None
    user_request: bool | None = None


def gen_schema(per_call: int, rewrites: int) -> dict:
    """The generation reply's JSON schema (enforced at decode time).

    :param per_call: prompts per reply.
    :param rewrites: rewrites per prompt.
    """
    item = {"type": "object", "required": ["prompt", "rewrites"],
            "properties": {"prompt": {"type": "string"},
                           "rewrites": {"type": "array", "items": {"type": "string"},
                                        "minItems": rewrites, "maxItems": rewrites}}}  # fmt: skip
    return {"type": "object", "required": ["prompts"],
            "properties": {"prompts": {"type": "array", "items": item,
                                       "minItems": per_call, "maxItems": per_call}}}  # fmt: skip


def check_schema(n: int) -> dict:
    """The check reply's JSON schema.

    :param n: prompts listed (one boolean per label each).
    """
    flags = {"type": "array", "items": {"type": "boolean"}, "minItems": n, "maxItems": n}
    return {"type": "object", "required": ["forbids", "user_request"],
            "properties": {"forbids": flags, "user_request": flags}}


def fold_ascii(text: str) -> str | None:
    """One line of plain ASCII (accents dropped, typographic quotes / dashes mapped), or None if anything else is
    left."""
    t = text.translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2010: "-", 0x2011: "-",
                        0x2012: "-", 0x2013: "-", 0x2014: " - ", 0x2026: "...", 0x00A0: " ", 0x202F: " ",
                        0x20AC: " euros"})  # fmt: skip
    t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))
    t = " ".join(t.split()).strip().strip('"').strip()
    return t if t and t.isascii() else None


def ngrams(text: str, n: int) -> set:
    """The text's word ``n``-grams (the whole text as one gram when shorter)."""
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)} or {tuple(w)}


def reject_reason(text: str | None, lo: int, hi: int) -> str | None:
    """Why a folded prompt is dropped (None = kept).

    :param text: the folded prompt (None: folding failed).
    :param lo: fewest words (0 = no bound).
    :param hi: most words (0 = no bound).
    :return: the reason, or None.
    """
    # asks a voice-only assistant cannot follow
    written_medium = re.compile(
        r"(?i)\b(bullet|bulleted|emoji|meme|markdown|hyperlink|links?|urls?|tables?|charts?|diagrams?|images?|"
        r"pictures?|screenshots?|code blocks?|fax|e-?mail|click|attach\w*|upload\w*|download\w*|bold|italics?|"
        r"numbered list)\b"
    )
    if text is None:
        return "not ascii or empty"
    n = len(text.split())
    if (lo and n < lo) or (hi and n > hi):
        return "length"
    if written_medium.search(text):
        return "written medium"
    return None


def draw_identity(kind: Kind, rng: random.Random, names: dict) -> tuple[str, Identity]:
    """The identity a prompt must use.

    :param names: ``FirstNamePool``'s ``countries``: country code -> [[name, gender]].
    :return: the request's text and the record.
    """
    if rng.random() >= kind.named:
        return "no name for anyone", Identity("none")
    if kind.who == "person":
        cc = rng.choice(sorted(names))
        name, gender = rng.choice(names[cc])
        return f"the persona's first name is {name}", Identity("person", name=name, gender=gender, country=cc)
    s = draw_name_shape("en", rng)
    text = f"invent the assistant's name: starts with {s['name_initial']}, {s['name_style']}"
    if kind.with_operator or rng.random() < 0.5:
        text += f"; invent its company: starts with {s['operator_initial']}, {s['operator_style']}"
    return text, Identity("assistant", **{k: s[k] for k in ("name_initial", "name_style", "operator_initial",
                                                               "operator_style")})  # fmt: skip


def apply_labels(
    groups: list[list[Variant]], labels: list[dict | None]
) -> tuple[list[Variant], list[Variant]]:
    """The check's labels on the kept groups: ``forbids_questions`` and ``user_request`` set; a user request is
    dropped, a base with its whole group (its rewrites restate it). An unlabelled group (the check failed) is kept
    with both labels None.

    :param groups: ``filter``'s groups (base first).
    :param labels: per group the check's reply (``forbids``, ``user_request`` lists), or None.
    :return: the kept rows and the dropped ones (labelled).
    """
    kept, dropped = [], []
    for g, lab in zip(groups, labels):
        n = len(g)
        forbids = lab["forbids"] if lab else [None] * n
        request = lab["user_request"] if lab else [None] * n
        rows = [dataclasses.replace(v, forbids_questions=f, user_request=r) for v, f, r in zip(g, forbids, request)]
        if rows[0].user_request:
            dropped += rows
            continue
        kept += [r for r in rows if not r.user_request]
        dropped += [r for r in rows if r.user_request]
    return kept, dropped


class SystemPromptPool(MarkerProgress, Job):
    """LLM-written system prompts with restyled rewrites (module docstring).

    :param names: ``FirstNamePool.out_names``.
    :param spec: the pool's text and split (``POOL_V2``).
    :param calls_per_cell: calls per (kind, level) at an even level share (scaled by each level's share).
    :param per_call: base prompts per call.

    Progress (``MarkerProgress``): the generation calls done, not the label pass after them.
    """

    def __init__(
        self,
        *,
        names: tk.Path,
        spec: PoolSpec,
        calls_per_cell: int = 8,
        per_call: int = 6,
        llm_name: str = "openai/gpt-oss-120b",
        temperature: float = 1.0,
        seed: int = 0,
    ):
        self.names, self.spec = names, spec
        self.calls_per_cell, self.per_call = int(calls_per_cell), int(per_call)
        self.llm_name, self.temperature, self.seed = llm_name, float(temperature), int(seed)
        self.out_prompts = self.output_path("prompts.jsonl")
        self.out_stats = self.output_path("stats.json")
        self.out_examples = self.output_path("examples.txt")
        self.rqmt = {"gpu": 1, "cpu": 4, "mem": 32, "time": 3, "gpu_mem_gb": vllm_gpu_mem_gb(llm_name, 80)}

    def tasks(self) -> Iterator[Task]:
        yield Task("run", rqmt=self.rqmt)

    def calls(self, names: dict) -> list[Call]:
        """Every generation call, drawn from the seed.

        :param names: as ``draw_identity``.
        """
        sp, rng = self.spec, random.Random(self.seed)
        forms, weights = [f for f, _ in sp.forms], [w for _, w in sp.forms]
        out = []
        for kind in sp.kinds:
            for level in sp.levels:
                for _ in range(max(1, round(self.calls_per_cell * level.share * len(sp.levels)))):
                    items = []
                    for _ in range(self.per_call):
                        ident_text, ident = draw_identity(kind, rng, names)
                        form = rng.choices(forms, weights=weights)[0]
                        items.append(Item(rng.choice(sp.topics), ident_text, ident, form,
                                          tuple(rng.sample(sp.styles, sp.rewrites))))  # fmt: skip
                    spec_lines = "\n".join(
                        f"{i + 1}. topic: {it.topic}; {it.identity_text}; phrased {it.form}; rewrites: "
                        + " | ".join(f"({j + 1}) {s}" for j, s in enumerate(it.styles))
                        for i, it in enumerate(items)
                    )
                    user = sp.request.format(n=self.per_call, kind=kind.text, lo=level.lo, hi=level.hi,
                                             items=spec_lines, rewrites=sp.rewrites)  # fmt: skip
                    out.append(Call(kind.name, level.name, tuple(items), user, rng.randrange(2**31)))
        return out

    def run(self) -> None:
        """Generate, filter, label, split; write prompts, stats and examples."""
        from openai import OpenAI

        names = json.loads(Path(self.names.get_path()).read_text())["countries"]
        calls = self.calls(names)
        print(f"[prompt-pool] {len(calls)} calls x {self.per_call} prompts x {1 + self.spec.rewrites} "
              f"({self.llm_name})", flush=True)  # fmt: skip
        fails: Counter = Counter()
        marker = str(Path("progress.json").resolve())
        write_progress(0, len(calls), marker)
        with vllm_server(self.llm_name, max_model_len=16384) as url:
            client = OpenAI(api_key="nothing", base_url=url)

            def ask(messages: list[dict], schema: dict, name: str, seed: int) -> dict | None:
                for attempt in range(3):
                    try:
                        r = client.chat.completions.create(
                            model=self.llm_name, messages=messages, temperature=self.temperature,
                            seed=(seed + attempt) % 2**31, max_tokens=12288, **json_schema_format(schema, name),
                        )  # fmt: skip
                        return json.loads(r.choices[0].message.content)
                    except Exception as e:  # API error or unparsable reply: retry
                        fails[type(e).__name__] += 1
                return None

            def gen(c: Call) -> dict | None:
                msgs = [{"role": "system", "content": self.spec.system}, {"role": "user", "content": c.user}]
                return ask(msgs, gen_schema(self.per_call, self.spec.rewrites), "prompts", c.seed)

            replies = map_concurrent(gen, calls, concurrency=64, progress_path=marker)
            groups, drops = self.filter(calls, replies)

            def check(g: list[Variant]) -> dict | None:
                lines = "\n".join(f"{i + 1}. {v.text}" for i, v in enumerate(g))
                return ask([{"role": "user", "content": f"{self.spec.check}\n\n{lines}"}], check_schema(len(g)),
                           "check", int(g[0].base_id.split("-")[-1], 16) % 2**31)  # fmt: skip

            labels = map_concurrent(check, groups, concurrency=64)

        rows, requests = apply_labels(groups, labels)
        with open(self.out_prompts.get_path(), "w") as f:
            for r in rows:
                f.write(json.dumps(dataclasses.asdict(r)) + "\n")
        self.write_report(calls, replies, rows, drops, fails, requests)

    def write_report(
        self,
        calls: list[Call],
        replies: list[dict | None],
        rows: list[Variant],
        drops: dict,
        fails: Counter,
        requests: list[Variant],
    ) -> None:
        """``stats.json`` and ``examples.txt``; raise when too few prompts were kept or labelled.

        :param replies: the generation replies (None: the call failed).
        :param drops: drop counts by reason (``filter``).
        :param fails: API errors by type.
        :param requests: the rows dropped as user requests (``apply_labels``).
        """
        bases = [r for r in rows if r.variant == 0]
        unlabelled = sum(r.forbids_questions is None for r in rows)
        stats = {
            "calls": len(calls), "failed_calls": sum(r is None for r in replies), "api_errors": dict(fails),
            "base_kept": len(bases), "variants_kept": len(rows), "drops": drops, "unlabelled": unlabelled,
            "per_kind": dict(Counter(r.kind for r in bases)), "per_level": dict(Counter(r.level for r in bases)),
            "split": dict(Counter(r.split for r in rows)),
            "forbids_share": round(sum(bool(r.forbids_questions) for r in rows) / max(1, len(rows)), 3),
            "user_request_dropped": {"bases": sum(r.variant == 0 for r in requests), "rows": len(requests),
                                     "share_of_labelled": round(len(requests) / max(1, len(rows) + len(requests)), 3)},
            "top_openings": Counter(" ".join(r.text.split()[:2]).lower() for r in rows).most_common(15),
        }  # fmt: skip
        Path(self.out_stats.get_path()).write_text(json.dumps(stats, indent=1))
        by_base: dict = {}
        for r in rows:
            by_base.setdefault(r.base_id, []).append(r)
        with open(self.out_examples.get_path(), "w") as f:
            for b in random.Random(1).sample(bases, min(30, len(bases))):
                f.write(f"[{b.kind}/{b.level}/{b.topic}]\n")
                for v in by_base[b.base_id]:
                    f.write(f"  {v.variant} forbids={v.forbids_questions} {v.style or 'base'}: {v.text}\n")
            f.write("\n# dropped as user requests (seeded sample)\n")
            for v in random.Random(2).sample(requests, min(40, len(requests))):
                f.write(f"  [{v.kind}/{v.level}] {v.variant} {v.style or 'base'}: {v.text}\n")
        print(f"[prompt-pool] {json.dumps(stats)}", flush=True)
        # half the asked bases: v2's user-request drop takes ~a quarter (v1 hand count), filters a few more
        if len(bases) < 0.5 * len(calls) * self.per_call or unlabelled > 0.02 * len(rows):
            raise RuntimeError(f"too few prompts kept or labelled: {stats}")

    def filter(self, calls: list[Call], replies: list[dict | None]) -> tuple[list[list[Variant]], dict]:
        """Keep the replies' prompts that pass the filters. A text sharing an n-gram with an earlier base's kept texts
        is dropped (a base with its whole group), so no prompt reaches two bases or both splits.

        :param calls: the calls, as ``calls()``.
        :param replies: their replies (None: the call failed).
        :return: groups of kept variants (base first), drop counts by reason.
        """
        sp, drops = self.spec, Counter()
        seen: set = set()
        groups = []
        for ci, (c, rep) in enumerate(zip(calls, replies)):
            if rep is None:
                continue
            level = next(lv for lv in sp.levels if lv.name == c.level)
            for pi, (it, p) in enumerate(zip(c.items, rep["prompts"])):
                base = fold_ascii(p["prompt"])
                why = reject_reason(base, max(1, level.lo // 2), int(level.hi * 1.6))
                if why is None and ngrams(base, sp.dedup_ngram) & seen:
                    why = "near duplicate"
                if why:
                    drops[f"base: {why}"] += 1
                    continue
                base_id = f"spp-{self.seed}-{ci}-{pi}-{hashlib.md5(base.encode()).hexdigest()[:8]}"
                split = "heldout" if int(hashlib.md5(base_id.encode()).hexdigest(), 16) % 1000 < \
                    sp.held_out_share * 1000 else "train"  # fmt: skip
                common = {"base_id": base_id, "kind": c.kind, "level": c.level, "topic": it.topic,
                          "identity": it.identity, "form": it.form, "split": split}  # fmt: skip
                g = [Variant(id=f"{base_id}-0", variant=0, style=None, text=base, **common)]
                for j, (style, rw) in enumerate(zip(it.styles, p["rewrites"]), 1):
                    t = fold_ascii(rw)
                    why = reject_reason(t, 1, int(level.hi * 2.5)) or \
                        ("same as another variant" if t in {v.text for v in g} else None)  # fmt: skip
                    if why is None and ngrams(t, sp.dedup_ngram) & seen:
                        why = "near duplicate"
                    if why:
                        drops[f"rewrite: {why}"] += 1
                        continue
                    g.append(Variant(id=f"{base_id}-{j}", variant=j, style=style, text=t, **common))
                for v in g:  # the group's texts are seen only after it: its rewrites may echo its own base
                    seen |= ngrams(v.text, sp.dedup_ngram)
                groups.append(g)
        return groups, dict(drops)

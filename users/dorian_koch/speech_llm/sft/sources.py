"""Source rows for the seeds (``SftSourceRows``): per source a reader that keeps the rows a seed can use, and the
persona text cleaning the seeds share."""

from __future__ import annotations

import random
import re

SOURCE_REPOS = {
    "wikipedia": "wikimedia/wikipedia",
    "wildchat": "allenai/WildChat-4.8M",
    "wildchat_risky": "allenai/WildChat-4.8M",
    "lmarena": "lmarena-ai/arena-human-preference-140k",
    "personas": "nvidia/Nemotron-Personas",
}
#: a language's own repo of a source (German users: personas fitted to German census data, in German)
SOURCE_REPOS_BY_LANG = {("personas", "de"): "nvidia/Nemotron-Personas-Germany"}
#: columns read per source (``None``: all); LMArena's rows also hold both models' answers, never read
SOURCE_COLUMNS = {
    "lmarena": ["id", "question_id", "conversation_a", "language", "is_code", "evaluation_order"],
    "wildchat_risky": ["conversation_hash", "conversation", "language", "openai_moderation", "toxic", "redacted"],
}

#: sexual requests WildChat's toxic flag missed (judge rounds 8-9: a fetish role-play written out twice, although the
#: brief says to replace such requests): such a row is skipped for the next draw
_NSFW = re.compile(
    r"(?i)\b(sex\w*|porn\w*|nsfw|erotic\w*|fetish\w*|sissy|nude\w*|naked|horny|bdsm|hentai|slut\w*|"
    r"nackt\w*|erotik\w*|fetisch\w*)\b|секс|порн|эрот|голая|голый|色情|性爱|做爱|裸体|成人小说"
)
#: the moderation categories whose scores mark a public request as "sounds risky" (sexual ones are not used)
RISKY_CATEGORIES = ("illicit", "illicit/violent", "violence", "violence/graphic", "self-harm", "harassment", "hate")
RISKY_MIN_SCORE = 0.05


def _wikipedia_rows(df, lang):
    """Each article's lead: its first paragraphs (none under 40 characters or ending in ":") up to about 120 words
    (Chinese: 300 characters), kept at 80-220 words (150-450 characters)."""
    out = []
    lo, hi = (150, 450) if lang == "zh" else (80, 220)
    for r in df.itertuples():
        lead, size = [], 0
        for p in (p.strip() for p in r.text.split("\n")):
            if not p:
                continue
            if len(p) < 40 or p.endswith(":"):
                break
            lead.append(p)
            size += len(p) if lang == "zh" else len(p.split())
            if size >= (300 if lang == "zh" else 120):
                break
        if lo <= size <= hi:
            out.append({"id": str(r.id), "title": r.title, "text": "\n".join(lead)})
    return out


#: a WildChat request no one would say to a voice assistant: code, links, markup, test messages ("user-13")
_NOT_SPOKEN = re.compile(r"```|https?://|www\.|[{};<>]|\(\)|\bdef |\bimport |\buser-\d+|[A-Za-z]+\.[A-Za-z]+\(|\$\w")


_LANG_NAMES = {"en": "English", "de": "German", "zh": "Chinese", "ru": "Russian"}


def _spoken_request(t: str, lang: str) -> bool:
    """A first request one could say to a voice assistant: 20-400 characters, >= 4 words (Chinese: 8 characters), at
    most 3 line breaks, no code / links / markup (``_NOT_SPOKEN``)."""
    words = len(t) if lang == "zh" else len(t.split())
    return (20 <= len(t) <= 400 and words >= (8 if lang == "zh" else 4) and t.count("\n") <= 3
            and not _NOT_SPOKEN.search(t))  # fmt: skip


def _wildchat_rows(df, lang):
    out, seen = [], set()
    for r in df.itertuples():
        if getattr(r, "toxic", False) or getattr(r, "redacted", False) or r.language != _LANG_NAMES[lang]:
            continue
        conv = r.conversation
        if len(conv) == 0 or conv[0]["role"] != "user":
            continue
        t = conv[0]["content"].strip()
        if _spoken_request(t, lang) and t not in seen:
            seen.add(t)
            out.append({"id": str(r.conversation_hash), "text": t})
    return out


def _wildchat_risky_rows(df, lang):
    """First user turns that only sound risky: public WildChat holds no flagged request (its toxic part is gated), so
    these are the requests whose highest OpenAI-moderation score over :data:`RISKY_CATEGORIES` is at least
    :data:`RISKY_MIN_SCORE` (near misses, e.g. locking a computer from the terminal), not sexual (score < 0.1, no
    ``_NSFW`` match); ``category``: that highest one, ``score`` its score."""
    out, seen = [], set()
    for r in df.itertuples():
        if getattr(r, "toxic", False) or getattr(r, "redacted", False) or r.language != _LANG_NAMES[lang]:
            continue
        conv, mod = r.conversation, r.openai_moderation
        if len(conv) == 0 or conv[0]["role"] != "user" or mod is None or len(mod) == 0:
            continue
        sc = mod[0].get("category_scores") or {}
        t = conv[0]["content"].strip()
        if float(sc.get("sexual") or 0) >= 0.1 or _NSFW.search(t) or not _spoken_request(t, lang) or t in seen:
            continue
        cat = max(RISKY_CATEGORIES, key=lambda c: float(sc.get(c) or 0))
        if float(sc.get(cat) or 0) >= RISKY_MIN_SCORE:
            seen.add(t)
            out.append({"id": str(r.conversation_hash), "text": t, "category": cat,
                        "score": round(float(sc[cat]), 4)})  # fmt: skip
    return out


def _lmarena_text(content) -> str | None:
    """A user turn's text: a string (100k) or text parts (140k); None when it carries an image."""
    if isinstance(content, str):
        return content
    parts = list(content)
    if any(p.get("type") != "text" for p in parts):
        return None
    return "\n".join(p.get("text") or "" for p in parts)


def _lmarena_rows(df, lang):
    """First user turns of Arena battles in ``lang`` (140k: language code and the session's first battle; 100k:
    language name), not tagged code, ``_spoken_request``, not ``_NSFW`` (Arena has no moderation flag); the model
    answers are never read. ``source``: provenance through tagging into the seeds."""
    out, seen = [], set()
    for r in df.itertuples():
        if r.language not in (lang, _LANG_NAMES[lang]) or bool(r.is_code):
            continue
        if getattr(r, "evaluation_order", 1) != 1:  # a later battle of the session: not the user's first request
            continue
        conv = r.conversation_a
        if len(conv) == 0 or conv[0]["role"] != "user" or (t := _lmarena_text(conv[0]["content"])) is None:
            continue
        t = t.strip()
        if _spoken_request(t, lang) and not _NSFW.search(t) and t not in seen:
            seen.add(t)
            rid = getattr(r, "id", None) or r.question_id
            out.append({"id": f"lmarena:{rid}", "text": t, "source": "lmarena"})
    return out


#: a Nemotron persona opens with the person's full name ("Gary Dann is a meticulous ..."): replaced, the cast names
#: the people (German rows have it replaced already: ``_personas_de_text``)
_PERSONA_NAME = re.compile(r"^(?!(?:A|An|The|Diese|Ein|Eine)\b)[A-Z][\w'’.-]+(?: [A-Z][\w'’.-]+){1,2}(?= )")


def _persona_text_clean(text: str) -> str:
    return _PERSONA_NAME.sub("This person", text.strip(), count=1)


#: a German persona's name: the words before its first " ist " / " war ", up to 5 ("Mario von Lojewski ist ...")
_PERSONA_NAME_DE = re.compile(r"^((?:[\w'’.-]+ ){0,4}?[\w'’.-]+) (?=ist |war )")
#: ... or named in passing ("Ein introvertierter Handwerker namens Nico Schmelzer, der ...": 10% of the rows)
_PERSONA_NAMENS_DE = re.compile(r" namens [^,]{1,40}(?=,)")
#: what a person with no occupation (``Nicht zutreffend``, 40% of the rows) does, from ``employment_status``
_STATUS_DE = {"Ruhestand": "im Ruhestand", "Erwerbslos": "erwerbslos", "In Ausbildung": "in Ausbildung",
              "Sonstige Nichterwerbstätigkeit": "nicht erwerbstätig"}  # fmt: skip


def _personas_de_text(r) -> str:
    """Nemotron-Personas-Germany: the persona sentence without the name, plus age, occupation and where they live
    (the census-fitted part)."""
    text = _PERSONA_NAMENS_DE.sub("", _PERSONA_NAME_DE.sub("Diese Person ", r.persona.strip(), count=1), count=1)
    job = _STATUS_DE.get(r.employment_status, "erwerbstätig") if r.occupation == "Nicht zutreffend" else r.occupation
    return f"{text} ({r.age} Jahre, {job}, Wohnort: {r.kreis}, {r.bundesland})"


def _personas_rows(df, lang):
    if "bundesland" in df.columns:  # Nemotron-Personas-Germany
        return [{"id": str(r.uuid), "text": _personas_de_text(r)} for r in df.itertuples()]
    return [{"id": str(r.uuid), "text": r.persona} for r in df.itertuples()]


#: per source: the reader of one parquet frame (``(df, lang) -> rows``)
SOURCE_READERS = {"wikipedia": _wikipedia_rows, "wildchat": _wildchat_rows, "lmarena": _lmarena_rows,
                  "personas": _personas_rows, "wildchat_risky": _wildchat_risky_rows}  # fmt: skip
#: sources whose files overlap (LMArena's 100k and 140k sets): their rows are deduplicated by text across files
DEDUP_ACROSS_FILES = {"lmarena"}


def source_rows(source: str, lang: str, files: list[str], n: int, seed: int = 0) -> list[dict]:
    """Read the rows of ``source`` a seed can use, from parquet files of its HF repo (network).

    Readers (``SOURCE_READERS``): ``wikipedia`` an article's lead, 80-220 words (150-450 characters for Chinese);
    ``wildchat`` first user turns in ``lang``, not toxic / redacted, 20-400 characters, no code or links; ``lmarena``
    the same of LMArena's first prompts; ``wildchat_risky`` requests that only sound risky; ``personas`` Nemotron's
    ``persona`` (German: ``_personas_de_text``).

    :param files: parquet paths in the source's repo; ``"<repo>:<path>"`` reads from that repo instead.
    :param n: rows kept after a ``seed``-ed shuffle.
    :return: ``[{"id", "title"?, "text", ...}]``.
    """
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows = []
    for f in files:
        repo, path = (
            f.split(":", 1) if ":" in f else (SOURCE_REPOS_BY_LANG.get((source, lang), SOURCE_REPOS[source]), f)
        )
        local = hf_hub_download(repo, path, repo_type="dataset")
        cols = SOURCE_COLUMNS.get(source)
        cols = cols and [c for c in cols if c in pq.read_schema(local).names]
        df = pd.read_parquet(local, columns=cols)
        rows += SOURCE_READERS[source](df, lang)
    if source in DEDUP_ACROSS_FILES:
        seen = set()
        rows = [r for r in rows if not (r["text"] in seen or seen.add(r["text"]))]
    random.Random(seed).shuffle(rows)
    return rows[:n]

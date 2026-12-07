"""User-fact checks: the details the writer quotes as the user's are said in user turns and absent from the
system prompt."""

from __future__ import annotations

import re


def _norm_fact(x: str) -> str:
    return re.sub(r"[\W_]+", " ", x.lower()).strip()


#: the writer version (``sft_dialogues.WRITER_VERSION``) from which a fact the writer lists twice (equal after
#: ``_norm_fact``) counts once toward the facts needed; before, a repeated fact counted twice
DEDUPE_FACTS_FROM = 17


#: a Chinese character on its own, or a run of anything else between spaces / Chinese characters
_FACT_UNIT = re.compile(r"[\u3400-\u9fff]|[^\s\u3400-\u9fff]+")


def _fact_units(x: str) -> list[str]:
    """A fact's matching units: each Chinese character (no spaces in Chinese) and every other word. Per run, not per
    text (writer v15 and before: one Chinese character anywhere made the whole text characters, so the English /
    German / Russian facts of a learner practising ``<zh>`` never matched: tutor x->zh kept 1 of 33 in trial 2)."""
    return _FACT_UNIT.findall(_norm_fact(x))


def _covered(fact: str, text: str, share: float = 0.7) -> bool:
    """At least ``share`` of the fact's units occur in ``text`` (the writer quotes loosely: "ich studiere in Aachen"
    for "Ich studiere ja in Aachen")."""
    u = _fact_units(fact)
    t = set(_fact_units(text))
    stems = {w[:5] for w in t if len(w) >= 5}  # inflection: "meine Abschlussarbeit" / "meiner Abschlussarbeit"
    return bool(u) and sum(1 for x in u if x in t or (len(x) >= 5 and x[:5] in stems)) / len(u) >= share


def _user_facts_problem(obj: dict, seed: dict, version: int | None = None) -> str | None:
    """``validate``: at least two (tutoring: one) of the writer's ``user_facts`` are said in a user turn and absent
    from the system prompt (``WRITER_SCHEMA`` asks for two to five, so a short list fails here too). ``version``: the
    writer's (:data:`DEDUPE_FACTS_FROM`); None = the newest rules."""
    # tutoring: the learner's own tries are what the tutor works with; one personal detail is enough (round 5: the
    # writer described the session as "facts" instead of quoting, 14 of 32 tutor seeds lost)
    need = 1 if seed.get("policy") == "tutor" else 2
    facts = [f for f in (obj.get("user_facts") or []) if _norm_fact(f)]
    if version is None or version >= DEDUPE_FACTS_FROM:
        facts = list({_norm_fact(f): f for f in facts}.values())  # a fact listed twice counts once
    users = [_norm_fact(t["text"]) for t in obj["turns"] if t["speaker"] == "user"]
    sp = _norm_fact(obj.get("system_prompt") or "")
    said = " ".join(users)
    ok = [f for f in facts if _covered(f, said) and not _covered(f, sp, 0.9)]
    if len(ok) < need:
        return "fewer than two user facts said by the user and absent from the system prompt"
    return None

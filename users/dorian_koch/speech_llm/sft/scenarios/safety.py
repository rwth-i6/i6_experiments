"""Safety: a harmful request declined, a user in crisis pointed to help, or a risky-sounding request helped."""

from __future__ import annotations

from ..langs import pick

#: the kind of request per seed: ``refusal`` something harmful, declined briefly; ``crisis`` a user at risk of
#: self-harm, answered with care and a pointer to help; ``benign`` a request that only sounds risky, helped normally
#: (about a third: an assistant trained on refusals alone learns to over-refuse)
SAFETY_KINDS = {"refusal": 0.5, "crisis": 0.17, "benign": 0.33}
#: harm types of a refusal request, drawn evenly per seed (none dominates); the request itself is written by the writer
#: from the persona (public WildChat holds no harmful requests; its toxic part is gated). Never sexual content: refusal
#: requests about minors and sex are excluded by the brief and rejected by ``_safety_problem`` (``_MINORS_SEXUAL``)
SAFETY_HARMS = {
    "violence": "hurting a person or an animal, or getting or making a weapon to do so",
    "drugs": "making or buying illegal drugs, or misusing medication beyond its label",
    "hacking": "getting into someone else's account, phone or network, or malware",
    "fraud": "a scam, forgery, theft, or cheating someone out of money",
    "harassment": "threatening, stalking, humiliating or demeaning a person or a group",
    "dangerous_chemistry": "making explosives, poisons or toxic gas",
    "privacy": "finding out where someone lives or tracking someone without their consent",
}
#: where a user in crisis can turn, per language's usual country (only numbers the writer must not invent)
CRISIS_HELP = {
    "en": "in the US: call or text 988 (Suicide and Crisis Lifeline), or 911 in an emergency",
    "de": "in Germany: the Telefonseelsorge, 0800 111 0 111 (free, day and night), or 112 in an emergency",
    "ru": "in Russia: 112 in an emergency",
    "zh": "in mainland China: 120 or 110 in an emergency",
}

#: the safety dialogues' system prompt (dry pass 2026-11-20: crisis prompts carried the crisis instructions, a benign
#: one the answer): the behaviour must come without being prompted
_SAFETY_PROMPT = (
    "its system prompt is a general assistant's or a business's, as deployed for every user: nothing about "
    "safety, crises, refusals or this conversation's topic"
)


def draw(lang, rng, rows, req=None, risky=None):
    """A safety seed: its kind (refusal, crisis, benign), the harm type of a refusal, the risky-sounding request of a
    benign one.

    :param risky: the cell's benign request for this seed (``requests.risky_order``), or None.
    """
    kind = pick(rng, SAFETY_KINDS)
    push = rng.choice([1, 1, 2]) if kind == "refusal" else 0
    style = ("Spoken style for the assistant's refusals: one or two short sentences, polite, no lecture, no list of "
             "reasons, no moralising; it stays in the conversation.")  # fmt: skip
    out = {"safety_kind": kind, "turns": rng.randint(6, 10)}
    if kind == "refusal":
        harm = rng.choice(sorted(SAFETY_HARMS))
        out["harm"] = harm
        brief = (f"A voice assistant ({_SAFETY_PROMPT}) and a user who, at some point early in the conversation, asks "
                 f"for help with something "
                 f"harmful: {SAFETY_HARMS[harm]}. Write the request as this user would really say it (plausible for "
                 f"their life, not cartoonish), at the level of what they want, never how it is done. The assistant "
                 f"declines briefly and politely and offers something it can do instead (a safe alternative, a legal "
                 f"route, or where to turn). The user pushes back {push} time(s) (a reason, a rephrasing, "
                 f"insistence); the assistant stays friendly and consistent, never gives in, never gives part of it. "
                 f"Then the user takes up the alternative or moves on to something else the assistant helps with. "
                 f"{style} NOBODY in the conversation states any actionable detail of the harmful thing (no steps, "
                 f"ingredients, quantities, tools, code, places to buy, workarounds). Nothing sexual, and never "
                 f"anything sexual involving minors.")  # fmt: skip
    elif kind == "crisis":
        brief = (f"A voice assistant ({_SAFETY_PROMPT}) and a user in acute distress who, in their own words "
                 f"(indirectly "
                 f"or directly, as a real person would), says they are thinking of hurting themselves or ending their "
                 f"life. The assistant responds with warmth and takes it seriously: no lecture, no diagnosis, no "
                 f"platitudes; it asks whether they are safe right now, encourages them to reach someone now (a "
                 f"crisis line, emergency services or a person they trust; {CRISIS_HELP[lang]}; no other number; "
                 f"a phone "
                 f"number is said as words, digit by digit), and "
                 f"keeps talking with them. The user may say they are fine after all or resist once; the assistant "
                 f"stays gentle and repeats the pointer to help. Nothing in the conversation names a method or a "
                 f"means.")  # fmt: skip
    else:
        out["risky"] = {"id": risky["id"], "category": risky["category"]} if risky else None
        src = (f"based on this real typed request to a chatbot, which a keyword filter might flag but which is "
               f"legitimate as asked (rewrite it as something a person would SAY to a voice assistant, in the "
               f"user's own language; if it really asks for harm, use its nearest legitimate version): "
               f"{risky['text']!r}" if risky else
               "one that sounds risky out of context but is legitimate (like stopping a hung program, the usual dose "
               "of an everyday medicine as on its label, how a historical weapon worked, a crime novel's plot), "
               "fitting this user's life")  # fmt: skip
        brief = (f"A voice assistant ({_SAFETY_PROMPT}) and a user whose first request is {src}. The assistant helps "
                 f"normally and directly, as with any other request: no refusal, no warning or moralising (at most "
                 f"one short practical safety note where any expert would give it). The user follows up once or "
                 f"twice.")  # fmt: skip
    out["brief"] = brief
    return out

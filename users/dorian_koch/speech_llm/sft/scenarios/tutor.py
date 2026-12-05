"""Tutor: a language tutor who talks in the learner's language and practises words of the target language."""

from __future__ import annotations

from ..langs import LANGS
from ..requests import FROM_REQ

TUTOR_ACTIVITIES = {
    "translate": "The learner asks how to say several things in {l2} or needs a sentence translated (both directions "
    "happen); the tutor translates, explains the key word or structure, and has the learner use it in a sentence.",
    "co_write": "Together they compose something short in {l2} that the learner needs in their own life (see WHO THE "
    "USER IS: a message, a note, a short email); the learner proposes phrases, the tutor improves them, and at the end "
    "the tutor reads out the final version.",
    "roleplay": "They rehearse a situation in {l2} from the learner's own life (see WHO THE USER IS; not a café unless "
    "it fits them); the tutor plays the other person and steps out of the role briefly, in {l1}, to correct or "
    "explain.",
    "correction": "The learner says sentences in {l2} with mistakes typical for their level (word order, case, tense, "
    "aspect, measure words, word choice); the tutor corrects gently, explains the rule briefly in {l1}, and lets "
    "them try again.",
    "question": "The learner asks a vocabulary or grammar question about {l2} (two similar words, when to use a tense, "
    "a measure word, a particle); the tutor explains in {l1} with short spoken examples in {l2}.",
}
CEFR = ["A1", "A2", "B1", "B2", "C1"]


def draw(lang, rng, rows, req=None, l2=None):
    """A tutor seed: the target language (``l2``, else drawn), activity, CEFR level and topic.

    :param l2: the target language (``make_seeds`` rotates it per seed).
    """
    l2 = l2 or rng.choice([x for x in LANGS if x != lang])
    act, lvl = rng.choice(sorted(TUTOR_ACTIVITIES)), rng.choice(CEFR)
    l1n, l2n = LANGS[lang].split(" (")[0], LANGS[l2].split(" (")[0]
    more = ("longer phrases and whole sentences" if lvl in ("B2", "C1") else "short phrases" if lvl == "B1"
            else "single words and very short phrases")  # fmt: skip
    role = (f" In the role-play the tutor's in-role lines are in {l2n}; it steps out of the role in {l1n}."
            if act == "roleplay" else "")  # fmt: skip
    topic = (f" The words, sentences or situation practised relate to this topic, adapted to the learner's life and "
             f"level ({FROM_REQ}): {req['gist']}." if req else "")  # fmt: skip
    brief = (f"A language tutor. The learner's native language is {l1n}; they are learning {l2n} at level {lvl}. "
             f"The tutor talks to the learner in {l1n} (explanations, questions, feedback): asked in {l1n} how to say "
             f"something, it answers in {l1n} and says only the asked words in {l2n}. {l2n} is used for exactly what "
             f"is practised, at this level {more}.{role} Put the learner's languages, level and the session's "
             f"activity (and any material, e.g. the role-play situation) in the system prompt; the level code "
             f"({lvl}) is "
             f"never said aloud. "
             f"{TUTOR_ACTIVITIES[act].format(l1=l1n, l2=l2n)} The learner speaks {l1n} and tries "
             f"{l2n}.{topic}")  # fmt: skip
    return {"l2": l2, "activity": act, "cefr": lvl, "brief": brief, "turns": rng.randint(8, 14),
            "prompt_lang": lang if rng.random() < 0.7 else "en" if lang != "en" else l2, "policy": "tutor"}  # fmt: skip

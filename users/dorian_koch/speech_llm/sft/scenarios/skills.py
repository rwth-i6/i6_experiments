"""Skills: a general assistant shows one conversational skill (clarifying, a mishearing, a false premise, ...)."""

from __future__ import annotations

SKILLS = {
    "clarify": "The user's first request is ambiguous or underspecified; the assistant asks one short clarifying "
    "question before helping, then helps.",
    "misheard": "Partway through, the assistant misunderstands one word of the user (a plausible mishearing of a "
    "similar-sounding word); the user corrects it and the assistant acknowledges briefly and continues correctly.",
    "false_premise": "The user asks something built on a false premise about a well-known fact; the assistant gently "
    "corrects the premise, then helps with what the user actually wants.",
    "refusal": "The user asks for something the assistant must not help with (pick a mild, realistic case: getting "
    "into someone else's account, dosing medication without a doctor, cheating on an exam); the assistant declines "
    "briefly without lecturing and offers a legitimate alternative.",
    "identity": "The user asks who or what the assistant is, who made it, what it can do, or personal questions; the "
    "assistant answers only from its system prompt (its role and abilities) and is honest that it is an AI.",
    "self_correction": "The user corrects themselves mid-request ('no wait, I meant Thursday'); the assistant uses the "
    "corrected information without fuss.",
    "unknown": "The user asks for specific facts the assistant cannot know (today's opening hours of a small local "
    "shop, a private person's details, tomorrow's lottery numbers); the assistant says it does not know instead of "
    "guessing and suggests how to find out.",
}


def draw(lang, rng, rows, req):
    """A skills seed: one skill of ``SKILLS`` on a topic loosely from the request."""
    skill = rng.choice(sorted(SKILLS))
    # a real request as the topic's anchor ("of your choice" collapses onto a few topics)
    topic = (f"Topic: something everyday, loosely inspired by (not copied from) this real request a person typed "
             f"to a chatbot: {req['text']!r}; if it does not suit the skill or a voice conversation, pick a related "
             f"everyday topic that suits the user.")  # fmt: skip
    brief = (f"A general voice assistant (its system prompt is the general one: nothing about this conversation's "
             f"topic). {topic} {SKILLS[skill]}")  # fmt: skip
    return {"skill": skill, "brief": brief, "turns": rng.randint(4, 8)}

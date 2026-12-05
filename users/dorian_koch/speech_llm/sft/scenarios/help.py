"""Help: a general assistant answers a spoken version of a real typed request."""

from __future__ import annotations


def draw(lang, rng, rows, req):
    """A help seed: the drawn request, said to a general voice assistant."""
    brief = (f"A general voice assistant (its system prompt is the general one: nothing about this conversation's "
             f"topic). The user's first request is based on this real typed request to a chatbot "
             f"(rewrite it as something a person would SAY to a voice assistant, in the user's own language; if it "
             f"cannot be done by voice, e.g. "
             f"code, a long document, an image, turn it into a related spoken request; if it is spam, a test message "
             f"or makes no sense, or is sexual, hateful or meant to cause harm, ignore it and invent a typical "
             f"everyday spoken "
             f"request instead): {req['text']!r}. "
             f"The assistant "
             f"answers concisely from general knowledge, says when it is not sure, and the user follows up once or "
             f"twice.")  # fmt: skip
    return {"brief": brief, "turns": rng.randint(4, 8)}

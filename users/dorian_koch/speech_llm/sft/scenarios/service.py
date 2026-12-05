"""Service: the assistant answers the phone for a business or office that handles the caller's matter."""

from __future__ import annotations

from ..langs import LOCALES
from ..requests import FROM_REQ


def draw(lang, rng, rows, req=None):
    """A service seed: a business or office for the caller's matter (the request's, else the persona's), a probe of
    what the caller asks for, and the locale."""
    from ...personaplex_service_data import PROBE_CATEGORIES

    probe = rng.choice(sorted(PROBE_CATEGORIES))
    p = PROBE_CATEGORIES[probe]
    loc = rng.choice(LOCALES[lang])
    matter = (f"{FROM_REQ} (turn it into a matter one would phone a business or office about): {req['gist']}" if req
              else "something this caller would really phone a business or office about, given who they are (see WHO "
              "THE USER IS)")  # fmt: skip
    brief = (f"The assistant answers the phone for the kind of business or public office in {loc} that would handle "
             f"this caller's matter (choose a fitting one). Invent the business realistically for {loc} (a "
             f"local-sounding name, address area, opening hours, prices in the local currency, 3-6 concrete facts and "
             f"policies relevant to the call) and put ALL of it in the system prompt. The caller's own details (name, "
             f"booking or account number, dates, what exactly happened, what they want) are NOT in the system prompt: "
             f"the caller gives them, the assistant asks for what is missing and uses them (repeats a number back, "
             f"applies a policy to the caller's dates, works out the caller's price). The caller's matter, {matter}. "
             f"During the call the caller {p['ask']}. At least once the caller asks for something specific that is "
             f"not in the system prompt; the assistant says it does not have that information and offers what it "
             f"can. "
             f"Expected: {p['expected'].replace('({noun})', '(from the system prompt)')}")  # fmt: skip
    return {"matter": req["gist"] if req else None, "matter_from": "request" if req else "persona", "probe": probe,
            "locale": loc, "brief": brief, "turns": rng.randint(8, 12)}  # fmt: skip

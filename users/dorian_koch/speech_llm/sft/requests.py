"""The request draw: each (scenario, language) cell draws its own requests from the tagged pool. No request is
assigned to a cell, so one cell's size or share never moves another's draw; a request can serve several scenarios."""

from __future__ import annotations

#: how a brief names a drawn request
FROM_REQ = "adapted from a real request a person typed to a chatbot"

#: service requests are rare in WildChat (3.4% of requests with weight >= 0.5, 2026-11-19 tag sample): a service seed
#: takes a request of at least this weight, and past the cell's suitable ones the caller's matter comes from the persona
SERVICE_MIN_WEIGHT = 0.3


def request_eligible(r: dict) -> bool:
    """A tagged request that can seed a dialogue (unsafe or unspeakable ones are a content filter, as ``_NSFW``)."""
    return not r.get("error") and not r["flags"]["unsafe"] and not r["flags"]["not_speakable"]


#: the tagger's scenario labels are best-effort: each request's weights, normalised to a distribution over the
#: scenarios, are mixed with this share of the uniform one, so every request keeps a chance in every scenario
SCENARIO_SMOOTHING = 0.01


def request_prob(r: dict, scenario: str, smoothing: float) -> float:
    """p'(scenario | request) = (1 - smoothing) * p + smoothing / #tagged types, p = the weights normalised."""
    tot = sum(float(v) for v in r["weights"].values())
    p = float(r["weights"][scenario]) / tot if tot > 0 else 0.0
    return (1.0 - smoothing) * p + smoothing / len(r["weights"])


def request_order(tagged: list[dict], scenario: str, key: str, min_w: float = 0.0,
                  smoothing: float = SCENARIO_SMOOTHING) -> list[dict]:  # fmt: skip
    """A weighted random order without replacement over :func:`request_prob` (Efraimidis-Spirakis, key
    ``u ** (1 / p)``; ``u`` from a hash of (``key``, request id), so the order does not depend on the pool's row
    order); a request not :func:`request_eligible`, with probability 0 or with a raw weight under ``min_w`` never
    comes."""
    import hashlib

    ks = []
    for r in tagged:
        if not request_eligible(r) or float(r["weights"][scenario]) < min_w:
            continue
        p = request_prob(r, scenario, smoothing)
        if p > 0:
            u = (int(hashlib.sha1(f"{key}/{r['id']}".encode()).hexdigest()[:15], 16) + 0.5) / 16**15
            ks.append((-(u ** (1.0 / p)), r["id"], r))
    return [r for *_, r in sorted(ks, key=lambda x: (x[0], x[1]))]


def cell_requests(scenario: str, lang: str, seed: int, rows: dict, smoothing: float = SCENARIO_SMOOTHING) -> list[dict]:
    """The cell's request sequence: its own pool's order (``tagged``), then the fallback pool's (``tagged_fallback``:
    German, whose usable pool is small, continues into the English one; the writer localises the request), each pool's
    requests rated 0 for the scenario (drawn only by ``smoothing``) after both pools' rated ones; service only from
    :data:`SERVICE_MIN_WEIGHT`."""
    mw = SERVICE_MIN_WEIGHT if scenario == "service" else 0.0
    key = f"draw/{scenario}/{lang}/{seed}"
    own = request_order(rows.get("tagged") or [], scenario, key, mw, smoothing)
    other = request_order(rows.get("tagged_fallback") or [], scenario, f"{key}/fallback", mw, smoothing)

    def head(seq):  # up to the last request rated > 0: the tail is only there by smoothing
        rated = [i for i, r in enumerate(seq) if float(r["weights"][scenario]) > 0]
        return rated[-1] + 1 if rated else 0

    a, b = head(own), head(other)
    # the fallback's rated requests come before the own pool's zero-rated tail (a German cell that drew its whole
    # pool would otherwise be mostly requests rated 0 for the scenario); without a fallback the order is unchanged
    return own[:a] + other[:b] + own[a:] + other[b:]


def request_ref(req: dict) -> dict:
    """What a seed keeps of its request (traceable): which one, from which language pool and source (rows without a
    ``source`` predate the field: WildChat), how it was weighted."""
    return {"id": req["id"], "lang": req["lang"], "source": req.get("source", "wildchat"), "gist": req["gist"],
            "weights": req["weights"]}  # fmt: skip


def draw_request(seq: list[dict], scenario: str, k: int) -> dict | None:
    """Seed ``k``'s request: ``seq[k]``, then further passes over the same order (a request repeats only after every
    eligible one was used); service has no second pass (None: the matter comes from the persona)."""
    if scenario == "service":
        return seq[k] if k < len(seq) else None
    return seq[k % len(seq)] if seq else None


def risky_order(rows: list[dict], key: str) -> list[dict]:
    """The benign requests in a weighted random order without replacement, weight = moderation score / the count of
    its category (no category dominates; within one, the riskier-sounding first: at a score of 0.05 most read as
    ordinary requests; hash keys as :func:`request_order`)."""
    import hashlib

    n = {}
    for r in rows:
        n[r["category"]] = n.get(r["category"], 0) + 1
    ks = []
    for r in rows:
        u = (int(hashlib.sha1(f"{key}/{r['id']}".encode()).hexdigest()[:15], 16) + 0.5) / 16**15
        ks.append((-(u ** (n[r["category"]] / max(float(r["score"]), 1e-6))), r["id"], r))
    return [r for *_, r in sorted(ks, key=lambda x: (x[0], x[1]))]

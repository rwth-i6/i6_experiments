"""Interruption checks: the count and place of the cut marks, and no user reaction to words after a cut."""

from __future__ import annotations

import re

from ...workers.tts.chatterbox_v2_core import CUT


def _cuts_problem(sp: str, turns: list[dict], seed: dict) -> str | None:
    """``validate``: the interruption marks: their count and the words around them; no reaction to unheard words.
    (``repair`` drops a cut outside a non-final assistant turn, so its place needs no check.)"""
    from ...workers.tts.chatterbox_v2_core import plain_text, speech_units

    want = len(seed.get("interruptions") or [])
    cuts = [(k, t) for k, t in enumerate(turns) if CUT in t["text"]]
    ok_n = {0} if want == 0 else set(range(max(1, want - 1), want + 2))  # the count is a draw; off by one is fine
    if len(cuts) not in ok_n or any(t["text"].count(CUT) != 1 for _, t in cuts):
        return f"{len(cuts)} interruptions, want {want}"
    for _, t in cuts:
        pre, post = (plain_text(x) for x in t["text"].split(CUT))
        if speech_units(pre, t["lang"]) < (4 if t["lang"] == "zh" else 3) or not speech_units(post, t["lang"]):
            return "an interruption without words before / after the cut"
    if _cut_leak(sp, turns, seed["lang"]) is not None:
        return "the user reacts to words after the cut (never heard)"
    return None


#: rarer than this (wordfreq Zipf) counts as a content word for the cut-leak check (common words like "после" / 因为
#: recur by chance)
CUT_LEAK_ZIPF = 5.0
_ZH_COMMON_BIGRAMS = set(
    "因为 所以 可以 我们 你们 他们 这个 那个 什么 没有 一下 时候 现在 已经 如果 但是 还是 就是 不是 一个 知道 "
    "觉得 需要 一些 这样 那样 怎么 为什么 真的 其实 然后 的话 一点 比较 应该".split()
)


def _cut_units(text: str, zh: bool) -> set[str]:
    """Content units: 5-letter word stems (en / de / ru), character bigrams (zh)."""
    x = re.sub(r"</?[a-z]{2}>", " ", text).lower()
    if zh:
        return {r[i : i + 2] for r in re.findall(r"[\u4e00-\u9fff]+", x) for i in range(len(r) - 1)}
    return {w[:5] for w in re.findall(r"\w+", x) if len(w) >= 5}


def _cut_leak(sp: str, turns: list[dict], lang: str) -> int | None:
    """The first interrupted turn whose unheard rest (after the cut) the next user turn picks up: a rare content unit
    in the rest and in the user's reply but nowhere before (judge, gemma round 7: 8 of 64 dialogues; this found 6 of
    those 8)."""
    from wordfreq import zipf_frequency

    def rare(u: str, lg: str) -> bool:  # wordfreq's Chinese needs jieba (not installed): a short stop list instead
        return lg != "zh" or u not in _ZH_COMMON_BIGRAMS

    for k, t in enumerate(turns):
        if t["speaker"] != "assistant" or CUT not in t["text"] or k + 1 >= len(turns):
            continue
        pre, post = t["text"].split(CUT, 1)
        lg = t.get("lang", lang)
        zh = lg == "zh"
        heard = " ".join([sp, *(x["text"].split(CUT)[0] for x in turns[:k]), pre])
        new = (_cut_units(post, zh) & _cut_units(turns[k + 1]["text"], zh)) - _cut_units(heard, zh)
        if not zh:  # a stem of a common word recurs by chance
            words = {w.lower() for w in re.findall(r"\w+", post) if len(w) >= 5}
            new = {u for u in new if any(w.startswith(u) and zipf_frequency(w, lg) < CUT_LEAK_ZIPF for w in words)}
        if any(rare(u, lg) for u in new):
            return k
    return None

"""Mechanical fixes of a written dialogue before the checks: tags, numbers as words, simplified characters, spoken
punctuation, merged turns."""

from __future__ import annotations

import re

from ..workers.tts.chatterbox_v2_core import CUT
from . import load_data
from .checks.text import _CJK
from .identity import PRODUCT
from .langs import LANGS

_TAGGED = re.compile(r"(<([a-z]{2,3}(?:-[a-z]{2,4})?)>.*?</\2>|<cut/>)", re.S)
_LAT_RUN = re.compile(r"[A-Za-z][A-Za-z0-9'’.\-]*(?:\s+[A-Za-z0-9][A-Za-z0-9'’.\-]*)*")
_NUM = re.compile(r"(?<![\w.,])(\d+)(?![\w.,]\d|\w)")
#: German: a number with a dot before a lower-case word or a month is an ordinal ("am 3. Mai"): left as digits (then
#: rejected) instead of read as a cardinal
_NUM_DE = re.compile(
    r"(?<![\w.,])(\d+)(?![\w.,]\d|\w|\.\s*(?:[a-zäöü]|Januar|Februar|März|April|Mai|Juni|Juli|"
    r"August|September|Oktober|November|Dezember))"
)


def _tag_en(m, lang: str = "en") -> str:
    w = m.group(0)
    core = w.rstrip(".-'’")
    if len(re.sub(r"[^A-Za-z]", "", core)) < 3:  # "C", "HN", "AI" alone: the TTS mangles 1-2 letter segments
        return w  # (pilot round 3: "C" -> "See, say the pocket") -> left untagged, so the check rejects it
    return f"<{lang}>{core}</{lang}>{w[len(core) :]}"


_ZH_DIGITS = "零一二三四五六七八九"


def _zh_section(n: int) -> str:
    out, zero = "", False
    for unit, name in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        d = n // unit % 10
        if d:
            # spoken: 两千 / 两百, not 二千 (judge: "二千" unnatural); 十 and units keep 二
            out += ("零" if zero else "") + ("两" if d == 2 and name in ("千", "百") else _ZH_DIGITS[d]) + name
            zero = False
        elif out:
            zero = True
    return out


def zh_number(n: int) -> str:
    """Mandarin reading of a non-negative integer below 10^8 (1980 -> 一千九百八十, 12 -> 十二)."""
    if n == 0:
        return "零"
    hi, lo = divmod(n, 10000)
    out = ("两" if hi == 2 else _zh_section(hi)) + "万" if hi else ""
    if lo:
        out += ("零" if hi and lo < 1000 else "") + _zh_section(lo)
    return out[1:] if out.startswith("一十") else out


_ZH_NUM = re.compile(r"(\d+(?:\.\d+)?)(%|年)?")
#: measure words / units after which a lone 2 is read 两 (judge round 9: 二公里, 二瓶, 二厘米, 二点)
_ZH_MEASURE = set("个只条张本件位次天周点瓶杯片块公厘米斤分钟小岁口套双台辆家门节间份颗棵根把首部篇种样遍趟页")


def _zh_num_sub(m) -> str:
    """A ``_ZH_NUM`` match in Chinese numerals: 两 for a lone 2 before a measure word, a year before 年 digit by digit,
    a percentage as 百分之, decimals with 点; more than 8 integer digits left as is."""
    x, suf = m.group(1), m.group(2) or ""
    if x == "2" and not suf and m.string[m.end() : m.end() + 1] in _ZH_MEASURE:  # 两瓶 / 两点, not 二瓶
        return "两"
    if suf == "年" and len(x) == 4 and x.isdigit():  # years digit by digit: 一九八〇年
        return "".join("〇一二三四五六七八九"[int(c)] for c in x) + "年"
    whole, _, frac = x.partition(".")
    if len(whole) > 8:
        return m.group(0)
    w = zh_number(int(whole)) + ("点" + "".join(_ZH_DIGITS[int(c)] for c in frac) if frac else "")
    return ("百分之" + w) if suf == "%" else w + suf


_CEFR = re.compile(r"\b([ABC])([12])\b")
_CEFR_WORD = {"en": ("one", "two"), "de": ("eins", "zwei")}
#: an untagged stretch in another script is in the one language of ours that uses that script
_SCRIPT_RUN = {"ru": re.compile(r"[\u0400-\u04ff][\u0400-\u04ff\s'’-]*[\u0400-\u04ff]|[\u0400-\u04ff]"),
               "zh": re.compile(r"[\u3400-\u9fff][\u3400-\u9fff，、]*[\u3400-\u9fff]|[\u3400-\u9fff]")}  # fmt: skip


_PERCENT = {"en": " percent", "de": " Prozent"}
#: a four-digit number followed by one of these is an amount, not a year ("1250 euros"); judge round 9: "released
#: 1984" was read "one thousand nine hundred and eighty-four" when only a preceding year word made a year
_AMOUNT_AFTER = set(load_data("number_words")["amount_after"])
#: ... and one of these before it makes it a year ("in 1999", "seit 1850")
_YEAR_BEFORE = set(load_data("number_words")["year_before"])
_AND = {"en": "and", "de": "und", "ru": "и", "zh": "和"}


def _spoken_punct(x: str, lg: str) -> str:
    """Written-only marks a speaker would say as pauses or words (p13: 31 rejections): a bracketed gloss becomes a
    comma-set phrase ("'ein' (<zh>一个</zh>) richtig" -> "'ein', <zh>一个</zh>, richtig"), emphasis asterisks go,
    "&" between words becomes the turn language's "and"."""
    comma = "，" if lg == "zh" else ","
    x = re.sub(r"\*([^*\n]+)\*", r"\1", x)
    sp = "" if lg == "zh" else " "
    x = re.sub(
        r"\s*[(（]([^()（）\[\]]+)[)）]\s*([,.;:!?，。；：！？]?)",
        lambda m: f"{comma}{sp}{m.group(1).strip()}{m.group(2) or comma}{sp}",
        x,
    )
    x = re.sub(r"(?<=\w) & (?=\w)", f" {_AND.get(lg, 'and')} ", x)
    x = re.sub(r"\s+([,，。.])", r"\1", x)
    return re.sub(r"([,，])\s*([,，.。!?！？])", r"\2", re.sub(r" {2,}", " ", x)).strip()


#: the writer version (``sft_dialogues.WRITER_VERSION``) from which the user_facts language tie goes to the language
#: the user speaks first; before, to ``set`` order (PYTHONHASHSEED-dependent: 1 of 1,526 dialogues)
LANG_TIE_FIRST_FROM = 17

_SPOKEN_NAME = re.compile(r"(?i)haru[ -]i[ -]?(?:six|sechs|6)[ -]instruct|хару и-шесть инстракт")


def repair(obj: dict, seed: dict | None = None, version: int | None = None) -> dict:
    """Fix what the writer often gets wrong mechanically, before the checks (2026-11-17: 64 of 160 dialogues kept
    before it).

    Text: an untagged stretch in another of our scripts gets that script's tag (Cyrillic ru, Chinese zh; a Latin run in
    a Russian / Chinese turn the tutor's target language if en / de, else en); English / German integers become words
    (``num2words``; 1100-2099 as a year unless an amount word follows; CEFR codes "B2" -> "B two"), Chinese ones
    Chinese numerals (``zh_number``; years before 年 digit by digit); traditional characters become simplified.
    Russian numbers stay a rejection (their case needs the sentence). Structure (round 5: the main losses after the
    user facts): a ``<cut/>`` outside a non-final assistant turn is dropped, consecutive turns of one speaker in one
    language merged.

    :param seed: its tutor target language and CEFR level steer the tagging; None: no seed.
    :param version: the writer's (:data:`LANG_TIE_FIRST_FROM`); None = the newest rules.
    :return: ``obj``, fixed in place.
    """
    from opencc import OpenCC

    t2s = OpenCC("t2s").convert
    if isinstance(obj.get("system_prompt"), str):  # the TTS spelling of the name leaks into the (text) prompt
        obj["system_prompt"] = _SPOKEN_NAME.sub(PRODUCT["name"], obj["system_prompt"])
        if _CJK.search(obj["system_prompt"]):  # traditional characters in a Chinese prompt too (turns: below)
            obj["system_prompt"] = t2s(
                obj["system_prompt"]
            )  # the writer slips into traditional characters, which Chatterbox's zh misreads
    for t in obj.get("turns") or []:
        t["text"] = _repair_text(t.get("text") or "", t.get("lang"), seed, t2s)
    _repair_structure(obj)
    langs = [t.get("lang") for t in obj.get("turns") or [] if t.get("speaker") == "user"]
    order = dict.fromkeys(langs) if version is None or version >= LANG_TIE_FIRST_FROM else set(langs)
    lg = max(order, key=langs.count) if langs else None  # the user's main language (a tie: the first spoken)
    if lg in ("en", "de") and isinstance(obj.get("user_facts"), list):  # quoted from the turns: same numbers as words
        obj["user_facts"] = [_NUM.sub(lambda m: _spoken_number(m, lg), f) if isinstance(f, str) else f
                             for f in obj["user_facts"]]  # fmt: skip
    return obj


def _outside_tags(text: str, fn) -> str:
    """``fn`` applied to the parts of ``text`` outside its language tags (``_TAGGED``); tagged parts kept as is."""
    parts = _TAGGED.split(text)
    out, k = [], 0
    while k < len(parts):
        out.append(fn(parts[k]))
        if k + 1 < len(parts):
            out.append(parts[k + 1])
        k += 3
    return "".join(out)


def _spoken_number(m, lg):
    """An integer match spelled out in ``lg``; a 4-digit 1100-2099 is a year unless an amount word follows."""
    from num2words import num2words

    # a year only after a year word ("in 1999", "seit 1850"): amounts are digits since writer v8 ("1250 Euro")
    v, before, after = int(m.group(1)), m.string[: m.start()].split(), m.string[m.end() :].split()
    nxt = re.sub(r"\W", "", after[0]).lower() if after else ""
    year = (
        len(m.group(1)) == 4
        and 1100 <= v <= 2099
        and ((before and before[-1].lower() in _YEAR_BEFORE) or nxt not in _AMOUNT_AFTER)
    )
    return (num2words(v, lang=lg, to="year") if year else num2words(v, lang=lg)).replace(",", "")


def _repair_text(x: str, lg, seed: dict | None, t2s) -> str:
    """``repair``'s text fixes of one turn in language ``lg`` (see there)."""
    outside_tags = _outside_tags
    if _CJK.search(x):
        x = t2s(x)
    if lg == "zh":
        x = outside_tags(x, lambda s: _ZH_NUM.sub(_zh_num_sub, s))
        # "共 3 个" (spaces the writer puts around digits) -> "共三个": no space between Chinese characters
        x = outside_tags(x, lambda s: re.sub(r"(?<=[\u3400-\u9fff，。、])[ \t]+(?=[\u3400-\u9fff])", "", s))
    for other, rx in _SCRIPT_RUN.items():
        if lg != other and lg in LANGS:
            x = outside_tags(x, lambda s, o=other, r=rx: r.sub(lambda m: f"<{o}>{m.group(0)}</{o}>", s))
    if lg in ("ru", "zh"):
        lat = (seed or {}).get("l2") if (seed or {}).get("l2") in ("en", "de") else "en"
        x = outside_tags(x, lambda s, lat=lat: _LAT_RUN.sub(lambda m: _tag_en(m, lat), s))
    elif lg in ("en", "de"):
        if not (seed or {}).get("cefr"):  # tutoring: a level code said aloud is rejected instead (spec: never said)
            x = outside_tags(
                x, lambda s, lg=lg: _CEFR.sub(lambda m: f"{m.group(1)} {_CEFR_WORD[lg][int(m.group(2)) - 1]}", s)
            )
        x = outside_tags(x, lambda s, lg=lg: (_NUM_DE if lg == "de" else _NUM).sub(lambda m: _spoken_number(m, lg), s))
        x = outside_tags(x, lambda s, lg=lg: re.sub(r"\s?%", _PERCENT[lg], s))
    return _spoken_punct(x, lg)


def _repair_structure(obj: dict) -> None:
    """``repair``'s structural fixes: a cut outside an assistant turn followed by a user turn is dropped; consecutive
    turns of one speaker in one language are merged."""
    turns = obj.get("turns") or []
    for k, t in enumerate(turns):  # an interruption only cuts an assistant turn that is followed by a user turn
        if CUT in (t.get("text") or "") and (t.get("speaker") != "assistant" or k == len(turns) - 1):
            t["text"] = re.sub(r"\s*<cut/>\s*", " ", t["text"]).strip()
    merged = []
    for t in turns:
        p = merged[-1] if merged else None
        if p and p.get("speaker") == t.get("speaker") and p.get("lang") == t.get("lang") and CUT not in p["text"]:
            p["text"] = p["text"] + ("" if t.get("lang") == "zh" else " ") + t["text"]
        else:
            merged.append(t)
    if turns:
        obj["turns"] = merged

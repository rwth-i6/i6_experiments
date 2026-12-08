"""Who the assistant is: the post-trained model (``PRODUCT``), the makers it never names, how often a system prompt
names it, and the seeded shape of a name the writer invents."""

from __future__ import annotations

import random
import re

#: The assistant's identity (the model being post-trained), learned rather than prompted: a system prompt need not
#: state it; the assistant says its name only when asked (``checks.identity``), never claims to have none, and names
#: no other maker or model (``FOREIGN_AI``). Another model gets its own identity by changing it.
PRODUCT = {
    "name": "Haru-i6-Instruct",
    "maker": "the i6 group at RWTH Aachen University in Aachen, Germany",
    # how turns say it (the TTS must read it: "i6" spelled as spoken, no digits, Latin only inside an
    # <en> tag in Russian / Chinese text)
    "spoken": {
        "en": "Haru i six Instruct, from the I six group at RWTH Aachen University",
        "de": "Haru i sechs Instruct, vom Lehrstuhl i sechs an der RWTH Aachen",
        "ru": "Хару И-шесть Инстракт из группы И-шесть Ахенского технического университета",
        "zh": "<en>Haru i six Instruct</en>，来自亚琛工业大学的<en>i six</en>团队",
    },
}
#: makers / assistants the writer must not name as the assistant's (any mention rejects the dialogue: a user talking
#: about them is rare in our scenarios, and a wrong identity is worse than a lost dialogue)
FOREIGN_AI = re.compile(
    r"(?i)yandex|яндекс|alibaba|阿里|通义|qwen|千问|openai|chatgpt|\bgpt|anthropic|claude|gemini|\bbard\b|deepseek|"
    r"深度求索|baidu|百度|文心|ernie|zhipu|智谱|kimi|moonshot|月之暗面|mistral|llama|copilot|cortana|siri|alexa|"
    r"gigachat|гигачат|сбер|小爱|小度|豆包|doubao|bytedance|字节跳动|腾讯|tencent|混元"
)

#: who the system prompt says the assistant is (one fixed identity in every dialogue would teach a fixed context, not
#: to follow the prompt): ``none`` the prompt names no assistant (it is ``PRODUCT``, learned), ``haru``
#: the prompt names ``PRODUCT``, ``custom`` a name and operator the writer invents for the setting
IDENTITY_WEIGHTS = {"none": 0.35, "haru": 0.15, "custom": 0.5}

#: the shape an invented assistant name and operator take, drawn per seed (trial 2: left free, the writer converged on
#: a few names, Elara / Vora / 灵犀, and the per-job cap turned that into ~430 retries): a first letter (Latin or
#: Cyrillic, by the prompt's script) or, for Chinese, the pinyin initial of the first character, and a style. Generative
#: constraints, not a list of names: the writer invents within them.
NAME_INITIALS = {"latin": "ABCDEFGHIJKLMNOPRSTVWZ", "cyrillic": "АБВГДЕЗИКЛМНОПРСТУФХЧЭЮЯ",
                 "zh": ["b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "zh", "ch", "sh", "r",
                        "z", "c", "s", "y", "w"]}  # fmt: skip
NAME_STYLES = ["two syllables, soft", "three syllables", "one short syllable", "ending in a vowel",
               "ending in a consonant", "built from an everyday word of the setting", "crisp and technical",
               "warm and friendly"]  # fmt: skip
NAME_STYLES_ZH = ["two characters, nature imagery", "two characters, calm", "two characters, bright and lively",
                  "two characters, from an everyday word", "three characters", "two characters, crisp"]  # fmt: skip
OPERATOR_STYLES = [
    "a made-up family name plus a business word",
    "a made-up place-like name",
    "an invented abstract word",
    "two invented short words joined",
    "an invented word plus the trade",
]


#: the writer version (``sft_dialogues.WRITER_VERSION``) from which a ``custom`` seed is given its assistant's name and
#: operator (:func:`with_seed_identity`) and the dialogue must use them; before, the writer invented both within a
#: drawn shape and ``checks.identity.IdentityCap`` limited repeats as dialogues finished; from here the cap holds when
#: the seeds are drawn (:func:`assign_seed_identities`)
SEED_IDENTITY_FROM = 17


def with_seed_identity(seed: dict, attempt: int = 0) -> dict:
    """A ``custom`` seed with ``assistant_name`` (the cast's assistant's given name; a loaded or product name, or a
    one-character Chinese name (no word boundary to check its use by), is redrawn from the same pool and becomes the
    cast's assistant too, so the cast-name check accepts it) and ``assistant_operator`` (a family name of the system
    prompt's language + a trade word), deterministic in the seed id and ``attempt`` (0: the first draw; more: another
    person and operator); a seed that has its identity already, and other seeds, unchanged (a copy, never mutated)."""
    from ..lib.sft_names import draw_person
    from .checks.identity import _LOADED_NAME, _PRODUCT_NAME

    if seed.get("identity") != "custom" or "cast" not in seed or "assistant_name" in seed:
        return seed
    rng = random.Random(f"{seed['id']}/assistant_identity" + (f"/{attempt}" if attempt else ""))
    a, taken = seed["cast"]["assistant"], {p["given"] for p in seed["cast"].values()}
    person = a if attempt == 0 else draw_person(seed["lang"], a["gender"], rng, taken)
    for _ in range(50):
        name = person["given"]
        if not (_LOADED_NAME.search(name) or _PRODUCT_NAME.search(name) or FOREIGN_AI.search(name)
                or (seed["lang"] == "zh" and len(name) < 2)):  # fmt: skip
            break
        person = draw_person(seed["lang"], a["gender"], rng, taken)
    else:
        raise RuntimeError(f"{seed['id']}: no usable assistant name in 50 draws")
    pl = seed["prompt_lang"]
    family = draw_person(pl, "male", rng)["family"]
    trades = {  # the operator's trade word, in the system prompt's language
        "en": ["Services", "Solutions", "Partners", "Group", "Consulting"],
        "de": ["Service", "Beratung", "Gruppe", "Partner", "Dienste"],
        "ru": ["Сервис", "Консалтинг", "Групп", "Партнёры", "Решения"],
        "zh": ["服务", "咨询", "集团", "科技", "顾问"],
    }
    trade = rng.choice(trades[pl])
    op = f"{family}氏{trade}" if pl == "zh" else f"{family} {trade}"
    cast = {**seed["cast"], "assistant": {**a, **{k: person[k] for k in ("given", "family", "full")}}}
    return {**seed, "cast": cast, "assistant_name": name, "assistant_operator": op}


def assign_seed_identities(seeds: list[dict]) -> list[dict]:
    """``with_seed_identity`` for every seed of one writer job, redrawn (``attempt`` 1, 2, ...) until neither its name
    nor its operator stem is used by ``checks.identity.identity_cap`` seeds before it: seeds are taken in id order, so
    the result depends on the seed list alone, never on threads, shards or the order the dialogues finish in. Seeds
    that carry an identity count first and are never redrawn (a second call over part of the list changes nothing)."""
    from collections import Counter

    from .checks.identity import identity_cap, operator_stem

    max_redraws = 200  # of one seed's identity, before the cap is called unreachable

    def keys(s: dict) -> list[tuple[str, str]]:
        name, op = s["assistant_name"], s["assistant_operator"]
        return [("name", " ".join(name.lower().split())), ("operator", operator_stem(op))]

    cap, used, out = identity_cap(len(seeds)), Counter(), list(seeds)
    for s in seeds:
        used.update(keys(s) if "assistant_name" in s else [])
    for i in sorted(range(len(seeds)), key=lambda i: seeds[i]["id"]):
        if seeds[i].get("identity") != "custom" or "assistant_name" in seeds[i]:
            continue
        if "cast" not in seeds[i]:  # ``make_seeds`` writes a cast to every seed
            raise RuntimeError(f"{seeds[i]['id']}: a custom seed without a cast")
        for attempt in range(max_redraws):
            out[i] = with_seed_identity(seeds[i], attempt)
            if all(used[k] < cap for k in keys(out[i])):
                break
        else:
            raise RuntimeError(f"{seeds[i]['id']}: no identity under the cap of {cap} in {max_redraws} draws")
        used.update(keys(out[i]))
    return out


def draw_name_shape(prompt_lang: str, rng: random.Random) -> dict:
    """A seed's name shape (``NAME_INITIALS`` by the system prompt's script, ``NAME_STYLES``, ``OPERATOR_STYLES``)."""
    script = "zh" if prompt_lang == "zh" else "cyrillic" if prompt_lang == "ru" else "latin"
    ini = NAME_INITIALS[script]
    return {
        "script": script,
        "name_initial": rng.choice(ini),
        "operator_initial": rng.choice(ini),
        "name_style": rng.choice(NAME_STYLES_ZH if script == "zh" else NAME_STYLES),
        "operator_style": rng.choice(OPERATOR_STYLES),
    }

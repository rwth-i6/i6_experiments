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

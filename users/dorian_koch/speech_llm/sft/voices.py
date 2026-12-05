"""Designed voices: the VoiceDesign descriptions of the SFT voice pool and of the RL voice pool, and the clips a
design job makes."""

from __future__ import annotations

import random

from ..common import read_jsonl
from .langs import LANGS

#: Designed voices (no real person cloned): attribute pools for ``voice_descriptions``. Descriptions are English;
#: the language of the speech is set separately (Qwen3-TTS VoiceDesign's ``language``).
VD_TIMBRE = ["warm", "bright", "slightly husky", "smooth", "clear", "resonant", "soft", "crisp", "slightly breathy",
             "rich", "light", "slightly raspy"]  # fmt: skip
VD_ENERGY = ["lively and expressive", "friendly and animated", "calm but expressive", "cheerful", "thoughtful",
             "relaxed and conversational", "energetic", "gentle and warm", "confident", "playful"]  # fmt: skip
VD_PACE = {"assistant": ["at a moderate, steady pace"],
           "user": ["slowly", "at a moderate pace", "at a relaxed pace", "fairly quickly", "quickly"]}  # fmt: skip
VD_PITCH = ["low", "medium-low", "medium", "medium-high", "high"]
#: a light regional colour for some user voices (the assistant speaks the standard variety)
VD_REGION = {
    "en": ["from the north of England", "from Scotland", "from the American South", "from New York", "from California",
           "from Australia", "from Ireland", "from the American Midwest", "from London", "from Canada"],
    "de": ["from Bavaria", "from Hamburg", "from Berlin", "from Saxony", "from the Rhineland", "from Swabia",
           "from Austria", "from Switzerland", "from the Ruhr area", "from Lower Saxony"],
    "zh": ["from Beijing", "from Shanghai", "from Sichuan", "from Guangdong", "from Northeast China", "from Taiwan",
           "from Hunan", "from Shandong", "from Hangzhou", "from Xi'an"],
    "ru": ["from Moscow", "from Saint Petersburg", "from Siberia", "from the Urals", "from the south of Russia",
           "from the Volga region", "from Kazan", "from the Far East", "from Rostov", "from Novosibirsk"],
}  # fmt: skip


def voice_descriptions(lang: str, role: str, gender: str, n: int, seed: int = 0, region: float = 0.0) -> list[str]:
    """``n`` distinct voice descriptions for designed ``gender`` voices of ``role`` speaking ``lang`` natively: age,
    pitch, timbre, energy, pace (the assistant's always moderate and steady), always conversational intonation and a
    clean close-microphone recording (the voice prompt's recording conditions carry into every clone). ``region``:
    the share of user voices with a light regional accent (``VD_REGION``; drawn after the other attributes, so
    ``region=0`` keeps the earlier descriptions)."""
    rng = random.Random(f"vd/{lang}/{role}/{gender}/{seed}")
    ln = LANGS[lang].split(" (")[0]
    out, seen = [], set()
    while len(out) < n:
        age = rng.randint(20, 68) if role == "user" else rng.randint(24, 55)
        pitch, timbre, pace, energy = (rng.choice(VD_PITCH), rng.choice(VD_TIMBRE), rng.choice(VD_PACE[role]),
                                       rng.choice(VD_ENERGY))  # fmt: skip
        reg = ""
        if region and role == "user" and rng.random() < region:
            reg = f" {rng.choice(VD_REGION[lang])}, with a light regional accent"
        d = (f"A {age}-year-old {'woman' if gender == 'female' else 'man'}, a native {ln} speaker{reg}, with a "
             f"{pitch} pitched, {timbre} voice. Speaks {pace} in a {energy} way, with natural, varied conversational "
             f"intonation. Clear close-microphone recording, no background noise, no music.")  # fmt: skip
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def voice_design_jobs(
    texts: dict[str, list[str]], langs: list[str], n_assistant: int, n_user: int, seed: int, region: float
) -> list[dict]:
    """The clips ``SftDesignVoices`` designs: per language and gender ``n_assistant`` assistant and ``n_user`` user
    descriptions (``voice_descriptions``), each with a native text from ``texts[lang]`` (in rotation, shuffled)."""
    rng = random.Random(seed)
    out = []
    for lg in langs:
        tx = sorted(set(texts[lg]))
        assert tx, f"no voice-prompt texts for {lg}"
        rng.shuffle(tx)
        k = 0
        for g in ("female", "male"):
            for role, n in (("assistant", n_assistant), ("user", n_user)):
                for d in voice_descriptions(lg, role, g, n, seed=seed, region=region):
                    out.append(
                        {
                            "id": f"{lg}_{role}_{g}_{k}",
                            "lang": lg,
                            "role": role,
                            "gender": g,
                            "instruct": d,
                            "text": tx[k % len(tx)],
                            "language": LANGS[lg].split(" (")[0].replace("Mandarin ", ""),
                        }
                    )
                    k += 1
    return out


def voice_prompt_texts(texts_jsonl: str, langs: list[str]) -> dict[str, list[str]]:
    """The voice-prompt texts per language (``sft_pipeline.SftVoiceTexts``' ``{"lang", "text"}`` rows)."""
    texts = {lg: [] for lg in langs}
    for r in read_jsonl(texts_jsonl):
        if r["lang"] in texts:
            texts[r["lang"]].append(r["text"])
    return texts


#: broadened VoiceDesign attributes for the RL voice pool (``rl_voice_descriptions``): more timbres (two per voice),
#: energies and accents incl. non-native English than ``voice_descriptions``; a 100-voice female pilot gave 51 distinct
#: voices (ECAPA same-speaker threshold) vs 44 with ``voice_descriptions``
RL_VD_TIMBRE = [*VD_TIMBRE, "nasal", "gravelly", "thin", "full-bodied", "smoky", "reedy", "velvety", "throaty",
                "creaky", "airy", "metallic", "mellow"]  # fmt: skip
RL_VD_ENERGY = [*VD_ENERGY, "matter-of-fact", "dry and deadpan", "nervous and hesitant", "bubbly", "sleepy and slow",
                "authoritative", "sarcastic", "earnest", "shy and quiet", "brisk and efficient"]  # fmt: skip
RL_VD_ACCENT = [*VD_REGION["en"], "from Texas", "from Boston", "from Wales", "from Jamaica", "from South Africa",
                                  "from New Zealand", "from Nigeria", "from India", "from the Philippines",
                                  "from Singapore", "who grew up in Spain", "who grew up in Germany",
                                  "who grew up in France", "who grew up in Brazil", "who grew up in Poland",
                                  "who grew up in China", "who grew up in Japan", "who grew up in Russia",
                                  "who grew up in Italy", "who grew up in Mexico"]  # fmt: skip


def rl_voice_descriptions(gender: str, n: int, seed: int = 0) -> list[str]:
    """``n`` distinct English VoiceDesign descriptions of ``gender`` voices for the RL voice pool: age 18-82, two
    timbres, an energy, a pace and an accent from ``RL_VD_ACCENT``; clean close-microphone recording."""
    rng = random.Random(f"rlvd/{gender}/{seed}")
    out, seen = [], set()
    while len(out) < n:
        d = (f"A {rng.randint(18, 82)}-year-old {'woman' if gender == 'female' else 'man'} {rng.choice(RL_VD_ACCENT)}, "
             f"speaking English with a noticeable accent, with a {rng.choice(VD_PITCH)} pitched, "
             f"{rng.choice(RL_VD_TIMBRE)}, {rng.choice(RL_VD_TIMBRE)} voice. Speaks {rng.choice(VD_PACE['user'])} in "
             f"a {rng.choice(RL_VD_ENERGY)} way, with natural, varied conversational intonation. Clear "
             "close-microphone recording, no background noise, no music.")  # fmt: skip
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out

"""The SFT dialogue data's code: what ``sft_dialogues``' Jobs run (seeds, the writer prompt, the checks, repair,
sources, voices). The Jobs and the hashed version numbers stay in ``sft_dialogues``; this package holds no Job."""

import json
import os


def load_data(name: str):
    """The JSON table ``sft/data/<name>.json`` (fixed text the code reads, kept out of the code)."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)

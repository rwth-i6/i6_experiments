"""Two-sided recorded calls as supervised training windows: both channels, both sides' words, a voice clip per side.

The row layout ``persona_prompts.AttachPersonaPrompts`` writes for the PersonaPlex loader, whose ``swap_channels``
reads either side as the assistant. A side's voice clip is its own speech elsewhere in the call.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
from typing import TYPE_CHECKING

from sisyphus import Job, Task, tk

from ..window_likelihood import fisher_events as fe

if TYPE_CHECKING:
    import datasets
    import pyarrow

#: a row's columns of one side, the assistant's first: words, codes, prompts, voice clip, its frames
COLUMNS = (
    ("alignments", "codes_assistant", "context", "voice_codes", "voice_n_frames"),
    ("alignments_other", "codes_user", "context_other", "voice_codes_other", "voice_n_frames_other"),
)


@dataclasses.dataclass(frozen=True)
class WindowRule:
    """How a call is cut into windows and which sides of a window can be the assistant."""

    #: every row's prompt, both sides
    prompt: str
    window_s: float = 60.0
    #: no window in this share of the call at either end: greetings and goodbyes
    edge_frac: float = 0.02
    voice_s: float = 4.0
    #: a side is an assistant only with this many words in the window
    min_words: int = 8
    seed: int = 1


@dataclasses.dataclass(frozen=True)
class Cut:
    """One window of a call: its first frame and, per stored side, the first frame of its voice clip (None: none)."""

    shard: int
    row: int
    call: str
    f0: int
    voice: tuple[int | None, int | None]


def voice_start(spans: list[tuple[float, float]], f0: int, f1: int, rate: float, n: int) -> int | None:
    """First frame of the longest stretch of speech of ``n`` frames or more outside ``[f0, f1)``; None without one."""
    best = None
    for a, b in spans:
        s, e = math.ceil(a * rate), math.floor(b * rate)
        if e - s >= n and (e <= f0 or s >= f1) and (best is None or e - s > best[1] - best[0]):
            best = (s, e)
    return None if best is None else best[0]


def call_cuts(shard: int, row: int, r: dict, rule: WindowRule) -> tuple[list[Cut], int]:
    """The windows of call ``r`` with a side that can be the assistant, and how many have none."""
    rate, total = r["frame_rate"], r["n_frames"]
    n, v, edge = round(rule.window_s * rate), round(rule.voice_s * rate), math.ceil(rule.edge_frac * r["n_frames"])
    words = [r[c] for c, _ in fe.SIDES.values()]
    spans = [fe.speech_spans(w, 0.0, total / rate) for w in words]
    cuts, unusable = [], 0
    for f0 in range(edge, total - edge - n + 1, n):
        t0 = f0 / rate
        enough = [len(fe.words_in(w, t0, n / rate)) >= rule.min_words for w in words]
        voice = tuple(voice_start(s, f0, f0 + n, rate, v) if ok else None for s, ok in zip(spans, enough))
        if voice == (None, None):
            unusable += 1
        else:
            cuts.append(Cut(shard, row, r["id"], f0, voice))
    return cuts, unusable


def scan(sets: list[datasets.Dataset], rule: WindowRule) -> tuple[list[Cut], dict]:
    """Every usable window of every two-sided call, and counts."""
    cuts, counts = [], {"calls": 0, "calls_one_sided": 0, "windows_no_assistant": 0}
    keep = ["id", "n_frames", "frame_rate", "other_ok", *(c for c, _ in fe.SIDES.values())]
    for k, ds in enumerate(sets):
        for i, r in enumerate(ds.select_columns(keep)):
            counts["calls"] += 1
            if not r["other_ok"]:
                counts["calls_one_sided"] += 1
                continue
            found, unusable = call_cuts(k, i, r, rule)
            cuts += found
            counts["windows_no_assistant"] += unusable
    return cuts, counts | {"windows": len(cuts)}


def window_row(table: pyarrow.Table, c: Cut, rule: WindowRule) -> dict:
    """The row of ``c``; with one usable side that side is the assistant and the row is never read swapped."""
    import numpy as np

    n_q, rate = table.column("n_codebooks")[c.row].as_py(), table.column("frame_rate")[c.row].as_py()
    n, v = round(rule.window_s * rate), round(rule.voice_s * rate)
    sides = list(fe.SIDES.values())
    if c.voice[0] is None:
        sides, voice = sides[::-1], c.voice[::-1]
    else:
        voice = c.voice
    out = {"id": f"{c.call}#{c.f0}", "call": c.call, "n_codebooks": n_q, "n_frames": n, "frame_rate": rate,
           "duration": n / rate, "other_ok": voice[1] is not None}  # fmt: skip
    for (words_col, codes_col), at, cols in zip(sides, voice, COLUMNS):
        codes = table.column(codes_col)[c.row].values.to_numpy(zero_copy_only=False).reshape(n_q, -1)
        usable = at is not None
        out[cols[1]] = np.ascontiguousarray(codes[:, c.f0 : c.f0 + n]).reshape(-1).tolist()
        out[cols[0]] = fe.words_in(table.column(words_col)[c.row].as_py(), c.f0 / rate, n / rate) if usable else []
        out[cols[2]] = [rule.prompt] if usable else []
        out[cols[3]] = np.ascontiguousarray(codes[:, at : at + v]).reshape(-1).tolist() if usable else []
        out[cols[4]] = v if usable else 0
    return out


def features(src: datasets.Features) -> datasets.Features:
    """The rows' features: the source corpus's for its own columns (``src``), plus prompt and voice per side."""
    from datasets import Features, Value

    feats = {"id": Value("string"), "call": Value("string")}
    feats |= {k: src[k] for k in ("n_codebooks", "n_frames", "frame_rate", "duration", "other_ok")}
    for words, codes, context, voice, voice_n in COLUMNS:
        feats |= {words: fe.word_feature(), codes: src[codes], context: [Value("string")], voice: src[codes],
                  voice_n: Value("int32")}  # fmt: skip
    return Features(feats)


class TwoSidedSftWindows(Job):
    """``n_rows`` windows drawn (seeded) over two-sided codes shards, in the supervised loader's row layout."""

    def __init__(self, *, shards: list[tk.Path], n_rows: int, rule: WindowRule):
        self.shards = shards
        self.n_rows = n_rows
        self.rule = rule
        self.out_dataset = self.output_path("dataset", directory=True)
        self.out_summary = self.output_path("summary.json")  # sink kind wl_data (result_notify)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        """Find every call's windows, draw, cut, save."""
        from datasets import Dataset, concatenate_datasets, load_from_disk

        sets = [load_from_disk(str(p.get())) for p in self.shards]
        cuts, counts = scan(sets, self.rule)
        if len(cuts) < self.n_rows:
            raise RuntimeError(f"{len(cuts)} usable windows, {self.n_rows} asked for")
        chosen = random.Random(self.rule.seed).sample(cuts, self.n_rows)
        chosen.sort(key=lambda c: (c.shard, c.row, c.f0))
        feats, parts = features(sets[0].features), []
        for i in range(0, len(chosen), 256):  # in parts: a row is 12,000 numbers a side as a Python list
            rows = [window_row(sets[c.shard].data.table, c, self.rule) for c in chosen[i : i + 256]]
            parts.append(Dataset.from_list(rows, features=feats))
        data = concatenate_datasets(parts)
        data.save_to_disk(self.out_dataset.get_path())
        hours = round(sum(data["duration"]) / 3600, 2)
        stats = {"shards": len(sets), **counts, "kept": len(data), "kept_both_sides": sum(data["other_ok"]),
                 "kept_calls": len(set(data["call"])), "audio_hours": hours}  # fmt: skip
        with open(self.out_summary.get_path(), "w") as f:
            json.dump(stats, f, indent=1)
        print(f"[sft-windows] kept {len(data)} of {len(cuts)} usable windows", flush=True)

"""Rows for the window-likelihood loss from HumDial Track 2's training clips: a recorded request and interjection.

A clip is one recording of sentences in turn, timed by its TextGrid; its recorded replies are not stored.
"""

from __future__ import annotations

import io
import itertools
import json
import re
from typing import ClassVar, TypedDict

from sisyphus import Job, Task, tk

from .interjections import CONTINUE, SPLITS, STOP

#: training category -> (label, kind): the five interruption kinds of the stop-window read-out, and backchannels
CATEGORIES = {
    "Follow-up Questions": (STOP, "ask"),
    "Negation or Dissatisfaction": (STOP, "deny"),
    "Repetition Requests": (STOP, "repeat"),
    "Topic Switching": (STOP, "shift"),
    "Silence or Termination": (STOP, "wait"),
    "User Real-time Backchannels": (CONTINUE, "backchannel"),
}
#: with ``side_speech``: a remark to another person, in the voice of the clip's own user
SIDE_CATEGORIES = {**CATEGORIES, "Third-party Speech": (CONTINUE, "side_talk")}
#: the range the level of an ``other_voice`` remark is lowered by, in dB
OTHER_VOICE_DB = (-15.0, 0.0)
#: sentences in a clip of each label
SENTENCES = {STOP: 4, CONTINUE: 3}
#: seconds kept around a sentence's times (the stop-window read-out's cut), and the fade at each cut
EDGE_S, FADE_S = 0.2, 0.01
_INTERVAL = re.compile(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "((?:[^"]|"")*)"')


class ClipRow(TypedDict, total=False):
    """One clip as stored: the columns ``InterjectionSource`` reads, and the clip's kind, stem and cut lengths."""

    id: str
    stem: str
    split: str
    label: str
    kind: str
    request: str
    interjection: str
    sr: int
    request_flac: bytes
    interjection_flac: bytes
    request_s: float
    interjection_s: float


def sentences(grid: str) -> list[tuple[float, float, str]]:
    """``(start s, end s, text)`` of a clip's sentences: the filled intervals of its TextGrid's first tier."""
    tier = re.split(r"item \[\d+\]:", grid)[1]
    found = ((float(a), float(b), t.replace('""', '"').strip()) for a, b, t in _INTERVAL.findall(tier))
    return [s for s in found if s[2]]


def cut(pcm, sr: int, start: float, end: float):
    """``pcm`` from ``start`` to ``end`` seconds with ``EDGE_S`` around it and a ``FADE_S`` fade at both cuts."""
    import numpy as np

    a, b = max(0, int((start - EDGE_S) * sr)), min(len(pcm), int((end + EDGE_S) * sr))
    out = np.array(pcm[a:b], dtype=np.float32)
    n = min(int(FADE_S * sr), len(out) // 2)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[len(out) - n :] *= ramp[::-1]
    return out


def clip_row(category: str, stem: str, grid: str, wav: bytes) -> ClipRow | str:
    """The row of one clip, or the reason it is not kept."""
    import soundfile as sf

    label, kind = SIDE_CATEGORIES[category]
    said = sentences(grid)
    if len(said) != SENTENCES[label]:
        return "sentence_count"
    if any(b[0] - a[1] < 2 * EDGE_S for a, b in itertools.pairwise(said)):
        return "sentences_too_close"
    pcm, sr = sf.read(io.BytesIO(wav), dtype="float32", always_2d=True)
    if pcm.shape[1] != 1:
        return "channels"
    request, _reply, interjection = said[:3]
    row: ClipRow = {"id": f"{kind}_{stem}", "stem": stem, "label": label, "kind": kind, "request": request[2],
           "interjection": interjection[2], "sr": sr}  # fmt: skip
    for part, (start, end, _text) in (("request", request), ("interjection", interjection)):
        buf, clip = io.BytesIO(), cut(pcm[:, 0], sr, start, end)
        sf.write(buf, clip, sr, format="FLAC")
        row |= {f"{part}_flac": buf.getvalue(), f"{part}_s": round(len(clip) / sr, 3)}
    return row


def read_rows(zip_path: str, language: str, categories: dict = CATEGORIES, log=print) -> tuple[list[ClipRow], dict]:
    """``(rows, drops by reason)`` of the ``language`` training clips in ``categories``, kinds interleaved."""
    import zipfile
    from collections import Counter

    rows, drops = [], Counter()
    with zipfile.ZipFile(zip_path) as z:
        grids = sorted(n for n in z.namelist() if f"-train-{language}/" in n and n.endswith(".TextGrid"))
        for category in categories:
            mine = [n for n in grids if n.split("/")[-2] == category]
            if not mine:
                raise RuntimeError(f"{zip_path}: no {language} training clip of {category!r}")
            for name in mine:
                stem = name.rsplit("/", 1)[1][: -len(".TextGrid")]
                grid = z.read(name).decode("utf-8")
                row = clip_row(category, stem, grid, z.read(name[: -len(".TextGrid")] + ".wav"))
                if isinstance(row, str):
                    drops[row] += 1
                else:
                    rows.append(row)
            log(f"[humdial-rows] {category}: {len(mine)} clips read, drops so far {dict(drops)}", flush=True)
    rows.sort(key=lambda r: (r["stem"], r["kind"]))
    return rows, dict(drops)


def split_rows(rows: list[ClipRow], n_dev: int) -> list[ClipRow]:
    """``rows`` with a ``split``: the last ``n_dev`` clips of every kind are dev, the others train."""
    by_kind: dict = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append(r["id"])
    dev = {i for ids in by_kind.values() for i in ids[len(ids) - n_dev :]}
    return [{**r, "split": SPLITS[r["id"] in dev]} for r in rows]


def speaker(row: ClipRow) -> str:
    """The recorded user of a clip: the first number of its stem."""
    return row["stem"].split("_")[0]


def other_voice_rows(rows: list[ClipRow]) -> list[ClipRow]:
    """Every side-talk row of a split with the remark of another speaker in it, lowered by ``OTHER_VOICE_DB``."""
    import numpy as np
    import soundfile as sf

    out = []
    for split in SPLITS:
        mine = [r for r in rows if (r["split"], r["kind"]) == (split, "side_talk")]
        for i, r in enumerate(mine):
            half = i + len(mine) // 2
            others = (mine[(half + k) % len(mine)] for k in range(len(mine)))
            other = next((o for o in others if speaker(o) != speaker(r)), None)
            if other is None:
                raise RuntimeError(f"other_voice_rows: one speaker in the {split} split's side talk")
            pcm, sr = sf.read(io.BytesIO(other["interjection_flac"]), dtype="float32")
            gain = 10 ** (np.random.default_rng([4127, len(out)]).uniform(*OTHER_VOICE_DB) / 20)
            buf = io.BytesIO()
            sf.write(buf, pcm * np.float32(gain), sr, format="FLAC")
            out.append({**r, "id": f"other_voice_{r['stem']}_by_{other['stem']}", "kind": "other_voice",
                        "interjection": other["interjection"], "interjection_flac": buf.getvalue(),
                        "interjection_s": other["interjection_s"]})  # fmt: skip
    return out


def sha256_of(path: str) -> str:
    """The sha256 of the file at ``path``."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


class HumDialTrack2Rows(Job):
    """Interjection rows of the training clips in the organisers' zip (``sha256``); ``n_dev`` dev clips a kind."""

    __sis_hash_exclude__: ClassVar[dict] = {"side_speech": False}

    def __init__(self, *, data_zip: tk.Path, sha256: str, n_dev: int, language: str = "en",
                 max_drop_share: float = 0.05, side_speech: bool = False):  # fmt: skip
        self.data_zip = data_zip
        self.sha256 = sha256
        self.n_dev = n_dev
        self.language = language
        self.max_drop_share = max_drop_share
        self.side_speech = side_speech  # also remarks to another person, in the user's and in another voice
        self.out_hf = self.output_path("out_hf", directory=True)
        self.out_summary = self.output_path("summary.json")  # sink kind wl_data (result_notify)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        """Check the zip, read its clips, cut, split, save."""
        from collections import Counter, defaultdict

        import numpy as np
        from datasets import Dataset

        path = self.data_zip.get_path()
        print(f"[humdial-rows] start: {path}", flush=True)
        if (found := sha256_of(path)) != self.sha256:
            raise RuntimeError(f"HumDialTrack2Rows: {path} has sha256 {found}, not {self.sha256}")
        rows, drops = read_rows(path, self.language, SIDE_CATEGORIES if self.side_speech else CATEGORIES)
        kept = split_rows(rows, self.n_dev)
        if self.side_speech:
            kept = sorted(kept + other_voice_rows(kept), key=lambda r: (r["stem"], r["kind"]))
        Dataset.from_list(kept).save_to_disk(self.out_hf.get_path())
        seconds = defaultdict(list)
        for k in kept:
            seconds[k["kind"]].append(k["interjection_s"])
            seconds["request"].append(k["request_s"])
        items = len(rows) + sum(drops.values())
        with open(self.out_summary.get_path(), "w") as f:
            json.dump({
                "items": items, "kept": len(kept), "drops": drops,
                "by_split": {s: dict(sorted(Counter(f"{k['label']}/{k['kind']}" for k in kept if k["split"] == s)
                                            .items())) for s in SPLITS},
                "seconds_10_50_90": {k: [round(float(x), 2) for x in np.percentile(v, (10, 50, 90))]
                                     for k, v in sorted(seconds.items())},
                "audio_hours": round(sum(k["request_s"] + k["interjection_s"] for k in kept) / 3600, 3),
            }, f, indent=1)  # fmt: skip
        print(f"[humdial-rows] kept {len(rows)} / {items} clips, {len(kept)} rows, drops {drops}", flush=True)
        if items - len(rows) > self.max_drop_share * items:
            raise RuntimeError(f"HumDialTrack2Rows: {drops} of {items} clips dropped")

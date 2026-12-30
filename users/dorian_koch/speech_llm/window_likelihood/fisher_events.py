"""Real stop / keep-talking / pause events of two-sided recordings as training windows, the talker as the assistant.

Events: the timing rules of arXiv 2606.11167 (``rl.legacy.data.fisher_segments``), read from the talker's side.
``continue``: the partner only makes short sounds over a long turn; ``stop``: the partner starts before it ends;
``pause``: the partner pauses inside a long turn of its own and the talker says nothing.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import random
import zlib
from typing import TYPE_CHECKING, ClassVar, TypedDict

from sisyphus import Job, Task, tk

from ..common import speech_llm_src
from .interjections import CONTINUE, SPLITS, STOP

if TYPE_CHECKING:
    import datasets
    import pyarrow

#: a stored side: its words column and its codes column
SIDES = {"assistant": ("alignments", "codes_assistant"), "user": ("alignments_other", "codes_user")}
#: a cut-in: the talker's turn ends within this many seconds after the partner starts
CUT_IN_STOP_S = 1.0
#: a pause row's label: the talker is the listener, silent through the partner's turn
PAUSE = "pause"
#: a pause counts when the partner's turn goes on this long after it starts: the 2 s window and a stop block
PAUSE_HOLD_S = 3.0
#: a shorter gap between words is speech rhythm, not a pause (the rules' own floor is 0.2 s; median found: 0.32 s)
PAUSE_MIN_S = 0.5
#: a window's frame columns and the event's time each one holds
FRAME_COLUMNS = {"event_frame": "onset", "partner_end_frame": "partner_end", "talker_end_frame": "talker_end"}


class Window(TypedDict):
    """One stored row: an event's window, frames counted from its start, the talker as the assistant."""

    id: str
    call: str
    split: str
    label: str
    talker: str
    event_frame: int
    partner_end_frame: int
    talker_end_frame: int
    n_codebooks: int
    n_frames: int
    frame_rate: float
    duration: float
    other_ok: bool
    codes_assistant: list[int]
    codes_user: list[int]
    alignments: list[dict]
    alignments_other: list[dict]


@dataclasses.dataclass(frozen=True)
class WindowSpec:
    """Which events become windows: the draw, the window around an event, the ``stop`` rule."""

    seed: int = 1
    before_s: float = 30.0
    after_s: float = 8.0
    #: at most this many events of a label from one call
    per_call: int = 2
    #: "published": every ``stop`` event the rules find; "cut_in": only a cut-in (``Event.cut_in``)
    stop_rule: str = "published"

    def __post_init__(self):
        assert self.stop_rule in ("published", "cut_in"), self.stop_rule


def utterances(words: list, gap: float = 1.0) -> list[tuple]:
    """One speaker's words joined across silences up to ``gap`` s (the rules' utterance boundary)."""
    runs, cur = [], []
    for w in words:
        if cur and w["start"] - cur[-1]["end"] > gap:
            runs.append(cur)
            cur = []
        cur.append(w)
    runs += [cur] if cur else []
    return [(r[0]["start"], r[-1]["end"], " ".join(w["text"] for w in r)) for r in runs]


@dataclasses.dataclass(frozen=True)
class Event:
    """One event, in seconds of its call; from ``call`` on: where it is stored and the window's frames ``[f0, f1)``."""

    label: str
    talker: str
    onset: float
    partner_end: float
    #: a pause: the end of the partner's turn, up to which the talker stays silent
    talker_end: float
    #: the partner starts inside a sentence of the talker (the talker's last word before it does not end one)
    mid_sentence: bool = True
    call: str = ""
    split: str = ""
    shard: int = -1
    row: int = -1
    f0: int = 0
    f1: int = 0

    @property
    def cut_in(self) -> bool:
        """The talker is cut off: in mid-sentence when the partner starts, and done soon after."""
        return self.mid_sentence and self.talker_end - self.onset <= CUT_IN_STOP_S


@functools.lru_cache(maxsize=None)
def _rules():
    """The module of the timing rules."""
    import sys

    sys.path.insert(0, speech_llm_src())  # a worker has left the setup root: recipe/ no longer resolves
    from speech_llm.full_duplex.common.rl.legacy.data import fisher_segments

    return fisher_segments


def mid_sentence(words: list, at: float) -> bool:
    """Whether the speaker's last word before ``at`` s leaves a sentence open; no word before it: no."""
    before = [w["text"] for w in words if w["start"] < at]
    return bool(before) and not before[-1].endswith((".", "?", "!"))


def speech_spans(words: list, a: float, b: float) -> list[tuple[float, float]]:
    """One speaker's speech inside ``[a, b]`` s from word timings, joined across gaps under ``PAUSE_MIN_S``."""
    spans: list[tuple[float, float]] = []
    for w in words:
        if not (a <= w["start"] and w["end"] <= b):
            continue
        if spans and w["start"] - spans[-1][1] < PAUSE_MIN_S:
            spans[-1] = (spans[-1][0], w["end"])
        else:
            spans.append((w["start"], w["end"]))
    return spans


def call_events(words: dict) -> list[Event]:
    """The events of one call (``words`` per stored side), each speaker once as the talker."""
    rules, out = _rules(), []
    room = 3.0  # a kept sound has this much of the talker's turn before and after its start
    for me, you in (("assistant", "user"), ("user", "assistant")):
        turns = [rules.Turn("agent", *u) for u in utterances(words[me])]
        turns += [rules.Turn("user", *u) for u in utterances(words[you])]
        merged = rules.coalesce_same_speaker(turns)
        # the rules' model is "agent"; the pause axis reads the partner's word timings as its voice activity
        for seg in rules.axis_segments_from_turns(turns, functools.partial(speech_spans, words[you])):
            k = next((i for i, t in enumerate(merged) if t.speaker == "user" and t.end == seg.t1), None)
            if seg.axis == "backchannel":  # the talker is the rules' user: the long turn the sounds fall into
                held = merged[k]
                lo, hi = held.start + room, held.end - room
                sounds = [t for t in merged if t.speaker == "agent" and lo <= t.start <= hi and t.end > held.start]
                if sounds:
                    out.append(Event(CONTINUE, you, sounds[0].start, sounds[0].end, held.end))
            elif seg.axis == "interruption":  # the talker is the rules' agent, cut into by the user's next turn
                cut, held = merged[k], merged[k - 1]
                out.append(Event(STOP, me, cut.start, cut.end, held.end, mid_sentence(words[me], cut.start)))
            elif seg.axis == "pause":  # the talker is the rules' agent: no word of its own in the user's turn
                at = seg.t0 + seg.response_origin_s
                back = min(w["start"] for w in words[you] if w["start"] > at)
                if seg.t1 - at >= PAUSE_HOLD_S:
                    out.append(Event(PAUSE, me, at, back, seg.t1))
    return out


def split_of(call: str, seed: int) -> str:
    """The split of every event of ``call``."""
    return SPLITS[1] if zlib.crc32(f"{seed}/{call}".encode()) % 10 < 1 else SPLITS[0]  # 1 call in 10 is dev


def span(onset: float, rate: float, n_frames: int, before: int, after: int) -> tuple[int, int] | None:
    """The window's frames ``[f0, f1)`` around an event that starts at ``onset`` s; None when the call has no room."""
    f = round(onset * rate)
    return (f - before, f + after) if f - before >= 0 and f + after <= n_frames else None


def scan(sets: list[datasets.Dataset], spec: WindowSpec, labels: tuple[str, ...]) -> tuple[list[Event], dict]:
    """Every event of ``labels`` that the ``stop`` rule keeps and that has room for a window, and the counts."""
    from collections import Counter

    found, no_room, events, calls, not_cut_in = Counter(), Counter(), [], 0, 0
    cols = ["id", "n_frames", "frame_rate", "other_ok", *(c for c, _ in SIDES.values())]
    for shard, ds in enumerate(sets):
        row = -1
        for batch in ds.data.table.select(cols).to_batches(64):
            for r in batch.to_pylist():
                row += 1
                if not r["other_ok"]:
                    continue
                calls += 1
                before, after = round(spec.before_s * r["frame_rate"]), round(spec.after_s * r["frame_rate"])
                for e in call_events({s: r[c] for s, (c, _) in SIDES.items()}):
                    if e.label not in labels:
                        continue
                    found[e.label] += 1
                    if e.label == STOP and spec.stop_rule == "cut_in" and not e.cut_in:
                        not_cut_in += 1
                        continue
                    fr = span(e.onset, r["frame_rate"], r["n_frames"], before, after)
                    if fr is None:
                        no_room[e.label] += 1
                        continue
                    where = {"call": r["id"], "split": split_of(r["id"], spec.seed), "shard": shard, "row": row}
                    events.append(dataclasses.replace(e, **where, f0=fr[0], f1=fr[1]))
        print(f"[fisher-events] {shard + 1}/{len(sets)} shards, {calls} calls, {len(events)} events", flush=True)
    counts = {"calls": calls, "events_found": dict(found), "stop_not_a_cut_in": not_cut_in}
    return events, {**counts, "no_room_for_a_window": dict(no_room)}


def pick(events: list[Event], n: dict, spec: WindowSpec, labels: tuple[str, ...]) -> list[Event]:
    """A seeded draw of ``n[split]`` events, as many of each label, at most ``spec.per_call`` of a label per call."""
    events = sorted(events, key=lambda e: (e.call, e.talker, e.onset, e.label))
    random.Random(spec.seed).shuffle(events)
    want = {(s, lab): n[s] // len(labels) for s in n for lab in labels}
    taken, used = [], {}
    for e in events:
        key, call = (e.split, e.label), (e.call, e.label)
        if want[key] > 0 and used.get(call, 0) < spec.per_call:
            want[key] -= 1
            used[call] = used.get(call, 0) + 1
            taken.append(e)
    if any(want.values()):
        short = [k for k, v in want.items() if v]
        raise RuntimeError(f"FisherEventWindows: events missing per (split, label): {short}")
    return taken


def words_in(words: list, t0: float, dur: float) -> list[dict]:
    """The words that start in ``[t0, t0 + dur)`` s, times from ``t0``, ends clipped to the window."""
    return [{"text": w["text"], "start": round(w["start"] - t0, 3), "end": round(min(w["end"] - t0, dur), 3)}
            for w in words if t0 <= w["start"] < t0 + dur]  # fmt: skip


def window_row(table: pyarrow.Table, e: Event) -> Window:
    """The window of ``e``: its frames of both channels and their words, the talker as the assistant."""
    import numpy as np

    partner = next(s for s in SIDES if s != e.talker)
    n_q, rate = table.column("n_codebooks")[e.row].as_py(), table.column("frame_rate")[e.row].as_py()
    t0, dur, out = e.f0 / rate, (e.f1 - e.f0) / rate, {}
    for side, (words_col, codes_col) in ((e.talker, SIDES["assistant"]), (partner, SIDES["user"])):
        codes = table.column(SIDES[side][1])[e.row].values.to_numpy(zero_copy_only=False).reshape(n_q, -1)
        out[codes_col] = np.ascontiguousarray(codes[:, e.f0 : e.f1]).reshape(-1).tolist()
        out[words_col] = words_in(table.column(SIDES[side][0])[e.row].as_py(), t0, dur)
    frames = {k: round(getattr(e, v) * rate) - e.f0 for k, v in FRAME_COLUMNS.items()}
    return {"id": f"{e.call}#{e.talker}#{e.onset:.2f}", "call": e.call, "split": e.split, "label": e.label,
            "talker": e.talker, **frames, "n_codebooks": n_q, "n_frames": e.f1 - e.f0, "frame_rate": rate,
            "duration": dur, "other_ok": True, **out}  # fmt: skip


def word_feature() -> list:
    """The feature of a words column."""
    from datasets import Value

    return [{"text": Value("string"), "start": Value("float64"), "end": Value("float64")}]


def features(src: datasets.Features) -> datasets.Features:
    """The windows' features: the source corpus's for its own columns (``src``), plus the event's."""
    from datasets import Features, Value

    feats = {k: Value("string") for k in ("id", "call", "split", "label", "talker")}
    feats |= {k: Value("int64") for k in FRAME_COLUMNS}
    feats |= {k: src[k] for k in ("n_codebooks", "n_frames", "frame_rate", "duration", "other_ok")}
    return Features(feats | {c: src[c] for _, c in SIDES.values()} | {c: word_feature() for c, _ in SIDES.values()})


def summary(rows: list[Window], labels: tuple[str, ...]) -> dict:
    """What was kept: counts per split and label, calls used, and how long the partner and a cut-off talker go on."""
    from collections import Counter

    import numpy as np

    def seconds(col: str, label: str) -> list:
        v = [(r[col] - r["event_frame"]) / r["frame_rate"] for r in rows if r["label"] == label]
        return [round(float(x), 2) for x in np.percentile(v, (10, 50, 90))]

    # a pause row: how long the partner's turn goes on after the pause starts
    pause = {"pause_turn_goes_on_seconds_10_50_90": seconds("talker_end_frame", PAUSE)} if PAUSE in labels else {}
    return {
        "kept": {s: dict(Counter(r["label"] for r in rows if r["split"] == s)) for s in SPLITS},
        "calls_used": {s: len({r["call"] for r in rows if r["split"] == s}) for s in SPLITS},
        "partner_seconds_10_50_90": {lab: seconds("partner_end_frame", lab) for lab in labels},
        "stop_talker_goes_on_seconds_10_50_90": seconds("talker_end_frame", STOP),
        "window_seconds": rows[0]["duration"], "event_frame": rows[0]["event_frame"],
        "audio_hours": round(sum(r["duration"] for r in rows) / 3600, 2), **pause,
    }  # fmt: skip


class FisherEventWindows(Job):
    """``n_train`` + ``n_dev`` windows around events of two-sided codes shards, as many per label, split by call."""

    __sis_hash_exclude__: ClassVar[dict] = {"labels": (CONTINUE, STOP)}

    def __init__(self, *, shards: list[tk.Path], n_train: int, n_dev: int,
                 spec: WindowSpec = WindowSpec(), labels: tuple[str, ...] = (CONTINUE, STOP)):  # noqa: B008  # fmt: skip
        assert set(labels) <= {CONTINUE, STOP, PAUSE} and STOP in labels, labels
        k = len(labels)
        assert n_train % k == 0 and n_dev % k == 0, f"as many per label: sizes {n_train}, {n_dev} for {k} labels"
        self.shards = shards
        self.n_train = n_train
        self.n_dev = n_dev
        self.spec = spec
        self.labels = tuple(labels)
        self.out_hf = self.output_path("out_hf", directory=True)
        self.out_summary = self.output_path("summary.json")  # sink kind wl_data (result_notify)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        """Find every call's events, draw, cut the windows, save."""
        from datasets import Dataset, load_from_disk

        sets = [load_from_disk(str(p.get())) for p in self.shards]
        events, counts = scan(sets, self.spec, self.labels)
        chosen = pick(events, dict(zip(SPLITS, (self.n_train, self.n_dev))), self.spec, self.labels)
        rows = [window_row(sets[e.shard].data.table, e) for e in chosen]
        Dataset.from_list(rows, features=features(sets[0].features)).save_to_disk(self.out_hf.get_path())
        with open(self.out_summary.get_path(), "w") as f:
            stats = {"shards": len(sets), "stop_rule": self.spec.stop_rule, **counts, **summary(rows, self.labels)}
            json.dump(stats, f, indent=1)
        print(f"[fisher-events] kept {len(rows)} of {len(events)} events with room", flush=True)

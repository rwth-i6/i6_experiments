"""Guard of ``window_likelihood.fisher_events``: the events of built calls, the drawn windows, the corpus reader.

Run from the setup root: CUDA_HOME=/usr .venv/bin/python <this file> [--mutant M]; mutants in ``guards_manifest.json``.
"""

import argparse
import contextlib
import json
import logging
import os
import sys
import tempfile
from unittest import mock

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402
from datasets import Dataset, Features, LargeList, Value, load_from_disk  # noqa: E402
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.tests import _guardlib as gl  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.window_likelihood import fisher_events as fe  # noqa: E402
from speech_llm.full_duplex.common.training.train_data_common import decode_codes_row  # noqa: E402

MUTANTS = {
    "talker_is_partner": (fe, "call_events", "Event(STOP, me,", "Event(STOP, you,"),
    "any_sound": (fe, "call_events", "lo, hi = held.start + room, held.end - room", "lo, hi = 0.0, 1e9"),
    "window_past_the_call": (fe, "span", "f - before >= 0 and f + after <= n_frames", "f + after <= n_frames"),
    "channels_as_stored": (fe, "window_row", "((e.talker, SIDES[\"assistant\"]), (partner, SIDES[\"user\"]))",
                           "((\"assistant\", SIDES[\"assistant\"]), (\"user\", SIDES[\"user\"]))"),
    "split_by_event": (fe, "scan", 'split_of(r["id"], spec.seed)', "split_of(str(len(events)), spec.seed)"),
    "any_stop_is_a_cut_in": (fe, "scan", 'spec.stop_rule == "cut_in" and not e.cut_in', "False"),
    "sentence_end_ignored": (fe, "mid_sentence", 'not before[-1].endswith((".", "?", "!"))', "True"),
    "pause_talker_is_partner": (fe, "call_events", "Event(PAUSE, me,", "Event(PAUSE, you,"),
    "pause_in_a_turn_that_ends": (fe, "call_events", "if seg.t1 - at >= PAUSE_HOLD_S:", "if True:"),
    "any_gap_is_a_pause": (fe, "speech_spans", "< PAUSE_MIN_S", "< 0.0"),
    "other_labels_drawn": (fe, "scan", "if e.label not in labels:", "if False:"),
    "stop_reads_voice_activity": (fe, "call_events", 'elif seg.axis == "interruption":',
                                  'elif seg.axis == "interruption" and speech_spans(words[you], seg.t0, seg.t1):'),
}  # fmt: skip
RATE, N_Q, DUR = 12.5, 8, 80.0
BEFORE_S, AFTER_S = 30.0, 8.0


def _talk(a: float, b: float, word: str) -> list[dict]:
    """Words of 0.25 s every 0.3 s from ``a`` to ``b`` s."""
    return [{"text": word, "start": round(t, 2), "end": round(t + 0.25, 2)} for t in np.arange(a, b - 0.25, 0.3)]


def _call(i: int, kind: str) -> dict:
    """One built call; speaker X is the stored assistant side of even calls, the user side of odd ones."""
    if kind == "keep":  # X talks 10-60 s, Y says one short sound at 45 s
        x, y = _talk(10, 60, "x"), [{"text": "yeah", "start": 45.0, "end": 45.4}]
    elif kind == "keep_early":  # the only sound is 1 s into X's turn: no room before it
        x, y = _talk(10, 60, "x"), [{"text": "yeah", "start": 11.0, "end": 11.4}]
    elif kind == "stop":  # Y 32-36, X 36.5-44, Y cuts in at 43 and talks to 48, X again 48.5-52
        x, y = _talk(36.5, 44, "x") + _talk(48.5, 52, "x"), _talk(32, 36, "y") + _talk(43, 48, "y")
    elif kind == "stop_sentence_end":  # the same exchange, but X's last word before the cut-in ends a sentence
        x, y = _talk(36.5, 44, "x") + _talk(48.5, 52, "x"), _talk(32, 36, "y") + _talk(43, 48, "y")
        max((w for w in x if w["start"] < 43.0), key=lambda w: w["start"])["text"] = "x."
    elif kind == "stop_talks_on":  # X goes on for 3.5 s after the cut-in
        x, y = _talk(36.5, 46.5, "x") + _talk(48.5, 52, "x"), _talk(32, 36, "y") + _talk(43, 48, "y")
    elif kind == "stop_start":  # the same exchange 20 s earlier: no 30 s before the cut-in
        x, y = _talk(16.5, 24, "x") + _talk(28.5, 32, "x"), _talk(12, 16, "y") + _talk(23, 28, "y")
    elif kind == "pause":  # Y talks 30-44 s with a pause of 0.75 s from 33.85 s; X says nothing
        x, y = [], _talk(30, 34, "y") + _talk(34.6, 44, "y")
    elif kind == "pause_short_gap":  # the same turn with a gap of 0.35 s: speech rhythm
        x, y = [], _talk(30, 34, "y") + _talk(34.2, 44, "y")
    elif kind == "pause_turn_ends":  # the turn ends 2.8 s after the pause starts
        x, y = [], _talk(30, 34, "y") + _talk(34.6, 36.7, "y")
    elif kind == "pause_talked_over":  # X makes a sound 1 s into the turn
        x, y = [{"text": "yeah", "start": 31.0, "end": 31.4}], _talk(30, 34, "y") + _talk(34.6, 44, "y")
    else:  # short turns only
        x, y = _talk(10, 12, "x"), _talk(13, 15, "y")
    n = round(DUR * RATE)
    cx = (np.arange(n)[None] + 7 * np.arange(N_Q)[:, None]) % 1000
    cy = cx + 1000
    a_words, u_words, a_codes, u_codes = (x, y, cx, cy) if i % 2 == 0 else (y, x, cy, cx)
    return {"id": f"c{i:03d}_{kind}", "n_codebooks": N_Q, "n_frames": n, "frame_rate": RATE, "duration": DUR,
            "codes_assistant": a_codes.reshape(-1).tolist(), "codes_user": u_codes.reshape(-1).tolist(),
            "alignments": a_words, "alignments_other": u_words, "other_ok": kind != "one_sided"}  # fmt: skip


def _shards(tmp: str) -> list[str]:
    """Two shards: 40 keep and 40 stop calls, and one of each call that must give no window."""
    kinds = ["keep", "stop"] * 40 + ["keep_early", "stop_start", "none", "one_sided"]
    kinds += ["stop_sentence_end", "stop_talks_on"]
    kinds += ["pause"] * 40 + ["pause_short_gap", "pause_turn_ends", "pause_talked_over"]
    rows = [_call(i, k) for i, k in enumerate(kinds)]
    feats = Features({
        "id": Value("string"), "n_codebooks": Value("int32"), "n_frames": Value("int64"),
        "frame_rate": Value("float64"), "duration": Value("float64"), "other_ok": Value("bool"),
        "codes_assistant": LargeList(Value("int16")), "codes_user": LargeList(Value("int16")),
        "alignments": fe.word_feature(), "alignments_other": fe.word_feature(),
    })  # fmt: skip
    paths = []
    for k in range(2):
        paths.append(os.path.join(tmp, f"shard{k}"))
        Dataset.from_list(rows[k::2], features=feats).save_to_disk(paths[-1])
    return paths


def check_events() -> None:
    """One event per built call, with the talker on the side that holds speaker X."""

    def events(i, kind):
        r = _call(i, kind)
        return fe.call_events({"assistant": r["alignments"], "user": r["alignments_other"]})

    for i, x_side in ((0, "assistant"), (1, "user")):
        (e,) = events(i, "keep")
        assert (e.label, e.talker, e.onset, e.partner_end) == (fe.CONTINUE, x_side, 45.0, 45.4), e
        (e,) = events(i, "stop")
        assert (e.label, e.talker, e.onset) == (fe.STOP, x_side, 43.0) and 43.5 < e.talker_end < 44, e
        assert e.cut_in and e.mid_sentence, e
        assert events(i, "keep_early") == [] and events(i, "none") == [], "a sound with no room, or short turns"
        (ended,), (on,) = events(i, "stop_sentence_end"), events(i, "stop_talks_on")
        assert not fe.mid_sentence(_talk(43, 48, "x"), 43.0), "a talker with no word before the cut-in"
        assert not ended.mid_sentence and not ended.cut_in, "a cut-in after a finished sentence"
        assert on.mid_sentence and on.talker_end - on.onset > 3 and not on.cut_in, "a talker who goes on is cut off"
        (p,) = events(i, "pause")
        at = np.round([p.onset, p.partner_end, p.talker_end], 6).tolist()
        assert (p.label, p.talker, at) == (fe.PAUSE, x_side, [33.85, 34.6, 43.85]), p
        for kind in ("pause_short_gap", "pause_turn_ends", "pause_talked_over"):
            assert events(i, kind) == [], f"{kind}: an event"
    kinds = ("keep", "stop", "keep_early", "none", "stop_sentence_end", "stop_talks_on", "pause")
    now = {(i, kind): [e for e in events(i, kind) if e.label != fe.PAUSE] for i in (0, 1) for kind in kinds}
    with mock.patch.object(fe, "speech_spans", lambda words, a, b: []):  # no voice activity: as before pause rows
        old = {key: events(*key) for key in now}
    assert now == old, "the pause rows' voice activity changed a stop or keep-talking event"
    print("[1] one event per built call, the talker on the right side, none without room ok")


def _job(tmp: str, shards: list[str], name: str, *, n_train: int, n_dev: int, labels: tuple = (), **spec):
    kw = {"spec": fe.WindowSpec(before_s=BEFORE_S, after_s=AFTER_S, **spec), **({"labels": labels} if labels else {})}
    job = fe.FisherEventWindows(shards=[tk.Path(p) for p in shards], n_train=n_train, n_dev=n_dev, **kw)
    job.shards = [gl.FakePath(p) for p in shards]
    job.out_hf, job.out_summary = gl.FakePath(os.path.join(tmp, name)), gl.FakePath(os.path.join(tmp, name + ".json"))
    return job


def check_windows(tmp: str, shards: list[str]) -> None:
    """The job on the built shards: counts, split by call, the talker as the assistant, the event's frame."""
    _job(tmp, shards, "data", n_train=40, n_dev=4, per_call=1).run()
    ds = load_from_disk(os.path.join(tmp, "data"))
    rows, before = list(ds), round(BEFORE_S * RATE)
    with open(os.path.join(tmp, "data.json")) as f:
        summary = json.load(f)
    assert summary["kept"] == {"train": {fe.CONTINUE: 20, fe.STOP: 20}, "dev": {fe.CONTINUE: 2, fe.STOP: 2}}, summary
    assert summary["events_found"] == {fe.CONTINUE: 40, fe.STOP: 43}, summary["events_found"]
    assert summary["no_room_for_a_window"] == {fe.STOP: 1} and summary["calls"] == 128, summary
    assert summary["stop_not_a_cut_in"] == 0 and summary["stop_rule"] == "published", summary
    calls = {s: {r["call"] for r in rows if r["split"] == s} for s in fe.SPLITS}
    assert not calls["train"] & calls["dev"] and len({r["id"] for r in rows}) == len(rows), "a call in both splits"
    assert all(fe.split_of(r["call"], 1) == r["split"] for r in rows), "the split is not the call's"
    n = round((BEFORE_S + AFTER_S) * RATE)
    for i, r in enumerate(rows):
        own, heard, _rate, words = decode_codes_row(ds.data.table, i)  # the corpus reader of the trainers
        f0 = round((45.0 if r["label"] == fe.CONTINUE else 43.0) * RATE) - before
        assert own.shape == heard.shape == (N_Q, n) and r["event_frame"] == before and r["n_frames"] == n, r["id"]
        assert int(own[0, 0]) == f0 % 1000 and int(heard[0, 0]) == f0 % 1000 + 1000, "the talker is not the assistant"
        assert all(w["text"] in ("x", "x.") for w in words) and {w["text"] for w in r["alignments_other"]} <= {
            "y",
            "yeah",
        }
        first = min(w["start"] for w in r["alignments_other"] if w["start"] >= BEFORE_S - 0.05)
        assert abs(first - BEFORE_S) < 0.05, f"the partner does not start at the event frame: {first}"
        if r["call"].endswith("_stop"):
            assert 0 < r["talker_end_frame"] - before <= round(1.0 * RATE), r
    _job(tmp, shards, "again", n_train=40, n_dev=4, per_call=1).run()
    assert rows == list(load_from_disk(os.path.join(tmp, "again"))), "two runs differ"
    gl.expect_fail(_job(tmp, shards, "many", n_train=400, n_dev=4, per_call=1).run, "events missing")
    try:
        _job(tmp, shards, "odd", n_train=3, n_dev=2)
    except AssertionError as e:
        assert "as many per label" in str(e), e
    else:
        raise AssertionError("an odd size, which cannot be half per label, was accepted")
    print(f"[2] {len(rows)} windows: half per label, split by call, talker as assistant, event at frame {before} ok")


def check_cut_ins(tmp: str, shards: list[str]) -> None:
    """The tightened stop rule: a finished sentence or a talker who goes on is no stop example."""
    _job(tmp, shards, "cut", n_train=40, n_dev=4, per_call=1, stop_rule="cut_in").run()
    rows = list(load_from_disk(os.path.join(tmp, "cut")))
    with open(os.path.join(tmp, "cut.json")) as f:
        summary = json.load(f)
    assert summary["stop_not_a_cut_in"] == 2 and summary["events_found"][fe.STOP] == 43, summary
    assert summary["kept"] == {"train": {fe.CONTINUE: 20, fe.STOP: 20}, "dev": {fe.CONTINUE: 2, fe.STOP: 2}}, summary
    stops = [r for r in rows if r["label"] == fe.STOP]
    assert all(r["call"].endswith("_stop") for r in stops), sorted({r["call"] for r in stops})
    assert all(r["talker_end_frame"] - r["event_frame"] <= round(fe.CUT_IN_STOP_S * RATE) for r in stops)
    print(f"[3] cut-ins only: 2 of 43 stop events left out, {len(stops)} stop windows ok")


def check_pauses(tmp: str, shards: list[str]) -> None:
    """A third label: as many rows of each, the silent listener as the assistant, the pause at the event frame."""
    labels, before = (fe.CONTINUE, fe.STOP, fe.PAUSE), round(BEFORE_S * RATE)
    job = _job(tmp, shards, "pause", n_train=60, n_dev=6, per_call=1, labels=labels)
    job.run()
    rows = list(load_from_disk(os.path.join(tmp, "pause")))
    with open(os.path.join(tmp, "pause.json")) as f:
        summary = json.load(f)
    assert summary["kept"] == {"train": dict.fromkeys(labels, 20), "dev": dict.fromkeys(labels, 2)}, summary["kept"]
    assert summary["events_found"] == {fe.CONTINUE: 40, fe.STOP: 43, fe.PAUSE: 40}, summary["events_found"]
    assert summary["pause_turn_goes_on_seconds_10_50_90"][1] == 10.0, summary
    pauses = [r for r in rows if r["label"] == fe.PAUSE]
    for r in pauses:
        heard = r["alignments_other"]
        last = max(w["end"] for w in heard if w["start"] < BEFORE_S)
        gap = min(w["start"] for w in heard if w["start"] > BEFORE_S) - last
        assert r["alignments"] == [] and r["call"].endswith("_pause"), f"{r['id']}: the listener says a word"
        assert r["event_frame"] == before and abs(last - BEFORE_S) < 0.05 and abs(gap - 0.75) < 0.01, (last, gap)
        assert r["partner_end_frame"] - before in (9, 10) and r["talker_end_frame"] - before == 125, r["id"]
    plain = _job(tmp, shards, "h1", n_train=60, n_dev=6)
    named = _job(tmp, shards, "h2", n_train=60, n_dev=6, labels=(fe.CONTINUE, fe.STOP))
    assert plain._sis_id() == named._sis_id() != job._sis_id(), "the default labels are part of a set's hash"
    try:
        _job(tmp, shards, "odd3", n_train=40, n_dev=6, labels=labels)
    except AssertionError as e:
        assert "as many per label" in str(e), e
    else:
        raise AssertionError("a size that is no multiple of the labels was accepted")
    print(f"[4] pause rows: {len(pauses)} of {len(rows)}, the listener silent, the pause at frame {before} ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    mutant = ap.parse_args().mutant
    mutated = gl.source_mutant(*MUTANTS[mutant]) if mutant else contextlib.nullcontext()
    with tempfile.TemporaryDirectory() as tmp, mutated:
        check_events()
        shards = _shards(tmp)
        check_windows(tmp, shards)
        check_cut_ins(tmp, shards)
        check_pauses(tmp, shards)
    print("check_fisher_events: all ok")


if __name__ == "__main__":
    main()

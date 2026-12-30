"""Guard of ``fisher_sft.windows``: built calls cut into windows, read back by the supervised loader's row readers.

Run from the setup root: CUDA_HOME=/usr .venv/bin/python <this file> [--mutant M]; mutants in ``guards_manifest.json``.
"""

import argparse
import contextlib
import json
import logging
import os
import sys
import tempfile

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402
from datasets import Dataset, Features, LargeList, Value  # noqa: E402
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.fisher_sft import windows as sw  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.tests import _guardlib as gl  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.window_likelihood import fisher_events as fe  # noqa: E402
from speech_llm.full_duplex.common.training import train_data_common as tdc  # noqa: E402

MUTANTS = {
    "voice_from_the_window": (sw, "voice_start", "(e <= f0 or s >= f1)", "True"),
    "voice_of_the_other_side": (sw, "window_row", "codes[:, at : at + v]", "codes[::-1, at : at + v]"),
    "silent_side_is_assistant": (sw, "call_cuts", ">= rule.min_words", ">= 0"),
    "window_in_the_edge": (sw, "call_cuts", "range(edge, total - edge - n + 1, n)", "range(0, total - n + 1, n)"),
    "one_sided_row_swappable": (sw, "window_row", '"other_ok": voice[1] is not None', '"other_ok": True'),
    "silent_side_kept_first": (sw, "window_row", "if c.voice[0] is None:", "if False:"),
    "words_of_the_call": (fe, "words_in", "if t0 <= w[\"start\"] < t0 + dur", "if True"),
}  # fmt: skip
RATE, N_Q, DUR = 12.5, 8, 200.0
RULE = sw.WindowRule(prompt="P", window_s=40.0, edge_frac=0.05, voice_s=4.0, min_words=8)


def _talk(a: float, b: float, word: str) -> list[dict]:
    """Words of 0.25 s every 0.3 s from ``a`` to ``b`` s."""
    return [{"text": word, "start": round(t, 2), "end": round(t + 0.25, 2)} for t in np.arange(a, b - 0.25, 0.3)]


def _call(i: int, kind: str) -> dict:
    """One built 200 s call: windows at 10, 50, 90 and 130 s (the edge is 10 s); side A is the stored assistant."""
    if kind == "both":  # both talk in every window; A's longest stretch is 20-32 s, B's 100-115 s
        a = _talk(20, 32, "a") + _talk(60, 66, "a") + _talk(100, 106, "a") + _talk(140, 146, "a")
        b = _talk(34, 40, "b") + _talk(70, 76, "b") + _talk(100, 115, "b") + _talk(150, 156, "b")
    elif kind == "b_only":  # A says three words in all: B is the only side that can be the assistant
        a = [{"text": "yeah", "start": t, "end": t + 0.3} for t in (25.0, 65.0, 105.0)]
        b = _talk(20, 30, "b") + _talk(60, 70, "b") + _talk(100, 110, "b") + _talk(140, 150, "b")
    elif kind == "voice_only_inside":  # each side talks once: no clip outside the one window with enough words
        a, b = _talk(20, 30, "a"), _talk(32, 42, "b")
    else:
        assert kind == "one_sided", kind
        a, b = _talk(20, 30, "a") + _talk(60, 70, "a"), _talk(32, 42, "b") + _talk(72, 82, "b")
    n = round(DUR * RATE)
    ca = (np.arange(n)[None] + 7 * np.arange(N_Q)[:, None] + 13 * i) % 1000
    return {"id": f"c{i:03d}_{kind}", "n_codebooks": N_Q, "n_frames": n, "frame_rate": RATE, "duration": DUR,
            "codes_assistant": ca.reshape(-1).tolist(), "codes_user": (ca + 1000).reshape(-1).tolist(),
            "alignments": a, "alignments_other": b, "other_ok": kind != "one_sided"}  # fmt: skip


def _shards(tmp: str) -> tuple[list[str], list[dict]]:
    """Two shards of 6 ``both`` calls, 4 ``b_only`` and one of each call that gives no window."""
    kinds = ["both"] * 6 + ["b_only"] * 4 + ["voice_only_inside", "one_sided"]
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
    return paths, rows


def _job(tmp: str, shards: list[str], name: str, n_rows: int):
    job = sw.TwoSidedSftWindows(shards=[tk.Path(p) for p in shards], n_rows=n_rows, rule=RULE)
    job.shards = [gl.FakePath(p) for p in shards]
    job.out_dataset = gl.FakePath(os.path.join(tmp, name))
    job.out_summary = gl.FakePath(os.path.join(tmp, name + ".json"))
    return job


def _codes(call: dict, col: str, f0: int, n: int) -> np.ndarray:
    return np.asarray(call[col]).reshape(N_Q, -1)[:, f0 : f0 + n]


def check_rows(tmp: str, shards: list[str], calls: list[dict]) -> None:
    """Every usable window is kept; each row read by the loader's readers gives the call's own frames and voice."""
    _job(tmp, shards, "data", 40).run()
    with open(os.path.join(tmp, "data.json")) as f:
        summary = json.load(f)
    # both: 4 windows a call; b_only: 4; voice_only_inside: its one window has no clip outside; one_sided: skipped
    want = {"shards": 2, "calls": 12, "calls_one_sided": 1, "windows_no_assistant": 4, "windows": 40, "kept": 40,
            "kept_both_sides": 24, "kept_calls": 10, "audio_hours": round(40 * 40 / 3600, 2)}  # fmt: skip
    assert summary == want, summary
    table = tdc.read_arrow_table(os.path.join(tmp, "data"))
    assert tdc.is_codes_table(table), "not a codes corpus for the loader"
    by_id, n, v = {c["id"]: c for c in calls}, round(RULE.window_s * RATE), round(RULE.voice_s * RATE)
    ids = table.column("id").to_pylist()
    assert len(set(ids)) == 40 and {int(i.split("#")[1]) for i in ids} == {125, 625, 1125, 1625}, sorted(set(ids))[:5]
    rng, swaps = np.random.default_rng(0), 0
    for idx, rid in enumerate(ids):
        call, f0 = by_id[rid.split("#")[0]], int(rid.split("#")[1])
        b_only = call["id"].endswith("b_only")
        swap = tdc.draw_read_swap(table, idx, rng, True)
        assert not (b_only and swap), f"{rid}: a row with one usable side was read swapped"
        swaps += swap
        prompt, voice = tdc.read_prompt_and_voice(table, idx, rng, swap, system_prompt_key="context",
                                                  voice_codes_key="voice_codes", voice_codebooks=N_Q)  # fmt: skip
        ca, cu, rate, words, _, _ = tdc.read_stored_dialogue(table, idx, rng, swap=swap)
        me = "codes_user" if b_only != swap else "codes_assistant"  # the stored side of the call that is the assistant
        you = "codes_assistant" if me == "codes_user" else "codes_user"
        assert prompt == "P" and rate == RATE and ca.shape == (N_Q, n), (rid, prompt, ca.shape)
        assert np.array_equal(ca, _codes(call, me, f0, n)) and np.array_equal(cu, _codes(call, you, f0, n)), rid
        text = {"codes_assistant": "a", "codes_user": "b"}[me]
        assert len(words) >= RULE.min_words and {w["text"] for w in words} == {text}, (rid, words[:2])
        assert all(0 <= w["start"] < RULE.window_s and w["end"] <= RULE.window_s for w in words), rid
        # the clip: this speaker's longest stretch outside the window (``_call``), from its first frame
        both = {"a": 60.0 if f0 == 125 else 20.0, "b": 34.0 if f0 == 1125 else 100.0}
        at = (60.0 if f0 == 125 else 20.0) if b_only else both[text]
        at_f = int(np.ceil(round(at * RATE, 6)))
        assert voice.shape == (N_Q, v) and np.array_equal(voice, _codes(call, me, at_f, v)), (rid, at, voice[0, :3])
        assert not (f0 <= at_f < f0 + n), f"{rid}: the voice clip lies in the window"
    assert 4 <= swaps <= 20, f"{swaps} swapped reads of 24 rows with both sides"
    print(f"[1] 40 rows: codes, words, prompt and voice of the side read ok ({swaps} swapped reads)")


def check_draw(tmp: str, shards: list[str]) -> None:
    """A smaller draw is seeded and a subset; more rows than windows is refused."""
    _job(tmp, shards, "a", 10).run()
    _job(tmp, shards, "b", 10).run()
    ids = [tdc.read_arrow_table(os.path.join(tmp, k)).column("id").to_pylist() for k in ("a", "b", "data")]
    assert ids[0] == ids[1] and set(ids[0]) < set(ids[2]) and len(set(ids[0])) == 10, ids[:2]
    try:
        _job(tmp, shards, "c", 41).run()
    except RuntimeError as e:
        assert "40 usable windows" in str(e), e
    else:
        raise AssertionError("more rows than usable windows was accepted")
    hashes = {_job(tmp, shards, "h", k)._sis_id() for k in (10, 11)}
    assert len(hashes) == 2, "the size is part of the set's hash"
    print("[2] the draw: seeded, a subset, refused past the usable windows ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    mutant = ap.parse_args().mutant
    mutated = gl.source_mutant(*MUTANTS[mutant]) if mutant else contextlib.nullcontext()
    with tempfile.TemporaryDirectory() as tmp, mutated:
        shards, calls = _shards(tmp)
        check_rows(tmp, shards, calls)
        check_draw(tmp, shards)
    print("check_sft_windows: all ok")


if __name__ == "__main__":
    main()

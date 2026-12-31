"""Guard: HumDial Track 2's training clips as interjection rows (``window_likelihood.humdial_rows``), a fake zip.

Checks 1-4: TextGrid, rows and cuts, split, the job and its reader; the mutants are in ``guards_manifest.json``.
Run from the setup root: CUDA_HOME=/usr .venv/bin/python <this file> [--mutant M]
"""

import argparse
import contextlib
import io
import json
import logging
import os
import sys
import tempfile
import zipfile

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.tests._guardlib import FakePath, expect_fail, source_mutant  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.window_likelihood import humdial_rows as hr  # noqa: E402

MUTANTS = {
    "reply_as_interjection": (hr, "clip_row", "request, _reply, interjection = said[:3]",
                              "request, interjection, _reply = said[:3]"),
    "no_edge": (hr, "cut", "int((start - EDGE_S) * sr)), min(len(pcm), int((end + EDGE_S) * sr))",
                "int(start * sr)), min(len(pcm), int(end * sr))"),
    "dev_from_the_start": (hr, "split_rows", "ids[len(ids) - n_dev :]", "ids[:n_dev]"),
    "no_dev_is_all_dev": (hr, "split_rows", "ids[len(ids) - n_dev :]", "ids[-n_dev:]"),
    "short_clips_kept": (hr, "clip_row", "len(said) != SENTENCES[label]", "len(said) < 3"),
    "any_zip": (hr.HumDialTrack2Rows, "run", "(found := sha256_of(path)) != self.sha256", "False"),
}  # fmt: skip
SR = 16000
#: tone of each sentence of a clip, in turn: request, reply, interjection, reply
TONES = (300, 600, 900, 1200)
GAP_S = 2.44
#: whole clips of a kind (one more of a kind is whole or a sentence short), and its dev clips
PER_KIND, N_DEV = 7, 2
EXTRA = ("Pause Handling", "Third-party Speech")


def _clip(n_sentences: int, seconds: tuple, quote: bool = False) -> tuple[bytes, str]:
    """``(wav, TextGrid)`` of a clip as the organisers write it: a tone a sentence, CRLF lines, three tiers."""
    pcm, intervals, t = [], [(0.0, 0.001, "")], 0.001
    pcm.append(np.zeros(int(0.001 * SR)))
    for k in range(n_sentences):
        n = int(seconds[k] * SR)
        pcm.append(0.3 * np.sin(2 * np.pi * TONES[k] * np.arange(n) / SR))
        text = f'sentence {k} says ""hi""' if quote else f"sentence {k}"
        intervals.append((t, t + seconds[k], text))
        t += seconds[k]
        if k < n_sentences - 1:
            pcm.append(np.zeros(int(GAP_S * SR)))
            intervals.append((t, t + GAP_S, ""))
            t += GAP_S
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0 ", f"xmax = {t} ",
             "tiers? <exists> ", "size = 3 ", "item []: "]  # fmt: skip
    for tier, rows in enumerate((intervals, [(0.0, t, "")], [(0.0, t, "")]), 1):
        lines += [f"    item [{tier}]:", '        class = "IntervalTier" ', f'        name = "tier{tier}" ',
                  "        xmin = 0 ", f"        xmax = {t} ", f"        intervals: size = {len(rows)} "]  # fmt: skip
        for i, (a, b, text) in enumerate(rows, 1):
            lines += [f"        intervals [{i}]:", f"            xmin = {a} ", f"            xmax = {b} ",
                      f'            text = "{text}" ']  # fmt: skip
    buf = io.BytesIO()
    sf.write(buf, np.concatenate(pcm).astype(np.float32), SR, format="WAV", subtype="PCM_16")
    return buf.getvalue(), "\r\n".join(lines) + "\r\n"


def _zip(tmp: str) -> str:
    """A zip laid out as the organisers': 8 clips a category, one a sentence short, a Chinese copy of each first."""
    path = os.path.join(tmp, "HD-Track2.zip")
    with zipfile.ZipFile(path, "w") as z:
        for category in (*hr.CATEGORIES, *EXTRA):
            label = hr.CATEGORIES.get(category, (hr.CONTINUE,))[0]
            for i in range(PER_KIND + 1):
                n = hr.SENTENCES[label] - (i == PER_KIND and category == "Topic Switching")
                wav, grid = _clip(n, (2.0 + 0.1 * i, 3.0, 1.0, 2.0), quote=i == 0)
                for lang in ("en", "zh") if i == 0 else ("en",):
                    stem = f"HD-Track2/HD-Track2-train/HD-Track2-train-{lang}/{category}/01{i:02d}_0001"
                    z.writestr(stem + ".wav", wav)
                    z.writestr(stem + ".TextGrid", grid)
    return path


def _tone(flac: bytes) -> tuple[int, float]:
    """``(strongest frequency in Hz, seconds)`` of a stored cut."""
    x, sr = sf.read(io.BytesIO(flac), dtype="float32")
    assert sr == SR, sr
    spectrum = np.abs(np.fft.rfft(x))
    return int(round(np.fft.rfftfreq(len(x), 1 / sr)[int(spectrum.argmax())], -2)), len(x) / sr


def check_grid() -> None:
    _wav, grid = _clip(4, (2.0, 3.0, 1.0, 2.0), quote=True)
    said = hr.sentences(grid)
    assert [s[2] for s in said] == [f'sentence {k} says "hi"' for k in range(4)], said
    starts = [0.001, 2.001 + GAP_S, 5.001 + 2 * GAP_S, 6.001 + 3 * GAP_S]
    assert all(abs(s[0] - want) < 1e-6 for s, want in zip(said, starts)), said
    assert abs(said[2][1] - said[2][0] - 1.0) < 1e-6, said[2]
    print("[1] TextGrid ok")


def check_rows(path: str) -> list[dict]:
    rows, drops = hr.read_rows(path, "en", log=lambda *a, **kw: None)
    assert drops == {"sentence_count": 1}, drops
    kinds = {r["kind"]: r["label"] for r in rows}
    assert kinds == {kind: label for label, kind in hr.CATEGORIES.values()}, kinds
    assert len(rows) == PER_KIND * len(hr.CATEGORIES) + len(hr.CATEGORIES) - 1, len(rows)
    assert len({r["id"] for r in rows}) == len(rows), "two clips with one id"
    for r in rows:
        assert (r["request"].startswith("sentence 0"), r["interjection"].startswith("sentence 2")) == (True, True), r
        i = int(r["stem"][2:4])
        # no room for an edge before the request (1 ms into the clip) and after a backchannel (the clip's end)
        edges = 1 + (r["label"] == hr.STOP)
        cuts = (("request", TONES[0], 2.001 + 0.1 * i + hr.EDGE_S), ("interjection", TONES[2], 1.0 + edges * hr.EDGE_S))
        for part, tone, seconds in cuts:
            found, s = _tone(r[part + "_flac"])
            assert found == tone, f"{r['id']} {part}: a {found} Hz tone, not the {tone} Hz one"
            assert abs(s - seconds) < 0.01 and abs(r[part + "_s"] - s) < 0.001, (part, s, seconds)
    assert [r["kind"] for r in rows[: len(kinds)]] == sorted(kinds), "kinds do not take turns in the rows"
    print("[2] rows and cuts ok")
    return rows


def check_split(rows: list[dict]) -> None:
    out = hr.split_rows(rows, N_DEV)
    assert [r["id"] for r in out] == [r["id"] for r in rows], "the split reorders the rows"
    for kind in {r["kind"] for r in rows}:
        mine = [r for r in out if r["kind"] == kind]
        assert [r["split"] for r in mine] == ["train"] * (len(mine) - N_DEV) + ["dev"] * N_DEV, (kind, mine)
    assert {r["split"] for r in hr.split_rows(rows, 0)} == {"train"}, "no dev clips asked for, some are dev"
    print("[3] split ok")


def check_job(tmp: str, path: str) -> None:
    def job(name: str, sha256: str, **kw):
        j = hr.HumDialTrack2Rows(data_zip=tk.Path(path), sha256=sha256, n_dev=N_DEV, **kw)
        j.data_zip = FakePath(path)
        j.out_hf, j.out_summary = FakePath(os.path.join(tmp, name)), FakePath(os.path.join(tmp, name + ".json"))
        return j

    sha256 = hr.sha256_of(path)
    with contextlib.redirect_stdout(io.StringIO()):
        job("data", sha256).run()
        expect_fail(job("other", "0" * 64).run, "has sha256")
        expect_fail(job("gate", sha256, max_drop_share=0.0).run, "clips dropped")
    with open(os.path.join(tmp, "data.json")) as f:
        summary = json.load(f)
    n = PER_KIND * len(hr.CATEGORIES) + len(hr.CATEGORIES) - 1
    assert (summary["items"], summary["kept"], summary["drops"]) == (n + 1, n, {"sentence_count": 1}), summary
    assert summary["by_split"]["dev"] == {f"{label}/{kind}": N_DEV for label, kind in hr.CATEGORIES.values()}, summary
    # the trainer's own reader of the set: an event row of each label, a request alone
    from speech_llm.full_duplex.common.rl.data.interjection_segments import InterjectionSource
    from speech_llm.full_duplex.common.rl.rollout import AXIS_KNOWLEDGE
    from speech_llm.full_duplex.common.rl.rollouts.interjection_feed import WINDOW_EVENT

    src = InterjectionSource(os.path.join(tmp, "data"), sample_rate=24000, n_probe=N_DEV, log=lambda *a: None)
    assert src.n_event == 2 * (PER_KIND + 1 - N_DEV) and len(src.probe_ids) == 2 * N_DEV, (src.n_event, src.probe_ids)
    kinds = set()
    for _ in range(4):
        seg = src.sample(AXIS_KNOWLEDGE)
        event = seg.meta[WINDOW_EVENT]
        kinds.add(event["kind"])
        assert len(seg.meta["question_pcms"][0]) > 2 * 24000 and len(event["pcm"]) > 24000, seg.segment_id
    assert len(kinds) == 2, f"event rows of one label only: {kinds}"
    print("[4] job and reader ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    mutant = ap.parse_args().mutant
    with tempfile.TemporaryDirectory() as tmp, source_mutant(*MUTANTS[mutant]) if mutant else contextlib.nullcontext():
        path = _zip(tmp)
        check_grid()
        check_split(check_rows(path))
        check_job(tmp, path)
    print("check_humdial_rows: all ok")


if __name__ == "__main__":
    main()

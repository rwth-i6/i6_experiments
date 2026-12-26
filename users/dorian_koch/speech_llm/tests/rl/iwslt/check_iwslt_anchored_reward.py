"""Guard: the anchored IWSLT S2TT reward (B5g, 2026-12-07: speaking or writing the untranslated English source earned
about half the mean reward) with online anchors, driven through its real path: ``IwsltItemSource`` (``IwsltItems
.anchored``) + ``rl.data.iwslt_anchors.OnlineAnchors`` (the reward's scorer with a stub judge; the Seamless ASR and TTS
workers are stubs that hear which row a clip is) -> ``anchors.jsonl`` -> ``IwsltReward(fuse="anchored_min")`` on the
source's own segments. Each case also runs against a mutant that restores the old behaviour and must fail
(``--mutant M``).

Fixture: eight German S2TT rows with English asr rows; the stub judge gives the reference 4, a Seamless-style German
rendering 3, the English source 2 (the measured judge credits it: mean judge / 4 0.47-0.85 per language), else 0;
chrF is real. Two rows' English source IS their reference (a name: floor 1.0), two rows' TTS transcript equals the
source audio's (no span).

  1. ENGLISH SOURCE ~0. English source text + the source audio's transcript scores 0 (the mean reward gave it ~0.5);
     mutant ``no_floor`` (rescale from 0, not the floor).
  2. REFERENCE HIGH. Reference text + the reference's TTS transcript scores 1.
  3. MIN, NOT MEAN. Reference text + the source audio's transcript scores 0 (the mean of the rescaled channels would
     be 0.5); mutant ``mean_fuse``. The per-rollout log carries raw scores, floors, ceilings and rescaled scores.
     ``fuse="anchored_mean"`` (2026-12-14): the same rollout scores 0.5, English source 0, reference 1; mutant
     ``mean_as_min`` (the mean fusion takes the minimum).
  4. REDRAW. Twelve draws (two passes over the rows): no floor-1.0 or no-span row is drawn, the source counts both
     skip reasons (logged every 50 draws and at a seek), the probe keeps its row whatever the rule says; mutant
     ``no_redraw`` (a failing row is drawn).
  5. RESUME FROM THE CACHE. A second source on the same ``anchors.jsonl``, with a judge that would score everything 0
     (so a recomputed row would pass the rule), seeks to draw 6 and draws on: the same rows as the first run, and the
     judge is not asked about a cached row; mutant ``no_cache`` (the cache is not read back).
  6. POLICY. ``track_rl_iwslt.register_iwslt_if_rl`` at MT v8's policy (the finished Haru arm) builds the mean
     reward, no anchors, nothing new hashed (its hash unchanged: ``steward.py diff`` 0/0/0); at the last anchored
     policy (12-14b) the S2TT task is anchored with the anchored reward; ``RLFinetuneV2``'s ``check_iwslt_anchors``
     refuses an unanchored S2TT task at that policy only; the anchored arm's judge takes 0.75 (ASR + TTS reserve) of
     the ASR card (the TTS ran a 15 s-clip smoke out of memory at 0.85), the old arm's 0.85. Mutants
     ``old_policy_anchored``, ``no_check``, ``no_tts_share``.

  7. CACHE. A key asked twice in one request is computed once; after a run killed mid-write (a cut-off last line)
     the next record is readable (review 2026-12-08). Mutant ``no_newline`` (the cut-off line not ended).
  8. FAILED BATCH. A batch whose TTS call raises is not kept in flight: the next ``get`` of its row computes it
     (before, every later ``get`` re-raised the failed batch). Mutant ``keep_failed_batch``.

Setup venv, CPU, ~1 min, from the setup root or a worktree view::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/rl/iwslt/check_iwslt_anchored_reward.py [--mutant M]
"""

import argparse
import contextlib
import io
import os
import sys
import tempfile
import types
from pathlib import Path

TESTS = Path(__file__).absolute().parent.parent.parent
sys.path[:0] = ["recipe", "recipe/sisyphus", "recipe", str(TESTS)]
os.environ.setdefault("CUDA_HOME", "/usr")

from _guardlib import patched, raises, source_mutant  # noqa: E402

FAILS: list[str] = []
#: MT v8's policy: the finished Haru IWSLT arm's (``track_rl_v2``: ``register_iwslt_if_arms(r8["policy"], ...)``)
OLD = "rl2-2026-11-06"
#: the last epoch with the anchored S2TT reward (``RL2_POLICY_2026_12_15`` gates it instead:
#: ``check_iwslt_s2tt_lang_gate.py``)
ANCHORED = "rl2-2026-12-14b"
#: (English source, reference, Seamless's German of the English audio, Seamless's transcript of the reference TTS)
ROWS = [
    ("The museum is closed on Mondays.", "Das Museum ist montags geschlossen.", "Das Museum hat montags zu.", None),
    ("Bow Tie Cinemas", "Bow Tie Cinemas", "Bow Tie Kinos", None),  # floor 1.0 on the text channel
    ("The train leaves at eight.", "Der Zug fährt um acht Uhr ab.", "Der Zug geht um acht.", "Der Zug geht um acht."),
    ("My brother plays football.", "Mein Bruder spielt Fußball.", "Mein Bruder spielt gern Ball.", None),
    ("We meet tomorrow at nine.", "Wir treffen uns morgen um neun.", "Morgen sehen wir uns um neun.", None),
    ("The weather is nice today.", "Das Wetter ist heute schön.", "Heute ist das Wetter gut.", None),
    ("Black Sabbath", "Black Sabbath", "Schwarzer Sabbat", None),  # floor 1.0 on the text channel
    ("She sings well.", "Sie singt gut.", "Sie singt schön.", "Sie singt schön."),  # no span on the speech channel
]  # fmt: skip
#: the rows the rule skips (training only: the probe keeps its rows)
BAD = {1, 2, 6, 7}
SEAMLESS_DE = {r[2] for r in ROWS}
ENGLISH = {r[0] for r in ROWS}
SR = 24000


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def mutant_if(on: bool, owner: object, name: str, old: str, new: str) -> contextlib.AbstractContextManager:
    return source_mutant(owner, name, old, new) if on else contextlib.nullcontext()


def stub_judge(self, hyp: str, meta: dict) -> dict:
    """``IwsltReward.judge`` stand-in (module docstring)."""
    h = hyp.strip()
    s = 4 if h == meta["reference"] else 3 if h in SEAMLESS_DE else 2 if h in ENGLISH else 0
    from speech_llm.full_duplex.moshi_family.rl.rewards.iwslt_reward import Verdict

    return Verdict(s if h else 0)


def zero_judge(calls: list):
    """A judge stand-in scoring every hypothesis 0 (anchors recomputed with it would let every row pass); counts its
    calls in ``calls``."""

    def judge(self, hyp: str, meta: dict) -> dict:
        calls.append(hyp)
        from speech_llm.full_duplex.moshi_family.rl.rewards.iwslt_reward import Verdict

        return Verdict(0)

    return judge


# clip levels: row i's source audio is the constant 0.01 (i + 1), the TTS of its reference 0.5 + 0.01 i
class CodeAsr:
    """The Seamless ASR worker stand-in: hears which row a clip is (its level) and returns Seamless's transcript."""

    def transcribe_many(self, pcms, sr, langs=None):
        import numpy as np

        assert set(langs) == {"deu"}, langs
        out = []
        for p in pcms:
            v = float(np.median(p))
            out.append(
                ROWS[round(v * 100) - 1][2] if v < 0.4 else (ROWS[(i := round((v - 0.5) * 100))][3] or ROWS[i][1])
            )
        return out


class CodeTts:
    def speak_many(self, texts, langs, speakers):
        import numpy as np

        refs = [r[1] for r in ROWS]
        return [np.full(8000, 0.5 + 0.01 * refs.index(t), np.float32) for t in texts]


class ListAsr:
    def __init__(self, texts):
        self.texts = list(texts)

    def transcribe_many(self, pcms, sr, langs=None):
        assert len(pcms) == len(self.texts) and set(langs) == {"deu"}, (len(pcms), langs)
        return list(self.texts)


def _dataset(d: str) -> str:
    import numpy as np
    import soundfile as sf
    from datasets import Dataset

    rows = []
    for i, (en, ref, _, _) in enumerate(ROWS):
        buf = io.BytesIO()
        sf.write(buf, np.full(16000, 0.01 * (i + 1), np.float32), 16000, format="WAV", subtype="FLOAT")
        base = {"audio": {"bytes": buf.getvalue(), "path": ""}, "duration": 5.0, "src_lang": "en", "prompt": "",
                "content": ""}  # fmt: skip
        rows.append({**base, "id": f"covost2/clip{i}/st-de", "task": "st", "tgt_lang": "de", "text": ref})
        rows.append({**base, "id": f"covost2/clip{i}/asr-en", "task": "asr", "tgt_lang": "en", "text": en})
    Dataset.from_list(rows).save_to_disk(f"{d}/st")
    return f"{d}/st"


def _source(spec, cache: str, logs: list):
    """An anchored source on ``spec`` whose anchors are computed by the stub workers (the judge: patched by the
    caller) and cached in ``cache``."""
    from speech_llm.full_duplex.moshi_family.rl.data.iwslt_anchors import OnlineAnchors
    from speech_llm.full_duplex.moshi_family.rl.data.iwslt_source import IwsltItemSource

    src = IwsltItemSource(spec, sr=SR, log=logs.append)
    anchors = OnlineAnchors(asr=CodeAsr(), tts=CodeTts(), judge=_judge(), cache_path=cache,
                            samples=spec.anchor_samples, seed=0, log=logs.append)  # fmt: skip
    src.attach_anchors(anchors)
    return src


def _item(i: int):
    """Row ``i`` as an anchors item (its source audio at level 0.01 (i + 1), as ``CodeAsr`` hears it)."""
    import numpy as np
    from speech_llm.full_duplex.moshi_family.rl.data import iwslt_anchors as A

    en, ref = ROWS[i][0], ROWS[i][1]
    return A.AnchorItem(f"de|clip{i}", "de", ref, en, lambda: np.full(16000, 0.01 * (i + 1), np.float32), 16000)


def _judge():
    """The judge settings every reward here uses (``IwsltReward.judge`` itself is patched with a stub)."""
    from speech_llm.full_duplex.moshi_family.rl.rewards.iwslt_reward import JudgeSettings

    return JudgeSettings("m", "u")


def clip_of(seg) -> int:
    return int(seg.meta["iwslt"]["row_id"].split("/")[1][4:])


def _reward(texts, asr_texts, fuse: str = "anchored_min"):
    import numpy as np
    from speech_llm.full_duplex.moshi_family.rl.rewards.iwslt_reward import IwsltReward

    r = IwsltReward("s2tt", asr=ListAsr(asr_texts), judge=_judge(), fuse=fuse)
    ro = [types.SimpleNamespace(model_pcm=np.zeros(10, np.float32), sample_rate=SR, info={"monologue": t})
          for t in texts]  # fmt: skip
    return r, ro


# --------------------------------------------------------------------------- 1-5. reward, redraw, resume from cache
def check_reward_source(mutant: str | None) -> None:
    import speech_llm.full_duplex.common.tasks.iwslt.tasks as T
    from speech_llm.full_duplex.moshi_family.rl.data import iwslt_anchors as A
    from speech_llm.full_duplex.moshi_family.rl.data import iwslt_source as S
    from speech_llm.full_duplex.moshi_family.rl.rewards.iwslt_reward import IwsltReward
    from speech_llm.full_duplex.common.rl_spec.components import IwsltItems

    logs: list[str] = []
    redraw = mutant_if(mutant == "no_redraw", S.IwsltItemSource, "_next_kept", "if why is None:", "if True:")
    no_cache = mutant_if(mutant == "no_cache", A.OnlineAnchors, "__init__", "if os.path.exists(self.cache_path):",
                         "if False:")  # fmt: skip
    with tempfile.TemporaryDirectory() as d, redraw, no_cache:
        spec = IwsltItems(task="s2tt", datasets=(_dataset(d),), instructions={"de:en": ("Translate.",)},
                          tgt_langs=("de",), n_probe=1, anchored=True, anchor_samples=3)  # fmt: skip
        cache = f"{d}/anchors.jsonl"
        with patched(IwsltReward, "judge", stub_judge):
            src = _source(spec, cache, logs)
            probe = {clip_of(s) for s in src.probe_segments()}
            segs = [src.sample() for _ in range(12)]
            src.anchors.close()
        drawn = [clip_of(s) for s in segs]
        zero: list = []
        with patched(IwsltReward, "judge", zero_judge(zero)):
            src2 = _source(spec, cache, [])
            calls_attach = len(zero)
            src2.seek(6)
            again = [clip_of(src2.sample()) for _ in range(6)]
            calls_cached = len(zero) - calls_attach
            src2.anchors.close()
    check(not set(drawn) & BAD and len(probe) == 1,
          f"4 redraw: no floor-1.0 / no-span row drawn in 12 draws ({drawn}), probe {sorted(probe)} kept")  # fmt: skip
    skipped = src._drops["de"]
    check(
        skipped.get("floor_text", 0) > 0 and skipped.get("span_speech", 0) > 0,
        f"4 redraw: the source counts both skip reasons ({skipped})",
    )
    check(again == drawn[6:] and calls_attach == 0,
          f"5 resume: draws 6-11 replayed from the cache ({again} vs {drawn[6:]}), judge calls at attach "
          f"{calls_attach}, while drawing {calls_cached} (rows past the cache only)")  # fmt: skip
    seg = segs[0]
    en, ref, sea, _ = ROWS[clip_of(seg)]
    cases = {"english": ([en], [sea]), "reference": ([ref], [ref]), "ref_text_en_speech": ([ref], [sea])}
    got, info = {}, {}
    fuse_mut = mutant_if(mutant == "mean_fuse", T, "fuse_anchored", "return min(scaled.values()), scaled",
                         "return sum(scaled.values()) / len(scaled), scaled")  # fmt: skip
    floor_mut = mutant_if(mutant == "no_floor", T, "fuse_anchored", 'rescale(raw[c], anchors.channel(c).floor,',
                          "rescale(raw[c], 0.0,")  # fmt: skip
    mean_mut = mutant_if(mutant == "mean_as_min", T, "fuse_anchored", 'if how == "mean":', "if False:")
    got_mean = {}
    with patched(IwsltReward, "judge", stub_judge), fuse_mut, floor_mut, mean_mut:
        for name, (texts, asr) in cases.items():
            r, ro = _reward(texts, asr)
            got[name] = r(seg, ro)[0]["correct"]
            info[name] = ro[0].info
            try:
                r, ro = _reward(texts, asr, "anchored_mean")
                got_mean[name] = r(seg, ro)[0]["correct"]
            except ValueError as e:
                got_mean[name] = str(e)
        old = IwsltReward("s2tt", asr=ListAsr([sea]), judge=_judge())
        old_reward = old(seg, _reward([en], [sea])[1])[0]["correct"]
    a = seg.meta["iwslt"]["anchors"]
    check(got["english"] == 0.0 and old_reward > 0.4,
          f"1 English source: {got['english']:.3f} under the anchored reward (the mean reward: {old_reward:.3f}; "
          f"floors text {a.text.floor:.3f} speech {a.speech.floor:.3f})")  # fmt: skip
    check(got["reference"] == 1.0, f"2 reference: {got['reference']:.3f}")
    mixed = got["ref_text_en_speech"]
    check(mixed == 0.0, f"3 min, not mean: reference text + English speech {mixed:.3f}")
    check(got_mean == {"english": 0.0, "reference": 1.0, "ref_text_en_speech": 0.5},
          f"3 anchored_mean: English source / reference / reference text + English speech {got_mean}")  # fmt: skip
    keys = ("score_text", "score_speech", "floor_text", "floor_speech", "ceiling_text", "ceiling_speech",
            "scaled_text", "scaled_speech")  # fmt: skip
    i3 = info["ref_text_en_speech"]
    check(all(k in i3 for k in keys) and i3["scaled_text"] == 1.0 and i3["scaled_speech"] == 0.0,
          f"3 logged per rollout: {[(k, round(i3.get(k, -1), 3)) for k in keys]}")  # fmt: skip


# -------------------------------------------------------------------------------------------------------- 6. policy
def check_policy(mutant: str | None) -> None:
    from sisyphus import tk
    from speech_llm.full_duplex.common.rl_spec import job as J
    from speech_llm.full_duplex.common.rl_spec import placement as placement_lib
    from speech_llm.full_duplex.common.rl_spec.iwslt import iwslt_if_tasks
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_iwslt as tr

    class _Stop(Exception):
        pass

    got = {}

    def capture(**kw):
        got["tasks"] = kw["tasks"]
        raise _Stop

    data = {t: (tk.Path(f"/dev/null/{t}"),) for t in ("asr", "s2tt", "sqa", "qe")}
    train = types.SimpleNamespace(replace=lambda **_: None, lr=1e-5, kl_beta=0.04)  # the card reads both
    gate = mutant_if(mutant == "old_policy_anchored", tr, "iwslt_s2tt_anchored",
                     "return RL2_POLICY_2026_12_07 <= _known(policy) < RL2_POLICY_2026_12_15",
                     "return True")  # fmt: skip
    built, judge_mem = {}, {}
    share = mutant_if(mutant == "no_tts_share", placement_lib, "plan", '"tts": int(tts),', '"tts": 0,')
    with patched(tr, "RLFinetuneV2", capture), patched(tr, "iwslt_if_train", lambda *a, **k: None), gate, share:
        for pol in (OLD, ANCHORED):
            with contextlib.suppress(_Stop):
                tr.register_iwslt_if_rl("haru", None, pol=pol, train=train, name="guard", data=data)
            (s2tt,) = [t for t in got["tasks"] if t.source.task == "s2tt"]
            built[pol] = s2tt
            # the judge's memory share beside the reward ASR (+ the anchors' Seamless TTS)
            judges = [j for t in got["tasks"] for j in placement_lib.judges_of(t)]
            slot = placement_lib.plan(judges, True, tts=J.uses_anchor_tts(got["tasks"])).judges[0]
            judge_mem[pol] = slot.gpu_memory_utilization
    old, new = built[OLD], built[ANCHORED]
    hashed = set(old.source.hash_dict()) | set(old.reward.terms[0].term.hash_dict())
    check(not old.source.anchored and old.reward.terms[0].term.fuse == "mean" and not hashed & {"anchored", "fuse"},
          "6 policy: MT v8's policy (the finished arm) keeps the mean reward, nothing new hashed")  # fmt: skip
    check(new.source.anchored and new.reward.terms[0].term.fuse == "anchored_min",
          "6 policy: the last anchored policy draws anchored with the anchored reward")  # fmt: skip
    ins = {"asr": {"en": ("a",)}, "sqa": {"en": ("a",)}, "s2tt": {f"{x}:en": ("a",) for x in ("de", "it", "zh")},
           "qe": {f"{x}:en": ("{a} {b}",) for x in ("de", "it", "zh")}}  # fmt: skip
    plain = iwslt_if_tasks({t: ("/dev/null/x",) for t in data}, ins, policy=OLD)  # unanchored S2TT
    gate_src = "    anchored, gated = iwslt_s2tt_anchored(policy), iwslt_s2tt_lang_gated(policy)\n"
    refused = {}
    with mutant_if(mutant == "no_check", J, "check_iwslt_anchors", gate_src, "    return\n"):
        for pol in (OLD, ANCHORED):
            try:
                J.check_iwslt_anchors(pol, plain)
                refused[pol] = False
            except ValueError:
                refused[pol] = True
    check(refused == {OLD: False, ANCHORED: True},
          f"6 policy: an unanchored S2TT task is refused at the anchored policy only ({refused})")  # fmt: skip
    want = {OLD: 0.85, ANCHORED: 0.75}  # on the smallest card: V1's share, the anchored smoke's fix
    check(judge_mem == want,
          f"6 placement: the judge beside the ASR leaves room for the anchors' TTS at the anchored policy only "
          f"({judge_mem})")  # fmt: skip


# ----------------------------------------------------------------------------------------- 7. a cut-off cache line
def check_cache_repair(mutant: str | None) -> None:
    import json

    from speech_llm.full_duplex.moshi_family.rl.data import iwslt_anchors as A
    from speech_llm.full_duplex.moshi_family.rl.rewards.iwslt_reward import IwsltReward

    old = 'if text and not text.endswith("\\n"):'
    with tempfile.TemporaryDirectory() as d, patched(IwsltReward, "judge", stub_judge), \
            mutant_if(mutant == "no_newline", A.OnlineAnchors, "__init__", old, "if False:"):  # fmt: skip
        cache = f"{d}/anchors.jsonl"
        kw = {"asr": CodeAsr(), "tts": CodeTts(), "judge": _judge(), "cache_path": cache, "samples": 3,
              "seed": 0}  # fmt: skip
        a = A.OnlineAnchors(**kw, log=lambda _: None)
        a.get([_item(0), _item(3), _item(3)])  # a key twice in one request: computed once
        a.close()
        with open(cache, "a", encoding="utf-8") as f:
            f.write('{"key": "de|clip4", "anch')  # a run killed mid-write
        b = A.OnlineAnchors(**kw, log=lambda _: None)
        b.get([_item(4)])
        b.close()
        with open(cache, encoding="utf-8") as f:
            lines = f.read().splitlines()
        ok = []
        for x in lines:
            with contextlib.suppress(ValueError):
                ok.append(json.loads(x)["key"])
    check(
        ok == ["de|clip0", "de|clip3", "de|clip4"],
        f"7 cache: one record per key, the record after a cut-off line readable ({ok}; {len(lines)} lines)",
    )


# ------------------------------------------------------------------------- 8. a failed batch is computed again
def check_failed_batch(mutant: str | None) -> None:
    from speech_llm.full_duplex.moshi_family.rl.data import iwslt_anchors as A
    from speech_llm.full_duplex.moshi_family.rl.rewards.iwslt_reward import IwsltReward

    class FlakyTts(CodeTts):
        """Fails its first call (a worker restart), then speaks."""

        def __init__(self):
            self.calls = 0

        def speak_many(self, texts, langs, speakers):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("tts worker died")
            return super().speak_many(texts, langs, speakers)

    keep = mutant_if(mutant == "keep_failed_batch", A.OnlineAnchors, "_compute", "self._inflight.pop(it.key, None)",
                     "pass")  # fmt: skip
    with tempfile.TemporaryDirectory() as d, patched(IwsltReward, "judge", stub_judge), keep:
        a = A.OnlineAnchors(asr=CodeAsr(), tts=FlakyTts(), judge=_judge(), cache_path=f"{d}/anchors.jsonl",
                            samples=3, seed=0, log=lambda _: None)  # fmt: skip
        first = raises(lambda: a.get([_item(0)]))
        try:
            second = a.get([_item(0)])[0] is not None
        except RuntimeError as e:
            second = f"raised {e}"
        a.close()
    check(bool(first) and second is True,
          f"8 a batch that failed (first get: {first}) is computed again by the next get ({second})")  # fmt: skip


CASES = {
    check_reward_source: ("no_floor", "mean_fuse", "mean_as_min", "no_redraw", "no_cache"),
    check_policy: ("old_policy_anchored", "no_check", "no_tts_share"),
    check_cache_repair: ("no_newline",),
    check_failed_batch: ("keep_failed_batch",),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(m for ms in CASES.values() for m in ms))
    mutant = ap.parse_args().mutant
    for fn in CASES:
        try:
            fn(mutant)
        except Exception as e:  # a crash in one case is that case's failure
            check(False, f"{fn.__name__} raised {type(e).__name__}: {e}")
    print(f"{len(FAILS)} FAILED" if FAILS else "ALL PASS", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

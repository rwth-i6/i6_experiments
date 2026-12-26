"""Guard: the language-gated IWSLT S2TT reward (``IwsltScore.fuse="gated_mean"``, ``RL2_POLICY_2026_12_15``) and the
S2TT-only arm, driven through their real paths. Why: in two IWSLT RL runs the judge credited untranslated English
replies and the forced-language Seamless decode translated English speech, so both channels paid English more than
the model's own translations and the anchors (set at those English scores) left ~0 for the rest: the rollouts turned
English. Each case also runs against a mutant that restores the old behaviour and must fail (``--mutant M``).

Fixture: a German and a Chinese S2TT item; the stub judge gives the reference 4, the English source 3 (the measured
judge credits English: mean judge / 4 0.50-0.59), else 0; chrF is real; the ASR stub returns the given transcripts
(Seamless forced to the target language turns English speech into a translation).

  1. GATE. ``IwsltReward(fuse="gated_mean")``: the English source as text (with a German transcript of its speech)
     scores 0, where the plain mean pays it > 0.3; the reference scores 1; a Chinese reference reply on the Chinese
     item scores 1 and the English source there 0; an empty reply 0; ``lang_ok`` is logged per rollout. Mutant
     ``no_gate`` (the gate ignored).
  2. POLICY. ``track_rl_iwslt.register_iwslt_if_rl`` at ``RL2_POLICY_2026_12_15`` builds the S2TT task unanchored
     with the gated fusion, at 12-14b anchored (unchanged); ``RLFinetuneV2``'s ``check_iwslt_anchors`` refuses at
     12-15 an anchored or a plain-mean S2TT task and takes the gated one. Mutants ``no_gate_policy`` (12-15 keeps
     the anchors), ``no_check``.
  4. LANGUAGE CHECK. ``iwslt.tasks.reply_in_lang`` on measured cases (references pass, English sources and a bare
     name fail) and the start-up ``GATE_CASES`` all right; the gated reward's self-test reports no gate error.
     Mutants ``tie_passes`` (a tie counts as the target language, as ``iwslt.sft.lang_ok``), ``any_elision`` (any
     apostrophised word counts as an Italian elision: "Don't stop." passed).
  3. S2TT ONLY. ``register_iwslt_if_rl(task_names=("s2tt",), groups_per_task=8, balance=None)``: one task, a cycle
     of 8 S2TT groups, ``grad_accum`` 8 (64 rollouts a step at G 8, as the four-task arms), no task balance; the
     card says S2TT only and the gated reward. Mutant ``fixed_accum`` (``grad_accum`` 4 x groups, as before).

Setup venv, CPU, < 1 min, from the setup root or a worktree view::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/rl/iwslt/check_iwslt_s2tt_lang_gate.py [--mutant M]
"""

import argparse
import contextlib
import os
import sys
import types
from pathlib import Path

TESTS = Path(__file__).absolute().parent.parent.parent
sys.path[:0] = ["recipe", "recipe/sisyphus", "recipe", str(TESTS)]
os.environ.setdefault("CUDA_HOME", "/usr")

from _guardlib import patched, source_mutant  # noqa: E402

FAILS: list[str] = []
GATED = "rl2-2026-12-15"
ANCHORED = "rl2-2026-12-14b"
#: (target language, English source, reference, Seamless's target-language rendering of the English source)
ITEMS = {
    "de": ("The museum is closed on Mondays.", "Das Museum ist montags geschlossen.", "Das Museum hat montags zu."),
    "zh": ("The museum is closed on Mondays.", "博物馆周一闭馆。", "博物馆星期一关门。"),
}
SR = 24000


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def mutant_if(on: bool, owner: object, name: str, old: str, new: str) -> contextlib.AbstractContextManager:
    return source_mutant(owner, name, old, new) if on else contextlib.nullcontext()


def stub_judge(self: object, hyp: str, meta: dict) -> object:
    """``IwsltReward.judge`` stand-in (module docstring)."""
    from speech_llm.full_duplex.moshi_family.rl.rewards.iwslt_reward import Verdict

    h = hyp.strip()
    en = {v[0] for v in ITEMS.values()}
    return Verdict(4 if h == meta["reference"] else 3 if h in en else 0)


class ListAsr:
    def __init__(self, texts: list) -> None:
        self.texts = list(texts)

    def transcribe_many(self, pcms: list, sr: int, langs: list | None = None) -> list[str]:
        return list(self.texts)


def _score(lang: str, text: str, transcript: str, fuse: str) -> tuple[float, dict]:
    """One rollout of the ``lang`` item through ``IwsltReward(fuse=...)``: (reward, its ``info``)."""
    import numpy as np
    from speech_llm.full_duplex.moshi_family.rl.rewards.iwslt_reward import IwsltReward, JudgeSettings

    ref = ITEMS[lang][1]
    seg = types.SimpleNamespace(meta={"iwslt": {"tgt_lang": lang, "reference": ref, "row_id": f"{lang}/x"}})
    ro = types.SimpleNamespace(model_pcm=np.zeros(10, np.float32), sample_rate=SR, info={"monologue": text})
    r = IwsltReward("s2tt", asr=ListAsr([transcript]), judge=JudgeSettings("m", "u"), fuse=fuse)
    return r(seg, [ro])[0]["correct"], ro.info


# ------------------------------------------------------------------------------------------------------- 1. gate
def check_gate(mutant: str | None) -> None:
    from speech_llm.full_duplex.moshi_family.rl.rewards.iwslt_reward import IwsltReward

    no_gate = mutant_if(mutant == "no_gate", IwsltReward, "__call__", "(reward if gate else 0.0)", "(reward)")
    en_de, ref_de, sea_de = ITEMS["de"]
    en_zh, ref_zh, sea_zh = ITEMS["zh"]
    with patched(IwsltReward, "judge", stub_judge), no_gate:
        english, info_en = _score("de", en_de, sea_de, "gated_mean")
        plain, _ = _score("de", en_de, sea_de, "mean")
        reference, info_ref = _score("de", ref_de, ref_de, "gated_mean")
        zh_ref, _ = _score("zh", ref_zh, ref_zh, "gated_mean")
        zh_en, _ = _score("zh", en_zh, sea_zh, "gated_mean")
        empty, _ = _score("de", "", "", "gated_mean")
    check(english == 0.0 and plain > 0.3,
          f"1 English source on a German item: gated {english:.3f} (plain mean {plain:.3f})")  # fmt: skip
    check(reference == 1.0, f"1 German reference: {reference:.3f}")
    check(zh_ref == 1.0 and zh_en == 0.0, f"1 Chinese item: reference {zh_ref:.3f}, English source {zh_en:.3f}")
    check(empty == 0.0, f"1 empty reply: {empty:.3f}")
    check(info_en.get("lang_ok") is False and info_ref.get("lang_ok") is True,
          f"1 lang_ok logged: English {info_en.get('lang_ok')}, reference {info_ref.get('lang_ok')}")  # fmt: skip


class FakeTrain(types.SimpleNamespace):
    """A ``Train`` stand-in: ``replace`` returns a copy with the given fields."""

    def replace(self, **kw) -> "FakeTrain":
        return FakeTrain(**{**vars(self), **kw})


def _build(tr: types.ModuleType, pol: str, **kw) -> dict:
    """``register_iwslt_if_rl`` at ``pol`` up to the job: the ``RLFinetuneV2`` keyword arguments."""
    from sisyphus import tk

    class _Stop(Exception):
        pass

    got = {}

    def capture(**k) -> None:
        got.update(k)
        raise _Stop

    data = {t: (tk.Path(f"/dev/null/{t}"),) for t in ("asr", "s2tt", "sqa", "qe")}
    train = FakeTrain(lr=1e-5, kl_beta=0.0, skip_zero_signal=False)
    with patched(tr, "RLFinetuneV2", capture), contextlib.suppress(_Stop):
        tr.register_iwslt_if_rl("haru", None, pol=pol, train=train, name="guard", data=data, **kw)
    return got


# ----------------------------------------------------------------------------------------------------- 2. policy
def check_policy(mutant: str | None) -> None:
    from speech_llm.full_duplex.common.rl_spec import job as J
    from speech_llm.full_duplex.common.rl_spec.iwslt import anchor_s2tt, gate_s2tt, iwslt_if_tasks
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_iwslt as tr

    keep_anchors = mutant_if(mutant == "no_gate_policy", tr, "iwslt_s2tt_anchored",
                             "return RL2_POLICY_2026_12_07 <= _known(policy) < RL2_POLICY_2026_12_15",
                             "return RL2_POLICY_2026_12_07 <= _known(policy)")  # fmt: skip
    built = {}
    with patched(tr, "iwslt_if_train", lambda base, **k: None), keep_anchors:
        for pol in (ANCHORED, GATED):
            try:
                (built[pol],) = [t for t in _build(tr, pol)["tasks"] if t.source.task == "s2tt"]
            except Exception as e:  # the mutant builds an anchored + gated task, which validation refuses
                built[pol] = f"{type(e).__name__}: {e}"
    a, g = built[ANCHORED], built[GATED]
    check(not isinstance(a, str) and a.source.anchored and a.reward.terms[0].term.fuse == "anchored_min",
          "2 12-14b: anchored, anchored_min (unchanged)")  # fmt: skip
    check(not isinstance(g, str) and not g.source.anchored and g.reward.terms[0].term.fuse == "gated_mean",
          f"2 12-15: unanchored, gated_mean ({g if isinstance(g, str) else g.reward.terms[0].term.fuse})")  # fmt: skip
    ins = {"asr": {"en": ("a",)}, "sqa": {"en": ("a",)}, "s2tt": {f"{x}:en": ("a",) for x in ("de", "it", "zh")},
           "qe": {f"{x}:en": ("{a} {b}",) for x in ("de", "it", "zh")}}  # fmt: skip
    plain = iwslt_if_tasks({t: ("/dev/null/x",) for t in ins}, ins, policy=GATED)
    variants = {"plain": plain, "anchored": anchor_s2tt(plain), "gated": gate_s2tt(plain)}
    src = "    anchored, gated = iwslt_s2tt_anchored(policy), iwslt_s2tt_lang_gated(policy)\n"
    refused = {}
    with mutant_if(mutant == "no_check", J, "check_iwslt_anchors", src, "    anchored, gated = False, False\n"):
        for name, tasks in variants.items():
            try:
                J.check_iwslt_anchors(GATED, tasks)
                refused[name] = False
            except ValueError:
                refused[name] = True
    check(refused == {"plain": True, "anchored": True, "gated": False},
          f"2 check at 12-15 refuses the plain mean and the anchors, takes the gate ({refused})")  # fmt: skip


# -------------------------------------------------------------------------------------------------- 3. S2TT only
def check_s2tt_only(mutant: str | None) -> None:
    from speech_llm.full_duplex.common.rl_spec import iwslt as I
    from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_iwslt as tr

    fixed = mutant_if(mutant == "fixed_accum", I, "iwslt_if_train", "grad_accum=n_tasks * groups_per_task",
                      "grad_accum=4 * groups_per_task")  # fmt: skip
    with fixed:
        got = _build(tr, GATED, task_names=("s2tt",), groups_per_task=8, balance=None)
    tasks, train, sched, card = got["tasks"], got["train"], got["schedule"], got["card"]
    check([t.source.task for t in tasks] == ["s2tt"], f"3 one task: {[t.source.task for t in tasks]}")
    check(len(sched.order) == 8 and len(set(sched.order)) == 1, f"3 cycle: {sched.order}")
    check(train.grad_accum == 8 and train.num_samples == 8 and train.task_balance is None,
          f"3 train: grad_accum {train.grad_accum}, G {train.num_samples}, balance {train.task_balance}")  # fmt: skip
    check("S2TT en->de/it/zh only" in card["change"] and "0 unless the text stream is in the target" in card["change"],
          f"3 card: {card['change'][:160]}")  # fmt: skip


# ----------------------------------------------------------------------------------------------- 4. language check
#: (language, text, in that language): rows of the measurement in ``reply_in_lang``'s docstring
LANG_CASES = [
    ("de", "Viele Urlauber, die ins Ausland reisen, sparen durch den Kauf einer Pauschalreise Geld.", True),
    ("de", "Jetzt war unser Bild in Ordnung.", True),
    ("de", "Many holidaymakers who travel abroad save money by buying a package holiday", False),
    ("de", "Clara glanced round negligently.", False),
    ("de", "Anyone know Marjorie?", False),
    ("it", "A migliaia hanno dovuto chiudere, privando così intere comunità dell’accesso a servizi vitali.", True),
    ("it", "All these factors will accelerate warming.", False),
    ("it", "Don't stop.", False),  # an English contraction is no Italian elision
    ("it", "l’Unione europea", True),
    ("zh", "博物馆周一闭馆。", True),
    ("zh", "The museum is closed on Mondays.", False),
]


def check_lang(mutant: str | None) -> None:
    import speech_llm.full_duplex.common.tasks.iwslt.tasks as T
    from speech_llm.full_duplex.moshi_family.rl.rewards import iwslt_reward as R

    tie = mutant_if(mutant == "tie_passes", T, "reply_in_lang", 'return target > sum(w in markers["en"]',
                    'return target >= sum(w in markers["en"]')  # fmt: skip
    elision = mutant_if(mutant == "any_elision", T, "reply_in_lang",
                        r"(?:l|dell|all|dall|nell|sull|coll|un|quest|quell|bell|sant)", r"[^\W\d_]+")  # fmt: skip
    with tie, elision:
        wrong = [(lang, x) for lang, x, want in LANG_CASES if T.reply_in_lang(x, lang) != want]
        gate_wrong = [(lang, x) for lang, x, want in R.GATE_CASES if R.lang_gate(x, {"tgt_lang": lang}) != want]
        r = R.IwsltReward("s2tt", asr=ListAsr([]), judge=R.JudgeSettings("m", "u"), fuse="gated_mean")
        got, fails = {}, []
        with patched(R.IwsltReward, "judge", lambda self, h, m: R.Verdict(4 if h.strip() == m["reference"] else 0)):
            R._s2tt_selftest(r, False, got, fails)
    check(not wrong, f"4 measured cases all right ({wrong})")
    check(not gate_wrong, f"4 start-up gate cases all right ({gate_wrong})")
    check(got.get("gate_wrong") == 0 and not [f for f in fails if f.startswith("language gate")],
          f"4 the gated self-test runs the gate: {got.get('gate_wrong')} wrong")  # fmt: skip


CASES = {
    check_gate: ("no_gate",),
    check_lang: ("tie_passes", "any_elision"),
    check_policy: ("no_gate_policy", "no_check"),
    check_s2tt_only: ("fixed_accum",),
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

"""Guard: self-play GRPO rollouts hear the partner at the training alignment with ``partner_aligned`` (2026-12-07).

The default exchange (``PpxSelfPlayGenerator``, every run before ``RL2_POLICY_2026_12_07``) feeds a listener its
partner's output of step ``t`` (frame ``t - 1``) as user frame ``t + 1``: 2 frames late,
while training has both channels of a frame at lag 0.
``partner_aligned=True`` (``rl.rollouts.aligned_exchange``) writes partner frame ``f`` as user frame ``f``;
the web channel's delay comes on top, the Mimi round trip needs one frame (its causal minimum).

Through the REAL ``PpxSelfPlayGenerator._run`` on the tiny random PersonaPlex LM of ``check_ppx_selfplay_rl`` (real
LMModel + LMGen, float64): each listener's recorded backbone input, column by column, against the frames its partner
passed on (its own recorded agent rows; a recording where one plays), for every lag 0..4, both directions, every
codebook (``q`` sits at column ``f + 1 + delay_q``). Prompts of different lengths per side and per conversation.

  [1] the partner types: the shared policy, two players, a frozen-base partner (partner mix ``base``: rows gated), a
      recorded partner (partner mix ``recorded``, side B from ``start``), a per-side handover prefix (both sides start
      inside a recorded opening, each hands over at its own frame): aligned at lag 0 (the old exchange: 2 for live
      partners, 1 for the recordings: no single lag). The teacher-forced log-probs of the inputs the exchange wrote
      equal the sampler's.
  [2] the channels: the web channel on codes with a 160 ms delay: aligned 2, old 4; the Mimi round trip (stub Mimi
      that re-encodes a frame's mean): aligned 1, old 2; listener corruption (random fill in 2 codebooks): aligned at
      lag 0 on the clean frames, a corrupted frame silent (random codes in the first 2 codebooks, the others heard).
  [3] the policy: ``partner_aligned`` from RL2_POLICY_2026_12_07 (``rl_spec.policy``, the preset's self-play rollout),
      default off and unhashed; ``rules.check_partner_aligned`` refuses a PersonaPlex self-play arm at that epoch
      without it, Haru refuses the key (not built there), the V1 lowering refuses it.
  [4] CAN FAIL: source mutants each break [1] or [2]: the heard column one column late (``write_heard_column``), the
      partner's codebooks stored without their delay, the recorded partner's frames dropped, the corruption read one
      frame late.

moshi_family venv, CPU, ~2 min:
    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/rl/rollouts/check_ppx_selfplay_aligned.py'
"""

import contextlib
import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tests/rl/rollouts: the tiny-model fixture
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # tests/: _guardlib

import numpy as np  # noqa: E402
import torch  # noqa: E402

import check_ppx_selfplay_rl as fx  # noqa: E402  (the tiny PersonaPlex fixture; sets float64)
from _guardlib import source_mutant  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts import aligned_exchange as ax  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts import ppx_selfplay as ps  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rollouts.conversation_prefix import PrefixDraw, RecordedDraw  # noqa: E402

N_CB = 8
G, C = 2, 6
FAILS: list[str] = []


def check(ok, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def quiet():
    return contextlib.redirect_stdout(open(os.devnull, "w"))


def make_gen(aligned: bool, *, players=1, partner=None, roundtrip=False, base=False):
    torch.manual_seed(5)
    ms = [fx.make_model(sampling=True) for _ in range(players)]
    if roundtrip:
        ms[0].mimi = fx.RoundMimi()
    with quiet():
        gen = ps.PpxSelfPlayGenerator(ms, num_samples=G, convs_per_call=C, conversation_s=fx.CONV_S, partner=partner,
                                      partner_aligned=aligned)  # fmt: skip
    gen._group, gen.mask_enabled = G, True
    if base:  # the tiny LM has no LoRA: a gate tensor stands in (the rows run as any rows)
        gen._gates = {(0, C): torch.ones(2 * C, dtype=torch.bool)}
    return gen


def convs_of(gen, kind=None):
    r = np.random.default_rng(9)
    convs = [{"prompts": a.meta["prompts"], "voices": a.meta["voices"]} for a, _ in gen._pairs(fx.scenario_pairs())
             for _ in range(G)]  # fmt: skip
    for k, c in enumerate(convs):
        if kind == "base" and k % 2 == 0:
            c["base"] = True
        if kind == "recorded" and k >= G:
            c["recorded"] = RecordedDraw(codes=torch.as_tensor(r.integers(0, 2048, (N_CB, 40))), words=[], prefix=None,
                                         row_id="r", offset_s=0.0)  # fmt: skip
        if kind == "handover":
            pa, pb = 3 + (k // G) % 3, 6 - (k // G) % 3  # per-side handovers, differing by scenario
            agent = [torch.as_tensor(r.integers(0, 2048, (N_CB, n))) for n in (pa, pb)]
            blocks = []
            for s, n in enumerate((pa, pb)):
                other = agent[1 - s]
                user = torch.cat([other, other[:, -1:].expand(N_CB, max(0, n - other.shape[1]))], 1)[:, :n]
                blocks.append(torch.cat([torch.full((1, n), fx.TEXT_PADDING_ID), agent[s], user]).long())
            c["prefix"] = PrefixDraw(blocks=tuple(blocks), words=((), ()), row=k, row_id="p", offset_s=0.0,
                                     prefix_s=min(pa, pb) / fx.FR, swapped=False, lens=(pa, pb))  # fmt: skip
    return convs


def run(gen, convs):
    with quiet():
        o = gen._run(convs, round(fx.CONV_S * fx.FR))
    return o


def passed(gen, convs, o, s: int):
    """Per conversation, side ``s``'s passed frames ``[C, 8, steps]`` (what a partner hears at lag 0) from its recorded
    agent rows (column ``f + 1 + delay``), silence before it speaks, a recording where one plays; None where unknown."""
    ins = o["inputs"][s]
    T = ins.shape[-1]
    sil = gen.players[0].lm_gen._encode_zero_frame()[0, :, 0]
    d = list(gen.players[0].lm_gen.lm_model.delays[1 : 1 + N_CB])
    speaks = gen._speaks_from(convs, o["lens"])[s]
    out = torch.full((len(convs), N_CB, T), -1, dtype=torch.long)
    for c in range(len(convs)):
        for q in range(N_CB):
            for f in range(T):
                i = f + 1 + d[q]
                if f < int(speaks[c]):
                    out[c, q, f] = sil[q]
                elif 0 <= i < T:
                    out[c, q, f] = ins[c, 1 + q, i]
        rec = convs[c].get("recorded")
        if s == 1 and rec is not None:
            st = int(o["start"][c])
            k = min(rec.codes.shape[1], T - st)
            out[c, :, st : st + k] = rec.codes[:, :k]
    return out


def lags(gen, convs, o, *, roundtrip=False, corrupt=None) -> tuple[list[int], int]:
    """-> (the lags L in 0..4 at which every listener user slot of frame f >= its hear-from frame equals its partner's
    passed frame f - L, both directions; the slots compared at the first). ``roundtrip``: the stub Mimi's re-encoding
    (every codebook = round(mean of the frame)); ``corrupt``: the corruption (masked frames checked as such)."""
    d = list(gen.players[0].lm_gen.lm_model.delays[1 : 1 + N_CB])
    lens = o["lens"]
    handover = torch.tensor([c.get("prefix") is not None and c["prefix"].lens is not None for c in convs])
    sil = gen.players[0].lm_gen._encode_zero_frame()[0, :, 0]
    P = [passed(gen, convs, o, s) for s in (0, 1)]
    speaks = gen._speaks_from(convs, lens)
    found, counts = [], {}
    for L in range(5):
        ok, n = True, 0
        for me in (0, 1):
            ins, src = o["inputs"][me], P[1 - me]
            T = ins.shape[-1]
            hear_from = torch.where(handover, torch.minimum(lens[0], lens[1]), lens[me])
            for c in range(len(convs)):
                for q in range(N_CB):
                    for f in range(int(hear_from[c]), int(o["end"][c])):
                        i, g = f + 1 + d[q], f - L
                        if not (0 <= i < T and g >= 0) or (src[c, :, g] < 0).any():
                            continue
                        want = src[c, q, g]
                        if roundtrip and g == int(speaks[1 - me][c]) - 1:
                            continue  # the old exchange unmutes a speaker one frame early (its step, not its frame)
                        if roundtrip:  # a muted speaker decodes to zeros: code 0
                            mean = src[c, :, g].double().mean() if g >= int(speaks[1 - me][c]) else torch.tensor(0.0)
                            want = torch.round(mean).clamp(0, 2047).long()
                        if corrupt is not None and bool(corrupt["mask"][me][c, f]):
                            if bool(corrupt["rand"][me][c, f]):
                                if q < 2:
                                    continue  # random codes
                            else:
                                want = sil[q]
                        n += 1
                        ok &= int(ins[c, 9 + q, i]) == int(want)
        counts[L] = n
        if ok and n:
            found.append(L)
    return found, (counts[found[0]] if found else 0)


def measure(aligned: bool, kind=None, **kw):
    gen = make_gen(aligned, **kw)
    convs = convs_of(gen, kind)
    o = run(gen, convs)
    cor = gen._corrupt
    return lags(gen, convs, o, roundtrip=kw.get("roundtrip", False), corrupt=cor)


WEB = {"web": {"delay": {"min_ms": 160.0, "max_ms": 160.0}}}
SPAN = {"span_mask": {"time_frac": 0.3, "min_s": 0.16, "max_s": 0.4, "fill": "random", "codebooks": 2}}


def check_partner_types() -> None:
    cases = [("shared policy", {}, None, [2]), ("two players", {"players": 2}, None, [2]),
             ("frozen-base partner", {"base": True}, "base", [2]), ("recorded partner", {}, "recorded", None),
             ("per-side handover prefix", {}, "handover", None)]  # fmt: skip
    for label, kw, kind, old_want in cases:
        new, n_new = measure(True, kind, **kw)
        old, _ = measure(False, kind, **kw)
        old_ok = old == old_want if old_want is not None else 0 not in old
        check(new == [0] and n_new > 0 and old_ok, f"[1] {label}: aligned lag {new} ({n_new} slots), old {old}")


def check_channels() -> None:
    new, n = measure(True, partner=WEB)
    old, _ = measure(False, partner=WEB)
    check(new == [2] and old == [4], f"[2] web channel on codes, 160 ms: aligned lag {new} ({n} slots), old {old}")
    rt = {"mimi_roundtrip": True}
    new, n = measure(True, partner=rt, roundtrip=True)
    old, _ = measure(False, partner=rt, roundtrip=True)
    check(new == [1] and old == [2], f"[2] Mimi round trip: aligned lag {new} ({n} slots), old {old}")
    new, n = measure(True, partner=SPAN)
    check(new == [0] and n > 0, f"[2] listener corruption: aligned lag {new} on clean frames, corrupted ones as drawn "
                                f"({n} slots)")  # fmt: skip


def check_logprob() -> None:
    """Teacher-forced log-probs of the recorded (exchange-written) inputs == the sampler's, per row;
    a target row shifted by a frame must break it."""
    gen = make_gen(True, partner=SPAN)
    convs = convs_of(gen, "handover")
    o = run(gen, convs)
    worst, shifted = 0.0, 0.0
    for s in (0, 1):
        for c in range(len(convs)):
            r = gen._rows(o, s, c)
            codes = r["codes"][None]
            sh = codes.clone()
            sh[:, fx.TARGET_ROW] = torch.roll(sh[:, fx.TARGET_ROW], 1, dims=1)
            with torch.no_grad():
                for x, acc in ((codes, "worst"), (sh, "shifted")):
                    lp, mask = gen.text_logprobs(x, side=s)
                    d = float(torch.nan_to_num((lp[0] - r["sample_logp"]).abs() * mask[0], nan=1e9).max())
                    worst, shifted = (max(worst, d), shifted) if acc == "worst" else (worst, max(shifted, d))
    check(worst < 1e-4 < shifted, f"[1] log-prob parity under the aligned exchange (handover prefix, corruption): max "
                                  f"|diff| {worst:.2e}; a shifted target {shifted:.2e}")  # fmt: skip


def check_policy() -> None:
    from speech_llm.full_duplex.common.rl_spec import lower, presets, rules
    from speech_llm.full_duplex.common.rl_spec import policy as P
    from speech_llm.full_duplex.common.rl_spec.components import SelfPlayRollout

    on = {p: P.partner_aligned(p) for p in (P.RL2_POLICY_2026_12_05, P.RL2_POLICY_2026_12_07)}
    task = presets.selfplay_task(P.RL2_POLICY_2026_12_07, scenarios="x", graded_on="text")
    old_task = presets.selfplay_task(P.RL2_POLICY_2026_12_05, scenarios="x", graded_on="text")
    hashed = "partner_aligned" in task.rollout.hash_dict() and "partner_aligned" not in old_task.rollout.hash_dict()
    haru_task = presets.selfplay_task(P.RL2_POLICY_2026_12_07, scenarios="x", graded_on="text", partner_aligned=False)
    hashed = hashed and not haru_task.rollout.partner_aligned
    check(on == {P.RL2_POLICY_2026_12_05: False, P.RL2_POLICY_2026_12_07: True} and task.rollout.partner_aligned
          and not SelfPlayRollout().partner_aligned and hashed,
          f"[3] partner_aligned from RL2_POLICY_2026_12_07 {on}, preset on (a Haru arm passes False), default off and "
          "unhashed")  # fmt: skip
    model = presets.personaplex(P.RL2_POLICY_2026_12_07)
    refused = []
    for what, fn in (
        ("PersonaPlex arm without it", lambda: rules.check_partner_aligned(P.RL2_POLICY_2026_12_07, model, [old_task])),
        ("Haru with it", lambda: rules.check_haru_selfplay(task)),
        ("V1 lowering", lambda: lower._selfplay_common(task, None)),
    ):
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (ValueError / NotLowerable: the message names the key)
            refused.append(what if "partner_aligned" in str(e) else f"{what}: {e}")
    rules.check_partner_aligned(P.RL2_POLICY_2026_12_07, model, [task])  # accepted
    rules.check_partner_aligned(P.RL2_POLICY_2026_12_05, model, [old_task])  # an older arm: not required
    rules.check_partner_aligned(P.RL2_POLICY_2026_12_07, object(), [haru_task])  # not PersonaPlex: not required
    rules.check_haru_selfplay(haru_task)
    check(refused == ["PersonaPlex arm without it", "Haru with it", "V1 lowering"], f"[3] refused: {refused}")


def check_mutants() -> None:
    muts = [
        (ax, "write_heard_column", "c = int(st.offset_cpu) - 1", "c = int(st.offset_cpu) - 2", {}, None,
         "heard column one column late"),
        (ax.AlignedExchange, "_read_passed", "self.P[s][:, qs, pos - d] = col", "self.P[s][:, qs, pos] = col", {},
         None, "codebooks stored without their delay"),
        (ax.AlignedExchange, "_read_passed", "if self.rec is not None:", "if False:", {}, "recorded",
         "recorded partner dropped"),
        (ax.AlignedExchange, "_corrupted", 'self.cor["mask"][s][:, f]', 'self.cor["mask"][s][:, max(f - 1, 0)]',
         {"partner": SPAN}, None, "corruption one frame late"),
    ]  # fmt: skip
    for owner, name, old, new, kw, kind, what in muts:
        with source_mutant(owner, name, old, new):
            got, _ = measure(True, kind, **kw)
        check(got != [0], f"[4] CAN FAIL: mutant {what} -> lags {got}")


if __name__ == "__main__":
    check_partner_types()
    check_channels()
    check_logprob()
    check_policy()
    check_mutants()
    if FAILS:
        print(f"\nFAILED ({len(FAILS)}):\n  " + "\n  ".join(FAILS))
        sys.exit(1)
    print("\nALL CHECKS PASSED")

"""Guard: self-play GRPO on PersonaPlex (``rl.rollouts.ppx_selfplay`` + ``rl.rewards.selfplay``) samples the
conversations the self-play benchmark samples, scores them under the distribution it sampled from, and routes each
side's update to that side's policy.

Through the REAL ``PpxSelfPlayGenerator`` on tiny random PersonaPlex LMs (real LMModel + LMGen, float64, stub Mimi,
a stub tokenizer through the real ``encode_system_prompt``), conversations whose two sides have prompts of DIFFERENT
lengths (and different lengths across rows):

  1. REFERENCE PARITY. Greedy (audio argmax, text top-k 1), the generator's per-side audio output over the
     conversation equals ``personaplex.selfplay.converse_batched`` (the benchmark's worker) token for token, and its
     sampled text equals the reference's text shifted by ``max_delay`` -- for the SHARED policy (one LMGen, 2C rows)
     and for TWO players. CAN FAIL: without the prompt forcing (``_force_rows`` a no-op), or with each side hearing
     itself (the heard rows swapped), parity breaks.
  2. LOG-PROB PARITY. Sampling on: the teacher-forced log-prob (``text_logprobs`` over the row's recorded inputs from
     the first backbone call) of every trained token == the sampler's, max |diff| < 1e-4; the input text row at t+1
     == the token sampled at t over the trained span; the trained span starts at the prompt's length L (a step's
     token is the next step's input, so samples before L are overwritten) and the targets before it are PAD. CAN
     FAIL: targets shifted by a frame, or the prompt frames dropped from the forward.
  3. ROUTING (two players). Through the REAL ``RLTrainer._grpo_update``: a side-B group's loss puts gradient on
     player B only (exactly zero on A), and a side-A group's on A only. CAN FAIL: every side routed to player 0.
  4. REWARD. ``SelfPlayJudgeReward`` with a stub judge: one call per CONVERSATION (not per side); side A gets
     adherence_a, side B adherence_b, both the shared coherence / responsiveness; a failed call gets the group mean
     (zero advantage); ``render_message`` / ``parse_reply`` / ``two_sided_transcript`` equal the i6 originals
     (``selfplay_bench`` / ``selfplay_judge``, cut out by AST: those modules import sisyphus) on real inputs.
  5. SOURCE. A then B of one scenario per two draws; the length curriculum is constant within a step, rises
     linearly to the end length; the probe gets the end length; ``seek`` resumes at the same draw.
  6. EARLY STOP (``stop_silent_s``, 2026-10-26; per conversation 2026-10-27). All-silent calls stop early, rows cut
     there keep log-prob parity, the probe runs the whole slot; each conversation ends at its own stop (``conversation_
     stops``), and inside a scenario a stopped row's targets after its end are PAD and it trains nothing there (tokens
     nor PAD weight) while the others run on. CAN FAIL: stop off, or speech, -> no stop; the old call-wide rule ->
     conversations end late; the post-end padding dropped, or the own-end cutoff dropped (each caught on its own).
  7. WEB CHANNEL (``partner["web"]``, ``rl.rollouts.web_channel``). On codes a 160 ms delay: what each side's LMGen is
     fed at step t == its partner's output of t - 3 (none: t - 1); the probe hears as before. CAN FAIL: the codes
     channel unset -> not delayed.
  8. OVERLAPPED ROUND TRIP (the web spec's ``overlap``, rl_v2.md "Overlapped channel"). With a Mimi round trip and a
     waveform web channel (libopus, NS, gain, delay, loss), ``overlap`` gives exactly the rollout of the plain round
     trip fed each side's output one frame late (a silent inactive frame first): every step's LMGen input, the
     recorded rows and samples, the stored speaker audio (at the step it was produced) and the web stats; the probe
     hears the plain channel. CAN FAIL: the audio stored at the step it was heard.

  9. TWO-LANE PREFILL (2026-12-14). Two players, sampling, prompt prefill vs stepped: random state after the call and
     every row's live outputs equal. CAN FAIL: each lane flushing its deferred draws right before its own first
     stepped frame.

``--prompt-prefill`` (2026-12-14, ``FastTrainPerf.rollout_prompt_prefill``): every check with the generator prefilling
the steps all rows of both sides spend in their prefixes (``ppx_rollout`` "Prompt prefill"); the ``no_force`` mutant is
then refused (an unforced prompt frame cannot be prefilled).

moshi_family venv, CPU, ~1 min:
    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/rl/rollouts/check_ppx_selfplay_rl.py \\
        [--prompt-prefill]'
"""

import ast
import contextlib
import copy
import json
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))

import numpy as np
import torch

from speech_llm.full_duplex.internal_models.personaplex import selfplay as sp
from speech_llm.full_duplex.internal_models.personaplex.components import encode_system_prompt
from speech_llm.full_duplex.internal_models.personaplex.models import loaders
from speech_llm.full_duplex.internal_models.personaplex.models.lm import LMGen, LMModel
from speech_llm.full_duplex.moshi_family.rl.rollouts import ppx_rollout as pr
from speech_llm.full_duplex.moshi_family.rl.rollouts import ppx_selfplay as ps
from speech_llm.full_duplex.moshi_family.rl.rollouts import selfplay_rollouts as spr
from speech_llm.full_duplex.moshi_family.rl.rollouts.ppx_policy import TARGET_ROW
from speech_llm.full_duplex.moshi_family.rl.rollout import AXIS_SELFPLAY, Segment
from speech_llm.full_duplex.moshi_family.rl.rewards.selfplay.judge_message import render_message
from speech_llm.full_duplex.moshi_family.rl.rewards.selfplay.reward import SelfPlayJudgeReward, parse_reply
from speech_llm.full_duplex.moshi_family.rl.rewards.selfplay.transcript import two_sided_transcript
from speech_llm.full_duplex.moshi_family.training.train_data_common import TEXT_PADDING_ID
sys.path.insert(0, __file__.rsplit("/", 3)[0])  # the tests/ root: _guardlib, _launcher_readers, _loss_fixture
from _guardlib import source_mutant

torch.set_default_dtype(torch.float64)
SR, FR = 24000, 12.5
FS = int(SR / FR)
SIL = 2
CONV_S = 1.2  # 15 frames
KW = dict(loaders._lm_kwargs)
KW.update(
    dim=64, num_heads=4, num_layers=2, hidden_scale=2.0, text_card=100, context=256, depformer_dim=32,
    depformer_dim_feedforward=64, depformer_num_heads=2, depformer_num_layers=1, dep_q=16,
)  # fmt: skip
I6 = os.path.join(os.getcwd(), "recipe", "i6_experiments", "users", "dorian_koch", "speech_llm")
FD = os.path.join(os.getcwd(), "recipe", "speech_llm", "full_duplex")
FAIL: list = []
#: ``--prompt-prefill``: every generator here prefills its prompt steps (module docstring)
PREFILL = "--prompt-prefill" in sys.argv


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}".rstrip(), flush=True)
    if not ok:
        FAIL.append(name)


class StubMimi(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._streaming_state = None
        self.frame_rate, self.sample_rate = FR, SR

    def encode(self, x):
        raise AssertionError("self-play never encodes audio")

    def decode(self, codes):
        v = codes.to(torch.float32).mean(1, keepdim=True) / 2048.0
        return v.expand(-1, -1, FS).contiguous()

    def reset_streaming(self):
        pass

    def streaming_forever(self, _b):
        pass

    def _stop_streaming(self):
        pass


class StubTok:
    """Ids 4..99 (never PAD 3 / EPAD 0): a word's id from its characters; pieces "▁w<i>"."""

    def encode(self, text):
        return [4 + (sum(map(ord, w)) % 90) for w in text.split()]

    def id_to_piece(self, i):
        return f"▁w{i}"


_BASE = {}


def make_model(seed=0, sampling=False, perturb=0.0):
    if seed not in _BASE:
        torch.manual_seed(seed)
        _BASE[seed] = LMModel(device="cpu", dtype=torch.float64, **KW).eval()
    lm = copy.deepcopy(_BASE[seed])
    if perturb:
        with torch.no_grad():
            lm.text_linear.weight.add_(perturb)
    for n, p in lm.named_parameters():  # as the launcher: never the input embeddings
        p.requires_grad = not n.split(".")[0].endswith("emb")
    # greedy = sampling with top-k 1 for text AND audio (LMGen only calls the recording text sampler when sampling)
    g = LMGen(lm, device="cpu", use_sampling=True, audio_silence_frame_cnt=SIL, sample_rate=SR, frame_rate=FR)
    g.streaming_forever(1)
    if not sampling:
        g.top_k_text, g.top_k = 1, 1
    return types.SimpleNamespace(
        lm_gen=g, mimi=StubMimi(), other_mimi=StubMimi(), text_tokenizer=StubTok(), sample_rate=SR, device="cpu"
    )


def scenario_pairs():
    """Three scenarios: the two sides' prompts and voices differ in length, and across scenarios."""
    r = np.random.default_rng(5)
    specs = [("one two three", "alpha beta gamma delta epsilon zeta", 5, 4),
             ("a much longer prompt for side a here ok", "short b", 3, 6),
             ("mid size prompt text", "another mid size prompt", 4, 4)]  # fmt: skip
    out = []
    for i, (pa, pb, va, vb) in enumerate(specs):
        voices = (r.integers(0, 2048, (8, va)), r.integers(0, 2048, (8, vb)))
        meta = {"scenario_id": f"s{i}", "scenario": f"s{i}", "category": "topic", "prompts": (pa, pb), "voices": voices,
                "conversation_s": CONV_S}  # fmt: skip
        out += [Segment(segment_id=f"s{i}:{'ab'[s]}", axis=AXIS_SELFPLAY, meta={**meta, "side": s}) for s in (0, 1)]
    return out


def selfplay_gen(*a, prefill: bool | None = None, **k) -> ps.PpxSelfPlayGenerator:
    """A ``PpxSelfPlayGenerator``; ``prefill`` (default: ``--prompt-prefill``) sets its prompt prefill."""
    gen = ps.PpxSelfPlayGenerator(*a, **k)
    gen.prompt_prefill = PREFILL if prefill is None else prefill
    return gen


def quiet():
    return contextlib.redirect_stdout(open(os.devnull, "w"))


# ---- 1. reference parity -------------------------------------------------------------------------------------------
def reference(models_ab, convs, n_frames):
    """``converse_batched`` (the benchmark worker) on the same conversations: per side codes / text [C, ...]."""
    tok = StubTok()
    with quiet():
        ((ca, ta), (cb, tb)), _ = sp.converse_batched(
            *models_ab,
            voices_a=[c["voices"][0] for c in convs],
            texts_a=[encode_system_prompt(tok, c["prompts"][0]) or [] for c in convs],
            voices_b=[c["voices"][1] for c in convs],
            texts_b=[encode_system_prompt(tok, c["prompts"][1]) or [] for c in convs],
            n_frames=n_frames,
            silence_frames=SIL,
        )
    return (ca, ta), (cb, tb)


def gen_outputs(players, segs, mutant=None):
    G, C = 2, 6
    gen = selfplay_gen(players, num_samples=G, convs_per_call=C, conversation_s=CONV_S)
    pairs = gen._pairs(segs)
    convs = [{"prompts": a.meta["prompts"], "voices": a.meta["voices"]} for a, _ in pairs for _ in range(G)]
    saved = sp._force_rows
    if mutant == "no_force":
        sp._force_rows = lambda *a, **k: None
    if mutant == "self_hear":
        for p in gen.players:
            orig = p.lm_gen.step

            def step(heard, _orig=orig, _p=p):
                if len(_p.sides) == 2:
                    heard = torch.cat([heard[C:], heard[:C]])  # each side hears its own previous output
                return _orig(heard)

            p.lm_gen.step = step
    try:
        o = gen._run(convs, round(CONV_S * FR))
    finally:
        sp._force_rows = saved
    return gen, o, convs


def parity(players_fn, label, mutant=None):
    segs = scenario_pairs()
    gen, o, convs = gen_outputs(players_fn(), segs, mutant)
    n = round(CONV_S * FR)
    (ca, ta), (cb, tb) = reference((make_model(), make_model()), convs, n)
    md = gen.players[0].lm_gen.max_delay
    audio_ok, text_ok = True, True
    for s, (rc, rt) in enumerate(((ca, ta), (cb, tb))):
        for c in range(len(convs)):
            st, e = int(o["start"][c]), int(o["end"][c])
            mine = o["audio"][s][c, :, st:e].numpy()
            audio_ok &= bool(np.array_equal(mine, rc[c].astype(np.int64)))
            y = o["sampled"][s][c].numpy()
            # reference text at step t is LMGen's delayed output: the merged token of step t - max_delay, the free
            # sample from the row's prompt length L on
            L = int(o["lens"][s][c])
            k0 = max(0, L - (st - md))
            text_ok &= bool(np.array_equal(y[st - md + k0 : e - md], rt[c][k0:])) and k0 < e - st
    return audio_ok, text_ok


def check_parity():
    def shared():
        return [make_model()]

    def two():
        return [make_model(), make_model()]

    for label, fn in (("shared", shared), ("two players", two)):
        a, t = parity(fn, label)
        check(f"reference parity ({label}): audio", a)
        check(f"reference parity ({label}): text (shifted by max_delay)", t)
    for mutant in ("no_force", "self_hear"):
        try:
            a, t = parity(shared, "shared", mutant)
            got = f"(audio {a}, text {t})"
        except RuntimeError as e:  # prompt prefill: an unforced prompt frame is refused
            if not PREFILL:
                raise
            a, t, got = False, False, f"({type(e).__name__}: {e})"
        check(f"reference parity can fail: mutant {mutant}", not (a and t), got)


# ---- 2. log-prob parity --------------------------------------------------------------------------------------------
def worse(acc: float, d: float) -> float:
    """The running maximum discrepancy, NaN once any is NaN (``max(acc, nan)`` keeps ``acc``: a NaN log-prob passed)."""
    return float("nan") if acc != acc or d != d else max(acc, d)


def check_logprob():
    check("a NaN discrepancy fails the parity bound", not worse(worse(0.0, float("nan")), 1e-6) < 1e-4)
    segs = scenario_pairs()
    torch.manual_seed(11)
    with quiet():
        gen = selfplay_gen(
            [make_model(sampling=True)], num_samples=2, convs_per_call=6, conversation_s=CONV_S
        )
        import speech_llm.full_duplex.moshi_family.rl.rollouts.ppx_selfplay as mod

        orig = mod.PpxSelfPlayGenerator._batch
        assert "_batch" not in mod.PpxSelfPlayGenerator.__dict__, (
            "the driver (rl.rollouts.selfplay_rollouts) owns _batch"
        )
        keep = []

        def _batch(self, seg, side, conv, rows, ends=None, score=True):
            b = orig(self, seg, side, conv, rows, ends, score)
            b.stats["_slp"] = torch.stack([r["sample_logp"] for r in rows])
            b.stats["_L"] = rows[0]["L"]
            keep.append(b)
            return b

        mod.PpxSelfPlayGenerator._batch = _batch
        try:
            batches = list(gen.iter_generate(segs))
        finally:
            del mod.PpxSelfPlayGenerator._batch  # back to the inherited driver method (no shadow left)
    check(
        "one batch per (scenario, side), in order",
        [b.segment.segment_id for b in batches] == [s.segment_id for s in segs],
    )
    worst, textrow, span, worst_mut = 0.0, True, True, {"shift": 0.0, "no_prompt": 0.0}
    for b in batches:
        L, mask = b.stats["_L"], b.token_mask
        x, y = b.codes[:, :TARGET_ROW], b.codes[:, TARGET_ROW]
        span &= bool((y[:, :L] == TEXT_PADDING_ID).all()) and not bool(mask[:, :L].any()) and bool(mask[:, L:].any())
        textrow &= bool(torch.equal(x[:, 0, L + 1 :], y[:, L:-1]))
        side = b.segment.meta["side"]
        with torch.no_grad():
            lp, _ = gen.text_logprobs(b.codes, side=side)
            worst = worse(worst, float(((lp - b.stats["_slp"]).abs() * mask).max()))
            sh = b.codes.clone()
            sh[:, TARGET_ROW] = torch.roll(sh[:, TARGET_ROW], 1, dims=1)
            lp2, _ = gen.text_logprobs(sh, side=side)
            worst_mut["shift"] = worse(worst_mut["shift"], float(((lp2 - b.stats["_slp"]).abs() * mask).max()))
            cut = b.codes[:, :, L:]
            lp3, _ = gen.text_logprobs(cut, side=side)
            d = (lp3 - b.stats["_slp"][:, L:]).abs() * mask[:, L:]
            worst_mut["no_prompt"] = worse(worst_mut["no_prompt"], float(d.max()))
        # the batch's own fns are the ones the trainer uses
        with torch.no_grad():
            lpb, _ = b.logprob_fn(b.codes)
        worst = worse(worst, float(((lpb - b.stats["_slp"]).abs() * mask).max()))
    check("log-prob parity (teacher-forced == sampler)", worst < 1e-4, f"max |diff| = {worst:.2e}")
    check("text row: input t+1 == sampled t over the trained span", textrow)
    check("trained span starts at L (the prompt's length), PAD targets before", span)
    for k, v in worst_mut.items():
        check(f"log-prob parity can fail: mutant {k}", v > 1e-3, f"({v:.2e})")
    return gen, batches


# ---- 3. routing through the real trainer ---------------------------------------------------------------------------
def check_routing():
    from speech_llm.full_duplex.moshi_family.rl.grpo import GRPOConfig
    from speech_llm.full_duplex.moshi_family.rl.trainer import RLTrainer, RLTrainerConfig

    torch.manual_seed(12)
    pa, pb = make_model(sampling=True), make_model(sampling=True, perturb=0.01)
    results = {}
    for mutant in (None, "route_all_to_a"):
        with quiet():
            gen = selfplay_gen([pa, pb], num_samples=2, convs_per_call=2, conversation_s=CONV_S)
            if mutant:
                gen.side_player = {0: (0, 0), 1: (0, 0)}
            batches = list(gen.iter_generate(scenario_pairs()[:2]))
        params = [p for m in (pa, pb) for p in m.lm_gen.lm_model.parameters() if p.requires_grad]
        opt = torch.optim.SGD(params, lr=0.0)
        with tempfile.TemporaryDirectory() as d:
            tr = RLTrainer(
                core=pa.lm_gen.lm_model, generator=gen, reward_registry={}, ref_logprobs=None, optimizer=opt,
                base_lrs=[0.0], trainable_params=params, segment_source=None, save_fn=lambda *a: None,
                cfg=RLTrainerConfig(overlap_scoring=False, profile=False), grpo_cfg=GRPOConfig(), out_dir=d,
                log=lambda *_: None,
            )  # fmt: skip
            got = {}
            for b in batches:
                opt.zero_grad(set_to_none=True)
                comps = [{"adherence": float(k)} for k in range(len(b.rollouts))]
                tr._grpo_update("selfplay", b, comps)
                ga = sum(float(p.grad.abs().sum()) for p in pa.lm_gen.lm_model.parameters() if p.grad is not None)
                gb = sum(float(p.grad.abs().sum()) for p in pb.lm_gen.lm_model.parameters() if p.grad is not None)
                got[b.segment.meta["side"]] = (ga, gb)
        results[mutant] = got
    ok = results[None][0][0] > 0 and results[None][0][1] == 0 and results[None][1][0] == 0 and results[None][1][1] > 0
    check(
        "two players: each side's update reaches only its own player (real RLTrainer._grpo_update)",
        ok,
        str(results[None]),
    )
    m = results["route_all_to_a"]
    check("routing can fail: mutant route_all_to_a", not (m[1][0] == 0 and m[1][1] > 0), str(m))


# ---- 4. reward -----------------------------------------------------------------------------------------------------
def _dialogue_bindings(src, fname="<src>"):
    """The names a file's REAL ``dialogue_text`` import statements bind: exactly those ``ImportFrom`` nodes (any depth,
    ``speech_llm.full_duplex.`` stripped because ``full_duplex`` is on this guard's path) executed into a fresh dict.
    Nothing is injected: a name the file stopped importing is simply absent."""
    out = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == "dialogue_text":
            full = "speech_llm.full_duplex.common.scoring.dialogue_text"
            mod = ast.ImportFrom(module=full, names=node.names, level=0)
            exec(compile(ast.Module([ast.fix_missing_locations(mod)], []), fname, "exec"), out)
    return {k: v for k, v in out.items() if k != "__builtins__"}


def _is_dialogue_import(n):
    return isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[-1] == "dialogue_text"


def _bound(body):
    return {a.asname or a.name for n in body if _is_dialogue_import(n) for a in n.names}


def _try_branches_cover(src, needed):
    """EVERY import path of the file binds ``needed``: each ``try`` that holds a ``dialogue_text`` import must bind all
    of them in its body AND in each ``except`` handler (a branch binding fewer, or nothing, fails: the manager env takes
    the handler); a file without such a ``try`` must bind them at module level. At least one import path must exist."""
    tree = ast.parse(src)
    tries = [
        t
        for t in ast.walk(tree)
        if isinstance(t, ast.Try)
        and any(_is_dialogue_import(n) for b in [t.body, *[h.body for h in t.handlers]] for n in b)
    ]
    if not tries:
        return needed <= _bound(tree.body)
    return all(needed <= _bound(b) for t in tries for b in [t.body, *[h.body for h in t.handlers]])


def _read(p):
    with open(p) as fh:
        return fh.read()


def _i6_namespace(judge_src=None, bench_src=None):
    """The i6 originals, cut out by AST (``selfplay_bench`` / ``selfplay_judge`` import sisyphus). The shared transcript
    builder / parser come ONLY from what the real files' ``dialogue_text`` imports bind (``_dialogue_bindings``)."""
    judge = _dialogue_bindings(judge_src or _read(os.path.join(I6, "selfplay_judge.py")), "selfplay_judge.py")
    bench = _dialogue_bindings(bench_src or _read(os.path.join(I6, "selfplay_bench.py")), "selfplay_bench.py")
    ns = {"json": json, "hashlib": __import__("hashlib"), **bench}
    ns["EMPTY_TRANSCRIPT"] = judge["EMPTY_TRANSCRIPT"]  # KeyError = selfplay_judge no longer provides it
    ns["two_sided_transcript"] = judge["two_sided_transcript"]
    for fdir, fname, names in (
        (FD, "common/scoring/spj2_stats.py", ("SPJ2_METRICS",)),  # the pure spj2 statistics module owns the names
        (I6, "selfplay_bench.py", ("SPJ2_REASON_CHARS", "SPJ2_RUBRICS", "_ITEM_SCHEMA", "SPJ2_JSON_SCHEMA",
                                   "render_judge_message", "parse_judge_reply")),
    ):  # fmt: skip
        src = _read(os.path.join(fdir, fname))
        tree = ast.parse(src)
        for node in tree.body:
            tgt = (
                node.name
                if isinstance(node, ast.FunctionDef)
                else (
                    node.targets[0].id
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    else node.target.id
                    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                    else None
                )
            )
            if tgt in names:
                exec(compile(ast.Module([node], []), fname, "exec"), ns)
    return ns


class StubJudge(SelfPlayJudgeReward):
    def __init__(self, rubric, fail_keys=()):
        super().__init__(judge_model="stub", judge_base_url="http://none", rubric=rubric)
        self.calls, self.fail_keys = [], set(fail_keys)

    def judge_text(self, prompt_a, prompt_b, transcript, dur, n_a, n_b):
        self.calls.append(transcript)
        if any(k in transcript for k in self.fail_keys):
            return {"judged": None, "judge_raw": None, "judge_retries": 5, "error": "stub failure"}
        h = sum(map(ord, transcript))
        sc = {"adherence_a": 1 + h % 5, "adherence_b": 1 + (h // 5) % 5, "coherence": 1 + (h // 25) % 5,
              "responsiveness": 1 + (h // 125) % 5}  # fmt: skip
        return {
            "judged": {m: {"score": v, "reason": "r"} for m, v in sc.items()},
            "judge_raw": "{}",
            "judge_retries": 0,
            "error": "",
        }


def check_dialogue_imports():
    """The benchmark modules' and the reward's real imports provide the shared names (and a dropped name fails)."""
    judge_src = _read(os.path.join(I6, "selfplay_judge.py"))
    bench_src = _read(os.path.join(I6, "selfplay_bench.py"))
    selfplay_dir = os.path.join(FD, "moshi_family", "rl", "rewards", "selfplay")
    transcript_src = _read(os.path.join(selfplay_dir, "transcript.py"))
    reward_src = _read(os.path.join(selfplay_dir, "reward.py"))
    need_j, need_b = {"EMPTY_TRANSCRIPT", "two_sided_transcript"}, {"parse_reply"}
    check("selfplay_judge binds EMPTY_TRANSCRIPT + two_sided_transcript from dialogue_text on every import path",
          _try_branches_cover(judge_src, need_j))  # fmt: skip
    check("selfplay_bench binds the reply parser (as parse_reply) from dialogue_text on every import path",
          _try_branches_cover(bench_src, need_b))  # fmt: skip
    check("the reward's transcript module binds EMPTY_TRANSCRIPT + two_sided_transcript on every import path",
          _try_branches_cover(transcript_src, need_j))  # fmt: skip
    check("the reward binds parse_reply on every import path",
          _try_branches_cover(reward_src, need_b))  # fmt: skip
    handler_import = "from speech_llm.full_duplex.common.scoring.dialogue_text import"
    handler = [ln for ln in transcript_src.splitlines(keepends=True) if handler_import in ln]
    assert len(handler) == 1, "mutation anchor moved in selfplay/transcript.py (its dialogue_text import)"
    dropped = transcript_src.replace(handler[0], "pass\n", 1)
    check("CAN FAIL: the handler import replaced by pass is caught (a branch binding NOTHING)",
          not _try_branches_cover(dropped, need_j))  # fmt: skip
    one = transcript_src.replace(handler[0], f"{handler_import} EMPTY_TRANSCRIPT\n", 1)
    check("CAN FAIL: a handler binding only some of the names is caught", not _try_branches_cover(one, need_j))
    check(
        "CAN FAIL: selfplay_judge importing only EMPTY_TRANSCRIPT is caught",
        not _try_branches_cover(
            judge_src.replace(
                "    EMPTY_TRANSCRIPT as EMPTY_TRANSCRIPT,\n    two_sided_transcript,\n",
                "    EMPTY_TRANSCRIPT as EMPTY_TRANSCRIPT,\n",
            ),
            need_j,
        ),
    )
    check(
        "CAN FAIL: selfplay_bench without the parser import is caught",
        not _try_branches_cover(
            bench_src.replace("import parse_judge_reply as parse_reply", "import EMPTY_TRANSCRIPT"), need_b
        ),
    )
    dropped = judge_src.replace(
        "    EMPTY_TRANSCRIPT as EMPTY_TRANSCRIPT,\n    two_sided_transcript,\n",
        "    EMPTY_TRANSCRIPT as EMPTY_TRANSCRIPT,\n",
    )
    assert dropped != judge_src, "mutation anchor moved in selfplay_judge.py"
    try:
        _i6_namespace(judge_src=dropped)
        caught = False
    except KeyError:
        caught = True
    check("CAN FAIL: selfplay_judge without two_sided_transcript in its dialogue_text import is caught", caught)
    dropped = bench_src.replace("import parse_judge_reply as parse_reply", "import EMPTY_TRANSCRIPT")
    assert dropped != bench_src, "mutation anchor moved in selfplay_bench.py"
    check(
        "CAN FAIL: selfplay_bench without the parse_reply import is caught",
        "parse_reply" not in _dialogue_bindings(dropped),
    )
    anchor = "from speech_llm.full_duplex.common.scoring.dialogue_text import parse_judge_reply as parse_reply\n"
    dropped = reward_src.replace(anchor, "pass\n")
    assert dropped != reward_src, "mutation anchor moved in selfplay/reward.py"
    check("CAN FAIL: the reward missing parse_reply is caught",
          not _try_branches_cover(dropped, need_b))  # fmt: skip


def check_reward(gen, batches):
    check_dialogue_imports()
    ns = _i6_namespace()
    rubric = {
        "text": ns["SPJ2_RUBRICS"]["spj2_judge_v1"],
        "schema": ns["SPJ2_JSON_SCHEMA"],
        "metrics": list(ns["SPJ2_METRICS"]),
        "reason_chars": ns["SPJ2_REASON_CHARS"],
    }
    # copies == originals
    wa = [
        {"text": "hello", "start": 0.2, "end": 0.5},
        {"text": "there", "start": 0.6, "end": 0.9},
        {"text": "late", "start": 5.0, "end": 5.3},
        {"text": "out", "start": 61.0, "end": 61.2},
    ]
    wb = [{"text": "hi", "start": 0.4, "end": 0.6}, {"text": "{x}", "start": 3.0, "end": 3.2}]  # fmt: skip
    same = all(
        two_sided_transcript(a, b, 60.0) == ns["two_sided_transcript"](a, b, 60.0)
        for a, b in ((wa, wb), ([], []), (wb, wa))
    )
    check("two_sided_transcript == selfplay_judge's", same)
    kw = {
        "prompt_a": "Be {n_a} A.",
        "prompt_b": "B",
        "duration": 59.6,
        "n_a": 3,
        "n_b": 2,
        "transcript": two_sided_transcript(wa, wb, 60.0),
    }
    check(
        "render_message == render_judge_message",
        render_message(rubric["text"], **kw) == ns["render_judge_message"]("spj2_judge_v1", **kw),
    )
    good = json.dumps({m: {"reason": " a  b ", "score": 3} for m in rubric["metrics"]})
    same = parse_reply("x" + good + "y", rubric["metrics"], rubric["reason_chars"]) == ns["parse_judge_reply"](
        "x" + good + "y"
    )
    bad_ok = True
    for bad in (
        good.replace('"score": 3', '"score": 6', 1),
        good.replace('"score": 3', '"score": true', 1),
        "{}",
        "no json",
    ):
        e1 = e2 = None
        try:
            parse_reply(bad, rubric["metrics"], rubric["reason_chars"])
        except ValueError as e:
            e1 = type(e)
        try:
            ns["parse_judge_reply"](bad)
        except ValueError as e:
            e2 = type(e)
        bad_ok &= e1 is not None and e1 == e2
    check("parse_reply == parse_judge_reply (good and bad replies)", same and bad_ok)

    # per-side components, one call per conversation
    rw = StubJudge(rubric)
    a, b = batches[0], batches[1]
    ca, cb = rw(a.segment, a.rollouts), rw(b.segment, b.rollouts)
    check(
        "one judge call per conversation (side B reads side A's)",
        len(rw.calls) == len(a.rollouts),
        f"{len(rw.calls)} calls",
    )
    ok = True
    for x, y, ra in zip(ca, cb, a.rollouts):
        j = ra.conv["judged"]["judged"]
        ok &= x == {"adherence": j["adherence_a"]["score"], "coherence": j["coherence"]["score"],
                    "responsiveness": j["responsiveness"]["score"]}  # fmt: skip
        ok &= y == {"adherence": j["adherence_b"]["score"], "coherence": j["coherence"]["score"],
                    "responsiveness": j["responsiveness"]["score"]}  # fmt: skip
    check("side A gets adherence_a, side B adherence_b, both the shared scores", ok)
    # a failed conversation -> the group mean
    for r in a.rollouts:
        r.conv["judged"] = None
    tr0 = a.rollouts[0].conv
    rw2 = StubJudge(rubric)
    rw2.fail_keys = {two_sided_transcript(*tr0["words"], tr0["dur"])} if tr0["words"][0] or tr0["words"][1] else set()
    if rw2.fail_keys:
        comps = rw2(a.segment, a.rollouts)
        okc = [c for r, c in zip(a.rollouts, comps) if not r.info["judge_failed"]]
        mean = {k: sum(c[k] for c in okc) / len(okc) for k in okc[0]} if okc else None
        fails = [c for r, c in zip(a.rollouts, comps) if r.info["judge_failed"]]
        check("failed judge call -> the group mean (zero advantage)", fails and all(f == mean for f in fails))
    else:
        print("[skip] failure-mean check: the first conversation is silent")


# ---- 5. source -----------------------------------------------------------------------------------------------------
def check_source():
    from datasets import Dataset

    with tempfile.TemporaryDirectory() as d:
        rows = [{"id": f"sptr:topic:n{i}", "scenario": f"n{i}", "category": "topic", "level": "general",
                 "context": [f"pa{i}"], "context_other": [f"pb{i}"], "voice_codes": np.zeros(16, np.int16),
                 "voice_codes_other": np.ones(16, np.int16)} for i in range(30)]  # fmt: skip
        Dataset.from_list(rows).save_to_disk(os.path.join(d, "ds"))
        man = os.path.join(d, "m.json")
        with open(man, "w") as f:
            json.dump({"scenarios": os.path.join(d, "ds"), "n_probe": 4, "seed": 0}, f)
        src = ps.SelfPlayScenarioSource(man, length=(20.0, 60.0, 40), draws_per_step=4, log=lambda *_: None)
        draws = [src.sample(AXIS_SELFPLAY) for _ in range(44)]
        pairs_ok = all(a.meta["scenario_id"] == b.meta["scenario_id"] and (a.meta["side"], b.meta["side"]) == (0, 1)
                       for a, b in zip(draws[0::2], draws[1::2]))  # fmt: skip
        lens = [s.meta["conversation_s"] for s in draws]
        step_const = all(len(set(lens[i : i + 4])) == 1 for i in range(0, 44, 4))
        check("source: A then B of one scenario per two draws", pairs_ok)
        check(
            "source: length constant within a step, 20 -> 60 s, capped",
            step_const and lens[0] == 20.0 and lens[40] == 60.0 and lens[20] == 40.0 and max(lens) == 60.0,
            str(lens[::4]),
        )
        check("source: probe at the end length", all(s.meta["conversation_s"] == 60.0 for s in src.probe_segments()))
        src2 = ps.SelfPlayScenarioSource(man, length=(20.0, 60.0, 40), draws_per_step=4, log=lambda *_: None)
        src2.seek(20)
        nxt = src2.sample(AXIS_SELFPLAY)
        check("source: seek resumes at the same draw", nxt.segment_id == draws[20].segment_id
              and nxt.meta["conversation_s"] == draws[20].meta["conversation_s"])  # fmt: skip


# ---- 6. early stop ------------------------------------------------------------------------------------------------
def check_early_stop():
    """``stop_silent_s``: a call whose conversations are all silent stops early; the rows are cut there and still score
    under the distribution they were sampled from; the probe runs the whole slot. Silence is forced by counting every
    text token as silent (``TEXT_SPECIAL_IDS`` patched). CAN FAIL: stop off (0) or real speech -> no early stop."""
    import dataclasses

    slot = 4.0  # 50 frames: room for a 1 s stop after the prompts
    segs = [dataclasses.replace(s, meta={**s.meta, "conversation_s": slot}) for s in scenario_pairs()]

    def run(stop_s, all_silent, stops_fn=None, segs=segs, min_s=0.0):
        torch.manual_seed(3)
        with quiet():
            gen = selfplay_gen(
                [make_model(sampling=True)], num_samples=2, convs_per_call=6, conversation_s=slot, stop_silent_s=stop_s,
                stop_min_s=min_s,
            )  # fmt: skip
        saved = ps.TEXT_SPECIAL_IDS
        if all_silent:
            ps.TEXT_SPECIAL_IDS = frozenset(range(KW["text_card"] + 8))
        orig, keep = ps.PpxSelfPlayGenerator._batch, []
        assert "_batch" not in ps.PpxSelfPlayGenerator.__dict__, (
            "the driver (rl.rollouts.selfplay_rollouts) owns _batch"
        )

        def _batch(self, seg, side, conv, rows, ends=None, score=True):
            b = orig(self, seg, side, conv, rows, ends, score)
            b.stats["_slp"] = torch.stack([r["sample_logp"] for r in rows])
            keep.append(b)
            return b

        ps.PpxSelfPlayGenerator._batch = _batch
        saved_fn = ps.conversation_stops
        if stops_fn is not None:
            ps.conversation_stops = stops_fn
        try:
            with quiet():
                batches = list(gen.iter_generate(segs))
                probe = gen.probe_conversations(segs, 2)
        finally:
            ps.TEXT_SPECIAL_IDS = saved
            del ps.PpxSelfPlayGenerator._batch  # back to the inherited driver method (no shadow left)
            ps.conversation_stops = saved_fn
        return gen, batches, probe

    gen, batches, probe = run(1.0, True)
    convs = [r.conv for b in batches for r in b.rollouts]
    check("early stop: every all-silent call stopped", all(c["stopped"] for c in convs))
    check(
        "early stop: judged span cut, planned length kept",
        all(c["slot_s"] == slot and c["dur"] < slot - 1.0 for c in convs),
        f"dur {sorted({round(c['dur'], 2) for c in convs})}",
    )
    check("early stop: the batch reports it", all(b.stats["stopped_early"] == 1.0 for b in batches))
    worst = 0.0
    for b in batches:
        with torch.no_grad():
            lp, _ = gen.text_logprobs(b.codes, side=b.segment.meta["side"])
        worst = worse(worst, float(((lp - b.stats["_slp"]).abs() * b.token_mask).max()))
    n_tok = sum(int(b.token_mask.sum()) for b in batches)
    check(
        "early stop: cut rows keep log-prob parity",
        worst < 1e-4 and n_tok > 0,
        f"max |diff| = {worst:.2e} over {n_tok} tokens",
    )
    pc = [r.conv for _, ra, _, rb in probe for r in ra + rb]
    check("early stop: the probe runs the whole slot", all(not c["stopped"] and c["dur"] == slot for c in pc))
    _, b_off, _ = run(0.0, True)
    check("early stop can fail: off (0) -> no stop", not any(r.conv["stopped"] for b in b_off for r in b.rollouts))
    _, b_talk, _ = run(1.0, False)
    check("early stop can fail: speech -> no stop", not any(r.conv["stopped"] for b in b_talk for r in b.rollouts))

    # per conversation (2026-10-27): each conversation ends at ITS first check past its own start + stop, never at the
    # call's last one. Scenario 0's side-A voice prompt is 40 frames longer, so its conversation starts > 1 check later.
    r = np.random.default_rng(7)
    v_long = (r.integers(0, 2048, (8, 45)), segs[0].meta["voices"][1])
    segs_long = [dataclasses.replace(s, meta={**s.meta, "voices": v_long}) if s.meta["scenario_id"] == "s0" else s
                 for s in segs]  # fmt: skip
    _, b_long, _ = run(1.0, True, segs=segs_long)
    convs = [r.conv for b in b_long for r in b.rollouts]
    within = all(c["stopped"] and c["dur"] <= 1.0 + 1.0 + 1e-9 for c in convs)
    check("early stop per conversation: each ends within 1 s of its own stop", within,
          f"dur {sorted({round(c['dur'], 2) for c in convs})}")  # fmt: skip

    # the 2026-10-26 rule: all at once, at the call's stop
    def call_rule(last_word, start, end, stop_at, t, stop, min_frames=0):
        quiet = bool(((t - 1 - last_word) >= stop).all()) and t > int(start.max()) + stop
        return torch.where(torch.full_like(stop_at, quiet, dtype=torch.bool), torch.full_like(stop_at, t), stop_at)

    _, b_call, _ = run(1.0, True, call_rule, segs=segs_long)
    late = [r.conv["dur"] for b in b_call for r in b.rollouts if r.conv["dur"] > 2.0 + 1e-9]
    check("early stop per conversation can fail: the call-wide rule -> some end late", bool(late), f"late {late}")

    # the rule itself on a mixed call: conversation 0 silent for 2 frames, 1 spoke at t - 1, 2 not past its start yet
    lw = torch.tensor([[3, 9, 0], [4, 9, 0]])
    got = ps.conversation_stops(
        lw, torch.tensor([0, 0, 9]), torch.tensor([20, 20, 20]), torch.tensor([20, 20, 20]), 10, 2
    )
    check("early stop per conversation: only the silent one stops", got.tolist() == [10, 20, 20], got.tolist())

    # mixed inside a scenario (even conversations stop at their first check, odd ones never): one length per
    # scenario, the stopped row trains nothing after its end, parity holds on what it trains
    def stop_even(last_word, start, end, stop_at, t, stop, min_frames=0):
        c = torch.arange(len(stop_at), device=stop_at.device)
        quiet = (c % 2 == 0) & (t > start + stop) & (t < end)
        return torch.where(quiet & (stop_at >= end), torch.full_like(stop_at, t), stop_at)

    def mixed():
        """-> (padded, untrained, n_tail, worst, gen, batches): the stopped row's text targets after its own end are
        PAD; nothing there is trained (``token_mask`` nor the PAD-weight ``pad_frames``); tokens the running row trains
        in that tail; the worst log-prob gap on trained tokens."""
        gen_m, b_mix, _ = run(1.0, False, stop_even)
        padded = untrained = True
        n_tail, worst = 0, 0.0
        for b in b_mix:
            a, z = b.rollouts[0].conv, b.rollouts[1].conv
            k = round((z["dur"] - a["dur"]) * ps.FRAME_RATE)
            ok = a["stopped"] and not z["stopped"] and k > 0
            padded &= ok and bool((b.codes[0, TARGET_ROW, -k:] == TEXT_PADDING_ID).all())
            untrained &= ok and int(b.token_mask[0, -k:].sum()) == 0 and int(b.pad_frames[0, -k:].sum()) == 0
            n_tail += int(b.token_mask[1, -k:].sum()) if k > 0 else 0
            with torch.no_grad():
                lp, _ = gen_m.text_logprobs(b.codes, side=b.segment.meta["side"])
            worst = worse(worst, float(((lp - b.stats["_slp"]).abs() * b.token_mask).max()))
        return padded, untrained, n_tail, worst, gen_m, b_mix

    padded, untrained, n_tail, worst, _gen, b_mix = mixed()
    check("early stop per conversation: a stopped row's targets after its own end are PAD", padded)
    check("early stop per conversation: a stopped row trains nothing after its own end (tokens, PAD weight)",
          untrained and n_tail > 0, f"{n_tail} tokens trained on the running rows' tails")  # fmt: skip
    # each half can fail on its own: the post-end padding dropped (ppx_selfplay._rows), the own-end cutoff of the
    # trained span dropped (selfplay_rollouts._batch)
    with source_mutant(ps.PpxSelfPlayGenerator, "_rows", "y[e:] = TEXT_PADDING_ID", "pass"):
        m_pad = mixed()
    check("early stop padding can fail: mutant no post-end PAD", not m_pad[0] and m_pad[1],
          f"(padded {m_pad[0]}, untrained {m_pad[1]})")  # fmt: skip
    with source_mutant(spr.SelfPlayRollouts, "_batch", "live = (pos >= L) & (pos < own_end)", "live = pos >= L"):
        m_end = mixed()
    check("early stop cutoff can fail: mutant no own-end cutoff", m_end[0] and not m_end[1],
          f"(padded {m_end[0]}, untrained {m_end[1]})")  # fmt: skip
    check("early stop per conversation: mixed rows keep log-prob parity", worst < 1e-4, f"max |diff| = {worst:.2e}")
    # minimum length (stop_min_s, 2026-10-27): all silent, but none may stop before 3 s; rollouts.jsonl fields
    _, b_min, _ = run(1.0, True, min_s=3.0)
    cm = [r.conv for b in b_min for r in b.rollouts]
    check("early stop minimum: none stops before stop_min_s", all(c["stopped"] and c["dur"] >= 3.0 - 1e-9 for c in cm),
          f"dur {sorted({round(c['dur'], 2) for c in cm})}")  # fmt: skip
    got = ps.conversation_stops(
        lw, torch.tensor([0, 0, 9]), torch.tensor([20, 20, 20]), torch.tensor([20, 20, 20]), 10, 2, min_frames=12
    )
    check("early stop minimum: the rule waits for it", got.tolist() == [20, 20, 20], got.tolist())
    infos = [r.info for b in b_min for r in b.rollouts]
    check("early stop metrics: per rollout stopped / conv_s, per batch stop_s_mean / call_s",
          all(i["stopped"] and i["conv_s"] >= 3.0 for i in infos)
          and all(b.stats["stop_s_mean"] >= 3.0 and b.stats["call_s"] < slot for b in b_min),
          sorted({(round(b.stats["stop_s_mean"], 2), round(b.stats["call_s"], 2)) for b in b_min}))  # fmt: skip
    check(
        "early stop per conversation: the batch reports the share",
        all(b.stats["stopped_early"] == 0.5 for b in b_mix),
        sorted({b.stats["stopped_early"] for b in b_mix}),
    )


# ---- 7. web channel ------------------------------------------------------------------------------------------------
def check_web():
    """``partner["web"]`` (``rl.rollouts.web_channel``) on codes (no round trip): a 160 ms delay makes what each side's
    LMGen is fed at step t its partner's output of step t - 1 - 2 (without it: t - 1); the probe hears as before. CAN
    FAIL: the generator's codes channel unset. (The round trip's channel: ``test_web_channel``.)"""
    segs = scenario_pairs()

    def run(partner, mask_enabled=True, drop_codes=False):
        torch.manual_seed(5)
        with quiet():
            gen = selfplay_gen([make_model(sampling=True)], num_samples=2, convs_per_call=6,
                                          conversation_s=CONV_S, partner=partner)  # fmt: skip
        if drop_codes:
            gen.web_codes = None
        gen._group, gen.mask_enabled = 2, mask_enabled
        fed = []
        p = gen.players[0]
        orig = p.lm_gen.step

        def step(heard, _orig=orig):
            fed.append(heard.detach().clone())
            return _orig(heard)

        p.lm_gen.step = step
        deferred = p.lm_gen.step_forced_deferred

        def step_deferred(*a, _orig=deferred):  # prompt prefill: a prompt step hears its prefix's frame (not read)
            fed.append(None)
            return _orig(*a)

        p.lm_gen.step_forced_deferred = step_deferred
        convs = [
            {"prompts": a.meta["prompts"], "voices": a.meta["voices"]} for a, _ in gen._pairs(segs) for _ in range(2)
        ]
        o = gen._run(convs, round(CONV_S * FR))
        return o, fed

    def lag_ok(o, fed, d):
        """fed(t) == partner output (t - 1 - d) once both sides speak, both sides (rows: side 0's C, side 1's C)."""
        C = o["audio"][0].shape[0]
        st, en = int(o["start"].max()), min(int(o["end"].min()), len(fed))
        bad = n = 0
        for s in (0, 1):
            for t in range(st + 1 + d, en):
                heard = fed[t][s * C : (s + 1) * C, :8, 0]
                bad += int((heard != o["audio"][1 - s][:, :, t - 1 - d]).any(1).sum())
                n += C
        return n > 0 and bad == 0, f"{bad} of {n} differ"

    web = {"web": {"delay": {"min_ms": 160.0, "max_ms": 160.0}}}
    base, d0 = lag_ok(*run(None), 0)
    check("web channel: indexing (no channel: fed t == partner t - 1)", base, d0)
    o1, f1 = run(web)
    a, d1 = lag_ok(o1, f1, 2)
    check("web channel on codes: a 160 ms delay -> fed t == partner t - 3", a and "web_delay_ms" in o1["partner_stats"],
          d1)  # fmt: skip
    check("web channel: the probe hears as before", lag_ok(*run(web, mask_enabled=False), 0)[0])
    check("web channel can fail: codes channel unset -> not delayed", not lag_ok(*run(web, drop_codes=True), 2)[0])


# ---- 8. overlapped round trip --------------------------------------------------------------------------------------
class RoundMimi(StubMimi):
    """StubMimi that also encodes: a frame's mean * 2048 -> that code in every codebook (the decode's inverse)."""

    def encode(self, x):
        return torch.round(x.mean(-1, keepdim=True) * 2048.0).clamp(0, 2047).long().expand(-1, 8, -1).contiguous()


def check_overlap():
    """``overlap`` == the plain round trip with each side's output one frame late (module docstring, section 8)."""
    from speech_llm.full_duplex.moshi_family.rl.rollouts.partner_channel import PartnerChannel

    segs = scenario_pairs()
    web = {"gain": {"prob": 1.0, "db": [-3.0, 3.0]}, "opus": {"prob": 0.6}, "ns": {"prob": 0.5},
           "delay": {"prob": 0.5, "max_ms": 160.0}, "loss": {"prob": 0.5, "iso": 0.05}}  # fmt: skip

    def run(overlap, shifted=False, mask_enabled=True):
        torch.manual_seed(5)
        m = make_model(sampling=True)
        m.mimi = RoundMimi()
        with quiet():
            gen = selfplay_gen(
                [m],
                num_samples=2,
                convs_per_call=6,
                conversation_s=CONV_S,
                decode_audio=True,
                partner={"mimi_roundtrip": True, "web": {**web, "overlap": overlap}},
            )
        gen._group, gen.mask_enabled = 2, mask_enabled
        fed = []
        p = gen.players[0]
        orig = p.lm_gen.step
        from speech_llm.full_duplex.moshi_family.utils import compile as CP

        scope = []  # the graph capture mode's scope at every step (thread_local while the channel's worker runs)
        p.lm_gen.step = lambda heard, _o=orig: (
            fed.append(heard.detach().clone()),
            scope.append(int(CP.thread_local_capture_active())),
            _o(heard),
        )[2]
        pc = gen.partner
        if shifted:  # the reference: the plain channel, one frame more, fed (silence, inactive) then each output late
            o_start, o_step, buf = pc.start, pc.step, {}

            def start(call, steps, *, group=1, web=False, prime=None, nb=None):
                kw = {"nb": nb} if nb is not None else {}
                o_start(call, steps + 1, group=group, web=web, **kw)
                if prime is None:  # the plain channel gets none: the silence codes, as the generator primes with
                    prime = gen.players[0].lm_gen._encode_zero_frame().expand(gen.C, 8, 1).contiguous()
                off = torch.zeros(prime.shape[0], dtype=torch.bool)
                buf["prev"] = ([prime, prime], [off, off])

            def step(codes, active):
                prev, buf["prev"] = buf["prev"], ([c.clone() for c in codes], [a.clone() for a in active])
                return o_step(*prev)

            def finish():  # the last output: processed (as overlap's finish does), heard by nobody
                if "prev" in buf:
                    o_step(*buf.pop("prev"))

            o_stats = pc.stats

            def stats(*x):  # the plain channel has no finish call: process the last output before its stats
                finish()
                return o_stats(*x)

            pc.start, pc.step, pc.stats = start, step, stats
        convs = [
            {"prompts": a.meta["prompts"], "voices": a.meta["voices"]} for a, _ in gen._pairs(segs) for _ in range(2)
        ]
        o = gen._run(convs, round(CONV_S * FR))
        o["capture_scope"] = sorted(set(scope))
        return o, fed, pc

    (o1, f1, p1), (o0, f0, p0) = run(True), run(False, shifted=True)
    check("overlap: every step captures thread_local (the plain channel: global)",
          o1["capture_scope"] == [1] and o0["capture_scope"] == [0], f"{o1['capture_scope']} / {o0['capture_scope']}")
    n = len(f1)
    fed = len(f1) == len(f0) and all(torch.equal(a, b) for a, b in zip(f1, f0))
    keys = [k for k in ("inputs", "sampled", "sample_logp", "audio") if k in o1]
    rows = keys == [k for k in ("inputs", "sampled", "sample_logp", "audio") if k in o0] and "sample_logp" in keys
    rows = rows and all(torch.equal(x, y) for k in keys for x, y in zip(o1[k], o0[k]))
    steps = p1.pcm.shape[1] // FS - 1
    pcm = torch.equal(p1.pcm[:, : steps * FS], p0.pcm[:, FS : (steps + 1) * FS])
    stats = {k: v for k, v in o1["partner_stats"].items() if k.startswith("web_")}
    same_stats = stats == {k: v for k, v in o0["partner_stats"].items() if k.startswith("web_")} and bool(stats)
    late = not all(torch.equal(a, b) for a, b in zip(f1, run(False)[1]))
    check("overlap == plain round trip fed one frame late: LMGen inputs, rows, stored audio, web stats",
          fed and rows and pcm and same_stats and late and n > 0,
          f"({len(f1)} steps: fed {fed}, rows {rows} {keys}, audio {pcm}, stats {same_stats}, differs from plain "
          f"{late})")
    probe = all(torch.equal(a, b) for a, b in zip(run(True, mask_enabled=False)[1], run(False, mask_enabled=False)[1]))
    check("overlap: the probe hears the plain channel", probe)
    with source_mutant(PartnerChannel, "_submit", "if self._primed:", "if True:"):
        (_o, _f, q1) = run(True)
    bad = torch.equal(q1.pcm[:, : steps * FS], p0.pcm[:, FS : (steps + 1) * FS])
    check("overlap can fail: mutant audio stored at the step it was heard", not bad)


# ---- 9. prompt prefill, two players, sampling ---------------------------------------------------------------------
def check_two_lane_prefill():
    """Two players (two_lora: one ``LMGen`` lane each), sampling: with the prompt prefill the random state after the
    call and every row's live outputs (samples from its prompt end, audio from its start) equal the stepped run's.
    CAN FAIL: each lane's deferred draws flushed right before ITS first stepped frame (lane A samples before lane B's
    prompt draws are taken)."""
    segs = scenario_pairs()

    def run(prefill):
        torch.manual_seed(5)
        with quiet():
            gen = selfplay_gen([make_model(sampling=True), make_model(sampling=True)], num_samples=2, convs_per_call=6,
                               conversation_s=CONV_S, prefill=prefill)  # fmt: skip
        pairs = gen._pairs(segs)
        convs = [{"prompts": a.meta["prompts"], "voices": a.meta["voices"]} for a, _ in pairs for _ in range(2)]
        torch.manual_seed(6)
        o = gen._run(convs, round(CONV_S * FR))
        return o, torch.get_rng_state()

    def same():
        (a, ra), (b, rb) = run(False), run(True)
        live = True
        for s in (0, 1):
            for c in range(a["audio"][s].shape[0]):
                st, e, L = int(a["start"][c]), int(a["end"][c]), int(a["lens"][s][c])
                live &= torch.equal(a["sampled"][s][c, L:], b["sampled"][s][c, L:])
                live &= torch.equal(a["audio"][s][c, :, st:e], b["audio"][s][c, :, st:e])
        return bool(live), torch.equal(ra, rb)

    live, rng = same()
    check("prompt prefill, two players, sampling: live outputs == stepped", live)
    check("prompt prefill, two players, sampling: random state after the call == stepped", rng)
    with source_mutant(pr, "run_frames", "if t == n_pre:  # every lane", "if False:  # every lane"):
        live, rng = same()
    check("two-lane prefill can fail: mutant per-lane flush", not (live and rng), f"(live {live}, rng {rng})")


def main():
    if PREFILL:
        print("[prompt prefill] every generator prefills its prompt steps", flush=True)
    check_parity()
    gen, batches = check_logprob()
    check_routing()
    check_reward(gen, batches)
    check_source()
    check_early_stop()
    check_web()
    check_overlap()
    check_two_lane_prefill()
    if FAIL:
        print("\nFAILED:\n  " + "\n  ".join(FAIL))
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()

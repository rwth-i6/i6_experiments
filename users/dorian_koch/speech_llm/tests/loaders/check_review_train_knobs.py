"""Guard: the training / eval knobs of the 2026-12-03 code review (items A1, A6, A7, A9, A11, B6, D8; A2 is in
``haru/tests/rl/check_haru_sft_anchor.py`` 3c-3e, 5c). Every knob defaults to the old behaviour and hashes nothing
there.

  1. A1 ``TrainConfig.ddp_no_sync``. ``train_loop.run_training`` over a real DDP module (gloo, one rank) with a comm
     hook counting gradient reductions, ``grad_accum`` 4, 2 steps: off = one reduction per micro-batch (8, the old
     loop), on = one per step (2) with bit-identical weights; an FSDP2-style module gets ``set_requires_gradient_sync``
     False, False, False, True per step; on without ``grad_sync_module`` raises. ``finetune_core.run_finetune`` hands
     the adapter's ``grad_sync_module()`` to the loop; the Haru launcher reads ``ddp_no_sync`` (absent = off) and
     returns its DDP wrapper. CAN FAIL: ``_grad_sync`` replaced by a no-op -> 8 reductions with the knob on.
  2. D8. ``Fp32MasterWeights``: a saved master that does not match its restored weights logs one WARN line with the
     count; a matching one logs nothing and is kept.
  3. A6 ``check_nonfinite`` (launcher key ``nonfinite_aux_check``). ``user_text_loss``, ``user_text_ctc_loss`` and
     ``text_kl_to_reference``: a NaN logit at a valid position -> finite loss by default (the old behaviour, same value
     as before the knob), RuntimeError with the knob; a NaN at an invalid position never raises and leaves the loss as
     the default's. The PersonaPlex and base-Moshi launchers read the key (absent = off).
  4. A11. ``duplex_ce_loss``' ``text_pad_loss_share_weighted`` equals ``text_pad_loss_share`` bitwise without row /
     word weights and follows the weighted numerator with them; the old key is unchanged by the weights' presence
     (CAN FAIL: a row weight on the pad rows moves the new key, not the old one).
  5. A7 / A9 jobs. ``PersonaHeldoutLoss`` / ``PersonaHeldoutTurnPos`` ``stable_softmax_from_config`` and
     ``KnowledgeKnownScore`` ``spearman_ties``: the default hashes as the job without the argument, the knob on hashes
     differently and reaches the command line. The eval scripts configure ``stable_softmax`` from the config only with
     the flag (``heldout_loss``, ``heldout_turnpos``) or from a ``stable_softmax`` settings key
     (``knowledge_known_score``). ``_spearman``: "ordinal" = the old double argsort, "average" = the textbook rho on
     ties.
  6. B6. Base Moshi's eval / sample callbacks swallow an exception under LoRA (the old behaviour) and re-raise it under
     full finetuning (collective callbacks).
  7. POLICY_2026_12_03. Haru ISFT arms at 12-01 keep their keys; at 12-03 they get ``ddp_no_sync``; the launcher-fix
     preset adds ``nonfinite_aux_check`` at 12-03 only, for the four families whose launcher reads it; the renderers
     emit both keys only when set.

Setup venv, CPU, < 1 min::

    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loaders/check_review_train_knobs.py
"""

import contextlib
import json
import os
import sys
import tempfile
from types import SimpleNamespace

SETUP = os.getcwd()
sys.path.insert(0, os.path.join(SETUP, "recipe"))
sys.path.insert(0, os.path.join(SETUP, "recipe", "sisyphus"))
sys.path.insert(0, os.path.join(SETUP, "recipe"))
os.environ.setdefault("CUDA_HOME", "/usr")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import speech_llm.full_duplex.moshi_family.training.train_data_common as tdc  # noqa: E402
import speech_llm.full_duplex.moshi_family.training.train_loop as TL  # noqa: E402
sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib, _launcher_readers, _loss_fixture
from _guardlib import FakePath, raises  # noqa: E402

FAILS: list = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


# ---- 1. A1 ddp_no_sync ---------------------------------------------------------------------------------------------
def train(module, sync_module, *, no_sync: bool, accum: int = 4, steps: int = 2, td: str):
    torch.manual_seed(0)
    data = [torch.randn(3, 4) for _ in range(accum * steps)]
    it = iter(data)
    opt = torch.optim.SGD([p for p in module.parameters()], lr=0.1)
    cfg = TL.TrainConfig(max_steps=steps, grad_accum=accum, warmup_steps=0, save_every=10**9, log_every=1,
                         track_weight_delta=False, ddp_no_sync=no_sync)  # fmt: skip
    TL.run_training(optimizer=opt, base_lrs=[0.1], trainable_params=list(module.parameters()), batch_iter=it,
                    loss_step=lambda x: module(x).pow(2).mean(), save_fn=lambda s, f: None, cfg=cfg, out_dir=td,
                    log=lambda m: None, grad_sync_module=sync_module)  # fmt: skip


def fresh_ddp(counter: list):
    torch.manual_seed(1)
    lin = torch.nn.Linear(4, 2)
    ddp = torch.nn.parallel.DistributedDataParallel(lin)

    def hook(state, bucket):
        counter.append(1)
        fut = torch.futures.Future()
        fut.set_result(bucket.buffer())
        return fut

    ddp.register_comm_hook(None, hook)
    return ddp


class FsdpLike(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.lin = torch.nn.Linear(4, 2)
        self.calls: list = []

    def set_requires_gradient_sync(self, sync, *, recurse=True):
        self.calls.append(bool(sync))

    def forward(self, x):
        return self.lin(x)


def section_1():
    import torch.distributed as dist

    with tempfile.TemporaryDirectory() as td:
        dist.init_process_group("gloo", init_method=f"file://{td}/pg", rank=0, world_size=1)
        try:
            n_off, n_on, n_mut = [], [], []
            a, b = fresh_ddp(n_off), fresh_ddp(n_on)
            train(a, a, no_sync=False, td=td)
            train(b, b, no_sync=True, td=td)
            check(len(n_off) == 8, f"1a ddp_no_sync off: one reduction per micro-batch (old loop): {len(n_off)}")
            check(len(n_on) == 2, f"1b ddp_no_sync on: one reduction per step: {len(n_on)}")
            check(all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters())),
                  "1c on one rank the weights are bit-identical either way")  # fmt: skip
            orig = TL._grad_sync
            TL._grad_sync = lambda m, sync: TL._NULL_CTX
            try:
                c = fresh_ddp(n_mut)
                train(c, c, no_sync=True, td=td)
            finally:
                TL._grad_sync = orig
            check(len(n_mut) == 8, "1d CAN FAIL: with _grad_sync a no-op the knob does nothing (8 reductions)")
        finally:
            dist.destroy_process_group()
        f = FsdpLike()
        train(f, f, no_sync=True, td=td)
        check(f.calls == [False, False, False, True] * 2, f"1e FSDP2: sync off, off, off, on per step: {f.calls}")
        g = FsdpLike()
        train(g, g, no_sync=False, td=td)
        check(g.calls == [], "1f off: the FSDP2 module is never touched")
        check(raises(lambda: train(FsdpLike(), None, no_sync=True, td=td), ValueError),
              "1g ddp_no_sync without grad_sync_module raises")  # fmt: skip

        # run_finetune hands the adapter's module to the loop
        from speech_llm.full_duplex.moshi_family.training.finetune_core import TrainAdapter, Trainables, run_finetune

        rec = FsdpLike()

        class Ckpt:
            def resume(self):
                return 0

            def save(self, step, final=False):
                pass

        class Tiny(TrainAdapter):
            tag = "tiny"

            def single_process_device(self):
                return "cpu"

            def load_model(self, d, log):
                pass

            def trainable(self, d, log):
                ps = list(rec.parameters())
                return Trainables(params=ps, groups=ps, lr=0.1, base_lrs=[0.1], group_names=("all",))

            def loss_step(self, x):
                return rec(x).pow(2).mean()

            def make_loader(self, skip_batches):
                return iter(torch.randn(3, 4) for _ in range(100))

            def checkpoints(self, d, opt, log):
                return Ckpt()

            def train_config(self):
                return TL.TrainConfig(max_steps=1, grad_accum=3, warmup_steps=0, save_every=10**9, log_every=1,
                                      track_weight_delta=False, ddp_no_sync=True)  # fmt: skip

            def grad_sync_module(self):
                return rec

        run_finetune(Tiny(SimpleNamespace(out_dir=td, seed=0, grad_accum=3, resume_data_position=False)),
                     TL._TrackingDict({}))  # fmt: skip
        check(rec.calls == [False, False, True], f"1h run_finetune passes adapter.grad_sync_module(): {rec.calls}")

    from speech_llm.full_duplex.internal_models.haru.finetune_launcher import HaruSftAdapter, read_knobs

    base = {"train_data": "/c", "voice_dir": "/v", "out_dir": "/o", "max_steps": 3, "grad_accum": 2, "lr": 1e-5,
            "warmup_steps": 1, "lora_rank": 4, "audio_weight": 1.0, "save_every": 1, "lead_in_frames": 4, "max_s": 60.0,
            "text_at": "start", "text_offset": -1, "text_pad_weight": 0.3}  # fmt: skip
    cfgs = {}
    for on in (None, True):
        ad = HaruSftAdapter(read_knobs({**base, **({} if on is None else {"ddp_no_sync": on})}))
        ad.dist, ad.loss_mod = SimpleNamespace(is_dist=True), object()
        cfgs[on] = (ad.train_config().ddp_no_sync, ad.grad_sync_module() is ad.loss_mod)
    check(
        cfgs == {None: (False, True), True: (True, True)},
        f"1i Haru launcher: ddp_no_sync absent = off, set = on; grad_sync_module = its DDP wrapper: {cfgs}",
    )


# ---- 2. D8 ---------------------------------------------------------------------------------------------------------
def section_2():
    p = torch.nn.Parameter(torch.randn(4, 3).bfloat16())
    q = torch.nn.Parameter(torch.randn(4, 3).bfloat16())
    good = p.detach().float() * (1 + 2**-12)  # a sub-ulp residual: rounds back to p
    p._fp32_master_restore = good.clone()
    q._fp32_master_restore = torch.randn(4, 3)  # not q's master
    lines: list = []
    m = TL.Fp32MasterWeights([p, q], log=lines.append)
    check(len(lines) == 1 and "1 of 2 saved masters" in lines[0] and lines[0].startswith("WARN"),
          f"2a a mismatching saved master is dropped with one WARN line: {lines}")  # fmt: skip
    check(torch.equal(m.master[p], good) and torch.equal(m.master[q], q.detach().float()),
          "2b the matching master is kept, the mismatching one rebuilt from the bf16 weights")  # fmt: skip
    p._fp32_master_restore = good.clone()
    lines.clear()
    TL.Fp32MasterWeights([p], log=lines.append)
    check(lines == [], "2c all masters match: no line")


# ---- 3. A6 ---------------------------------------------------------------------------------------------------------
def section_3():
    torch.manual_seed(0)
    B, T, V = 2, 12, 16
    tgt = torch.randint(3, V, (B, T))
    tgt[:, :3] = tdc.TEXT_PADDING_ID
    tgt[1, -2:] = tdc.USER_TEXT_IGNORE
    mask = torch.ones(B, T, dtype=torch.bool)
    lg = torch.randn(B, T, V)
    kw = {"text_pad_weight": 0.3, "weighted_mean": True}
    for name, fn in (("ce", tdc.user_text_loss), ("ctc", lambda *a, **k: tdc.user_text_ctc_loss(*a, margin=2, **k))):
        clean = fn(lg, tgt, mask, **kw)[0]
        clean_on = fn(lg, tgt, mask, check_nonfinite=True, **kw)[0]
        bad = lg.clone()
        bad[0, 5, 2] = float("nan")
        old = fn(bad, tgt, mask, **kw)[0]
        inval = lg.clone()
        inval[1, -1, :] = float("nan")  # an IGNORE target: invalid
        check(torch.equal(clean, clean_on), f"3a {name}: finite logits, knob on = off (bitwise)")
        check(bool(torch.isfinite(old)), f"3b {name}: default nan_to_num's a valid NaN (old behaviour)")
        check(raises(lambda: fn(bad, tgt, mask, check_nonfinite=True, **kw), RuntimeError),
              f"3c {name}: check_nonfinite raises on a NaN at a valid position")  # fmt: skip
        check(torch.equal(fn(inval, tgt, mask, check_nonfinite=True, **kw)[0], fn(inval, tgt, mask, **kw)[0]),
              f"3d {name}: a NaN at an invalid position never raises, loss = the default's")  # fmt: skip
    # the composition the PersonaPlex launcher calls forwards the knob
    head = torch.nn.Linear(4, V)
    cap = SimpleNamespace(pop=lambda b, t: torch.full((b, t, 4), float("nan")))
    check(raises(lambda: tdc.add_user_text_loss((torch.zeros(()), {}), head=head, capture=cap, targets=tgt,
                                                loss_mask=mask, weight=0.5, check_nonfinite=True, **kw), RuntimeError)
          and not raises(lambda: tdc.add_user_text_loss((torch.zeros(()), {}), head=head, capture=cap, targets=tgt,
                                                        loss_mask=mask, weight=0.5, **kw)),
          "3e add_user_text_loss forwards check_nonfinite (default: no raise)")  # fmt: skip

    def out(x, m):
        return SimpleNamespace(text_logits=x[:, None], text_mask=m[:, None])

    tm = torch.ones(B, T, dtype=torch.bool)
    tm[:, :2] = False
    s, t = torch.randn(B, T, V), torch.randn(B, T, V)
    s_bad = s.clone()
    s_bad[1, 6, 0] = float("inf")
    t_inval = t.clone()
    t_inval[0, 0, :] = float("nan")  # text_mask False there
    base = tdc.text_kl_to_reference(out(s, tm), out(t, tm), mask)
    check(torch.equal(base, tdc.text_kl_to_reference(out(s, tm), out(t, tm), mask, check_nonfinite=True)),
          "3f KL: finite logits, knob on = off (bitwise)")  # fmt: skip
    check(raises(lambda: tdc.text_kl_to_reference(out(s_bad, tm), out(t, tm), mask, check_nonfinite=True), RuntimeError)
          and not raises(lambda: tdc.text_kl_to_reference(out(s_bad, tm), out(t, tm), mask)),
          "3g KL: a valid inf raises with the knob only")  # fmt: skip
    check(torch.equal(tdc.text_kl_to_reference(out(s, tm), out(t_inval, tm), mask, check_nonfinite=True),
                      tdc.text_kl_to_reference(out(s, tm), out(t_inval, tm), mask)),
          "3h KL: a NaN at an invalid position never raises")  # fmt: skip
    big = torch.full((1, 1, 5), 1e38)  # finite, but an fp32 row sum overflows
    big[..., 0] = 0.0
    one = torch.ones(1, 1, dtype=torch.bool)
    check(not raises(lambda: tdc.user_text_loss(big, torch.zeros(1, 1, dtype=torch.long) + 4, one, check_nonfinite=True,
                                                **kw))
          and not raises(lambda: tdc.text_kl_to_reference(out(big, one), out(big, one), one, check_nonfinite=True)),
          "3j finite logits near the fp32 limit do not raise (max / min, no overflowing row sum)")  # fmt: skip

    from speech_llm.full_duplex.internal_models.moshi import finetune_launcher as MFL
    from speech_llm.full_duplex.internal_models.personaplex import finetune_launcher as PFL

    got = {}
    for on in (None, True):
        c = {} if on is None else {"nonfinite_aux_check": True}
        got[("ppx", on)] = PFL._read_user_text_knobs(c, SimpleNamespace(knowledge_user_text=False), temporal_lr=1e-5,
                                                     train_scope="lora")["nonfinite_aux_check"]  # fmt: skip
        got[("moshi", on)] = MFL._read_model_knobs(c)["nonfinite_aux_check"]
    check(got == {("ppx", None): False, ("ppx", True): True, ("moshi", None): False, ("moshi", True): True},
          f"3i PersonaPlex / base-Moshi launchers read nonfinite_aux_check (absent = off): {got}")  # fmt: skip


# ---- 4. A11 --------------------------------------------------------------------------------------------------------
def section_4():
    torch.manual_seed(0)
    B, T, K, C, V = 2, 20, 4, 32, 64
    codes = torch.randint(1, C, (B, 1 + 1 + K, T))
    codes[:, tdc.TEXT_ROW] = 7
    codes[:, tdc.TEXT_ROW, :12] = tdc.TEXT_PADDING_ID
    o = SimpleNamespace(text_logits=torch.randn(B, 1, T, V), text_mask=torch.ones(B, 1, T, dtype=torch.bool),
                        logits=torch.randn(B, K, T, C), mask=torch.ones(B, K, T, dtype=torch.bool))  # fmt: skip
    lm = torch.ones(B, T, dtype=torch.bool)
    kw = {"dep_q": K, "weights": tdc.CeWeights(other_audio_weight=0.02, text_pad_weight=0.3), "return_components": True}
    _, a = tdc.duplex_ce_loss(o, codes, lm, **kw)
    _, a0 = tdc.duplex_ce_loss(o, codes, lm, **kw)
    check("text_pad_loss_share_weighted" not in a and a == a0,
          "4a no row / word weights: the old keys only (records without the weights keep their schema)")  # fmt: skip
    sw = torch.ones(B, T)
    sw[0] = 0.1  # row 0 down-weighted
    _, w = tdc.duplex_ce_loss(o, codes, lm, frames=tdc.FrameWeights(sample_frame_weight=sw), **kw)
    text_ce = torch.nn.functional.cross_entropy(o.text_logits[:, 0].reshape(-1, V), codes[:, tdc.TEXT_ROW].reshape(-1),
                                                reduction="none").view(B, T)  # fmt: skip
    wt = torch.where(codes[:, tdc.TEXT_ROW] == tdc.TEXT_PADDING_ID, 0.3, 1.0) * sw
    ref = float((text_ce * wt)[:, :12].sum() / (text_ce * wt).sum())
    check(abs(w["text_pad_loss_share_weighted"] - ref) < 1e-5 and w["text_pad_loss_share"] == a["text_pad_loss_share"],
          f"4b with a row weight: new key follows the weighted numerator ({w['text_pad_loss_share_weighted']:.5f} vs "
          f"{ref:.5f}), old key unchanged ({w['text_pad_loss_share']:.5f})")  # fmt: skip
    check(abs(w["text_pad_loss_share_weighted"] - a["text_pad_loss_share"]) > 1e-4,
          "4c CAN FAIL: the old key cannot see the row weight, the new one does")  # fmt: skip


# ---- 5. A7 / A9 ----------------------------------------------------------------------------------------------------
def section_5():
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm import persona_heldout as PH
    from i6_experiments.users.dorian_koch.speech_llm import persona_knowledge as PK

    def hashes(cls, kw, knob, on):
        base = cls.hash(dict(kw))
        return base, cls.hash({**kw, knob: cls.__sis_hash_exclude__[knob]}), cls.hash({**kw, knob: on})

    py = tk.Path("/venv/bin/python")
    cases = {
        "PersonaHeldoutLoss": (
            PH.PersonaHeldoutLoss,
            {
                "sets": {"a": tk.Path("/s")},
                "train_config": tk.Path("/c.yaml"),
                "venv_python_path": py,
                "overlay": None,
                "lora_rank": None,
                "hf_repo": "nvidia/personaplex-7b-v1",
                "seed": 0,
            },
            "stable_softmax_from_config",
            True,
        ),
        "PersonaHeldoutTurnPos": (
            PH.PersonaHeldoutTurnPos,
            {
                "heldout": tk.Path("/s"),
                "train_config": tk.Path("/c.yaml"),
                "venv_python_path": py,
                "evals": {"x": (None, None)},
                "gap_s": 1.0,
                "seed": 0,
            },
            "stable_softmax_from_config",
            True,
        ),
        "KnowledgeKnownScore": (
            PK.KnowledgeKnownScore,
            {
                "codes": tk.Path("/k"),
                "dialogues": tk.Path("/d"),
                "tts": [],
                "venv_python_path": py,
                "settings": {},
                "quantile": 0.25,
                "max_rows": 0,
                "batch": 16,
                "control_n": 400,
            },
            "spearman_ties",
            "average",
        ),
        "KnowledgeKnownScore ss": (
            PK.KnowledgeKnownScore,
            {
                "codes": tk.Path("/k"),
                "dialogues": tk.Path("/d"),
                "tts": [],
                "venv_python_path": py,
                "settings": {},
                "quantile": 0.25,
                "max_rows": 0,
                "batch": 16,
                "control_n": 400,
            },
            "stable_softmax_from_config",
            True,
        ),
    }
    for name, (cls, kw, knob, on) in cases.items():
        old, default, new = hashes(cls, kw, knob, on)
        check(old == default and new != old, f"5a {name}.{knob}: default hashes as before, set hashes anew")
    j = PH.PersonaHeldoutLoss(sets={"a": tk.Path("/s")}, train_config=tk.Path("/c.yaml"), venv_python_path=py,
                              stable_softmax_from_config=True)  # fmt: skip
    check(j.stable_softmax_from_config is True, "5b PersonaHeldoutLoss keeps the knob")
    # a job pickled before the knobs (no attribute) still runs, with the defaults
    cmds = []
    orig_run, orig_env = PH.subprocess.run, PH.worker_env
    orig_krun, orig_kenv = PK.subprocess.run, PK.worker_env
    PH.subprocess.run = PK.subprocess.run = lambda cmd, **k: cmds.append(cmd)
    PH.worker_env = PK.worker_env = lambda **k: {}
    try:
        old_jobs = [
            PH.PersonaHeldoutLoss(sets={"a": tk.Path("/s")}, train_config=tk.Path("/c.yaml"), venv_python_path=py),
            PH.PersonaHeldoutTurnPos(
                heldout=tk.Path("/s"), train_config=tk.Path("/c.yaml"), venv_python_path=py, evals={"x": (None, None)}
            ),
        ]
        for oj in old_jobs:
            del oj.stable_softmax_from_config
            oj.run()
        kj = PK.KnowledgeKnownScore(codes=tk.Path("/k"), dialogues=tk.Path("/d"), tts=[], venv_python_path=py,
                                    settings={})  # fmt: skip
        del kj.spearman_ties, kj.stable_softmax_from_config
        with contextlib.suppress(FileNotFoundError):  # the copies after the (patched) worker
            kj.run()
    finally:
        PH.subprocess.run, PH.worker_env, PK.subprocess.run, PK.worker_env = orig_run, orig_env, orig_krun, orig_kenv
    check(len(cmds) == 3 and not any("--stable_softmax_from_config" in c or "--spearman_ties" in c for c in cmds),
          f"5g jobs pickled before the knobs run with the defaults ({len(cmds)} commands)")  # fmt: skip

    # the scripts: configure only with the flag (heldout_loss, heldout_turnpos) / the settings key (known score)
    from speech_llm.full_duplex.moshi_family import stable_softmax
    from speech_llm.full_duplex.internal_models.personaplex.eval import heldout_loss as HL
    from speech_llm.full_duplex.internal_models.personaplex.eval import heldout_turnpos as HT
    from speech_llm.full_duplex.internal_models.personaplex.eval import knowledge_known_score as KS

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop

    orig = HL.make_tokenizer
    HL.make_tokenizer = stop
    seen = {}
    try:
        with tempfile.TemporaryDirectory() as td:
            cfg = os.path.join(td, "c.yaml")
            with open(cfg, "w") as f:
                yaml.safe_dump({"stable_softmax": True}, f)
            for flag in (False, True):
                extra = ["--stable_softmax_from_config"] if flag else []
                stable_softmax.ENABLED = False
                with contextlib.suppress(Stop):
                    HL.main(["--train_config", cfg, "--set", "a=/x", "--out", td, *extra])
                seen[("loss", flag)] = stable_softmax.ENABLED
                stable_softmax.ENABLED = False
                with contextlib.suppress(Stop):
                    HT.main(["--train_config", cfg, "--set", "/x", "--eval", "a=base", "--out", td, *extra])
                seen[("turnpos", flag)] = stable_softmax.ENABLED
            st = json.dumps({"stable_softmax": True})
            for flag in (False, True):
                extra = ["--stable_softmax_from_config"] if flag else []
                stable_softmax.ENABLED = False
                with contextlib.suppress(Stop):
                    KS.main(
                        ["--codes", "/k", "--dialogues", "/d", "--tts", "a=/t", "--settings", st, "--out", td, *extra]
                    )
                seen[("known", flag)] = stable_softmax.ENABLED
    finally:
        HL.make_tokenizer = orig
        stable_softmax.ENABLED = False
    want = {("loss", False): False, ("loss", True): True, ("turnpos", False): False, ("turnpos", True): True,
            ("known", False): False, ("known", True): True}  # fmt: skip
    check(seen == want, f"5c stable_softmax configured only with the flag / the settings key: {seen}")

    x = np.array([1.0, 2.0, 2.0, 2.0, 3.0, 5.0, 5.0, 4.0])
    y = np.array([3, 1, 2, 2, 4, 7, 6, 5], dtype=float)
    old = float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])

    def avg(v):
        return np.array([np.mean([j for j in range(len(v)) if sorted(v)[j] == a]) for a in v])

    textbook = float(np.corrcoef(avg(x), avg(y))[0, 1])
    check(KS._spearman(x, y) == old, "5d _spearman default = the old double argsort")
    check(abs(KS._spearman(x, y, ties="average") - textbook) < 1e-12 and abs(textbook - old) > 1e-3,
          f"5e ties='average' = the textbook rho ({textbook:.4f}), unlike ordinal ({old:.4f})")  # fmt: skip
    const = np.ones(4)
    check(KS._spearman(x[:4], const, ties="average") is None and KS._spearman(x[:4], const) is not None,
          "5f all-tied ranks under 'average': None (JSON null), not NaN; ordinal unchanged")  # fmt: skip


# ---- 6. B6 ---------------------------------------------------------------------------------------------------------
def section_6():
    from speech_llm.full_duplex.internal_models.moshi import finetune_launcher as MFL

    class Boom(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("boom")

    def batches():
        while True:
            yield torch.zeros(1, 9, 4, dtype=torch.long), torch.ones(1, 4, dtype=torch.bool)

    res = {}
    with tempfile.TemporaryDirectory() as td:
        for full in (False, True):
            knobs = SimpleNamespace(full_finetuning=full, out_dir=__import__("pathlib").Path(td), eval_batches=1,
                                    max_steps=10, general_eval_data=None, weighted_mean=False,
                                    # the arm's loss weights (_arm_ce_weights): the fork's
                                    audio_other_weight=0.01, text_pad_weight=0.5, text_pad_target_share=None,
                                    text_loss_weight=1.0)  # fmt: skip
            ev = MFL._make_eval_fn(
                knobs,
                None,
                core=Boom(),
                device="cpu",
                dep_q=8,
                text_epad_id=None,
                eval_iter=batches(),
                fixed_batches=None,
                is_main=True,
                log=lambda m: None,
            )
            sm = MFL._make_sample_fn(knobs, None, core=Boom(), device="cpu", dep_q=8, text_epad_id=None,
                                     last={"b": next(batches())}, is_main=True, log=lambda m: None)  # fmt: skip
            res[full] = (bool(raises(lambda: ev(5), RuntimeError)), bool(raises(lambda: sm(5), RuntimeError)))
    check(res[False] == (False, False), f"6a LoRA: a failing eval / sample probe is non-fatal (old): {res[False]}")
    check(res[True] == (True, True), f"6b full finetuning: it re-raises (collective callbacks): {res[True]}")


# ---- 7. policy -----------------------------------------------------------------------------------------------------
def section_7():
    from speech_llm.full_duplex.sis_recipe.doriank import policies as P

    def epochs_ok(latest, known):  # 12-03 is in force and POLICY_LATEST is the newest registered epoch
        return P.POLICY_2026_12_01 < P.POLICY_2026_12_03 <= latest == max(known) and P.POLICY_2026_12_03 in known

    check(epochs_ok(P.POLICY_LATEST, P.KNOWN_POLICIES),
          f"7a epochs: 12-01 < 12-03 <= POLICY_LATEST ({P.POLICY_LATEST}) = the newest registered epoch")  # fmt: skip
    check(not epochs_ok(P.POLICY_2026_12_03, P.KNOWN_POLICIES | {"2026-12-04"}),
          "7a CAN FAIL: POLICY_LATEST pointed back to 12-03 while 12-04 is registered")  # fmt: skip
    check(P.haru_isft_policy_hparams(P.POLICY_2026_12_01) == P.item_rng_hparams(P.POLICY_2026_12_01)
          and "ddp_no_sync" not in P.haru_isft_policy_hparams(P.POLICY_2026_12_01)
          and P.haru_isft_policy_hparams(P.POLICY_2026_12_03).get("ddp_no_sync") is True,
          "7b Haru ISFT: 12-01 keeps its keys, 12-03 adds ddp_no_sync")  # fmt: skip
    fams = ("personaplex_lib_lora", "personaplex_lib_full", "moshi_lib", "moshi_lib_full", "moshirag_lib", "rl_grpo",
            "audex_stage0", "audex_stage1")  # fmt: skip
    old = {f: "nonfinite_aux_check" in P.launcher_fix_hparams(P.POLICY_2026_12_01, f) for f in fams}
    new = {f for f in fams if P.launcher_fix_hparams(P.POLICY_2026_12_03, f).get("nonfinite_aux_check") is True}
    check(not any(old.values()) and new == set(P.NONFINITE_AUX_CHECK_FAMILIES),
          f"7c launcher fixes: none at 12-01, nonfinite_aux_check at 12-03 for {sorted(new)}")  # fmt: skip

    from i6_experiments.users.dorian_koch.speech_llm.finetune import HARU_LIB_ADAPTER
    from i6_experiments.users.dorian_koch.speech_llm.lib.finetune_adapters import render_launcher_fix_keys

    def haru_cfg(extra):
        class Job:
            train_data, eval_data, out_rundir, seed, lora_rank, adapter = (
                FakePath("/c"),
                None,
                FakePath("/r"),
                0,
                16,
                HARU_LIB_ADAPTER,
            )

        Job.hparams = {"voice_dir": FakePath("/v"), "lr": 1e-5, "warmup_steps": 10, "grad_accum": 2,
            "audio_weight": 1.0,
                       "text_pad_weight": 0.3, "text_segment_gap": 0.2, "text_at": "start", "text_offset": -1,
                       "lead_in_frames": 4, "max_s": 60.0, "save_every": 100, **extra}  # fmt: skip
        return yaml.safe_load(HARU_LIB_ADAPTER.render_config(Job(), 8, 10))

    old_cfg = haru_cfg(P.haru_isft_policy_hparams(P.POLICY_2026_12_01))
    new_cfg = haru_cfg(P.haru_isft_policy_hparams(P.POLICY_2026_12_03))
    check("ddp_no_sync" not in old_cfg and new_cfg.get("ddp_no_sync") is True,
          "7d the Haru renderer writes ddp_no_sync only when set")  # fmt: skip
    sup = ("stable_softmax", "nonfinite_aux_check")
    check(
        render_launcher_fix_keys({"stable_softmax": True}, sup, who="t") == "stable_softmax: true\n"
        and "nonfinite_aux_check: true" in render_launcher_fix_keys({"nonfinite_aux_check": True}, sup, who="t")
        and raises(
            lambda: render_launcher_fix_keys({"nonfinite_aux_check": True}, ("stable_softmax",), who="t"), ValueError
        ),
        "7e nonfinite_aux_check renders only when set, and is refused by a launcher that does not read it",
    )
    # the hashed hparams (SpeechFinetune hashes its hparams dict): absent at the default = main's hash, set = a new one
    from sisyphus.hash import sis_hash_helper as H

    old_h = {"lr": 1e-5, **P.item_rng_hparams(P.POLICY_2026_12_01)}
    check(H({"lr": 1e-5, **P.haru_isft_policy_hparams(P.POLICY_2026_12_01)}) == H(old_h)
          and H({"lr": 1e-5, **P.haru_isft_policy_hparams(P.POLICY_2026_12_03)}) != H(old_h),
          "7f ddp_no_sync: an arm at 12-01 hashes as before, at 12-03 anew")  # fmt: skip
    ok = True
    for f in P.NONFINITE_AUX_CHECK_FAMILIES:
        at01, at03 = P.launcher_fix_hparams(P.POLICY_2026_12_01, f), P.launcher_fix_hparams(P.POLICY_2026_12_03, f)
        ok &= H({k: v for k, v in at03.items() if k != "nonfinite_aux_check"}) == H(at01) and H(at03) != H(at01)
    check(ok, "7g nonfinite_aux_check: the 12-01 launcher fixes hash as before, the 12-03 ones anew (only this key)")


def main() -> int:
    for sec in (section_1, section_2, section_3, section_4, section_5, section_6, section_7):
        try:
            sec()
        except Exception as e:  # a crashed section is a failure, the others still run
            import traceback

            traceback.print_exc()
            check(False, f"{sec.__name__} crashed: {e!r}")
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

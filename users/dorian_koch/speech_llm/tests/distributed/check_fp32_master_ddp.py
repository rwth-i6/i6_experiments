"""Guard: fp32 master weights under DDP keep every rank's gradients synchronised
(``TrainConfig.fp32_master_keep_dtype``).

WHY. Found 2026-12-03 (haru_isft_v1, 4-GPU DDP, bf16 LoRA): ``Fp32MasterWeights.step`` re-typed each bf16 param for the
optimizer step (``p.data = fp32_master``, then back). Assigning ``.data`` of another dtype makes autograd drop the
param's grad accumulator (``VariableHooks::set_data``), and DDP's all-reduce hook is registered on that accumulator
(``Reducer``): from the second step on nothing was all-reduced. All-bf16 trainables: each rank trained on its own
gradients, silently (real model, 2 GPUs: equal at step 0, apart from step 1). A float32 trainable beside them (the
user-text channel): DDP raised "Expected to have finished reduction in the prior iteration". ``check_ddp_grad_sync.py``
did not see it: one backward, no optimizer step. The fix (``keep_dtype``) is the Megatron-LM / apex pattern: the
optimizer steps separate fp32 master Parameters; the model's params never change dtype.

Drives the real ``train_loop.run_training`` (DDP-wrapped loss module, two gloo processes on CPU, different data per
rank) on a LoRA-shaped toy: a frozen bf16 base, trainable bf16 A / B, optionally a trainable float32 matrix (mixed).

  1. SYNC. keep_dtype on, all-bf16 and mixed, grad_accum 1, 3 and 3 with ``ddp_no_sync``: at EVERY step both ranks hold
     bitwise equal gradients before the optimizer step and equal weights (bf16 and fp32 masters) after it.
  2. EQUIVALENCE. The synced 2-rank run equals one process on the concatenated batches (plain SGD, so the update is
     linear in the gradient): relative error of the master update within bf16 gradient rounding.
  3. CAN FAIL: the old step (keep_dtype off) leaves all-bf16 ranks apart and makes the mixed run raise; a mutant whose
     keep_dtype step re-types the params again is caught the same way.
  4. ONE PROCESS: keep_dtype on vs off over several AdamW steps (weight decay, two groups, mixed dtypes, grad_accum 2):
     bf16 weights, fp32 masters and the optimizer state_dict bitwise equal. CAN FAIL: a keep_dtype step that does not
     carry the optimizer state over is caught.
  5. RESUME. keep_dtype on: N steps, ``save_trainer_state``, a fresh model restored with ``restore_trainer_state``, M
     more steps == N + M uninterrupted, bitwise. CAN FAIL: without the saved masters it differs.

  CUDA_HOME=/usr .venv/bin/python
  recipe/i6_experiments/users/dorian_koch/speech_llm/tests/distributed/check_fp32_master_ddp.py
"""

import itertools
import os
import socket
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))

from speech_llm.full_duplex.moshi_family.training import train_loop  # noqa: E402
from speech_llm.full_duplex.moshi_family.training.train_loop import (  # noqa: E402
    Fp32MasterWeights,
    TrainConfig,
    restore_trainer_state,
    run_training,
    save_trainer_state,
)

FAILS = []
D_IN, R, D_OUT, MICRO = 32, 8, 16, 4


def check(ok: bool, msg: str) -> None:
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAILS.append(msg)


class Toy(torch.nn.Module):
    """A frozen bf16 base + trainable bf16 LoRA A / B (+ a trainable float32 matrix when ``mixed``); ``forward`` is the
    loss, so DDP's reducer is armed by the call."""

    def __init__(self, mixed: bool):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.base = torch.nn.Parameter((torch.randn(D_OUT, D_IN, generator=g) * 0.1).bfloat16(), requires_grad=False)
        self.a = torch.nn.Parameter((torch.randn(R, D_IN, generator=g) * 0.1).bfloat16())
        self.b = torch.nn.Parameter((torch.randn(D_OUT, R, generator=g) * 0.1).bfloat16())
        self.c = torch.nn.Parameter(torch.eye(D_OUT) * 0.5) if mixed else None

    def forward(self, batch):
        x, y = batch
        h = x.bfloat16() @ self.base.T + (x.bfloat16() @ self.a.T) @ self.b.T
        if self.c is not None:
            h = h.float() @ self.c.T
        return ((h.float() - y) ** 2).mean()

    def trainable(self):
        return [p for p in (self.a, self.b, self.c) if p is not None]


def batches(rank: int, concat: bool = False):
    """Rank ``rank``'s micro-batches (its own data); ``concat``: both ranks' micro-batch k side by side."""
    gens = [torch.Generator().manual_seed(100 + r) for r in (range(2) if concat else [rank])]
    while True:
        parts = [(torch.randn(MICRO, D_IN, generator=g), torch.randn(MICRO, D_OUT, generator=g)) for g in gens]
        yield torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def train(model, opt, *, steps, accum, keep, no_sync=False, wrap=None, rank=0, concat=False, start=0, save_fn=None,
          record=None, skip=0):  # fmt: skip
    """``run_training`` as the launchers call it; ``record``: a list that gets (grads before, weights after, masters
    after) of every optimizer step; ``skip``: micro-batches of the stream already consumed (a resume)."""
    loss_mod = wrap or model
    orig = Fp32MasterWeights.step

    def step(self, optimizer):
        before = [p.grad.detach().float().clone() for p in model.trainable()]
        orig(self, optimizer)
        after = [p.detach().float().clone() for p in model.trainable()]
        masters = [self.master[p].detach().clone() for p in self.params]
        if record is not None:
            record.append((before, after, masters))

    Fp32MasterWeights.step = step
    try:
        run_training(
            optimizer=opt,
            base_lrs=[g["lr"] for g in opt.param_groups],
            trainable_params=model.trainable(),
            batch_iter=itertools.islice(batches(rank, concat), skip, None),
            loss_step=loss_mod,
            save_fn=save_fn or (lambda s, f: None),
            cfg=TrainConfig(
                max_steps=steps,
                grad_accum=accum,
                warmup_steps=0,
                save_every=save_every_of(save_fn, steps),
                log_every=10**9,
                fp32_master_weights=True,
                fp32_master_keep_dtype=keep,
                ddp_no_sync=no_sync,
                lr_schedule="constant",
            ),
            out_dir=tempfile.mkdtemp(prefix="check_fp32_master_ddp_"),
            log=lambda m: None,
            is_main=rank == 0,
            start_step=start,
            grad_sync_module=wrap,
        )
    finally:
        Fp32MasterWeights.step = orig


def save_every_of(save_fn, steps):
    return getattr(save_fn, "every", 10**9)


def make_opt(model, kind: str):
    ps = model.trainable()
    if kind == "sgd":
        return torch.optim.SGD([{"params": ps, "lr": 0.05}])
    groups = [{"params": ps[:1], "lr": 1e-3}, {"params": ps[1:], "lr": 3e-3}]
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=1e-2)


# ------------------------------------------------------------------------------------------------ 2 ranks
def worker(rank, port, cfg, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)
    torch.manual_seed(0)
    if cfg.get("mutant"):  # the keep_dtype step re-types the params again (the old step under the new flag)
        base_step = Fp32MasterWeights.step

        def retype(self, optimizer):
            self.keep_dtype = False
            try:
                base_step(self, optimizer)
            finally:
                self.keep_dtype = True

        train_loop.Fp32MasterWeights._step_keep_dtype = retype
    model = Toy(cfg["mixed"])
    wrap = torch.nn.parallel.DistributedDataParallel(model)
    rec = []
    err = None
    try:
        train(model, make_opt(model, cfg["opt"]), steps=cfg["steps"], accum=cfg["accum"], keep=cfg["keep"],
              no_sync=cfg.get("no_sync", False), wrap=wrap, rank=rank, record=rec)  # fmt: skip
    except RuntimeError as e:
        err = str(e).splitlines()[0][:120]
    torch.save({"rec": rec, "err": err}, f"{out}/rank{rank}.pt")
    if err is None:
        dist.barrier()
    dist.destroy_process_group()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def two_ranks(cfg: dict):
    out = tempfile.mkdtemp(prefix="check_fp32_master_ddp_ranks_")
    mp.spawn(worker, args=(free_port(), cfg, out), nprocs=2, join=True)
    return [torch.load(f"{out}/rank{r}.pt", weights_only=False) for r in range(2)]


def ranks_equal(res) -> tuple[bool, str]:
    """(every step: grads, weights and masters bitwise equal across the ranks, a description)."""
    if res[0]["err"] or res[1]["err"]:
        return False, f"raised: {res[0]['err'] or res[1]['err']}"
    r0, r1 = res[0]["rec"], res[1]["rec"]
    if len(r0) != len(r1) or not r0:
        return False, f"{len(r0)} / {len(r1)} steps"
    first_bad = None
    for i, (a, b) in enumerate(zip(r0, r1)):
        same = all(torch.equal(x, y) for part in range(3) for x, y in zip(a[part], b[part]))
        if not same and first_bad is None:
            first_bad = i
    if first_bad is None:
        return True, f"{len(r0)} steps equal"
    g = [float((x - y).abs().max()) for x, y in zip(r0[first_bad][0], r1[first_bad][0])]
    return False, f"apart from step {first_bad} (max |grad diff| {max(g):.2e})"


def master_update_error(ddp_rec, ref_rec, init_masters) -> float:
    """||ddp update - reference update|| / ||reference update|| over the fp32 masters after the last step."""
    num = sum(
        float(((a - m0) - (b - m0)).norm() ** 2) for a, b, m0 in zip(ddp_rec[-1][2], ref_rec[-1][2], init_masters)
    )
    den = sum(float((b - m0).norm() ** 2) for b, m0 in zip(ref_rec[-1][2], init_masters))
    return (num / den) ** 0.5


def main() -> int:
    steps = 5
    # 1 SYNC
    for mixed in (False, True):
        for accum, no_sync in ((1, False), (3, False), (3, True)):
            res = two_ranks({"mixed": mixed, "accum": accum, "no_sync": no_sync, "keep": True, "opt": "adamw",
                             "steps": steps})  # fmt: skip
            ok, why = ranks_equal(res)
            check(
                ok,
                f"1 keep_dtype, {'bf16 + fp32' if mixed else 'all bf16'}, grad_accum {accum}"
                f"{' ddp_no_sync' if no_sync else ''}: ranks' grads and weights equal at every step ({why})",
            )

    # 2 EQUIVALENCE with one process on the concatenated batches (SGD: the update is linear in the gradient)
    for mixed in (False, True):
        res = two_ranks({"mixed": mixed, "accum": 3, "keep": True, "opt": "sgd", "steps": steps})
        ref_model = Toy(mixed)
        m0 = [p.detach().float().clone() for p in ref_model.trainable() if p.dtype != torch.float32]
        ref = []
        train(ref_model, make_opt(ref_model, "sgd"), steps=steps, accum=3, keep=True, concat=True, record=ref)
        err = master_update_error(res[0]["rec"], ref, m0)
        bad = (
            two_ranks({"mixed": False, "accum": 3, "keep": False, "opt": "sgd", "steps": steps}) if not mixed else None
        )
        bad_err = master_update_error(bad[0]["rec"], ref, m0) if bad else float("nan")
        check(
            err < 0.02,
            f"2 {'bf16 + fp32' if mixed else 'all bf16'}: 2-rank synced master update == one process on "
            f"the concatenated batches (relative error {err:.4f}; the unsynced old step: {bad_err:.3f})",
        )
        if bad:
            check(
                bad_err > 5 * err and bad_err > 0.05, f"2 CAN FAIL: the unsynced run is measurably off ({bad_err:.3f})"
            )

    # 3 CAN FAIL
    ok, why = ranks_equal(two_ranks({"mixed": False, "accum": 1, "keep": False, "opt": "adamw", "steps": steps}))
    check(not ok, f"3a CAN FAIL: the old step (keep_dtype off), all bf16: ranks apart ({why})")
    ok, why = ranks_equal(two_ranks({"mixed": True, "accum": 1, "keep": False, "opt": "adamw", "steps": steps}))
    check(not ok, f"3b CAN FAIL: the old step, bf16 + fp32: ({why})")
    ok, why = ranks_equal(two_ranks({"mixed": False, "accum": 3, "keep": True, "mutant": True, "opt": "adamw",
                                     "steps": steps}))  # fmt: skip
    check(not ok, f"3c CAN FAIL: a keep_dtype step that re-types the params: ({why})")

    # 4 ONE PROCESS: bit-identical to the old step
    def one(keep, mutant=False):
        model = Toy(True)
        opt = make_opt(model, "adamw")
        rec = []
        saved = train_loop.Fp32MasterWeights._step_keep_dtype
        if mutant:  # forgets the params' optimizer state every step

            def fresh_state(self, optimizer):
                for p in self.params:
                    optimizer.state.pop(p, None)
                saved(self, optimizer)

            train_loop.Fp32MasterWeights._step_keep_dtype = fresh_state
        try:
            train(model, opt, steps=8, accum=2, keep=keep, record=rec)
        finally:
            train_loop.Fp32MasterWeights._step_keep_dtype = saved
        return rec, opt.state_dict()

    def same(a, b):
        (ra, sa), (rb, sb) = a, b
        w = all(torch.equal(x, y) for s1, s2 in zip(ra, rb) for part in (1, 2) for x, y in zip(s1[part], s2[part]))
        st = sa["state"].keys() == sb["state"].keys() and all(
            (torch.equal(v, sb["state"][i][k]) and v.dtype == sb["state"][i][k].dtype) if torch.is_tensor(v)
            else v == sb["state"][i][k] for i, d in sa["state"].items() for k, v in d.items())  # fmt: skip
        return w and st and sa["param_groups"] == sb["param_groups"]

    old, new = one(False), one(True)
    check(same(old, new), "4 one process, 8 AdamW steps (wd, 2 groups, bf16 + fp32, grad_accum 2): keep_dtype on == "
                          "off "
                          "bitwise (bf16 weights, fp32 masters, optimizer state_dict)")  # fmt: skip
    check(
        not same(old, one(True, mutant=True)), "4 CAN FAIL: a keep_dtype step that drops the optimizer state is caught"
    )

    # 5 RESUME round trip (keep_dtype on)
    def resume(drop_masters: bool) -> bool:
        n, m = 4, 3
        d = Path(tempfile.mkdtemp(prefix="check_fp32_master_ddp_resume_"))
        model = Toy(True)
        opt = make_opt(model, "adamw")
        snap = {}

        def save_at(step, final):
            if step == n and not final:
                save_trainer_state(d, step=step, optimizer=opt)
                snap["w"] = [p.detach().clone() for p in model.trainable()]

        save_at.every = n
        straight = []
        train(model, opt, steps=n + m, accum=2, keep=True, save_fn=save_at, record=straight)
        if drop_masters:
            st = torch.load(d / "trainer_state.pt", weights_only=False)
            st["fp32_masters"] = None
            torch.save(st, d / "trainer_state.pt")
        model2 = Toy(True)
        with torch.no_grad():
            for p, w in zip(model2.trainable(), snap["w"]):
                p.copy_(w)
        opt2 = make_opt(model2, "adamw")
        restore_trainer_state(d / "trainer_state.pt", optimizer=opt2, expect_step=n)
        resumed = []
        train(model2, opt2, steps=n + m, accum=2, keep=True, start=n, record=resumed, skip=n * 2)
        return (
            len(resumed) == m
            and all(torch.equal(x, y) for x, y in zip(straight[-1][1], resumed[-1][1]))
            and all(torch.equal(x, y) for x, y in zip(straight[-1][2], resumed[-1][2]))
        )

    ok = resume(False)
    check(ok, "5 resume at step 4 of 7 (keep_dtype on, bf16 + fp32, AdamW): bit-identical to the uninterrupted run")
    bad = resume(True)
    check(not bad, "5 CAN FAIL: the resume without the saved masters differs")

    print(f"\n{len(FAILS)} FAIL" if FAILS else "\nALL PASS", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

"""Guard: the shared finetune launcher core (``moshi_family/finetune_core.py``), driven for real on CPU.

The core replaced per-launcher copies of setup, save, resume and the data seek (2026-12-01; duplex_framework.md "One
finetune launcher core"). What it must keep true, each checked on the real class / function, each with a mutation of
the REAL core source that re-introduces the old behaviour and must be caught:

  1. SAVE + COMMIT. ``TrainedParamsCheckpoints.save`` writes the weights, the trainer state and ``config.json`` (the
     family's config) in ``checkpoint_<step:06d>/consolidated``.
  2. KILL BEFORE RELEASE. A kill before ``config.json`` leaves a resumable, unreleased checkpoint; ``resume()``
     restores it and releases it (before: MoshiRAG / Audex / Moshi wrote ``config.json`` last and non-atomically and
     never released on resume, so the evals of that step waited forever).
  3. NO REWRITE. Saving a committed step again (``run_training``'s final save repeats the last in-loop one, a resumed
     finished run saves again) leaves it byte-identical. CAN FAIL: the core without the committed check.
  4. KEEP_LAST. The optimizer-state prune keeps the family's ``keep_last`` newest sidecars (base Moshi's
     ``keep_optimizer_state_last``). CAN FAIL: the core not passing it to ``commit_checkpoint``.
  5. RESUME + DATA POSITION, through ``run_finetune`` with a tiny adapter: a run preempted after step 2 continues at
     step 3 on micro-batch ``2 * grad_accum`` when ``resume_data_position`` is on, at micro-batch 0 when off (the
     families whose default is off), and ``after_resume`` runs after the scan and before the loader. CAN FAIL: the
     core seeking by steps, or not at all.

Run from the setup root (or a worktree view), no GPU, ~10 s:
    CUDA_HOME=/usr .venv/bin/python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_finetune_core.py
"""

import inspect
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe" / "speech_llm" / "full_duplex"))
os.environ.setdefault("CUDA_HOME", "/usr")

import torch  # noqa: E402

import moshi_family.finetune_core as fc  # noqa: E402
import moshi_family.train_loop as tl  # noqa: E402

FAILS: list = []


def check(cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        FAILS.append(msg)


def core_variant(old: str = "", new: str = ""):
    """The core module re-executed from its real source with one change (``old`` must be present)."""
    src = inspect.getsource(fc)
    if old:
        assert old in src, f"mutation anchor gone from finetune_core.py: {old!r}"
        src = src.replace(old, new, 1)
    import types

    mod = types.ModuleType(f"finetune_core_variant_{len(sys.modules)}")
    sys.modules[mod.__name__] = mod  # dataclasses look their module up
    exec(compile(src, "<finetune_core variant>", "exec"), mod.__dict__)
    return mod


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Linear(4, 4)
        self.lora_A = torch.nn.Parameter(torch.zeros(4, 4))

    def forward(self, x):
        return self.base(x) + x @ self.lora_A


def ckpts_of(core, out, model, opt, *, keep_last=1, logs=None):
    return core.TrainedParamsCheckpoints(
        out, module=model, optimizer=opt, weights_name="lora.safetensors", predicate=tl.is_lora_param,
        expect={"lora_A"}, config=lambda s: {"lora": {"rank": 4}, "step": s}, is_main=True, keep_last=keep_last,
        log=(logs.append if logs is not None else (lambda m: None)),
    )  # fmt: skip


def stepped(model, opt):
    model.lora_A.grad = torch.ones_like(model.lora_A)
    opt.step()


def check_save_resume():
    print("[1-4] TrainedParamsCheckpoints")
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        model = Tiny()
        model.base.requires_grad_(False)
        opt = torch.optim.AdamW([model.lora_A], lr=1e-2)
        stepped(model, opt)
        logs: list = []
        ck = ckpts_of(fc, out, model, opt, logs=logs)
        ck.save(2)
        d = ck.dir(2)
        check({p.name for p in d.iterdir()} == {"lora.safetensors", "trainer_state.pt", "config.json"}
              and json.loads((d / "config.json").read_text()) == {"lora": {"rank": 4}, "step": 2},
              "1 weights + trainer state + the family's config.json")  # fmt: skip

        # 2. kill before config.json
        real = tl.write_checkpoint_config
        tl.write_checkpoint_config = lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt("kill"))
        stepped(model, opt)
        try:
            ck.save(4)
        except KeyboardInterrupt:
            pass
        finally:
            tl.write_checkpoint_config = real
        d4 = ck.dir(4)
        check((d4 / "lora.safetensors").exists() and (d4 / "trainer_state.pt").exists()
              and not (d4 / "config.json").exists(), "2a a kill before config.json: resumable, not released")  # fmt: skip
        want = model.lora_A.detach().clone()
        model2 = Tiny()
        opt2 = torch.optim.AdamW([model2.lora_A], lr=1e-2)
        step = ckpts_of(fc, out, model2, opt2).resume()
        check(step == 4 and torch.equal(model2.lora_A.detach(), want) and (d4 / "config.json").exists(),
              "2b resume() restores step 4 and releases it")  # fmt: skip

        # 2c/2d. a config.json truncated by an old launcher's in-place write, and older sidecars a kill left before the
        # prune: resume() repairs the one and prunes the other
        (d4 / "config.json").write_text("")
        stale = ck.dir(1)
        stale.mkdir(parents=True)
        tl.save_trainer_state(stale, step=1, optimizer=opt)
        model3 = Tiny()
        opt3 = torch.optim.AdamW([model3.lora_A], lr=1e-2)
        ckpts_of(fc, out, model3, opt3).resume()
        check(json.loads((d4 / "config.json").read_text()) == {"lora": {"rank": 4}, "step": 4},
              "2c resume() rewrites a truncated config.json")  # fmt: skip
        check(not (stale / "trainer_state.pt").exists(), "2d resume() prunes the sidecars a kill left before the prune")
        (d4 / "config.json").write_text("")
        bad = core_variant("            if not config_parses(ckpt_dir / CHECKPOINT_CONFIG_NAME):\n",
                           "            if not (ckpt_dir / CHECKPOINT_CONFIG_NAME).exists():\n")  # fmt: skip
        ckpts_of(bad, out, Tiny(), torch.optim.AdamW([Tiny().lora_A], lr=1e-2)).resume()
        check(
            (d4 / "config.json").read_text() == "", "2e CAN FAIL: a resume checking existence only keeps it truncated"
        )
        (d4 / "config.json").write_text(json.dumps({"lora": {"rank": 4}, "step": 4}))
        # 2f. a newer save killed before its sidecar (weights only): the resume from step 4 must keep step 4's sidecar
        d6 = ck.dir(6)
        d6.mkdir(parents=True)
        (d6 / "lora.safetensors").write_bytes((d4 / "lora.safetensors").read_bytes())
        step = ckpts_of(fc, out, Tiny(), torch.optim.AdamW([Tiny().lora_A], lr=1e-2)).resume()
        check(step == 4 and (d4 / "trainer_state.pt").exists(), "2f a newer partial save: the resumed sidecar is kept")
        bad = core_variant("            if start_step == max(self.saved_steps(), default=start_step):\n",
                           "            if True:\n")  # fmt: skip
        ckpts_of(bad, out, Tiny(), torch.optim.AdamW([Tiny().lora_A], lr=1e-2)).resume()
        check(not (d4 / "trainer_state.pt").exists(), "2g CAN FAIL: an unconditional prune deletes it")
        import shutil

        shutil.rmtree(d6.parent)
        tl.save_trainer_state(d4, step=4, optimizer=opt)

        # 3. no rewrite of the newest committed checkpoint (the final save repeating the last in-loop one)
        before = (d4 / "lora.safetensors").read_bytes()
        with torch.no_grad():
            model.lora_A.add_(1.0)
        ck.save(4, True)
        check((d4 / "lora.safetensors").read_bytes() == before and any("not rewritten" in m for m in logs),
              "3a a committed step saved again stays byte-identical")  # fmt: skip
        bad = core_variant("        if checkpoint_committed(ckpt_dir):\n", "        if False:\n")
        ckpts_of(bad, out, model, opt).save(4, True)
        check(
            (d4 / "lora.safetensors").read_bytes() != before, "3b CAN FAIL: without the committed check it is rewritten"
        )

    # 4. keep_last
    for variant, what in ((fc, "4a keep_last=2 keeps two sidecars"),
                          (core_variant("keep_last=self.keep_last, ", ""), "4b CAN FAIL: keep_last not passed on")):  # fmt: skip
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            model = Tiny()
            opt = torch.optim.AdamW([model.lora_A], lr=1e-2)
            ck = ckpts_of(variant, out, model, opt, keep_last=2)
            for s in (1, 2, 3):
                stepped(model, opt)
                ck.save(s)
            kept = sorted(
                int(p.parent.parent.name.split("_")[-1])
                for p in out.glob("checkpoints/*/consolidated/trainer_state.pt")
            )
            ok = kept == [2, 3]
            check(ok if variant is fc else not ok, f"{what} (kept {kept})")


class FakeAdapter(fc.TrainAdapter):
    """The smallest adapter: a linear model, micro-batch i = the constant i (so the batch ids show the data position)."""

    tag = "core-guard"

    def __init__(self, knobs, core, events):
        super().__init__(knobs)
        self.core, self.events = core, events

    def single_process_device(self):
        return "cpu"

    def load_model(self, dist, log):
        self.model = Tiny()

    def trainable(self, dist, log):
        self.model.base.requires_grad_(False)
        p = [self.model.lora_A]
        return self.core.Trainables(params=p, groups=p, lr=1e-2, base_lrs=[1e-2], group_names=("lora",))

    def checkpoints(self, dist, optimizer, log):
        return ckpts_of(self.core, self.k.out_dir, self.model, optimizer)

    def after_resume(self, start_step, dist, log):
        self.events.append(("after_resume", start_step))

    def make_loader(self, skip_batches):
        self.events.append(("loader", skip_batches))

        def gen():
            i = skip_batches
            while True:
                self.events.append(("batch", i))
                yield torch.full((2, 4), float(i))
                i += 1

        return gen()

    def loss_step(self, batch):
        return self.model(batch).pow(2).mean()

    def train_config(self):
        k = self.k
        return tl.TrainConfig(max_steps=k.max_steps, grad_accum=k.grad_accum, warmup_steps=0, save_every=2, log_every=1,
                              track_weight_delta=False)  # fmt: skip


def run(core, out: Path, *, max_steps: int, rdp: bool):
    cfg_path = out / "cfg.json"
    cfg_path.write_text(json.dumps({"max_steps": max_steps}))
    cfg = tl.load_launcher_config(str(cfg_path))
    knobs = SimpleNamespace(
        out_dir=out, seed=0, grad_accum=3, resume_data_position=rdp, max_steps=int(cfg["max_steps"])
    )
    events: list = []
    ad = FakeAdapter(knobs, core, events)
    core.run_finetune(ad, cfg)
    return events, ad.model.lora_A.detach().clone()


def batches(events):
    return [i for e, i in events if e == "batch"]


def check_resume_position():
    print("[5] run_finetune: resume and the data position")
    import io
    from contextlib import redirect_stdout

    for core, what in ((fc, "the core"),
                       (core_variant("skip = start_step * k.grad_accum if", "skip = start_step if"),
                        "CAN FAIL: a core seeking by steps"),
                       (core_variant("loader = adapter.make_loader(skip_batches=skip)",
                                     "loader = adapter.make_loader(skip_batches=0)"),
                        "CAN FAIL: a core that never seeks")):  # fmt: skip
        with (
            redirect_stdout(io.StringIO()),
            tempfile.TemporaryDirectory() as ta,
            tempfile.TemporaryDirectory() as tb,
            tempfile.TemporaryDirectory() as tc,
        ):
            full_ev, _ = run(core, Path(ta), max_steps=4, rdp=True)
            # a run stopped after its step-2 checkpoint, then started again with the full step count
            part_ev, _ = run(core, Path(tb), max_steps=2, rdp=True)
            res_ev, _ = run(core, Path(tb), max_steps=4, rdp=True)
            run(core, Path(tc), max_steps=2, rdp=False)
            off_ev, _ = run(core, Path(tc), max_steps=4, rdp=False)
        seeks = batches(res_ev)[:6] == list(range(6, 12)) and ("after_resume", 2) in res_ev
        if core is fc:
            order = [e for e, _ in res_ev if e != "batch"]
            check(
                batches(full_ev)[:12] == list(range(12)) and seeks, "5a a resume at step 2 continues at micro-batch 6"
            )
            check(order[:2] == ["after_resume", "loader"], "5b after_resume runs after the scan, before the loader")
            check(batches(off_ev)[:6] == list(range(6)), "5c resume_data_position off: the stream restarts at 0")
            # step 4's LR schedule differs between a 2- and a 4-step run, so compare data, not weights, across max_steps
            check(batches(part_ev)[:6] == list(range(6)), "5d the first leg read micro-batches 0..5")
        else:
            check(not seeks, f"5e {what} is caught")


if __name__ == "__main__":
    check_save_resume()
    check_resume_position()
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL")
    sys.exit(1 if FAILS else 0)

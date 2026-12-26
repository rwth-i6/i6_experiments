"""Guard: the shared finetune launcher core (``moshi_family/training/finetune_core.py``), driven for real on CPU.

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
  6. THE LAUNCHERS' LoRA SAVES (base Moshi, PersonaPlex with its user-text head), through each launcher's real
     ``_checkpoints``: a repeated final save leaves every file byte-identical, and a kill while ``config.json`` is being
     written leaves the step unreleased (never a released, truncated ``config.json``). CAN FAIL: the pre-core
     PersonaPlex LoRA save (rewrote the final checkpoint in place, ``config.json`` by ``write_text``) is caught on both,
     and with ``config.json`` written through a handle (``json.dump``) too.

Run from the setup root (or a worktree view), no GPU, ~10 s:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/training/check_finetune_core.py
"""

import inspect
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
os.environ.setdefault("CUDA_HOME", "/usr")

import torch  # noqa: E402

import speech_llm.full_duplex.moshi_family.training.finetune_core as fc  # noqa: E402
import speech_llm.full_duplex.moshi_family.training.train_loop as tl  # noqa: E402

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
        check(
            (d4 / "lora.safetensors").exists()
            and (d4 / "trainer_state.pt").exists()
            and not (d4 / "config.json").exists(),
            "2a a kill before config.json: resumable, not released",
        )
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
        (stale / "lora.safetensors").write_bytes((d4 / "lora.safetensors").read_bytes())  # a complete older checkpoint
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
        # The prune now ranks only checkpoints with weights AND a sidecar, so it alone no longer deletes d4's sidecar
        # behind a weights-only d6; the mutant therefore also restores the pre-filter ranking (every checkpoint dir).
        old_prune = tl.prune_optimizer_state
        unfiltered = inspect.getsource(old_prune)
        lo = unfiltered.index("            # Rank only checkpoints")
        filt = unfiltered[lo : unfiltered.index("            try:\n                steps.append")]
        ns = dict(vars(tl))
        exec(unfiltered.replace(filt, "", 1), ns)
        tl.prune_optimizer_state = ns["prune_optimizer_state"]
        try:
            ckpts_of(bad, out, Tiny(), torch.optim.AdamW([Tiny().lora_A], lr=1e-2)).resume()
        finally:
            tl.prune_optimizer_state = old_prune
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
    for variant, what in (
        (fc, "4a keep_last=2 keeps two sidecars"),
        (core_variant("keep_last=self.keep_last, ", ""), "4b CAN FAIL: keep_last not passed on"),
    ):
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
    """The smallest adapter: a linear model, micro-batch i = the constant i (so the batch ids show the data
    position)."""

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


def legacy_ppx_lora_save(out: Path, core, opt, head, step: int, final: bool = False, *, dump: bool = False) -> None:
    """The PersonaPlex LoRA save before the shared core (personaplex/finetune_launcher.py ``_make_save_fn``): no
    committed check, ``config.json`` written in place last. The mutant of [6]."""
    import safetensors.torch as st

    d = out / "checkpoints" / f"checkpoint_{step:06d}" / "consolidated"
    d.mkdir(parents=True, exist_ok=True)
    tl.save_trained_params(d / "lora.safetensors", core, predicate=tl.is_lora_param)
    st.save_file({k: v.detach().cpu() for k, v in head.state_dict().items()}, str(d / "user_text_head.safetensors"))
    tl.save_trainer_state(d, step=step, optimizer=opt)
    tl.prune_optimizer_state(out, log=lambda m: None)
    config = {"lora": {"enable": True, "rank": 4, "scaling": 2.0}, "step": step}
    if dump:  # the same in-place write through a handle
        with (d / "config.json").open("w") as f:
            json.dump(config, f)
    else:
        (d / "config.json").write_text(json.dumps(config))


class _KilledMidWrite(BaseException):
    pass


def _kill_config_write():
    """-> (patch, unpatch, fired): while patched, the first write to a ``config.json*`` file opened through ``open`` /
    ``io.open`` / ``Path.open`` (``write_text``, ``json.dump`` into a handle, ...) lands half its data, then the process
    is 'killed'. ``fired`` records that it happened: a writer that bypasses the hook fails the check instead of
    passing it."""
    import builtins
    import io

    real_open, real_builtin, fired = io.open, builtins.open, []

    class Killing:
        def __init__(self, f):
            self.f = f

        def write(self, data):
            self.f.write(data[: len(data) // 2])
            self.f.close()
            fired.append(self.f.name)
            raise _KilledMidWrite(self.f.name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()
            return False

        def __getattr__(self, name):
            return getattr(self.f, name)

    def opener(file, mode="r", *a, **k):
        f = real_open(file, mode, *a, **k)
        if os.path.basename(str(file)).startswith("config.json") and any(c in mode for c in "wax+"):
            return Killing(f)
        return f

    def patch():
        io.open = builtins.open = opener

    def unpatch():
        io.open, builtins.open = real_open, real_builtin

    return patch, unpatch, fired


def lora_save_scenario(save, out: Path, model, head) -> tuple[bool, bool]:
    """-> (a repeated final save left step 2 byte-identical, a kill during config.json left step 4 unreleased)."""
    save(2, False)
    d2 = out / "checkpoints" / "checkpoint_000002" / "consolidated"
    before = {p.name: p.read_bytes() for p in d2.iterdir()}
    with torch.no_grad():
        model.lora_A.add_(1.0)
        for p in head.parameters():
            p.add_(1.0)
    save(2, True)
    same = {p.name: p.read_bytes() for p in d2.iterdir()} == before
    patch, unpatch, fired = _kill_config_write()
    patch()
    try:
        save(4, False)
    except _KilledMidWrite:
        pass
    finally:
        unpatch()
    cfg = out / "checkpoints" / "checkpoint_000004" / "consolidated" / "config.json"
    # the kill must have hit a config write; then: released = config.json exists, and a released step must parse
    unreleased_or_whole = bool(fired) and (not cfg.exists() or fc.config_parses(cfg))
    return same, unreleased_or_whole


def check_launcher_lora_saves():
    print("[6] the launchers' LoRA saves (base Moshi, PersonaPlex + user-text head)")
    import speech_llm.full_duplex.internal_models.moshi.finetune_launcher as ml
    import speech_llm.full_duplex.internal_models.personaplex.finetune_launcher as pl

    def fresh():
        torch.manual_seed(0)
        model, head = Tiny(), torch.nn.Linear(4, 2)
        model.base.requires_grad_(False)
        opt = torch.optim.AdamW([model.lora_A, *head.parameters()], lr=1e-2)
        stepped(model, opt)
        return model, head, opt

    with tempfile.TemporaryDirectory() as td:
        out, (model, head, opt) = Path(td), fresh()
        ck = pl._checkpoints(
            core=model,
            opt=opt,
            tok=None,
            user_head=head,
            stream=None,
            is_main=True,
            log=lambda m: None,
            fsdp=False,
            out_dir=out,
            train_scope="lora",
            lora_rank=4,
            lora_scaling=2.0,
            user_text_delay_frames=None,
            trainable_names=set(),
            model=model,
        )
        same, ok = lora_save_scenario(ck.save, out, model, head)
        d2 = ck.dir(2)
        check({p.name for p in d2.iterdir()} == {"lora.safetensors", "user_text_head.safetensors", "trainer_state.pt",
                                                 "config.json"}, "6a PersonaPlex: adapter + user-text head + sidecar + "
                                                                 "config")  # fmt: skip
        check(same, "6b PersonaPlex: the repeated final save rewrites nothing (adapter, head, sidecar, config)")
        check(ok, "6c PersonaPlex: a kill while config.json is written leaves the step unreleased")
    with tempfile.TemporaryDirectory() as td:
        out, (model, head, opt) = Path(td), fresh()
        knobs = SimpleNamespace(full_finetuning=False, out_dir=out, lora_rank=4, lora_scaling=2.0,
                                keep_optimizer_state_last=1)  # fmt: skip
        ck = ml._checkpoints(knobs, core=model, opt=opt, world=1, is_main=True, log=lambda m: None)
        same, ok = lora_save_scenario(ck.save, out, model, torch.nn.Linear(4, 2))
        check(same and ok, "6d base Moshi: no rewrite of the final checkpoint, no released truncated config.json")
    with tempfile.TemporaryDirectory() as td:
        out, (model, head, opt) = Path(td), fresh()
        same, ok = lora_save_scenario(lambda s, f: legacy_ppx_lora_save(out, model, opt, head, s, f), out, model, head)
        check(not same and not ok, "6e CAN FAIL: the pre-core PersonaPlex save is caught on both (in-place rewrite, "
              "a released truncated config.json)")  # fmt: skip
    with tempfile.TemporaryDirectory() as td:
        out, (model, head, opt) = Path(td), fresh()
        _, ok = lora_save_scenario(
            lambda s, f: legacy_ppx_lora_save(out, model, opt, head, s, f, dump=True), out, model, head
        )
        check(not ok, "6f CAN FAIL: ... also when it writes config.json through a handle (json.dump)")


if __name__ == "__main__":
    check_save_resume()
    check_resume_position()
    check_launcher_lora_saves()
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL")
    sys.exit(1 if FAILS else 0)

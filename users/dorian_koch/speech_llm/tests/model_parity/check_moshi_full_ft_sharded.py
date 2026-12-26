"""Guard: a NEW base-Moshi full finetune saves in PersonaPlex's sharded layout, and every reader still loads it.

Decided 2026-12-01: a base-Moshi full finetune at ``RULE_MOSHI_FULL_SHARDED`` or newer trains with fp32 master weights
under FSDP2 and saves ``finetune_core.ShardedFullCheckpoints`` (per-rank DCP resume shards, no rank-0 gather of the
optimizer state, bf16 ``consolidated/model.safetensors``); older full-FT arms keep the gathered bf16 layout. Each
point drives the real code (``moshi_finetune_launcher._select_trainable`` / ``_checkpoints``, a tiny real base-Moshi
``LMModel``, two gloo ranks on CPU):

  [1] POLICY. ``runs.train`` of MOSHI_LIB_FULL renders ``full_ft_sharded: true`` at RULE_MOSHI_FULL_SHARDED and no such
      key one epoch earlier (so no existing arm re-hashes); a LoRA arm refuses the key; ``resume_data_position: false``
      (the opt-out of the core's resume default) renders for both. CAN FAIL: a rule that fires for
      every epoch is caught.
  [2] TRAIN. With the key, the sharded parameters AdamW steps are fp32 DTensors (the masters); the run's checkpoints
      are ``ShardedFullCheckpoints``.
  [3] SAVE. ``checkpoint_<step>/resume/COMPLETE.json`` + ``consolidated/model.safetensors``; no ``trainer_state.pt``
      (nothing gathers the optimizer).
  [4] READ. ``speech_inference.expected_checkpoint_glob(run, "full", step)`` (what ``ResolveOverlayCheckpoint`` and the
      checkpoint evals wait for) finds the checkpoint with its ``consolidated/model.safetensors``, and
      ``build.overlay_state_dict`` (the eval / export overlay of a full finetune) loads them into an unwrapped
      base-Moshi LM: every key fits, every parameter == the trained master in bf16.
  [5] RESUME. A fresh model restores step, fp32 masters, AdamW moments and each rank's RNG state exactly.
  [6] CAN FAIL: without the key (an old arm) the parameters are bf16 and the checkpoints the gathered class, so [2]
      would flag a launcher that ignored the key.

CPU, gloo, no GPU, ~1 min (setup ``.venv``):
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/model_parity/check_moshi_full_ft_sharded.py
"""

import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")
FULL_DUPLEX = SETUP / "recipe" / "speech_llm" / "full_duplex"

FAILURES: list = []


def check(cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        FAILURES.append(msg)


WORKER = r'''
import functools, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.environ["FULL_DUPLEX"])))  # speech_llm's parent
import speech_llm.full_duplex.moshi_family.training.fsdp_full_ft as F
import speech_llm.full_duplex.internal_models.moshi.finetune_launcher as ml
from speech_llm.full_duplex.moshi_family.build import overlay_state_dict
from speech_llm.full_duplex.moshi_family.training.finetune_core import ShardedFullCheckpoints
from speech_llm.full_duplex.moshi_family.models import loaders
from speech_llm.full_duplex.moshi_family.models.lm import LMModel
from speech_llm.full_duplex.moshi_family.training.train_data_common import MOSHI_FORK_CE_WEIGHTS, duplex_ce_loss

rank = int(os.environ["RANK"])
dist.init_process_group("gloo")
world = dist.get_world_size()
# the launcher shards on torch's default mesh (a GPU one); here the same call on a CPU mesh
F.shard_for_full_ft = functools.partial(F.shard_for_full_ft, mesh=init_device_mesh("cpu", (world,)))
ROOT = Path(os.environ["CKPT_ROOT"])
FAIL = []
noop = lambda *a, **k: None


def check(ok, msg):
    if not ok:
        FAIL.append(msg)


TINY = dict(dim=32, num_heads=2, num_layers=2, hidden_scale=2.0, text_card=100, context=64,
            depformer_dim=16, depformer_dim_feedforward=32, depformer_num_heads=2, depformer_num_layers=1)


def build():
    """The LM as the launcher loads it: bf16."""
    torch.manual_seed(0)
    kw = dict(loaders._lm_kwargs)
    kw.update(TINY)
    lm = LMModel(device="cpu", dtype=torch.bfloat16, **kw)
    lm.to(dtype=torch.bfloat16)
    with torch.no_grad():
        for p in lm.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.02)
    return lm


def knobs(sharded):
    return SimpleNamespace(full_finetuning=True, full_ft_sharded=sharded, out_dir=ROOT / ("new" if sharded else "old"),
                           keep_optimizer_state_last=1, lora_rank=4, lora_scaling=2.0)


def trained(k):
    lm, core, named, trainable, _ = ml._select_trainable(build(), k, is_dist=True, world=world, local_rank=0, log=noop)
    opt = torch.optim.AdamW(trainable, lr=1e-3, betas=(0.9, 0.95))
    g = torch.Generator().manual_seed(100 + rank)
    codes = torch.randint(0, 50, (2, 17, 12), generator=g)
    codes[:, 0] = torch.randint(0, 100, (2, 12), generator=g)
    mask = torch.ones(2, 12, dtype=torch.bool)
    duplex_ce_loss(lm(codes), codes, mask, dep_q=core.dep_q, weights=MOSHI_FORK_CE_WEIGHTS).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return lm, core, named, opt


# [2] train with the key
k = knobs(True)
lm, core, named, opt = trained(k)
dt = {type(p).__name__ + "/" + str(p.dtype) for _, p in named}
check(dt == {"DTensor/torch.float32"}, f"[2] full_ft_sharded: params are fp32 DTensors (masters), got {dt}")
ck = ml._checkpoints(k, core=core, opt=opt, world=world, is_main=rank == 0, log=noop)
check(isinstance(ck, ShardedFullCheckpoints), f"[2] full_ft_sharded: checkpoints are {type(ck).__name__}")
masters = {n: p.full_tensor().detach().clone() for n, p in named}
torch.manual_seed(1234 + rank)  # a per-rank RNG position the resume must restore
rng_saved = torch.get_rng_state()
moments = {n: opt.state[p]["exp_avg"].full_tensor().detach().clone() for n, p in named}
ck.save(1)
ck.save(1, True)  # run_training's final save on the cadence: skipped, not rewritten
dist.barrier()

# [3] files, [4] the readers' overlay
d = k.out_dir / "checkpoints" / "checkpoint_000001"
if rank == 0:
    check((d / "resume" / "COMPLETE.json").exists() and (d / "consolidated" / "model.safetensors").exists(),
          "[3] resume/COMPLETE.json + consolidated/model.safetensors")
    check(not list(d.rglob("trainer_state.pt")), "[3] no gathered trainer_state.pt")
    import safetensors.torch as st

    sd = st.load_file(str(d / "consolidated" / "model.safetensors"))
    fresh = build()
    check(set(sd) == set(fresh.state_dict()), f"[4] the weights' keys == an unwrapped LM's ({len(sd)})")
    n = overlay_state_dict(fresh, str(d / "consolidated" / "model.safetensors"), tag="guard")
    own = dict(fresh.named_parameters())
    same = all(torch.equal(own[nm].detach(), masters[nm].to(torch.bfloat16)) for nm in masters)
    check(n == len(sd) and same, "[4] overlay_state_dict loads it: every parameter == the trained master in bf16")
dist.barrier()

# [5] resume in a fresh model
lm2, core2, named2, _ = (lambda r: (r[0], r[1], r[2], None))(
    ml._select_trainable(build(), k, is_dist=True, world=world, local_rank=0, log=noop))
opt2 = torch.optim.AdamW([p for _, p in named2], lr=1e-3, betas=(0.9, 0.95))
torch.manual_seed(999)
check(not torch.equal(torch.get_rng_state(), rng_saved), "[5] (non-vacuous: the RNG moved before the resume)")
step = ml._checkpoints(k, core=core2, opt=opt2, world=world, is_main=rank == 0, log=noop).resume()
p2 = dict(named2)
ok_w = all(torch.equal(p2[n].full_tensor(), masters[n]) for n in masters)
ok_m = all(torch.equal(opt2.state[p2[n]]["exp_avg"].full_tensor(), moments[n]) for n in moments)
check(step == 1 and ok_w and ok_m, f"[5] resume: step {step}, fp32 masters exact {ok_w}, AdamW moments exact {ok_m}")
check(torch.equal(torch.get_rng_state(), rng_saved), "[5] resume: each rank's torch RNG state restored")

# [6] an old arm (no key): bf16 params, the gathered layout
ko = knobs(False)
_, core3, named3, opt3 = trained(ko)
dt3 = {str(p.dtype) for _, p in named3}
ck3 = ml._checkpoints(ko, core=core3, opt=opt3, world=world, is_main=rank == 0, log=noop)
check(dt3 == {"torch.bfloat16"} and not isinstance(ck3, ShardedFullCheckpoints),
      f"[6] CAN FAIL: without the key the params are {dt3} and the checkpoints {type(ck3).__name__}")

gathered = [None] * world
dist.all_gather_object(gathered, FAIL)
if rank == 0:
    flat = [f for g in gathered for f in g]
    print("FAILED:\n  - " + "\n  - ".join(flat) if flat else "WORKER OK")
dist.destroy_process_group()
sys.exit(1 if (rank == 0 and any(gathered)) else 0)
'''


def check_policy():
    print("[1] policy: new full-FT arms get the key, older ones do not")
    import sisyphus.job
    import yaml
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm.lib import finetune_adapters
    from speech_llm.full_duplex.sis_recipe.doriank import policies, runs
    from speech_llm.full_duplex.sis_recipe.doriank.train_config import MOSHI_LIB, MOSHI_LIB_FULL, Corpus

    corpus = Corpus(mix=tk.Path("/dev/null/corpus", hash_overwrite="moshi_full_sharded_guard"), duration_sec=60)

    def cfg(model, policy, extra=None):
        # RULE_NO_GRAD_ACCUM: an arm states grad_accum=1 and its per-GPU batch
        extra = {"grad_accum": 1, "per_gpu_batch": 4, **(extra or {})}
        sisyphus.job.created_jobs.clear()
        job = runs.train("moshi_full_sharded_guard", model=model, corpus=corpus, policy=policy, steps=100,
                         extra_hparams=extra, evals=False, register=False).job  # fmt: skip
        return yaml.safe_load(job.adapter.render_config(job, job.adapter.batch_size, 100)), job

    rule, before = policies.RULE_MOSHI_FULL_SHARDED, policies.POLICY_2026_11_30
    new, new_job = cfg(MOSHI_LIB_FULL, rule)
    old, old_job = cfg(MOSHI_LIB_FULL, before)
    check(new.get("full_ft_sharded") is True, f"MOSHI_LIB_FULL at {rule}: full_ft_sharded: true")
    check("full_ft_sharded" not in old, f"MOSHI_LIB_FULL at {before}: no such key (an existing arm's config unchanged)")
    check(new_job._sis_id() != old_job._sis_id(), "... and the two hash apart (a new arm, never an old one)")
    lora, _ = cfg(MOSHI_LIB, rule)
    check("full_ft_sharded" not in lora, f"MOSHI_LIB (LoRA) at {rule}: no such key")
    try:
        cfg(MOSHI_LIB, before, {"full_ft_sharded": True})
        check(False, "a LoRA arm refuses full_ft_sharded")
    except ValueError:
        check(True, "a LoRA arm refuses full_ft_sharded")
    for model in (MOSHI_LIB, MOSHI_LIB_FULL):  # the resume opt-out the core's default allows (rendered only when set)
        off, _ = cfg(model, rule, {"resume_data_position": False})
        check(off.get("resume_data_position") is False, f"{model.adapter.name}: resume_data_position: false renders")
    # CAN FAIL: a rule dated at the first epoch would give every old full-FT arm the key
    saved = runs.RULE_MOSHI_FULL_SHARDED
    runs.RULE_MOSHI_FULL_SHARDED = policies.POLICY_2026_07_31
    try:
        old_mut, _ = cfg(MOSHI_LIB_FULL, before)
    finally:
        runs.RULE_MOSHI_FULL_SHARDED = saved
    check(old_mut.get("full_ft_sharded") is True, "CAN FAIL: a rule firing for every epoch reaches the old arm")
    del finetune_adapters


def check_save_load():
    print("[2-6] the launcher's full finetune with full_ft_sharded, two gloo ranks")
    sys.path.insert(0, str(FULL_DUPLEX.parents[1]))  # speech_llm's parent
    with tempfile.TemporaryDirectory() as td:
        worker = Path(td) / "_check_moshi_full_ft_sharded_worker.py"
        worker.write_text(WORKER)
        env = dict(os.environ, FULL_DUPLEX=str(FULL_DUPLEX), CKPT_ROOT=td, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
        proc = subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node=2", "--standalone", str(worker)],
            env=env, capture_output=True, text=True, timeout=900, check=False,
        )  # fmt: skip
        out = proc.stdout + proc.stderr
        check("WORKER OK" in out, "worker: [2] fp32 masters + sharded checkpoints, [3] files, [4] overlay, [5] resume, "
              "[6] the old layout without the key")  # fmt: skip
        if "WORKER OK" not in out:
            print(out[-4000:])
        # [4] what ResolveOverlayCheckpoint / the checkpoint evals wait for
        from i6_experiments.users.dorian_koch.speech_llm.speech_inference import expected_checkpoint_glob

        hits = glob.glob(expected_checkpoint_glob(str(Path(td) / "new"), "full", 1))
        check(
            len(hits) == 1 and (Path(hits[0]) / "consolidated" / "model.safetensors").is_file(),
            f"[4] expected_checkpoint_glob(run, 'full', 1) finds the checkpoint, its weights inside {hits}",
        )


if __name__ == "__main__":
    check_policy()
    check_save_load()
    print("ALL PASS" if not FAILURES else f"{len(FAILURES)} FAIL")
    sys.exit(1 if FAILURES else 0)

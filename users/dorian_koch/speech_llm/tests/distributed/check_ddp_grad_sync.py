"""Guard: a multi-GPU run must actually synchronise gradients.

The bug this exists for: ``loss_step`` called ``core.forward(codes)`` -- the module INSIDE the
``DistributedDataParallel`` wrapper. DDP synchronises gradients from its own ``forward``, which arms
the reducer for the backward pass; bypassing it means the reducer is never armed and **no all-reduce
happens**. Every 4-GPU LoRA arm was therefore training four independent replicas, each on its own
data shard, and saving rank 0's -- so a run labelled "effective batch 8 x 4 ranks = 32" was really
effective batch 8 on a quarter of the data.

Nothing about that fails. The loss curve is smooth, the run finishes, the checkpoint loads, and the
benchmark returns a plausible number. It is only visible if you go looking for it, which is what
makes it worth a standing check.

Two halves, because either alone is weak:

1. **Behavioural.** Drive real DDP over two gloo processes with DIFFERENT data per rank and assert
   that ``ddp(x)`` leaves the ranks' gradients identical while ``inner.forward(x)`` does not. The
   second assertion is what stops this check from passing vacuously on a build where DDP happened to
   synchronise anyway.

2. **Source.** Assert the launcher does not call ``.forward(`` on a module at all. The behavioural
   half proves the property of DDP; only this half proves *our* code still relies on it. They are
   different claims and the bug lived in the gap between them.

Widened for a launcher-setup bug: PersonaPlex's LM has no ``forward``, and its launcher wrapped
the LM in DDP and then called ``core.forward_train`` -- the same bypass, in a launcher the old
``moshi_family/*_launcher.py`` glob never scanned. Now:

  * the behavioural half also drives the REAL model paths: tiny base-Moshi and PersonaPlex ``LMModel``s
    + LoRA + activation checkpointing, PersonaPlex through the launcher's own ``_ForwardTrain`` adapter,
    under DDP as the launchers build it for new arms -- synchronised through the wrapper, and NOT via
    ``core.forward_train``;
  * 🔴 found while widening it: **``DDP(static_graph=True)`` never all-reduces a module that returns a
    dataclass** (the ``LMOutput``): DDP finds no tensor in the output, its static-graph reducer is never
    armed, and every rank keeps its own gradients (114/114 base-Moshi LoRA grads differing; torch 2.11
    and the job venv's 2.12). The toy ``nn.Linear`` above returns a tensor, which is why this check
    passed while every multi-GPU base-Moshi LoRA arm since 2026-07-31 ran ``static_graph=True``. The
    measurement is printed every run (not asserted: a torch that fixes it must not fail the check);
  * LoRA + our (non-reentrant) activation checkpointing under DDP WITHOUT ``static_graph`` synchronises
    and does not raise -- the Moshi launcher's old comment that static_graph is "REQUIRED" for
    checkpointing predates ``use_reentrant=False``;
  * (2026-09-23, p5) the PersonaPlex FULL finetune under FSDP2, sharded exactly as the launcher shards it
    (``shard_for_full_ft(core, root=_ForwardTrain(core), master_dtype=float32)``): every rank's
    reduce-scattered gradient is the mean of the ranks' own full-model gradients on their own data, and
    ``core.forward_train`` on the sharded model does not train (it raises on the still-sharded embeddings);
  * the source half scans every ``moshi_family/**/*launcher.py``, rejects any ``.forward*()`` method call
    inside a ``loss_step`` (``forward_train`` included) and any literal ``static_graph=True`` (base
    Moshi's is the config key ``ddp_static_graph``: True only for arms rendered before 2026-09-23), with
    mutations of the real launchers showing both rules fire.

Runs on CPU with gloo, no GPU:

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/distributed/check_ddp_grad_sync.py
"""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path
from pathlib import Path as _FsPath

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib
from _guardlib import family_sources, moved_source  # noqa: E402

# abspath, NOT resolve(): entries under `recipe/` are symlinks into the `projects/` repos.
RECIPE = _FsPath(os.path.abspath(__file__)).parents[6]
FULL_DUPLEX = RECIPE / "speech_llm/full_duplex"


#: The worker's tolerance tests, NaN-safe: a NaN spread (a rank's gradient NaN) is neither "synchronised" nor "differs"
#: (``nan > tol`` and ``nan < tol`` are both False, so the plain comparisons passed it). Exec'd into the worker and
#: here.
TOLERANCE = r'''
def exceeds(x, tol):
    """``x`` is not a number <= ``tol`` (NaN exceeds every tolerance)."""
    return not (x <= tol)

def below(x, tol):
    """``x`` is not a number >= ``tol`` (NaN is below every tolerance)."""
    return not (x >= tol)

def worst_of(xs):
    """The largest of ``xs``, NaN if any is NaN (``max`` keeps a finite value it met first and drops a later NaN)."""
    xs = [float(x) for x in xs]
    return float("nan") if any(x != x for x in xs) else max(xs)
'''
_TOL: dict = {}
exec(TOLERANCE, _TOL)  # the same two functions here as in the worker
exceeds, below, worst_of = _TOL["exceeds"], _TOL["below"], _TOL["worst_of"]

WORKER = (
    TOLERANCE
    + r'''
import os, sys
import torch, torch.nn as nn
import torch.distributed as dist

rank = int(os.environ["RANK"])
dist.init_process_group("gloo")
world = dist.get_world_size()

def build():
    torch.manual_seed(7)
    return nn.Linear(8, 8, bias=False)

def spread(use_ddp_forward):
    m = build()
    ddp = nn.parallel.DistributedDataParallel(m, static_graph=True)
    # Different data per rank: if gradients are synchronised they must agree afterwards, and if
    # they are not, they cannot -- so the test has no way to pass by accident.
    x = torch.full((2, 8), float(rank + 1))
    (ddp(x) if use_ddp_forward else m.forward(x)).pow(2).sum().backward()
    g = next(m.parameters()).grad.detach().clone()
    got = [torch.zeros_like(g) for _ in range(world)]
    dist.all_gather(got, g)
    return worst_of(float((got[0] - o).abs().max()) for o in got[1:])

def gather_spread(params):
    g = torch.cat([p.grad.detach().flatten() for p in params if p.grad is not None])
    got = [torch.zeros_like(g) for _ in range(world)]
    dist.all_gather(got, g)
    return worst_of(float((got[0] - o).abs().max()) for o in got[1:])

sys.path.insert(0, os.path.dirname(os.path.dirname(os.environ["FULL_DUPLEX"])))  # speech_llm's parent
from speech_llm.full_duplex.common.moshi_lib.build import LoraConfig, apply_lora_to
from speech_llm.full_duplex.common.moshi_lib.modules.lora import replace_all_linear_with_lora
from speech_llm.full_duplex.common.moshi_lib.modules.transformer import StreamingTransformer
from speech_llm.full_duplex.common.moshi_lib.models import loaders as moshi_loaders
from speech_llm.full_duplex.common.moshi_lib.models.lm import LMModel as MoshiLM
from speech_llm.full_duplex.internal_models.personaplex.finetune_launcher import _ForwardTrain
from speech_llm.full_duplex.internal_models.personaplex.models import loaders
from speech_llm.full_duplex.internal_models.personaplex.models.lm import LMModel
from speech_llm.full_duplex.common.training.train_data_common import (
    MOSHI_FORK_CE_WEIGHTS,
    PAPER_CE_WEIGHTS,
    duplex_ce_loss,
)
from speech_llm.full_duplex.common.training.train_loop import is_lora_param

TINY = dict(dim=32, num_heads=2, num_layers=2, hidden_scale=2.0, text_card=100, context=64,
            depformer_dim=16, depformer_dim_feedforward=32, depformer_num_heads=2, depformer_num_layers=1)

def lm_spread(kind, through_wrapper, static_graph):
    """A launcher's training path on a tiny real LM + LoRA + checkpointing, different data per rank.
    kind: "moshi" (models/lm.py, called directly as the Moshi launcher does) or "personaplex" (through
    the launcher's _ForwardTrain adapter)."""
    torch.manual_seed(0)
    if kind == "moshi":
        kw = dict(moshi_loaders._lm_kwargs)
        kw.update(TINY)
        core = MoshiLM(device="cpu", dtype=torch.float32, **kw)
    else:
        kw = dict(loaders._lm_kwargs)
        kw.update(TINY, dep_q=16)
        core = LMModel(device="cpu", dtype=torch.float32, **kw)
    apply_lora_to(core, LoraConfig(rank=2, scaling=2.0), dtype=torch.float32)
    with torch.no_grad():
        for n, p in core.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)  # non-zero B, so lora_A has a gradient too
    for n, p in core.named_parameters():
        p.requires_grad = is_lora_param(n)
    core.transformer.checkpointing = True
    core.train()
    model = nn.parallel.DistributedDataParallel(
        core if kind == "moshi" else _ForwardTrain(core), static_graph=static_graph
    )
    g = torch.Generator().manual_seed(100 + rank)
    codes = torch.randint(0, 50, (1, 17, 20), generator=g)
    codes[:, 0] = torch.randint(0, 100, (1, 20), generator=g)
    mask = torch.ones(1, 20, dtype=torch.bool)
    if kind == "moshi":
        out = model(codes) if through_wrapper else core.forward(codes)
        duplex_ce_loss(out, codes, mask, dep_q=core.dep_q, weights=MOSHI_FORK_CE_WEIGHTS).backward()
    else:
        out = model(codes) if through_wrapper else core.forward_train(codes)
        duplex_ce_loss(out, codes, mask, dep_q=core.dep_q, weights=PAPER_CE_WEIGHTS).backward()
    return gather_spread(core.parameters())

def ppx_fsdp_spread(through_wrapper):
    """PersonaPlex FULL finetune under FSDP2 as the launcher shards it (fp32 masters, _ForwardTrain as the root;
    fp32 compute here so the comparison is exact), different data per rank. Synchronised means: the gathered
    gradient == the MEAN of the ranks' own unsharded gradients. -> max deviation (inf if the path raises)."""
    from torch.distributed.device_mesh import init_device_mesh
    from speech_llm.full_duplex.common.training.fsdp_full_ft import shard_for_full_ft

    kw = dict(loaders._lm_kwargs)
    kw.update(TINY, dep_q=16)

    def fresh():
        torch.manual_seed(0)
        m = LMModel(device="cpu", dtype=torch.float32, **kw)
        m.transformer.checkpointing = True
        m.train()
        return m

    g = torch.Generator().manual_seed(100 + rank)
    codes = torch.randint(0, 50, (1, 17, 20), generator=g)
    codes[:, 0] = torch.randint(0, 100, (1, 20), generator=g)
    mask = torch.ones(1, 20, dtype=torch.bool)
    ref = fresh()
    duplex_ce_loss(_ForwardTrain(ref)(codes), codes, mask, dep_q=16, weights=PAPER_CE_WEIGHTS).backward()
    local = torch.cat([p.grad.detach().flatten() for p in ref.parameters()])
    parts = [torch.zeros_like(local) for _ in range(world)]
    dist.all_gather(parts, local)
    mean = sum(parts) / world
    core = fresh()
    w = _ForwardTrain(core)
    shard_for_full_ft(core, root=w, master_dtype=torch.float32, param_dtype=torch.float32,
                      mesh=init_device_mesh("cpu", (world,)))
    try:
        out = w(codes) if through_wrapper else core.forward_train(codes)
        duplex_ce_loss(out, codes, mask, dep_q=16, weights=PAPER_CE_WEIGHTS).backward()
    except Exception:
        return float("inf")
    full = torch.cat([p.grad.full_tensor().detach().flatten() for p in core.parameters()])
    return float((full - mean).abs().max())

def ckpt_no_static_graph_spread():
    """LoRA + activation checkpointing under DDP WITHOUT static_graph, as MoshiRAG wraps it; 3 steps."""
    torch.manual_seed(0)
    tr = StreamingTransformer(d_model=32, num_heads=2, num_layers=2, dim_feedforward=64, causal=True,
                              context=64, positional_embedding="rope", checkpointing=True)
    for p in tr.parameters():
        p.requires_grad = False
    replace_all_linear_with_lora(tr, rank=4, scaling=2.0)
    for n, p in tr.named_parameters():
        p.requires_grad = "lora_" in n
        if "lora_B" in n:
            nn.init.normal_(p, std=0.1)
    ddp = nn.parallel.DistributedDataParallel(tr, static_graph=False)
    spreads = []
    for _ in range(3):
        ddp(torch.randn(2, 10, 32) * (rank + 1)).pow(2).mean().backward()
        spreads.append(gather_spread(tr.parameters()))
        for p in tr.parameters():
            p.grad = None
    return worst_of(spreads)

wrapped = spread(True)
bypassed = spread(False)
# As the launchers build DDP for new arms: static_graph off (base Moshi via ddp_static_graph=False).
moshi_wrapped = lm_spread("moshi", True, static_graph=False)
ppx_wrapped = lm_spread("personaplex", True, static_graph=False)
ppx_bypassed = lm_spread("personaplex", False, static_graph=False)
ppx_fsdp_wrapped = ppx_fsdp_spread(True)
ppx_fsdp_bypassed = ppx_fsdp_spread(False)
# The trap (reported, not asserted): what every multi-GPU base-Moshi LoRA arm before 2026-09-23 ran.
moshi_static = lm_spread("moshi", True, static_graph=True)
try:
    ckpt_nosg = ckpt_no_static_graph_spread()
except Exception as e:  # the failure the Moshi launcher's comment predicts
    ckpt_nosg = f"{type(e).__name__}: {e}"
fail = []
if exceeds(wrapped, 1e-9):
    fail.append(f"ddp(x) left ranks disagreeing by {wrapped} -- DDP is not synchronising at all")
if below(bypassed, 1e-6):
    fail.append(f"inner.forward(x) ALSO synchronised (spread {bypassed}) -- this check cannot "
                f"detect the bypass on this build, so it proves nothing")
if exceeds(moshi_wrapped, 1e-6):
    fail.append(f"base-Moshi LM under DDP (static_graph off) left ranks disagreeing by {moshi_wrapped}")
if exceeds(ppx_wrapped, 1e-6):
    fail.append(f"PersonaPlex through _ForwardTrain+DDP left ranks disagreeing by {ppx_wrapped}")
if below(ppx_bypassed, 1e-6):
    fail.append(f"PersonaPlex core.forward_train ALSO synchronised ({ppx_bypassed}) -- cannot detect bug 3")
if exceeds(ppx_fsdp_wrapped, 1e-5):
    fail.append(f"PersonaPlex full FT under FSDP2 through _ForwardTrain: gradient != rank mean by {ppx_fsdp_wrapped}")
if below(ppx_fsdp_bypassed, 1e-6):
    fail.append(f"PersonaPlex FSDP2 core.forward_train ALSO gives the synchronised gradient ({ppx_fsdp_bypassed})")
if not isinstance(ckpt_nosg, float) or exceeds(ckpt_nosg, 1e-6):
    fail.append(f"LoRA + checkpointing under DDP without static_graph: {ckpt_nosg}")
if rank == 0:
    print(f"WRAPPED {wrapped}")
    print(f"BYPASSED {bypassed}")
    print(f"MOSHI_WRAPPED {moshi_wrapped}")
    print(f"MOSHI_STATIC_GRAPH_TRUE {moshi_static}")
    print(f"PPX_WRAPPED {ppx_wrapped}")
    print(f"PPX_BYPASSED {ppx_bypassed}")
    print(f"PPX_FSDP_WRAPPED {ppx_fsdp_wrapped}")
    print(f"PPX_FSDP_BYPASSED {ppx_fsdp_bypassed}")
    print(f"CKPT_NO_STATIC_GRAPH {ckpt_nosg}")
    print("WORKER FAILED: " + " | ".join(fail) if fail else "WORKER OK")
dist.destroy_process_group()
sys.exit(1 if (rank == 0 and fail) else 0)
'''
)


def worker_ok(returncode, out):
    """The worker run passed: rank 0 printed WORKER OK AND every rank exited 0 (a rank that dies after rank 0's verdict,
    e.g. in the process-group teardown, is a failed run too)."""
    return returncode == 0 and "WORKER OK" in out


def is_ddp_ref(v, names) -> bool:
    """``v`` names a DDP wrapper: ``X`` / ``a.b.X`` with ``X`` in ``names``, or ``partial(<such>, ...)``."""
    if isinstance(v, ast.Call) and getattr(v.func, "attr", getattr(v.func, "id", None)) == "partial" and v.args:
        return is_ddp_ref(v.args[0], names)
    return getattr(v, "attr", getattr(v, "id", None)) in names


def ddp_names(tree):
    """The names a DDP wrapper is called by in this module: the defaults plus every import alias of
    ``DistributedDataParallel`` (``from torch.nn.parallel import DistributedDataParallel as Wrap``), any plain
    rebinding of a DDP name (``Wrap = DDP``, ``Wrap = partial(DDP, ...)``) and any parameter whose default is one
    (``def launch(m, wrap=DDP)``)."""
    names = {"DistributedDataParallel", "DDP", "ddp_wrap"}  # ddp_wrap: finetune_core's helper (forwards **kw)
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            names.update(a.asname for a in n.names if a.asname and a.name in names)
    changed = True
    while changed:  # Wrap = DDP; W2 = Wrap; W3 = torch.nn.parallel.DistributedDataParallel; def f(w=DDP)
        changed = False
        for n in ast.walk(tree):
            new = set()
            if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None and is_ddp_ref(n.value, names):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                new = {t.id for t in targets if isinstance(t, ast.Name)} - names
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                a = n.args
                pos = a.posonlyargs + a.args
                pairs = list(zip(pos[len(pos) - len(a.defaults) :], a.defaults)) + list(
                    zip(a.kwonlyargs, a.kw_defaults)
                )
                new = {arg.arg for arg, d in pairs if d is not None and is_ddp_ref(d, names)} - names
            if new:
                names |= new
                changed = True
    return names


def free_port():
    """A TCP port the OS just handed out (two guard runs at once, e.g. a full-suite run beside a manual one, used to
    collide on a fixed port)."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    worker = _FsPath(os.environ.get("TMPDIR", "/tmp")) / f"_check_ddp_worker_{os.getpid()}.py"
    worker.write_text(WORKER)  # per process: two runs at once must not truncate each other's worker file
    try:
        for _attempt in range(3):  # the port is free when picked, not reserved: another process may bind it first
            cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node=2", "--master-addr=127.0.0.1",
                   f"--master-port={free_port()}", str(worker)]  # fmt: skip
            proc = subprocess.run(
                cmd,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", FULL_DUPLEX=str(FULL_DUPLEX)),
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            if "EADDRINUSE" not in proc.stdout + proc.stderr:
                break
    finally:
        worker.unlink(missing_ok=True)  # this run's own temp file
    out = proc.stdout + proc.stderr
    if not worker_ok(proc.returncode, out):
        print(out[-3000:], file=sys.stderr)
        print(f"FAILED: torch.distributed.run exit {proc.returncode}", file=sys.stderr)
        raise SystemExit(1)
    print("[ok] ddp synchronises   ddp(x) leaves ranks identical; inner.forward(x) does NOT")
    print("[ok] base Moshi / PersonaPlex LMs + LoRA + ckpt under DDP synchronise; core.forward_train does NOT")
    print(
        "[ok] PersonaPlex full FT under FSDP2 (fp32 masters, _ForwardTrain root) = the rank mean; the bypass does NOT"
    )
    trap = next((ln for ln in out.splitlines() if ln.startswith("MOSHI_STATIC_GRAPH_TRUE")), "")
    if trap and float(trap.split()[1]) > 1e-6:
        print(
            "[!!] static_graph=True + LMOutput does NOT synchronise on this torch (ranks differ by "
            f"{float(trap.split()[1]):.3g}) -- keep ddp_static_graph False for multi-GPU arms"
        )
    print("[ok] ckpt w/o static_graph  LoRA + activation checkpointing under plain DDP synchronises")
    for line in out.splitlines():
        if line.startswith(("WRAPPED", "BYPASSED", "MOSHI_", "PPX_", "CKPT_")):
            print("       " + line)

    # ---- source half: our launchers must go through the wrapper -------------------------------
    launchers = sorted(p for n, p in family_sources(RECIPE.parent).items() if n.endswith("launcher.py"))
    assert len(launchers) >= 5, f"expected >= 5 launchers under {FULL_DUPLEX}, got {launchers}"

    def ddp_kwarg_offenders(name, tree):
        """DDP(...) calls whose ``static_graph`` is not a literal False, as a keyword OR inside a ``**{...}`` dict
        literal; and any ``**`` kwargs it cannot resolve statically (refused, fail loud). ``**kw`` that is the
        enclosing wrapper function's own ``**kw`` is fine: that wrapper is itself a DDP name, so its callers are
        scanned."""
        out = []
        ddp_called = ddp_names(tree)
        parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}

        def enclosing_fn(node):
            while node in parents:
                node = parents[node]
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return node
            return None

        def bad_value(v):
            return not (isinstance(v, ast.Constant) and v.value is False)

        for c in ast.walk(tree):
            # a DDP call, or partial(<DDP>, ...): its keywords are the later call's
            if not (isinstance(c, ast.Call) and (is_ddp_ref(c.func, ddp_called) or is_ddp_ref(c, ddp_called))):
                continue
            where = f"{name}:{c.lineno}: {ast.unparse(c.func)}"
            for k in c.keywords:
                if k.arg == "static_graph":
                    if bad_value(k.value):  # anything but a literal False: a config-driven value defaulted to True
                        out.append(f"{where}(static_graph={ast.unparse(k.value)})")
                elif k.arg is None:  # **something
                    fn = enclosing_fn(c)
                    v = k.value
                    if isinstance(v, ast.Name) and fn is not None:
                        refs = [n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == v.id]
                        splats = {
                            id(kk.value)
                            for cc in ast.walk(fn)
                            if isinstance(cc, ast.Call)
                            for kk in cc.keywords
                            if kk.arg is None
                        }
                        assigns = [
                            a
                            for a in ast.walk(fn)
                            if isinstance(a, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id == v.id for t in a.targets)
                        ]
                        is_param = fn.args.kwarg is not None and fn.args.kwarg.arg == v.id
                        # the name may only ever be splatted (and, for a local dict, assigned once): any other use
                        # (kw.update / kw[...] = / rebinding / setdefault) could change static_graph unseen
                        stores = {id(t) for a in assigns for t in a.targets}
                        if any(id(n) not in splats and id(n) not in stores for n in refs) or len(assigns) != (
                            0 if is_param else 1
                        ):
                            out.append(
                                f"{where}(**{v.id}): modified or rebound before the call, cannot be resolved statically"
                            )
                            continue
                        if is_param:
                            if fn.name in ddp_called:
                                continue  # forwarded by a wrapper whose own callers are scanned
                            out.append(f"{where}(**{v.id}): forwarded from {fn.name}(), not a known DDP wrapper")
                            continue
                        if len(assigns) == 1:
                            v = assigns[0].value
                    if isinstance(v, ast.Dict) and all(isinstance(key, ast.Constant) for key in v.keys):
                        out.extend(
                            f"{where}(**{{{ast.unparse(key)}: {ast.unparse(val)}}})"
                            for key, val in zip(v.keys, v.values)
                            if key.value == "static_graph" and bad_value(val)
                        )
                    else:
                        out.append(f"{where}(**{ast.unparse(k.value)}): kwargs cannot be resolved statically")
        return out

    def offenders_in(name, src):
        found = []
        for n, line in enumerate(src.splitlines(), 1):
            code = line.split("#", 1)[0]
            if re.search(r"\.forward\s*\(", code):
                found.append(f"{name}:{n}: {line.strip()}")
        tree = ast.parse(src)
        found.extend(ddp_kwarg_offenders(name, tree))
        # Any .forward*() METHOD call inside loss_step (forward_train included): the bug-3 shape.
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef) and fn.name == "loss_step":
                found.extend(
                    f"{name}:{c.lineno}: loss_step calls .{c.func.attr}()"
                    for c in ast.walk(fn)
                    if isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Attribute)
                    and c.func.attr.startswith("forward")
                )
        return found

    offenders = [o for p in launchers for o in offenders_in(str(p.relative_to(FULL_DUPLEX)), p.read_text())]
    if offenders:
        print("FAILED: a launcher calls a module's forward method directly instead of its __call__:", file=sys.stderr)
        for o in offenders:
            print("  -", o, file=sys.stderr)
        print(
            "  Under DDP that skips gradient synchronisation; under FSDP2 it skips the pre-forward all-gather.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    print(f"[ok] no direct .forward   {len(launchers)} launcher(s) (moshi_family/**) invoke modules via __call__")
    ppx = FULL_DUPLEX / "internal_models/personaplex/finetune_launcher.py"
    src = ppx.read_text()
    anchor = "            out = model(codes, **fw)\n"
    assert anchor in src, "mutation anchor moved: update the source can-fail check"
    mutated = offenders_in("personaplex", src.replace(anchor, "            out = core.forward_train(codes, **fw)\n", 1))
    assert mutated, "the source half does not flag loss_step calling core.forward_train -- it cannot catch bug 3"
    print(f"[ok] source can fail      core.forward_train in loss_step is flagged ({mutated[0].split(': ', 1)[1]})")
    moshi_src = (FULL_DUPLEX / "internal_models/moshi/finetune_launcher.py").read_text()
    anchor = "static_graph=False)"
    assert moshi_src.count(anchor) == 1, "mutation anchor moved: update the static_graph can-fail check"
    mutated = offenders_in("moshi", moshi_src.replace(anchor, "static_graph=ddp_static_graph)", 1))
    assert mutated, "the source half does not flag a non-literal static_graph"
    print(
        "[ok] source can fail      a static_graph other than a literal False is flagged "
        f"({mutated[0].split(': ', 1)[1]})"
    )

    core_src = Path(moved_source(RECIPE.parent, "training/finetune_core.py")).read_text()
    assert "ddp_wrap" in core_src
    core_bad = ddp_kwarg_offenders("finetune_core", ast.parse(core_src))
    assert not core_bad, core_bad
    print(
        "[ok] ddp_wrap helper      finetune_core's DDP **kw is forwarded by a known wrapper; "
        "every ddp_wrap call is scanned"
    )

    def flagged(code):
        return ddp_kwarg_offenders("x", ast.parse(code))

    d = "torch.nn.parallel.DistributedDataParallel"
    assert not flagged(
        f"{d}(m, static_graph=False)\n{d}(m, **{{'static_graph': False}})\nddp_wrap(m, d, broadcast_buffers=False)"
    )
    assert flagged(f"{d}(m, static_graph=True)"), "literal static_graph=True not flagged"
    assert flagged(f"{d}(m, **{{'static_graph': True}})"), "static_graph=True inside **{...} not flagged"
    assert flagged(f"def f():\n    kw = {{'static_graph': True}}\n    {d}(m, **kw)"), (
        "**kw resolving to a True dict not flagged"
    )
    for mut in (
        "kw.update(static_graph=True)",
        "kw['static_graph'] = True",
        "kw = {'static_graph': True}",
        "kw.setdefault('static_graph', True)",
    ):
        assert flagged(f"def f():\n    kw = {{'static_graph': False}}\n    {mut}\n    {d}(m, **kw)"), (
            f"{mut} before **kw accepted"
        )
        assert flagged(f"def ddp_wrap(m, d, **kw):\n    {mut}\n    return {d}(m, **kw)"), (
            f"wrapper that does {mut} accepted"
        )
    assert flagged(f"{d}(m, **opts)"), "an unresolvable **opts was accepted"
    assert flagged(f"{d}(m, **{{'static_graph': x}})"), "a non-literal static_graph in **{{}} was accepted"
    assert flagged(f"{d}(m, **{{**a}})"), "a nested ** in the dict literal was accepted"
    assert flagged("ddp_wrap(m, d, **{'static_graph': True})"), "ddp_wrap(static_graph=True via **) not flagged"
    assert flagged(f"def g(m, **kw):\n    return {d}(m, **kw)"), "**kw forwarded from a non-wrapper was accepted"
    assert not flagged(f"def ddp_wrap(m, d, **kw):\n    return {d}(m, **kw)")
    mutated = offenders_in("moshi", moshi_src.replace("static_graph=False)", "**{'static_graph': True})", 1))
    assert any("static_graph" in o for o in mutated), "launcher mutation via **{...} not flagged"
    print("[ok] source can fail      static_graph=True via **{...} / unresolvable **kwargs to DDP is flagged")
    assert flagged("from torch.nn.parallel import DistributedDataParallel as Wrap\nWrap(m, static_graph=True)"), (
        "DDP imported under an alias, static_graph=True not flagged"
    )
    assert flagged(f"Wrap = {d}\nWrap(m, static_graph=True)"), (
        "DDP rebound to another name, static_graph=True not flagged"
    )
    assert flagged(f"Wrap: type = {d}\nWrap(m, static_graph=True)"), (
        "DDP rebound by an annotated assignment not flagged"
    )
    assert not flagged("from torch.nn.parallel import DistributedDataParallel as Wrap\nWrap(m, static_graph=False)")
    print("[ok] source can fail      DDP under an import alias / rebound name with static_graph=True is flagged")
    assert worker_ok(0, "WORKER OK") and not worker_ok(1, "x\nWORKER OK\n") and not worker_ok(0, "WORKER FAILED: x")
    print("[ok] worker verdict       a nonzero torchrun exit fails the check even after rank 0 printed WORKER OK")
    nan = float("nan")
    assert exceeds(nan, 1e-9) and below(nan, 1e-6) and not exceeds(0.0, 1e-9) and not below(1.0, 1e-6)
    assert exceeds(1e-3, 1e-9) and below(0.0, 1e-6), "the tolerance tests lost their plain meaning"
    assert worst_of([0.0, nan, 0.0]) != worst_of([0.0, nan, 0.0]) and worst_of([0.0, 2.0, 1.0]) == 2.0, (
        "a NaN spread among finite ones must survive the reduction"
    )
    print("[ok] worker tolerances    a NaN spread fails both the 'synchronised' and the 'can detect' tests")
    # Aliases are collected module-wide (any scope). That can only ADD names: every call by such a name is scanned
    # (false positives at worst), and the wrapper exemption skips only a plain **kw forward whose callers are all
    # scanned by that same name -- so a function-local alias cannot let a static_graph=True through:
    assert flagged(
        f"def build(m):\n    W = {d}\n    return W(m, static_graph=False)\n"
        f"def W(m, **kw):\n    return {d}(m, **kw)\n"
        "def other(m):\n    return W(m, static_graph=True)"
    ), "a function-local alias exempted a wrapper whose caller passes static_graph=True"
    print("[ok] alias scope          a function-local alias does not exempt a wrapper's static_graph=True caller")
    # A wrapper passed as an argument default, and partial(DDP, static_graph=True): one offender each (the scan before
    # found none), and their static_graph=False forms none.
    by_default = f"def launch(m, wrap={d}):\n    return wrap(m, static_graph=True)"
    by_partial = f"import functools\nWrap = functools.partial({d}, static_graph=True)\nWrap(m)"
    assert len(flagged(by_default)) == 1 and len(flagged(by_partial)) == 1, (flagged(by_default), flagged(by_partial))
    assert not flagged(by_default.replace("=True", "=False")) and not flagged(by_partial.replace("=True", "=False"))
    print("[ok] source can fail      a DDP argument default / partial(DDP, static_graph=True) is flagged")

    print("\nmulti-GPU runs synchronise gradients -- an N-GPU arm is one model, not N replicas")


main()

"""
"Fastest training step" benchmark for the INT8 v17 w8 CTC conformer, model changes allowed (2026-10-15).
Variants (memristor_v17_fastest_v1 fast_opts; cumulative ladder E..L5, singles, diagnostics), see VARIANTS below.
Design:
  - synthetic audio, real (duration, BPE label count) pairs of the train corpus, laplace-like batches, 360 s padded budget,
    speed perturbation 0.9/1.0/1.1; same batches for all variants
  - warm-up on W batches (compile), then interleaved rounds (order reversed every other round) on FRESH batches
    (shapes unseen in the warm-up, as in real training); medians over rounds; L0b = control (drift / wrapper)
  - E..L1 sync each step like MiniReturnn (loss .cpu()); L2+ are sync-free (no host sync in harness or model glue)
  - cudnn.benchmark off except L2B (its shapes are made unique with +1 feature frame, the cudnn cache is global)
  - robust: per-variant try/except, results appended to <out> after every phase, tiny functional check first
  python3 bench_fastest_v1.py --bundle <dir> --out <file> --dim 512 [--variants ...] [--optional]
Notes + commands: observations/chains/speed_fastest_state.md
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import re
import sys
import time
import traceback
import types
import warnings

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", required=True, help="dir with recipe/, i6_models/, mcd.pkl, dur_lab.npy, rel_pos_att_triton.py")
ap.add_argument("--out", required=True)
ap.add_argument("--dim", type=int, default=512)
ap.add_argument("--variants", default=None, help="comma list (default: per-dim default set)")
ap.add_argument("--optional", default="", help="comma list of optional variants (W, CG) run at the end")
ap.add_argument("--budget", type=float, default=360.0)
ap.add_argument("--warm", type=int, default=12)
ap.add_argument("--rounds", type=int, default=6)
ap.add_argument("--per", type=int, default=10)
ap.add_argument("--layers", type=int, default=12)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--profile", default="L0,auto", help="variants to profile (auto = fastest valid)")
ap.add_argument("--time-limit-min", type=float, default=1e9, help="skip optional/profile phases after this")
ap.add_argument("--skip-check", action="store_true")
ap.add_argument("--check-only", action="store_true", help="only the Triton core check + tiny check, prints CHECK_OK <name>")
ap.add_argument("--cpu-dry", action="store_true", help="CPU dry run of the harness only (no compile, CUDA calls stubbed)")
ap.add_argument("--cpu-compile", action="store_true", help="with --cpu-dry: keep torch.compile on (CPU Inductor)")
args = ap.parse_args()
T_START = time.time()

B = os.path.abspath(args.bundle)
sys.path[:0] = [B + "/recipe", B]
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(os.path.dirname(os.path.abspath(args.out)), "inductor_cache"))

# v17 imports MiniReturnn's get_run_ctx (only .epoch is read: SpecAugment gate) -> stub, no returnn needed
_ctx = types.SimpleNamespace(epoch=20)
for name in ["returnn", "returnn.torch", "returnn.torch.context"]:
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["returnn.torch.context"].get_run_ctx = lambda: _ctx

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch._dynamo  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch._dynamo.config.cache_size_limit = 512
torch._dynamo.config.accumulated_cache_size_limit = 8192
try:
    torch._logging.set_logs(recompiles=True)
except Exception:
    pass

out_f = open(args.out, "a")


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    print(msg, file=out_f, flush=True)


import importlib  # noqa: E402

PKG = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc"
v17 = importlib.import_module(PKG + ".qat_0711.claude.memristor_v17_dynmic_prec")
v1 = importlib.import_module(PKG + ".compiled_1007.memristor_v17_t212_compiled_v1")
tq = importlib.import_module(PKG + ".graph_1006.traceable_quant_v1")
fast = importlib.import_module(PKG + ".compiled_1007.memristor_v17_fastest_v1")
fast.TRITON_FILE = B + "/rel_pos_att_triton.py"
v17.get_run_ctx = lambda: _ctx
fast._v17.get_run_ctx = lambda: _ctx

DEV = torch.device("cpu" if args.cpu_dry else "cuda")
if args.cpu_dry:  # harness test on a CPU node: stub the CUDA-only calls, no compile
    torch._dynamo.config.disable = not args.cpu_compile
    for _n in ["synchronize", "empty_cache", "reset_peak_memory_stats", "set_sync_debug_mode"]:
        setattr(torch.cuda, _n, lambda *a, **k: None)
    torch.cuda.memory_allocated = torch.cuda.max_memory_allocated = lambda *a, **k: 0
    torch.cuda.get_device_name = lambda *a, **k: "cpu-dry"
    torch.Tensor.pin_memory = lambda self, *a, **k: self
PROF_CUDA = [] if args.cpu_dry else [torch.profiler.ProfilerActivity.CUDA]
GiB = 2**30
log(f"===== bench_fastest_v1 start {time.strftime('%F %T')}, dim {args.dim}, torch {torch.__version__}, "
    f"GPU {torch.cuda.get_device_name(0)}, args {vars(args)}")

MCD = pickle.load(open(B + "/mcd.pkl", "rb"))
MCD.update(weight_bit_prec=8, num_layers=args.layers)  # batch-study INT8: scalar w8
if args.dim != 512:
    MCD.update(conformer_size=args.dim, ff_dim=4 * args.dim)
    MCD["frontend_config"] = dict(MCD["frontend_config"], out_features=args.dim)
BLANK = MCD["label_target_size"]

# ---------------------------------------------------------------- variants

S = dict(compile="sub")
VARIANTS = {
    "E": dict(kind="v17", note="v17 eager"),
    "L0": dict(kind="v1", note="compiled_v1 (reference)"),
    "L0b": dict(kind="fast", fo=dict(att="eager_relpos"), note="= L0 via FastModel (control)"),
    "L1": dict(kind="fast", fo=dict(att="sdpa_relpos"), note="+ SDPA rel-pos core (v2)"),
    "L1T": dict(kind="fast", fo=dict(att="triton_relpos"), note="+ RETURNN Triton rel-pos core"),
    "L2o": dict(kind="fast", fo=dict(att="sdpa_relpos"), copt=True, sync=True, note="L1 + compiled opt+clip only"),
    "L2": dict(kind="fast", fo=dict(att="sdpa_relpos", nosync=True), copt=True, note="L1 + compiled opt+clip, sync-free"),
    "L2B": dict(kind="fast", fo=dict(att="sdpa_relpos", nosync=True), copt=True, cudnn=True, pad=160,
                note="L2 + cudnn.benchmark (unique shapes)"),
    "L5vB": dict(kind="fast", fo=dict(att="rope_varlen", att_dropout=0.0, nosync=True, subsample6=True), copt=True,
                 cudnn=True, pad=160, note="L5v + cudnn.benchmark (unique shapes)"),
    "L2T": dict(kind="fast", fo=dict(att="triton_relpos", nosync=True), copt=True, note="L2 with Triton core"),
    "L2T6": dict(kind="fast", fo=dict(att="triton_relpos", nosync=True, subsample6=True), copt=True, note="L2T + 6x"),
    "L3": dict(kind="fast", fo=dict(att="rope_sdpa", nosync=True), copt=True, note="L2 + RoPE (att dropout kept)"),
    "L4s": dict(kind="fast", fo=dict(att="rope_sdpa", att_dropout=0.0, nosync=True), copt=True, note="L3 + att drop 0, SDPA"),
    "L4v": dict(kind="fast", fo=dict(att="rope_varlen", att_dropout=0.0, nosync=True), copt=True, note="L3 + att drop 0, flash varlen"),
    "L4f": dict(kind="fast", fo=dict(att="rope_flex", att_dropout=0.0, nosync=True), copt=True, note="L3 + att drop 0, flex"),
    "L5s": dict(kind="fast", fo=dict(att="rope_sdpa", att_dropout=0.0, nosync=True, subsample6=True), copt=True, note="L4s + 6x"),
    "L5v": dict(kind="fast", fo=dict(att="rope_varlen", att_dropout=0.0, nosync=True, subsample6=True), copt=True, note="L4v + 6x"),
    "L5f": dict(kind="fast", fo=dict(att="rope_flex", att_dropout=0.0, nosync=True, subsample6=True), copt=True, note="L4f + 6x"),
    "S6": dict(kind="fast", fo=dict(att="sdpa_relpos", subsample6=True), note="L1 + 6x only"),
    "SR": dict(kind="fast", fo=dict(att="rope_sdpa"), note="L1 + RoPE only (att dropout kept)"),
    "Dq0": dict(kind="fast", fo=dict(att="eager_relpos", noquant=True), diag=True, note="DIAG L0b without quantizers"),
    "Dq5": dict(kind="fast", fo=dict(att="rope_varlen", att_dropout=0.0, nosync=True, subsample6=True, noquant=True),
                copt=True, diag=True, note="DIAG L5v without quantizers"),
    "F4": dict(kind="fast", fo=dict(att="rope_varlen", att_dropout=0.0, nosync=True, frontend="rf", rf_strides=(1, 2, 2)),
               copt=True, note="L4v + RF ConvSubsample frontend 4x"),
    "F6": dict(kind="fast", fo=dict(att="rope_varlen", att_dropout=0.0, nosync=True, frontend="rf", rf_strides=(1, 3, 2)),
               copt=True, note="L4v + RF ConvSubsample frontend 6x"),
    "FC6": dict(kind="fast", fo=dict(att="rope_varlen", att_dropout=0.0, nosync=True, subsample6=True, frontend="vgg_cl"),
                copt=True, note="L5v + VGG channels_last"),
    "W": dict(kind="fast", fo=dict(att="rope_varlen", att_dropout=0.0, nosync=True, subsample6=True, compile="whole",
                                   compile_mode="max-autotune-no-cudagraphs"), copt=True, note="L5v, whole encoder compiled, max-autotune"),
    "CG": dict(kind="fast", fo=dict(att="rope_varlen", att_dropout=0.0, nosync=True, subsample6=True, compile="whole_cg"),
               copt=True, note="L5v, whole encoder compiled reduce-overhead (CUDA graphs)"),
    "W6": dict(kind="fast", fo=dict(att="rope_varlen", att_dropout=0.0, nosync=True, frontend="rf", rf_strides=(1, 3, 2),
                                    compile="whole", compile_mode="max-autotune-no-cudagraphs"), copt=True,
               note="F6, whole encoder compiled, max-autotune"),
    "CG6": dict(kind="fast", fo=dict(att="rope_varlen", att_dropout=0.0, nosync=True, frontend="rf", rf_strides=(1, 3, 2),
                                     compile="whole_cg"), copt=True, note="F6, whole encoder compiled reduce-overhead (CUDA graphs)"),
}
DEFAULT_SET = {
    512: "E,L0,L0b,L1,L1T,L2o,L2,L2B,L2T,L2T6,L3,L4s,L4v,L4f,L5s,L5v,L5f,S6,SR,Dq0,Dq5",
    1024: "E,L0,L1,L1T,L2,L2T,L4s,L4v,L4f,L5v,L5f",
}
names_req = (args.variants or DEFAULT_SET.get(args.dim, DEFAULT_SET[1024])).split(",")
optional = [n for n in args.optional.split(",") if n]

# ---------------------------------------------------------------- batches

dl = np.load(B + "/dur_lab.npy")  # [N, 2] = (duration s, BPE label count)
rng = np.random.default_rng(0)
torch.manual_seed(0)


def make_batch(budget=args.budget, pool_size=1000):
    """laplace-like bucket: contiguous run of a sorted random pool, until max_len * n > budget (as profile_graph.py)"""
    pool = dl[rng.choice(len(dl), pool_size, replace=False)]
    pool = pool[np.argsort(pool[:, 0])]
    i = rng.integers(0, pool_size - 120)
    sel = []
    for d, n in pool[i:]:
        if sel and max([s[0] for s in sel] + [d]) * (len(sel) + 1) > budget:
            break
        sel.append((d, n))
    rng.shuffle(sel)
    fac = rng.choice([0.9, 1.0, 1.1], len(sel))
    lens = (np.array([s[0] for s in sel]) * 16000 * fac).astype(np.int64)
    lab_len = torch.tensor([max(1, int(s[1])) for s in sel], dtype=torch.int32)
    audio = torch.randn(len(lens), int(lens.max()), 1) * 0.1
    for b, n in enumerate(lens):
        audio[b, n:] = 0
    labels = torch.randint(0, BLANK, (len(lens), int(lab_len.max())), dtype=torch.int32)
    return audio.pin_memory(), torch.tensor(lens, dtype=torch.int32), labels.pin_memory(), lab_len


warm_batches = [make_batch() for _ in range(args.warm)]
timed_batches = [make_batch() for _ in range(args.rounds * args.per)]
tiny_batch = make_batch(budget=8.0, pool_size=400)


def bstats(bs):
    content = sum(int(b[1].sum()) for b in bs)
    padded = sum(int(b[1].max()) * len(b[1]) for b in bs)
    return (f"{len(bs)} batches, mean seqs {np.mean([len(b[1]) for b in bs]):.1f}, padding {1 - content / padded:.3f}, "
            f"mean content {content / len(bs) / 16000:.0f} s, max seq {max(int(b[1].max()) for b in bs) / 16000:.1f} s, "
            f"labels/s {sum(int(b[3].sum()) for b in bs) / content * 16000:.2f}")


log("warm:", bstats(warm_batches))
log("timed:", bstats(timed_batches))
log("tiny:", bstats([tiny_batch]))

# ---------------------------------------------------------------- runner


class Runner:
    def __init__(self, name, layers=None):
        self.name = name
        spec = VARIANTS[name]
        self.spec = spec
        mcd = copy.deepcopy(MCD)
        if layers:
            mcd["num_layers"] = layers
        torch.manual_seed(0)
        if spec["kind"] == "v17":
            m = v17.Model(model_config_dict=mcd, epoch=20, step=0)
        elif spec["kind"] == "v1":
            m = v1.Model(model_config_dict=mcd, epoch=20, step=0)
        else:
            m = fast.FastModel(model_config_dict=mcd, fast_opts=dict(S, **spec["fo"]), epoch=20, step=0)
        self.model = m.to(DEV).train()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.copt = spec.get("copt", False)
        self.sync = spec.get("sync", not self.copt)
        self.cudnn = spec.get("cudnn", False)
        self.pad = spec.get("pad", 0)
        if self.copt:
            self.opt = torch.optim.RAdam(
                self.params, lr=args.lr if args.cpu_dry else torch.tensor(args.lr, device=DEV), eps=1e-12, weight_decay=1e-2, decoupled_weight_decay=True,
                foreach=True, capturable=not args.cpu_dry,
            )
            params, opt = self.params, self.opt

            @torch.compile(fullgraph=False, dynamic=False)  # shared code object: auto-dynamic param shapes crashed (L3)
            def opt_step():
                torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
                opt.step()

            self.opt_step = opt_step
        else:
            self.opt = torch.optim.RAdam(self.params, lr=args.lr, eps=1e-12, weight_decay=1e-2, decoupled_weight_decay=True)
        self.losses = []  # (phase, per-label loss tensor on device)
        self.n_params = sum(p.numel() for p in self.params)
        self.n_quant = sum("Quantizer" in type(x).__name__ for x in self.model.modules())

    def step(self, b, phase="t", do_opt=True):
        audio, alen, labels, llen = b
        torch.backends.cudnn.benchmark = self.cudnn
        if self.spec.get("fo", {}).get("compile") == "whole_cg":
            torch.compiler.cudagraph_mark_step_begin()
        audio = audio.to(DEV, non_blocking=True)
        labels = labels.to(DEV, non_blocking=True)
        if self.pad:
            audio = F.pad(audio, (0, 0, 0, self.pad))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lps, flen = self.model(raw_audio=audio, raw_audio_len=alen)
            with _range("cat:loss"):
                loss = F.ctc_loss(
                    lps[-1].permute(1, 0, 2), labels, flen, llen, blank=BLANK, reduction="sum", zero_infinity=True
                ) / float(llen.sum())
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if not do_opt:
            return loss
        with _range("cat:optimizer"):
            if self.copt:
                self.opt_step()
            else:
                torch.nn.utils.clip_grad_norm_(self.params, 1.0)
                self.opt.step()
        if self.sync:
            float(loss)  # = MiniReturnn's per-step loss .cpu()
        self.losses.append((phase, loss.detach()))
        return loss


def _range(name):
    import contextlib

    return torch.profiler.record_function(name) if fast.PROFILE["on"] else contextlib.nullcontext()


def att_kernel_probe(r: Runner):
    """attention kernel names launched in one step (profiler)"""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU] + PROF_CUDA) as prof:
        r.step(warm_batches[0], phase="probe")
        torch.cuda.synchronize()
    names = set()
    for e in prof.key_averages():
        if not args.cpu_dry and e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        if re.search(r"LogSoftMax|log_softmax", e.key):
            continue
        if re.search(r"flash|fmha|attention|attn|_rel_pos|flex|sdpa|cudnn.*mha|softmax|triton_tem", e.key, re.I):
            names.add(e.key[:90])
    return sorted(names)


def sync_count(r: Runner):
    """host syncs flagged by CUDA sync debug mode in one (warm) step"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            r.step(warm_batches[1], phase="probe")
        finally:
            torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    msgs = [str(x.message) for x in w if "synchroniz" in str(x.message)]
    return len(msgs)


RESULTS = {"args": vars(args), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "variants": {}}


def dump():
    json.dump(RESULTS, open(args.out + ".json", "w"), indent=1, default=str)


# ---------------------------------------------------------------- 0) Triton core numerics + tiny functional check


def triton_core_check():
    """Triton fused-bd core vs _rel_pos_attention_eager: bf16 errors vs fp32 eager reference, floor = eager bf16"""
    torch.manual_seed(0)
    mcd = copy.deepcopy(MCD)
    mcd["num_layers"] = 1
    m = fast.FastModel(model_config_dict=mcd, fast_opts=dict(att="triton_relpos", compile="none"), epoch=20, step=0)
    mh = m.conformer.module_list[0].module_list[1].mhsa.to(DEV).eval()
    Bn, T, H, D = 3, 150, mh.num_heads, mh.embed_dim_per_head
    lens = torch.tensor([150, 97, 40], device=DEV)
    smask = torch.arange(T, device=DEV)[None] < lens[:, None]
    addmask = torch.zeros(Bn, T, device=DEV).masked_fill(~smask, float("-inf")).reshape(Bn, 1, 1, T)
    q0, k0 = torch.randn(Bn, T, H, D, device=DEV), torch.randn(Bn, T, H, D, device=DEV)
    v0, pe0 = torch.randn(Bn, T, H * D, device=DEV), torch.randn(1, 2 * T - 1, H, D, device=DEV)
    eager = getattr(tq._rel_pos_attention_eager, "__wrapped__", tq._rel_pos_attention_eager)
    w = torch.sin(torch.arange(Bn * T * H * D, device=DEV, dtype=torch.float32)).reshape(Bn, T, H * D)

    def run(kind, amp):
        leaves = [t.clone().requires_grad_(True) for t in (q0, k0, v0, pe0)]
        mh.pos_bias_u.grad = mh.pos_bias_v.grad = None
        q, k, v, pe = leaves
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            vv = v.to(torch.bfloat16) if amp else v  # qkv_proj output dtype under autocast
            if kind == "eager":
                o = eager(mh, q, k, vv, pe, addmask, Bn, T)
            else:
                o = fast._rel_pos_attention_triton(mh, q, k, vv, pe, smask.sum(1, dtype=torch.int32), Bn, T)
        o = o.float() * smask[:, :, None]
        (o * w).sum().backward()
        return [o.detach()] + [t.grad.float() for t in leaves] + [mh.pos_bias_u.grad.float(), mh.pos_bias_v.grad.float()]

    ref = run("eager", False)
    res = {}
    for kind, amp in [("eager", True), ("triton", True)]:
        out = run(kind, amp)
        res[kind] = [((a - b).norm() / (b.norm() + 1e-30)).item() for a, b in zip(out, ref)]
    names = ["out", "dq", "dk", "dv", "dpe", "dbias_u", "dbias_v"]
    ok = all(t <= max(3 * e, 1e-3) for t, e in zip(res["triton"], res["eager"]))
    log("triton core check (bf16 rel. err vs fp32 eager; floor = eager bf16): " + ", ".join(
        f"{n} {t:.2e}/{e:.2e}" for n, t, e in zip(names, res["triton"], res["eager"])) + f" -> {'PASS' if ok else 'FAIL'}")
    RESULTS["triton_core_check"] = {"pass": ok, "triton": res["triton"], "eager_bf16": res["eager"], "names": names}
    return ok


all_names = names_req + optional
if not args.skip_check:
    try:
        triton_core_check()
    except Exception:
        log(f"!! triton core check failed:\n{traceback.format_exc()}")
    log("--- tiny functional check (2 layers, tiny batch, 1 fwd+bwd each, no optimizer step; log only)")
    for n in all_names:
        try:
            t0 = time.perf_counter()
            r = Runner(n, layers=2)
            loss = r.step(tiny_batch, phase="tiny", do_opt=False)
            torch.cuda.synchronize()
            gok = all(torch.isfinite(p.grad).all().item() for p in r.params if p.grad is not None)
            log(f"   tiny {n}: loss {float(loss):.3f} finite {math.isfinite(float(loss))}, grads finite {gok}, "
                f"{time.perf_counter() - t0:.0f} s")
            if math.isfinite(float(loss)) and gok:
                log(f"CHECK_OK {n}")
            del r
        except Exception:
            log(f"!! tiny {n} FAILED:\n{traceback.format_exc(limit=8)}")
        torch.cuda.empty_cache()
    RESULTS["tiny_check_done"] = True
    dump()
    if args.check_only:
        log("check-only: done")
        sys.exit(0)

# ---------------------------------------------------------------- 1) build + warm up


runners = {}


def build_and_warm(n):
    try:
        t0 = time.perf_counter()
        r = Runner(n)
        tb = time.perf_counter() - t0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for b in warm_batches:
            r.step(b, phase="w")
        torch.cuda.synchronize()
        tw = time.perf_counter() - t0
        info = {
            "note": r.spec["note"], "params_M": r.n_params / 1e6, "quantizers": r.n_quant, "build_s": tb, "warm_s": tw,
            "peak_gib": torch.cuda.max_memory_allocated() / GiB,
            "step_transient_gib": (torch.cuda.max_memory_allocated() - before) / GiB,
        }
        try:
            info["syncs_per_step"] = sync_count(r)
        except Exception as e:
            info["syncs_per_step"] = f"err {e}"
        try:
            info["att_kernels"] = att_kernel_probe(r)
        except Exception as e:
            info["att_kernels"] = f"err {e}"
        runners[n] = r
        RESULTS["variants"][n] = info
        log(f"warm {n} ({r.spec['note']}): build {tb:.0f} s, warm {tw:.0f} s ({len(warm_batches)} steps), params "
            f"{r.n_params / 1e6:.1f} M, quantizers {r.n_quant}, peak {info['peak_gib']:.1f} GiB (+{info['step_transient_gib']:.1f}),"
            f" syncs/step {info['syncs_per_step']}, att kernels {info['att_kernels']}")
    except Exception:
        log(f"!! variant {n} FAILED in build/warm-up:\n{traceback.format_exc()}")
        RESULTS["variants"][n] = {"failed": traceback.format_exc()[-3000:]}
        runners.pop(n, None)
    torch.cuda.empty_cache()
    dump()


for n in names_req:
    build_and_warm(n)
log(f"dynamo after warm-up: {dict(torch._dynamo.utils.counters['stats'])}")

# ---------------------------------------------------------------- 2) interleaved rounds on fresh batches

ms = {n: [] for n in runners}


def run_rounds(names, rounds, per, batches, tag):
    res = {n: [] for n in names}
    for rd in range(rounds):
        order = names if rd % 2 == 0 else list(reversed(names))
        sub = batches[(rd * per) % len(batches):][:per]
        for n in order:
            if n not in runners:
                continue
            r = runners[n]
            try:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for b in sub:
                    r.step(b, phase=tag)
                torch.cuda.synchronize()
                res[n].append((time.perf_counter() - t0) / len(sub) * 1000)
            except Exception:
                log(f"!! {n} failed in round {rd} ({tag}), dropped:\n{traceback.format_exc(limit=4)}")
                RESULTS["variants"].setdefault(n, {})["round_failure"] = traceback.format_exc()[-2000:]
                runners.pop(n, None)
                torch.cuda.empty_cache()
        log(f"round {rd} [{tag}]: " + ", ".join(f"{n} {res[n][-1]:.0f}" for n in names if res[n] and n in runners))
    return res


med = lambda x: sorted(x)[len(x) // 2]  # noqa: E731


def loss_summary(r: Runner):
    vals = [float(l) for ph, l in r.losses if ph in ("w", "t")]
    if not vals:
        return {}
    k = min(5, len(vals) // 2)
    return {"finite": all(math.isfinite(v) for v in vals), "first5": float(np.mean(vals[:k])), "last5": float(np.mean(vals[-k:])),
            "decreasing": float(np.mean(vals[-k:])) < float(np.mean(vals[:k]))}


def report(res, tag):
    ref_e = med(res["E"]) if res.get("E") else None
    ref_0 = med(res["L0"]) if res.get("L0") else None
    log(f"\n| dim {args.dim} [{tag}] ({torch.cuda.get_device_name(0)}) | ms/step median [min-max] | vs E | vs L0 | "
        f"syncs/step | loss first5 -> last5 | att kernels | note |")
    log("|---|---|---|---|---|---|---|---|")
    for n, v in res.items():
        if not v:
            continue
        info = RESULTS["variants"].get(n, {})
        m = med(v)
        ls = loss_summary(runners[n]) if n in runners else {}
        info.update({f"ms_{tag}": v, f"median_ms_{tag}": m, "loss": ls})
        att = info.get("att_kernels")
        att = ";".join(a[:40] for a in att) if isinstance(att, list) else att
        log(f"| {n} | {m:.1f} [{min(v):.1f}-{max(v):.1f}] | {ref_e / m:.2f}x |" if ref_e else f"| {n} | {m:.1f} [{min(v):.1f}-{max(v):.1f}] | - |",
            f" {ref_0 / m:.2f}x |" if ref_0 else " - |",
            f" {info.get('syncs_per_step')} | {ls.get('first5', float('nan')):.2f} -> {ls.get('last5', float('nan')):.2f}"
            f" ({'ok' if ls.get('finite') and ls.get('decreasing') else 'CHECK'}) | {att} | {info.get('note')} |")
    dump()


names = [n for n in names_req if n in runners]
res_main = run_rounds(names, args.rounds, args.per, timed_batches, "t")
report(res_main, "t")
log(f"dynamo after rounds: {dict(torch._dynamo.utils.counters['stats'])}")
for a, b in [("L2", "L2B"), ("L5v", "L5vB")]:  # cudnn.benchmark on already-seen shapes (shapes repeat in training)
    if a in runners and b in runners:
        res_seen = run_rounds([a, b], 2, args.per, warm_batches, "seen")
        report(res_seen, "seen")

# ---------------------------------------------------------------- 3) profiler breakdown

KCLASS = [
    ("attention", r"flash|fmha|attention|_rel_pos|flex|cudnn.*(mha|sdpa)|triton_tem_fused(?!_(add)?b?mm)"),
    ("gemm", r"gemm|sm90|sm80|cutlass|nvjet|xmma|cublas|matmul|_mm_|bmm"),
    ("conv", r"conv|implicit|winograd|depthwise|cudnn|fft"),
    ("optimizer_foreach", r"multi_tensor|foreach"),
    ("ctc", r"ctc"),
    ("memcpy/memset", r"memcpy|memset|Memcpy|Memset"),
    ("elementwise/reduction (incl. quantizers)", r"."),
]


def kclass(name):
    for c, pat in KCLASS:
        if re.search(pat, name, re.I):
            return c
    return "other"


class _Hook:
    def __init__(self, name):
        self.name = name

    def pre(self, mod, inp):
        mod._prof_rf = torch.profiler.record_function(self.name)
        mod._prof_rf.__enter__()

    def post(self, mod, inp, out):
        mod._prof_rf.__exit__(None, None, None)


class ProfV17Block(v17.ConformerBlockQuant):
    def forward(self, x, /, sequence_mask):
        for scale, module in zip(self.scales, self.module_list):
            cat = ("mhsa" if isinstance(module, v17.ConformerMHSAQuant) else
                   "conv" if isinstance(module, v17.ConformerConvolutionQuant) else "ff")
            with torch.profiler.record_function("cat:" + cat):
                x = scale * (module(x, sequence_mask) if cat == "mhsa" else module(x)) + x
        with torch.profiler.record_function("cat:block_ln"):
            return self.final_layer_norm(x)


def profile_breakdown(n, steps=3):
    from torch.profiler import ProfilerActivity, profile

    r = runners[n]
    m = r.model
    hooks, swapped = [], []
    orig_core = tq._rel_pos_attention_eager

    @torch.compiler.disable
    def core_ranged(*a):
        with torch.profiler.record_function("cat:att_core"):
            return orig_core(*a)

    tq._rel_pos_attention_eager = core_ranged
    fast.PROFILE["on"] = True
    try:
        if r.spec["kind"] in ("v17", "v1"):
            for mod, nm in [(m.feature_extraction, "cat:features_specaug"), (m.conformer.frontend, "cat:frontend")]:
                h = _Hook(nm)
                hooks += [mod.register_forward_pre_hook(h.pre), mod.register_forward_hook(h.post)]
            for blk in m.conformer.module_list:
                swapped.append((blk, blk.__class__))
                blk.__class__ = ProfV17Block
        wb = lambda i: warm_batches[i % len(warm_batches)]  # noqa: E731
        for b in [wb(2), wb(3)]:  # recompiles for the patched core happen here
            r.step(b, phase="probe")
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU] + PROF_CUDA) as prof:
            t0 = time.perf_counter()
            for b in [wb(4 + i) for i in range(steps)]:
                r.step(b, phase="probe")
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t0) / steps * 1000
    finally:
        tq._rel_pos_attention_eager = orig_core
        fast.PROFILE["on"] = False
        for h in hooks:
            h.remove()
        for blk, cls in swapped:
            blk.__class__ = cls
    events = prof.events()

    def cat_of(e):
        while e is not None:
            if e.name.startswith("cat:"):
                return e.name[4:]
            e = e.cpu_parent
        return None

    seq_cat = {}
    for e in events:
        if e.sequence_nr >= 0 and not e.name.startswith("autograd::engine"):
            c = cat_of(e)
            if c is not None:
                key = (e.sequence_nr, e.thread)
                if key not in seq_cat or c == "att_core":
                    seq_cat[key] = c

    def bwd_cat(e):
        while e is not None:
            if e.name.startswith("autograd::engine::evaluate_function") and e.sequence_nr >= 0:
                return seq_cat.get((e.sequence_nr, e.fwd_thread))
            e = e.cpu_parent
        return None

    table = {}
    total = 0.0
    for e in events:
        ks = getattr(e, "kernels", []) or []
        if args.cpu_dry and e.self_cpu_time_total > 0 and not e.name.startswith("cat:"):  # test the attribution on CPU
            ks = [types.SimpleNamespace(name=e.name, duration=e.self_cpu_time_total)]
        for k in ks:
            c = cat_of(e)
            c = c or bwd_cat(e) or "other (masks, log-softmax, unattributed)"
            key = (c, kclass(k.name))
            table[key] = table.get(key, 0.0) + k.duration
            total += k.duration
    if total == 0.0:  # fallback: kernel-name classes only
        for e in prof.key_averages():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                key = ("all", kclass(e.key))
                table[key] = table.get(key, 0.0) + e.self_device_time_total
                total += e.self_device_time_total
    gpu_ms = total / 1000 / steps
    cats = {}
    for (c, kc), v in table.items():
        cats.setdefault(c, {})[kc] = v / total
    log(f"\nprofile {n}: wall {wall:.1f} ms/step, GPU kernel time {gpu_ms:.1f} ms/step ({gpu_ms / wall:.0%} busy)")
    for c, d in sorted(cats.items(), key=lambda x: -sum(x[1].values())):
        log(f"   {c:42s} {sum(d.values()):6.1%}  " + ", ".join(f"{k} {v:.1%}" for k, v in sorted(d.items(), key=lambda x: -x[1]) if v >= 0.003))
    kc_tot = {}
    for (c, kc), v in table.items():
        kc_tot[kc] = kc_tot.get(kc, 0.0) + v / total
    log("   by kernel class: " + ", ".join(f"{k} {v:.1%}" for k, v in sorted(kc_tot.items(), key=lambda x: -x[1])))
    top = sorted(((e.key, e.self_device_time_total) for e in prof.key_averages() if e.self_device_time_total > 0), key=lambda x: -x[1])[:15]
    log("   top kernels/ops: " + "; ".join(f"{k[:60]} {v / 1000 / steps:.1f}ms" for k, v in top))
    RESULTS.setdefault("profiles", {})[n] = {"wall_ms": wall, "gpu_ms": gpu_ms, "cats": cats, "kernel_classes": kc_tot}
    dump()


valid = {n: med(v) for n, v in res_main.items() if v and n in runners and not VARIANTS[n].get("diag")}
fastest = min(valid, key=valid.get) if valid else None
log(f"fastest valid variant: {fastest} ({valid.get(fastest, float('nan')):.1f} ms/step)")
RESULTS["fastest"] = fastest
prof_names = []
for n in args.profile.split(","):
    n = fastest if n == "auto" else n
    if n and n in runners and n not in prof_names:
        prof_names.append(n)
for n in prof_names:
    if (time.time() - T_START) / 60 > args.time_limit_min:
        log(f"time limit: skip profile {n}")
        continue
    try:
        profile_breakdown(n)
    except Exception:
        log(f"!! profile {n} failed:\n{traceback.format_exc(limit=6)}")

# ---------------------------------------------------------------- 4) optional (whole-model compile, CUDA graphs)

for n in optional:
    if (time.time() - T_START) / 60 > args.time_limit_min:
        log(f"time limit: skip optional {n}")
        continue
    build_and_warm(n)
    if n in runners:
        base = VARIANTS[n]["note"].split(",")[0]
        cmp_names = [x for x in [base, n] if x in runners]
        res_opt = run_rounds(cmp_names, 2, args.per, timed_batches[-2 * args.per:], "opt_" + n)
        report(res_opt, "opt_" + n)
        log(f"dynamo after {n}: {dict(torch._dynamo.utils.counters['stats'])}")
        del runners[n]
        torch.cuda.empty_cache()

log(f"memory: allocated {torch.cuda.memory_allocated() / GiB:.1f} GiB, peak {torch.cuda.max_memory_allocated() / GiB:.1f} GiB")
log(f"===== done {time.strftime('%F %T')}, {(time.time() - T_START) / 60:.1f} min")
dump()

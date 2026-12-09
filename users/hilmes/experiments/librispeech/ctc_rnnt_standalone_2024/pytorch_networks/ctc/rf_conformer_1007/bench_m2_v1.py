"""
M2 go/no-go speed benchmark: native model vs its RF port, one model type per process (FP or INT8 v17 scalar w8).

Variants (all resident, warmed up/compiled first, then interleaved rounds with reversed order every other round,
as graph_tests/profile_compile_v2.py; medians over rounds):
  native_eager      native module, eager
  native_control    identical copy of native_eager (order/thermal control)
  native_compiled   traceable quantizers + every conformer submodule compiled (FP: MHSA stays eager), = profile_compile_v2 "E"
  rf_padded         RF port, padded batches, eager
  rf_packed         RF port, packed batches, eager
  rf_graphc         RF port, packed, whole step compiled + CUDA-graph captured (GraphCapturedTrainStep)
INT8 RF = int8_speed_v1 (SPEED-ONLY, not equivalence-tested). Same 40 batches for all (make_batch of profile_graph.py,
numpy seed 0), RAdam (eps 1e-12, decoupled wd 0.01), grad clip 1.0, bf16 autocast, dropout + SpecAugment on (epoch 20).
Both native and RF copy each batch host->device per step (pinned).

  python3 bench_m2_v1.py --model fp|int8 --out <file> [--budget 360] [--variants a,b] [--rounds 6] [--per 10]
Notes + commands: observations/chains/rf_port_m2_bench_state.md
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import time
import traceback
import types

_THIS = os.path.abspath(__file__)
_RECIPE = _THIS.split("/recipe/")[0] + "/recipe"
_ROOT = os.path.dirname(_RECIPE)
RETURNN_MAIN = os.environ.get("RETURNN_MAIN", "/work/asr4/hilmes/dev/returnn_main_5f17c326")
sys.path = [p for p in sys.path if "MiniReturnn" not in p]
sys.path[:0] = [RETURNN_MAIN, _RECIPE, _ROOT + "/i6_models_full", _ROOT]  # _ROOT: HPC bundle has i6_models/ there

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["fp", "int8"], required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--data-dir", default=os.environ.get("BENCH_DATA_DIR", "/work/asr4/hilmes/dev/graph_tests"))
ap.add_argument("--variants", default="native_eager,native_control,native_compiled,rf_padded,rf_packed,rf_graphc")
ap.add_argument("--budget", type=float, default=360.0, help="audio seconds per batch (padded B*T_max)")
ap.add_argument("--n-batches", type=int, default=40)
ap.add_argument("--rounds", type=int, default=6)
ap.add_argument("--per", type=int, default=10, help="steps per variant per round")
ap.add_argument("--gap", type=int, default=0, help="packed gap in samples (0 = dense)")
ap.add_argument("--layers", type=int, default=None, help="override num_layers (smoke tests)")
ap.add_argument("--dim-capacity", type=int, default=530_000, help="graphc raw-audio seq capacity (32.7 s + speed pert.)")
args = ap.parse_args()

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(os.path.dirname(os.path.abspath(args.out)), "inductor_cache"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch._dynamo  # noqa: E402

out_f = open(args.out, "w")


def log(*a):
    print(*a, flush=True)
    print(*a, file=out_f, flush=True)


# ---------------------------------------------------------------- RETURNN (mainline) + native imports

from returnn.config import Config, set_global_config  # noqa: E402
from returnn.util.basic import BehaviorVersion  # noqa: E402
import returnn  # noqa: E402
import returnn.frontend as rf  # noqa: E402
import returnn.torch  # noqa: E402,F401
from returnn.tensor import Dim, TensorDict  # noqa: E402
from returnn.frontend import _packed_backend as packed  # noqa: E402
from returnn.torch.data.extern_data import extern_data_template_from_config_opts, raw_dict_to_extern_data  # noqa: E402
from returnn.torch.frontend.bridge import rf_module_to_pt_module  # noqa: E402
from returnn.torch.util import graph_capture  # noqa: E402

set_global_config(Config({"behavior_version": 29, "rf_dropout_broadcast": False, "rf_att_dropout_broadcast": False}))
BehaviorVersion.set(29)
rf.select_backend_torch()

# native modules import MiniReturnn's get_run_ctx (only .epoch is read: SpecAugment gate)
_native_ctx = types.SimpleNamespace(epoch=20)
_stub = types.ModuleType("returnn.torch.context")
_stub.get_run_ctx = lambda: _native_ctx
sys.modules["returnn.torch.context"] = _stub

import importlib  # noqa: E402

PKG = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc"
tq = importlib.import_module(PKG + ".graph_1006.traceable_quant_v1")
if args.model == "fp":
    native_mod = importlib.import_module(PKG + ".conformer_distill_1007.i6modelsRelPosEncV1_VGG4LayerActFrontendV1_v1")
    rf_mod = importlib.import_module(PKG + ".rf_conformer_1007.fp_v1")
    MCD = pickle.load(open(os.path.join(args.data_dir, "mcd_fp.pkl"), "rb"))
else:
    native_mod = importlib.import_module(PKG + ".qat_0711.claude.memristor_v17_dynmic_prec")
    rf_mod = importlib.import_module(PKG + ".rf_conformer_1007.int8_speed_v1")
    MCD = pickle.load(open(os.path.join(args.data_dir, "mcd.pkl"), "rb"))
    MCD["weight_bit_prec"] = 8  # batch-study INT8 (per-tensor w8), as profile_compile_v2
if args.layers:
    MCD["num_layers"] = args.layers

# GraphCapturedTrainStep resets dynamo + sets inductor fallback_random when compiling: count resets
_dynamo_resets = [0]
_orig_reset = torch._dynamo.reset


def _counting_reset(*a, **kw):
    _dynamo_resets[0] += 1
    return _orig_reset(*a, **kw)


torch._dynamo.reset = _counting_reset
torch._dynamo.config.cache_size_limit = 64
DEV = "cuda"
VARIANTS = args.variants.split(",")
log(f"model {args.model}, torch {torch.__version__}, {torch.cuda.get_device_name(0)}, returnn {returnn.__file__}")
log(f"variants {VARIANTS}, budget {args.budget} s, layers {MCD['num_layers']}, packed gap {args.gap}, rounds {args.rounds}x{args.per}")
if args.model == "int8":
    log("NOTE: INT8 RF = int8_speed_v1 (M1 blocks + M3a quantizers at v17 positions), SPEED-ONLY, NOT equivalence-tested")

# ---------------------------------------------------------------- batches (make_batch verbatim from profile_graph.py)

dur = np.load(os.path.join(args.data_dir, "durations_sec.npy"))
rng = np.random.default_rng(0)
torch.manual_seed(0)
dev = torch.device("cpu")  # batches built on CPU, pinned; each step copies to the GPU


def make_batch():
    pool = np.sort(rng.choice(dur, 1000, replace=False))
    i = rng.integers(0, 1000 - 120)
    seqs = []
    for d in pool[i:]:
        if max(seqs + [d]) * (len(seqs) + 1) > args.budget:  # profile_graph.py: 360
            break
        seqs.append(d)
    rng.shuffle(seqs)
    lens = (np.array(seqs) * 16000 * rng.choice([0.9, 1.0, 1.1], len(seqs))).astype(np.int64)
    audio = torch.randn(len(lens), lens.max(), 1) * 0.1
    for b, n in enumerate(lens):
        audio[b, n:] = 0
    lab_len = torch.tensor(np.maximum(1, lens // 16000 * 3), dtype=torch.int32)
    labels = torch.randint(0, 184, (len(lens), int(lab_len.max())))
    return audio.to(dev), torch.tensor(lens, dtype=torch.int32), labels.to(dev), lab_len


batches = [make_batch() for _ in range(args.n_batches)]
batches = [(a.pin_memory(), l, y.pin_memory(), yl) for a, l, y, yl in batches]
n_seqs = [len(b[1]) for b in batches]
content = [int(b[1].sum()) for b in batches]
padded_total = [int(b[1].max()) * len(b[1]) for b in batches]
log(
    f"batches: {len(batches)}, mean seqs {np.mean(n_seqs):.1f} (max {max(n_seqs)}), padding frac"
    f" {1 - sum(content) / sum(padded_total):.3f}, mean content {np.mean(content) / 16000:.1f} s, max content"
    f" {max(content) / 16000:.1f} s, max seq {max(int(b[1].max()) for b in batches) / 16000:.2f} s,"
    f" max labels {max(int(b[3].max()) for b in batches)}"
)


def make_opt(params):
    return torch.optim.RAdam(params, lr=1e-4, eps=1e-12, weight_decay=1e-2, decoupled_weight_decay=True)


# ---------------------------------------------------------------- native variants


class NativeVariant:
    def __init__(self, model):
        self.model = model
        self.opt = make_opt(model.parameters())

    def step(self, i):
        audio, alen, labels, llen = batches[i]
        audio = audio.to(DEV, non_blocking=True)
        labels = labels.to(DEV, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lps, flen = self.model(raw_audio=audio, raw_audio_len=alen)
            loss = (
                torch.nn.functional.ctc_loss(
                    lps[-1].permute(1, 0, 2), labels, flen, llen, blank=184, reduction="sum", zero_infinity=True
                )
                / llen.sum()
            )
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        return loss.detach()


def native_compiled_copy(src):
    m = copy.deepcopy(src)
    tq.make_traceable(m)
    tq.seed_tiled_quantizers(m)
    n = 0
    for block in m.conformer.module_list:
        for sub in block.module_list:
            if args.model == "fp" and hasattr(sub, "pos_bias_u") and not os.environ.get("COMPILE_FP_MHSA"):
                continue  # i6_models MHSA: Inductor fuses rel_shift+softmax into a slow kernel -> eager
            sub.compile(dynamic=True)
            n += 1
    log(f"   native compiled submodules: {n}")
    return m


# ---------------------------------------------------------------- RF variants

PACKED_OPTS = {"gap": args.gap, "align": 640}  # align = 4 feature frames (total subsampling 4) = 640 samples


def make_template():
    batch_dim = Dim(None, name="batch", kind=Dim.Types.Batch)
    time_dim = Dim(None, name="time", kind=Dim.Types.Spatial)
    audio_dim = Dim(1, name="audio", kind=Dim.Types.Feature)
    lab_time = Dim(None, name="labels_time", kind=Dim.Types.Spatial)
    vocab = Dim(184, name="vocab", kind=Dim.Types.Feature)
    return extern_data_template_from_config_opts(
        {
            "raw_audio": {"dim_tags": [batch_dim, time_dim, audio_dim], "dtype": "float32"},
            "labels": {"dim_tags": [batch_dim, lab_time], "sparse_dim": vocab, "dtype": "int32"},
        }
    )


def to_raw_dict(b, popts):
    audio, lens, labels, lab_len = b
    n = len(lens)
    d = {
        "labels": labels.to(torch.int32).contiguous().pin_memory(),
        "labels:seq_len": lab_len.clone(),
        "raw_audio:seq_len": lens.clone(),
        "seq_tag": np.array([f"seq-{i}" for i in range(n)]),
    }
    if popts is not None:
        d["raw_audio"] = torch.cat([audio[i, : int(lens[i])] for i in range(n)], 0).contiguous().pin_memory()
        d["raw_audio:packed"] = dict(popts)
    else:
        d["raw_audio"] = audio.contiguous()
    return d


class RFVariant:
    def __init__(self, kind):
        self.kind = kind  # padded | packed | graphc
        self.template: TensorDict = make_template()
        rf.set_random_seed(42)
        with rf.set_default_device_ctx(DEV):
            self.model = rf_mod.Model(copy.deepcopy(MCD))
        self.pt = rf_module_to_pt_module(self.model)
        self.rf_params = list(self.model.parameters())
        self.params = [p.raw_tensor for p in self.rf_params]  # incl. aux (observers)
        self.trainable = [p for p in self.params if p.requires_grad]
        self.opt = make_opt(self.trainable)
        popts = None if kind == "padded" else PACKED_OPTS
        self.raws = [to_raw_dict(b, popts) for b in batches]
        self.n_step = 0
        self.gcs = None
        if kind == "graphc":
            self._init_graphc()

    def _init_graphc(self):
        align, gap = PACKED_OPTS["align"], PACKED_OPTS["gap"]
        assert max(int(b[1].max()) for b in batches) <= args.dim_capacity
        batch_bound = max(n_seqs)
        cap_data = -(-args.dim_capacity // align) * align
        cap_labels = max(128, max(int(b[3].max()) for b in batches))
        total_bound = -(-(max(content) + batch_bound * (gap + align - 1)) // align) * align
        self.opts = {
            "batch_size_bound": batch_bound,
            "dim_capacity": {"raw_audio": cap_data, "labels": cap_labels},
            "packed_total_bound": {"raw_audio": total_bound},
            "warmup_steps": 2,
            "capture_optimizer": False,
            "compile": True,
        }
        log(f"   rf_graphc opts: {self.opts}")
        self.slack = {
            "packed_buffer_s": total_bound / 16000,
            "mean_content_s": float(np.mean(content)) / 16000,
            "buffer_over_mean_content": total_bound / float(np.mean(content)),
            "buffer_over_max_content": total_bound / float(max(content)),
            "mean_padded_over_content": float(np.mean(padded_total)) / float(np.mean(content)),
            "batch_bound": batch_bound,
            "mean_seqs": float(np.mean(n_seqs)),
        }
        log(
            f"   bound slack: packed buffer {total_bound / 16000:.1f} s vs mean content {np.mean(content) / 16000:.1f} s"
            f" (x{self.slack['buffer_over_mean_content']:.2f}; vs max content x{self.slack['buffer_over_max_content']:.2f});"
            f" padded batches x{self.slack['mean_padded_over_content']:.2f}; batch bound {batch_bound} vs mean"
            f" {np.mean(n_seqs):.1f} seqs; seq capacity {cap_data / 16000:.2f} s"
        )
        self.gcs = graph_capture.GraphCapturedTrainStep(
            opts=self.opts,
            extern_data_template=self.template,
            device=DEV,
            float_dtype=None,
            params=self.params,
            run_step=lambda extern_data, *, step: self._run_step(extern_data, step=step),
            post_step=self._clip_and_step,
            get_optimizer=lambda: self.opt,
            rf_params=self.rf_params,
            packed_batch_size=None,
        )

    def _run_step(self, extern_data, *, step):
        rf.init_train_step_run_ctx(train_flag=True, step=step, epoch=20)  # epoch 20: SpecAugment on
        with torch.autocast("cuda", dtype=torch.bfloat16), rf.set_default_device_ctx(DEV):
            rf_mod.train_step(model=self.model, extern_data=extern_data)

    def _clip_and_step(self):
        torch.nn.utils.clip_grad_norm_(self.trainable, 1.0)
        self.opt.step()

    def step(self, i):
        raw = self.raws[i]
        s = self.n_step
        self.n_step += 1
        if self.gcs is not None:
            ctx = self.gcs.run_train_step(raw, global_train_step=s)
            if not self.gcs.captures_optimizer:
                self._clip_and_step()
            tot = None
            for loss in ctx.losses.values():
                inv = loss.get_inv_norm_factor()
                inv = inv.raw_tensor if hasattr(inv, "raw_tensor") else inv
                v = loss.get_summed_loss().raw_tensor.detach() / inv
                tot = v if tot is None else tot + v
            return tot
        ed = raw_dict_to_extern_data(raw, extern_data_template=self.template, device=DEV)
        self._run_step(ed, step=s)
        total = rf.get_run_ctx().total_loss()
        self.opt.zero_grad(set_to_none=True)
        total.raw_tensor.backward()
        self._clip_and_step()
        return total.raw_tensor.detach()


# ---------------------------------------------------------------- build, warm up (RF graphc first), rounds

GiB = 2**30
variants = {}
info = {}


def warmup(name):
    v = variants[name]
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    warned_before = set(packed._warned_fallback_ops)
    packed.attention_path_counts.clear()
    t0 = time.perf_counter()
    loss = None
    for i in range(len(batches)):
        loss = v.step(i)
        if name == "rf_graphc" and i < 4:
            torch.cuda.synchronize()
            log(f"   rf_graphc warm-up step {i}: {time.perf_counter() - t0:.1f} s cumulative")
    torch.cuda.synchronize()
    info[name] = {
        "warmup_s": time.perf_counter() - t0,
        "last_loss": float(loss),
        "peak_abs_gib": torch.cuda.max_memory_allocated() / GiB,
        "peak_above_before_gib": (torch.cuda.max_memory_allocated() - before) / GiB,
        "resident_delta_gib": (torch.cuda.memory_allocated() - before) / GiB,
        "graph_pool_gib": graph_capture.graph_pools_reserved() / GiB if name == "rf_graphc" else 0.0,  # not in max_memory_allocated
        "att_paths_warmup": dict(packed.attention_path_counts),
        "fallbacks": sorted(set(packed._warned_fallback_ops) - warned_before),
        "att_paths_timed": {},
    }
    packed.attention_path_counts.clear()
    i_ = info[name]
    log(
        f"warmup {name}: {i_['warmup_s']:.0f} s, last loss {i_['last_loss']:.3f}, peak {i_['peak_abs_gib']:.1f} GiB abs"
        f" (+{i_['peak_above_before_gib']:.1f} above resident before), resident +{i_['resident_delta_gib']:.1f} GiB,"
        f" graph pool {i_['graph_pool_gib']:.1f} GiB, attention paths {i_['att_paths_warmup']}, fallbacks {i_['fallbacks']}"
    )


def build_and_warm(name):
    try:
        t0 = time.perf_counter()
        if name.startswith("native"):
            if name == "native_compiled":
                variants[name] = NativeVariant(native_compiled_copy(model0))
            else:
                variants[name] = NativeVariant(copy.deepcopy(model0))
        else:
            variants[name] = RFVariant(name[3:])
            log(f"   {name}: params {sum(p.numel() for p in variants[name].trainable) / 1e6:.2f} M")
        log(f"build {name}: {time.perf_counter() - t0:.0f} s")
        warmup(name)
    except Exception:
        log(f"!! variant {name} failed:\n{traceback.format_exc()}")
        variants.pop(name, None)
        torch.cuda.empty_cache()


model0 = native_mod.Model(model_config_dict=copy.deepcopy(MCD), epoch=20, step=0).to(DEV).train()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # warm observers once (as profile_compile_v2)
    model0(raw_audio=batches[0][0].to(DEV), raw_audio_len=batches[0][1])
log(f"native params {sum(p.numel() for p in model0.parameters()) / 1e6:.2f} M")

if "rf_graphc" in VARIANTS:  # first: its compile resets dynamo and patches Inductor globally
    import torch._inductor.config as inductor_config

    fallback_random_before = inductor_config.fallback_random
    build_and_warm("rf_graphc")
    inductor_config.fallback_random = fallback_random_before  # native compiled: default Inductor RNG
    log(f"   dynamo resets during rf_graphc warm-up: {_dynamo_resets[0]}; fallback_random restored to {fallback_random_before}")
resets_after_graphc = _dynamo_resets[0]
for name in VARIANTS:
    if name != "rf_graphc":
        build_and_warm(name)
del model0
torch.cuda.empty_cache()
dyn_before = dict(torch._dynamo.utils.counters["stats"])
log(f"dynamo after warm-up: {dyn_before}")

names = [n for n in VARIANTS if n in variants]
res = {n: [] for n in names}
res_per_s = {n: [] for n in names}
for r in range(args.rounds):
    order = names if r % 2 == 0 else list(reversed(names))
    idx = [(r * args.per + j) % len(batches) for j in range(args.per)]
    audio_s = float(np.mean([content[i] for i in idx])) / 16000
    for name in order:
        if name not in variants:
            continue
        v = variants[name]
        packed.attention_path_counts.clear()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            for i in idx:
                v.step(i)
            torch.cuda.synchronize()
        except torch.OutOfMemoryError:  # drop the variant, keep the others (rows marked partial)
            log(f"!! {name} OOM in round {r}, dropped:\n{traceback.format_exc(limit=2)}")
            del v
            variants.pop(name)
            torch.cuda.empty_cache()
            continue
        ms = (time.perf_counter() - t0) / len(idx) * 1000
        res[name].append(ms)
        res_per_s[name].append(ms / audio_s)
        for k, c in packed.attention_path_counts.items():
            info[name]["att_paths_timed"][k] = info[name]["att_paths_timed"].get(k, 0) + c
    log(f"round {r} ({audio_s:.0f} s audio/step): " + ", ".join(f"{n} {res[n][-1]:.0f}" for n in names if res[n]))

med = lambda x: sorted(x)[len(x) // 2]  # noqa: E731
log(f"dynamo resets total {_dynamo_resets[0]} (after rf_graphc warm-up: {_dynamo_resets[0] - resets_after_graphc} -> must be 0)")
log(f"dynamo stats change during rounds: {dict(torch._dynamo.utils.counters['stats'])} vs {dyn_before}")
ref = med(res["native_eager"]) if res.get("native_eager") else None
log("")
log(f"| {args.model} ({torch.cuda.get_device_name(0)}) | ms/step median [min-max] | ms per s audio | speedup vs native_eager | peak GiB abs + graph pool (step transient) |")
log("|---|---|---|---|---|")
summary = {"args": vars(args), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "variants": {}}
names = [n for n in names if res[n]]
for n in names:
    if len(res[n]) < args.rounds:
        log(f"   NOTE: {n} has only {len(res[n])}/{args.rounds} rounds (OOM)")
for n in names:
    m = med(res[n])
    sp = f"{ref / m:.2f}x" if ref else "-"
    i_ = info[n]
    log(
        f"| {n} | {m:.1f} [{min(res[n]):.1f}-{max(res[n]):.1f}] | {med(res_per_s[n]):.2f} | {sp} |"
        f" {i_['peak_abs_gib'] + i_['graph_pool_gib']:.1f} (+{i_['peak_above_before_gib']:.1f}) |"
    )
    summary["variants"][n] = {"ms_step": res[n], "ms_per_s_audio": res_per_s[n], "median_ms": m, **i_}
for n in names:
    if n.startswith("rf_"):
        log(f"   {n}: attention paths warm-up {info[n]['att_paths_warmup']}, timed {info[n]['att_paths_timed']}, fallbacks {info[n]['fallbacks']}")
if "rf_graphc" in variants:
    summary["graphc_slack"] = variants["rf_graphc"].slack
    summary["graphc_opts"] = variants["rf_graphc"].opts
log(f"memory: allocated {torch.cuda.memory_allocated() / GiB:.1f} GiB, reserved {torch.cuda.memory_reserved() / GiB:.1f} GiB, peak {torch.cuda.max_memory_allocated() / GiB:.1f} GiB (all resident)")
json.dump(summary, open(args.out + ".json", "w"), indent=1, default=str)
log("done")

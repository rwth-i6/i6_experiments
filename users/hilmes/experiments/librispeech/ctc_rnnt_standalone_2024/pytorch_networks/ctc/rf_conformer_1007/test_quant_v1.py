"""
Tests for quant_v1.py (RF v17 per-tensor quantizers) against the native v17 modules.

CPU (tests 1-4), from anywhere, system python3 (torch 2.7.1):
  python3 <this file>
GPU (test 5, compiled + CUDA-graph-captured train step vs eager, bf16 autocast), torch-2.12 image:
  python3 <this file> --gpu

Imports: mainline RETURNN goes first on sys.path. The native v17 _modules/_cfg files never import `returnn`,
so no MiniReturnn / shim is needed: everything runs in-process. quant_v1 is loaded by file path.
Comparisons are bitwise (int32 view, so -0.0 vs +0.0 would also count as a difference).
"""

import importlib
import importlib.util
import os
import sys
from pathlib import Path

_here = Path(__file__).resolve()
_exp_root = _here.parents[10]  # .../experiments/asr_2023
for _p in [_exp_root / "i6_models_full", _exp_root / "recipe", Path("/work/asr4/hilmes/dev/returnn_main_5f17c326")]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy
import torch

from returnn.tensor import Tensor, Dim
import returnn.frontend as rf
from returnn.frontend import _packed_backend as packed

rf.select_backend_torch()

_spec = importlib.util.spec_from_file_location("rf_quant_v1", str(_here.parent / "quant_v1.py"))
quant = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(quant)

_NATIVE_PKG = (
    "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc.qat_0711.claude"
)


def _native():
    return importlib.import_module(f"{_NATIVE_PKG}.memristor_v17_dynmic_prec_modules")


def check(name, cond, info=""):
    print(f"  {'OK  ' if cond else 'FAIL'} {name} {info}", flush=True)
    assert cond, f"{name} {info}"


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """bitwise equality of float tensors (same dtype/shape)"""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a, b = a.detach().contiguous(), b.detach().contiguous()
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    if a.dtype == torch.bfloat16:
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    return torch.equal(a, b)


def n_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.detach() != b.detach()).sum())


def rf_tensor(raw: torch.Tensor, dims, name="x") -> Tensor:
    return Tensor(name, dims=dims, dtype=str(raw.dtype).split(".")[-1], raw_tensor=raw)


def obs_raws(q):
    return q.observer.min_val.raw_tensor.detach().clone(), q.observer.max_val.raw_tensor.detach().clone()


def native_obs(nq):
    return nq.observer.min_val.detach().clone(), nq.observer.max_val.detach().clone()


def check_obs(name, rq, nq):
    (rmin, rmax), (nmin, nmax) = obs_raws(rq), native_obs(nq)
    check(f"{name} observer", bits_equal(rmin, nmin) and bits_equal(rmax, nmax), f"rf ({rmin}, {rmax}) native ({nmin}, {nmax})")


def make_native_act(m17):
    return m17.ActivationQuantizer(8, torch.qint8, "per_tensor_symmetric", channel_axis=None, moving_avrg=None)


def boundary_values(scale: float, n: int, gen) -> torch.Tensor:
    """values exactly on rounding ties (k + 0.5) * scale (exact for power-of-2 scale), both signs, plus the range edge"""
    k = torch.randint(-127, 127, (n,), generator=gen).float()
    return torch.cat([(k + 0.5) * scale, torch.tensor([126.5, -126.5, 127.0, -127.0, -0.5, 0.5]) * scale])


# ---------------------------------------------------------------- test 1


def test_activation_quantizer_vs_native():
    """bit-exact outputs, input grads and observers over train/eval steps, incl. ties, clipping, fresh-eval, bf16"""
    print("test 1a: ActivationQuantizerV1 vs native ActivationQuantizer (fp32 + bf16 input)")
    m17 = _native()
    gen = torch.Generator().manual_seed(1)
    nq = make_native_act(m17)
    rq = quant.ActivationQuantizerV1(bit_prec=8)
    b_dim, f_dim = Dim(3, name="b"), Dim(40, name="f")
    s = 2.0**-4  # absmax 127 * 2^-4 -> scale 2^-4 exactly: ties are exact
    steps = []
    steps.append(("fresh eval (scale=eps)", False, torch.randn(3, 40, generator=gen)))
    x = torch.randn(3, 40, generator=gen) * 2.0
    x.view(-1)[:46] = boundary_values(s, 40, gen)[:46]
    x.view(-1)[50] = 127 * s
    steps.append(("train, absmax 127*2^-4, ties", True, x))
    x = torch.randn(3, 40, generator=gen) * 1.5
    x.view(-1)[:46] = boundary_values(s, 40, gen)[:46]
    steps.append(("train, inside range, ties", True, x))
    steps.append(("train, growth", True, torch.randn(3, 40, generator=gen) * 4.0))
    x = torch.randn(3, 40, generator=gen) * 20.0
    steps.append(("eval, clipping", False, x))
    steps.append(("train, bf16 input", True, (torch.randn(3, 40, generator=gen) * 6.0).bfloat16()))
    steps.append(("eval, bf16 input", False, (torch.randn(3, 40, generator=gen) * 9.0).bfloat16()))
    n_ties = n_clip = 0
    for i, (name, train, x) in enumerate(steps):
        nq.train(train)
        rf.init_train_step_run_ctx(train_flag=train, step=i)
        g = torch.randn(3, 40, generator=gen)
        xn = x.clone().requires_grad_(True)
        yn = nq(xn)
        yn.backward(g)
        xr = x.clone().requires_grad_(True)
        yr = rq(rf_tensor(xr, [b_dim, f_dim]))
        yr.raw_tensor.backward(g)
        sc = float(rq.scale().raw_tensor)
        qv = x.float() * (1.0 / sc)
        n_ties += int((qv - qv.floor() == 0.5).sum())
        n_clip += int((qv.abs() > 127.5).sum())
        check(f"[{name}] output", bits_equal(yr.raw_tensor, yn), f"dtype {yr.raw_tensor.dtype}, ndiff {n_diff(yr.raw_tensor, yn)}")
        check(f"[{name}] grad", bits_equal(xr.grad, xn.grad), f"dtype {xr.grad.dtype}")
        check_obs(f"[{name}]", rq, nq)
    print(f"  (covered {n_ties} exact rounding ties, {n_clip} clipped values)")
    check("ties and clipping covered", n_ties >= 80 and n_clip > 10)


def test_weight_quantizer_vs_native():
    """weights: RF layout [in, out] (rf.Linear) vs native [out, in]; observer is layout independent"""
    print("test 1b: WeightQuantizerV1 vs native WeightQuantizer")
    m17 = _native()
    gen = torch.Generator().manual_seed(2)
    nq = m17.WeightQuantizer(8, torch.qint8, "per_tensor_symmetric")
    rq = quant.WeightQuantizerV1(bit_prec=8)
    in_dim, out_dim = Dim(24, name="in"), Dim(16, name="out")
    w = torch.randn(16, 24, generator=gen) * 0.1
    for i, train in enumerate([True, True, True, False, True]):
        if i == 2:
            w.view(-1)[0] = 127 * 2.0**-5  # scale exactly 2^-5 ...
            w.view(-1)[1:47] = boundary_values(2.0**-5, 40, gen)[:46]  # ... and exact ties
        nq.train(train)
        rf.init_train_step_run_ctx(train_flag=train, step=i)
        wn = torch.nn.Parameter(w.clone())
        yn = nq(wn)
        g = torch.randn(16, 24, generator=gen)
        yn.backward(g)
        wr = torch.nn.Parameter(w.t().contiguous())
        yr = rq(rf_tensor(wr, [in_dim, out_dim], name="w"))
        yr = yr.copy_transpose([out_dim, in_dim]).raw_tensor
        yr.backward(g)
        check(f"[step {i} train={train}] output", bits_equal(yr, yn))
        check(f"[step {i} train={train}] grad", bits_equal(wr.grad.t(), wn.grad))
        check_obs(f"[step {i} train={train}]", rq, nq)
        w = w + torch.randn(16, 24, generator=gen) * 0.05 * (1 + i)  # "optimizer step"


# ---------------------------------------------------------------- tests 2 + 3 (padded / packed)


def _padded_input(lens, feat, gen, *, positive: bool, cap=None):
    b = len(lens)
    t = cap if cap is not None else max(lens)
    batch_dim = Dim(b, name="batch")
    time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32)))
    if cap is not None:
        time_dim.capacity = cap
    feat_dim = Dim(feat, name="feat")
    raw = torch.rand(b, t, feat, generator=gen) + 0.5 if positive else torch.randn(b, t, feat, generator=gen)
    for i, n in enumerate(lens):  # junk in the padding: would widen both min and max if observed
        raw[i, n:] = torch.where(torch.arange(feat) % 2 == 0, 1e3, -1e3)
    return raw, batch_dim, time_dim, feat_dim


def _real_frames(raw_btf: torch.Tensor, lens):
    return torch.cat([raw_btf[i, :n] for i, n in enumerate(lens)], 0)


def _poison_gaps(xp: Tensor):
    """write +-1e3 into the gap / junk frames of a packed tensor (the observers must not see them)"""
    raw = xp.raw_tensor
    mask = packed._frame_mask(raw)
    if mask is None:
        return 0
    inner = raw.inner
    m = mask.copy_transpose([raw.packed_dim]).raw_tensor
    assert inner.dims[0] == raw.packed_dim
    junk = torch.where(torch.arange(inner.raw_tensor.shape[-1]) % 2 == 0, 1e3, -1e3)
    inner.raw_tensor = torch.where(m[:, None], inner.raw_tensor, junk[None, :].to(inner.raw_tensor.dtype))
    return int((~m).sum())


def _run_seq_semantics(mode: str):
    """mode: padded | padded_bft | packed_gap | packed_static"""
    m17 = _native()
    gen = torch.Generator().manual_seed(3)
    nq = make_native_act(m17)
    rq = quant.ActivationQuantizerV1(bit_prec=8)
    batches = [([7, 3, 5], True, True), ([2, 6, 4], False, True), ([5, 5, 1], False, True), ([6, 2, 3], False, False)]
    n_junk_total = 0
    for i, (lens, positive, train) in enumerate(batches):
        cap = 8 if mode == "packed_static" else None
        raw, batch_dim, time_dim, feat_dim = _padded_input(lens, 4, gen, positive=positive, cap=cap)
        if i == 2:
            raw[0, 0, 0] = 1e2  # out of range in the next (eval) step
        nq.train(train)
        rf.init_train_step_run_ctx(train_flag=train, step=i)
        xn = _real_frames(raw, lens).requires_grad_(True)
        yn = nq(xn)
        g = torch.randn(yn.shape, generator=gen)
        yn.backward(g)
        xr = raw.clone().requires_grad_(True)
        x = rf_tensor(xr, [batch_dim, time_dim, feat_dim])
        if mode == "padded":
            y = rq(x)
        elif mode == "padded_bft":
            y = rq(x.copy_transpose([batch_dim, feat_dim, time_dim]))  # depthwise-conv layout [B,F,T]
        elif mode == "packed_gap":
            xp = packed.pack(x, dims=[batch_dim, time_dim], gap=2)
            n_junk_total += _poison_gaps(xp)
            y = rq(xp)
            check("output stays packed", packed.is_packed(y))
        elif mode == "packed_static":
            with rf.set_static_traceable_ctx():
                xp = packed.pack(x, dims=[batch_dim, time_dim], gap=1, total_bound=3 * 9 + 4)
                n_junk_total += _poison_gaps(xp)
                y = rq(xp)
            check("output stays packed", packed.is_packed(y))
        else:
            raise ValueError(mode)
        y_pad = packed.unpack(y) if packed.is_packed(y) else y
        y_pad = y_pad.copy_transpose([batch_dim, time_dim, feat_dim]).raw_tensor
        y_real = _real_frames(y_pad, lens)
        (y_real * g).sum().backward()
        check(f"[{mode} step {i} lens={lens} train={train}] output on real frames", bits_equal(y_real, yn))
        check(f"[{mode} step {i}] grad on real frames", bits_equal(_real_frames(xr.grad, lens), xn.grad))
        check_obs(f"[{mode} step {i}]", rq, nq)
    if mode.startswith("packed"):
        print(f"  ({n_junk_total} poisoned gap/junk frames in total)")
        check("gap/junk frames present", n_junk_total > 0)


def test_padded_seq_semantics():
    print("test 2: padded RF [B,T,F] (and [B,F,T]) with seq lens vs native on the concatenated real frames")
    _run_seq_semantics("padded")
    _run_seq_semantics("padded_bft")


def test_packed_seq_semantics():
    print("test 3: packed RF (eager gap=2; static-traceable bound buffer gap=1) vs native on the real frames")
    before = set(packed._warned_fallback_ops)
    _run_seq_semantics("packed_gap")
    _run_seq_semantics("packed_static")
    new = set(packed._warned_fallback_ops) - before
    check("no packed fallback", not new, str(sorted(new)))


# ---------------------------------------------------------------- test 4 (REL)


def test_rel_pos_observer_mask():
    """
    learn_emb_in / learn_emb_out observers: native sees the 2T-1 rows (T = max len), RF under capture 2*cap-1 rows.
    With rel_pos_observer_mask both see the same rows -> identical observers.
    """
    print("test 4: REL helper (rel_pos_observer_mask) vs native 2T-1 rows")
    m17 = _native()
    pe_fn = m17.QuantizedMultiheadAttention._sinusoidal_pe
    gen = torch.Generator().manual_seed(4)
    d_pos, d_out, cap = 16, 12, 9
    w = torch.randn(d_out, d_pos, generator=gen) * 0.3
    for lens in ([6], [6, 2, 4], [9]):
        t = max(lens)
        pe_nat = pe_fn(torch.arange(t - 1, -t, -1, dtype=torch.float32), d_pos)  # [2T-1, D]
        pe_big = pe_fn(torch.arange(cap - 1, -cap, -1, dtype=torch.float32), d_pos)  # [2cap-1, D]
        center = slice(cap - t, cap + t - 1)
        check(f"[lens={lens}] native rows = centre of capacity rows", bits_equal(pe_big[center], pe_nat))
        # learn_emb_out input stand-in: a fixed linear map of the PE rows (same op for both sides)
        lin_big = pe_big @ w.t()
        batch_dim = Dim(len(lens), name="batch")
        lens_t = Tensor("lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32))
        rel_dim, pos_dim, out_dim = Dim(2 * cap - 1, name="rel"), Dim(d_pos, name="pos"), Dim(d_out, name="out")
        for arg_name, arg in [("lens tensor", lens_t), ("int", t)]:
            mask = quant.rel_pos_observer_mask(rel_dim, arg, device="cpu")
            m = mask.raw_tensor
            check(f"[lens={lens}, {arg_name}] mask rows", m.sum().item() == 2 * t - 1 and bool(m[center].all()))
            for name, nat_in, big in [("learn_emb_in", pe_nat, pe_big), ("learn_emb_out", lin_big[center], lin_big)]:
                nq, rq, rq_nomask = make_native_act(m17), quant.ActivationQuantizerV1(), quant.ActivationQuantizerV1()
                rf.init_train_step_run_ctx(train_flag=True, step=0)
                yn = nq(nat_in.view(1, 2 * t - 1, 1, -1))
                feat = pos_dim if name == "learn_emb_in" else out_dim
                y = rq(rf_tensor(big.clone(), [rel_dim, feat]), observer_mask=mask)
                rq_nomask(rf_tensor(big.clone(), [rel_dim, feat]))
                check_obs(f"[lens={lens}, {arg_name}] {name}", rq, nq)
                check(
                    f"[lens={lens}, {arg_name}] {name} output on native rows",
                    bits_equal(y.raw_tensor[center], yn.view(2 * t - 1, -1)),
                )
                if name == "learn_emb_out" and t < cap:  # sanity: without the mask the observer differs
                    differs = not bits_equal(obs_raws(rq_nomask)[0], obs_raws(rq)[0]) or not bits_equal(
                        obs_raws(rq_nomask)[1], obs_raws(rq)[1]
                    )
                    check(f"[lens={lens}] unmasked observer would differ (test has teeth)", differs)
    # RF's own (eager) rel-pos dim: 2*max(T)-1 rows -> everything observed, as native
    batch_dim = Dim(3, name="batch")
    time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([6, 2, 4], dtype=torch.int32)))
    from returnn.frontend.attention import _make_indices

    indices, rel_dim = _make_indices(time_dim, time_dim, device="cpu")
    mask = quant.rel_pos_observer_mask(rel_dim, time_dim, device="cpu")
    check("RF eager rel dim (2*maxT-1): mask all True", mask.raw_tensor.shape == (11,) and bool(mask.raw_tensor.all()))


# ---------------------------------------------------------------- test 5 (GPU: compiled + captured step)


def gpu_graph_capture_test(out_file=None):
    """
    Tiny RF model act-quant -> weight-quant linear -> act-quant, run (a) eager and (b) via GraphCapturedTrainStep
    (compile + CUDA graph, warmup 1 eager step, then compile+capture, then replays), bf16 autocast, same batches with
    varying lengths and batch sizes. Compares observers per step: eager vs graphc and vs a host reference.
    """
    import time
    import contextlib
    from returnn.config import Config, set_global_config
    from returnn.util.basic import BehaviorVersion
    from returnn.torch.data.extern_data import extern_data_template_from_config_opts, raw_dict_to_extern_data
    from returnn.torch.util import graph_capture

    out = open(out_file, "w") if out_file else None

    def log(*a):
        print(*a, flush=True)
        if out:
            print(*a, file=out, flush=True)

    set_global_config(Config({"behavior_version": 29, "rf_dropout_broadcast": False}))
    BehaviorVersion.set(29)
    dev = "cuda"
    log("torch", torch.__version__, torch.cuda.get_device_name(0))
    feat, n_out = 32, 24
    gen = numpy.random.default_rng(0)
    batch_specs = [[37, 20, 11], [50, 9], [12, 44, 30, 7], [60], [5, 5, 5, 5], [33, 58, 2], [41, 13], [8]]
    batches = []
    for k, lens in enumerate(batch_specs):
        lens = numpy.array(lens, dtype=numpy.int32)
        audio = numpy.zeros((len(lens), lens.max(), feat), dtype=numpy.float32)
        for i, n in enumerate(lens):
            # positive values (a zero from padding/junk would move the min), range grows over the batches
            audio[i, :n] = (gen.random((n, feat)) + 0.25) * (1.0 + 0.3 * k) * (1 if (k + i) % 2 else -1)
        batches.append((audio, lens))

    class TinyModel(rf.Module):
        def __init__(self, in_dim: Dim, out_dim: Dim):
            super().__init__()
            self.in_dim, self.out_dim = in_dim, out_dim
            self.in_q = quant.ActivationQuantizerV1()
            self.lin = rf.Linear(in_dim, out_dim)
            self.w_q = quant.WeightQuantizerV1()
            self.out_q = quant.ActivationQuantizerV1()

        def __call__(self, x: Tensor) -> Tensor:
            x = self.in_q(x)
            y = rf.matmul(x, self.w_q(self.lin.weight), reduce=self.in_dim) + self.lin.bias
            return self.out_q(y)

    class Setup:
        def __init__(self, packed_opts, lr):
            self.batch_dim = Dim(None, name="batch", kind=Dim.Types.Batch)
            self.time_dim = Dim(None, name="time", kind=Dim.Types.Spatial)
            self.feat_dim = Dim(feat, name="feat", kind=Dim.Types.Feature)
            self.out_dim = Dim(n_out, name="out", kind=Dim.Types.Feature)
            self.template = extern_data_template_from_config_opts(
                {"data": {"dim_tags": [self.batch_dim, self.time_dim, self.feat_dim], "dtype": "float32"}}
            )
            rf.set_random_seed(42)
            with rf.set_default_device_ctx(dev):
                self.model = TinyModel(self.feat_dim, self.out_dim)
            self.rf_params = list(self.model.parameters())
            self.params = [p.raw_tensor for p in self.rf_params]
            self.opt = torch.optim.AdamW([p for p in self.params if p.requires_grad], lr=lr, weight_decay=1e-2)
            self.packed_opts = packed_opts

        def raw(self, b):
            audio, lens = b
            d = {"data:seq_len": torch.tensor(lens), "seq_tag": numpy.array([f"seq-{i}" for i in range(len(lens))])}
            if self.packed_opts:
                d["data"] = torch.cat([torch.from_numpy(audio[i, :n]) for i, n in enumerate(lens)], 0)
                d["data:packed"] = dict(self.packed_opts)
            else:
                d["data"] = torch.from_numpy(audio)
            return d

        def run_step(self, extern_data, *, step):
            rf.init_train_step_run_ctx(train_flag=True, step=step, epoch=1)
            with torch.autocast("cuda", dtype=torch.bfloat16), rf.set_default_device_ctx(dev):
                y = self.model(extern_data["data"])
                loss = rf.reduce_sum(y * y, axis=self.out_dim)
                loss.mark_as_loss("l", custom_inv_norm_factor=self.time_dim.get_size_tensor(device=y.device))

        def eager_step(self, raw, i):
            extern_data = raw_dict_to_extern_data(raw, extern_data_template=self.template, device=dev)
            self.run_step(extern_data, step=i)
            ctx = rf.get_run_ctx()
            total = ctx.total_loss()
            self.opt.zero_grad(set_to_none=True)
            total.raw_tensor.backward()
            self.opt.step()
            return _ctx_loss(ctx)

        def observers(self):
            m = self.model
            return {
                n: (float(q.observer.min_val.raw_tensor), float(q.observer.max_val.raw_tensor), q)
                for n, q in [("in_q", m.in_q), ("w_q", m.w_q), ("out_q", m.out_q)]
            }

    def _ctx_loss(ctx):
        loss = ctx.losses["l"]
        inv = loss.get_inv_norm_factor()
        inv = inv.raw_tensor if isinstance(inv, Tensor) else inv
        return float(loss.get_summed_loss().raw_tensor.detach() / inv)

    all_ok = True
    for variant, popts, lr in [
        ("padded", None, 0.0),
        ("packed-g4", {"gap": 4, "align": 1}, 0.0),
        ("packed-g4-lr1e-3", {"gap": 4, "align": 1}, 1e-3),
    ]:
        log(f"---- variant {variant} (AdamW lr {lr}) ----")
        eager = Setup(popts, lr)
        gc_ = Setup(popts, lr)
        assert all(torch.equal(a, b) for a, b in zip(eager.params, gc_.params)), "same init"
        max_n = max(len(b[1]) for b in batches)
        max_len = max(int(b[1].max()) for b in batches)
        opts = {"batch_size_bound": max_n, "dim_capacity": {"data": max_len + 4}, "warmup_steps": 1, "compile": True}
        if popts:
            content = max(int(b[1].sum()) for b in batches)
            opts["packed_total_bound"] = {"data": content + max_n * popts["gap"]}
        gcs = graph_capture.GraphCapturedTrainStep(
            opts=opts,
            extern_data_template=gc_.template,
            device=dev,
            float_dtype=None,
            params=gc_.params,
            run_step=lambda ed, *, step: gc_.run_step(ed, step=step),
            post_step=None,
            get_optimizer=lambda: gc_.opt,
            rf_params=gc_.rf_params,
            packed_batch_size=None,
        )
        ref_min, ref_max = float("inf"), float("-inf")
        for i, b in enumerate(batches):
            le = eager.eager_step(eager.raw(b), i)
            t0 = time.perf_counter()
            ctx = gcs.run_train_step(gc_.raw(b), global_train_step=i)
            gc_.opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            lg = _ctx_loss(ctx)
            gc_.opt.zero_grad(set_to_none=False)
            audio, lens = b
            real = numpy.concatenate([audio[j, :n] for j, n in enumerate(lens)], 0)
            ref_min, ref_max = min(ref_min, float(real.min())), max(ref_max, float(real.max()))
            oe, og = eager.observers(), gc_.observers()
            phase = "eager warmup" if i < 1 else ("compile+capture+replay" if i == 1 else "replay")
            log(f" step {i} ({phase}, {dt:.1f} s) lens={list(lens)} loss eager {le:.6f} graphc {lg:.6f}")
            for n in ("in_q", "w_q", "out_q"):
                (emin, emax, _), (gmin, gmax, _) = oe[n], og[n]
                exact = emin == gmin and emax == gmax
                rel = max(abs(emin - gmin) / max(abs(emin), 1e-12), abs(emax - gmax) / max(abs(emax), 1e-12))
                log(f"   {n}: eager ({emin:.9g}, {emax:.9g}) graphc ({gmin:.9g}, {gmax:.9g}) exact={exact} rel={rel:.2e}")
                if n in ("in_q", "w_q") or lr == 0.0:
                    # in_q/w_q are pure functions of the data / (unchanged) weights; out_q at lr 0 too up to matmul
                    all_ok &= exact or n == "out_q"
                if n == "in_q":
                    ok_ref = gmin == ref_min and gmax == ref_max and emin == ref_min and emax == ref_max
                    log(f"   in_q vs host reference over real frames ({ref_min:.9g}, {ref_max:.9g}): {ok_ref}")
                    all_ok &= ok_ref
        log(f"   graph captured: {gcs._graph is not None}")
        all_ok &= gcs._graph is not None
    log(f"GPU TEST {'PASSED' if all_ok else 'FAILED'}")
    return all_ok


def test_gpu_graph_capture():
    if not torch.cuda.is_available():
        print("test 5: skipped (no CUDA)")
        return
    assert gpu_graph_capture_test()


if __name__ == "__main__":
    if "--gpu" in sys.argv:
        args = [a for a in sys.argv[1:] if not a.startswith("--")]
        ok = gpu_graph_capture_test(args[0] if args else None)
        sys.exit(0 if ok else 1)
    test_activation_quantizer_vs_native()
    test_weight_quantizer_vs_native()
    test_padded_seq_semantics()
    test_packed_seq_semantics()
    test_rel_pos_observer_mask()
    print("ALL CPU TESTS PASSED")

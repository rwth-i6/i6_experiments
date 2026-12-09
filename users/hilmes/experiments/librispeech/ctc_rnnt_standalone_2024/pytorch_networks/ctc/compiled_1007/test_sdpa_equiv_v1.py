"""
Equivalence test compiled_v1 attention core (eager einsum/softmax) vs compiled_v2 SDPA core, full v17 model
(batch-study w8 config from the native_compile smoke test), dropout off, SpecAugment off.
  CPU fp32:  PYTHONPATH=recipe:i6_models_full:/u/hilmes/src/MiniReturnn python3 <this file> --device cpu
  GPU bf16 + compiled (torch-2.12 image): ... --device cuda --compile
Checks logits, CTC loss, all grads and buffers (observers) over 2 lockstep train steps, plus eval-mode logits,
against a control (v1 vs v1 with input * (1 + 1e-6)); fp64 is impossible (quantizers cast to fp32).
"""

import argparse
import copy
import sys
import types
from pathlib import Path

_here = Path(__file__).resolve()
_exp_root = _here.parents[10]  # .../experiments/asr_2023
for p in [_exp_root / "recipe", _exp_root / "i6_models_full", Path("/u/hilmes/src/MiniReturnn")]:
    if str(p) not in sys.path:
        sys.path.append(str(p))

import torch

_pkg = "i6_experiments.users.hilmes.experiments.librispeech.ctc_rnnt_standalone_2024.pytorch_networks.ctc"
import importlib

v17 = importlib.import_module(f"{_pkg}.qat_0711.claude.memristor_v17_dynmic_prec")
tq = importlib.import_module(f"{_pkg}.graph_1006.traceable_quant_v1")
v2 = importlib.import_module(f"{_pkg}.compiled_1007.memristor_v17_t212_compiled_v2")

SMOKE_CONFIG = "/work/asr4/hilmes/dev/native_compile_smoke/eager_newmr/returnn.config"


def load_model_kwargs(config):
    ns = {"__file__": config}
    exec(compile(open(config).read(), config, "exec"), ns)
    return dict(ns["get_model"].keywords)


def build(kwargs, sdpa, device, dtype):
    torch.manual_seed(0)
    model = v17.Model(**kwargs, epoch=1, step=0)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout) or hasattr(m, "p") and isinstance(getattr(m, "p"), float):
            m.p = 0.0
    tq.make_traceable(model)
    if sdpa:
        v2.make_sdpa(model)
    tq.seed_tiled_quantizers(model)
    return model.to(device=device, dtype=dtype)


def step(model, audio, audio_len, labels, labels_len, autocast):
    with torch.autocast(device_type=audio.device.type, dtype=torch.bfloat16, enabled=autocast):
        logprobs_list, feat_len = model(raw_audio=audio, raw_audio_len=audio_len)
        lp = logprobs_list[-1]
        loss = torch.nn.functional.ctc_loss(
            lp.permute(1, 0, 2).float(), labels, feat_len, labels_len,
            blank=model.train_config.label_target_size, reduction="sum", zero_infinity=True,
        )
    loss.backward()
    return lp.detach().float(), loss.detach()


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / (b.norm() + 1e-30)).item()


def core_check(dev):
    """attention cores alone in fp64 (no quantizers): v1 eager einsum/softmax vs SDPA, outputs + all input grads"""
    mods = importlib.import_module(f"{_pkg}.qat_0711.claude.memristor_v17_dynmic_prec_modules")
    torch.manual_seed(0)
    B, T, H, D = 3, 37, 4, 16
    f64 = dict(dtype=torch.float64, device=dev)
    m = types.SimpleNamespace(
        pos_bias_u=torch.randn(H, D, **f64), pos_bias_v=torch.randn(H, D, **f64), with_pos_bias=True,
        embed_dim_per_head=D, num_heads=H, embed_dim=H * D, att_weights_dropout=torch.nn.Dropout(0.1).eval(),
        training=False, _rel_shift_bhij=mods.QuantizedMultiheadAttention._rel_shift_bhij,
    )
    q, k, pe = torch.randn(B, T, H, D, **f64), torch.randn(B, T, H, D, **f64), torch.randn(1, 2 * T - 1, H, D, **f64)
    v = torch.randn(B, T, H * D, **f64)
    lens = torch.tensor([T, 20, 1], device=dev)
    mask = torch.zeros(B, T, **f64).masked_fill(torch.arange(T, device=dev)[None] >= lens[:, None], float("-inf"))
    leaves = [q, k, v, pe, m.pos_bias_u, m.pos_bias_v]
    res = []
    for f in [getattr(tq._rel_pos_attention_eager, "__wrapped__", tq._rel_pos_attention_eager), v2._rel_pos_attention_sdpa]:
        for t in leaves:
            t.requires_grad_(True)
            t.grad = None
        o = f(m, q, k, v, pe, mask.reshape(B, 1, 1, T), B, T)
        (o * torch.sin(torch.arange(o.numel(), **f64)).reshape(o.shape)).sum().backward()
        res.append([o.detach()] + [t.grad.clone() for t in leaves])
    worst = max((a - b).abs().max().item() / a.abs().max().item() for a, b in zip(*res))
    print(f"core fp64 ({dev}): worst rel. max-abs diff over output + 6 grads {worst:.2e}")
    assert worst < 1e-12, worst


def backend_check():
    """which fused SDPA kernels accept our call (bf16, float bias that needs a grad, dropout) on this GPU"""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    B, H, T, D = 8, 8, 301, 64
    for name in ["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"]:
        q, k, v = (torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
        bias = torch.randn(B, H, T, T, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        try:
            with sdpa_kernel([getattr(SDPBackend, name)]):
                out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.1)
                out.sum().backward()
            print(f"  sdpa backend {name}: ok, bias grad {bias.grad is not None}")
        except Exception as e:
            print(f"  sdpa backend {name}: not usable ({str(e).splitlines()[0][:100]})")


def compare(kwargs, dev, sdpa, perturb, compile_new):
    """ref = compiled_v1 attention (eager), new = SDPA (sdpa) or v1 with input * (1 + perturb); 2 lockstep steps"""
    dtype = torch.float32  # activation quantizers compute in fp32
    autocast = dev.type == "cuda"
    ref, new = build(kwargs, False, dev, dtype), build(kwargs, sdpa, dev, dtype)
    n_sdpa = sum(type(m).__name__ == "SdpaMultiheadAttention" for m in new.modules())
    assert n_sdpa == (len(new.conformer.module_list) if sdpa else 0), n_sdpa
    if compile_new:
        torch._dynamo.config.cache_size_limit = 64
        for block in new.conformer.module_list:
            for sub in block.module_list:
                sub.compile(dynamic=True)

    g = torch.Generator().manual_seed(1)
    lens = torch.tensor([52000, 40000, 23000, 16000])
    audio = (torch.randn(len(lens), int(lens.max()), 1, generator=g) * 0.1).to(dev, dtype)
    for i, n in enumerate(lens):
        audio[i, n:] = 0
    labels = torch.randint(0, 100, (len(lens), 12), generator=g).to(dev)
    labels_len = torch.tensor([12, 9, 6, 4]).to(dev)

    worst = {}
    for it in range(2):
        ref.train(), new.train()
        ref.zero_grad(), new.zero_grad()
        lp_r, loss_r = step(ref, audio, lens, labels, labels_len, autocast)
        lp_n, loss_n = step(new, audio * (1 + perturb), lens, labels, labels_len, autocast)
        worst[f"step{it} logprobs"] = (rel(lp_n, lp_r), "")
        worst[f"step{it} loss"] = (rel(loss_n, loss_r), "")
        pr, pn = dict(ref.named_parameters()), dict(new.named_parameters())
        missing = [k for k in pr if (pr[k].grad is None) != (pn[k].grad is None)]
        assert not missing, missing
        worst[f"step{it} worst grad"] = max((rel(pn[k].grad, pr[k].grad), k) for k in pr if pr[k].grad is not None)
        br, bn = dict(ref.named_buffers()), dict(new.named_buffers())
        worst[f"step{it} worst buffer"] = max((rel(bn[k], br[k]), k) for k in br if br[k].is_floating_point())
        with torch.no_grad():  # identical SGD update keeps the two models in lockstep
            for k in pr:
                if pr[k].grad is not None:
                    pr[k] -= 1e-3 * pr[k].grad
                    pn[k] -= 1e-3 * pr[k].grad
    ref.eval(), new.eval()
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=autocast):
        worst["eval logprobs"] = (
            rel(new(raw_audio=audio, raw_audio_len=lens)[0][-1].float(), ref(raw_audio=audio, raw_audio_len=lens)[0][-1].float()),
            "",
        )
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--config", default=SMOKE_CONFIG, help="any v17 w8 training config (get_model partial)")
    args = ap.parse_args()
    dev = torch.device(args.device)
    v17.get_run_ctx = lambda: types.SimpleNamespace(epoch=1)  # SpecAugment starts at sub-epoch 11
    core_check(dev)
    if dev.type == "cuda":
        backend_check()
    kwargs = load_model_kwargs(args.config)
    # QAT at random init is chaotic in fp32 (rounding flips cascade through the 8-bit quantizers), so the
    # reference tolerance is a control: v1 vs v1 with the input scaled by (1 + 1e-6)
    test = compare(kwargs, dev, sdpa=True, perturb=0.0, compile_new=args.compile)
    control = compare(kwargs, dev, sdpa=False, perturb=1e-6, compile_new=False)
    print(f"device {dev}, compile {args.compile}, torch {torch.__version__}")
    if args.compile:
        from torch._dynamo.utils import counters
        print("graph breaks:", dict(counters["graph_break"]))
    ok = True
    for k in test:
        bound = max(3 * control[k][0], 1e-5)
        good = test[k][0] <= bound
        ok &= good
        print(f"  {'OK ' if good else 'BIG'} {k}: sdpa {test[k][0]:.3g} vs control {control[k][0]:.3g}  {test[k][1]}")
    print("PASS (within 3x the fp32 control)" if ok else "FAIL")


if __name__ == "__main__":
    main()

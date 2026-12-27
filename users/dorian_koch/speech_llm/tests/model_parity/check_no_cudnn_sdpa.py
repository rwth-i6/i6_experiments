"""Guard: no cuDNN attention in the moshi_family framework (``common/moshi_lib/__init__.py``).

In moshi_family_venv on CUDA 13 (cuDNN 9.20) torch's SDPA picks cuDNN attention, which builds a new graph per KV length
in step-by-step decoding (~230 ms per new length, Haru live 10x slower) and whose backward returned NaN gradients (Haru
IWSLT RL, 2026-12-13). The NaN: cuDNN < 9.26 on sm90, a non-causal call (any mask, or none) with KV length % 128 == 64
and a query row whose logsumexp is below -88.7 (-ln FLT_MAX) gets NaN dq; forward, dk, dv finite (pytorch#196678).
Importing ``common.moshi_lib`` switches it off process-wide. On a GPU, through the real ``StreamingTransformer`` (bf16,
head dim 128):

  1. Importing ``common.moshi_lib`` leaves ``torch.backends.cuda.cudnn_sdp_enabled()`` False.
  2. A training forward + backward (fused causal path, ``fused_causal_training``) and the masked causal path run no
     cuDNN attention op.
  3. Streaming decode steps (growing KV) run no cuDNN attention op.
  4. CAN FAIL: with cuDNN SDPA switched back on after the import, the same calls run cuDNN attention (if this torch
     picks it for these shapes at all; otherwise SKIP: nothing to guard in this venv).
  5. The reason still holds: pytorch#196678's case (T 320, one row's logits ~-200, causal bool mask) gives NaN dq
     with cuDNN and finite dq with the efficient backend. A cuDNN without the bug (>= 9.26) prints a NOTE, not a
     FAIL: the switch then rests on the decode graph rebuilds alone (environments.md).

moshi_family venv, one GPU, seconds::

    ./hpc-run.py python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/run_guards.py --testnode \\
        --only check_no_cudnn_sdpa
"""

import sys
from collections.abc import Callable

import torch
from torch.nn.attention import SDPBackend
from torch.profiler import ProfilerActivity, profile

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def cudnn_ops(fn: Callable[[], None]) -> int:
    """How many cuDNN-attention ops ``fn()`` runs."""
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(e.count for e in prof.key_averages() if "cudnn_attention" in e.key)


def calls(fused: bool) -> tuple[Callable[[], None], Callable[[], None]]:
    """(train, decode) closures on a small real StreamingTransformer."""
    from speech_llm.full_duplex.common.moshi_lib.modules.transformer import (
        StreamingMultiheadAttention,
        StreamingTransformer,
    )

    torch.manual_seed(0)
    tr = StreamingTransformer(d_model=256, num_heads=2, num_layers=2, dim_feedforward=512, causal=True, context=64,
                              positional_embedding="rope", device="cuda", dtype=torch.bfloat16)  # fmt: skip
    for m in tr.modules():
        if isinstance(m, StreamingMultiheadAttention):
            m.fused_causal_training = fused
    x = torch.randn(2, 48, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def train() -> None:
        tr(x).float().pow(2).mean().backward()

    def decode() -> None:
        with torch.no_grad(), tr.streaming(2):
            for t in range(6):
                tr(x[:, t : t + 1].detach())

    return train, decode


def low_lse_nan(backend: SDPBackend) -> bool | None:
    """pytorch#196678's case on ``backend``: does dq go non-finite (None: no kernel for it)?"""
    from torch.nn.attention import sdpa_kernel

    t, d = 320, 256  # t % 128 == 64
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, 2, t, d, device="cuda", generator=g) for _ in range(3))
    u = torch.nn.functional.normalize(torch.randn(d, device="cuda", generator=g), dim=0)
    k = k / d**0.25 + 8.0 * u  # a shared key direction
    q = q / d**0.25
    q[0, 0, 100] = u * (-200.0 * d**0.5 / 8.0)  # every logit of row 100 ~ -200: logsumexp << -88.7
    q, k, v = (x.bfloat16().requires_grad_(True) for x in (q, k, v))
    mask = torch.ones(t, t, dtype=torch.bool, device="cuda").tril()
    try:
        with sdpa_kernel([backend]):
            torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask).float().sum().backward()
    except RuntimeError:
        return None
    return not bool(torch.isfinite(q.grad).all())


def main() -> int:
    if not torch.cuda.is_available():
        print("FAIL needs a GPU")
        return 1
    from speech_llm.full_duplex.common import moshi_lib  # noqa: F401  (the import is what is checked)

    check(not torch.backends.cuda.cudnn_sdp_enabled(), "1 importing common.moshi_lib switches cuDNN SDPA off")
    counts = {}
    for allowed in (False, True):  # False: as the import left it; True: the mutant, the switch undone
        if allowed:
            torch.backends.cuda.enable_cudnn_sdp(True)
        for fused in (True, False):
            train, decode = calls(fused)
            counts[allowed, fused, "train"] = cudnn_ops(train)
            counts[allowed, fused, "decode"] = cudnn_ops(decode)
    torch.backends.cuda.enable_cudnn_sdp(False)
    print(f"cuDNN attention ops (cuDNN allowed, fused, call): {counts} (torch {torch.__version__}, "
          f"cuDNN {torch.backends.cudnn.version()})", flush=True)  # fmt: skip
    for fused in (True, False):
        path = "fused causal" if fused else "masked causal"
        check(counts[False, fused, "train"] == 0, f"2 {path} training forward + backward: no cuDNN attention")
        check(counts[False, fused, "decode"] == 0, f"3 {path} model, streaming decode: no cuDNN attention")
    caught = [k for k, v in counts.items() if k[0] and v > 0]
    if caught:
        check(True, f"4 CAN FAIL: with cuDNN SDPA on, {len(caught)} of 4 calls run it {caught}")
    else:
        print("SKIP 4: this torch picks no cuDNN attention for these calls even when allowed")

    bad = {b.name: low_lse_nan(b) for b in (SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION)}
    check(bad["EFFICIENT_ATTENTION"] is False, f"5 pytorch#196678 case: efficient backend dq finite ({bad})")
    if bad["CUDNN_ATTENTION"]:
        check(True, f"5 the reason holds: cuDNN {torch.backends.cudnn.version()} backward gives NaN dq on it")
    else:
        print(f"NOTE 5: cuDNN {torch.backends.cudnn.version()} gives no NaN dq on pytorch#196678's case ({bad}): the "
              "off switch rests on the decode graph rebuilds alone (environments.md)")  # fmt: skip
    print("FAILED: " + "; ".join(FAILS) if FAILS else "ALL CHECKS PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

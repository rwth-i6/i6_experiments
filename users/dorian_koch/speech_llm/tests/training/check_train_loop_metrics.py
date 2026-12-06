"""Guard: the training loop must LOG what an LR/collapse investigation needs, and must not lie.

Two bugs this pins down, both found 2026-08-05:

1.  ``metrics.train.jsonl`` carried ``lr_scale`` (the schedule multiplier) but never the actual
    learning rate. Two arms with different ``lr`` render an IDENTICAL ``lr_scale`` curve, so the one
    axis an LR sweep varies was the one axis not recorded. Same for the gradient norm:
    ``clip_grad_norm_`` already computes it and the return value was discarded, so there was no way
    to tell whether ``grad_clip`` was active -- and when it is, the effective LR is not the
    configured one, which silently changes what an LR sweep measures.

2.  A non-finite gradient norm was stepped straight into the weights. Every later loss is then nan,
    which reads as a modelling problem rather than one bad batch.

The loop is exercised for real here -- a tiny nn.Module, a real AdamW, real backward passes -- rather
than by asserting on a hand-built record. A guard that builds its own idealised inputs is how
``check_mixed_loader`` missed a live DDP bug for months.

Run: ``CUDA_HOME=/usr .venv/bin/python recipe/speech_llm/full_duplex/moshi_family/tests/...`` -- or
from the setup root via the path used by the other checks.
"""

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

import torch  # noqa: E402

from speech_llm.full_duplex.moshi_family.training.train_loop import (  # noqa: E402
    OTHER_BUCKET,
    _relative,
    _rms,
    TrainConfig,
    classify_param,
    run_training,
)


def _run(*, max_steps, grad_accum=2, log_every=1, grad_clip=1.0, scale_loss=1.0, base_lrs=None):
    """Drive run_training over a 2-group toy model and return the parsed metrics rows."""
    torch.manual_seed(0)
    lin_a = torch.nn.Linear(4, 4)
    lin_b = torch.nn.Linear(4, 4)
    params_a = list(lin_a.parameters())
    params_b = list(lin_b.parameters())
    base_lrs = base_lrs if base_lrs is not None else [1e-3, 2e-3]
    opt = torch.optim.AdamW([{"params": params_a, "lr": base_lrs[0]}, {"params": params_b, "lr": base_lrs[1]}])

    def batches():
        while True:
            yield torch.randn(2, 4)

    def loss_step(batch):
        return (lin_b(lin_a(batch)) * scale_loss).pow(2).mean()

    out_dir = tempfile.mkdtemp()
    run_training(
        optimizer=opt,
        base_lrs=base_lrs,
        group_names=("temporal", "depth"),
        trainable_params=params_a + params_b,
        batch_iter=batches(),
        loss_step=loss_step,
        save_fn=lambda step, final: None,
        cfg=TrainConfig(
            max_steps=max_steps,
            grad_accum=grad_accum,
            warmup_steps=max(1, max_steps // 2),
            grad_clip=grad_clip,
            save_every=0,
            log_every=log_every,
        ),
        out_dir=out_dir,
        log=lambda m: None,
    )
    path = Path(out_dir) / "metrics.train.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_lr_is_logged():
    rows = _run(max_steps=4, base_lrs=[1e-3, 2e-3])
    assert rows, "no metrics written"
    for r in rows:
        for key in ("lr", "lr_scale", "lr_by_group", "grad_norm", "grad_clip", "grad_clipped"):
            assert key in r, f"missing {key} in {r}"
        # lr must be the ACTUAL rate, i.e. base * schedule -- not the bare multiplier.
        assert abs(r["lr"] - 1e-3 * r["lr_scale"]) < 1e-12, r
        assert set(r["lr_by_group"]) == {"temporal", "depth"}, r["lr_by_group"]
        assert abs(r["lr_by_group"]["depth"] - 2e-3 * r["lr_scale"]) < 1e-12, r
        # Distinct base LRs must stay distinct -- except at lr_scale==0, where the cosine schedule
        # legitimately drives every group to zero at the final step.
        if r["lr_scale"] > 0:
            assert r["lr_by_group"]["depth"] > r["lr_by_group"]["temporal"], r

    other = _run(max_steps=4, base_lrs=[1e-5, 2e-5])
    assert [r["lr_scale"] for r in rows] == [r["lr_scale"] for r in other], (
        "lr_scale is identical across base LRs -- which is exactly why it is not enough"
    )
    assert [r["lr"] for r in rows] != [r["lr"] for r in other], "lr must separate the two arms"
    print("PASS  lr logged as the real rate, per group, and separates arms lr_scale cannot")


def check_grad_norm_and_clipping():
    # Tiny loss -> tiny grads -> below the clip threshold.
    small = _run(max_steps=3, grad_clip=1e6, scale_loss=1.0)
    assert all(r["grad_norm"] >= 0.0 for r in small), small
    assert not any(r["grad_clipped"] for r in small), "nothing should clip at grad_clip=1e6"
    # Large loss scale -> large grads -> clipping must be REPORTED, not just silently applied.
    big = _run(max_steps=3, grad_clip=1e-8, scale_loss=50.0)
    assert all(r["grad_clipped"] for r in big), big
    assert all(r["grad_norm"] > 1e-8 for r in big), "grad_norm must be the PRE-clip value"
    assert all("grad_norm_by_group" in r and r["grad_norm_by_group"] for r in big), big
    assert set(big[0]["grad_norm_by_group"]) == {"temporal", "depth"}, big[0]
    print("PASS  grad_norm is pre-clip, per group, and clipping is reported")


def check_non_finite_grad_is_fatal():
    """A nan/inf gradient must stop the run, not be stepped into the weights."""
    try:
        _run(max_steps=3, scale_loss=float("inf"))
    except AssertionError as e:
        assert "non-finite gradient norm" in str(e), f"wrong assertion fired: {e}"
        print("PASS  non-finite gradient norm raises instead of poisoning the weights")
        return
    raise SystemExit("FAIL: a non-finite gradient norm did not stop training")


def check_step_timing_present():
    rows = _run(max_steps=2)
    assert all("step_seconds" in r and r["step_seconds"] >= 0 for r in rows), rows
    print("PASS  step_seconds logged")


def _run_slow(*, slow_data=0.0, slow_fwd=0.0, max_steps=2, grad_accum=2, log_every=1, data_delays=None):
    """Same toy, with a known sleep injected into exactly one phase. ``data_delays``: ``{n: seconds}`` extra sleep
    on the n-th batch fetch (1-based)."""
    fetches = [0]
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 4)
    params = list(lin.parameters())
    opt = torch.optim.AdamW([{"params": params, "lr": 1e-3}])

    def batches():
        while True:
            fetches[0] += 1
            if slow_data:
                time.sleep(slow_data)
            if data_delays and fetches[0] in data_delays:
                time.sleep(data_delays[fetches[0]])
            yield torch.randn(2, 4)

    def loss_step(batch):
        if slow_fwd:
            time.sleep(slow_fwd)
        return lin(batch).pow(2).mean()

    out_dir = tempfile.mkdtemp()
    run_training(
        optimizer=opt,
        base_lrs=[1e-3],
        group_names=("temporal",),
        trainable_params=params,
        batch_iter=batches(),
        loss_step=loss_step,
        save_fn=lambda step, final: None,
        cfg=TrainConfig(
            max_steps=max_steps,
            grad_accum=grad_accum,
            warmup_steps=1,
            grad_clip=1.0,
            save_every=0,
            log_every=log_every,
        ),
        out_dir=out_dir,
        log=lambda m: None,
    )
    path = Path(out_dir) / "metrics.train.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_phase_timing_attributes_the_right_phase():
    """The phase split must name WHERE a slow step went, not just that it was slow.

    A step that is starved of data and one that is busy in the model are the same
    `step_seconds` and have opposite fixes, so the value of the split is entirely in
    the attribution being correct. Asserted BOTH ways -- a breakdown that dumped
    everything into one bucket would pass a one-sided test.
    """
    accum, nap = 2, 0.25  # large against scheduler noise: the bounds below hold under a loaded CPU (was 0.05)
    for phase, other, kw in (
        ("data_seconds", "fwd_bwd_seconds", {"slow_data": nap}),
        ("fwd_bwd_seconds", "data_seconds", {"slow_fwd": nap}),
    ):
        rows = _run_slow(grad_accum=accum, **kw)
        for r in rows:
            for k in ("data_seconds", "fwd_bwd_seconds", "metrics_seconds", "optim_seconds", "step_seconds_avg"):
                assert k in r, f"{k} missing from the record: {sorted(r)}"
            # The sleep happens once per micro-batch, so the loaded phase must carry ~accum*nap...
            assert r[phase] >= accum * nap * 0.8, (
                f"{phase} = {r[phase]:.3f}s did not absorb {accum}x{nap}s of injected delay"
            )
            # ...and the other phase must NOT. This is the half that makes it an attribution
            # test rather than a "something was slow" test.
            assert r[other] < accum * nap * 0.5, f"{other} = {r[other]:.3f}s absorbed delay injected into {phase}"
            # The phases must account for the step; anything unattributed is a gap in the split.
            parts = r["data_seconds"] + r["fwd_bwd_seconds"] + r["metrics_seconds"] + r["optim_seconds"]
            assert parts <= r["step_seconds"] + 1e-3, (
                f"phases sum to {parts:.3f}s > step_seconds {r['step_seconds']:.3f}s -- double counted"
            )
            assert parts >= 0.9 * r["step_seconds"], (
                f"phases sum to {parts:.3f}s of step_seconds {r['step_seconds']:.3f}s -- "
                f"{r['step_seconds'] - parts:.3f}s is unattributed"
            )
    print("PASS  phase timing attributes a slow phase to that phase and to no other")


def check_avg_step_time_is_not_the_sampled_step():
    """`step_seconds` is sampled on metrics steps, which are the expensive ones.

    Quoting it as throughput overstates the cost by whatever the diagnostics take, which is
    exactly the mistake `step_seconds_avg` exists to prevent. log_every=4: the record at step 8
    covers steps 5-8. A DELAY s sleep on the 6th batch fetch lands in a non-metrics step of
    that window (5, 6 or 7, whatever the prefetch), so the window average must carry DELAY / 4
    while the sampled step 8 carries none of it. Lower bounds on injected sleeps plus one
    generous upper bound (the sampled toy step under DELAY / 4), so CPU load cannot fail it;
    the old version asserted |avg - step| < step, which load broke and a single-step tracker
    passed.
    """
    delay, window = 1.0, 4

    def tracks_window(r) -> str:
        if r["step_seconds_avg"] < 0.9 * delay / window:
            return f"step_seconds_avg {r['step_seconds_avg']} lacks the {delay}s / {window} injected in its window"
        if r["step_seconds"] >= delay / window:
            return f"the sampled step took {r['step_seconds']}s: the delay leaked into it, the test cannot tell"
        return ""

    rows = _run_slow(max_steps=8, grad_accum=1, log_every=window, data_delays={6: delay})
    later = rows[-1]
    assert later["step"] == 8, rows
    assert tracks_window(later) == "", tracks_window(later)
    # CAN FAIL: a single-step tracker (avg = the sampled step) is caught by the same predicate
    assert "lacks" in tracks_window({**later, "step_seconds_avg": later["step_seconds"]})
    print("PASS  step_seconds_avg averages the window, not just the sampled step")


def _named_toy():
    """A toy module whose parameter names match the four real MODULE_BUCKETS prefixes.

    Names taken from a real trained LoRA checkpoint (a8-fast): ``text_linear.*``, ``linears.N.*``,
    ``depformer.layers.N.*`` / ``depformer_in.N.*``, ``transformer.layers.N.*``.
    """
    m = torch.nn.Module()
    # Deliberately UNEQUAL sizes (depformer ~8x the text head), mirroring the real checkpoint. With
    # four identical Linear(4, 4)s the raw and normalised numbers stay proportional and a guard on
    # the normalisation cannot fail.
    m.text_linear = torch.nn.Linear(16, 4)
    m.linears = torch.nn.ModuleList([torch.nn.Linear(16, 4)])
    m.depformer = torch.nn.Linear(16, 16)
    m.depformer_in = torch.nn.Linear(16, 16)
    m.transformer = torch.nn.Linear(4, 16)
    return m


def check_module_classification():
    """Every real checkpoint name must land in its intended bucket, and nothing in `other`."""
    real = [
        ("text_linear.lora_A.weight", "text_head"),
        ("linears.3.lora_B.weight", "audio_heads"),
        ("depformer.layers.2.self_attn.in_projs.0.lora_A.weight", "depformer"),
        ("depformer_in.1.lora_B.weight", "depformer"),
        ("transformer.layers.7.gating.linear_out.lora_A.weight", "temporal"),
    ]
    for name, want in real:
        got = classify_param(name)
        assert got == want, f"{name!r} -> {got!r}, expected {want!r}"
    # A renamed module must be REPORTED, not absorbed into a neighbour.
    assert classify_param("brand_new_stack.0.weight") == OTHER_BUCKET
    print("PASS  module classification covers the real checkpoint names; drift lands in `other`")


def _run_named(*, max_steps=4, aux=False, track_weight_delta=True):
    torch.manual_seed(0)
    m = _named_toy()
    named = [(n, p) for n, p in m.named_parameters()]
    params = [p for _, p in named]
    opt = torch.optim.AdamW([{"params": params, "lr": 1e-2}])

    def batches():
        while True:
            yield torch.randn(2, 4)

    def loss_step(batch):
        h = m.transformer(batch)
        h = m.depformer(m.depformer_in(h))
        loss = m.text_linear(h).pow(2).mean() + m.linears[0](h).pow(2).mean()
        if aux:
            return loss, {"text_loss": 1.25, "audio_loss": 0.5}
        return loss

    out_dir = tempfile.mkdtemp()
    run_training(
        optimizer=opt,
        base_lrs=[1e-2],
        group_names=("all",),
        trainable_params=params,
        named_trainable=named,
        batch_iter=batches(),
        loss_step=loss_step,
        save_fn=lambda step, final: None,
        cfg=TrainConfig(
            max_steps=max_steps,
            grad_accum=2,
            warmup_steps=1,
            grad_clip=1e6,
            save_every=0,
            log_every=1,
            track_weight_delta=track_weight_delta,
        ),
        out_dir=out_dir,
        log=lambda msg: None,
    )
    path = Path(out_dir) / "metrics.train.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_per_module_norms():
    rows = _run_named()
    want = {"text_head", "audio_heads", "depformer", "temporal"}
    for r in rows:
        g = r["grad_norm_by_module"]
        assert set(g) == want, f"buckets {set(g)} != {want}"
        assert all(v > 0 for v in g.values()), g
    print("PASS  grad_norm_by_module reports all four stacks separately")


def check_weight_delta_grows():
    rows = _run_named(max_steps=5)
    d0 = rows[0]["weight_delta_by_module"]
    dN = rows[-1]["weight_delta_by_module"]
    assert set(d0) == set(dN), (d0, dN)
    # The whole point: the delta is measured from theta_0, so it must GROW as training moves.
    for b in d0:
        assert dN[b] > d0[b], f"{b}: delta did not grow ({d0[b]} -> {dN[b]})"
    assert rows[0]["weight_delta_baseline_step"] == 0
    # And it must be separable from the gradient norm -- a stack can be pushed hard and not move.
    assert rows[-1]["grad_norm_by_module"].keys() == dN.keys()
    print("PASS  weight_delta_by_module grows from the theta_0 baseline, per stack")


def check_weight_delta_can_be_disabled():
    rows = _run_named(track_weight_delta=False)
    assert all(r["weight_delta_by_module"] is None for r in rows), rows[0]
    assert all(r["grad_norm_by_module"] for r in rows), "grad norms must survive the opt-out"
    print("PASS  track_weight_delta=False drops the snapshot but keeps grad norms")


def check_loss_components_merged():
    """loss_step may return (loss, aux); aux must reach the record, averaged over microbatches."""
    rows = _run_named(aux=True)
    for r in rows:
        assert abs(r["text_loss"] - 1.25) < 1e-9, r
        assert abs(r["audio_loss"] - 0.5) < 1e-9, r
    # Backward compatibility: a bare-scalar loss_step must still work and simply add no keys.
    plain = _run_named(aux=False)
    assert "text_loss" not in plain[0], plain[0]
    print("PASS  loss components merged into every log row; scalar loss_step still supported")


def check_raw_norms_are_not_comparable_across_buckets():
    """Re-introduce the 2026-08-05 misreading and assert the normalised form removes it.

    Reading raw per-module numbers side by side (text_head 0.059 vs depformer 0.86) looked like the
    text head was frozen while the trunk rewrote itself. It was not a finding: an L2 norm is a sum
    over a bucket, so it scales with sqrt(parameter count), and the depformer simply holds far more
    weights. Two buckets moving IDENTICALLY per weight must read as identical.
    """
    numel = {"text_head": 1_000, "depformer": 25_000}
    per_weight = 0.01
    raw = {b: per_weight * math.sqrt(n) for b, n in numel.items()}
    # The wrong inference the raw numbers invite:
    assert abs(raw["depformer"] / raw["text_head"] - 5.0) < 1e-9, raw
    # ...and what the normalised form says instead: same motion.
    rms = _rms(raw, numel)
    assert abs(rms["text_head"] - per_weight) < 1e-12, rms
    assert abs(rms["depformer"] - per_weight) < 1e-12, rms
    # A bucket with no parameters must not divide by zero.
    assert _rms({"gone": 1.0}, {"gone": 0}) == {"gone": 0.0}
    print("PASS  raw norms scale with bucket size; the RMS form makes stacks comparable")


def check_relative_delta_marks_a_zero_baseline_unmeasurable():
    """LoRA initialises B to zero, so ||theta_0|| == 0 is a real case, not a degenerate one."""
    rel = _relative({"a": 2.0, "b": 1.0}, {"a": 4.0, "b": 0.0})
    assert rel["a"] == 0.5, rel
    assert rel["b"] is None, "a zero baseline must be marked unmeasurable, never an inf"
    print("PASS  relative weight delta reports None (not inf) where theta_0 has no scale")


def check_normalised_metrics_are_consistent_with_the_raw_ones():
    """Drive the REAL loop and check the emitted pairs agree, bucket by bucket, row by row."""
    rows = _run_named(max_steps=4)
    counts = rows[0]["module_numel"]
    assert counts and set(counts) == {"text_head", "audio_heads", "depformer", "temporal"}, counts
    # The toy's real shapes: Linear(16, 4) -> 68 weights+bias; depformer is two Linear(16, 16).
    assert counts["text_head"] == 68 and counts["depformer"] == 544, counts
    assert counts["depformer"] > counts["text_head"], "the guard needs unequal buckets to bite"
    for r in rows:
        for bucket, raw in r["grad_norm_by_module"].items():
            want = raw / math.sqrt(counts[bucket])
            assert abs(r["grad_rms_by_module"][bucket] - want) < 1e-9, (bucket, r)
        for bucket, rel in r["weight_delta_rel_by_module"].items():
            assert rel is None or rel >= 0.0, (bucket, rel)
        assert set(r["grad_rms_by_group"]) == set(r["grad_norm_by_group"]), r
    # And the property that motivated all of it: the ORDER of stacks can differ between the raw and
    # the normalised view, so a reader really cannot substitute one for the other.
    last = rows[-1]
    by_raw = sorted(last["grad_norm_by_module"], key=last["grad_norm_by_module"].get)
    by_rms = sorted(last["grad_rms_by_module"], key=last["grad_rms_by_module"].get)
    assert by_raw != by_rms or counts["text_head"] == counts["depformer"], (
        f"raw order {by_raw} == rms order {by_rms}; the toy no longer exercises the difference"
    )
    print("PASS  grad_rms == raw / sqrt(numel) per bucket, and the two orderings really differ")


if __name__ == "__main__":
    check_lr_is_logged()
    check_grad_norm_and_clipping()
    check_non_finite_grad_is_fatal()
    check_step_timing_present()
    check_phase_timing_attributes_the_right_phase()
    check_avg_step_time_is_not_the_sampled_step()
    check_module_classification()
    check_per_module_norms()
    check_weight_delta_grows()
    check_weight_delta_can_be_disabled()
    check_loss_components_merged()
    check_raw_norms_are_not_comparable_across_buckets()
    check_relative_delta_marks_a_zero_baseline_unmeasurable()
    check_normalised_metrics_are_consistent_with_the_raw_ones()
    print("ALL PASS")

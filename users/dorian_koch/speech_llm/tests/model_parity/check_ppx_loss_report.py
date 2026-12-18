"""Guard: PersonaPlex ``LMGen(report_loss=True)`` (``personaplex.models.lm.create_loss_report``).

WHY. Until 2026-12-18 ``create_loss_report`` overwrote ``target`` with one codebook's 1-D slice inside its audio loop,
so the second codebook indexed a 1-D tensor: every ``report_loss`` step raised an ``IndexError``.

On the tiny random PersonaPlex LM of ``check_ppx_rollout_parity`` (real LMModel + LMGen, float64, CPU, greedy):

  1. RUNS. 12 ``LMGen.step`` calls of a ``report_loss`` LMGen: every step after the first returns a report with
     ``losses`` / ``ranks_of_forced`` ``[1, dep_q + 1]``.
  2. MATCHES. A ``return_logits`` LMGen on a copy of the same LM, fed the same frames, gives the same codes; on every
     step both return codes for, each codebook's reported loss equals the cross-entropy of that step's logits against
     the reported ``forced_tokens`` (initial tokens ignored; NaN where all are ignored), and each rank equals the
     forced token's place in the logits sorted descending. At least one audio loss is finite (not vacuous).
  3. EDGES (``create_loss_report`` called directly): float16 text logits [65504, -65504], target 1: the loss is the
     finite 131008 (half-precision CE overflows to inf); audio logits [0, -200, -150], target 2: rank 1 (sorting
     the softmax ties tokens 1 and 2 at probability 0).

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/model_parity/check_ppx_loss_report.py [--mutant M]'

CAN FAIL: the pre-fix code (1 fails: IndexError at the first report step), ``--mutant shift`` (codebook k scored
against codebook k - 1's target: 2 fails), ``half`` (no float32 promotion: 3 fails), ``softmax_rank`` (ranks from
the sorted softmax: 3 fails).
"""

import argparse
import contextlib
import copy
import os
import sys
import types

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.join(os.getcwd(), "recipe", "speech_llm", "full_duplex"))

import torch

from i6_experiments.users.dorian_koch.speech_llm.tests._guardlib import source_mutant
from moshi_family.personaplex.engine import _leave_streaming
from moshi_family.personaplex.models import lm as lm_mod
from moshi_family.rl.tests.trainer import check_ppx_rollout_parity as par

MUTANTS = {
    "shift": ("target[:, k + 1, 0]", "target[:, k, 0]"),
    "half": ("logits = logits.float()", "logits = logits"),
    "softmax_rank": ("torch.argsort(logits,", "torch.argsort(torch.softmax(logits, dim=-1),"),
}


def gen(lm: lm_mod.LMModel, **kw) -> lm_mod.LMGen:
    g = lm_mod.LMGen(lm, device="cpu", use_sampling=False, sample_rate=par.SR, frame_rate=par.FR, **kw)
    g.streaming_forever(1)
    return g


def ref_loss(logits: torch.Tensor, target: torch.Tensor, initial: int) -> torch.Tensor:
    """Cross-entropy of ``logits`` ``[B, card]`` against ``target`` ``[B]``, ``initial`` ignored (NaN if all are)."""
    keep = target != initial
    if not keep.any():
        return torch.tensor(float("nan"))
    return torch.nn.functional.cross_entropy(logits[keep], target[keep])


def ref_rank(logits: torch.Tensor, token: int) -> int:
    return int((torch.argsort(logits, descending=True) == token).nonzero().item())


def edges() -> list[str]:
    """Check 3: one row, text + one audio codebook, through ``create_loss_report`` directly."""
    lm = types.SimpleNamespace(dep_q=1, zero_token_id=-1, text_initial_token_id=99, initial_token_id=99)
    text = torch.tensor([65504.0, -65504.0], dtype=torch.float16).view(1, 1, 1, 2)
    audio = torch.tensor([0.0, -200.0, -150.0], dtype=torch.float32).view(1, 1, 3)
    r = lm_mod.create_loss_report(
        state_cache=torch.zeros(1, 2, 1, dtype=torch.long), lm_model=lm, text_logits=text, audio_logits=audio,
        target=torch.tensor([[[1], [2]]]), sampled_text_token=torch.tensor([0]),
        sampled_audio_tokens=torch.tensor([[0]]), target_position=0,
    )  # fmt: skip
    loss, rank = float(r["losses"][0, 0]), int(r["ranks_of_forced"][0, 1])
    ok = abs(loss - 131008.0) < 1.0 and rank == 1
    print(f"[{'ok' if ok else 'FAIL'}] 3 edges: float16 text loss {loss} (want 131008), audio rank {rank} (want 1)")
    return [] if ok else ["edges"]


def run() -> list[str]:
    STEPS = 12
    fails = edges()
    torch.manual_seed(0)
    model = par.make_model(greedy=True)
    _leave_streaming(model.lm_gen)  # its LM for two fresh LMGens
    base = model.lm_gen.lm_model
    rep, ref = gen(copy.deepcopy(base), report_loss=True), gen(copy.deepcopy(base), return_logits=True)
    rng = torch.Generator().manual_seed(3)
    frames = [torch.randint(0, 100, (1, 8, 1), generator=rng) for _ in range(STEPS)]
    reports, refs = [], []
    try:
        with torch.no_grad():
            for f in frames:
                reports.append(rep.step(f.clone()))
                refs.append(ref.step(f.clone()))
    except Exception as e:  # noqa: BLE001  (any crash of a report step is check 1's failure)
        print(f"[FAIL] 1 runs: step {len(reports)} raised {type(e).__name__}: {e}")
        return ["runs"]
    K = base.dep_q + 1
    got = [r[1] for r in reports if r[1] is not None]  # the first step (nothing to predict yet) returns none
    shapes = len(got) >= STEPS - 1 and all(
        r["losses"].shape == (1, K) and r["ranks_of_forced"].shape == (1, K) for r in got
    )
    print(f"[{'ok' if shapes else 'FAIL'}] 1 runs: {len(got)} of {STEPS} steps reported, losses / ranks [1, {K}]")
    fails += [] if shapes else ["runs"]

    compared, finite_audio, bad = 0, 0, []
    for i, ((out_a, report), (out_b, logits)) in enumerate(zip(reports, refs)):
        if out_b is None or report is None:
            continue
        if not torch.equal(out_a, out_b):
            bad.append(f"step {i}: codes differ")
            continue
        text_logits, audio_logits = logits
        forced = report["forced_tokens"][:, :, 0]
        rows = [(text_logits.reshape(1, -1), forced[:, 0], base.text_initial_token_id)]
        rows += [(audio_logits[:, k], forced[:, k + 1], base.initial_token_id) for k in range(base.dep_q)]
        for c, (lg, tgt, init) in enumerate(rows):
            want, got = ref_loss(lg, tgt, init), report["losses"][0, c]
            if not torch.allclose(got, want.to(got.dtype), equal_nan=True, atol=1e-6):
                bad.append(f"step {i} codebook {c}: loss {got.item():.6f} vs {want.item():.6f}")
            if int(report["ranks_of_forced"][0, c]) != ref_rank(lg[0], int(tgt[0])):
                bad.append(f"step {i} codebook {c}: rank")
            finite_audio += c > 0 and bool(torch.isfinite(want))
        compared += 1
    ok = compared > 0 and finite_audio > 0 and not bad
    print(f"[{'ok' if ok else 'FAIL'}] 2 matches: {compared} steps compared, {finite_audio} finite audio losses"
          f"{'; ' + '; '.join(bad[:4]) if bad else ''}")  # fmt: skip
    return fails + ([] if ok else ["matches"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    a = ap.parse_args()
    ctx = source_mutant(lm_mod, "create_loss_report", *MUTANTS[a.mutant]) if a.mutant else contextlib.nullcontext()
    with ctx:
        fails = run()
    print("FAIL: " + ", ".join(fails) if fails else "ALL PASS")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

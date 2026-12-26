"""Guard: the three-way mix's "a primary item in every batch" check covers the WHOLE schedule, not a prefix.

WHY. ``_check_aux_mix`` used to scan only the first 100 batches of the knowledge + aux schedule. At batch 2, share 0.5,
aux_share 0.002 the first batch with an aux item is batch 249, and it has no slot for a primary item: the scan passed
and the loader died at batch 249 of training (``stratified_mix3_loader``'s assert) instead of refusing the config up
front. Both strata follow ``stratified_share_count``'s schedule, which is periodic and peaks in the last batch of every
period (``stratified_share_period``), so the check now evaluates that one batch. Setup venv, CPU, ~10 s (setup root):
  1. CRASH IS REAL. The real ``stratified_mix3_loader`` at batch 2, 0.5 + 0.002 runs batches 0..248 and fails at
     batch 249.
  2. REFUSED UP FRONT. The real caller, ``build_knowledge_mix_loader`` (real corpora, as ``check_aux_mix``), raises a
     ValueError naming "no primary item" on its first ``next()``, before any batch. CAN FAIL: the 100-batch scan
     yields a batch here.
  3. EXACT. For every batch size 1..12 and every pair of shares on a 0.05 grid plus 0.002 / 0.004 / 0.125 / 0.35
     (share + aux_share < 1), the check refuses exactly the configs where some batch of one full common period
     (the lcm of the exact denominators of share*B and aux_share*B, scanned batch by batch) holds no primary item;
     and the period is one: the counts repeat after it.
  4. IN USE. The one config the graph trains (share 0.3, aux_share 0.35, batch 8) passes.
"""

import math
import os
import sys
from fractions import Fraction
from itertools import repeat

SETUP = os.getcwd()
sys.path.insert(0, os.path.join(SETUP, "recipe"))
sys.path.insert(0, os.path.join(SETUP, "recipe"))

import torch  # noqa: E402

from speech_llm.full_duplex.internal_models.personaplex import train_data as td  # noqa: E402
from speech_llm.full_duplex.moshi_family.training.train_data_common import stratified_share_count  # noqa: E402

P4, P3, V6 = "output/persona_v4/p1_data", "output/persona_v3/p1_data", "output/persona_knowledge/v6_codes"
FAILS = []
OFF = {
    "train_censor": False,
    "train_row_weights": None,
    "aux_row_weights": None,
    "train_word_spans": None,
    "aux_word_spans": None,
}


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def refused(share, aux_share, batch_size) -> bool:
    try:
        td._check_aux_mix(share, aux_share, batch_size, **OFF)
    except ValueError:
        return True
    return False


# ---- 1: the crash the old scan let through -------------------------------------------------------------------------
item = (torch.zeros(17, 4, dtype=torch.long), torch.ones(4, dtype=torch.bool))  # (codes, loss_mask)
loader = td.stratified_mix3_loader(repeat(item), repeat(item), repeat(item), batch_size=2, share=0.5, aux_share=0.002)
crashed_at = why = None
for i in range(300):
    try:
        next(loader)
    except AssertionError as e:
        crashed_at, why = i, e
        break
check(
    "[1] stratified_mix3_loader at batch 2, 0.5 + 0.002 fails at batch 249",
    crashed_at == 249,
    f"at {crashed_at}: {why!r}",
)

# ---- 2: the real caller refuses it before any batch ----------------------------------------------------------------
try:
    next(
        td.build_knowledge_mix_loader(
            P4,
            V6,
            None,  # the refusal comes before the tokenizer is used
            batch_size=2,
            share=0.5,
            seed=0,
            system_prompt_key="context",
            voice_codes_key="voice_codes",
            aux_path=P3,
            aux_share=0.002,
        )
    )
    check("[2] build_knowledge_mix_loader refuses batch 2, 0.5 + 0.002 up front", False, "it yielded a batch")
except Exception as e:  # anything but the refusal (here: the None tokenizer) = it got past the mix check
    check(
        "[2] build_knowledge_mix_loader refuses batch 2, 0.5 + 0.002 up front",
        isinstance(e, ValueError) and "no primary item" in str(e),
        f"{type(e).__name__}: {e}",
    )

# ---- 3: exact over one full period ---------------------------------------------------------------------------------
grid = sorted({round(0.05 * j, 2) for j in range(1, 20)} | {0.002, 0.004, 0.125, 0.35})
n_cases = n_refused = 0
bad = []
for b in range(1, 13):
    for s in grid:
        for a in grid:
            if s + a >= 1.0:
                continue
            period = math.lcm((Fraction(str(s)) * b).denominator, (Fraction(str(a)) * b).denominator)
            ks = [stratified_share_count(s, b, i) for i in range(2 * period)]
            as_ = [stratified_share_count(a, b, i) for i in range(2 * period)]
            if ks[:period] != ks[period:] or as_[:period] != as_[period:]:
                bad.append((b, s, a, "not periodic"))
            starved = any(ks[i] + as_[i] >= b for i in range(period))
            n_cases += 1
            n_refused += starved
            if refused(s, a, b) != starved:
                bad.append((b, s, a, starved))
check(
    "[3] refused exactly when a batch of the full period has no primary item",
    not bad,
    f"{n_cases} configs, {n_refused} starved; mismatches {bad[:5]}",
)

# ---- 4: the config in use ------------------------------------------------------------------------------------------
check("[4] share 0.3 + aux_share 0.35 at batch 8 passes", not refused(0.3, 0.35, 8))
print("ALL PASS" if not FAILS else f"FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)

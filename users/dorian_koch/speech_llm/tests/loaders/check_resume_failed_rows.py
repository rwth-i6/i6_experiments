"""Guard: a per-item data stream resumed after a row that failed to build is the uninterrupted stream (audit
2026-11-30).

``row_item_stream`` skips a row whose build raises; the caller resumes with ``skip_items`` = items TAKEN (steps x
batch), while a per-item stream sought POSITION ``skip_items``. After ``f`` failures before the resume point the
resumed stream re-yielded ``f`` items and every later item had another item's row and draws. ``failed_rows_log``
(``FailedRowLedger``, opted in by ``resume_failed_rows``) keeps the failed positions in the run dir.

  1. THE REAL CALLER. ``haru.finetune_launcher.micro_batches`` -> ``sft_data.mixed_items`` -> ``row_item_stream`` on two
     fake corpora with failing rows, ``item_rng="per_item_rank"``: a run "killed" after S micro-batches (its producer
     read ahead) and resumed at ``skip_batches=S`` with the ledger yields exactly the fresh stream's micro-batches
     S, S+1, ... (rows and draws), across an epoch boundary too. CAN FAIL: the same resume without the ledger (every
     run before) differs from the fresh stream.
  2. LEDGER. A position recorded failed that later builds is no longer counted; a stream without failures writes no
     file; with ``item_rng="stream"`` (allowed since 2026-12-07: its draws restart on a resume, its rows need not) a
     resume with the ledger has the fresh stream's rows.
  3. GATE. ``item_rng_hparams``: POLICY_2026_11_27 unchanged, POLICY_LATEST adds ``resume_failed_rows``; the Haru
     renderer renders the POLICY_LATEST keys (it refused ``per_item_rank`` before); ``HaruIsftAnchor``'s default
     hashes nothing.

Setup venv, CPU, seconds::

    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loaders/check_resume_failed_rows.py
"""

import os
import sys
import tempfile
from dataclasses import dataclass

SETUP = os.getcwd()
sys.path.insert(0, os.path.join(SETUP, "recipe"))
sys.path.insert(0, os.path.join(SETUP, "recipe", "sisyphus"))
sys.path.insert(0, os.path.join(SETUP, "recipe"))
sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib
from _guardlib import FakePath  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import speech_llm.full_duplex.moshi_family.training.train_data_common as tdc  # noqa: E402
from speech_llm.full_duplex.internal_models.haru.finetune_launcher import micro_batches  # noqa: E402

FAILS: list = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


@dataclass(frozen=True)
class Item:
    corpus: int
    row: int
    draw: float
    length: int = 5


class Table:
    def __init__(self, n):
        self.num_rows, self.column_names = n, ["x"]


class Build:
    """A corpus: row ``r`` builds ``Item(k, r, rng draw)``; rows in ``bad`` raise (a row that cannot be built)."""

    def __init__(self, k, n, bad):
        self.k, self.table, self.bad = k, Table(n), set(bad)

    def __call__(self, row, rng):
        draw = float(rng.random())  # drawn before the failure, as a real build draws its augmentation first
        if row in self.bad:
            raise ValueError(f"row {row} is broken")
        return Item(self.k, row, draw)


BUILDS = [Build(0, 97, {5, 17, 40, 88}), Build(1, 61, {3, 30})]
WEIGHTS, ROWS = [0.6, 0.4], [None, None]
MB = 2


def stream(skip=0, log=None, n=10):
    """``n`` micro-batches of the launcher's stream (item tuples only)."""
    it = micro_batches(BUILDS, WEIGHTS, ROWS, seed=7, micro_batch=MB, skip_batches=skip, readahead=0,
                       item_rng="per_item_rank", failed_rows_log=log)  # fmt: skip
    return [tuple(part) for part, _real in (next(it) for _ in range(n))]


def main() -> int:
    tdc.logger.disabled = True  # the skipped rows' warnings
    fresh = stream(n=200)  # 400 items: > 2 epochs of corpus 1 (61 rows), > 2 of corpus 0 (97)
    for S in (40, 130):
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "loader_failed_rows")
            stream(log=log, n=S + 6)  # the killed run: consumed S, its producer read 6 ahead
            n_failed = sum(len(tdc.FailedRowLedger(f"{log}.c{k}.rank0").failed) for k in range(len(BUILDS)))
            resumed = stream(skip=S, log=log, n=40)
            check(
                resumed == fresh[S : S + 40],
                f"1 resume at {S} micro-batches with the ledger == the fresh stream ({n_failed} failed rows logged)",
            )
        old = stream(skip=S, log=None, n=40)
        same = sum(a == b for a, b in zip(old, fresh[S : S + 40]))
        check(old != fresh[S : S + 40], f"1 CAN FAIL: the resume at {S} without it (before) differs ({same}/40 equal)")

    # 2. ledger semantics
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "l")
        led = tdc.FailedRowLedger(p)
        led.record(3, True)
        led.record(9, True)
        led.record(3, False)  # transient: builds on the retry
        check(tdc.FailedRowLedger(p).failed == {9}, "2a a failed row that builds later is no longer counted")
        check(tdc.FailedRowLedger(p).position_of(9) == 10 and tdc.FailedRowLedger(p).position_of(8) == 8,
              "2b position_of: the k-th yielded item's position")  # fmt: skip
        good = [Build(0, 20, set())]
        it = tdc.row_item_stream(
            good[0].table, good[0], seed=1, item_rng="per_item", failed_rows_log=os.path.join(td, "g")
        )
        [next(it) for _ in range(30)]
        check(not os.path.exists(os.path.join(td, "g.rank0")), "2c a stream without failures writes no file")
        b0, s_log = BUILDS[0], os.path.join(td, "s")

        def rows(skip, n, log):
            it = tdc.row_item_stream(b0.table, b0, seed=1, skip_items=skip, failed_rows_log=log)
            return [next(it).row for _ in range(n)]

        rows(0, 150 + 5, s_log)  # killed after 150 items (> 1 epoch), 5 read ahead
        check(rows(150, 40, s_log) == rows(0, 190, None)[150:],
              "2d item_rng='stream' with the ledger: the resumed rows == the fresh stream's")  # fmt: skip

    # 3. the gate
    from speech_llm.full_duplex.sis_recipe.doriank.policies import POLICY_2026_11_27, POLICY_LATEST, item_rng_hparams

    check(item_rng_hparams(POLICY_2026_11_27) == {"item_rng": "per_item_rank"},
          "3a an arm declared at 2026-11-27 keeps its keys (hash unchanged)")  # fmt: skip
    hp_new = item_rng_hparams(POLICY_LATEST)
    check(hp_new == {"item_rng": "per_item_rank", "resume_failed_rows": True}, f"3b POLICY_LATEST: {hp_new}")
    from i6_experiments.users.dorian_koch.speech_llm.finetune import HARU_LIB_ADAPTER

    class Job:
        train_data, eval_data, out_rundir, seed, lora_rank, adapter = (
            FakePath("/c"), None, FakePath("/r"), 0, 16, HARU_LIB_ADAPTER
        )

    Job.hparams = {"voice_dir": FakePath("/v"), "lr": 1e-5, "warmup_steps": 10, "grad_accum": 2, "audio_weight": 1.0,
                   "text_pad_weight": 0.3, "text_segment_gap": 0.2, "text_at": "start", "text_offset": -1,
                   "lead_in_frames": 4, "max_s": 60.0, "save_every": 100, **hp_new}  # fmt: skip
    cfg = yaml.safe_load(HARU_LIB_ADAPTER.render_config(Job(), 8, 10))
    check(cfg.get("resume_failed_rows") is True and cfg.get("item_rng") == "per_item_rank",
          "3c the Haru renderer renders POLICY_LATEST's stream keys")  # fmt: skip
    from speech_llm.full_duplex.common.rl_spec.components import HaruIsftAnchor

    a = HaruIsftAnchor(cells=("/c",), weights=(1.0,), voice_dir="/v", weight=0.1)
    check(
        "resume_failed_rows" not in a.hash_dict()
        and "resume_failed_rows" in a.replace(resume_failed_rows=True).hash_dict(),
        "3d HaruIsftAnchor: the default hashes nothing, the opt-in does",
    )
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL")
    return 1 if FAILS else 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())

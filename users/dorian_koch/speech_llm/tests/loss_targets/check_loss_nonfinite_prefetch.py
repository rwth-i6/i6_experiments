"""Guard: two silent-failure paths in ``moshi_family/training/train_data_common.py``.

  1. NON-FINITE LOGITS. ``duplex_ce_loss`` raises when a text or audio logit at a VALID position is NaN or inf, and
     still accepts the NaN that ``forward`` puts at invalid positions (finite loss). CAN FAIL: without the check the
     same NaN raises nothing (a NaN loss; before 1e's fix ``nan_to_num`` made it a finite one).
     1e: +inf / -inf at INVALID text and audio positions give the loss of the same batch with finite logits there,
     bit for bit (``nan_to_num`` made them +-3.4e38: CE inf, x 0 weight = NaN); CAN FAIL (1f): the ``nan_to_num``
     line restored gives NaN.
     1g: ``user_semantic_weight`` on an assistant-only audio target (dep_q 8 of a two-stream 8 + 8 target) raises (it
     weighted the assistant's codebook 4); dep_q 16 keeps it on the user's codebook 8. CAN FAIL (1h): the old even-dep_q
     test accepts dep_q 8.
  2. PREFETCH SHUTDOWN. Closing the ``prefetch_batches`` iterator stops and joins its producer thread and closes the
     source; the stream is the serial one, item for item, and a producer exception reaches the consumer. CAN FAIL: the
     version before 2026-11-27 leaves the producer running after the close.
  3. PREFETCH SHUTDOWN, the cases the 2026-11-27 generator missed (audit 2026-11-30): a consumer that never took an
     item, then dropped or closed (the Haru anchor builds its iterator at start-up), and interpreter exit with a live
     iterator, taken from or not (subprocess: the source must be closed and no producer alive in a late ``atexit``).
     CAN FAIL: the generator version (speech_llm ``PRE_SHUTDOWN``) leaves the producer running and never closes the
     source in every one of these cases.

Setup venv, CPU, seconds::

    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loss_targets/check_loss_nonfinite_prefetch.py
"""

import importlib.util
import os
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

SETUP = os.getcwd()
sys.path.insert(0, os.path.join(SETUP, "recipe"))

import torch  # noqa: E402

import speech_llm.full_duplex.moshi_family.training.train_data_common as tdc  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib
from _guardlib import source_mutant  # noqa: E402

FAILS: list = []
#: the speech_llm commit before the prefetch shutdown fix (the CAN-FAIL reference)
PRE_FIX = "d32274655e"
#: the speech_llm commit before ``PrefetchIterator`` (the generator with stop + join in its ``finally``)
PRE_SHUTDOWN = "d9fa52c3"

#: a child interpreter: a live prefetch iterator over a slow source at exit -> prints what a late atexit hook sees
EXIT_CHILD = r"""
import atexit, os, sys, threading, time
closed = []
# registered BEFORE the module under test is imported, so it runs AFTER the module's own hooks (atexit is LIFO)
atexit.register(lambda: print("EXIT alive=%d closed=%d" % (
    sum(t.name == "prefetch" and t.is_alive() for t in threading.enumerate()), len(closed)), flush=True))
sys.path.insert(0, sys.argv[1])
import importlib.util
pkg = sys.argv[4]  # the package the file lives in (it moved: relative imports need the right one)
importlib.import_module(pkg)
spec = importlib.util.spec_from_file_location(pkg + ".tdc_under_test", sys.argv[2])
tdc = importlib.util.module_from_spec(spec); sys.modules[spec.name] = tdc; spec.loader.exec_module(tdc)
def src():
    try:
        while True:
            time.sleep(0.02)
            yield 1
    finally:
        closed.append(True)
G = tdc.prefetch_batches(src(), depth=2)
if sys.argv[3] == "started":
    next(G)
time.sleep(0.2)
"""


def check(ok: bool, what: str) -> None:
    """Print PASS/FAIL and remember failures."""
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def fixture(b=2, t=6, v=11, k=3, card=7):
    """(out, codes, loss_mask): random logits, all positions valid except text/audio frame 0 (NaN there)."""
    g = torch.Generator().manual_seed(0)
    text_logits = torch.randn(b, 1, t, v, generator=g)
    logits = torch.randn(b, k, t, card, generator=g)
    text_mask = torch.ones(b, 1, t, dtype=torch.bool)
    mask = torch.ones(b, k, t, dtype=torch.bool)
    text_mask[:, :, 0] = False
    mask[:, :, 0] = False
    text_logits[:, :, 0] = float("nan")
    logits[:, :, 0] = float("nan")
    codes = torch.randint(0, card, (b, tdc.AUDIO_OFFSET + k, t), generator=g)
    out = SimpleNamespace(text_logits=text_logits, text_mask=text_mask, logits=logits, mask=mask)
    return out, codes, torch.ones(b, t, dtype=torch.bool), k


def loss(out, codes, lm, k):
    weights = tdc.CeWeights(other_audio_weight=1.0, text_pad_weight=1.0)
    return tdc.duplex_ce_loss(out, codes, lm, dep_q=k, weights=weights)


def raises(fn) -> str:
    try:
        fn()
    except RuntimeError as e:
        return str(e)
    return ""


def check_invalid_inf() -> None:
    """1e/1f: +-inf at invalid positions through the real ``duplex_ce_loss`` == finite logits there."""
    g = torch.Generator().manual_seed(1)

    def loss_with(fill):
        out, codes, lm, k = fixture()
        out.text_logits[:, :, 0] = fill(out.text_logits[:, :, 0])
        out.logits[:, :, 0] = fill(out.logits[:, :, 0])
        return loss(out, codes, lm, k)

    ref = loss_with(lambda x: torch.randn(x.shape, generator=g) * 50)  # finite, large, at the invalid frame 0

    def inf_at_invalid(x):
        x = x.clone()
        x[..., 0], x[..., 1] = float("inf"), float("-inf")
        return x

    got = loss_with(inf_at_invalid)
    what = f"1e +-inf at invalid positions: the all-finite loss bit for bit ({float(got):.6f} vs {float(ref):.6f})"
    check(bool(torch.isfinite(got)) and torch.equal(got, ref), what)
    # ``_token_ce`` runs the CE over the valid positions only; one that also runs it over the invalid ones meets the
    # +-inf logits there (inf - inf = NaN in the log-sum-exp), and the masks' zero times that NaN stays NaN
    anchor = "flat_v = valid.to(logits.device).reshape(-1)"
    with source_mutant(tdc, "_token_ce", anchor, "flat_v = torch.ones_like(valid.to(logits.device).reshape(-1))"):
        old = loss_with(inf_at_invalid)
    check(bool(torch.isnan(old)), f"1f CAN FAIL: the CE over the invalid +-inf positions too gives {float(old)}")


def check_user_semantic_dep_q() -> None:
    """1g/1h: ``user_semantic_weight`` needs dep_q = both streams' codebooks."""
    g = torch.Generator().manual_seed(2)
    b, t, per_stream, card = 2, 5, 8, 7
    codes = torch.randint(0, card, (b, tdc.AUDIO_OFFSET + 2 * per_stream, t), generator=g)
    weights = tdc.CeWeights(other_audio_weight=0.02, text_pad_weight=0.3, user_semantic_weight=1.0)

    def run(dep_q):
        out = SimpleNamespace(text_logits=torch.randn(b, 1, t, 11, generator=g),
                              text_mask=torch.ones(b, 1, t, dtype=torch.bool),
                              logits=torch.randn(b, dep_q, t, card, generator=g),
                              mask=torch.ones(b, dep_q, t, dtype=torch.bool))  # fmt: skip
        return tdc.duplex_ce_loss(out, codes, torch.ones(b, t, dtype=torch.bool), dep_q=dep_q, weights=weights)

    def refused():
        try:
            run(per_stream)
        except ValueError as e:
            return str(e)
        return ""

    msg = refused()
    what = f"1g user_semantic_weight on an assistant-only target (dep_q 8) raises ({msg!r}); dep_q 16 trains"
    check("dep_q=8" in msg and bool(torch.isfinite(run(2 * per_stream))), what)
    with source_mutant(tdc, "_audio_weight", "if dep_q != 2 * n_asst:", "if dep_q % 2 or dep_q < 2:"):
        old = refused()
    check(old == "", "1h CAN FAIL: the even-dep_q test accepts dep_q 8 (user weight on assistant codebook 4)")


def prefetch_threads():
    return [th for th in threading.enumerate() if th.name == "prefetch" and th.is_alive()]


def wait_gone(timeout=5.0) -> bool:
    t0 = time.time()
    while prefetch_threads() and time.time() - t0 < timeout:
        time.sleep(0.05)
    return not prefetch_threads()


def counting(closed: list):
    """An endless source that records being closed."""
    i = 0
    try:
        while True:
            yield i
            i += 1
    finally:
        closed.append(True)


def old_module(commit: str, td: str, name: str):
    """(module, path) of ``train_data_common.py`` at speech_llm ``commit``."""
    rel = "full_duplex/moshi_family/train_data_common.py"
    repo = os.path.join(SETUP, "recipe", "speech_llm")
    src = subprocess.run(
        ["git", "-C", repo, "show", f"{commit}:./{rel}"], capture_output=True, text=True, check=True
    ).stdout
    path = os.path.join(td, f"{name}.py")
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(f"moshi_family.{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod, path


def shutdown_cases(mod, path: str, pkg: str = "speech_llm.full_duplex.moshi_family.training") -> dict:
    """{case: True when the producer was stopped and joined and the source closed} for ``mod.prefetch_batches``. An
    old version leaks its producers into this process: run it after the current one."""
    import gc

    out = {}
    for case in ("unstarted_dropped", "unstarted_closed"):
        closed: list = []
        before = set(prefetch_threads())  # 2d's old producer is still running: watch only this case's
        it = mod.prefetch_batches(counting(closed), depth=2)
        time.sleep(0.2)
        mine = [th for th in prefetch_threads() if th not in before]
        if case == "unstarted_closed":
            it.close()
        del it
        gc.collect()
        t0 = time.time()
        while any(th.is_alive() for th in mine) and time.time() - t0 < 2.0:
            time.sleep(0.05)
        out[case] = len(mine) == 1 and not mine[0].is_alive() and closed == [True]
    for case in ("exit_started", "exit_unstarted"):
        r = subprocess.run(
            [
                sys.executable,
                "-c",
                EXIT_CHILD,
                os.path.join(SETUP, "recipe"),
                path,
                case.split("_")[1],
                pkg,
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        line = next((x for x in r.stdout.splitlines() if x.startswith("EXIT")), r.stdout + r.stderr[-300:])
        out[case] = line.strip() == "EXIT alive=0 closed=1"
        out[case + "_seen"] = line.strip()
    return out


def main() -> int:
    # 1. non-finite logits
    out, codes, lm, k = fixture()
    val = loss(out, codes, lm, k)
    check(bool(torch.isfinite(val)), f"1a NaN at invalid positions only: finite loss ({float(val):.4f})")
    out.text_logits[1, 0, 3, 5] = float("nan")
    msg = raises(lambda: loss(out, codes, lm, k))
    check("text logits are non-finite at 1 of" in msg, f"1b NaN at a valid text position raises ({msg!r})")
    out, codes, lm, k = fixture()
    out.logits[0, 2, 4, 1] = float("inf")
    msg = raises(lambda: loss(out, codes, lm, k))
    check("audio logits are non-finite at 1 of" in msg, f"1c inf at a valid audio position raises ({msg!r})")
    out, codes, lm, k = fixture()
    out.text_logits[1, 0, 3, 5] = float("nan")
    real = tdc.raise_nonfinite_at_valid
    tdc.raise_nonfinite_at_valid = lambda *_a, **_k: None
    try:
        hidden = loss(out, codes, lm, k)
    finally:
        tdc.raise_nonfinite_at_valid = real
    check(bool(torch.isnan(hidden)), "1d CAN FAIL: without the check the valid-position NaN raises nothing (NaN loss)")
    check_invalid_inf()
    check_user_semantic_dep_q()

    # 2. prefetch shutdown
    serial = list(range(50))
    check(list(tdc.prefetch_batches(iter(serial), depth=4)) == serial, "2a the prefetched stream == the serial one")
    closed: list = []
    it = tdc.prefetch_batches(counting(closed), depth=3)
    got = [next(it) for _ in range(5)]
    it.close()
    check(got == [0, 1, 2, 3, 4] and wait_gone() and closed == [True],
          f"2b closing the consumer stops and joins the producer and closes the source (closed={closed})")  # fmt: skip

    def bad():
        yield 1
        raise ValueError("loader broke")

    it = tdc.prefetch_batches(bad(), depth=2)
    first = next(it)
    try:
        next(it)
        err = ""
    except ValueError as e:
        err = str(e)
    check(first == 1 and err == "loader broke" and wait_gone(), "2c a producer exception reaches the consumer")

    with tempfile.TemporaryDirectory() as td:
        rel = "full_duplex/moshi_family/train_data_common.py"
        repo = os.path.join(SETUP, "recipe", "speech_llm")
        old_src = subprocess.run(
            ["git", "-C", repo, "show", f"{PRE_FIX}:./{rel}"], capture_output=True, text=True, check=True
        ).stdout
        path = os.path.join(td, "tdc_old.py")
        with open(path, "w") as f:
            f.write(old_src)
        spec = importlib.util.spec_from_file_location("speech_llm.full_duplex.moshi_family.tdc_old", path)
        old = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = old
        spec.loader.exec_module(old)
        if "stop = threading.Event()" in old_src:
            print("NOTE: PRE_FIX already has the fix", flush=True)
        else:
            closed2: list = []
            it = old.prefetch_batches(counting(closed2), depth=3)
            _ = [next(it) for _ in range(5)]
            it.close()
            check(not wait_gone(1.0), "2d CAN FAIL: the old prefetch leaves its producer running after the close")

    # 3. shutdown of an unstarted consumer and at interpreter exit
    new = shutdown_cases(tdc, tdc.__file__)
    for case in ("unstarted_dropped", "unstarted_closed", "exit_started", "exit_unstarted"):
        check(new[case], f"3 {case}: producer stopped + joined, source closed"
              + (f" ({new[case + '_seen']})" if case + "_seen" in new else ""))  # fmt: skip
    with tempfile.TemporaryDirectory() as td:
        old, path = old_module(PRE_SHUTDOWN, td, "tdc_pre_shutdown")
        with open(path) as f:
            has_fix = "class PrefetchIterator" in f.read()
        if has_fix:
            print("NOTE: PRE_SHUTDOWN already has PrefetchIterator", flush=True)
        else:
            was = shutdown_cases(old, path, "moshi_family")  # the old file sat in the package root
            caught = [
                c for c in ("unstarted_dropped", "unstarted_closed", "exit_started", "exit_unstarted") if not was[c]
            ]
            check(len(caught) == 4, f"3x CAN FAIL: the generator version fails {caught} "
                  f"(exit: {was['exit_started_seen']!r} / {was['exit_unstarted_seen']!r})")  # fmt: skip
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

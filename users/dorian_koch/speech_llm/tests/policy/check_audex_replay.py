"""Guard: Audex's text-replay branch (``internal_models/audex``; code review 2026-12-03, A14).

  1. LOSS. ``train_data.text_only_loss`` on bf16 logits: the default is the historical bf16 CE, bit for bit
     (every Audex run so far trained with it); ``fp32=True`` equals the float32 reference CE (``F.cross_entropy`` of
     the upcast logits) to 1e-5 and differs from the bf16 one; with ``fp32`` a NaN logit at a valid position raises,
     one at a masked position leaves the loss finite.
  2. LAUNCHER. ``finetune_launcher.read_knobs`` reads ``replay_loss_fp32`` (absent = off) and
     ``AudexAdapter.loss_step`` hands it to ``text_only_loss`` for a replay batch: the step's loss is the fp32 one with
     the key, the bf16 one without (a stand-in model returns the logits).
  3. SKIP BUDGET. ``train_data.text_replay_loader`` over a real arrow dataset: a few rows whose alignments do not
     parse are skipped and the batches still come; a dataset where every row fails raises ``RuntimeError``
     (``RowSkipBudget``) instead of drawing forever (a 60-s alarm turns a hang into a FAIL).

CAN FAIL: the pre-fix code (no ``fp32`` argument, no knob, a bare ``except: continue``) fails 1, 2 and 3 (shown when
the guard was added); ``--mutant bf16`` (``fp32`` ignored) fails 1 and 2.

Setup venv, CPU, ~20 s::

    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/policy/check_audex_replay.py [--mutant bf16]
"""

import argparse
import os
import signal
import sys
import tempfile
from types import SimpleNamespace

SETUP = os.getcwd()
sys.path.insert(0, os.path.join(SETUP, "recipe"))
os.environ.setdefault("CUDA_HOME", "/usr")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from speech_llm.full_duplex.internal_models.audex import finetune_launcher as AFL  # noqa: E402
from speech_llm.full_duplex.internal_models.audex import train_data as ATD  # noqa: E402
from speech_llm.full_duplex.moshi_family.training.moshi_train_data import TEXT_ROW  # noqa: E402

FAILS: list[str] = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def batch(seed=0, B=2, T=12, V=4096):
    """bf16 text logits with a wide spread (where bf16 rounding of the log-softmax shows), targets and masks."""
    g = torch.Generator().manual_seed(seed)
    logits = (torch.randn(B, 1, T, V, generator=g) * 12).to(torch.bfloat16)
    codes = torch.zeros(B, 17, T, dtype=torch.long)
    codes[:, TEXT_ROW] = torch.randint(0, V, (B, T), generator=g)
    text_mask = torch.ones(B, 1, T, dtype=torch.bool)
    text_mask[1, 0, -3:] = False
    loss_mask = torch.ones(B, T, dtype=torch.bool)
    loss_mask[0, :2] = False
    return SimpleNamespace(text_logits=logits, text_mask=text_mask), codes, loss_mask


def bf16_reference(out, codes, loss_mask):
    """The historical ``text_only_loss`` body (before the ``fp32`` argument), verbatim."""
    from speech_llm.full_duplex.moshi_family import stable_softmax

    fm = loss_mask.to(codes.device)
    text_logits = torch.nan_to_num(out.text_logits[:, 0])
    text_card = text_logits.shape[-1]
    text_tgt = codes[:, TEXT_ROW]
    tvalid = out.text_mask[:, 0] & fm
    tt = text_tgt.reshape(-1).clamp(0, text_card - 1)
    tl = stable_softmax.cross_entropy(text_logits.reshape(-1, text_card), tt)
    return (tl * tvalid.reshape(-1).float()).sum() / tvalid.sum().clamp(min=1)


def fp32_reference(out, codes, loss_mask):
    valid = (out.text_mask[:, 0] & loss_mask).reshape(-1)
    logits = out.text_logits[:, 0].float().reshape(-1, out.text_logits.shape[-1])
    ce = F.cross_entropy(logits, codes[:, TEXT_ROW].reshape(-1), reduction="none")
    return (ce * valid.float()).sum() / valid.sum()


def check_loss():
    print("[1] text_only_loss")
    out, codes, mask = batch()
    default = ATD.text_only_loss(out, codes, mask)
    check(
        torch.equal(default, bf16_reference(out, codes, mask)), f"1a default == the historical bf16 CE ({default:.6f})"
    )
    try:
        f32 = ATD.text_only_loss(out, codes, mask, fp32=True)
    except TypeError as e:
        check(False, f"1b fp32=True accepted ({e})")
        return
    ref = fp32_reference(out, codes, mask)
    check(
        abs(float(f32 - ref)) < 1e-5 * float(ref), f"1b fp32=True == the float32 reference CE ({f32:.6f} vs {ref:.6f})"
    )
    check(abs(float(f32 - default)) > 1e-4, f"1c the bf16 CE differs from it ({float(default - f32):+.2e})")
    out.text_logits[1, 0, 4, 7] = float("nan")  # a valid position
    try:
        ATD.text_only_loss(out, codes, mask, fp32=True)
        check(False, "1d fp32: a NaN logit at a valid position raises")
    except RuntimeError:
        check(True, "1d fp32: a NaN logit at a valid position raises")
    out, codes, mask = batch()
    out.text_logits[0, 0, 0, 7] = float("nan")  # masked by loss_mask
    check(
        torch.isfinite(ATD.text_only_loss(out, codes, mask, fp32=True)), "1e fp32: a NaN at a masked position: finite"
    )


def check_launcher():
    print("[2] launcher")
    base = {"stage": "stage1", "train_data": "x", "out_dir": "/nonexistent"}
    k_off, k_on = AFL.read_knobs(dict(base)), AFL.read_knobs({**base, "replay_loss_fp32": True})
    check(getattr(k_off, "replay_loss_fp32", None) is False and getattr(k_on, "replay_loss_fp32", None) is True,
          "2a read_knobs: replay_loss_fp32 absent = off, true = on")  # fmt: skip
    out, codes, mask = batch(seed=1)
    want = {False: bf16_reference(out, codes, mask), True: fp32_reference(out, codes, mask)}
    for on in (False, True):
        a = AFL.AudexAdapter.__new__(AFL.AudexAdapter)
        a.k = SimpleNamespace(**{**vars(k_off), "replay_loss_fp32": on, "depformer_skip_masked": False})
        a.m, a.device, a.full_stage1, a._last = (lambda c: out), "cpu", True, {}
        got = a.loss_step(("text", codes, mask))
        got = got[0] if isinstance(got, tuple) else got
        tol = 1e-5 * float(want[on]) if on else 0.0
        check(
            abs(float(got - want[on])) <= tol,
            f"2b loss_step, replay batch, key {on}: the {'fp32' if on else 'bf16'} CE",
        )


class _Alarm(BaseException):  # not an Exception: the pre-fix loader's bare ``except Exception`` would swallow it
    pass


def first_batch(path, n_batches=1):
    tok = SimpleNamespace(encode=lambda s, add_special_tokens=False: [5 + (ord(c) % 50) for c in s])
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_Alarm()))
    signal.alarm(60)
    try:
        it = ATD.text_replay_loader(path, tok, batch_size=4, seed=0)
        return [next(it) for _ in range(n_batches)]
    finally:
        signal.alarm(0)


def check_budget(d):
    import datasets

    print("[3] replay skip budget")
    # start as a string in every row (one arrow type): "0" parses, "not-a-time" does not
    good = [{"text": w, "start": str(i), "end": 9.0, "speaker": "A"} for i, w in enumerate(("hi", "there"))]
    bad = [{"text": "x", "start": "not-a-time", "end": 1.0, "speaker": "A"}]
    some = os.path.join(d, "some_bad")
    datasets.Dataset.from_dict({"alignments": [bad if i % 10 == 0 else good for i in range(40)]}).save_to_disk(some)
    try:
        bs = first_batch(some, n_batches=5)
        check(len(bs) == 5 and bs[0][0].shape[0] == 4, "3a one bad row in ten: skipped, the batches come")
    except Exception as e:
        check(False, f"3a one bad row in ten: skipped, the batches come ({type(e).__name__}: {e})")
    allbad = os.path.join(d, "all_bad")
    datasets.Dataset.from_dict({"alignments": [bad] * 40}).save_to_disk(allbad)
    try:
        first_batch(allbad)
        check(False, "3b every row bad: RuntimeError (got a batch)")
    except RuntimeError as e:
        check("consecutive rows failed" in str(e), f"3b every row bad: RuntimeError ({str(e)[:70]})")
    except _Alarm:
        check(False, "3b every row bad: RuntimeError (still drawing after 60 s)")
    empty = os.path.join(d, "all_empty")  # alignments that parse but hold no word: no sample from any row
    datasets.Dataset.from_dict({"alignments": [[{"text": " ", "start": "0", "end": 1.0, "speaker": "A"}]] * 40}
                               ).save_to_disk(empty)  # fmt: skip
    try:
        first_batch(empty)
        check(False, "3c every row empty: RuntimeError (got a batch)")
    except RuntimeError as e:
        check("consecutive rows failed" in str(e), f"3c every row empty: RuntimeError ({str(e)[:70]})")
    except _Alarm:
        check(False, "3c every row empty: RuntimeError (still drawing after 60 s)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=["bf16"])
    if ap.parse_args().mutant == "bf16":
        real = ATD.text_only_loss

        def ignore_fp32(out, codes, loss_mask, *, fp32=False):
            return real(out, codes, loss_mask)

        ATD.text_only_loss = ignore_fp32
    check_loss()
    check_launcher()
    with tempfile.TemporaryDirectory() as d:
        check_budget(d)
    print(f"FAILED: {FAILS}" if FAILS else "ALL PASS")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

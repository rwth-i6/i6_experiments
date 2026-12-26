"""Guard: a resumed run must continue the data stream, not restart it.

The bug (found 2026-09-16 on a41, which hit its 24 h wall at step 5,260 of 7,500). ``run_training``
resumes the STEP counter -- ``range(start_step + 1, max_steps + 1)`` -- but the loader was built
fresh and began again at the head of its stream. So the resumed segment re-trained on rows the run
had already consumed and never reached the tail, and **two runs with identical configs differed
purely by whether SLURM preempted them**. Nothing failed; the loss curve was smooth.

Three properties, each a way the fix can rot:

  * **seek** -- a loader built with ``skip_batches=K`` yields exactly what a fresh loader yields from
    its (K+1)-th batch onward. Compared as TENSORS, not row ids.
  * **non-vacuous** -- ``skip_batches=K+1`` must NOT match, so the comparison can fail.
  * **fresh runs are untouched** -- ``skip_batches=0`` is byte-identical to the old call.

Plus a source check that the launcher passes ``start_step * grad_accum`` and not ``start_step``: the
training loop pulls ``grad_accum`` batches per step, so seeking by steps would land a factor of
``grad_accum`` short -- which is a subtler, worse version of the original bug.

Widened for a launcher-setup bug: the fix had landed in the Moshi launcher only; PersonaPlex,
MoshiRAG and Audex restarted their streams, and this check read one file. Now it also drives each of
their REAL loader wrappers (PersonaPlex / MoshiRAG ``build_data_loader``, Audex stage0 / stage1 /
replay-curriculum ``stage1_full_loader``) over a fake table with the decode stubbed, asserting the
same seek / non-vacuous properties, and the source check covers every launcher that calls
``run_training``: it seeks by ``start_step * grad_accum``, after the checkpoint scan, and (outside
base Moshi) only under ``resume_data_position``. Since 2026-12-01 every launcher reads it through the core's
``read_resume_data_position``, whose default is on (a resumed run continues its stream; only a config that says false,
or a loader that cannot seek, restarts it): the core helper is driven below, with a mutant default.

Widened for length bucketing (2026-12-23; before, ``bucket_pool`` refused ``skip_batches`` and PersonaPlex bucketed runs
restarted their stream): ``batched_row_loader(bucket_pool=P)`` builds pools of ``P * batch_size`` items, sorts each by
length and shuffles its batches, so a resume must rebuild the pool the resume point falls in, drop its batches already
trained on and advance the batch-order generator by every earlier pool. Checked at every resume point (1 and 2 ranks,
failed rows, ``per_item`` / ``per_item_rank``: rows AND draws) and through PersonaPlex ``build_data_loader``; each of
three mutants (no drop, no batch-order advance, a plain row seek) is caught. ``item_rng="stream"`` + bucketing + a
seek is refused (the restarted generator rebuilds the pool with other draws: with a draw-dependent length, rows repeat;
shown with the refusal removed), and the PersonaPlex launcher keeps its seek off there.

Widened for rows that fail to build (2026-12-07): a skipped row takes a stream position but no batch slot, so a resume
counted in batches started early by one row per earlier failure (and ``batched_row_loader``'s epochs with failures
yield fewer batches). ``failed_rows_log`` (``FailedRowLedger``, the run dir's ``loader_failed_rows``) fixes it; checked
on the real ``batched_row_loader`` at every resume point of a toy table with failing rows (1 and 2 ranks, across epoch
boundaries, a transient failure that recovers on the resume; per-item draws: rows AND draws), with "no ledger / no
failures == the divmod seek, bit for bit", through the PersonaPlex / MoshiRAG / Moshi loader wrappers, and in their
launchers' ``make_loader`` (Haru: its own knob) and the RL SFT anchor;
each can fail (the ledger ignored, the recovery not recorded, a launcher without it).

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loaders/check_loader_resume.py
"""

import os
import sys
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
os.environ.setdefault("CUDA_HOME", "/usr")

import torch  # noqa: E402

from speech_llm.full_duplex.moshi_family.training.train_data_common import batched_row_loader  # noqa: E402

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))  # the tests/ root: _guardlib
from _guardlib import source_mutant  # noqa: E402

FAILURES: list[str] = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILURES.append(msg)


class _Table:
    """The loader only ever reads ``num_rows``; the row itself comes from ``build_item``."""

    def __init__(self, n):
        self.num_rows = n


def _build_item(row_index, rng):
    """A stand-in for the real decode: cheap, but it DRAWS from the per-item rng like the real one.

    That draw is the whole reason the generators had to be split -- with one generator the per-item
    draws advanced the same stream the permutation came from, so the row order after epoch 0 could
    not be reproduced without replaying every decode.
    """
    jitter = float(rng.uniform(0.0, 1.0))
    codes = torch.full((2, 3), float(row_index))
    mask = torch.full((3,), jitter)
    return codes, mask


def batches(n_rows, batch_size, count, *, skip=0, seed=0):
    it = batched_row_loader(_Table(n_rows), _build_item, batch_size=batch_size, seed=seed, skip_batches=skip)
    return [tuple(t.clone() for t in next(it)) for _ in range(count)]


def rows_of(batch):
    """Row ids, recoverable because _build_item stamps them into the codes tensor."""
    return [int(v) for v in batch[0][:, 0, 0].tolist()]


def same(a, b):
    return len(a) == len(b) and all(
        len(x) == len(y) and all(torch.equal(p, q) for p, q in zip(x, y)) for x, y in zip(a, b)
    )


N_ROWS, BS, K, TAIL = 500, 4, 7, 5


def check_seek_matches_uninterrupted():
    fresh = batches(N_ROWS, BS, K + TAIL)
    resumed = batches(N_ROWS, BS, TAIL, skip=K)
    check(same(fresh[K:], resumed), f"skip_batches={K} continues the stream (rows {rows_of(resumed[0])})")
    # The ROWS must match even though the per-item draws are a fresh stream -- state that explicitly,
    # because it is the documented limit of the fix.
    check([rows_of(b) for b in fresh[K:]] == [rows_of(b) for b in resumed], "...and the ROW sequence matches exactly")


def check_non_vacuous():
    fresh = batches(N_ROWS, BS, K + TAIL)
    off_by_one = batches(N_ROWS, BS, TAIL, skip=K + 1)
    check(not same(fresh[K:], off_by_one), "skip_batches=K+1 does NOT match (the comparison is able to fail)")
    # The original bug, re-introduced: no skip at all, compared against the resumed position.
    no_skip = batches(N_ROWS, BS, TAIL, skip=0)
    check(
        not same(fresh[K:], no_skip),
        "skip_batches=0 does NOT match the resumed position (the original bug is detectable)",
    )


def check_fresh_runs_untouched():
    a = batches(N_ROWS, BS, 6, skip=0)
    b = batches(N_ROWS, BS, 6, skip=0)
    check(same(a, b), "skip_batches=0 is deterministic at a fixed seed")
    diff_seed = batches(N_ROWS, BS, 6, skip=0, seed=1)
    check(not same(a, diff_seed), "a different seed really differs (seeding is live)")


def check_seek_across_an_epoch_boundary():
    """The case a41 was actually in: Fisher had wrapped ~1.5 epochs when the wall hit."""
    small = 40  # 10 batches per epoch at BS=4
    per_epoch = small // BS
    k = per_epoch * 2 + 3  # two full epochs plus a bit
    fresh = batches(small, BS, k + 4)
    resumed = batches(small, BS, 4, skip=k)
    check(same(fresh[k:], resumed), f"seek works across epoch boundaries (skip={k}, {per_epoch}/epoch)")


class _RowTable:
    """What the PersonaPlex / MoshiRAG loaders read off a table before decoding: rows and columns."""

    def __init__(self, n):
        self.num_rows = n
        self.column_names = []


def _patched(module, **attrs):
    """Context manager: temporarily replace module attributes (the decode seam), restore after."""
    import contextlib

    @contextlib.contextmanager
    def cm():
        old = {k: getattr(module, k) for k in attrs}
        try:
            for k, v in attrs.items():
                setattr(module, k, v)
            yield
        finally:
            for k, v in old.items():
                setattr(module, k, v)

    return cm()


def _seek_checks(label, make, k=K, tail=TAIL):
    """``make(skip)`` -> a fresh iterator of batches. Seek + non-vacuous, as for batched_row_loader."""

    def take(skip, n):
        it = make(skip)
        return [tuple(t.clone() if torch.is_tensor(t) else t for t in next(it)) for _ in range(n)]

    def eq(a, b):
        return len(a) == len(b) and all(
            len(x) == len(y) and all(torch.equal(p, q) if torch.is_tensor(p) else p == q for p, q in zip(x, y))
            for x, y in zip(a, b)
        )

    fresh = take(0, k + tail)
    check(eq(fresh[k:], take(k, tail)), f"{label}: skip_batches={k} continues the stream")
    check(not eq(fresh[k:], take(k + 1, tail)), f"{label}: skip_batches={k + 1} does NOT match (can fail)")
    check(not eq(fresh[k:], take(0, tail)), f"{label}: no skip does NOT match the resumed position (bug 4 visible)")


def check_personaplex_loader_seeks():
    import speech_llm.full_duplex.moshi_family.personaplex.train_data as ptd

    class Tok:
        n_q = 16

        def build_codes(self, assistant, user, sample_rate, alignments, system_prompt=None, voice_codes=None):
            return torch.full((2, 3), float(assistant)), torch.ones(3, dtype=torch.bool)

    with _patched(
        ptd,
        read_arrow_table=lambda path: _RowTable(N_ROWS),
        is_codes_table=lambda table: False,
        decode_duplex_row=lambda table, i: (i, None, 24000, []),
    ):
        _seek_checks(
            "PersonaPlex build_data_loader",
            lambda skip: ptd.build_data_loader("x", Tok(), batch_size=BS, seed=3, skip_batches=skip),
        )


def check_moshirag_loader_seeks():
    import speech_llm.full_duplex.moshi_family.training.moshirag_train_data as mrd

    class Tok:
        def build_codes(self, assistant, user, sample_rate, alignments, reference, *, encode_reference, rng):
            return torch.full((2, 3), float(assistant)), torch.ones(3, dtype=torch.bool), torch.zeros(3, 4)

    with _patched(
        mrd, read_arrow_table=lambda path: _RowTable(N_ROWS), decode_duplex_row=lambda t, i: (i, None, 24000, [])
    ):
        _seek_checks(
            "MoshiRAG build_data_loader",
            lambda skip: mrd.build_data_loader("x", Tok(), None, batch_size=BS, seed=3, skip_batches=skip),
        )


def _fake_moshi_build_data_loader(path, tok, *, batch_size, seed=0, infinite=True, skip_batches=0, **_):
    """Stands in for moshi_train_data.build_data_loader (its own seek is exercised by the Moshi runs):
    batch i of the stream is stamped i, so any wrapper that drops ``skip_batches`` shows."""
    i = skip_batches
    while True:
        yield torch.full((batch_size, 17, 3), float(i)), torch.ones(batch_size, 3, dtype=torch.bool)
        i += 1


def check_audex_loaders_seek():
    import speech_llm.full_duplex.moshi_family.audex.train_data as atd
    import speech_llm.full_duplex.moshi_family.training.moshi_train_data as mtd

    with _patched(mtd, build_data_loader=_fake_moshi_build_data_loader):
        _seek_checks(
            "Audex stage0_mimi_loader",
            lambda skip: atd.stage0_mimi_loader("x", None, text_pad_id=0, batch_size=2, skip_batches=skip),
        )
        _seek_checks(
            "Audex stage1_audex_loader",
            lambda skip: atd.stage1_audex_loader("x", None, batch_size=2, skip_batches=skip),
        )
        _seek_checks(
            "Audex synthetic_stage0_loader",
            lambda skip: atd.synthetic_stage0_loader(num_codebooks=17, card=50, batch_size=2, skip_batches=skip),
        )

        def fake_replay(path, audex_tok, *, text_pad_id=0, batch_size=1, max_tokens=256, seed=0):
            i = 0
            while True:
                yield torch.full((batch_size, 17, 2), -1.0 - i), torch.ones(batch_size, 2, dtype=torch.bool)
                i += 1

        class Tok:
            frame_rate = 12.5
            _audex_tok = None

            def __init__(self):
                self.cfg = type("C", (), {"duration_sec": 20.0})()
                self.num_frames = 250

            def _init_frame_geometry(self, duration_sec):  # train_data_common's, without a mimi
                self.num_frames = round(duration_sec * self.frame_rate)
                self.duration_sec = float(duration_sec)

        def full(skip):
            tok = Tok()
            for kind, codes, mask in atd.stage1_full_loader(
                "x",
                tok,
                text_pad_id=0,
                replay_frac=0.4,
                curriculum=[(0.3, 10.0), (1.0, 20.0)],
                max_steps=30,
                batch_size=2,
                seed=5,
                skip_batches=skip,
            ):
                # the curriculum duration in force for this batch rides along, so a seek that loses the
                # step counter shows too
                yield kind, codes, mask, tok.cfg.duration_sec

        with _patched(atd, text_replay_loader=fake_replay):
            _seek_checks("Audex stage1_full_loader (replay 0.4 + curriculum)", full, k=11, tail=8)


def _launcher_sources():
    root = SETUP / "recipe/speech_llm/full_duplex/moshi_family"
    return {
        str(p.relative_to(root)): p.read_text()
        for p in sorted(root.glob("**/*launcher.py"))
        if "__pycache__" not in p.parts
    }


def seek_problems(src):
    """[] if the launcher builds its loader with skip_batches=<start_step * grad_accum>, after the
    checkpoint scan and before run_training; else what is wrong."""
    import ast

    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]

    def name(f):
        return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")

    skip_names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and any(
            isinstance(b, ast.BinOp)
            and isinstance(b.op, ast.Mult)
            # a name or an attribute (``knobs.grad_accum``)
            and {getattr(x, "id", None) or getattr(x, "attr", None) for x in (b.left, b.right)}
            == {"start_step", "grad_accum"}
            for b in ast.walk(n.value)
        ):
            skip_names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    seeks = [
        c.lineno
        for c in calls
        for k in c.keywords
        if k.arg == "skip_batches" and isinstance(k.value, ast.Name) and k.value.id in skip_names
    ]
    resume = [c.lineno for c in calls if name(c.func) in ("resume_from_checkpoint", "restore_trainer_state", "resume")]
    train = [c.lineno for c in calls if name(c.func) == "run_training"]
    if not seeks:
        return ["no loader call passes skip_batches=<start_step * grad_accum>"]
    out = []
    if not resume or min(seeks) < min(resume):
        out.append("the loader seeks before the checkpoint scan")
    if train and max(seeks) > min(train):
        out.append("the loader seeks after run_training started")
    return out


def forwards_seek(src) -> list:
    """[] if the adapter's ``make_loader(skip_batches)`` passes ``skip_batches=skip_batches`` to every loader it calls
    (a callee named ``*loader``, ``*loader_factory`` or ``micro_batches``); else what is wrong. The core computes the
    seek, the adapter must not drop it."""
    import ast

    fns = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "make_loader"]
    if len(fns) != 1 or "skip_batches" not in [a.arg for a in fns[0].args.args + fns[0].args.kwonlyargs]:
        return ["no make_loader(skip_batches) method"]

    def name(f):
        return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")

    loaders = [
        c
        for c in ast.walk(fns[0])
        if isinstance(c, ast.Call)
        and (name(c.func).endswith(("loader", "loader_factory")) or name(c.func) == "micro_batches")
    ]
    if not loaders:
        return ["make_loader builds no loader"]
    bad = [
        c.lineno
        for c in loaders
        if not any(
            k.arg == "skip_batches" and isinstance(k.value, ast.Name) and k.value.id == "skip_batches"
            for k in c.keywords
        )
    ]
    return [f"line {ln}: a loader call without skip_batches=skip_batches" for ln in bad]


def core_sequence_src() -> str:
    """``finetune_core.run_finetune``'s source: the seek of every launcher on the shared core."""
    import ast

    src = (SETUP / "recipe/speech_llm/full_duplex/moshi_family/training/finetune_core.py").read_text()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "run_finetune")
    return ast.get_source_segment(src, fn)


def check_every_launcher_seeks_by_steps_times_grad_accum():
    srcs = _launcher_sources()
    core = core_sequence_src()
    streamed = {r: s for r, s in srcs.items() if "run_training(" in s or "run_finetune(" in s}
    check(len(streamed) >= 4, f"{len(streamed)} launchers train through run_training: {sorted(streamed)}")
    for r, src in streamed.items():
        on_core = "run_finetune(" in src  # the core seeks for it (finetune_core.run_finetune)
        probs = seek_problems(core if on_core else src)
        check(not probs, f"{r}: seeks by start_step * grad_accum after the checkpoint scan {probs or ''}"
              + (" (in finetune_core)" if on_core else ""))  # fmt: skip
        # every launcher binds the knob to the core's helper itself (default on since 2026-12-01)
        check(
            reads_resume_default(src) and "resume_data_position else 0" in (core if on_core else src),
            f"{r}: resume_data_position = read_resume_data_position(cfg.get(\"resume_data_position\"), ...)",
        )
        if on_core:  # ... and the adapter hands the core's seek to every loader it builds
            fwd = forwards_seek(src)
            check(not fwd, f"{r}: make_loader passes its skip_batches to every loader call {fwd or ''}")
    for r, old, new, what in (
        ("moshirag_finetune_launcher.py", "skip_batches=skip_batches", "skip_batches=0", "MoshiRAG drops the seek"),
        ("audex/finetune_launcher.py", "seed=k.seed, skip_batches=skip_batches", "seed=k.seed", "an Audex loader "
            "without it"),
    ):
        check(old in srcs[r] and forwards_seek(srcs[r].replace(old, new, 1)), f"can fail: {what} is flagged")
    # Can fail: the core with its seek undone or seeking before the checkpoint scan.
    for old, new, what in (
        (
            "make_loader(skip_batches=skip)",
            "make_loader(skip_batches=0)",
            "the core builds the loader without the seek",
        ),
        ("start_step = ckpts.resume()", "start_step = 0", "the core seeks with no checkpoint scan"),
    ):
        check(old in core and seek_problems(core.replace(old, new, 1)), f"can fail: {what} is flagged")
    # Can fail: base Moshi / PersonaPlex dropping the core's seek, and base Moshi with the 2026-09-16 fix undone.
    for r, old, new, what in (
        ("moshi_finetune_launcher.py", "self.loader_factory(skip_batches=skip_batches, ", "self.loader_factory(",
         "base Moshi drops the seek"),
        ("personaplex/finetune_launcher.py", "self.la, self.tok, skip_batches=skip_batches, failed_rows_log=",
         "self.la, self.tok, skip_batches=0, failed_rows_log=", "PersonaPlex drops the seek"),
    ):  # fmt: skip
        check(old in srcs[r] and forwards_seek(srcs[r].replace(old, new, 1)), f"can fail: {what} is flagged")
    moshi = srcs["moshi_finetune_launcher.py"]
    line = '    resume_data_position = read_resume_data_position(cfg.get("resume_data_position"))\n'
    assert line in moshi, "mutation anchor moved"
    for new, what in ((line.replace("))\n", ")) and False\n"), "the helper's result discarded"),
                      (line.replace("read_resume_data_position(", "bool("), "the helper bypassed")):  # fmt: skip
        check(not reads_resume_default(moshi.replace(line, new, 1)), f"can fail: base Moshi with {what} is flagged")
    check_resume_default()


def reads_resume_default(src) -> bool:
    """Some ``resume_data_position = read_resume_data_position(cfg.get("resume_data_position"), ...)``: the assigned
    value IS the helper's call (nothing combined with it), on the config's own key."""
    import ast

    for n in ast.walk(ast.parse(src)):
        if (
            isinstance(n, ast.Assign)
            and [getattr(t, "id", None) for t in n.targets] == ["resume_data_position"]
            and isinstance(n.value, ast.Call)
            and getattr(n.value.func, "id", None) == "read_resume_data_position"
            and n.value.args
            and ast.unparse(n.value.args[0]) == "cfg.get('resume_data_position')"
        ):
            return True
    return False


def check_resume_default():
    """The core's helper: absent = on, an explicit false = off, an unseekable loader = off when absent and refused when
    asked for. CAN FAIL: the pre-2026-12-01 default (off) is caught."""
    import speech_llm.full_duplex.moshi_family.training.finetune_core as fc

    def table(read):
        out = [read(None), read(False), read(True), read(None, seekable=False)]
        try:
            read(True, seekable=False)
            out.append("accepted")
        except AssertionError:
            out.append("refused")
        return out

    want = [True, False, True, False, "refused"]
    got = table(fc.read_resume_data_position)
    check(fc.RESUME_DATA_POSITION_DEFAULT is True and got == want,
          f"read_resume_data_position: absent on, false off, true on, unseekable off / refused ({got})")  # fmt: skip
    real = fc.RESUME_DATA_POSITION_DEFAULT
    fc.RESUME_DATA_POSITION_DEFAULT = False
    try:
        check(table(fc.read_resume_data_position) != want, "can fail: the old default (off) is flagged")
    finally:
        fc.RESUME_DATA_POSITION_DEFAULT = real

# ---- rows that fail to build (the failed-row ledger, 2026-12-07) -----------------------------------------------------
# A row whose build raises is skipped: it takes a stream position but no batch slot. The resume counts BATCHES, so
# without the ledger a resume after f skipped rows started f rows early (the rows re-trained, every later batch shifted;
# in batched_row_loader an epoch with failures also yields fewer batches, so the seek could land in the wrong epoch).


class _Flaky:
    """``build_item`` over a toy table: rows in ``bad`` always raise; rows in ``once`` raise on their next build only
    (a transient read error). Stamps the row id like ``_build_item`` and draws from the rng first, as a real build."""

    def __init__(self, bad, once=()):
        self.bad, self.once = set(bad), set(once)

    def __call__(self, row_index, rng):
        jitter = float(rng.uniform(0.0, 1.0))
        if row_index in self.bad:
            raise ValueError(f"row {row_index} is broken")
        if row_index in self.once:
            self.once.discard(row_index)
            raise OSError(f"row {row_index}: transient read error")
        return torch.full((2, 3), float(row_index)), torch.full((3,), jitter)


def _ranked(rank, world):
    """Context manager: ``RANK`` / ``WORLD_SIZE`` set (``shard_rng`` reads them), restored after."""
    import contextlib

    @contextlib.contextmanager
    def cm():
        old = {k: os.environ.get(k) for k in ("RANK", "WORLD_SIZE")}
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
        try:
            yield
        finally:
            for k, v in old.items():
                os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)

    return cm()


def _rows(it, n, whole=False):
    """The next ``n`` batches' rows (``whole``: every tensor, the draws included)."""
    return [tuple(t.tolist() for t in next(it)) if whole else rows_of(next(it)) for _ in range(n)]


def _killed_and_resumed(make, s, *, tail, ahead=2, whole=False):
    """``make(skip, log)`` -> a loader. A run killed after consuming ``s`` batches (its prefetch built ``ahead`` more),
    resumed at ``skip_batches=s`` with the same ledger -> the resumed run's next ``tail`` batches' rows."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        log = os.path.join(td, "loader_failed_rows")
        _rows(make(0, log), s + ahead)
        return _rows(make(s, log), tail, whole)


N_FAIL, BS_FAIL, BAD = 30, 4, {3, 11, 17, 26}  # 30 rows/epoch, 4 fail: 6 batches per epoch, not the 7 of 30 // 4


def check_failed_rows_resume():
    """The real ``batched_row_loader``, a toy table with rows that fail (every epoch: before and inside the resume
    epoch, the seek crossing epoch boundaries), every resume point of the first 4 epochs, 1 and 2 ranks: the resumed
    stream's rows == the uninterrupted stream's from the resume point. CAN FAIL: the same with the ledger ignored
    (the code before 2026-12-07)."""
    import speech_llm.full_duplex.moshi_family.training.train_data_common as tdc

    tdc.logger.disabled = True  # the skipped rows' warnings
    tail, n_skips = 4, 26

    def make(skip, log, bad=BAD, once=(), item_rng="stream"):
        return tdc.batched_row_loader(_Table(N_FAIL), _Flaky(bad, once), batch_size=BS_FAIL, seed=5,
                                      skip_batches=skip, failed_rows_log=log, item_rng=item_rng)  # fmt: skip

    def bad_resumes(world, item_rng="stream"):
        """(rank, resume point) where the resumed stream differs: its rows, or with per-item draws every tensor."""
        out, whole = [], item_rng != "stream"

        def mk(skip, log):
            return make(skip, log, item_rng=item_rng)

        for rank in range(world):
            with _ranked(rank, world):
                fresh = _rows(mk(0, None), n_skips + tail, whole)
                resumed = {s: _killed_and_resumed(mk, s, tail=tail, whole=whole) for s in range(n_skips)}
                out += [(rank, s) for s, got in resumed.items() if got != fresh[s : s + tail]]
        return out

    for world in (1, 2):
        bad = bad_resumes(world)
        check(not bad, f"failed rows, {world} rank(s): every resume 0..{n_skips - 1} == the uninterrupted stream "
              f"(mismatches {bad[:4]})")  # fmt: skip
    bad = bad_resumes(2, "per_item_rank")
    check(not bad, f"failed rows, item_rng per_item_rank, 2 ranks: every resume == the uninterrupted stream, rows AND "
          f"draws (mismatches {bad[:4]})")  # fmt: skip
    ledger_line = "ledger = None if failed_rows_log is None else FailedRowLedger("
    with source_mutant(tdc, "batched_row_loader", ledger_line, "ledger = None if True else FailedRowLedger("):
        bad = bad_resumes(1)
        bad_per_item = bad_resumes(1, "per_item_rank")
    check(len(bad_per_item) > n_skips // 2, f"can fail: per-item, the ledger ignored -> {len(bad_per_item)} differ")
    check(len(bad) > n_skips // 2, f"can fail: the ledger ignored (before) -> {len(bad)}/{n_skips} resumes differ")

    # a transient failure in the killed run's read-ahead: the resumed run builds the row (the ledger notes the
    # recovery), so the stream it trains on is the one in which that row never failed; a second resume must follow it
    def recovery(record_recovery=True):
        import tempfile

        ref = _rows(make(0, None), 20)  # 6 batches per epoch: epoch 1 = batches 6..11
        once_row = ref[8][1]  # epoch 1: built by the read-ahead of a run killed after 7, rebuilt by its resume
        flaky = _Flaky(BAD)  # one instance: the error is gone when the resumed run reads the row again

        def mk(skip, log):
            return tdc.batched_row_loader(_Table(N_FAIL), flaky, batch_size=BS_FAIL, seed=5, skip_batches=skip,
                                          failed_rows_log=log)  # fmt: skip

        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "l")
            killed = mk(0, log)
            _rows(killed, 7)
            flaky.once = {once_row}  # the error hits the read-ahead (the row recurs every epoch: not earlier)
            _rows(killed, 2)
            assert not flaky.once, "the read-ahead did not reach the row"
            failed_after_kill = len(tdc.FailedRowLedger(f"{log}.rank0").failed)
            _rows(mk(7, log), 3 + 1)  # resumed at 7, killed at 10 (rebuilt the row, read 1 ahead)
            second = _rows(mk(10, log), 4)  # epoch 1, after the recovered row's position
        return failed_after_kill, second == ref[10:14]

    n_failed, ok = recovery()
    check(ok, f"a row that failed in the read-ahead and built on the resume: a second resume follows the stream the "
          f"run trained on ({n_failed} failed positions logged at the kill)")  # fmt: skip
    rec_line = "record(epoch * rows_per_rank + pos, False)"
    with source_mutant(tdc, "batched_row_loader", rec_line, "pass"):
        check(not recovery()[1], "can fail: the recovery not recorded -> the second resume is shifted")


def check_no_failures_seek_unchanged():
    """No ledger and no failures: ``_seek_resume`` is today's ``divmod`` (epochs, start row, ``perm_rng`` advanced by
    the same draws), and a stream with an (empty) ledger is the stream without one bit for bit, draws included."""
    import tempfile

    import numpy as np

    import speech_llm.full_duplex.moshi_family.training.train_data_common as tdc

    bad = []
    with tempfile.TemporaryDirectory() as td:
        empty = tdc.FailedRowLedger(os.path.join(td, "none"))
        for rows_per_rank, bs in ((30, 4), (40, 4), (7, 3), (500, 4)):
            bpe = rows_per_rank // bs
            for skip in range(0, 5 * bpe + 3):
                ref_rng = np.random.default_rng(9)
                for _ in range(skip // bpe):
                    ref_rng.permutation(rows_per_rank)
                want = (skip // bpe, (skip % bpe) * bs, 0, ref_rng.random())
                for ledger in (None, empty):
                    rng = np.random.default_rng(9)
                    got = tdc._seek_resume(skip, rows_per_rank, bs, rng, rows_per_rank, ledger)
                    if (*got, rng.random()) != want:
                        bad.append((rows_per_rank, bs, skip, ledger is not None))
        check(not bad, f"no failures: _seek_resume == divmod, perm draws included, with and without a ledger {bad[:3]}")
        log = os.path.join(td, "l")
        for skip in (0, 3, 13, 27):
            kw = {"batch_size": 4, "seed": 2, "skip_batches": skip}
            a = batched_row_loader(_Table(40), _build_item, **kw)
            b = batched_row_loader(_Table(40), _build_item, failed_rows_log=log, **kw)
            a, b = ([tuple(t.clone() for t in next(it)) for _ in range(6)] for it in (a, b))
            check(same(a, b), f"skip {skip}: a ledger without failures changes no tensor (draws included)")
        check(not [f for f in os.listdir(td) if f.startswith("l.")], "a stream without failures writes no ledger file")


class _Sized(_Flaky):
    """``_Flaky`` with a length per row (3..7 frames): length bucketing has something to sort."""

    def __call__(self, row_index, rng):
        codes, mask = super().__call__(row_index, rng)
        t = 3 + row_index % 5
        return codes[:, :1].expand(2, t).clone(), mask[:1].expand(t).clone()


class _DrawSized(_Flaky):
    """``_Flaky`` whose length (3..7 frames) comes from its rng draw, as a role prompt drawn from a list."""

    def __call__(self, row_index, rng):
        codes, mask = super().__call__(row_index, rng)
        t = 3 + int(mask[0] * 5)
        return codes[:, :1].expand(2, t).clone(), mask[:1].expand(t).clone()


FD = SETUP / "recipe" / "speech_llm" / "full_duplex"
N_BKT, BS_BKT, POOL, BAD_BKT = 41, 2, 3, {4, 13, 21, 30}  # pools of 6 items; 41 rows: a leftover pool every epoch


def check_bucketed_resume():
    """Length bucketing (``bucket_pool``): the real ``batched_row_loader``, every resume point of the first ~3 epochs,
    1 and 2 ranks, with and without failed rows, both per-item modes: the resumed stream == the uninterrupted one,
    every tensor, draws included. CAN FAIL: three mutants of the seek. ``"stream"`` is refused; without the refusal a
    draw-dependent length makes the rebuilt pool split otherwise (rows repeat)."""
    import speech_llm.full_duplex.moshi_family.training.train_data_common as tdc

    tdc.logger.disabled = True
    tail = 5

    def bad_resumes(world, item_rng, bad, build=_Sized):
        out, whole = [], item_rng != "stream"

        def mk(skip, log):
            return tdc.batched_row_loader(_Table(N_BKT), build(bad), batch_size=BS_BKT, seed=4, bucket_pool=POOL,
                                          skip_batches=skip, failed_rows_log=log, item_rng=item_rng)  # fmt: skip

        n_skips = 3 * (N_BKT // world) // BS_BKT
        for rank in range(world):
            with _ranked(rank, world):
                fresh = _rows(mk(0, None), n_skips + tail, whole)
                ahead = POOL * BS_BKT  # the killed run built a pool past its last batch
                resumed = {s: _killed_and_resumed(mk, s, tail=tail, ahead=ahead, whole=whole) for s in range(n_skips)}
                out += [(rank, s) for s, got in resumed.items() if got != fresh[s : s + tail]]
        return out, n_skips

    cases = [(w, mode, bad) for w in (1, 2) for mode in ("per_item", "per_item_rank") for bad in (set(), BAD_BKT)]
    for world, mode, bad in cases:
        got, n = bad_resumes(world, mode, bad)
        check(not got, f"bucket_pool={POOL}, {world} rank(s), {mode}, {len(bad)} failed rows: every resume 0..{n - 1} "
              f"== the uninterrupted stream (mismatches {got[:4]})")  # fmt: skip
    mutants = {
        "no drop (the pool's first batches re-trained)": (
            "left, drop = divmod(left, bucket_pool)", "left, drop = divmod(left, bucket_pool)[0], 0"),
        "batch order not advanced past earlier pools": ("bucket_rng.permutation(bucket_pool)", "pass"),
        "a plain row seek (a pool cut mid-way)": ("if bucket_pool:  # restart", "if False:  # restart"),
    }
    for what, (old, new) in mutants.items():
        with source_mutant(tdc, "_seek_resume", old, new):
            got, n = bad_resumes(1, "per_item_rank", BAD_BKT)
        check(len(got) > n // 3, f"can fail: {what} -> {len(got)}/{n} resumes differ")
    # "stream": refused; with the refusal removed, a length that a draw sets (as a role prompt drawn from a list) makes
    # the resumed pool split otherwise than the killed run's
    try:
        next(tdc.batched_row_loader(_Table(N_BKT), _Sized(()), batch_size=BS_BKT, seed=4, bucket_pool=POOL,
                                    skip_batches=1))  # fmt: skip
        err = ""
    except ValueError as e:
        err = str(e)
    check("per-item item_rng" in err, f"item_rng 'stream' + bucket_pool + skip_batches is refused ({err[:60]!r})")
    refusal = "if bucket_pool and skip_batches and item_rng == ITEM_RNG_STREAM:"
    with source_mutant(tdc, "batched_row_loader", refusal, "if False:"):
        got, n = bad_resumes(1, "stream", set(), build=_DrawSized)
    check(len(got) > 0, f"the refusal is needed: 'stream' with a draw-dependent length, unrefused -> {len(got)}/{n} "
          "resumes differ")  # fmt: skip
    launcher = (FD / "moshi_family/personaplex/finetune_launcher.py").read_text()
    check('seekable=not (length_bucket_pool and la.item_rng == "stream")' in launcher,
          "PersonaPlex launcher: no seek under bucketing + item_rng 'stream' (absent = off, true refused)")  # fmt: skip
    # non-vacuous: the toy bucketing does regroup (an epoch: 40 of the 41 rows once, batches not in length order)
    it = tdc.batched_row_loader(_Table(N_BKT), _Sized(()), batch_size=BS_BKT, seed=4, bucket_pool=POOL)
    rows = [r for b in (next(it) for _ in range(N_BKT // BS_BKT)) for r in rows_of(b)]
    check(len(set(rows)) == len(rows) == N_BKT - 1 and rows != sorted(rows, key=lambda r: 3 + r % 5),
          f"a bucketed epoch: every row but the dropped one once, not in length order ({rows[:8]}...)")  # fmt: skip


def check_personaplex_bucketed_loader_seeks():
    """PersonaPlex ``build_data_loader(bucket_pool=...)`` (the launcher's ``length_bucket_pool``) seeks; before
    2026-12-23 it raised on ``skip_batches`` and the launcher turned the seek off."""
    import speech_llm.full_duplex.moshi_family.personaplex.train_data as ptd

    class Tok:
        n_q = 16

        def build_codes(self, assistant, user, sample_rate, alignments, system_prompt=None, voice_codes=None):
            t = 3 + assistant % 5
            return torch.full((2, t), float(assistant)), torch.ones(t, dtype=torch.bool)

    with _patched(
        ptd,
        read_arrow_table=lambda path: _RowTable(N_ROWS),
        is_codes_table=lambda table: False,
        decode_duplex_row=lambda table, i: (i, None, 24000, []),
    ):
        for k in (K, 12):  # mid-pool (7 = pool 2, drop 1) and at a pool boundary
            kw = {"batch_size": BS, "seed": 3, "bucket_pool": 4, "item_rng": "per_item_rank"}
            _seek_checks(f"PersonaPlex build_data_loader(bucket_pool=4), skip {k}",
                         lambda s, kw=kw: ptd.build_data_loader("x", Tok(), skip_batches=s, **kw), k=k)  # fmt: skip


def _resume_matches(label, make, skips, tail=4, whole=False):
    """``make(skip, log)`` -> batches; the rows ``rows_of`` reads (``whole``: every tensor). Fresh vs killed + resumed
    at every skip."""
    fresh = _rows(make(0, None), max(skips) + tail, whole)
    bad = [s for s in skips if _killed_and_resumed(make, s, tail=tail, whole=whole) != fresh[s : s + tail]]
    check(not bad, f"{label}: resumes {list(skips)} after failed rows == the uninterrupted stream (mismatches {bad})")


def check_failed_rows_through_the_loaders():
    """Each architecture's REAL loader wrapper with the decode stubbed (rows in ``BAD`` raise), driven with the
    ledger: PersonaPlex ``build_data_loader`` and ``build_knowledge_mix_loader`` (three row streams, item_rng
    "stream"), MoshiRAG ``build_data_loader``, base Moshi ``build_data_loader`` (one corpus) and
    ``build_mixed_data_loader`` (two, also with per-item draws: rows AND draws)."""
    import types

    import speech_llm.full_duplex.moshi_family.personaplex.train_data as ptd
    import speech_llm.full_duplex.moshi_family.training.moshi_train_data as mtd
    import speech_llm.full_duplex.moshi_family.training.moshirag_train_data as mrd
    import speech_llm.full_duplex.moshi_family.training.train_data_common as tdc

    tdc.logger.disabled = mtd.logger.disabled = True

    def decode(t, i):
        if i in BAD:
            raise ValueError(f"row {i} is broken")
        return i, None, 24000, []

    class PTok:
        n_q = 16

        def build_codes(self, assistant, user, sample_rate, alignments, system_prompt=None, voice_codes=None):
            return torch.full((2, 3), float(assistant)), torch.ones(3, dtype=torch.bool)

    with _patched(ptd, read_arrow_table=lambda path: _RowTable(N_FAIL), is_codes_table=lambda table: False,
                  decode_duplex_row=decode):  # fmt: skip
        _resume_matches("PersonaPlex build_data_loader", lambda skip, log: ptd.build_data_loader(
            "x", PTok(), batch_size=BS_FAIL, seed=3, skip_batches=skip, failed_rows_log=log), range(0, 20, 3))

    sizes = {"p": 30, "k": 23, "a": 19}
    bad_of = {"primary": {3, 11, 17, 26}, "knowledge": {2, 9}, "aux": {5}}

    def builder(table, tok, *, source, **_):
        def build(i, rng):
            float(rng.random())  # a real build draws (swap, augmentation) before it can fail
            if i in bad_of[source]:
                raise ValueError(f"{source} row {i} is broken")
            return torch.full((2, 3), float(i) + {"primary": 0, "knowledge": 1000, "aux": 2000}[source]), torch.ones(3)

        return build

    def mix(skip, log, aux=True):
        return ptd.build_knowledge_mix_loader("p", "k", None, batch_size=BS_FAIL, share=0.3, seed=4, skip_batches=skip,
                                              failed_rows_log=log, **({"aux_path": "a", "aux_share": 0.25} if aux
                                                                      else {}))  # fmt: skip

    with _patched(ptd, read_arrow_table=lambda path: _RowTable(sizes[path]), persona_item_builder=builder,
                  _check_knowledge_corpus=lambda *a, **k: None, _check_aux_mix=lambda *a, **k: None):  # fmt: skip
        _resume_matches("PersonaPlex build_knowledge_mix_loader (2 streams)", lambda s, log: mix(s, log, aux=False),
                        range(0, 25, 4))  # fmt: skip
        _resume_matches("PersonaPlex build_knowledge_mix_loader (3 streams)", mix, range(0, 25, 4))
        with source_mutant(tdc, "_stream_state", "skip_items = ledger.position_of(int(skip_items))", "pass"):
            fresh = _rows(mix(0, None), 24)
            moved = [s for s in range(0, 20, 4) if _killed_and_resumed(mix, s, tail=4) != fresh[s : s + 4]]
        check(moved, f"can fail: the mix's row streams with the ledger ignored (before) -> resumes {moved} differ")

    class RTok:
        def build_codes(self, assistant, user, sample_rate, alignments, reference, *, encode_reference, rng):
            return torch.full((2, 3), float(assistant)), torch.ones(3, dtype=torch.bool), torch.zeros(3, 4)

    with _patched(mrd, read_arrow_table=lambda path: _RowTable(N_FAIL), decode_duplex_row=decode):
        _resume_matches("MoshiRAG build_data_loader", lambda skip, log: mrd.build_data_loader(
            "x", RTok(), None, batch_size=BS_FAIL, seed=3, skip_batches=skip, failed_rows_log=log), range(0, 20, 3))

    def codes_item(corpus, i, tok, rng):
        draw = float(rng.random())  # stamped into the mask: a per-item resume must reproduce it
        if i in BAD:
            raise ValueError(f"row {i} is broken")
        return torch.full((2, 3), float(i) + (1000 if corpus.path == "m2" else 0)), torch.full((3,), draw)

    mtok = types.SimpleNamespace(cfg=types.SimpleNamespace())
    with _patched(mtd, read_arrow_table=lambda path: _RowTable({"m1": N_FAIL, "m2": 17}[path]),
                  is_codes_table=lambda t: True, _codes_item=codes_item):  # fmt: skip
        _resume_matches("Moshi build_data_loader", lambda skip, log: mtd.build_data_loader(
            "m1", mtok, batch_size=BS_FAIL, seed=3, skip_batches=skip, failed_rows_log=log), range(0, 20, 3))
        _resume_matches("Moshi build_mixed_data_loader (2 corpora)", lambda skip, log: mtd.build_mixed_data_loader(
            [("m1", 0.6), ("m2", 0.4)], mtok, batch_size=BS_FAIL, seed=3, skip_batches=skip, failed_rows_log=log),
            range(0, 20, 3))  # fmt: skip
        _resume_matches("Moshi build_mixed_data_loader, item_rng per_item_rank (rows AND draws)",
                        lambda skip, log: mtd.build_mixed_data_loader(
                            [("m1", 0.6), ("m2", 0.4)], mtok, batch_size=BS_FAIL, seed=3, skip_batches=skip,
                            failed_rows_log=log, item_rng="per_item_rank"), range(0, 20, 3), whole=True)  # fmt: skip
        with source_mutant(mtd, "build_mixed_data_loader", "ledger = None if failed_rows_log is None else",
                           "ledger = None if True else"):
            fresh = _rows(mtd.build_data_loader("m1", mtok, batch_size=BS_FAIL, seed=3), 14)
            got = _killed_and_resumed(lambda skip, log: mtd.build_data_loader(
                "m1", mtok, batch_size=BS_FAIL, seed=3, skip_batches=skip, failed_rows_log=log), 10, tail=4)
            check(got != fresh[10:14], "can fail: Moshi with the ledger ignored (before) re-yields rows")


def ledger_problems(src) -> list:
    """[] if the adapter's ``make_loader`` passes ``failed_rows_log=`` to every real loader it calls (a callee named
    ``*loader``, ``*loader_factory``, ``micro_batches``; not the synthetic one, whose rows never fail)."""
    import ast

    fns = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "make_loader"]
    if len(fns) != 1:
        return ["no make_loader"]

    def name(f):
        return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")

    loaders = [c for c in ast.walk(fns[0]) if isinstance(c, ast.Call) and name(c.func) != "synthetic_stage0_loader"
               and (name(c.func).endswith(("loader", "loader_factory")) or name(c.func) == "micro_batches")]
    if not loaders:
        return ["make_loader builds no loader"]
    return [f"line {c.lineno}: no failed_rows_log=" for c in loaders
            if not any(k.arg == "failed_rows_log" for k in c.keywords)]  # fmt: skip


def check_every_launcher_keeps_its_ledger():
    """Every launcher's ``make_loader`` hands its loaders a ledger (Haru: under ``resume_failed_rows``), the RL SFT
    anchor its ``build_data_loader``. CAN FAIL: a launcher's ledger dropped is flagged."""
    import ast

    srcs = _launcher_sources()
    for r in ("personaplex/finetune_launcher.py", "moshirag_finetune_launcher.py", "moshi_finetune_launcher.py",
              "haru/finetune_launcher.py", "audex/finetune_launcher.py"):  # fmt: skip
        probs = ledger_problems(srcs[r])
        check(not probs, f"{r}: make_loader passes failed_rows_log to every loader {probs or ''}")
    old = ", failed_rows_log=self.k.out_dir / \"loader_failed_rows\""
    src = srcs["moshi_finetune_launcher.py"]
    check(old in src and ledger_problems(src.replace(old, "", 1)), "can fail: base Moshi without the ledger is flagged")
    anchor = (SETUP / "recipe/speech_llm/full_duplex/moshi_family/rl/sft_anchor.py").read_text()
    calls = [c for c in ast.walk(ast.parse(anchor)) if isinstance(c, ast.Call)
             and getattr(c.func, "id", None) == "build_data_loader"]  # fmt: skip
    check(len(calls) == 1 and any(k.arg == "failed_rows_log" and "anchor_failed_rows_log" in ast.unparse(k.value)
                                  for k in calls[0].keywords),
          "RL SFT anchor: build_data_loader(failed_rows_log=anchor_failed_rows_log(...))")  # fmt: skip
    haru = ast.parse((SETUP / "recipe/speech_llm/full_duplex/moshi_family/haru/sft.py").read_text())
    for cls in ("HaruSftAnchorRt", "HaruIsftAnchorRt"):
        node = next(n for n in haru.body if isinstance(n, ast.ClassDef) and n.name == cls)
        calls = [c for c in ast.walk(node) if isinstance(c, ast.Call)
                 and getattr(c.func, "id", None) in ("row_item_stream", "mixed_items")]  # fmt: skip
        check(len(calls) == 1 and any(k.arg == "failed_rows_log" for k in calls[0].keywords),
              f"RL {cls}: its item stream gets failed_rows_log")  # fmt: skip


def check_moshi_mix_collate_error_raises():
    """Base Moshi's mixed loader guards only a row's build: a collate error raises. Before (2026-12-08 review), the
    pre-encoded branch collated inside the row's try: the error counted as a failed row, the full batch was never
    cleared and the loader never yielded again (an infinite stream spun to OOM). CAN FAIL: rows built past the
    first batch."""
    import types

    import speech_llm.full_duplex.moshi_family.training.moshi_train_data as mtd

    built = []

    def codes_item(corpus, i, tok, rng):
        built.append(i)
        return torch.full((2, 3), float(i)), torch.ones(3)

    def broken_collate(batch):
        raise RuntimeError("collate broke")

    mtok = types.SimpleNamespace(cfg=types.SimpleNamespace())
    with _patched(mtd, read_arrow_table=lambda path: _RowTable(N_FAIL), is_codes_table=lambda t: True,
                  _codes_item=codes_item, collate_codes=broken_collate):  # fmt: skip
        err = None
        try:
            next(mtd.build_mixed_data_loader([("m1", 1.0)], mtok, batch_size=BS_FAIL, seed=3, infinite=False))
        except RuntimeError as e:
            err = str(e)
    check(err == "collate broke" and len(built) == BS_FAIL,
          f"Moshi mix: a collate error raises at the first batch ({err!r} after {len(built)} rows built)")  # fmt: skip


def main():
    for fn in (
        check_seek_matches_uninterrupted,
        check_non_vacuous,
        check_fresh_runs_untouched,
        check_seek_across_an_epoch_boundary,
        check_personaplex_loader_seeks,
        check_moshirag_loader_seeks,
        check_audex_loaders_seek,
        check_every_launcher_seeks_by_steps_times_grad_accum,
        check_failed_rows_resume,
        check_no_failures_seek_unchanged,
        check_failed_rows_through_the_loaders,
        check_every_launcher_keeps_its_ledger,
        check_moshi_mix_collate_error_raises,
        check_bucketed_resume,
        check_personaplex_bucketed_loader_seeks,
    ):
        print(f"\n== {fn.__name__}")
        fn()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}):")
        for f in FAILURES:
            print("  - " + f)
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()

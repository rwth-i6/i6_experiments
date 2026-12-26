"""Guard: SFT item draws are rank- and resume-exact under ``item_rng="per_item_rank"`` (bug triage 2026-12-07, A15).

The bug: the PersonaPlex / base-Moshi / MoshiRAG SFT loaders and the RL SFT anchors built every item from ONE
generator per loader, ``default_rng(seed)``, the same on every DDP rank (a multi-GPU step's ranks drew the same swap /
prompt / user-variant / window draws for their items) and seeded afresh on a resume (a resumed run got the fresh run's
rows with other draws). ``item_rng="per_item_rank"`` (new arms: ``POLICY_2026_12_07`` / ``RL2_POLICY_2026_12_07``)
draws item ``q`` of a rank's stream from ``item_rng_at(seed, q, rank)``; ``"stream"`` (absent) stays bit-identical.

Each loader is driven for real (table reads and decode stubbed by a toy item that records its row and two draws):

  [1] ``train_data_common.batched_row_loader``, 4 ranks: per_item_rank rows == stream rows (the sharding is unchanged;
      an epoch's rank strides partition the rows); the ranks' draws differ at every slot (stream: identical, the old
      behaviour); a resume at ``skip_batches`` k inside and across epochs == the fresh stream from batch k, rows AND
      draws (stream: the rows only); a position's draws differ between epochs; stream == a hand-written reference.
  [2] PersonaPlex ``build_data_loader`` and ``build_knowledge_mix_loader`` (primary + knowledge + aux streams): resume
      and rank as [1]; the concatenation's generators take the rank.
  [3] PersonaPlex launcher: ``train_loader_args`` reads ``item_rng`` (absent = stream, unknown refused),
      ``make_train_loader`` hands it to both loaders.
  [4] base Moshi ``build_mixed_data_loader`` (one corpus and a mix): resume and rank; the launcher reads the key and
      its loader factory passes it.
  [5] MoshiRAG ``build_data_loader``: resume and rank; the adapter's ``make_loader`` passes ``item_rng``.
  [6] Policy: ``launcher_fix_hparams`` gives ``item_rng`` from POLICY_2026_12_07 to the five SFT families only, the
      renderer writes it as the launcher reads it.
  [7] RL: ``SftAnchor`` / ``HaruSftAnchor`` default "stream" and hash nothing at it; ``check_anchor_item_rng``
      refuses a stream anchor at RL2_POLICY_2026_12_07 (also inside an ``AnchorMix``); the real runtimes
      ``SftAnchorRt`` / ``HaruSftAnchorRt`` resume their draws exactly under per_item_rank.
  [9] spj2 (A15 part 3): a comparison table refuses models whose self-play exchange differs (PersonaPlex aligned / 2
      frames late / a waveform family): an aligned new arm against a pinned reference would confound the model with
      the timing fix.
  [8] CAN FAIL (``--mutants``): source edits of the real modules each fail a check: the rank ignored, epochs not
      counted, the Moshi loader keeping its one generator, the concatenation without the rank, the RL policy check off,
      and the knob dropped by the PersonaPlex plain / mix loader, its launcher, the MoshiRAG adapter or an RL anchor.

Run from the setup root (CPU, ~1 min; ``--mutants`` ~10 min):
    CUDA_HOME=/usr .venv/bin/python \
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/policy/check_sft_item_rng.py [--mutants]
"""

import contextlib
import importlib
import inspect
import itertools
import logging
import os
import pathlib
import sys
import tempfile
import types
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
for _p in (SETUP / "recipe", SETUP / "recipe" / "sisyphus", SETUP / "recipe" / "speech_llm" / "full_duplex"):
    sys.path.insert(0, str(_p))
os.environ.setdefault("CUDA_HOME", "/usr")

import numpy as np  # noqa: E402
import torch  # noqa: E402

FAILS: list[str] = []
WORLD, N_ROWS, BS, SEED = 4, 60, 3, 5
MODES = ("stream", "per_item", "per_item_rank")


def check(ok, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


@contextlib.contextmanager
def patched(module, **attrs):
    old = {k: getattr(module, k) for k in attrs}
    try:
        for k, v in attrs.items():
            setattr(module, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


@contextlib.contextmanager
def rank(r: int, world: int = WORLD):
    old = {k: os.environ.get(k) for k in ("RANK", "WORLD_SIZE")}
    os.environ["RANK"], os.environ["WORLD_SIZE"] = str(r), str(world)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class Table:
    def __init__(self, n):
        self.num_rows, self.column_names = n, []


def toy_item(tag: float = 0.0):
    """A build_item: codes row 0 = the table row (+ ``tag``), row 1 = two draws of the item's generator."""

    def build(row, rng):
        codes = torch.tensor([[int(row + tag)] * 2, [int(rng.integers(1 << 30)), int(rng.integers(1 << 30))]])
        return codes, torch.ones(2, dtype=torch.bool)

    return build


def take(it, n: int) -> list:
    return [tuple(t.clone() for t in b[:2]) for b in itertools.islice(it, n)]


def rows(batches) -> list:
    return [b[0][:, 0, 0].tolist() for b in batches]


def draws(batches) -> list:
    return [b[0][:, 1, :].tolist() for b in batches]


def same(a, b) -> bool:
    return rows(a) == rows(b) and draws(a) == draws(b)


def resume_and_rank(label: str, make, *, ks=(4, 23), n: int = 30, tail: int = 6, world: int = WORLD) -> None:
    """``make(item_rng, skip)`` -> a batch iterator (under the current RANK). Resume at each ``k`` == fresh[k:], rows
    and draws, for per_item_rank (stream: rows only, draws differ); the ranks' draws differ under per_item_rank at
    every batch and match under stream."""
    fresh = {}
    for m in ("stream", "per_item_rank"):
        for r in range(world):
            with rank(r, world):
                fresh[m, r] = take(make(m, 0), n)
    for k in ks:
        bad, old_rows, old_draws = [], True, True
        for r in range(world):
            with rank(r, world):
                new = take(make("per_item_rank", k), tail)
                old = take(make("stream", k), tail)
            if not same(new, fresh["per_item_rank", r][k : k + tail]):
                bad.append(r)
            old_rows &= rows(old) == rows(fresh["stream", r][k : k + tail])
            old_draws &= draws(old) == draws(fresh["stream", r][k : k + tail])
        check(not bad, f"{label}: per_item_rank resume at batch {k} == the fresh stream, rows and draws (bad: {bad})")
        check(old_rows and not old_draws, f"{label}: stream resume at {k}: same rows, other draws (the A15 restart)")
    per_rank = [draws(fresh["per_item_rank", r]) for r in range(world)]
    distinct = all(len({tuple(map(tuple, per_rank[r][i])) for r in range(world)}) == world for i in range(n))
    same_old = all(draws(fresh["stream", r]) == draws(fresh["stream", 0]) for r in range(world))
    same_rows = all(rows(fresh["stream", r]) == rows(fresh["per_item_rank", r]) for r in range(world))
    check(
        distinct and same_old and same_rows,
        f"{label}: per_item_rank draws differ across the {world} ranks at every "
        f"batch ({distinct}); stream draws are the same on all ranks ({same_old}); rows unchanged ({same_rows})",
    )


# ------------------------------------------------------------------------------------------------ [1]
def check_batched_row_loader() -> None:
    from speech_llm.full_duplex.moshi_family.training.train_data_common import batched_row_loader

    def make(m, skip, seed=SEED):
        return batched_row_loader(Table(N_ROWS), toy_item(), batch_size=BS, seed=seed, skip_batches=skip, item_rng=m)

    # 60 rows / 4 ranks = 15 per rank = 5 batches per epoch: k = 23 is 4 epochs + 3 batches
    resume_and_rank("[1] batched_row_loader", make)
    with rank(1):
        b = take(make("per_item", 0), 10)
        b2 = take(make("per_item", 7), 3)
        r0 = take(make("per_item", 0), 10)
    check(same(b2, b[7:10]), "[1] per_item resume at 7 == the fresh stream")
    check(draws(r0[:5]) != draws(r0[5:10]), "[1] a rank's positions draw anew each epoch (epochs counted)")
    # one epoch: the 4 ranks' rows partition the table (the stride is untouched)
    ep = []
    for r in range(WORLD):
        with rank(r):
            ep += [x for b in rows(take(make("per_item_rank", 0), 5)) for x in b]
    check(sorted(ep) == list(range(N_ROWS)), "[1] an epoch's rank strides partition the rows")
    # stream mode == the old semantics by hand: permutation and items from two default_rng(seed)
    with rank(2):
        got = take(make("stream", 0), 12)
    perm, it_rng, want = np.random.default_rng(SEED), np.random.default_rng(SEED), []
    while len(want) < 12:
        mine = perm.permutation(N_ROWS)[2::WORLD]
        items = [toy_item()(int(r), it_rng) for r in mine]
        want += [tuple(torch.stack(x) for x in zip(*items[i : i + BS])) for i in range(0, len(items) - BS + 1, BS)]
    check(rows(got) == rows(want[:12]) and draws(got) == draws(want[:12]), "[1] stream == the hand-written old loader")


# ------------------------------------------------------------------------------------------------ [2]
def check_personaplex_loaders() -> None:
    import speech_llm.full_duplex.internal_models.personaplex.train_data as ptd

    def builder(table, tok, **kw):
        return toy_item({"knowledge": 1000.0, "aux": 2000.0}.get(kw.get("source"), 0.0))

    with patched(
        ptd,
        read_arrow_table=lambda p: Table(N_ROWS),
        persona_item_builder=builder,
        _check_knowledge_corpus=lambda *a, **k: None,
        _check_aux_mix=lambda *a, **k: None,
    ):
        resume_and_rank(
            "[2] PersonaPlex build_data_loader",
            lambda m, k: ptd.build_data_loader("x", None, batch_size=BS, seed=SEED, skip_batches=k, item_rng=m),
        )
        resume_and_rank(
            "[2] PersonaPlex build_knowledge_mix_loader (3 streams)",
            lambda m, k: ptd.build_knowledge_mix_loader(
                "x",
                "y",
                None,
                batch_size=5,
                share=0.4,
                seed=SEED,
                skip_batches=k,
                item_rng=m,
                aux_path="z",
                aux_share=0.2,
            ),
        )
        import speech_llm.full_duplex.moshi_family.corpora.knowledge_concat as kc

        seen = []

        def fake_concat(table, meta, tok, rows_stream, *, seed, **kw):
            seen.append(list(seed))
            return iter(())

        with patched(
            kc,
            knowledge_concat_stream=fake_concat,
            ConcatMeta=types.SimpleNamespace(load=lambda *a: None),
            ConcatCfg=types.SimpleNamespace(from_dict=lambda d: None),
        ):
            for m in ("stream", "per_item_rank"):
                with rank(3), contextlib.suppress(StopIteration, RuntimeError):
                    mix = ptd.build_knowledge_mix_loader(
                        "x",
                        "y",
                        None,
                        batch_size=5,
                        share=0.4,
                        seed=SEED,
                        knowledge_meta="m",
                        knowledge_concat={},
                        item_rng=m,
                    )
                    next(mix)
        check(
            len(seen) == 2 and seen[0] == seen[1][:-1] and seen[1][-1] == 3,
            f"[2] the concatenation's seed: unchanged under stream, + the rank under per_item_rank {seen}",
        )


# ------------------------------------------------------------------------------------------------ [3]
def check_personaplex_launcher() -> None:
    import speech_llm.full_duplex.internal_models.personaplex.finetune_launcher as fl
    import speech_llm.full_duplex.internal_models.personaplex.train_data as ptd

    base = {"train_data": "x", "silence_frames": 6}
    la = {
        m: fl.train_loader_args({**base, **({} if m is None else {"item_rng": m})}).item_rng
        for m in (None, "stream", "per_item_rank")
    }
    try:
        fl.train_loader_args({**base, "item_rng": "per_rank"})
        refused = False
    except AssertionError:
        refused = True
    check(
        la == {None: "stream", "stream": "stream", "per_item_rank": "per_item_rank"} and refused,
        f"[3] train_loader_args reads item_rng (absent = stream; unknown refused: {refused}) {la}",
    )
    got = {}

    def cap(name):
        def f(*a, **kw):
            got[name] = kw.get("item_rng")
            return iter(())

        return f

    a = fl.train_loader_args({**base, "item_rng": "per_item_rank"})
    k = fl.train_loader_args({**base, "item_rng": "per_item_rank", "knowledge_data": "y", "knowledge_share": 0.3})
    with patched(ptd, build_data_loader=cap("plain"), build_knowledge_mix_loader=cap("mix")):
        fl.make_train_loader(a, None, prefetch=False)
        fl.make_train_loader(k, None, prefetch=False)
    check(got == {"plain": "per_item_rank", "mix": "per_item_rank"}, f"[3] make_train_loader passes it on {got}")


# ------------------------------------------------------------------------------------------------ [4]
def check_moshi() -> None:
    import speech_llm.full_duplex.internal_models.moshi.finetune_launcher as ml
    import speech_llm.full_duplex.moshi_family.training.moshi_train_data as mtd

    class Corpus:
        index_stream = mtd._Corpus.index_stream

        def __init__(self, path, weight, wsec, **_):
            self.path, self.weight, self.label, self.is_codes = path, weight, path, True
            self.n = {"a": N_ROWS, "b": 37}[path]
            self.rows = np.arange(self.n)

    def codes_item(corpus, row, tok, rng):
        return toy_item(1000.0 * (corpus.path == "b"))(row, rng)

    with patched(mtd, _Corpus=Corpus, _codes_item=codes_item, _refuse_unsupported_options=lambda *a: None):
        resume_and_rank(
            "[4] base Moshi build_data_loader",
            lambda m, k: mtd.build_data_loader("a", None, batch_size=BS, seed=SEED, skip_batches=k, item_rng=m),
        )
        resume_and_rank(
            "[4] base Moshi build_mixed_data_loader (2 corpora)",
            lambda m, k: mtd.build_mixed_data_loader(
                [("a", 2.0), ("b", 1.0)], None, batch_size=BS, seed=SEED, skip_batches=k, item_rng=m
            ),
        )
    knobs = (
        ml._read_schedule_knobs({}, False)["item_rng"],
        ml._read_schedule_knobs({"item_rng": "per_item_rank"}, False)["item_rng"],
    )
    kn = types.SimpleNamespace(
        data_mix=None,
        data_path="a",
        window_sec=None,
        per_gpu_batch=2,
        seed=1,
        holdout_every=0,
        pack_to_window=False,
        pack_gap_min=0.5,
        pack_gap_max=3.0,
        item_rng="per_item_rank",
        mix_stream="shared",
        prefetch_batches_depth=0,
        max_steps=10,
        grad_accum=1,
    )
    f1, _ = ml._make_loader_factory(kn, None, world=1, log=lambda *a: None)
    kn.data_mix = [{"path": "a", "weight": 1.0}, {"path": "b", "weight": 1.0}]
    f2, _ = ml._make_loader_factory(kn, None, world=1, log=lambda *a: None)
    check(
        knobs == ("stream", "per_item_rank")
        and f1.keywords.get("item_rng") == f2.keywords.get("item_rng") == "per_item_rank",
        f"[4] the launcher reads item_rng {knobs} and both loader factories pass it",
    )


# ------------------------------------------------------------------------------------------------ [5]
def check_moshirag() -> None:
    import speech_llm.full_duplex.external_models.moshirag.finetune_launcher as rl
    import speech_llm.full_duplex.moshi_family.training.moshirag_train_data as mrd

    class Tok:
        def build_codes(self, assistant, user, sr, alignments, reference, *, encode_reference, rng):
            return toy_item()(assistant, rng)

    logging.disable(logging.WARNING)  # "no reference column" once per loader built
    with patched(mrd, read_arrow_table=lambda p: Table(N_ROWS), decode_duplex_row=lambda t, i: (i, None, 24000, [])):
        resume_and_rank(
            "[5] MoshiRAG build_data_loader",
            lambda m, k: mrd.build_data_loader("x", Tok(), None, batch_size=BS, seed=SEED, skip_batches=k, item_rng=m),
        )
    logging.disable(logging.NOTSET)
    got = {}
    ad = rl.MoshiRagAdapter(
        types.SimpleNamespace(
            data_path="x",
            per_gpu_batch=2,
            seed=1,
            reference_key="r",
            item_rng="per_item_rank",
            out_dir=pathlib.Path(tempfile.mkdtemp(dir=_RUN_DIRS.name)),  # the run dir: the failed-row ledger's
        )
    )
    ad.tok = None
    with patched(mrd, build_data_loader=lambda *a, **kw: got.update(kw) or iter(())):
        ad.make_loader(skip_batches=3)
    check(
        got.get("item_rng") == "per_item_rank" and got.get("skip_batches") == 3,
        f"[5] MoshiRagAdapter.make_loader passes item_rng {got.get('item_rng')!r}",
    )


# ------------------------------------------------------------------------------------------------ [6]
def check_policy() -> None:
    import yaml

    from i6_experiments.users.dorian_koch.speech_llm.lib.finetune_adapters import render_launcher_fix_keys
    import speech_llm.full_duplex.internal_models.personaplex.finetune_launcher as fl
    from speech_llm.full_duplex.sis_recipe.doriank import policies as pol

    fams = ("personaplex_lib_lora", "personaplex_lib_full", "moshi_lib", "moshi_lib_full", "moshirag_lib")
    others = ("audex_stage0", "audex_stage1", "rl_grpo")
    new = {f: pol.launcher_fix_hparams(pol.POLICY_2026_12_07, f).get("item_rng") for f in fams + others}
    old = {f: pol.launcher_fix_hparams(pol.POLICY_2026_12_05, f).get("item_rng") for f in fams}
    check(
        all(new[f] == "per_item_rank" for f in fams)
        and not any(new[f] for f in others)
        and not any(old.values())
        and pol.POLICY_LATEST >= pol.POLICY_2026_12_07,
        f"[6] launcher_fix_hparams: item_rng from POLICY_2026_12_07 for the SFT families only {new}; none at 12-05",
    )
    y = render_launcher_fix_keys({"item_rng": "per_item_rank"}, ("item_rng",), who="guard")
    read = fl.train_loader_args({"train_data": "x", "silence_frames": 6, **yaml.safe_load(y)}).item_rng
    check(read == "per_item_rank", f"[6] rendered {y.strip()!r} reads back as {read!r}")


# ------------------------------------------------------------------------------------------------ [7]
def check_rl() -> None:
    from speech_llm.full_duplex.common.rl_spec import components as C
    from speech_llm.full_duplex.common.rl_spec import job as J
    from speech_llm.full_duplex.common.rl_spec import policy as P

    kw = {"name": "a", "data": "/x", "weight": 1.0}
    sft = C.SftAnchor(loss={}, **kw)
    haru = C.HaruSftAnchor(**{**kw, "name": "h"}, **C.HARU_TEXT_LAYOUT)
    check(
        sft.item_rng == haru.item_rng == "stream"
        and "item_rng" not in sft.hash_dict()
        and "item_rng" not in haru.hash_dict()
        and "item_rng" in C.SftAnchor(loss={}, item_rng="per_item_rank", **kw).hash_dict(),
        "[7] SftAnchor / HaruSftAnchor default stream and hash nothing at it",
    )

    def refused(policy, anchor):
        try:
            J.check_anchor_item_rng(policy, types.SimpleNamespace(sft_anchor=anchor))
            return False
        except ValueError:
            return True

    new = P.RL2_POLICY_2026_12_07
    good = C.SftAnchor(loss={}, item_rng="per_item_rank", **kw)
    mix = C.AnchorMix(name="m", parts=(good, haru))
    table = (
        refused(new, sft),
        refused(new, good),
        refused(new, mix),
        refused(P.RL2_POLICY_2026_12_05, sft),
        refused(new, None),
        P.anchor_item_rng(new),
        P.anchor_item_rng(P.RL2_POLICY_2026_12_05),
    )
    check(
        table == (True, False, True, False, False, "per_item_rank", "stream") and P.RL2_POLICY_LATEST >= new,
        f"[7] check_anchor_item_rng: refuses stream at 12-07 (alone / in a mix), not at 12-05 {table}",
    )
    rt_resume("[7] SftAnchorRt", make_sft_rt)
    rt_resume("[7] HaruSftAnchorRt", make_haru_rt)


# the runtimes' run dirs (their failed-row ledgers): subdirs of one temp dir, removed at exit
_RUN_DIRS = tempfile.TemporaryDirectory(prefix="sft_item_rng_")


def make_sft_rt(item_rng: str, start_step: int):
    import speech_llm.full_duplex.internal_models.personaplex.finetune_launcher as fl
    import speech_llm.full_duplex.internal_models.personaplex.eval.heldout_loss as hl
    import pyarrow as pa

    import speech_llm.full_duplex.internal_models.personaplex.train_data as ptd
    import speech_llm.full_duplex.moshi_family.training.train_data_common as tdc
    from speech_llm.full_duplex.moshi_family.rl.sft_anchor import SftAnchorRt

    spec = types.SimpleNamespace(
        loss={},
        data="x",
        batch=BS,
        seed=SEED,
        system_prompt_key=None,
        voice_codes_key=None,
        swap_channels=True,
        stored_user_augment=True,
        rows=None,
        row_weights=None,
        word_spans=None,
        weight=1.0,
        micro_batch=1,
        item_rng=item_rng,
        name=None,
        strip_prompt_prefix=None,
    )
    # the run dir (rl.v2.build.Ctx.out_dir) holds the loader's failed-row ledger: a temp dir here
    run_dir = tempfile.mkdtemp(dir=_RUN_DIRS.name)
    tok = types.SimpleNamespace(cfg=types.SimpleNamespace(default_system_prompt=""))  # the prompt callback's default
    ctx = types.SimpleNamespace(device="cpu", log=lambda *a: None, out_dir=run_dir)
    with (
        patched(hl, make_tokenizer=lambda *a: tok, make_loss_step=lambda *a, **k: None),
        patched(fl, _ForwardTrain=lambda lm: None),
        patched(ptd, read_arrow_table=lambda p: Table(N_ROWS), persona_item_builder=lambda t, tok, **k: toy_item()),
        # the runtime's own codes-or-waveform probe (a waveform corpus here)
        patched(tdc, read_arrow_table=lambda p: pa.table({"x": list(range(N_ROWS))})),
    ):
        rt = SftAnchorRt(spec, ctx, lm=types.SimpleNamespace(dep_q=16), start_step=start_step)
        first = next(rt.loader)  # the loader reads its table lazily: inside the stubs
    return itertools.chain([first], rt.loader)


def make_haru_rt(item_rng: str, start_step: int):
    import pyarrow as pa

    import speech_llm.full_duplex.internal_models.haru.sft as hs
    import speech_llm.full_duplex.moshi_family.training.train_data_common as tdc

    spec = types.SimpleNamespace(
        data="x",
        rows=None,
        row_weights=None,
        word_spans=None,
        word_weight_numerator_only=False,
        seed=SEED,
        batch=BS,
        item_rng=item_rng,
        name=None,
        weight=1.0,
        audio_weight=1.0,
        micro_batch=1,
        window_s=60.0,
        text_offset=-1,
        text_eop=True,
        text_space=True,
        word_overlap="shift",
        text_pad_weight=0.3,
    )
    lm = types.SimpleNamespace(device="cpu")
    with (
        patched(tdc, read_arrow_table=lambda p: pa.table({"x": list(range(N_ROWS))})),
        patched(hs, HaruAnchorItems=lambda table, adapter, spec, **k: toy_item()),
    ):
        rt = hs.HaruSftAnchorRt(
            spec,
            types.SimpleNamespace(log=lambda *a: None, out_dir=tempfile.mkdtemp(dir=_RUN_DIRS.name)),
            lm=lm,
            start_step=start_step,
            adapter=types.SimpleNamespace(model=lm),
        )
    return (tuple(torch.stack(x) for x in zip(*b)) for b in rt.batches)


def rt_resume(label: str, make) -> None:
    """One step = one batch of the anchor; resume at step k == the fresh anchor's batch k, rows and draws
    (per_item_rank; stream: other draws)."""
    k, tail = 7, 4
    with rank(0, 1):
        fresh = {m: take(make(m, 0), k + tail) for m in ("stream", "per_item_rank")}
        new, old = take(make("per_item_rank", k), tail), take(make("stream", k), tail)
    check(
        same(new, fresh["per_item_rank"][k:])
        and rows(old) == rows(fresh["stream"][k:])
        and draws(old) != draws(fresh["stream"][k:]),
        f"{label}: per_item_rank resume at step {k} == the uninterrupted anchor (stream: same rows, other draws)",
    )


# ------------------------------------------------------------------------------------------------ [9]
def check_spj2_alignment() -> None:
    from sisyphus import tk

    from speech_llm.full_duplex.sis_recipe.doriank.tracks.persona import track_persona_spjudge as spj

    def judge():
        return types.SimpleNamespace(out_rows=tk.Path("/x/rows.jsonl"))

    spj.SPJ2_JUDGES.update(guard_a=judge(), guard_b=judge(), guard_c=judge(), guard_h=judge())
    ex = spj._exchange
    spj.SPJ2_EXCHANGE.update(
        guard_a=ex("personaplex", False),
        guard_b=ex("personaplex", False),
        guard_c=ex("personaplex", True),
        guard_h=ex("haru", False),
    )
    try:
        spj.spj2_table("guard_same", ["guard_a", "guard_b"], reference="guard_a")
        same = True
    except AssertionError:
        same = False
    refused = []
    try:
        for other in ("guard_c", "guard_h"):
            try:
                spj.spj2_table(f"guard_mixed_{other}", ["guard_a", other], reference="guard_a")
            except AssertionError:
                refused.append(other)
    finally:
        for t in ("guard_a", "guard_b", "guard_c", "guard_h"):
            spj.SPJ2_JUDGES.pop(t, None)
            spj.SPJ2_EXCHANGE.pop(t, None)
    check(
        same and refused == ["guard_c", "guard_h"],
        f"[9] spj2_table: one exchange accepted ({same}); late vs aligned / waveform refused {refused}",
    )


# ------------------------------------------------------------------------------------------------ [8]
MUTANTS = {
    "rank_ignored": (
        "speech_llm.full_duplex.moshi_family.training.train_data_common",
        "(rank if item_rng == ITEM_RNG_PER_ITEM_RANK else None)",
        "None",
    ),
    "epochs_not_counted": (
        "speech_llm.full_duplex.moshi_family.training.train_data_common",
        "item_rng_at(seed, epoch * rows_per_rank + pos, item_rank) if per_item else rng",
        "item_rng_at(seed, pos, item_rank) if per_item else rng",
    ),
    "ppx_plain_drops_knob": (
        "speech_llm.full_duplex.internal_models.personaplex.train_data",
        "        rows=load_row_subset(train_rows, table.num_rows),\n        item_rng=item_rng,\n",
        "        rows=load_row_subset(train_rows, table.num_rows),\n",
    ),
    "ppx_launcher_drops_knob": (
        "speech_llm.full_duplex.internal_models.personaplex.finetune_launcher",
        "            item_rng=la.item_rng,\n            floor_weight=la.floor_weight,\n",
        "            floor_weight=la.floor_weight,\n",
    ),
    "moshi_one_generator": (
        "speech_llm.full_duplex.moshi_family.training.moshi_train_data",
        "r = item_rng_at(seed, q, item_rank) if per_item else rng",
        "r = rng",
    ),
    "rag_adapter_drops_knob": (
        "speech_llm.full_duplex.external_models.moshirag.finetune_launcher",
        ", item_rng=k.item_rng,\n",
        ",\n",
    ),
    "sft_anchor_drops_knob": (
        "speech_llm.full_duplex.moshi_family.rl.sft_anchor",
        "            item_rng=spec.item_rng,\n",
        "",
    ),
    "mix_knowledge_drops_knob": (
        "speech_llm.full_duplex.internal_models.personaplex.train_data",
        "            rows=load_row_subset(knowledge_rows, knowledge_table.num_rows),\n            item_rng=item_rng,\n",
        "            rows=load_row_subset(knowledge_rows, knowledge_table.num_rows),\n",
    ),
    "concat_without_rank": (
        "speech_llm.full_duplex.internal_models.personaplex.train_data",
        ", *_rank_key(item_rng)]",
        "]",
    ),
    "rl_check_off": ("speech_llm.full_duplex.common.rl_spec.job", '    if want != "stream" and bad:', "    if False:"),
    "spj2_mixed_accepted": (
        "speech_llm.full_duplex.sis_recipe.doriank.tracks.persona.track_persona_spjudge",
        "assert len(set(mixed.values())) == 1, (",
        "assert True, (",
    ),
    "haru_anchor_drops_knob": (
        "speech_llm.full_duplex.internal_models.haru.sft",
        "item_rng=spec.item_rng, failed_rows_log=failed_log)",
        "failed_rows_log=failed_log)",
    ),
}


def run_all() -> None:
    for fn in (
        check_batched_row_loader,
        check_personaplex_loaders,
        check_personaplex_launcher,
        check_moshi,
        check_moshirag,
        check_policy,
        check_rl,
        check_spj2_alignment,
    ):
        print(f"\n== {fn.__name__}", flush=True)
        fn()


def run_mutants() -> int:
    bad = 0
    for name, (modname, old, new) in MUTANTS.items():
        mod = importlib.import_module(modname)
        src = inspect.getsource(mod)
        assert src.count(old) == 1, (name, src.count(old))
        exec(compile(src.replace(old, new), mod.__file__, "exec"), mod.__dict__)
        FAILS.clear()
        try:
            with contextlib.redirect_stdout(open(os.devnull, "w")):
                run_all()
        except Exception as e:  # a crash counts as caught
            FAILS.append(f"crash {e!r}")
        finally:
            exec(compile(src, mod.__file__, "exec"), mod.__dict__)
        print(f"MUTANT {name}: {'caught' if FAILS else 'NOT CAUGHT'} ({len(FAILS)} failing)", flush=True)
        bad += not FAILS
    FAILS.clear()
    return bad


def main() -> None:
    torch.set_default_dtype(torch.float32)
    run_all()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED", flush=True)
        sys.exit(1)
    print("\nall passed", flush=True)
    if "--mutants" in sys.argv and run_mutants():
        sys.exit(1)


if __name__ == "__main__":
    main()

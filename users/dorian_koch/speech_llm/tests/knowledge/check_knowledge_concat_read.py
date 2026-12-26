"""Guard: knowledge concatenation reads its rows through the shared row read (``train_data_common``).

``moshi_family.corpora.knowledge_concat.knowledge_concat_stream`` (with its helpers ``_check_stream_columns`` /
``_read_pieces``) once carried its own copy of the read (codes decode,
stored user-variant draw, prompt and voice columns). It now calls ``read_stored_dialogue`` / ``read_prompt_and_voice``.
Driven for real on a toy codes corpus (``check_haru_sft_anchor.corpus``, one prompt and voice for every row):

  1. ONE READ. The stream calls the shared read and none of the parts it replaced (AST).
  2. PIECES. Per item, every piece's user channel lands at its plan slot and is the row's stored user codes or the
     stored variant an independent replay of the old draw picks (per piece: ``random() < clean_prob`` -> clean, else
     ``integers(n_user_aug)``; per item rng ``[*seed, USER_AUG_TAG, item]``); ``Piece.user_aug`` says which; the
     prompt and voice are the assistant side's. Without ``user_augment``: clean, ``user_aug`` None.
     Covers drawn and clean pieces, gap and barge junctions.
  3. LIST PROMPTS. A per-read prompt LIST column is refused (one prompt per item, shared by its pieces).
  CAN FAIL (``--mutant``, each a mutation of the real stream's or its helpers' source):
  ``aug_off`` (variants never drawn), ``swap_read`` (the stored other channel read as the assistant),
  ``prompt_other`` (prompt and voice of the other side), ``list_ok`` (list prompt column accepted).

moshi_family venv, CPU, ~30 s (setup root or a worktree view)::

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'CUDA_VISIBLE_DEVICES= \\
        PYTHONPATH=recipe \\
        python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/knowledge/check_knowledge_concat_read.py
        [--mutant M]'
"""

import __future__
import argparse
import ast
import inspect
import json
import os
import sys
import tempfile
import textwrap

import numpy as np

HARU_TESTS = os.path.join(os.getcwd(), "recipe/speech_llm/full_duplex/internal_models/haru/tests")
sys.path.insert(0, HARU_TESTS)
import _haru_paths as _haru_paths  # noqa: E402  (check_haru_duplex, check_haru_sft_anchor)
import check_haru_sft_anchor as anc  # noqa: E402

FAILS: list[str] = []
MUTANTS = {
    "aug_off": ("stored_user_augment=aug_rng is not None", "stored_user_augment=False"),
    "swap_read": ("aug_rng, swap=False,", "aug_rng, swap=True,"),
    "prompt_other": (
        "read_prompt_and_voice(table, p.row, None, False,",
        "read_prompt_and_voice(table, p.row, None, True,",
    ),
    "list_ok": ('raise ValueError(f"knowledge concat: {system_prompt_key!r} is a per-read prompt list")', "pass"),
}


def _stream_funcs(kc) -> tuple:
    return kc.knowledge_concat_stream, kc._check_stream_columns, kc._read_pieces


N_ROWS, F, FR, WINDOW, FILLER = 12, 75, 12.5, 300, 40


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


class Tok:
    """The tokenizer surface the stream reads; records what each item is built from."""

    n_q, frame_rate, num_frames = 16, FR, WINDOW
    cfg = argparse.Namespace(onset_floor=False)

    def __init__(self):
        self.items = []

    def build_codes_stored(self, ca, cu, words, *, system_prompt=None, voice_codes=None):
        import torch

        self.items.append({"ca": np.asarray(ca), "cu": np.asarray(cu), "prompt": system_prompt, "voice": voice_codes})
        return torch.zeros(17, 1, dtype=torch.long), torch.ones(1)


def toy(td, *, list_prompt=False):
    """The toy corpus with ONE prompt and voice for all rows (an item's pieces must share them)."""
    import pyarrow as pa

    from speech_llm.full_duplex.moshi_family.training.train_data_common import read_arrow_table

    t = read_arrow_table(anc.corpus(td, n_rows=N_ROWS, frames12=F))
    for col in ("context", "context_other", "voice_codes", "voice_codes_other"):
        first = t.column(col)[0].as_py()
        t = t.set_column(t.column_names.index(col), col, pa.array([first] * N_ROWS, type=t.schema.field(col).type))
    if list_prompt:
        t = t.set_column(t.column_names.index("context"), "context", pa.array([["a", "b"]] * N_ROWS))
    return t


def meta_of():
    from speech_llm.full_duplex.moshi_family.corpora.knowledge_concat import ConcatMeta

    n = N_ROWS
    return ConcatMeta(
        n_frames=np.full(n, F, dtype=np.int64),
        user_start=np.zeros(n),
        last_asst_start=np.full(n, 2.0),
        ans_end=np.full(n, 4.6),
        ok=np.ones(n, dtype=bool),
        barge_ok=np.ones(n, dtype=bool),
        silence_filler=np.full((8, FILLER), 7, dtype=np.int64),
    )


def run(table, *, user_augment, n_items, seed=(3, 5)):
    from speech_llm.full_duplex.moshi_family.corpora.knowledge_concat import ConcatCfg, knowledge_concat_stream

    tok, plans = Tok(), []

    def rows():
        g = np.random.default_rng(1)
        while True:
            yield from g.permutation(N_ROWS)

    stream = knowledge_concat_stream(
        table,
        meta_of(),
        tok,
        rows(),
        seed=list(seed),
        cfg=ConcatCfg.from_dict({"barge_prob": 0.5}),
        system_prompt_key="context",
        voice_codes_key="voice_codes",
        plans_out=plans,
        user_augment=user_augment,
    )
    for _ in range(n_items):
        next(stream)
    return tok.items, plans


def check_pieces(table, *, user_augment) -> None:
    from speech_llm.full_duplex.moshi_family.corpora.knowledge_concat import USER_AUG_TAG

    seed, n_items = (3, 5), 12
    items, plans = run(table, user_augment=user_augment, n_items=n_items, seed=seed)
    user = [np.asarray(table.column("codes_user")[r].as_py(), np.int64).reshape(8, F) for r in range(N_ROWS)]
    variants = [np.asarray(table.column("codes_user_aug")[r].as_py(), np.int64).reshape(2, 8, F) for r in range(N_ROWS)]
    prompt = table.column("context")[0].as_py()
    voice = np.asarray(table.column("voice_codes")[0].as_py(), np.int64).reshape(8, -1)
    clean_prob = json.loads(table.column("user_aug_json")[0].as_py())["clean_prob"]
    ok_slots = ok_flags = ok_side = True
    drawn = clean = barges = gaps = 0
    for k, (item, plan) in enumerate(zip(items, plans)):
        ok_side &= item["prompt"] == prompt and np.array_equal(item["voice"], voice)
        rng = np.random.default_rng([*seed, USER_AUG_TAG, k]) if user_augment else None
        T = plan.n_frames
        for p in plan.pieces:
            src = user[p.row]
            if rng is not None and rng.random() >= clean_prob:
                src = variants[p.row][int(rng.integers(2))]
            is_var = src is not user[p.row]
            drawn, clean = drawn + is_var, clean + (not is_var)
            barges, gaps = barges + (p.junction == "barge"), gaps + (p.junction == "gap")
            ok_flags &= p.user_aug == (is_var if user_augment else None)
            base = p.offset - p.src0
            u0, u1 = p.offset, min(base + p.u_end, T)
            ok_slots &= bool(np.array_equal(item["cu"][:, u0:u1], src[:, u0 - base : u1 - base]))
    tag = "user_augment" if user_augment else "no augment"
    check(ok_slots, f"2 {tag}: every piece's user channel = the stored codes / variant the old draw picks")
    check(ok_flags, f"2 {tag}: Piece.user_aug says whether a variant was drawn")
    check(ok_side, f"2 {tag}: prompt and voice are the assistant side's")
    check(barges > 0 and gaps > 0 and clean > 0 and (drawn > 0) == user_augment,
          f"2 {tag}: covers barge {barges} / gap {gaps} junctions, drawn {drawn} / clean {clean} pieces")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    mutant = ap.parse_args().mutant
    from speech_llm.full_duplex.moshi_family.corpora import knowledge_concat as kc

    # the stream and the helpers it reads rows and checks columns through (mutated and re-executed together)
    src = "\n\n".join(textwrap.dedent(inspect.getsource(f)) for f in _stream_funcs(kc))
    if mutant:
        old, new = MUTANTS[mutant]
        assert src.count(old) == 1, old
        src = src.replace(old, new)
        ns = dict(kc.__dict__)
        exec(
            compile(src, "<mutant>", "exec", flags=__future__.annotations.compiler_flag), ns
        )  # TYPE_CHECKING-only names stay lazy
        kc.knowledge_concat_stream = ns["knowledge_concat_stream"]

    calls = {
        n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Call)
    }
    reads = sorted(
        calls & {"decode_codes_row", "draw_stored_user_stream", "read_stored_dialogue", "read_prompt_and_voice"}
    )
    check(
        {"read_stored_dialogue", "read_prompt_and_voice"} <= calls
        and not calls & {"decode_codes_row", "draw_stored_user_stream"},
        f"1 the stream reads rows through the shared read only ({reads})",
    )
    with tempfile.TemporaryDirectory() as td:
        table = toy(td)
        check_pieces(table, user_augment=True)
        check_pieces(table, user_augment=False)
    with tempfile.TemporaryDirectory() as td:
        try:
            run(toy(td, list_prompt=True), user_augment=False, n_items=1)
            refused = False
        except ValueError:
            refused = True
        except Exception as e:  # any other failure is not the refusal (e.g. a list reaching the prompt draw)
            print(f"  ({type(e).__name__}: {e})")
            refused = False
        check(refused, "3 a per-read prompt list column is refused")
    print(f"{len(FAILS)} FAILED" if FAILS else "ALL PASS", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

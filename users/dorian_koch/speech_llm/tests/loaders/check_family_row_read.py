"""Guard: every family reads a dialogue-corpus row the same way (``train_data_common.check_read_columns`` /
``draw_read_swap`` / ``read_prompt_and_voice`` / ``read_stored_dialogue``;
``moshi_family.corpora.sft_dialogue_corpus``).

Haru's SFT anchor once carried its own copy of PersonaPlex's row read. This drives both real callers on one toy codes
corpus (``check_haru_sft_anchor.corpus`` + per-read prompt LISTS and rows without the other side) with the same
per-item seeds, and compares what each reader hands its architecture:

  1. ROW READ. PersonaPlex (``persona_item_builder``, a recording tokenizer in place of ``build_codes_stored``) and
     Haru (``HaruAnchorItems``, tiny random Haru, a recording fake Mimi) with swap, stored user variants, voice codes
     and per-read prompt lists: per read the same swap, role prompt, voice codes, assistant / user codes and
     assistant words, and the same rng calls in the same order (Haru then draws its latent seed). Covers swapped and
     unswapped reads, a drawn variant and a clean draw, and rows that cannot swap. [1c] A row whose voice codes
     fail to parse fails Haru's read AFTER its variant and latent-seed draws (the order the stream-rng anchor's later
     rows depend on).
  2. SFT DIALOGUE CORPUS. Haru's reader names (``haru.sft_data``) are the shared ones, and the PersonaPlex build's
     row choice (``sft_dialogue_codes.select_rows``) never takes a row Haru's split holds out, and its
     ``split="heldout"`` choice (the evaluation sets) is exactly those rows.
  CAN FAIL (``--mutant``, each a re-forked copy in one family): ``voice_unswapped`` (voice codes from the unswapped
  column), ``voice_early`` (Haru's voice read before its draws),
  ``coin_always`` (the swap coin drawn on rows without the other side),
  ``aug_side`` (the stored variant of the stored user channel on a swapped read),
  ``split_fork`` (Haru's held-out split by another hash).

moshi_family venv, CPU, ~1 min::

    ./hpc-venv.py --cluster i6-rz moshi_family --sh 'CUDA_VISIBLE_DEVICES= \\
        PYTHONPATH=recipe \\
        python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loaders/check_family_row_read.py [--mutant M]'
"""

import importlib
import argparse
import hashlib
import os
import sys
import tempfile

import numpy as np

HARU_TESTS = os.path.join(os.getcwd(), "recipe/speech_llm/full_duplex/internal_models/haru/tests")
sys.path.insert(0, HARU_TESTS)
import _haru_paths as _haru_paths  # noqa: E402  (check_haru_duplex, check_haru_sft_anchor)
import check_haru_sft_anchor as anc  # noqa: E402
from check_haru_duplex import FAILS, check, tiny_model  # noqa: E402

N_ROWS, FRAMES12, READS_PER_ROW = 8, 75, 6
NO_OTHER = (2, 5)  # rows stored without the other side's words


class LogRng:
    """A ``np.random.Generator`` that logs every draw (the reads' rng contract)."""

    def __init__(self, seed):
        self.g, self.log = np.random.default_rng(seed), []

    def random(self):
        v = self.g.random()
        self.log.append(("random", v))
        return v

    def integers(self, *a):
        v = self.g.integers(*a)
        self.log.append(("integers", a, int(v)))
        return v


class RecordingTok:
    """PersonaPlex's tokenizer surface ``persona_item_builder`` reads, recording the read it is handed."""

    n_q = 16

    def __init__(self):
        self.reads, self.rng = [], None

    def build_codes_stored(self, ca, cu, alignments, *, system_prompt=None, voice_codes=None):
        import torch

        self.reads.append({"assistant": np.asarray(ca, np.int64), "user": np.asarray(cu, np.int64),
                           "words": alignments, "prompt": system_prompt, "voice": voice_codes,
                           "rng": list(self.rng.log)})  # fmt: skip
        return torch.zeros(17, 1, dtype=torch.long), torch.ones(1)


def toy_table(td):
    import pyarrow as pa

    from speech_llm.full_duplex.moshi_family.training.train_data_common import read_arrow_table

    data = anc.corpus(td, n_rows=N_ROWS, frames12=FRAMES12)
    t = read_arrow_table(data)
    ok = [r not in NO_OTHER for r in range(N_ROWS)]
    t = t.set_column(t.column_names.index("other_ok"), "other_ok", pa.array(ok))
    for col in ("context", "context_other"):
        base = t.column(col).to_pylist()
        lists = [[f"{b} level {k}" for k in range(1 + r % 3)] for r, b in enumerate(base)]
        t = t.set_column(t.column_names.index(col), col, pa.array(lists))
    return t, data


def apply_mutant(name):
    from speech_llm.full_duplex.moshi_family.training import train_data_common as tdc

    if name == "voice_early":
        orig_rpv = tdc.read_prompt_and_voice

        def fork(table, idx, rng, swap, *, voice_codes_key, **kw):
            return orig_rpv(table, idx, rng, swap, voice_codes_key=voice_codes_key or "voice_codes", **kw)

        tdc.read_prompt_and_voice = fork
    elif name == "voice_unswapped":
        orig = tdc.read_prompt_and_voice

        def fork(table, idx, rng, swap, **kw):
            prompt, _ = orig(table, idx, rng, swap, **kw)
            _, voice = orig(table, idx, np.random.default_rng(0), False, **{**kw, "system_prompt_key": None})
            return prompt, voice

        tdc.read_prompt_and_voice = fork
    elif name == "coin_always":
        tdc.draw_read_swap = lambda table, idx, rng, on: bool(
            on and rng.random() < 0.5 and table.column("other_ok")[idx].as_py()
        )
    elif name == "aug_side":
        orig_draw = tdc.draw_stored_user_stream

        def stored_user_side(table, idx, clean, rng, *, side="user"):
            return orig_draw(table, idx, clean, rng, side="user")

        orig_read = tdc.read_stored_dialogue

        def fork(table, idx, rng, **kw):
            tdc.draw_stored_user_stream = stored_user_side
            try:
                return orig_read(table, idx, rng, **kw)
            finally:
                tdc.draw_stored_user_stream = orig_draw

        tdc.read_stored_dialogue = fork
    elif name == "split_fork":
        from speech_llm.full_duplex.internal_models.haru import sft_data

        def split_rows(table, every):
            ids = table.column("id").to_pylist()
            held = np.array([int(hashlib.sha256(i.encode()).hexdigest(), 16) % every == 0 for i in ids])
            return np.flatnonzero(~held), np.flatnonzero(held)

        sft_data.split_rows = split_rows


def row_read_checks(td):
    import torch

    from speech_llm.full_duplex.internal_models.haru import duplex as hd
    from speech_llm.full_duplex.internal_models.haru import sft
    from speech_llm.full_duplex.internal_models.haru.session import DuplexConfig
    from speech_llm.full_duplex.internal_models.personaplex.train_data import persona_item_builder
    from speech_llm.full_duplex.moshi_family.training.train_data_common import normalize_alignments

    table, data = toy_table(td)
    kw = {
        "system_prompt_key": "context",
        "voice_codes_key": "voice_codes",
        "swap_channels": True,
        "stored_user_augment": True,
    }
    tok = RecordingTok()
    ppx = persona_item_builder(table, tok, **kw)

    model = tiny_model()
    mimi = anc.FakeMimi()
    dx = hd.HaruDuplex(model, mimi=mimi, config=DuplexConfig(codec_backend="torch"))
    model.eval()
    spec = anc.spec_of(data, window_s=FRAMES12 / 12.5, **kw)
    haru = sft.HaruAnchorItems(table, dx, spec)
    cards, placed = [], []
    real_card, real_place, real_voice = hd.role_card, sft.place_words, dx.decode_voice_codes
    voices = []
    hd.role_card = lambda p, *a: (cards.append(p), real_card(p, *a))[1]
    sft.place_words = lambda words, *a, **k: (placed.append(list(words)), real_place(words, *a, **k))[1]
    dx.decode_voice_codes = lambda c: (voices.append(np.asarray(c, np.int64)), real_voice(c))[1]
    n_swap = n_var = n_clean = n_noswap_row = 0
    bad = []
    try:
        for row in range(N_ROWS):
            for k in range(READS_PER_ROW):
                seed = [row, k, 7]
                tok.rng = LogRng(seed)
                ppx(row, tok.rng)
                p = tok.reads[-1]
                hr = LogRng(seed)
                mimi.seen.clear()
                with torch.no_grad():
                    it = haru(row, hr)
                h_codes = mimi.seen[0]  # the dialogue decode: [2, 8, n12], assistant first
                h_log = hr.log
                n_haru = it.length - it.prompt_len  # Haru frames (7.5 Hz) of the window
                stored_user = np.asarray(table.column("codes_user")[row].as_py(), np.int64)
                ppx_swap = np.array_equal(p["assistant"].reshape(-1), stored_user)
                same = (
                    h_log[-1][:2] == ("integers", (2**62,))
                    and h_log[:-1] == p["rng"]
                    and it.swap == ppx_swap
                    and cards[-1] == p["prompt"]
                    and np.array_equal(voices[-1], p["voice"])
                    and np.array_equal(h_codes[0], p["assistant"])
                    and np.array_equal(h_codes[1], p["user"])
                    and placed[-1] == [w for w in normalize_alignments(p["words"]) if w[1][0] < n_haru / 7.5]
                )
                if not same:
                    bad.append((row, k))
                n_swap += it.swap
                n_noswap_row += row in NO_OTHER
                is_clean = np.array_equal(p["user"].reshape(-1), np.asarray(
                    table.column("codes_assistant" if it.swap else "codes_user")[row].as_py(), np.int64))  # fmt: skip
                n_clean += is_clean
                n_var += not is_clean
    finally:
        hd.role_card, sft.place_words, dx.decode_voice_codes = real_card, real_place, real_voice
    # 1c. a row whose voice codes do not parse: Haru fails after its variant and latent-seed draws
    import pyarrow as pa

    broken = table
    for col in ("voice_codes", "voice_codes_other"):
        vc = broken.column(col).to_pylist()
        vc[1] = None
        broken = broken.set_column(broken.column_names.index(col), col, pa.array(vc))
    hb = sft.HaruAnchorItems(broken, dx, spec)
    hr = LogRng([1, 0, 7])
    raised = False
    try:
        with torch.no_grad():
            hb(1, hr)
    except (TypeError, ValueError):
        raised = True
    check(raised and hr.log and hr.log[-1][:2] == ("integers", (2**62,)),
          f"1c a row with unparsable voice codes fails after its draws ({[e[:2] for e in hr.log]})")  # fmt: skip
    n = N_ROWS * READS_PER_ROW
    check(not bad, f"1a {n} reads: Haru and PersonaPlex read the same swap / prompt / voice / codes / words / rng "
                   f"calls (diverged at {bad[:5]})")  # fmt: skip
    check(n_swap > 0 and n_swap < n - n_noswap_row and n_var > 0 and n_clean > 0 and n_noswap_row > 0,
          f"1b coverage: {n_swap} swapped, {n_var} stored variants, {n_clean} clean, {n_noswap_row} on rows "
          "without the other side")  # fmt: skip


def corpus_checks(td):
    import pyarrow as pa

    from speech_llm.full_duplex.moshi_family.corpora import sft_dialogue_corpus as sdc
    from speech_llm.full_duplex.internal_models.haru import sft_data
    from speech_llm.full_duplex.moshi_family.corpora.sft_dialogue_codes import select_rows

    shared = ("COLUMNS", "ROLES", "CJK_LANGS", "heldout", "split_rows", "assistant_words", "decode_tracks",
              "streams", "mixed_items")  # fmt: skip
    same = [n for n in shared if getattr(sft_data, n) is getattr(sdc, n)]
    check(len(same) == len(shared), f"2a haru.sft_data's corpus names are the shared ones ({len(same)}/{len(shared)})")
    ids = [f"dlg-{i:05d}" for i in range(2000)]
    t = pa.table({"id": ids, "prompt_lang": ["en"] * len(ids)})
    train, held = sft_data.split_rows(t, 25)
    chosen = select_rows(t, "cell", per_cell=10**6, prompt_lang="en", heldout_every=25, seed=0)
    check(
        len(held) > 0 and sorted(chosen) == sorted(int(i) for i in train),
        f"2b the PersonaPlex build takes exactly Haru's train split ({len(chosen)} rows, {len(held)} held out)",
    )
    ev = select_rows(t, "cell", per_cell=10**6, prompt_lang="en", heldout_every=25, seed=0, split="heldout")
    check(sorted(ev) == sorted(int(i) for i in held) and not set(ev) & set(chosen),
          f"2c its held-out build (evaluation sets) takes exactly Haru's held-out rows ({len(ev)}), none of the train "
          "rows")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=["voice_early", "voice_unswapped", "coin_always", "aug_side", "split_fork"])
    args = ap.parse_args()
    # PersonaPlex binds the shared names at import; a mutant forks only the family that looks them up per call
    importlib.import_module("speech_llm.full_duplex.internal_models.personaplex.train_data")  # binds before the mutant

    if args.mutant:
        apply_mutant(args.mutant)
    with tempfile.TemporaryDirectory() as td:
        row_read_checks(td)
        corpus_checks(td)
    print("FAIL" if FAILS else "PASS", f"({len(FAILS)} failed)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

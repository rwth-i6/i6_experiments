"""Guard: the English SFT dialogues as rows of the PersonaPlex SFT anchor (the MT v9 ablation's second anchor part,
``track_rl_v2.mt_v9_en_sft_anchor``; converter ``persona_knowledge.SftDialogueCodes`` -> worker
``data.corpora.sft_dialogue_codes``).

WHY. A converted row can be silently wrong and still train: the user's track or words stored as the assistant's (the
model would learn to be the user), the user's voice clip as the voice prompt, a German system prompt in the "English"
data, held-out dialogues of Haru instruction SFT in the anchor, or an anchor that reads the rows with a swap they
cannot support. Everything runs through the real code on real rows (moshi_family_venv; on a GPU node ~3 min,
on CPU ~6 min at 1 thread: the worker's 9 x (1 + 3) offline encodes of a 60 s 2-channel batch, ~9 s each;
the source side is computed while it runs):

  1. SELECTION (``select_rows`` on every English cell at the production ``per_cell``): ``per_cell`` rows per cell,
     each with an English system prompt and in Haru instruction SFT's train split (the id hash recomputed here), the
     same rows on a second call. CAN FAIL: a selection without the prompt-language filter takes the ~15% of rows whose
     system prompt is German, Russian or Chinese.
  2. WORKER: the production job (``english_sft_codes()``) runs its own command (``worker_cmd``) on 1 row per cell, on
     CPU. Per row, against the SOURCE row (roles read here from the speaker labels, independently of the worker):
     ``codes_assistant`` == the offline Mimi encode of the loudness-normalised ASSISTANT track cut at 60 s, and differs
     from the user track's; ``alignments`` are the assistant's source words before 60 s, ``alignments_other`` the
     user's; ``voice_codes`` == ``encode_voice_prompt`` of the assistant's pool clip and != the user's clip's;
     ``context`` == the source system prompt; 3 user variants. CAN FAIL: the encode of the user track is not the
     stored assistant codes (checked on every row).
  3. ANCHOR READER: the production SFT part (``mt_v9_en_sft_anchor(...).parts[1]`` with its data pointed at the rows
     of [2]) through the real ``SftAnchorRt`` (a stand-in LM: only the loader is used; ``build_data_loader`` wrapped
     only to record ``item_meta``): every item == ``build_codes_stored`` of its stored row (prompt, voice, clean user
     codes or one stored variant as the meta says), never swapped, the text row decodes to the SOURCE assistant's
     words (word-sequence similarity >= 0.9) and not the user's (<= 0.5); some reads augmented. CAN FAIL: the same
     check on a copy of the rows with the two sides exchanged (codes and words) fails the text check.

Run (setup root or worktree view, moshi_family venv; HF cache):
    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && CUDA_HOME=/usr HF_HUB_OFFLINE=1 python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/tts_sft_data/check_sft_dialogue_codes.py'
"""

import contextlib
import difflib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

SETUP = os.getcwd()
LIB = os.path.join(SETUP, "recipe", "speech_llm", "full_duplex")
sys.path[:0] = [os.path.join(SETUP, "recipe"), os.path.join(SETUP, "recipe", "sisyphus"), LIB]
os.environ.setdefault("CUDA_HOME", "/usr")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset, load_from_disk  # noqa: E402

from speech_llm.full_duplex.common.rl_spec.components import SftAnchor  # noqa: E402
from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_v2 as m  # noqa: E402

from speech_llm.full_duplex.data.corpora.sft_dialogue_codes import select_rows  # noqa: E402
from speech_llm.full_duplex.common.training.train_data_common import decode_codes_row  # noqa: E402

MAX_SEC = 60.0
fails = []


def ck(cond, label, extra=""):
    print(f"  [{'ok' if cond else 'FAIL'}] {label} {extra}", flush=True)
    if not cond:
        fails.append(label)


def norm_words(words) -> list[str]:
    return [w for w in (re.sub(r"[^a-z0-9']", "", x.lower()) for x in words) if w]


def similarity(a: list[str], b: list[str]) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def alongside(worker, fn):
    """``fn()`` while ``worker`` runs; if it raises, the worker is killed first (no orphan holding the GPU)."""
    try:
        return fn()
    except BaseException:
        worker.kill()
        worker.wait()
        raise


sleeper = subprocess.Popen(["sleep", "30"])
with contextlib.suppress(ZeroDivisionError):
    alongside(sleeper, lambda: 1 / 0)
ck(sleeper.returncode == -9, "a source side that raises kills the worker", f"(exit {sleeper.returncode})")


# ---- 1. selection ------------------------------------------------------------------------------------------------
job = m.english_sft_codes()
print(f"[1] selection: {len(job.cells)} cells, per_cell {job.per_cell}, prompt_lang {job.prompt_lang}")
ck([n for n, _ in job.cells] == sorted(n for n, _ in job.cells) and all(n.endswith("_en") for n, _ in job.cells)
   and len(job.cells) == 9, "nine English cells", [n for n, _ in job.cells])  # fmt: skip
tables, ids_of = {}, {}
for name, path in job.cells:
    t = load_from_disk(path.get_path()).data.table
    tables[name] = t
    rows = select_rows(t, name, per_cell=job.per_cell, prompt_lang=job.prompt_lang,
                       heldout_every=job.heldout_every, seed=job.seed)  # fmt: skip
    again = select_rows(t, name, per_cell=job.per_cell, prompt_lang=job.prompt_lang,
                        heldout_every=job.heldout_every, seed=job.seed)  # fmt: skip
    ids, langs = t.column("id").to_pylist(), t.column("prompt_lang").to_pylist()
    ids_of[name] = ids
    held = [int(hashlib.sha1(ids[i].encode()).hexdigest(), 16) % job.heldout_every == 0 for i in rows]
    ck(len(rows) == job.per_cell and rows == again and all(langs[i] == "en" for i in rows) and not any(held),
       f"{name}: {len(rows)} rows, English prompts, train split, deterministic")  # fmt: skip
    if name == job.cells[0][0]:
        loose = select_rows(t, name, per_cell=job.per_cell, prompt_lang=langs[0] if langs[0] != "en" else "de",
                            heldout_every=job.heldout_every, seed=job.seed)  # fmt: skip
        ck(not any(langs[i] == "en" for i in loose), "can fail: another prompt language selects no English prompt")

# ---- 2. the worker on 1 row per cell -----------------------------------------------------------------------------
tmp = tempfile.mkdtemp(prefix="check_sft_codes_")
out = os.path.join(tmp, "dataset")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
cmd = job.worker_cmd(out=out, device=DEVICE, per_cell=1)
cmd[0] = sys.executable
# 2 rows per Arrow part: the rows cross part boundaries, as the 61k-row production run's do (an OOM fix, 2026-12-07);
# 2 prep threads: a 1-CPU guard starves the first row behind 6 (~30 s)
cmd[3:3] = ["--flush_rows", "2", "--workers", "2"]
env = dict(os.environ, PYTHONPATH=os.path.realpath(os.path.join(SETUP, "recipe", "speech_llm", "..")))
print(f"[2] worker: {' '.join(cmd[:4])} ... ({len(job.cells)} cells, 1 row each)", flush=True)
worker = subprocess.Popen(cmd, env=env, cwd=tmp)



def prepare_source() -> tuple[dict, dict, dict]:
    """The source side of the rows the worker converts, computed while it runs (imports and model loads included)."""
    from huggingface_hub import hf_hub_download

    from speech_llm.full_duplex.data.corpora.persona_voice_codes import encode_voice_prompt
    from speech_llm.full_duplex.data.ingest.openyap_ingest_main import normalize_per_track
    from speech_llm.full_duplex.data.ingest.podcast_ingest_main import encode_pair
    from speech_llm.full_duplex.internal_models.personaplex.models import loaders

    mimi_file = hf_hub_download("nvidia/personaplex-7b-v1", loaders.MIMI_NAME)
    mimi = loaders.get_mimi(mimi_file, DEVICE)  # the worker's device: the same encode, so the codes match exactly
    # voice prompts: the worker encodes them on CPU (one model is enough here: nothing streams concurrently)
    mimi_cpu = mimi if DEVICE == "cpu" else loaders.get_mimi(mimi_file, "cpu")
    voice_dir = job.voice_dir.get_path()
    # While the worker runs: the source side of the rows it converts (its selection at per_cell 1), from the SOURCE row
    # (roles from the speaker labels, independently of the worker).
    source, want_codes, want_voice = {}, {}, {}
    for name, _ in job.cells:
        if worker.poll():  # failed already: no need to wait for the source side
            break
        t = tables[name]
        (i,) = select_rows(t, name, per_cell=1, prompt_lang=job.prompt_lang, heldout_every=job.heldout_every,
                           seed=job.seed)  # fmt: skip
        rid = f"{name}/{ids_of[name][i]}"
        src = {k: t.column(k)[i].as_py() for k in ("speaker_audio", "words", "system_prompt", "voices", "prompt_lang")}
        source[rid] = src
        track = {}
        for spk, a in zip(src["speaker_audio"]["speaker"], src["speaker_audio"]["audio"]):
            x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
            assert sr == 24000, sr
            track[spk] = x.mean(axis=1)
        n = max(len(x) for x in track.values())
        a_w, u_w = (np.pad(track[k], (0, n - len(track[k]))) for k in ("assistant", "user"))
        a_w, u_w, _ = normalize_per_track(a_w, u_w, job.loudness_norm)  # Open Yap's ingest (the production dict)
        cut = round(MAX_SEC * 24000)
        want_codes[rid] = encode_pair(mimi, a_w[:cut], u_w[:cut], device=DEVICE, chunk_sec=0.0, mode="offline")
        vs = dict(zip(src["voices"]["speaker"], src["voices"]["voice"]))
        want_voice[rid] = {}
        for spk in ("assistant", "user"):
            pcm, vsr = sf.read(os.path.join(voice_dir, vs[spk]), dtype="float32", always_2d=True)
            want_voice[rid][spk] = (vs[spk], encode_voice_prompt(mimi_cpu, pcm.T, vsr, job.voice_sec))
    return source, want_codes, want_voice


source, want_codes, want_voice = alongside(worker, prepare_source)

if worker.wait() != 0:
    raise RuntimeError(f"worker exited {worker.returncode}: {' '.join(cmd)}")
rows = load_from_disk(out).data.table
with open(os.path.join(tmp, "summary.json")) as fh:
    summary = json.load(fh)
ck(rows.num_rows == len(job.cells) and summary["failed"] == 0, f"{rows.num_rows} rows, none failed")
ck(sorted(rows.column("id").to_pylist()) == sorted(source), "the rows are the selection's (1 per cell)")
for r in range(rows.num_rows):
    rid = rows.column("id")[r].as_py()
    if rid not in source:
        continue
    src, enc = source[rid], want_codes[rid]
    ca, cu, _fr, _al = decode_codes_row(rows, r)
    same_a = float((ca == enc[0]).mean()) if ca.shape == enc[0].shape else 0.0
    same_u = float((ca == enc[1]).mean()) if ca.shape == enc[1].shape else 0.0
    ck(same_a >= 0.99 and same_u < 0.5, f"{rid}: assistant codes = the assistant track's encode",
       f"(match {same_a:.3f}; vs the user track {same_u:.3f})")  # fmt: skip
    ck(float((cu == enc[1]).mean()) >= 0.99, f"{rid}: user codes = the user track's encode")
    words = src["words"]
    want = {spk: [w for w, s, k in zip(words["text"], words["start"], words["speaker"]) if k == spk and s < MAX_SEC]
            for spk in ("assistant", "user")}  # fmt: skip
    got_a = [w["text"] for w in rows.column("alignments")[r].as_py()]
    got_u = [w["text"] for w in rows.column("alignments_other")[r].as_py()]
    ck(got_a == want["assistant"] and got_u == want["user"] and rows.column("other_ok")[r].as_py(),
       f"{rid}: words = the source assistant's / user's before 60 s", f"({len(got_a)} / {len(got_u)})")  # fmt: skip
    (a_clip, a_codes), (_u_clip, u_codes) = want_voice[rid]["assistant"], want_voice[rid]["user"]
    vc = np.asarray(rows.column("voice_codes")[r].as_py()).reshape(8, -1)
    ck(np.array_equal(vc, a_codes) and not np.array_equal(vc, u_codes),
       f"{rid}: voice prompt = the assistant's clip {a_clip}")  # fmt: skip
    ck(rows.column("context")[r].as_py() == src["system_prompt"] and src["prompt_lang"] == "en",
       f"{rid}: context = the English source system prompt")  # fmt: skip
    var = np.asarray(rows.column("codes_user_aug")[r].as_py()).reshape(-1, *cu.shape)
    ck(rows.column("n_user_aug")[r].as_py() == 3 and len(var) == 3 and all(not np.array_equal(v, cu) for v in var),
       f"{rid}: 3 stored user variants, each unlike the clean codes",
       f"(differing codes {[round(float((v != cu).mean()), 2) for v in var]})")  # fmt: skip

# ---- 3. through the anchor reader ----------------------------------------------------------------------------------
import speech_llm.full_duplex.internal_models.personaplex.train_data as td  # noqa: E402
from speech_llm.full_duplex.common.rl.sft_anchor import SftAnchorRt  # noqa: E402


def anchor_items(data_dir: str, n_batches: int):
    """``n_batches`` batches of the production SFT part over ``data_dir`` through ``SftAnchorRt`` -> (tokenizer,
    [(item codes [K, T], mask [T], meta)]), and the part spec."""
    openyap = SftAnchor(name="openyap", data="/dev/null/openyap", weight=m.RL_SFT_ANCHOR_WEIGHT,
                        loss=m.SFT_ANCHOR_LOSS_0929, micro_batch=m.RL_SFT_ANCHOR_MICRO_BATCH)  # fmt: skip
    real = m.english_sft_codes
    m.english_sft_codes = lambda: SimpleNamespace(out_dir=data_dir)
    try:
        part = m.mt_v9_en_sft_anchor(openyap).parts[1]
    finally:
        m.english_sft_codes = real
    meta: list = []
    seen = {}
    real_loader = td.build_data_loader

    def recording(path, tok, **kw):
        seen["tok"] = tok
        return real_loader(path, tok, item_meta=meta, **kw)

    lm = torch.nn.Module()  # stand-in: the runtime only reads dep_q at build time; no loss is computed here
    lm.dep_q = 16
    td.build_data_loader = recording
    try:
        # the run dir (rl.v2.build.Ctx.out_dir): the loader's failed-row ledger goes there, a temp dir here
        run_dir = tempfile.TemporaryDirectory()
        rt = SftAnchorRt(part, SimpleNamespace(device="cpu", log=print, out_dir=run_dir.name), lm=lm)
        rt.run_dir = run_dir  # kept alive (and removed) with the runtime
    finally:
        td.build_data_loader = real_loader
    items = []
    for _ in range(n_batches):
        codes, mask = next(rt.loader)[:2]
        k0 = len(items)
        items.extend((codes[b], mask[b], meta[k0 + b]) for b in range(codes.shape[0]))
    return seen["tok"], items, part


def check_items(tok, items, table, label: str) -> tuple[bool, bool, int]:
    """``(every item == its stored row's build and unswapped, every text row decodes to the SOURCE assistant's words
    and not the user's, augmented reads)``."""
    build_ok, text_ok, n_aug, sims = True, True, 0, []
    for codes, mask, meta in items:
        r = meta["row"]
        ca, cu, _fr, al = decode_codes_row(table, r)
        k, f = ca.shape
        variants = [cu]
        if meta["user_aug"]:
            n_aug += 1
            v = np.asarray(table.column("codes_user_aug")[r].as_py(), dtype=np.int64)
            variants = [x for x in v.reshape(-1, k, f) if not np.array_equal(x, cu)]  # a read that IS augmented
        prompt = table.column("context")[r].as_py()
        voice = np.asarray(table.column("voice_codes")[r].as_py()).reshape(8, -1)
        built = [tok.build_codes_stored(ca, u, al, system_prompt=prompt, voice_codes=voice) for u in variants]
        same = any(
            torch.equal(codes[:, : w[0].shape[1]].cpu(), w[0].cpu())
            and torch.equal(mask[: w[1].shape[0]].cpu(), w[1].cpu())
            for w in built
        )
        build_ok &= same and not meta["swap"]
        text = codes[0][mask.bool()].tolist()
        dec = tok.text_tok.decode([t for t in text if t not in (0, 3)])
        src = source[table.column("id")[r].as_py()]["words"]
        want = {
            s: norm_words(
                [w for w, st, k2 in zip(src["text"], src["start"], src["speaker"]) if k2 == s and st < MAX_SEC]
            )
            for s in ("assistant", "user")
        }
        got = norm_words(dec.split())
        sa, su = similarity(got, want["assistant"]), similarity(got, want["user"])
        sims.append((round(sa, 3), round(su, 3)))
        text_ok &= sa >= 0.9 and su <= 0.5
    print(f"  {label}: {len(items)} items, {n_aug} augmented reads, text similarity (assistant, user) {sims}")
    return build_ok, text_ok, n_aug


tok, items, part = anchor_items(out, n_batches=4)
print(f"[3] anchor part {part.name}: batch {part.batch}, weight {part.weight}, swap {part.swap_channels}, "
      f"augment {part.stored_user_augment}")  # fmt: skip
ck(part.data == out and not part.swap_channels and part.rows is None, "the production part reads these rows, no swap")
build_ok, text_ok, n_aug = check_items(tok, items, rows, "real rows")
ck(
    build_ok,
    "every item = build_codes_stored of its stored row (prompt, voice, clean or stored user variant), unswapped",
)
ck(text_ok, "every text row = the source assistant's words, not the user's")
ck(0 < n_aug < len(items), f"some reads augmented ({n_aug} of {len(items)})")

# the mutant: the two sides exchanged (a converter that took the user as the assistant)
mut = os.path.join(tmp, "mutant")
d = rows.to_pydict()
d["codes_assistant"], d["codes_user"] = d["codes_user"], d["codes_assistant"]
d["alignments"], d["alignments_other"] = d["alignments_other"], d["alignments"]
Dataset.from_dict(d, features=load_from_disk(out).features).save_to_disk(mut)
tok_m, items_m, _ = anchor_items(mut, n_batches=2)
ck(not check_items(tok_m, items_m, load_from_disk(mut).data.table, "mutant (sides exchanged)")[1],
   "can fail: the sides-exchanged rows fail the text check")  # fmt: skip

if fails:
    print(f"\nFAILED: {fails}; rows kept in {tmp}")
    raise SystemExit(1)
shutil.rmtree(tmp)
print("\nall checks passed")

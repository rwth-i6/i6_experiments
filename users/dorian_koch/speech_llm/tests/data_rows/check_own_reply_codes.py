"""Guard: ``moshi_family.corpora.own_reply_codes`` (the ``OwnReplyCodes`` worker: a policy's own replies to a codes
corpus's user side) keeps every row and puts each reply where training reads it.

  1. GENERATE SLICING. ``generate_batch`` on a fake exchange session that keeps the real one's conventions (forced
     prompt from the real ``system_prompt_prefix`` / ``stack_prefixes``, output frame k = stream frame k + 1, nothing
     on the first two steps) and replies with a code pattern of the user frame it hears and the frame index: per lane
     the reply is exactly frames L .. L + n - 1 (L = its prompt), the user frame heard at step L + f is the row's
     user frame f, and lanes of different prompt and row length share a batch (padded lanes dropped).
  2. PLAN + RECORDS. ``plan_batches`` takes every row once, longest first; ``read_records`` refuses a missing batch
     and a row in two records.
  3. ASSEMBLE. The real ``cmd_assemble`` on a toy corpus in the source schema (``codes_features``, user variants and
     user words): same rows in the same order and the same features; ``codes_assistant`` = the reply codes,
     ``alignments`` = its words with speaker ``assistant``, ``clamp_shift_sec`` 0, the source loudness kept under
     ``source``; every other column unchanged; ``summary.json`` counts.

CAN FAIL (``--mutant``): ``offset0`` (output frame k taken as stream frame k), ``tail0`` (no steps past the longest
lane: its last frame is missing), ``user_late`` (the user channel one frame later than training puts it),
``keep_source_words`` (assemble keeps the corpus's assistant words).

moshi_family venv, CPU, ~20 s::

    ./hpc-venv.py --cluster i6-rz moshi_family --sh 'CUDA_VISIBLE_DEVICES= PYTHONPATH=recipe \\
        python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/data_rows/check_own_reply_codes.py [--mutant M]'
"""

import argparse
import contextlib
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _guardlib import patched, raises, source_mutant  # noqa: E402

N_CB = 8
FAILS: list[str] = []


def check(ok, msg):
    print(("ok   " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAILS.append(msg)


class FakeTok:
    """``encode`` only (``encode_system_prompt``): one id per character."""

    def encode(self, s):
        return [100 + (ord(c) % 50) for c in s]


class FakeFrames:
    def __init__(self, text_ids, rep):
        self.text_ids, self.rep = text_ids, rep


class FakeSession:
    """The real exchange session's conventions with a scripted model: stream frame f of lane b is the forced prompt
    frame for f < L_b, else agent codes ``(user code heard at step f + 7) % 2048`` and text id ``1000 + f - L_b``;
    step t >= 2 returns stream frame t - 1 (none before: the real first output is frame 1). Records what each lane
    heard."""

    def __init__(self, batch):
        self.batch, self.seed = batch, None

    def start(self, voice, role):
        import torch

        from speech_llm.full_duplex.internal_models.personaplex.duplex import stack_prefixes
        from speech_llm.full_duplex.internal_models.personaplex.train_data import system_prompt_prefix

        pre = [system_prompt_prefix(list(r), np.asarray(v), n_q=2 * N_CB, silence_frames=6, initial_ids=(32000, 2048))
               for v, r in zip(voice, role)]  # fmt: skip
        self.prefix, self.lens = stack_prefixes(pre, torch.device("cpu"))
        self.t, self.frames, self.heard = 0, [], []

    def check_steps(self, steps):
        pass

    def silence_rep(self):
        import torch

        return torch.full((self.batch, 1, N_CB), 5, dtype=torch.long)

    def step_rep(self, heard):
        import torch

        t, L = self.t, self.lens
        self.heard.append(heard[:, 0].clone())
        agent = torch.where((t < L).view(-1, 1), self.prefix[:, 1 : 1 + N_CB, min(t, self.prefix.shape[2] - 1)],
                            (heard[:, 0] + 7) % 2048)  # fmt: skip
        text = torch.where(t < L, self.prefix[:, 0, min(t, self.prefix.shape[2] - 1)], 1000 + t - L)
        self.frames.append((text, agent))
        self.t += 1
        if t <= 1:  # frame 0 (the initial token) is never returned
            return FakeFrames(torch.zeros(self.batch, 0, dtype=torch.long), None)
        pt, pa = self.frames[t - 1]
        return FakeFrames(pt.view(-1, 1), pa.view(-1, 1, N_CB))

    def close(self):
        pass


def toy_rows(rng, n_rows=5):
    rows = []
    for i in range(n_rows):
        n = int(rng.integers(20, 40))
        v = int(rng.integers(3, 8))
        rows.append({
            "id": f"cell/{i}", "source": "cell", "n_frames": n, "frame_rate": 12.5, "n_codebooks": N_CB,
            "codes_assistant": rng.integers(0, 2048, N_CB * n).astype(np.int16),
            "codes_user": rng.integers(0, 2048, N_CB * n).astype(np.int16),
            "alignments": [{"text": "source", "start": 0.1, "end": 0.4, "speaker": "assistant"}],
            "context": "You are helpful." + "x" * int(rng.integers(0, 12)),
            "voice_codes": rng.integers(0, 2048, N_CB * v).astype(np.int16), "voice_n_frames": v,
            "duration_sec": n / 12.5, "clamp_shift_sec": 0.02, "loudness_json": json.dumps({"lufs": -24.0}),
            "voice_id": f"v{i}.wav",
            "codes_user_aug": rng.integers(0, 2048, 2 * N_CB * n).astype(np.int16), "n_user_aug": 2,
            "user_aug_json": "{}",
            "alignments_other": [{"text": "hi", "start": 0.5, "end": 0.7, "speaker": "user"}], "other_ok": True,
        })  # fmt: skip
    return rows


def check_generate(orc, rows):
    sess = FakeSession(batch=4)
    got = orc.generate_batch(sess, rows[:3], FakeTok(), seed=1, batch=4)
    check(len(got) == 3, f"[1] 3 replies for 3 rows (batch 4, one lane padded): {len(got)}")
    L = sess.lens.numpy()
    heard = np.stack([h.numpy() for h in sess.heard], axis=2)  # [B, 8, steps]
    for b, r in enumerate(rows[:3]):
        n = r["n_frames"]
        u = np.asarray(r["codes_user"]).reshape(N_CB, n)
        codes, text = got[b]
        check(codes.shape == (N_CB, n) and text.shape == (n,), f"[1] lane {b}: reply shape {codes.shape}, n {n}")
        check(np.array_equal(heard[b, :, L[b] : L[b] + n], u), f"[1] lane {b}: user frame f heard at step L + f")
        check(np.array_equal(codes, (u + 7) % 2048), f"[1] lane {b}: reply = stream frames L .. L + n - 1 (codes)")
        check(np.array_equal(text, 1000 + np.arange(n)), f"[1] lane {b}: reply = stream frames L .. L + n - 1 (text)")


def check_plan_records(orc, tmp):
    lengths = [5, 9, 9, 2, 7]
    b = orc.plan_batches(lengths, 2)
    flat = [i for x in b for i in x]
    check(sorted(flat) == list(range(5)) and flat == [1, 2, 4, 0, 3], f"[2] plan: every row once, longest first {b}")
    w = os.path.join(tmp, "rec")
    os.makedirs(w)
    rep = lambda n: (np.zeros((N_CB, n), np.int16), np.zeros(n, np.int32))  # noqa: E731
    orc.write_record(w, 0, [0, 1], [rep(3), rep(4)], [[], []], (1.0, 2.0))
    check(bool(raises(lambda: orc.read_records(w, 3), match="no reply record")), "[2] a missing row is refused")
    orc.write_record(w, 1, [1, 2], [rep(4), rep(2)], [[], []], (1.0, 2.0))
    check(bool(raises(lambda: orc.read_records(w, 3), match="two records")), "[2] a row in two records is refused")


def check_assemble(orc, rows, tmp):
    import datasets

    from speech_llm.full_duplex.moshi_family.corpora.knowledge_codes import codes_features

    feats = codes_features(voice_id=True, user_augment=True, user_words=True)
    src = os.path.join(tmp, "src")
    datasets.Dataset.from_list(rows, features=feats).save_to_disk(src)
    work = os.path.join(tmp, "work")
    os.makedirs(work)
    rng = np.random.default_rng(3)
    replies, words = {}, {}
    for i, r in enumerate(rows):
        n = r["n_frames"]
        replies[i] = (rng.integers(0, 2048, (N_CB, n)).astype(np.int16), rng.integers(4, 900, n).astype(np.int32))
        words[i] = [{"text": f"own{i}", "start": 0.2, "end": 0.5}] if i != 2 else []
    for bi, idx in enumerate(([4, 0], [2, 1], [3])):  # batches out of corpus order
        orc.write_record(work, bi, idx, [replies[i] for i in idx], [words[i] for i in idx], (1.0, 0.5))
    out = os.path.join(tmp, "out")
    orc.cmd_assemble(orc.parse_args(["assemble", "--data", src, "--work", work, "--out", out, "--summary",
                                     os.path.join(tmp, "s.json"), "--monologue", os.path.join(tmp, "m.jsonl"),
                                     "--flush_rows", "2"]))  # fmt: skip
    d = datasets.load_from_disk(out)
    s0 = datasets.load_from_disk(src)
    check(d.features == s0.features, "[3] the output has the source's features")
    check(d["id"] == s0["id"], "[3] same rows, corpus order")
    kept = [
        c for c in s0.column_names if c not in ("codes_assistant", "alignments", "clamp_shift_sec", "loudness_json")
    ]
    for i in range(len(rows)):
        a, b = d[i], s0[i]
        check(np.array_equal(np.asarray(a["codes_assistant"]).reshape(N_CB, -1), replies[i][0]),
              f"[3] row {i}: codes_assistant = its reply")  # fmt: skip
        want = [{**w, "speaker": "assistant"} for w in words[i]]
        check([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in w.items()} for w in a["alignments"]]
              == want, f"[3] row {i}: alignments = its Parakeet words")  # fmt: skip
        loud = json.loads(a["loudness_json"])["source"]
        check(a["clamp_shift_sec"] == 0.0 and loud == json.loads(b["loudness_json"]),
              f"[3] row {i}: no clamp, source loudness kept")  # fmt: skip
        same = all(np.array_equal(np.asarray(a[c], dtype=object), np.asarray(b[c], dtype=object)) for c in kept)
        check(same, f"[3] row {i}: every other column unchanged")
    with open(os.path.join(tmp, "s.json")) as f:
        summ = json.load(f)
    check(summ["rows"] == 5 and summ["silent_replies"] == 1 and summ["words_own"] == 4,
          f"[3] summary counts {summ['rows']}/{summ['silent_replies']}/{summ['words_own']}")  # fmt: skip


MUTANTS = ("offset0", "tail0", "user_late", "keep_source_words")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=MUTANTS)
    a = p.parse_args()
    import speech_llm.full_duplex.moshi_family.corpora.own_reply_codes as orc

    ctx = {
        None: contextlib.nullcontext(),
        "offset0": patched(orc, "ECHO_OFFSET", 0),
        "tail0": patched(orc, "TAIL_STEPS", 0),
        "user_late": source_mutant(orc, "generate_batch", "user[b, :, lens[b] : lens[b] + n[b]] = u",
                                   "user[b, :, lens[b] + 1 : lens[b] + 1 + n[b]] = u"),
        "keep_source_words": source_mutant(orc, "cmd_assemble",
                                           '"alignments": [{**w, "speaker": "assistant"} for w in words]',
                                           '"alignments": r["alignments"]'),
    }[a.mutant]  # fmt: skip
    rows = toy_rows(np.random.default_rng(0))
    with ctx, tempfile.TemporaryDirectory() as tmp:
        for name, fn in (("generate", lambda: check_generate(orc, rows)),
                         ("plan", lambda: check_plan_records(orc, tmp)),
                         ("assemble", lambda: check_assemble(orc, rows, tmp))):  # fmt: skip
            try:
                fn()
            except Exception as e:  # a mutant may make the code itself refuse: that is a caught failure
                check(False, f"{name} raised {type(e).__name__}: {str(e)[:200]}")
    print(f"{len(FAILS)} failure(s)" if FAILS else "all checks passed", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

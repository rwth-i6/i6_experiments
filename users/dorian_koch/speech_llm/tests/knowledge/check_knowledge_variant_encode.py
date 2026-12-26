"""Guard: how ``knowledge_codes`` Mimi-encodes a row's augmented user variants (the 2026-12-05 ``batch_variants``
option).

WHY. The worker encoded every stored user variant as the pair (clean assistant ``a``, variant) and kept only channel 1:
the clean ``a`` was Mimi-encoded again per variant for nothing (V + 1 pair encodes per row, ``a`` V + 1 times). Dropping
that partner changes the codes: Mimi's output depends on the batch shape and the row index (measured 2026-12-05 on 44
real rows of the v7 knowledge corpus, test node: a variant alone differs from its row-1-of-a-pair codes on 0.41% of
tokens, in a batch of 3 on 0.22%, at row 0 of a pair on 12 of 44 clips; pair row 1 reproduces the finished job bit for
bit, 0 of 132 variants differ). So the saving is an option that new builds opt into; the default must stay
bit-identical.

Real ``knowledge_codes.user_variant_columns`` + ``podcast_ingest_main.encode_offline_channels`` / ``encode_pair`` on a
fake CPU Mimi whose codes are a per-frame function of the audio, equal for every row of a batch of 2 and shifted on some
frames for any other batch size (as the real one is batch-shape dependent), recording every ``encode`` call.
  e1 DEFAULT path (``batched=False``): codes == the pair encode's row 1, computed independently; the call pattern is
     the old one (V pair calls) -- the bit-exact old output.
  e2 DEFAULT path == the pre-change function (copied verbatim below), every column.
  e3 ``batched=True``: exactly ONE encode call of V rows and the clean ``a`` is in none of them, so over a row (clean
  pair
     in ``main`` + variants) ``a`` is encoded once (the default: V + 1 times); same columns, dtypes, shapes, n_user_aug,
     user_aug_json as the default.
  e4 ``batched=True`` codes == one batch of the V variants encoded independently, variant v in row v (and differ from
  the
     default on the fake: the option really is not bit-identical, so e1/e2 are not vacuous).
  e5 ``encode_offline`` and ``encode_offline_channels([a, b])`` == the pre-change ``encode_offline`` (copied verbatim
     below) on a fake that depends on the window's length, one and several windows (the lead-in matters).
  e6 the REAL ``main()`` (CLI parsed, the model / data / noise-pool loaders, ``prepare_row`` and the clean pair encode
     stubbed) hands ``user_variant_columns`` ``batched=True`` iff ``--batch_variants`` is given. Behavioural since
     2026-12-05: the source check it replaced passed a ``main()`` that discarded the parsed flag at run time.
  g1 (setup .venv, real graph) ``KnowledgeDialogueCodes``: a NEW declaration gets ``batch_variants=True`` (the default,
     like ``user_words``), every job already in the graph is pinned False (both finished v6 / v7 jobs keep their ids),
     False re-hashes, no ``user_augment`` stores False; g2 ``run()`` passes ``--batch_variants`` iff True; the option
     needs ``user_augment``.
``--selftest``: mutants (the default flipped off, the pins on the existing call sites dropped, the default flipped to
batched, the batched path still pairing, variants reversed, each variant encoded alone, the windows' lead-in dropped,
``main()`` dropping the parsed flag, the hash always carrying the flag, ``run()`` dropping the flag) must each fail
the check it targets (``EXPECT``): a graph that fails to load (g1a0) catches nothing by itself.

Setup root (graph stage in the setup .venv, encode stage in moshi_family_venv; ~2 min):
    CUDA_HOME=/usr HF_HUB_OFFLINE=1 .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/knowledge/check_knowledge_variant_encode.py
        [--selftest]
"""

import argparse
import ast
import contextlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

SETUP = os.getcwd()
HERE = os.path.abspath(__file__)
VENV = "work/i6_experiments/users/dorian_koch/jobs/venv/CreateVenv.{}/output/venv/bin/python"
STAGE_PY = {"graph": ".venv/bin/python", "enc": VENV.format("moshi_family_venv_v1")}
MUTANTS = {
    "graph": ["default_off", "unpinned_site", "hash_always", "run_no_flag"],
    "enc": [
        "default_batched",
        "batched_pairs",
        "batched_reversed",
        "batched_singles",
        "variant_row0",
        "lead_dropped",
        "main_drops_flag",
    ],
}
#: the check each mutant must fail (``--selftest``): a mutant caught only by another check -- e.g. a crash during the
#: graph load, reported as g1a0 -- does not count (2026-12-05 review: a load crash used to count as caught)
EXPECT = {
    "default_off": "g1b",
    "unpinned_site": "g1a ",
    "hash_always": "g1a ",
    "run_no_flag": "g2",
    "default_batched": "e1",
    "batched_pairs": "e3a",
    "batched_reversed": "e4a",
    "batched_singles": "e3a",
    "variant_row0": "e1",
    "lead_dropped": "e5",
    "main_drops_flag": "e6",
}
assert sorted(EXPECT) == sorted(m for ms in MUTANTS.values() for m in ms)
FINISHED = ("KnowledgeDialogueCodes.DMgw9Srb4bmg", "KnowledgeDialogueCodes.uNaVPOSTXVly")  # v6 / v7, finished
FAILS = []
FRAME = 1920
V = 3


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------------------------------------------------ graph (.venv)


def stage_graph(mutant, _tmp):
    sys.path.insert(0, os.path.join(SETUP, "recipe"))
    sys.path.insert(0, os.path.join(SETUP, "recipe", "sisyphus"))
    os.environ.setdefault("CUDA_HOME", "/usr")
    logging.disable(logging.WARNING)
    from sisyphus import tk
    from sisyphus.loader import config_manager

    from i6_experiments.users.dorian_koch.speech_llm import persona_knowledge

    cls = persona_knowledge.KnowledgeDialogueCodes
    if mutant == "default_off":  # a new declaration would not get the option
        cls.__init__.__kwdefaults__["batch_variants"] = False
    if mutant == "unpinned_site":  # the existing call sites without their explicit False
        real_init = cls.__init__

        def unpinned(self, *a, **k):
            k.pop("batch_variants", None)
            real_init(self, *a, **k)

        cls.__init__ = unpinned
    if mutant == "hash_always":  # the flag (and every other opt-in) always hashed
        from sisyphus import Job

        cls.hash = classmethod(lambda c, parsed_args: Job.hash.__func__(c, dict(parsed_args)))
    loaded = None
    try:
        config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])
    except AssertionError as e:  # e.g. a recipe site that looks up an existing job by its id (a re-hashed one is gone)
        loaded = e
    check("g1a0 the recipe graph loads", loaded is None, repr(loaded)[:200])
    # the id checks run on whatever was declared, also after a failed load: a mutant must be caught HERE, not by the
    # load failing (the knowledge-codes jobs are declared before the benchmarks whose asserts a re-hash trips)
    ids = {f"{type(j).__name__}.{j._sis_id().split('.')[-1]}" for j in tk.sis_graph.jobs()}
    codes = sorted(i for i in ids if i.startswith("KnowledgeDialogueCodes."))
    # g1a judges ids only once the declarations were reached (as many knowledge-codes jobs as finished ones): a load
    # that failed before them is g1a1, so absent jobs can never pass for moved ids (2026-12-05 review)
    reached = len(codes) >= len(FINISHED)
    check("g1a1 the knowledge-codes declarations were reached", reached, str(codes))
    check("g1a both finished knowledge-codes jobs keep their ids in the graph", not reached or set(FINISHED) <= ids,
          str(codes))  # fmt: skip
    in_graph = [j for j in tk.sis_graph.jobs() if f"{type(j).__name__}.{j._sis_id().split('.')[-1]}" in FINISHED]
    check(
        "g1d the finished v6 / v7 jobs are pinned batch_variants=False",
        len(in_graph) == len(FINISHED) and all(j.batch_variants is False for j in in_graph),
        f"{len(in_graph)} jobs",
    )

    x = tk.Path("/nonexistent/check_knowledge_variant_encode")
    voice_dir = os.path.join(_tmp, "voices")
    os.makedirs(voice_dir, exist_ok=True)
    open(os.path.join(voice_dir, "v.wav"), "wb").close()
    aug = {"variants": 3, "seed": 0, "augment": {"gain_prob": 0.5, "noise_prob": 0.0, "echo_reverb_prob": 0.3}}
    kw = {
        "corpora": [("a", x)],
        "voice_dir": tk.Path(voice_dir),
        "voice_alias": "v",
        "venv_python_path": x,
        "loudness_norm": {},
        "user_augment": aug,
        "user_words": False,
    }
    default, off, on = cls(**kw), cls(**kw, batch_variants=False), cls(**kw, batch_variants=True)
    check(
        "g1b a NEW declaration gets batch_variants=True (= explicit True); the pinned False re-hashes",
        default.batch_variants is True and default._sis_id() == on._sis_id() != off._sis_id(),
        f"{default._sis_id()[-12:]} {on._sis_id()[-12:]} {off._sis_id()[-12:]}",
    )
    many = cls(**{**kw, "user_augment": {**aug, "variants": 9}})
    check("g1e more variants than the worker batches: stored False", many.batch_variants is False)
    noaug = cls(**{**kw, "user_augment": None})
    check(
        "g1c without user_augment the flag is stored False (nothing to batch) and the id is the pinned-False one",
        noaug.batch_variants is False
        and noaug._sis_id() == cls(**{**kw, "user_augment": None}, batch_variants=False)._sis_id(),
    )

    got = {}

    def fake_run(cmd, **_kw):
        got["cmd"] = [str(c) for c in cmd]

    real_run = persona_knowledge.subprocess.run
    persona_knowledge.subprocess.run = fake_run
    try:
        for tag, job in (("on", on), ("off", off)):
            if mutant == "run_no_flag" and tag == "on":
                job.batch_variants = False  # run() ignoring what the job holds
            with contextlib.suppress(RuntimeError):  # "worker wrote no summary.json": the fake worker wrote nothing
                job.run()
            got[tag] = got["cmd"]
    finally:
        persona_knowledge.subprocess.run = real_run
    check(
        "g2 run() passes --batch_variants iff the job has it",
        "--batch_variants" in got["on"] and "--batch_variants" not in got["off"],
    )


# ------------------------------------------------------------------------------------------------ encode
# (moshi_family_venv)


class FakeMimi:
    """CPU stand-in: ``encode([C, 1, T]) -> [C, 8, T / 1920]`` int64, per frame a function of that frame's samples; the
    same for every row of a batch of 2 (the reference shape), shifted on every 4th frame for any other batch size, and
    moved by the length of the input (a stand-in for Mimi's history dependence: the windows' lead-in matters)."""

    frame_rate = 12.5
    sample_rate = 24000

    def __init__(self):
        self.calls = []  # one list of the batch's rows (numpy) per encode call

    def encode(self, x):
        import torch

        arr = x[:, 0, :].cpu().numpy()
        self.calls.append([r.copy() for r in arr])
        c, t = arr.shape
        f = arr.reshape(c, t // FRAME, FRAME).sum(-1)  # [C, F]
        base = (
            np.round(f * 100).astype("int64")[:, None, :] * (np.arange(8)[None, :, None] + 3)
            + np.arange(8)[None, :, None]
            + (t // FRAME) % 5
        ) % 2048
        if c == 2:  # row 0 of a pair differs from row 1 (measured), as the real Mimi
            base = (
                base
                + (np.arange(t // FRAME) % 3 == 0).astype("int64")[None, None, :] * (1 - np.arange(2)[:, None, None])
            ) % 2048
        else:
            shift = (np.arange(t // FRAME) % 4 == 0).astype("int64")[None, None, :] * (1 + np.arange(c)[:, None, None])
            base = (base + shift) % 2048
        return torch.from_numpy(base.astype("int64"))


def old_encode_offline(mimi, a, b, *, device, window_sec, lead_sec):
    """``podcast_ingest_main.encode_offline`` as it was before 2026-12-05 (verbatim, two channels)."""
    import torch

    n = max(a.shape[0], b.shape[0])
    n_frames = int(np.ceil(n / FRAME))
    x = np.zeros((2, n_frames * FRAME), dtype=np.float32)
    x[0, : a.shape[0]] = a
    x[1, : b.shape[0]] = b
    xt = torch.from_numpy(x[:, None, :]).to(device)  # [2, 1, T]
    wf = round(window_sec * 24000 / FRAME)
    lf = round(lead_sec * 24000 / FRAME)
    parts = []
    with torch.no_grad():
        for f0 in range(0, n_frames, wf):
            s = max(0, f0 - lf)
            e = min(n_frames, f0 + wf)
            codes = mimi.encode(xt[:, :, s * FRAME : e * FRAME])
            parts.append(codes[:, :, f0 - s : e - s].cpu())
    return torch.cat(parts, dim=-1)[:, :, :n_frames].to(torch.int16).numpy()


class _Reached(Exception):
    """Raised by the stubbed ``user_variant_columns``: main() got that far; nothing after it is under test."""


def main_hands_flag(tmp, flag, drop_flag=False):
    """The ``batched`` the REAL ``knowledge_codes.main()`` hands ``user_variant_columns`` for one row, with or without
    ``--batch_variants`` (the graph stage sees the CLI flag, the encode stage calls the function directly: neither
    sees what main() does with it). Everything main() loads is stubbed; ``drop_flag``: the mutant that discards the
    parsed flag at run time (``args.batch_variants = False`` after parsing)."""
    import argparse
    import types
    from unittest import mock

    import datasets
    import huggingface_hub
    import pyarrow as pa
    import soundfile as sf

    from speech_llm.full_duplex.moshi_family.corpora import knowledge_codes as kc
    from speech_llm.full_duplex.moshi_family.corpora import persona_voice_codes
    from speech_llm.full_duplex.moshi_family.ingest import podcast_ingest_main, podcast_mimi_encode
    from speech_llm.full_duplex.internal_models.personaplex.models import loaders

    wav = os.path.join(tmp, "voice.wav")
    sf.write(wav, np.zeros(5 * 24000, np.float32), 24000)
    n = FRAME * 5
    seen = []

    def uvc(mimi, a, waves, recs, aug_cfg, n_frames, device, *, batched=False):
        seen.append(batched)
        raise _Reached

    def row(*_a, **_k):
        z = np.zeros(n, np.float32)
        return z, z, [], {"aug": ([z] * V, [{}] * V)}

    real_parse = argparse.ArgumentParser.parse_args

    def parse_dropping(self, *a, **k):
        args = real_parse(self, *a, **k)
        args.batch_variants = False
        return args

    aug = {"variants": V, "seed": 0, "augment": {"gain_prob": 0.5}}
    argv = ["knowledge_codes", "--out", os.path.join(tmp, "out"), "--voice_wav", wav, "--user_augment", json.dumps(aug),
            "--system_prompt", "x", "--loudness_norm", "{}", "--device", "cpu", "--workers", "1",
            *(["--batch_variants"] if flag else []), "a=/nonexistent/corpus"]  # fmt: skip
    table = types.SimpleNamespace(data=types.SimpleNamespace(table=pa.table({"id": ["r0"]})))
    with contextlib.ExitStack() as st:
        st.enter_context(mock.patch.object(sys, "argv", argv))
        st.enter_context(mock.patch.object(huggingface_hub, "hf_hub_download", lambda *a, **k: "mimi.safetensors"))
        st.enter_context(mock.patch.object(loaders, "get_mimi", lambda *a, **k: FakeMimi()))
        st.enter_context(
            mock.patch.object(persona_voice_codes, "encode_voice_prompt", lambda *a, **k: np.zeros((8, 3)))
        )
        st.enter_context(mock.patch.object(podcast_mimi_encode, "open_noise_pool", lambda *a, **k: None))
        st.enter_context(mock.patch.object(datasets, "load_from_disk", lambda *a, **k: table))
        st.enter_context(mock.patch.object(podcast_ingest_main, "encode_pair", lambda *a, **k: np.zeros((2, 8, 5))))
        st.enter_context(mock.patch.object(kc, "prepare_row", row))
        st.enter_context(mock.patch.object(kc, "user_variant_columns", uvc))
        if drop_flag:
            st.enter_context(mock.patch.object(argparse.ArgumentParser, "parse_args", parse_dropping))
        with contextlib.suppress(Exception):  # _Reached, possibly wrapped by the dataset writer
            kc.main()
    return seen[0] if seen else None


def old_user_variant_columns(mimi, a, waves, recs, aug_cfg, n_frames, device):
    """``user_variant_columns`` as it was before 2026-12-05 (verbatim)."""
    from speech_llm.full_duplex.moshi_family.ingest.podcast_ingest_main import encode_pair
    from speech_llm.full_duplex.moshi_family.training.train_data_common import UserAugmentCfg

    var = []
    for w in waves:
        enc = encode_pair(mimi, a, w, device=device, chunk_sec=0.0, mode="offline")
        assert enc.shape[-1] == n_frames, (enc.shape, n_frames)
        var.append(enc[1])
    meta = {"clean_prob": UserAugmentCfg(**aug_cfg["augment"]).clean_prob(), "user": recs}
    if aug_cfg["augment"].get("clip_peak") is not None:
        meta["clip_peak"] = float(aug_cfg["augment"]["clip_peak"])
    return {
        "codes_user_aug": np.stack(var).astype(np.int16).reshape(-1),
        "n_user_aug": len(var),
        "user_aug_json": json.dumps(meta),
    }


def stage_enc(mutant, _tmp):
    import torch

    sys.path.insert(0, os.path.join(SETUP, "recipe"))
    sys.path.insert(0, os.path.join(SETUP, "recipe"))
    from speech_llm.full_duplex.moshi_family.corpora import knowledge_codes as kc
    from speech_llm.full_duplex.moshi_family.ingest import podcast_ingest_main as pim

    real_uvc = kc.user_variant_columns
    if mutant == "default_batched":
        kc.user_variant_columns = lambda *a, batched=False, **k: real_uvc(*a, batched=True, **k)
    elif mutant == "batched_pairs":
        kc.user_variant_columns = lambda *a, batched=False, **k: real_uvc(*a, batched=False, **k)
    elif mutant == "batched_reversed":

        def rev(mimi, a, waves, recs, aug_cfg, n, dev, *, batched=False):
            return real_uvc(mimi, a, waves[::-1] if batched else waves, recs, aug_cfg, n, dev, batched=batched)

        kc.user_variant_columns = rev
    elif mutant == "lead_dropped":
        real_ch = pim.encode_offline_channels
        pim.encode_offline_channels = lambda m, chans, **k: real_ch(m, chans, **{**k, "lead_sec": 0.0})
    elif mutant == "variant_row0":  # the legacy pair with the variant at row 0
        real_pair = pim.encode_pair
        pim.encode_pair = lambda m, a, b, **k: real_pair(m, b, a, **k)[::-1]
    elif mutant == "batched_singles":
        real_ch = pim.encode_offline_channels
        pim.encode_offline_channels = lambda m, chans, **k: np.concatenate(
            [real_ch(m, [c], **k) for c in chans], axis=0
        )

    aug_cfg = {
        "variants": V,
        "seed": 0,
        "augment": {"gain_prob": 0.5, "noise_prob": 0.3, "echo_reverb_prob": 0.3, "clip_peak": 1.0},
    }
    rng = np.random.default_rng(0)
    for n in (FRAME * 13 + 500, FRAME * 40):  # a partial last frame; a longer clip
        a = (rng.standard_normal(n) * 0.1).astype(np.float32)
        u = (rng.standard_normal(n) * 0.1).astype(np.float32)
        waves = [(rng.standard_normal(n) * 0.1).astype(np.float32) for _ in range(V)]
        recs = [{"gain_db": float(v)} for v in range(V)]
        nf = int(np.ceil(n / FRAME))
        tag = f"n={n}"

        def pad(x):
            return np.pad(x, (0, nf * FRAME - x.shape[0]))

        def codes_of(arrs):  # the fake's codes for a batch, computed independently of the code under test
            return FakeMimi().encode(torch.from_numpy(np.stack([pad(x) for x in arrs])[:, None])).numpy()

        def run(batched, fn=None):
            m = FakeMimi()
            pim.encode_pair(m, a, u, device="cpu", chunk_sec=0.0, mode="offline")  # main()'s clean pair
            fn = fn or kc.user_variant_columns
            kw = {"batched": True} if batched else {}
            cols = fn(m, a, waves, recs, aug_cfg, nf, "cpu", **kw)
            return m, cols

        m_def, c_def = run(False)
        ref = np.stack([codes_of([a, w])[1] for w in waves]).astype(np.int16).reshape(-1)
        check(f"e1 default path = pair encode row 1 [{tag}]", np.array_equal(c_def["codes_user_aug"], ref))
        _m_old, c_old = run(False, old_user_variant_columns)
        check(
            f"e2 default path == the pre-change function, every column [{tag}]",
            all(np.array_equal(c_def[k], c_old[k]) if k == "codes_user_aug" else c_def[k] == c_old[k] for k in c_old)
            and set(c_def) == set(c_old),
        )

        m_b, c_b = run(True)

        def n_a(m):
            return sum(int(np.array_equal(r, pad(a))) for call in m.calls for r in call)

        check(
            f"e3a batched: ONE variant encode call of {V} rows (after main's clean pair) [{tag}]",
            len(m_b.calls) == 2 and len(m_b.calls[1]) == V,
            f"calls {[len(c) for c in m_b.calls]}",
        )
        check(
            f"e3b batched: the clean a is encoded once per row, default {V + 1}x [{tag}]",
            n_a(m_b) == 1 and n_a(m_def) == V + 1,
            f"{n_a(m_b)} vs {n_a(m_def)}",
        )
        check(
            f"e3c batched: same columns, dtype, shape, n_user_aug, user_aug_json [{tag}]",
            set(c_b) == set(c_def)
            and c_b["codes_user_aug"].dtype == c_def["codes_user_aug"].dtype
            and c_b["codes_user_aug"].shape == c_def["codes_user_aug"].shape
            and c_b["n_user_aug"] == V
            and c_b["user_aug_json"] == c_def["user_aug_json"],
        )
        want = codes_of(waves).astype(np.int16).reshape(-1)
        check(
            f"e4a batched codes = the V variants as one batch, variant v in row v [{tag}]",
            np.array_equal(c_b["codes_user_aug"], want),
        )
        check(
            f"e4b batched differs from the default on the fake (so e1/e2 can fail) [{tag}]",
            not np.array_equal(c_b["codes_user_aug"], c_def["codes_user_aug"]),
        )

        m5 = FakeMimi()
        for kw5 in ({"window_sec": 60.0, "lead_sec": 30.0}, {"window_sec": 0.5, "lead_sec": 0.2}):
            want5 = old_encode_offline(m5, a, u, device="cpu", **kw5)
            r1 = pim.encode_offline_channels(m5, [a, u], device="cpu", **kw5)
            r2 = pim.encode_offline(m5, a, u, device="cpu", **kw5)
            check(
                f"e5 encode_offline / encode_offline_channels == the pre-change encode_offline {kw5} [{tag}]",
                np.array_equal(r1, want5) and np.array_equal(r2, want5) and r1.shape == (2, 8, nf),
            )

    drop = mutant == "main_drops_flag"
    on, off = main_hands_flag(_tmp, True, drop), main_hands_flag(_tmp, False, drop)
    check(
        "e6 the real main() hands user_variant_columns batched=True iff --batch_variants",
        on is True and off is False,
        f"(with the flag {on}, without {off})",
    )


def run_stage(stage, mutant, tmp):
    env = dict(os.environ, CUDA_HOME=os.environ.get("CUDA_HOME", "/usr"), HF_HUB_OFFLINE="1")
    cmd = [os.path.join(SETUP, STAGE_PY[stage]), HERE, "--stage", stage, "--tmp", tmp] + (
        ["--mutant", mutant] if mutant else []
    )
    r = subprocess.run(cmd, env=env, capture_output=mutant is not None, text=True, cwd=SETUP, check=False)
    if mutant is None:
        return r.returncode
    # a mutant counts as caught only by a failed CHECK ("N failed ['...']"), not by a crash before the checks ran, and
    # only by the check it targets (EXPECT): another check failing on the way (a graph-load crash) is not a catch
    m = re.search(r"\d+ failed (\[.*\])\s*$", r.stdout, re.M)
    failed = ast.literal_eval(m.group(1)) if m else []
    hit = [f for f in failed if f.startswith(EXPECT[mutant])]
    print(
        f"    {stage}/{mutant}: failed {[f.split()[0] for f in failed]}, expected {EXPECT[mutant].strip()}", flush=True
    )
    return 1 if hit else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=sorted(STAGE_PY), default=None)
    ap.add_argument("--mutant", default=None)
    ap.add_argument("--tmp", default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.stage is not None:
        if args.mutant is not None:
            assert args.mutant in MUTANTS[args.stage], args.mutant
        {"graph": stage_graph, "enc": stage_enc}[args.stage](args.mutant, args.tmp)
        print(f"{args.stage}{'/' + args.mutant if args.mutant else ''}: {len(FAILS)} failed {FAILS}", flush=True)
        sys.exit(1 if FAILS else 0)
    with tempfile.TemporaryDirectory(prefix="check_knowledge_variant_encode_") as tmp:
        rc = [run_stage(s, None, tmp) for s in STAGE_PY]
        ok = all(c == 0 for c in rc)
        print(f"{'ALL PASS' if ok else 'FAILED'} (stages {'/'.join(STAGE_PY)} exit {rc})", flush=True)
        if not args.selftest:
            sys.exit(0 if ok else 1)
        caught = []
        for stage, ms in MUTANTS.items():
            for m in ms:
                c = run_stage(stage, m, tempfile.mkdtemp(prefix=f"m_{m}_", dir=tmp))
                caught.append(c != 0)
                print(f"{'CAUGHT' if c != 0 else 'MISSED'} mutant {stage}/{m}", flush=True)
        print(f"selftest: {sum(caught)}/{len(caught)} mutants caught", flush=True)
        sys.exit(0 if ok and all(caught) else 1)


if __name__ == "__main__":
    main()

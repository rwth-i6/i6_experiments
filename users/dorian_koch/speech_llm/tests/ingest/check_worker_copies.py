"""Guard: the standalone podcast / Open Yap workers share their helpers, or keep pinned copies identical.

Why (duplication audit item 8, 2026-10-12): ``podcast_episode_main.py`` (episode diarisation, DuplexChat venv) runs as a
standalone script in a foreign venv (torch 2.11) that must not import the ``moshi_family`` package. Since 2026-12-05
it loads ``openyap_common.py`` (``exclusive_spans``, the reference-clip rule) and ``podcast_ingest_main.py``
(``next_part_index``) BY PATH from its own directory instead of carrying copies. (Until 2026-12 a third worker,
``podcast_duplex_main.py``, also carried ``ffmpeg_to_wav`` and ``download``; it was deleted with
``PodcastDuplexIngest``.)

Open Yap (``openyap_ingest_main.py``) still copies the zero-lag ``xcorr`` and the clip-length constants (that file
waits for its pending conversion). Both ingests write ``speaker_ref_meta_json`` that ``VoicePromptCodes`` reads as one
rule, so those copies are pinned here. ``xcorr`` is the only check that separation happened.

  [1] the episode worker defines none of the shared helpers itself and binds each from its sibling file;
      loaded by path (as the job runs it), each is the sibling's function and answers like it;
  [2] each numeric pair agrees on random and edge inputs (constant channel, different lengths, a scaled copy);
  [3] the reference-clip constants have the same values.

CAN FAIL: the self-test re-adds a local ``exclusive_spans`` / ``next_part_index`` to the episode worker, drops the
mean subtraction from either ``xcorr`` and changes a clip constant; each must be flagged.

Run from the setup root, no GPU, ~1 s:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/ingest/check_worker_copies.py
"""

import ast
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
MF = SETUP / "recipe" / "speech_llm" / "full_duplex" / "moshi_family" / "ingest"
B = "podcast_episode_main.py"
OY, OC = "openyap_ingest_main.py", "openyap_common.py"
PI = "podcast_ingest_main.py"
FILES = (B, OY, OC, PI)
#: name in the episode worker -> (sibling module, its function)
SHARED = {
    "exclusive_spans": ("openyap_common", "exclusive_spans"),
    "next_part_index": ("podcast_ingest_main", "next_part_index"),
}
NUMERIC_PAIRS = [(B, "xcorr", OY, "zero_lag_xcorr")]
CONST_PAIRS = [(B, OY, "SPEAKER_REF_SEC"), (B, OY, "SPEAKER_REF_MIN_EXCLUSIVE_SEC")]


def _fn(src: str, name: str) -> ast.FunctionDef:
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant):
        fn.body = fn.body[1:]
    return fn


def _const(src: str, name: str):
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return ast.literal_eval(n.value)
    return None


def _load(src: str, name: str):
    """The function alone, compiled from its source (the scripts' top level needs nothing but numpy for these)."""
    ns = {"np": np}
    exec(compile(ast.Module(body=[_fn(src, name)], type_ignores=[]), name, "exec"), ns)
    return ns[name]


def _inputs():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(48_000).astype(np.float32)
    y = rng.standard_normal(47_000).astype(np.float32)
    yield x, y
    yield x, 0.5 * x + 0.1 * rng.standard_normal(len(x)).astype(np.float32)  # correlated
    yield x, np.full_like(x, 0.3)  # constant channel -> 0
    yield x + 3.0, -2.0 * x  # offset + scaled copy -> -1
    yield np.zeros(10, np.float32), np.zeros(10, np.float32)


def _bound_from_sibling(tree: ast.Module, name: str, sibling: str, attr: str) -> bool:
    """``name = _sibling("<sibling>").<attr>`` at module level."""
    for n in tree.body:
        if (
            isinstance(n, ast.Assign)
            and [ast.unparse(t) for t in n.targets] == [name]
            and ast.unparse(n.value) == f"_sibling({sibling!r}).{attr}"
        ):
            return True
    return False


def check(srcs: dict[str, str]) -> list[str]:
    bad = []
    tree = ast.parse(srcs[B])
    local = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for name, (sib, attr) in SHARED.items():
        if local & {name, f"_{name}"}:
            bad.append(f"{name}: {B} defines its own copy again (load it from {sib}.py)")
        if not _bound_from_sibling(tree, name, sib, attr):
            bad.append(f"{name}: {B} no longer binds it as _sibling({sib!r}).{attr}")
    for a, na, b, nb in NUMERIC_PAIRS:
        fa, fb = _load(srcs[a], na), _load(srcs[b], nb)
        for k, (x, y) in enumerate(_inputs()):
            va, vb = fa(x.copy(), y.copy()), fb(x.copy(), y.copy())
            if not np.isclose(va, vb, rtol=0, atol=1e-12):
                bad.append(f"{nb}: input {k}: {a}:{na} -> {va!r}, {b}:{nb} -> {vb!r}")
    for a, b, name in CONST_PAIRS:
        va, vb = _const(srcs[a], name), _const(srcs[b], name)
        if va is None or va != vb:
            bad.append(f"{name}: {a} = {va!r}, {b} = {vb!r}")
    return bad


def check_loaded() -> list[str]:
    """[1] at run time: the worker loaded by path, as the job starts it, binds the siblings' functions."""
    spec = importlib.util.spec_from_file_location("pem", MF / B)
    pem = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pem)
    bad = []
    for name, (sib, _attr) in SHARED.items():
        got = getattr(pem, name).__code__.co_filename
        if os.path.basename(got) != f"{sib}.py":
            bad.append(f"{name}: comes from {got}, not {sib}.py")
    turns = [
        {"speaker": "A", "start": 0.0, "end": 10.0},
        {"speaker": "B", "start": 2.0, "end": 3.0},
        {"speaker": "B", "start": 9.0, "end": 12.0},
    ]
    want = {
        "A": [(3.0, 9.0), (0.0, 2.0)],  # a cut in the middle, one span cut short
        "B": [(10.0, 12.0)],  # the overlapped part removed
    }
    short = [{"speaker": "A", "start": 0.0, "end": 4.0}, {"speaker": "B", "start": 0.25, "end": 2.0}]
    for spk, spans in want.items():
        if pem.exclusive_spans(turns, spk) != spans:
            bad.append(f"exclusive_spans {spk}: {pem.exclusive_spans(turns, spk)!r}, want {spans!r}")
    touching = [{"speaker": "A", "start": 0.0, "end": 4.0}, {"speaker": "B", "start": 0.0, "end": 2.0}]
    if pem.exclusive_spans(touching, "A") != [(2.0, 4.0)]:  # no zero-length span at a shared start
        bad.append(f"exclusive_spans: shared start: {pem.exclusive_spans(touching, 'A')!r}")
    if pem.exclusive_spans(short, "A") != [(2.0, 4.0), (0.0, 0.25)]:  # a quarter-second prefix is kept
        bad.append(f"exclusive_spans: short prefix lost: {pem.exclusive_spans(short, 'A')!r}")
    with tempfile.TemporaryDirectory() as d:
        for n in ("part_0", "part_3.tmp", "other"):
            os.mkdir(os.path.join(d, n))
        if pem.next_part_index(d) != 4:
            bad.append(f"next_part_index: {pem.next_part_index(d)} (want 4)")
    return bad


MUTATIONS = [
    (B, "    a -= a.mean()\n", "", "the episode worker xcorr drops the mean subtraction", "zero_lag_xcorr: input"),
    (OY, "    a -= a.mean()\n", "", "the Open Yap xcorr drops the mean subtraction", "zero_lag_xcorr: input"),
    (OY, "SPEAKER_REF_SEC = 30.0\n", "SPEAKER_REF_SEC = 20.0\n", "the Open Yap clip length changes", "SPEAKER_REF_SEC"),
    (
        B,
        "\n\ndef xcorr(",
        "\n\ndef _exclusive_spans(turns, speaker):\n    return []\n\n\ndef xcorr(",
        "the episode worker re-adds a span-cut copy",
        "exclusive_spans: ",
    ),
    (
        B,
        'next_part_index = _sibling("podcast_ingest_main").next_part_index\n',
        "\n\ndef next_part_index(parts_dir):\n    return len(os.listdir(parts_dir))\n",
        "the episode worker re-adds a part counter",
        "next_part_index: ",
    ),
]


def main():
    srcs = {f: (MF / f).read_text() for f in FILES}
    bad = check(srcs) + check_loaded()
    failed = bool(bad)
    print(
        f"[{'ok' if not bad else 'FAIL'}] {len(SHARED)} helpers shared by path, {len(NUMERIC_PAIRS)} numeric pair(s) "
        f"agree, {len(CONST_PAIRS)} constant(s) equal"
    )
    for b in bad:
        print(f"   - {b}")
    for f, old, new, what, expect in MUTATIONS:
        assert srcs[f].count(old) >= 1, f"self-test: {f} no longer contains {old!r} -- update {what!r}"
        got = [g for g in check({**srcs, f: srcs[f].replace(old, new, 1)}) if expect in g]
        failed |= not got
        print(f"[{'ok' if got else 'FAIL'}] can fail: {what:44s} -> {(got or ['NOT flagged'])[0][:90]}")
    if failed:
        sys.exit(1)
    print("\nthe standalone workers share their helpers; the pinned copies agree")


if __name__ == "__main__":
    main()

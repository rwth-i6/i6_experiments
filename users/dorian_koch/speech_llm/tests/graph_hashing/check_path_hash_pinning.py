"""Guard: external corpus paths hash by a FROZEN identity, not by where the data currently sits.

A creator-less ``tk.Path`` hashes by its absolute string (``sisyphus/job_path.py::Path._sis_hash``
returns ``sis_hash_helper((creator, path))``). So a raw ``tk.Path("/hpcwork/.../fisher/LDC2004S13")``
ties every downstream job hash to that literal location: relocate the corpus -- or port the setup to
another cluster -- and ``FisherSphToWav`` re-hashes, then ``FisherToMoshiTrainData``, then every
Fisher-trained arm. ~400 GB of ``fisher_prep`` is orphaned and the arms retrain, for a change that
moved no data and no code.

``training_corpora.py`` (``training.py`` before the C2 split) therefore pins those paths with ``hash_overwrite``
(``track_rl.py``'s one absolute ``work/`` reference, the ckpt1400 salvage, was removed on 2026-10-29). This check
exists because that pinning is **invisible when it works** -- nothing fails, nothing warns, and the damage only shows
up on a migration nobody is doing the day the pin is removed.

Two things are checked, and both matter:

  1. The identity ``Path(p, hash_overwrite=p) == Path(p)`` still holds. The pins were applied on the
     strength of it -- ``hash_overwrite``'s setter wraps a bare string to ``(None, value)``, which is
     exactly what a creator-less path already hashes. If a sisyphus upgrade changed that, every pin
     would silently become a *different* hash and cascade the retrain this guard exists to prevent.
  2. The pinned literals still hash to the values the existing job dirs were built with. This is what
     catches somebody "tidying up" ``_FISHER_HASH_ROOT`` to follow ``_fisher_root`` after the corpus
     moves -- the single most natural way to undo the fix.

  3. (section 4) Every Fisher path in ``training_corpora.py`` and ``track_rl_v2.py`` goes through the pinned
     ``training_corpora.fisher_path``. CAN FAIL: ``--mutant unpinned_helper | hash_root_moved | raw_path_call_site``.

Run from the setup root, no GPU needed:
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/graph_hashing/check_path_hash_pinning.py [--mutant M]
"""

import ast
import hashlib
import os
import sys
from pathlib import Path as _FsPath

# abspath, NOT resolve(): every entry under `recipe/` is a symlink into one of the `projects/`
# repos, so resolve() would land in `projects/` and the source-inspection checks below would look
# for files that only exist under `recipe/`.
RECIPE = _FsPath(os.path.abspath(__file__)).parents[6]  # .../recipe
sys.path.insert(0, str(RECIPE))
sys.path.insert(0, str(RECIPE / "sisyphus"))

from sisyphus import tk  # noqa: E402

failures = []

#: path -> sha256(_sis_hash())[:16], captured 2026-08-05 from the live graph, whose Fisher job ids
#: (FisherSphToWav.bb5Gjm6qeOg8, PrepareFisherDatasetJob.B3nfAjGOSR4d, FisherToMoshiTrainData
#: .JJi8ACF3GodT / .98IFVP8879x4 / .E6HnLS4wyaba) match the job dirs already on disk. These are the
#: FROZEN identities -- if the corpus moves, the path above them changes and these do NOT.
PINNED = {
    "/hpcwork/tt201262/corpora/fisher/LDC2004S13": "b89d011094588edf",
    "/hpcwork/tt201262/corpora/fisher/LDC2005S13": "fc8e4c4c3c1b4551",
    "/hpcwork/tt201262/corpora/fisher/LDC2004T19/fe_03_p1_tran/data/trans": "e34f72722dd46e8f",
    "/hpcwork/tt201262/corpora/fisher/LDC2005T19/fe_03_p2_tran/data/trans": "49ed3519ebd7120b",
    "/rwthfs/rz/cluster/home/tt201262/setups/2026-01-speech-llm/work/i6_experiments/users/"
    "dorian_koch/speech_llm/rl_finetune/RLFinetune.FESvleKrAwPk/output/run_dir": "34cb2bb472941657",
}


def digest(path):
    return hashlib.sha256(path._sis_hash()).hexdigest()[:16]


# --- 1. pinning is still a no-op for a path that has NOT moved -----------------------------------
failures.extend(
    f"hash_overwrite is no longer identity-preserving for {p!r} -- every pin in the recipe just became a different hash"
    for p in PINNED
    if tk.Path(p)._sis_hash() != tk.Path(p, hash_overwrite=p)._sis_hash()
)
print(f"[ok] identity holds      hash_overwrite=p == bare Path(p) for all {len(PINNED)} pinned paths")

# --- 2. the frozen literals still produce the hashes the job dirs were built with -----------------
for p, want in PINNED.items():
    got = digest(tk.Path(p, hash_overwrite=p))
    if got != want:
        failures.append(f"pinned hash changed for {p!r}: {got} != {want} -- downstream jobs will re-run")
print("[ok] literals unchanged  all 5 frozen identities hash as they did on 2026-08-05")

# --- 3. and pinning actually DOES decouple the hash from the location ----------------------------
# The whole point. If this stops being true the pins are decoration.
moved = "/somewhere/else/fisher/LDC2004S13"
original = "/hpcwork/tt201262/corpora/fisher/LDC2004S13"
if tk.Path(moved, hash_overwrite=original)._sis_hash() != tk.Path(original)._sis_hash():
    failures.append("a relocated-but-pinned path no longer hashes as the original -- pinning is broken")
if tk.Path(moved)._sis_hash() == tk.Path(original)._sis_hash():
    failures.append("an UNPINNED relocated path hashes as the original -- then this guard is testing nothing")
print("[ok] decoupling works    a moved-but-pinned path keeps its hash; a moved unpinned one does not")

# --- 4. the recipe really uses the pins ----------------------------------------------------------
# Checking the property without checking the call sites would pass happily on an unpinned recipe.
# The pinned helper is training_corpora.fisher_path (module level since the two-sided Fisher corpus, which
# track_rl_v2.py builds from the same four paths); every Fisher path in either file goes through it.
DOR = RECIPE / "speech_llm/full_duplex/sis_recipe/doriank"
FISHER_FILES = ("training_corpora.py", "tracks/rl/track_rl_v2.py")
MUTANTS = {
    # the helper's pin dropped: a relocation re-hashes every Fisher job
    "unpinned_helper": ("training_corpora.py", ', hash_overwrite=f"{_FISHER_HASH_ROOT}/{rel}"', ""),
    # the frozen root "tidied" to follow the data
    "hash_root_moved": (
        "training_corpora.py",
        '_FISHER_HASH_ROOT = "/hpcwork/tt201262/corpora/fisher"',
        '_FISHER_HASH_ROOT = "/hpcwork/tt201262/data/fisher"',
    ),
    # a new call site that bypasses the helper
    "raw_path_call_site": (
        "tracks/rl/track_rl_v2.py",
        'fisher_path("LDC2004S13")',
        'tk.Path(f"{_FISHER_ROOT}/LDC2004S13")',
    ),
}


def _calls(tree, names):
    return [
        n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names
    ]


def check_call_sites(srcs: dict) -> list:
    """``srcs``: file name -> source. The failures of the call-site checks (empty = pinned)."""
    out = []
    trees = {k: ast.parse(v) for k, v in srcs.items()}
    tc = trees["training_corpora.py"]
    roots = [
        n.value.value
        for n in ast.walk(tc)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_FISHER_HASH_ROOT" for t in n.targets)
        and isinstance(n.value, ast.Constant)
    ]
    helper = [n for n in tc.body if isinstance(n, ast.FunctionDef) and n.name == "fisher_path"]
    pinned_helper = bool(helper) and any(
        isinstance(c.func, ast.Attribute) and c.func.attr == "Path"
        and any(k.arg == "hash_overwrite" and "_FISHER_HASH_ROOT" in ast.unparse(k.value) for k in c.keywords)
        for c in ast.walk(helper[0]) if isinstance(c, ast.Call)
    )  # fmt: skip
    if len(roots) != 1 or not pinned_helper:
        out.append("training_corpora.fisher_path no longer pins to _FISHER_HASH_ROOT")
    # The recipe's own hash keys == the frozen ones: the root literal joined with each call's relative path
    # (a relocation that edits _FISHER_HASH_ROOT along with _FISHER_ROOT fails here; the literals above still pass).
    want = {p for p in PINNED if "/corpora/fisher/" in p}
    for name, tree in trees.items():
        calls = _calls(tree, {"fisher_path", "_fisher_path"})
        rels = [c.args[0].value for c in calls if c.args and isinstance(c.args[0], ast.Constant)]
        keys = {f"{r}/{rel}" for r in roots for rel in rels}
        if len(calls) < 4 or len(rels) != len(calls) or keys != want:
            out.append(f"{name}: Fisher call sites {sorted(keys)} ({len(calls)} calls) != the frozen {sorted(want)}")
        # a tk.Path built from the corpus location without hash_overwrite= is unpinned
        unpinned = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "Path"
            and n.args
            and any(s in ast.unparse(n.args[0]) for s in ("_FISHER_ROOT", "_fisher_root", "/corpora/fisher"))
            and not any(k.arg == "hash_overwrite" for k in n.keywords)
        ]
        if unpinned:
            out.append(f"{name} builds a Fisher tk.Path without hash_overwrite (line {unpinned}) -- unpinned")
    return out


SRCS = {f: (DOR / f).read_text() for f in FISHER_FILES}
_mut = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv else None
if _mut:
    f, old, new = MUTANTS[_mut]
    assert SRCS[f].count(old) == 1, f"mutant anchor not found in {f}: {old!r}"
    SRCS[f] = SRCS[f].replace(old, new)
failures += check_call_sites(SRCS)
print("[ok] call sites pinned   training_corpora.py and track_rl_v2.py route all 4 Fisher paths through fisher_path()")

if failures:
    print("\nFAILED:", file=sys.stderr)
    for f in failures:
        print(f"  - {f}", file=sys.stderr)
    raise SystemExit(1)

print("\nexternal corpus paths hash by frozen identity -- the setup can be relocated without re-running")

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

Run from the setup root, no GPU needed:
    CUDA_HOME=/usr .venv/bin/python \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_path_hash_pinning.py
"""

import ast
import hashlib
import os
import sys
from pathlib import Path as _FsPath

# abspath, NOT resolve(): every entry under `recipe/` is a symlink into one of the `projects/`
# repos, so resolve() would land in `projects/` and the source-inspection checks below would look
# for files that only exist under `recipe/`.
RECIPE = _FsPath(os.path.abspath(__file__)).parents[5]  # .../recipe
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
for p in PINNED:
    if tk.Path(p)._sis_hash() != tk.Path(p, hash_overwrite=p)._sis_hash():
        failures.append(
            f"hash_overwrite is no longer identity-preserving for {p!r} -- every pin in "
            f"the recipe just became a different hash"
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
src = (RECIPE / "speech_llm/full_duplex/sis_recipe/doriank/training_corpora.py").read_text()
if "_FISHER_HASH_ROOT" not in src or "hash_overwrite" not in src:
    failures.append("training_corpora.py no longer pins the Fisher paths")
# The recipe's own hash keys == the frozen ones: _FISHER_HASH_ROOT's literal joined with each _fisher_path("<rel>") call
# (a relocation that edits _FISHER_HASH_ROOT along with _fisher_root fails here; the literals above would still pass).
_tree = ast.parse(src)
_roots = [
    n.value.value
    for n in ast.walk(_tree)
    if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "_FISHER_HASH_ROOT" for t in n.targets)
    and isinstance(n.value, ast.Constant)
]
_rels = [
    n.args[0].value
    for n in ast.walk(_tree)
    if isinstance(n, ast.Call)
    and isinstance(n.func, ast.Name)
    and n.func.id == "_fisher_path"
    and n.args
    and isinstance(n.args[0], ast.Constant)
]
_keys = {f"{r}/{rel}" for r in _roots for rel in _rels}
_want = {p for p in PINNED if "/corpora/fisher/" in p}
if len(_roots) != 1 or _keys != _want:
    failures.append(f"training_corpora.py's Fisher hash keys {sorted(_keys)} != the frozen {sorted(_want)}")
if src.count("_fisher_path(") < 5:  # the def + 4 call sites
    failures.append(
        f"expected 4+ _fisher_path() call sites in training_corpora.py, found {src.count('_fisher_path(') - 1} "
        f"-- a Fisher path added without pinning?"
    )
# A tk.Path built from _fisher_root WITHOUT hash_overwrite= is unpinned (AST, so the helper's own pinned call, which
# ruff put on one line in b4ca9a00, does not read as a hit).
_unpinned = [
    n.lineno
    for n in ast.walk(ast.parse(src))
    if isinstance(n, ast.Call)
    and isinstance(n.func, ast.Attribute)
    and n.func.attr == "Path"
    and n.args
    and "_fisher_root" in ast.unparse(n.args[0])
    and not any(k.arg == "hash_overwrite" for k in n.keywords)
]
if _unpinned:
    failures.append(
        f"training_corpora.py builds a Fisher tk.Path directly from _fisher_root (line {_unpinned}) -- unpinned"
    )
print("[ok] call sites pinned   training_corpora.py routes all 4 Fisher paths through _fisher_path()")

if failures:
    print("\nFAILED:", file=sys.stderr)
    for f in failures:
        print(f"  - {f}", file=sys.stderr)
    raise SystemExit(1)

print("\nexternal corpus paths hash by frozen identity -- the setup can be relocated without re-running")

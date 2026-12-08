"""Guard: the manifest-only Seamless merge (``MergeSeamlessAudio(layout="manifest")``) reads exactly like the old
symlink merge, and only the finished merge keeps the symlinks.

The symlink merge spent an inode per shard file (4 per interaction); the manifest-only merge writes one file whose
records name the download shard holding their files (``dir``). Both readers go through
``transcript_util.seamless_interactions``.
  [1] the real caller ``seamless_audio_dir``: improvised/dev (finished) builds the pinned symlink merge with its old
      job id; a new split builds the manifest-only merge; no job copies the legacy pin.
  [2] the real writer (``MergeSeamlessAudio.merge``, both layouts) on two mini shards of real Seamless files: the
      manifest layout is one file; ``seamless_interactions`` gives the same records and the same file bytes.
  [3] the real consumers on both layouts give byte-identical outputs: ``seamless_encode_main.main`` (real Mimi on CPU,
      energy VAD) and ``separation/benchmark_main.main`` (a stub separator: the readers are what is checked).
  [4] CAN FAIL: a reader that ignores ``dir``, one that requires it (the old layout unreadable), a merge that drops
      ``dir``, a pin that is never applied (a new split symlinks).

From the setup root, CPU (~3 min):
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/ingest/check_seamless_merge_layout.py
"""

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

SETUP = os.getcwd()
sys.path[:0] = [f"{SETUP}/recipe/speech_llm/full_duplex", f"{SETUP}/recipe", f"{SETUP}/recipe/sisyphus"]
os.environ.setdefault("CUDA_HOME", "/usr")
sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib
from _guardlib import patched, source_mutant  # noqa: E402

import transcript_util  # noqa: E402
from moshi_family.rl.data import seamless_encode_main  # noqa: E402
from separation import benchmark_main  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm import seamless_jobs as SJ  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.hashing import legacy_pins as LP  # noqa: E402

#: The finished improvised/dev download shards: the guard copies a few real interactions out of two of them.
REAL_SHARDS = [
    "work/i6_experiments/users/dorian_koch/speech_llm/seamless_jobs/SeamlessAudioDownloadJob.oi0cFctpuCc3/output/data",
    "work/i6_experiments/users/dorian_koch/speech_llm/seamless_jobs/SeamlessAudioDownloadJob.krqyMRk3a6FR/output/data",
]
FAILS: list[str] = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


class _Var:
    def __init__(self, p):
        self.p = str(p)

    def get(self):
        return self.p


def n_inodes(d) -> int:
    return sum(len(dirs) + len(files) for _r, dirs, files in os.walk(d))


def digest(d) -> dict:
    return {
        p.relative_to(d).as_posix(): hashlib.sha1(p.read_bytes()).hexdigest()
        for p in sorted(Path(d).rglob("*"))
        if p.is_file()
    }


def mini_shards(root: Path) -> list[Path]:
    """Two shards of the real download layout, each holding the two shortest interactions of a real shard that last
    at least 30 s (the real shards also list 0-byte, 0 s files)."""
    out = []
    for k, real in enumerate(REAL_SHARDS):
        recs = [json.loads(ln) for ln in (Path(SETUP) / real / "manifest.jsonl").read_text().splitlines() if ln]
        recs = [r for r in recs if min(r["durations"].values()) >= 30]
        recs = sorted(recs, key=lambda r: max(r["durations"].values()))[:2]
        d = root / f"shard{k}"
        for sub in ("audio", "transcripts"):
            (d / sub).mkdir(parents=True)
        for r in recs:
            for fid in r["files"]:
                shutil.copyfile(Path(SETUP) / real / "audio" / f"{fid}.flac", d / "audio" / f"{fid}.flac")
                shutil.copyfile(Path(SETUP) / real / "transcripts" / f"{fid}.json", d / "transcripts" / f"{fid}.json")
        (d / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        out.append(d)
    return out


def merge(shards, out: Path, layout: str) -> Path:
    job = object.__new__(SJ.MergeSeamlessAudio)
    job.__dict__.update(in_dirs=[_Var(s) for s in shards], layout=layout, out_dir=_Var(out))
    out.mkdir(parents=True)
    job.merge()
    return out


def run_main(main, *argv):
    old = sys.argv
    sys.argv = ["main", *argv]
    try:
        main()
    finally:
        sys.argv = old


class _StubSeparator:
    """Returns the mixture scaled two ways: deterministic, depends on every sample read."""

    def separate(self, mix, sr):
        return [0.7 * mix, 0.3 * mix]


def consumers(merged: Path, out: Path) -> dict:
    """Digests of the encode worker's and the separation benchmark's outputs on ``merged``."""
    enc = out / "encode"
    enc.mkdir(parents=True)
    run_main(
        seamless_encode_main.main,
        "--audio_dir",
        str(merged),
        "--out_dir",
        str(enc),
        "--per_axis_cap",
        "2",
        "--vad_backend",
        "energy",
        "--both_directions",
    )
    sep = out / "separation"
    cwd = os.getcwd()
    os.chdir(out)  # the benchmark writes progress.json into its cwd
    try:
        with patched(benchmark_main, "build_separator", lambda name: _StubSeparator()):
            run_main(
                benchmark_main.main,
                "--audio_dir",
                str(merged),
                "--out_dir",
                str(sep),
                "--separator",
                "stub",
                "--num_examples",
                "1",
            )
    finally:
        os.chdir(cwd)
    return {"encode": digest(enc), "separation": digest(sep)}


def readers_agree(old: Path, new: Path) -> str | None:
    """None if ``seamless_interactions`` gives the same records and file bytes for both merges, else why not."""
    a, b = transcript_util.seamless_interactions(str(old)), transcript_util.seamless_interactions(str(new))
    if not a or [(r.key, r.files) for r in a] != [(r.key, r.files) for r in b]:
        return f"records differ or empty ({len(a)} vs {len(b)})"
    for ra, rb in zip(a, b):
        for kind in ("audio", "transcripts"):
            for fid in ra.files:
                if Path(getattr(ra, kind)[fid]).read_bytes() != Path(getattr(rb, kind)[fid]).read_bytes():
                    return f"{kind} of {fid} differs"
    return None


def all_layouts(root: Path, tag: str) -> tuple:
    shards = mini_shards(root / tag)
    old = merge(shards, root / tag / "merge_symlinks", "symlinks")
    new = merge(shards, root / tag / "merge_manifest", "manifest")
    return old, new


def same_downstream(root: Path, tag: str) -> tuple:
    """(readers agree, consumers' outputs equal and non-empty, inodes old/new) for a fresh tree under ``root/tag``."""
    old, new = all_layouts(root, tag)
    why = None
    try:
        why = readers_agree(old, new)
        co, cn = consumers(old, root / tag / "out_symlinks"), consumers(new, root / tag / "out_manifest")
        same = co == cn and any(k.startswith("codes/") for k in co["encode"]) and "results.jsonl" in co["separation"]
    except (OSError, KeyError, ValueError, AssertionError, RuntimeError) as e:
        why, same = f"{type(e).__name__}: {e}", False
    return why, same, n_inodes(old), n_inodes(new)


def main():
    print("[1] the real caller")
    from speech_llm.full_duplex.sis_recipe.doriank.venvs import moshi_family_venv

    pinned = SJ.seamless_audio_dir(venv_python_path=moshi_family_venv(), label="improvised", split="dev").creator
    fresh = SJ.seamless_audio_dir(venv_python_path=moshi_family_venv(), label="naturalistic", split="dev").creator
    _why, ids = LP.LEGACY_PINS[("MergeSeamlessAudio", "layout", "symlinks")]
    pid = pinned._sis_id().rsplit(".", 1)[1]
    check(pinned.layout == "symlinks" and pid in ids, f"improvised/dev keeps the symlink merge {pid}")
    check(fresh.layout == "manifest", f"a new split's merge is manifest-only ({fresh.layout})")
    check(not LP.violations([pinned, fresh]), "no job copies the legacy pin")

    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        root = Path(tmp)
        print("[2]+[3] writer, reader and consumers on both layouts (real files)")
        why, same, n_old, n_new = same_downstream(root, "base")
        check(n_new == 1, f"the manifest-only merge is one file (symlink merge: {n_old} inodes)")
        check(why is None, f"seamless_interactions: same records and file bytes on both layouts ({why})")
        check(same, "encode worker and separation benchmark: byte-identical, non-empty outputs on both layouts")

        print("[4] CAN FAIL")
        mutants = (
            (
                "reader ignores dir",
                transcript_util,
                "seamless_interactions",
                'root = r.get("dir", audio_dir)',
                "root = audio_dir",
            ),
            (
                "reader requires dir (old layout unreadable)",
                transcript_util,
                "seamless_interactions",
                'root = r.get("dir", audio_dir)',
                'root = r["dir"]',
            ),
            ("merge drops dir", SJ, "manifest_merge", '"dir": os.path.abspath(d)', '"_": 0'),
        )
        for k, (label, owner, name, old, new) in enumerate(mutants):
            with source_mutant(owner, name, old, new):
                fn = transcript_util.seamless_interactions
                with (
                    patched(seamless_encode_main, "seamless_interactions", fn),
                    patched(benchmark_main, "seamless_interactions", fn),
                ):
                    why, same, _o, _n = same_downstream(root, f"mutant{k}")
            check(why is not None or not same, f"mutant '{label}' is caught ({why})")
        with source_mutant(LP, "pinned_or_default", "if legacy._sis_id()", "if True or legacy._sis_id()"):
            j = SJ.seamless_audio_dir(venv_python_path=moshi_family_venv(), label="special", split="dev").creator
        check(j.layout == "symlinks" and LP.violations([j]), "mutant 'pin always applied': a new split is flagged")

    print("\nFAILURES: " + ("; ".join(FAILS) if FAILS else "none"))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

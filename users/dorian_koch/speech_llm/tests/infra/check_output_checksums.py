"""Job outputs written by ``clip_store.write_clips`` and ``file_tree_store.pack_tree`` carry a verified SHA256SUMS.

The storage fault of 2026-11-26..28 left right-size outputs of zeros/foreign bytes behind jobs that finished; the
writer never noticed (``output_checksums`` docstring). What would go wrong without this guard:
  * the writers go back to a plain ``save_to_disk`` -> no SHA256SUMS, nothing hashed before the data reached Lustre
  * the read-back compares against the bytes that were just stored (or skips the compare) -> a corrupt copy passes
  * a corrupt copy is retried but the error is swallowed -> the job still finishes on garbage
  * SHA256SUMS misses a file, lists itself, or does not match what ``sha256sum -c`` computes

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/infra/check_output_checksums.py
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

import numpy as np  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.lib import clip_store, file_tree_store  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.lib import output_checksums as oc  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def sums_ok(out_dir, label):
    sums = Path(out_dir) / oc.SUMS_NAME
    check(f"{label}: SHA256SUMS exists", sums.is_file())
    if not sums.is_file():
        return
    listed = sorted(line.split("  ", 1)[1] for line in sums.read_text().splitlines())
    files = sorted(
        str(p.relative_to(out_dir)) for p in Path(out_dir).rglob("*") if p.is_file() and p.name != oc.SUMS_NAME
    )
    check(f"{label}: lists every file, not itself", listed == files, f"{listed} vs {files}")
    r = subprocess.run(
        ["sha256sum", "--quiet", "-c", oc.SUMS_NAME], cwd=out_dir, capture_output=True, text=True, check=False
    )
    check(f"{label}: sha256sum -c passes", r.returncode == 0, r.stdout + r.stderr)


def clips():
    rng = np.random.default_rng(0)
    return [(i, (rng.integers(-3000, 3000, 2400 + 10 * i) / 32768).astype(np.float32), 24000) for i in range(5)]


def tree(root):
    for i in range(3):
        d = Path(root) / str(i)
        d.mkdir(parents=True)
        (d / "output.wav").write_bytes(os.urandom(5000))
        (d / "output.json").write_text('{"i": %d}' % i)


def main():
    base = tempfile.mkdtemp(prefix="check_output_checksums.")
    # 1-2: the real writers leave a SHA256SUMS that sha256sum agrees with
    clip_store.write_clips(f"{base}/clips", clips())
    sums_ok(f"{base}/clips", "write_clips")
    check("write_clips: dataset still reads back", len(clip_store.open_clips(f"{base}/clips")) == 5)
    tree(f"{base}/src")
    file_tree_store.pack_tree(f"{base}/src", f"{base}/tree")
    sums_ok(f"{base}/tree", "pack_tree")

    # 3: the storage corrupts every copy -> the writer raises, it does not finish on garbage
    real = oc._copy_once

    def corrupt(src, dst):
        real(src, dst)
        with open(dst, "r+b") as f:
            f.seek(os.path.getsize(dst) // 2)
            f.write(b"\0" * 64)

    oc._copy_once = corrupt
    try:
        clip_store.write_clips(f"{base}/clips_bad", clips())
        raised = False
    except RuntimeError as e:
        raised = "differs from what was written" in str(e)
    oc._copy_once = real
    check("persistent corruption raises RuntimeError", raised)

    # 4: a transient corruption (first copy only) is retried and the final file is correct
    calls = {"n": 0}

    def once(src, dst):
        calls["n"] += 1
        (corrupt if calls["n"] == 1 else real)(src, dst)

    oc._copy_once = once
    try:
        file_tree_store.pack_tree(f"{base}/src", f"{base}/tree_retry")
        ok = True
    except Exception as e:  # noqa: BLE001
        ok, detail = False, repr(e)
    else:
        detail = ""
    oc._copy_once = real
    check("transient corruption is retried", ok and calls["n"] > 1, detail)
    sums_ok(f"{base}/tree_retry", "pack_tree after retry")

    # 5: the read-back is uncached where the filesystem allows it (Lustre and local disks do; tmpfs does not)
    _, mode = oc.sha256_uncached(f"{base}/tree/state.json")
    print(f"[info] read-back mode under {base}: {mode}")

    import shutil

    shutil.rmtree(base, ignore_errors=True)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

"""Guard: InstallFFmpeg's portability check (``tts.ldd_stray_deps``) fails loud when ``ldd`` itself fails.

Before 2026-11-30 it parsed ``ldd``'s stdout without looking at the exit code, so a binary ldd could not read (missing,
truncated) gave empty output = "no stray deps" = a pass.
  1. the real built FFmpeg (``output/ffmpeg``) has no stray deps (skipped only if the setup has no output/ffmpeg;
     an install without bin/ffmpeg fails);
  2. a missing binary and a non-ELF file (what a truncated binary looks like to ldd) raise;
  3. CAN FAIL: the old code (the exit-code check removed from the source) returns [] for both;
  4. an unresolved library on the allowlist (``libz.so.1 => not found``) counts as stray.
Setup ``.venv`` from the setup root, a few seconds.
"""

import inspect
import os
import sys
import tempfile
import textwrap
import types

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")  # settings.py refuses to load without it
from i6_experiments.users.dorian_koch.speech_llm import tts  # noqa: E402

FAILURES = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILURES.append(what)


real = os.path.realpath("output/ffmpeg")
if os.path.exists(real):
    try:
        stray = tts.ldd_stray_deps(real)
        check(stray == [], f"[1] the built FFmpeg has no stray deps ({stray})")
    except RuntimeError as e:
        check(False, f"[1] the built FFmpeg: {e}")
else:
    print("  skip [1] no output/ffmpeg in this setup")

# [4] an unresolved library on the allowlist (libz) is stray: ldd exits 0 and prints "=> not found"
_run = tts.subprocess.run
tts.subprocess.run = lambda *a, **k: types.SimpleNamespace(
    returncode=0, stdout="\tlibz.so.1 => not found\n\tlibc.so.6 => /lib64/libc.so.6 (0x1)\n", stderr=""
)
try:
    got = tts.ldd_stray_deps("/nonexistent")
finally:
    tts.subprocess.run = _run
check(got == ["libz.so.1 => not found"], f"[4] an unresolved allowed library counts as stray ({got})")

with tempfile.TemporaryDirectory() as tmp:
    junk = os.path.join(tmp, "junk")
    os.makedirs(os.path.join(junk, "bin"))
    with open(os.path.join(junk, "bin", "ffmpeg"), "wb") as f:
        f.write(b"\x7fELF truncated")
    for what, prefix in (("a missing binary", tmp), ("a non-ELF file", junk)):
        try:
            tts.ldd_stray_deps(prefix)
            check(False, f"[2] {what} raises")
        except RuntimeError as e:
            check("ldd" in str(e), f"[2] {what} raises ({str(e)[:70]})")

    src = textwrap.dedent(inspect.getsource(tts.ldd_stray_deps))
    anchor = "if r.returncode != 0:"
    check(src.count(anchor) == 1, "[3] mutation anchor present")
    ns = dict(vars(tts))
    exec(src.replace(anchor, "if False:"), ns)
    old = [ns["ldd_stray_deps"](p) for p in (tmp, junk)]
    check(old == [[], []], f"[3] CAN FAIL: without the exit-code check both pass as no deps ({old})")

print("\nFAILURES: " + ("; ".join(FAILURES) if FAILURES else "none"))
sys.exit(1 if FAILURES else 0)

"""Guard: workers whose resume test is "the file exists" write that file atomically (temp name, then ``os.replace``).

A kill mid-write left a truncated file under its final name, and the resume then took it as done:
``seamless_download_main`` (a half-written FLAC with a header-only duration flowed into the RL codes) and Fisher's
``FisherSphToWav`` (a short ``B.wav``, zero-padded later). Source check on both writers (2026-10-29); can fail: the
pre-fix seamless writer is flagged. ``RlDesignVoices`` (2026-12-01) reused a ``jobs.json`` cut by a kill, so every
retry failed: it now goes through ``sft_dialogues.ensure_json``, driven here on a truncated file (rewritten, valid)
and through a write killed midway (``_CrashJson``: no file, or the old one, under the final name, no temp left);
can fail: the pre-fix "exists = done" rule keeps the truncated file, a direct write leaves a cut file
(``--mutant direct_write`` puts it in place of the real function: the guard fails).

Run from the setup root: ``python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_atomic_writes.py``
"""

import ast
import contextlib
import json
import os
import re
import sys
import tempfile

SITES = {
    "recipe/speech_llm/full_duplex/moshi_family/rl/seamless_download_main.py": [
        r'str\(flac\) \+ "\.tmp"',
        r"os\.replace\(str\(flac\) \+ \"\.tmp\", flac\)",
        r"os\.replace\(tj,",
    ],
    "recipe/i6_experiments/users/dorian_koch/speech_llm/fisher_prep.py": [
        r'dst\.with_suffix\("\.tmp\.wav"\)',
        r"os\.replace\(tmp, dst\)",
    ],
}


def missing(src: str, patterns) -> list:
    return [p for p in patterns if not re.search(p, src)]


SFT_DIALOGUES = "recipe/i6_experiments/users/dorian_koch/speech_llm/sft_dialogues.py"
SITES[SFT_DIALOGUES] = [r'ensure_json\(f"\{w\}/jobs\.json", jobs\)']


DIRECT_WRITE = """
def ensure_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return True
"""


def real_ensure_json(json_mod=json):
    """``sft_dialogues.ensure_json`` itself, lifted from the source (the module imports sisyphus), its ``json`` being
    ``json_mod``; ``--mutant direct_write``: a direct write to the final name instead."""
    ns = {"json": json_mod, "os": os}
    if MUTANT == "direct_write":
        exec(DIRECT_WRITE, ns)
        return ns["ensure_json"]
    tree = ast.parse(open(SFT_DIALOGUES).read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ensure_json")
    exec(compile(ast.Module([fn], []), SFT_DIALOGUES, "exec"), ns)
    return ns["ensure_json"]


class _CrashJson:
    """``json`` whose ``dump`` writes half the text, then dies (a kill mid-write)."""

    load, loads, dumps = staticmethod(json.load), staticmethod(json.loads), staticmethod(json.dumps)

    @staticmethod
    def dump(obj, f, **kw):
        t = json.dumps(obj, **kw)
        f.write(t[: len(t) // 2])
        f.flush()
        raise KeyboardInterrupt("killed mid-write")


def atomic_under_crash(make) -> bool:
    """``make(json_module) -> ensure``; a write killed midway leaves no file (none before) or the old one, and no temp."""
    new = [{"id": f"male_{k}", "text": "y" * 40} for k in range(50)]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "jobs.json")
        for old in (None, [{"id": "old"}]):
            if old is not None:
                with open(p, "w") as f:
                    json.dump(old, f)
            with contextlib.suppress(KeyboardInterrupt):
                make(_CrashJson)(p, new)
            if old is None and os.path.exists(p):
                return False
            if old is not None:
                try:
                    with open(p) as f:
                        if json.load(f) != old:
                            return False
                except ValueError:
                    return False
            if [x for x in os.listdir(d) if x != "jobs.json"]:
                return False
    return True


def _direct(json_mod):
    ns = {"json": json_mod, "os": os}
    exec(DIRECT_WRITE, ns)
    return ns["ensure_json"]


MUTANT = sys.argv[2] if sys.argv[1:2] == ["--mutant"] else None


def survives_cut_write(ensure) -> bool:
    """A ``jobs.json`` truncated by a kill: afterwards it must hold exactly the jobs; an intact one stays untouched."""
    jobs = [{"id": f"female_{k}", "text": "x" * 40} for k in range(50)]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "jobs.json")
        with open(p, "w") as f:
            f.write(json.dumps(jobs)[:123])
        ensure(p, jobs)
        try:
            ok = json.load(open(p)) == jobs
        except ValueError:
            return False
        return ok and ensure(p, jobs) is False and not [x for x in os.listdir(d) if x != "jobs.json"]


def pre_fix(path, obj):  # the old rule: the file exists = it is done
    if not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(obj, f)
    return False


assert not survives_cut_write(pre_fix), "cannot fail"
print("  ok   can fail: the pre-fix jobs.json rule keeps a truncated file")
ensure_ok = survives_cut_write(real_ensure_json())
print(("  ok   " if ensure_ok else "  FAIL ") + "ensure_json rewrites a truncated jobs.json, keeps an intact one")
assert not atomic_under_crash(_direct), "cannot fail"
print("  ok   can fail: a direct write killed midway leaves a cut jobs.json")
crash_ok = atomic_under_crash(real_ensure_json)
print(("  ok   " if crash_ok else "  FAIL ") + "ensure_json killed midway: no file / the old file, no temp left")
ensure_ok = ensure_ok and crash_ok
bad = {path: m for path, pats in SITES.items() if (m := missing(open(path).read(), pats))}
if not ensure_ok:
    bad["ensure_json"] = ["truncated file reused"]
old = 'sf.write(\n    str(out / "audio" / f"{file_id}.flac"),\n'
assert missing(old, SITES["recipe/speech_llm/full_duplex/moshi_family/rl/seamless_download_main.py"]), "cannot fail"
print("  ok   can fail: the pre-fix seamless writer is flagged")
for path, m in bad.items():
    print(f"  FAIL {os.path.basename(path)}: no atomic write ({m})")
if bad:
    raise SystemExit("check_atomic_writes: a resumable writer writes its final file in place")
print("check_atomic_writes: OK")

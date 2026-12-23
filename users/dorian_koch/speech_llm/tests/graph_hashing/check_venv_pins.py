"""Guard: a venv whose output is data or a metric is pinned, so a rebuild under its kept hash changes nothing.

``CreateVenv`` hashes ``hash_overwrite``, not its package list, and runs one ``pip install`` per package group. A
rebuild (``hpc-rerun --finished`` after adding a package, a repair after inode cleanup) re-resolves every unpinned
package to its latest release under the same job id: benchmark ASR, scorer and training-text outputs would then change
with no marker (``whisper_venv`` was unpinned until 2026-10-29). Checks, for each venv in ``PINNED``: every package
requirement is pinned with ``==`` or ``==``-listed in the group's constraints file (``-c``, which must exist). Can fail:
the pre-2026-10-29 ``whisper_venv`` list, a ``-c`` group naming a package its file lacks and a wildcard ``==2.*`` are
flagged.

Run from the setup root: ``CUDA_HOME=/usr .venv/bin/python
recipe/i6_experiments/users/dorian_koch/speech_llm/tests/graph_hashing/check_venv_pins.py``
"""

import os
import re
import sys
import tempfile

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")

from speech_llm.full_duplex.sis_recipe.doriank import venvs

#: venvs whose outputs are data or metrics (the "pin venvs whose output is data" rule)
PINNED = (
    "whisper_venv",
    "voicebench_venv",
    "mtr_eval_venv",
    "moshi_family_venv",
    "duplexchat_venv",
    "npp_venv",
    "chatterbox_venv",
)
FLAGS_WITH_VALUE = {"--index-url", "--extra-index-url", "-f", "--find-links", "-c", "--constraint"}


def _name(req: str) -> str:
    """Normalised distribution name of a requirement (``Foo_Bar[x]>=1`` -> ``foo-bar``)."""
    return re.sub(r"[-_.]+", "-", re.split(r"[\[<>=!~; ]", req, maxsplit=1)[0]).lower()


def _is_pinned(req: str) -> bool:
    """``name==1.0`` with no environment marker: an ``==`` in a marker (``; python_version == "3.11"``) is no pin, and
    a conditional pin (``name==1.0; python_version < "3.10"``) pins only where the marker holds: none either. A
    wildcard (``numpy==2.*``) is a range: a rebuild takes that series' latest release, so no pin."""
    return "==" in req and ";" not in req and "*" not in req


def _constrained(path: str) -> set[str]:
    """Names pinned by a constraints file (``name==version`` lines)."""
    with open(path) as f:
        lines = [ln.split("#")[0].strip() for ln in f]
    return {_name(ln) for ln in lines if _is_pinned(ln)}


def unpinned(packages) -> list[str]:
    """Requirements not fixed to one version: not ``==`` in the token and, when the group passes ``-c <constraints>``,
    not ``==`` in that file either (a ``-c`` group whose file exists but lacks a package would install its latest)."""
    out = []
    for group in packages:
        constrained: set[str] = set()
        if "-c" in group:
            path = str(group[group.index("-c") + 1])
            if not os.path.exists(path):
                out.append(f"constraints file missing: {path}")
                continue
            constrained = _constrained(path)
        skip = False
        for tok in group:
            if skip:
                skip = False
                continue
            if tok in FLAGS_WITH_VALUE:
                skip = True
                continue
            if tok.startswith("-"):
                continue
            if not _is_pinned(tok) and not tok.startswith(("git+", "http", "/")) and _name(tok) not in constrained:
                out.append(tok)
    return out


captured = {}
real = venvs._register_venv
venvs._register_venv = lambda name, *, packages, hash_overwrite: captured.setdefault(name, packages)
try:
    for fn in PINNED:
        f = getattr(venvs, fn)
        getattr(f, "cache_clear", lambda: None)()
        f()
finally:
    venvs._register_venv = real

bad = {}
for name, pk in captured.items():
    u = unpinned(pk)
    print(f"  {'ok  ' if not u else 'FAIL'} {name}{': ' + str(u[:6]) if u else ''}")
    if u:
        bad[name] = u
old_whisper = [
    ["torch", "torchaudio", "--index-url", "https://download.pytorch.org/whl/cu128"],
    ["transformers", "accelerate", "soundfile", "datasets", "faster-whisper"],
]
assert unpinned(old_whisper), "the pre-2026-10-29 whisper_venv list is not flagged"
print("  ok   can fail: the pre-2026-10-29 whisper_venv list is flagged")
with tempfile.TemporaryDirectory() as d:
    cons = os.path.join(d, "x.constraints.txt")
    cons2 = os.path.join(d, "y.constraints.txt")
    with open(cons2, "w") as f:
        f.write("cond-pkg==1.0; python_version < '3.10'\n")
    with open(cons, "w") as f:
        f.write("pinned-pkg==1.0\nOther_Pkg==2.0  # c\nmarker-pkg>=1; python_version == '3.11'\n")
    assert unpinned([["pinned-pkg", "other.pkg>=1", "-c", cons]]) == [], "packages in the constraints file are flagged"
    assert unpinned([["pinned-pkg", "extra-pkg", "-c", cons]]) == ["extra-pkg"], "a package missing from -c not flagged"
    assert unpinned([["extra-pkg==3", "-c", cons]]) == [], "an == pin beside -c is flagged"
    assert unpinned([["marker-pkg", "-c", cons]]) == ["marker-pkg"], "an == in an env marker counted as a pin"
    assert unpinned([["m-pkg; python_version == '3.11'"]]), "an == in an env marker counted as a pin (token)"
    assert unpinned([["cond-pkg", "-c", cons2]]) == ["cond-pkg"], "a conditional constraint counted as a pin"
    assert unpinned([["cond-pkg==1.0; python_version < '3.10'"]]), "a conditional pin (token) counted as a pin"
    assert unpinned([["numpy==2.*"]]) == ["numpy==2.*"], "a wildcard == (a version range) counted as a pin"
    with open(cons2, "w") as f:
        f.write("wild-pkg==2.*\n")
    assert unpinned([["wild-pkg", "-c", cons2]]) == ["wild-pkg"], "a wildcard constraint counted as a pin"
print("  ok   can fail: a -c group flags a package absent from its constraints file")
if bad:
    raise SystemExit(f"check_venv_pins: {len(bad)} data/metric venv(s) with unpinned packages: {sorted(bad)}")
print("check_venv_pins: OK")

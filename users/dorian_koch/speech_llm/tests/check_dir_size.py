"""Guard: no code directory grows past 20 ``.py`` files (``users/dorian_koch/dir_size.py``).

Drives ``dir_size.check_sizes`` on the real tree (the setup root or worktree view this file sits in),
then on mutants in a temporary tree, each of which must fail: a new 21-file dir, a baselined dir growing,
a shrunk dir whose baseline was not lowered, a stale exemption, a stale baseline entry.
Also: an exempt (vendored) dir and ``__init__.py`` are not counted, and ``lower_baseline`` never raises an entry.

    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_dir_size.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import dir_size as ds

ROOT = "r"


def _touch(*parts: str) -> None:
    with open(os.path.join(*parts), "w") as f:
        f.write("")


def check_mutants() -> None:
    with tempfile.TemporaryDirectory() as d:
        for rel, n in {"small": 20, "big": 25, "vendor": 30}.items():
            os.makedirs(os.path.join(d, ROOT, rel))
            for i in range(n):
                _touch(d, ROOT, rel, f"m{i}.py")
        roots = {ROOT: ("vendor",)}
        big = f"{ROOT}/big"
        assert ds.check_sizes(d, roots, {big: 25}) == []  # 20 is allowed; the exempt 30-file dir is not counted
        assert ds.check_sizes(d, roots, {}), "an unbaselined 25-file dir passed"
        _touch(d, ROOT, "small", "__init__.py")
        assert ds.check_sizes(d, roots, {big: 25}) == [], "__init__.py was counted"
        _touch(d, ROOT, "small", "m20.py")
        out = ds.check_sizes(d, roots, {big: 25})
        assert any("small: 21 .py files" in x for x in out), out
        os.rename(os.path.join(d, ROOT, "small", "m20.py"), os.path.join(d, ROOT, "big", "m25.py"))
        out = ds.check_sizes(d, roots, {big: 25})
        assert any("grew to 26" in x for x in out), out
        out = ds.check_sizes(d, roots, {big: 27})
        assert any("lower its baseline" in x for x in out), out
        assert ds.lower_baseline(d, roots, {big: 27}) == {big: 26}
        assert ds.lower_baseline(d, roots, {big: 20}) == {big: 20}, "lower_baseline raised an entry"
        out = ds.check_sizes(d, {ROOT: ("vendor", "gone")}, {big: 26})
        assert any("gone does not exist" in x for x in out), out
        out = ds.check_sizes(d, roots, {big: 26, f"{ROOT}/nope": 30})
        assert any("nope: no such dir" in x for x in out), out


def check_real_tree() -> None:
    setup = ds.find_setup_root(os.path.dirname(os.path.abspath(__file__)))
    fails = ds.check_sizes(setup, ds.ROOTS, ds.load_baseline())
    assert not fails, "\n".join(fails)


if __name__ == "__main__":
    check_mutants()
    print("mutants: OK")
    check_real_tree()
    print("real tree: OK")

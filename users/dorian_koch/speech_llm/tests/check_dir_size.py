"""Guard: no code directory grows past 20 ``.py`` files (``users/dorian_koch/dir_size.py``).

Drives ``dir_size.check_sizes`` on the real tree (the setup root or worktree view this file sits in),
then on mutants in a temporary tree, each of which must fail: a new 21-file dir, a baselined dir growing,
a shrunk dir whose baseline was not lowered, a stale exemption, a stale baseline entry,
a raised or new baseline entry (vs the merge base, also on main itself), a dot-prefixed dir, an unreadable dir,
a baseline write that fails halfway.
Also: an exempt (vendored) dir and ``__init__.py`` are not counted, and ``lower_baseline`` never raises an entry.

    python3 recipe/i6_experiments/users/dorian_koch/speech_llm/tests/check_dir_size.py
"""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import dir_size as ds


def _touch(*parts: str) -> None:
    with open(os.path.join(*parts), "w") as f:
        f.write("")


def check_mutants() -> None:
    ROOT = "r"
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

        # a baseline edit cannot launder growth: raised or new entries fail against the merge base's baseline
        assert ds.check_sizes(d, roots, {big: 26}, base={big: 26}) == []
        out = ds.check_sizes(d, roots, {big: 26}, base={big: 25})
        assert any("raised to 26" in x for x in out), out
        out = ds.check_sizes(d, roots, {big: 26}, base={})
        assert any("new (not in" in x for x in out), out

        # dot-prefixed dirs are code unless they are caches or environments
        os.makedirs(os.path.join(d, ROOT, ".hidden"))
        for i in range(25):
            _touch(d, ROOT, ".hidden", f"m{i}.py")
        out = ds.check_sizes(d, roots, {big: 26})
        assert any(".hidden: 25 .py files" in x for x in out), out

        # an unreadable dir is an error, not an absent dir; one inside an exempt tree is not looked at
        os.makedirs(os.path.join(d, ROOT, "vendor", "private"))
        for sub in (os.path.join(d, ROOT, ".hidden"), os.path.join(d, ROOT, "vendor", "private")):
            os.chmod(sub, 0)
        try:
            if os.access(os.path.join(d, ROOT, ".hidden"), os.R_OK):
                print("unreadable-dir mutant skipped: this user bypasses mode bits")
            else:
                try:
                    ds.check_sizes(d, roots, {big: 26})
                    raise AssertionError("unreadable dir passed")
                except RuntimeError as e:
                    assert "cannot read" in str(e), e
                os.chmod(os.path.join(d, ROOT, ".hidden"), 0o755)
                out = ds.check_sizes(d, roots, {big: 26})  # only the exempt tree has an unreadable dir now
                assert any(".hidden: 25 .py files" in x for x in out), out
        finally:
            for sub in (os.path.join(d, ROOT, ".hidden"), os.path.join(d, ROOT, "vendor", "private")):
                os.chmod(sub, 0o755)

        # a failed baseline write keeps the old file and leaves no temp file
        path = os.path.join(d, "baseline.json")
        ds.save_baseline({big: 26}, path)
        try:
            ds.save_baseline({big: object()}, path)
            raise AssertionError("unserialisable baseline saved")
        except TypeError:
            pass
        assert ds.load_baseline(path) == {big: 26}, "failed write destroyed the baseline"
        assert sorted(x for x in os.listdir(d) if x.endswith(".tmp") or x == "baseline.json") == ["baseline.json"]

        # the rewrite keeps the old file's mode (mkstemp makes 0600); a new file is 0644
        os.chmod(path, 0o664)
        ds.save_baseline({big: 25}, path)
        assert os.stat(path).st_mode & 0o777 == 0o664, "rewriting the baseline changed its mode"
        os.unlink(path)
        ds.save_baseline({big: 25}, path)
        assert os.stat(path).st_mode & 0o777 == 0o644, "a new baseline is not 0644"
        ds.save_baseline({big: 26}, path)

        # on main itself the baseline is compared with the previous commit, not with itself
        repo = os.path.join(d, "repo")
        os.makedirs(repo)
        bpath = os.path.join(repo, "b.json")
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", repo]
        subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
        for v in (25, 26):
            ds.save_baseline({big: v}, bpath)
            subprocess.run([*git, "add", "b.json"], check=True)
            subprocess.run([*git, "commit", "-q", "-m", str(v)], check=True)
        assert ds.base_baseline(bpath) == {big: 25}, "on main the baseline was compared with itself"


def check_real_tree() -> None:
    setup = ds.find_setup_root(os.path.dirname(os.path.abspath(__file__)))
    fails = ds.check_sizes(setup, ds.ROOTS, ds.load_baseline(), ds.base_baseline())
    assert not fails, "\n".join(fails)


if __name__ == "__main__":
    check_mutants()
    print("mutants: OK")
    check_real_tree()
    print("real tree: OK")

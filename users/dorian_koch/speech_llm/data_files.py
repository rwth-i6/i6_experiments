"""Data files outside the work dir (voice bank, ...): hashed by a key that does not depend on where they live.

A creator-less ``tk.Path("/abs/file")`` or an absolute path string in a hashed job argument hashes by its absolute
path: moving the file, another cluster or another user's copy re-hashes every job that reads it (and everything
downstream). A data file is instead named by its path RELATIVE to ``DATA_ROOT``: :func:`data_path` (a ``tk.Path``) or
:func:`data_str` (a ``str``, for driver args and spec fields) put it at ``DATA_ROOT/<rel>`` and hash it by
``"data:<rel>"``. Moving the data = changing ``DATA_ROOT`` (or the file's ``rel``-preserving copy): no hash moves.

The files that entered hashed arguments by their absolute path before 2026-11-30 keep that path as their hash key
(``LEGACY_DATA_KEYS``, frozen, never extend): byte for byte the hash the absolute path had, so no finished job moves,
while the file's location still comes from ``DATA_ROOT``. Guard: ``tests/check_portable_hashes.py`` (fails on a hashed
creator-less path or path string by absolute path that is not in this list).
"""

from __future__ import annotations

#: where the data files live (location only: changing it moves no hash)
DATA_ROOT = "/hpcwork/p0023999/tt201262"

#: rel path under ``DATA_ROOT`` -> the absolute path it was hashed as before 2026-11-30 (FROZEN; never add one: a new
#: data file hashes by ``"data:<rel>"``)
LEGACY_DATA_KEYS = {
    # the voice bank's jre00 prompt (analysis/live_voice_bank.py, 2026-09-24): Haru evals and RL, the voice study
    "talk/voice_bank/previews/jre00.wav": "/hpcwork/p0023999/tt201262/talk/voice_bank/previews/jre00.wav",
}


def hash_key(rel: str) -> str:
    """The string a data file hashes as: its frozen absolute path if it has one, else ``"data:<rel>"``."""
    assert not rel.startswith("/") and ".." not in rel.split("/"), rel
    return LEGACY_DATA_KEYS.get(rel, f"data:{rel}")


class DataStr(str):
    """A data file's location as a ``str`` (driver args, rl_spec fields, ``open``) that hashes as its key."""

    def __new__(cls, location: str, key: str):
        s = super().__new__(cls, location)
        s.hash_key = key
        return s

    def __reduce__(self):
        return DataStr, (str(self), self.hash_key)

    def _sis_hash(self):
        from sisyphus.hash import sis_hash_helper  # manager side only: importable without sisyphus

        return sis_hash_helper(self.hash_key)  # byte for byte what a plain str ``hash_key`` hashes to

    def path(self):
        """The same file as a creator-less ``tk.Path`` (an input of the job) with the same key."""
        from sisyphus import tk

        return tk.Path(str(self), hash_overwrite=(None, self.hash_key))


def data_str(rel: str) -> DataStr:
    """``DATA_ROOT/<rel>`` as a str, hashed by :func:`hash_key`."""
    return DataStr(f"{DATA_ROOT}/{rel}", hash_key(rel))


def data_path(rel: str):
    """``DATA_ROOT/<rel>`` as a creator-less ``tk.Path``, hashed by :func:`hash_key`."""
    return data_str(rel).path()

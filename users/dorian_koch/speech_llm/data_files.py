"""Data files outside the work dir (voice bank, corpora, feeds): hashed by a key that does not depend on where they live.

A creator-less ``tk.Path("/abs/file")`` or an absolute path string in a hashed job argument hashes by its absolute
path: moving the file, another cluster or another user's copy re-hashes every job that reads it (and everything
downstream). A data file is instead named by a data root (``DATA_ROOTS``) and its path RELATIVE to it:
:func:`data_path` (a ``tk.Path``) or :func:`data_str` (a ``str``, for driver args and spec fields) put it at
``DATA_ROOTS[root]/<rel>`` and hash it by ``"data:<rel>"`` (the root's name is not hashed: a file may change roots).
Moving the data = changing a root (or copying it to the same ``rel`` under another root): no hash moves.
So a ``rel`` names ONE file whichever root holds it (intended: a move between roots must not re-hash); two different
files at the same ``rel`` under two roots would hash as one. The guard's [7] fails a graph that reads one ``rel``
from two locations.

The files that entered hashed arguments by their absolute path before 2026-11-30 keep that path as their hash key
(``LEGACY_DATA_KEYS``, frozen, never extend): byte for byte the hash the absolute path had, so no finished job moves,
while the file's location still comes from its root. Guard: ``tests/check_portable_hashes.py`` (fails on a hashed
creator-less path or path string by absolute path that is not in this list, and on a path with a data key that was
written by hand instead of through these helpers, so it would not follow a moved root).
"""

from __future__ import annotations

#: where the data files live, by name (location only: changing one moves no hash)
DATA_ROOTS = {
    "project": "/hpcwork/p0023999/tt201262",  # the project's hpcwork (voice bank, probes)
    "personal": "/hpcwork/tt201262",  # the personal hpcwork (corpora, feeds)
}

#: rel path -> the absolute path it was hashed as before 2026-11-30 (FROZEN; never add one: a new data file hashes by
#: ``"data:<rel>"``). Two lists, both closed:
#: * 2026-11-30 (first): jre00, the one file converted with this module.
#: * 2026-11-30 (second, the ONLY sanctioned extension; the user chose frozen keys over re-keying): the six files the
#:   guard listed as pending (Fisher x4, the JRE feed, the CTC head transcripts). Re-keying them would re-run Fisher
#:   prep, its training data and every Fisher-trained arm, the podcast corpus and the CTC-question evals. The four
#:   Fisher keys were already pinned by ``hash_overwrite`` in ``training.py`` since 2026-08 (``check_path_hash_pinning``).
LEGACY_DATA_KEYS = {
    # the voice bank's jre00 prompt (analysis/live_voice_bank.py, 2026-09-24): Haru evals and RL, the voice study
    "talk/voice_bank/previews/jre00.wav": "/hpcwork/p0023999/tt201262/talk/voice_bank/previews/jre00.wav",
    # --- the second list (see above); nothing may follow it
    # LDC Fisher English (training_corpora.py: FisherSphToWav, PrepareFisherDatasetJob)
    "corpora/fisher/LDC2004S13": "/hpcwork/tt201262/corpora/fisher/LDC2004S13",
    "corpora/fisher/LDC2005S13": "/hpcwork/tt201262/corpora/fisher/LDC2005S13",
    "corpora/fisher/LDC2004T19/fe_03_p1_tran/data/trans": "/hpcwork/tt201262/corpora/fisher/LDC2004T19/fe_03_p1_tran/data/trans",
    "corpora/fisher/LDC2005T19/fe_03_p2_tran/data/trans": "/hpcwork/tt201262/corpora/fisher/LDC2005T19/fe_03_p2_tran/data/trans",
    # the JRE RSS snapshot (track_podcast.JRE_FEED: PodcastWorkIndex)
    "podcast_feeds/jre_GLT1412515089_2026-09-19.xml": "/hpcwork/tt201262/podcast_feeds/jre_GLT1412515089_2026-09-19.xml",
    # the CTC arm's head transcripts (track_persona_depth.CTC_QCTX_HYPS: HeadTranscriptQuestions)
    "user_text_probe/head_eval_ctc/per_unit.jsonl": "/hpcwork/p0023999/tt201262/user_text_probe/head_eval_ctc/per_unit.jsonl",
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


def data_str(rel: str, root: str = "project") -> DataStr:
    """``DATA_ROOTS[root]/<rel>`` as a str, hashed by :func:`hash_key`."""
    return DataStr(f"{DATA_ROOTS[root]}/{rel}", hash_key(rel))


def data_path(rel: str, root: str = "project"):
    """``DATA_ROOTS[root]/<rel>`` as a creator-less ``tk.Path``, hashed by :func:`hash_key`."""
    return data_str(rel, root).path()

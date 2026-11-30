"""Job outputs that used to enter a HASHED job argument as an absolute path STRING (legacy; never extend).

🔴 Never put another job's output into a job argument as a string (``str(job.out_x)``, ``job.out_x.get_path()``, a
literal ``/…/work/…`` path). Pass the ``tk.Path`` itself: Sisyphus then records the dependency and hashes the path by
its creator job, not by where the setup lives. A string records no dependency, and its hash moves when the setup
root does (2026-11-30: a graph load from a worktree view re-hashed 72 jobs through 24 SpeechInference
``offline_extra_args``). ``check_no_raw_job_paths.py`` fails on any such string.

The jobs declared before 2026-11-30 with such a string must keep their hashes, so their sites wrap the real output in
``legacy_str_hashed``: a ``tk.Path`` (dependency recorded, stringified at run time by ``inference_harness.resolve_args``)
whose ``_sis_hash`` is exactly the bytes the old string hashed to, built from a FIXED root instead of the cwd. Only the
sites listed in ``LEGACY_SITES`` may use it; a new argument passes a plain ``tk.Path`` (new hash, location-independent).
"""

from __future__ import annotations

from sisyphus import tk
from sisyphus.hash import sis_hash_helper

#: the setup root the legacy strings were built under: ``gs.BASE_DIR`` (the manager's cwd, ``/home`` resolved), as
#: ``AbstractPath.get_path`` joined it. Fixed here so the hash no longer depends on where the graph is loaded.
LEGACY_BASE_DIR = "/rwthfs/rz/cluster/home/tt201262/setups/2026-01-speech-llm"

#: the only call sites allowed to use ``legacy_str_hashed`` (frozen 2026-11-30; never add one)
LEGACY_SITES = (
    "track_persona_depth.qctx_backend_spec (--question_context)",
    "track_persona_usertext.user_stream_backend_spec (--user_text_oracle)",
    "track_persona_voice (--voice_prompt_dir)",
)


class LegacyStrHashedPath(tk.Path):
    """A job output that hashes as the absolute path string the legacy code passed (``legacy_str``). LEGACY ONLY."""

    def __init__(self, path, creator, legacy_str: str):
        super().__init__(path, creator=creator)
        assert isinstance(legacy_str, str) and legacy_str.startswith("/"), legacy_str
        self.legacy_str = legacy_str

    def _sis_hash(self):
        return sis_hash_helper(self.legacy_str)  # byte for byte what the plain string hashed to


def legacy_str_hashed(p: tk.AbstractPath, legacy_str: str | None = None) -> LegacyStrHashedPath:
    """``p`` (a job's output) hashing as the string the legacy site passed: ``legacy_str`` if that was a literal, else
    ``p.get_path()`` as it was under ``LEGACY_BASE_DIR``."""
    assert p.creator is not None, f"not a job output: {p}"
    s = legacy_str if legacy_str is not None else f"{LEGACY_BASE_DIR}/{p.rel_path()}"
    return LegacyStrHashedPath(p.path, p.creator, s)

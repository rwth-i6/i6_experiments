"""Paths that used to enter a HASHED job argument as an absolute path STRING (legacy; never extend).

🔴 A path in a job argument is a ``tk.Path``, never a string. A file a job made is that job's output object
(``job.out_x``): Sisyphus then records the dependency and hashes the path by its creator job, not by where the setup
lives. Any other file (a corpus, a staged feed, a voice clip) is ``tk.Path("<absolute path>")``: an input of the job,
hashed by that absolute path. A job-dir string records no dependency, and its hash moves when the setup root does
(2026-11-30: a graph load from a worktree view re-hashed 72 jobs through 24 SpeechInference ``offline_extra_args``).
``check_no_raw_job_paths.py`` fails on any such string.

The jobs declared before 2026-11-30 with such a string must keep their hashes, so their sites wrap the path in
``legacy_str_hashed``: a ``tk.Path`` (stringified at run time: ``inference_harness.resolve_args``, ``rl_spec``'s
``to_dict(resolve=True)``, ``str()``) whose ``_sis_hash`` is exactly the bytes the old string hashed to. For a job
output (dependency recorded) that string is built from a FIXED root instead of the cwd; for a creator-less file it is
the file's absolute path. Only the sites listed in ``LEGACY_SITES`` may use it; never do this for new code: a new
argument passes a plain ``tk.Path`` (new hash).
"""

from __future__ import annotations

import os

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
    # creator-less data files that were plain path strings in job arguments (data_files.py, reverted 2026-11-30)
    "speech_backends.HARU_EVAL_VOICE (--voice, HaruModel.voice)",
    "track_podcast.JRE_FEED (PodcastWorkIndex rss_urls)",
)

#: pinned path prefix -> the settings.py env var naming where that tree lives on this cluster (:func:`real_location`)
PINNED_LOCATIONS = {
    "/hpcwork/p0023999/tt201262/talk/voice_bank": "SPEECH_LLM_VOICE_BANK",
    "/hpcwork/p0023999/tt201262": "SPEECH_LLM_PROJECT_DATA",
    "/hpcwork/tt201262": "SPEECH_LLM_USER_DATA",
}


def real_location(pinned: str) -> str:
    """Where the file a pinned path string names lies on this cluster. A string under no :data:`PINNED_LOCATIONS`
    prefix, or under one whose variable is unset (a settings.py from before the variable), is its own location."""
    for prefix in sorted(PINNED_LOCATIONS, key=len, reverse=True):
        if pinned == prefix or pinned.startswith(prefix + "/"):
            root = os.environ.get(PINNED_LOCATIONS[prefix])
            return root + pinned[len(prefix) :] if root else pinned
    return pinned


class LegacyStrHashedPath(tk.Path):
    """A path that hashes as the absolute path string the legacy code passed (``legacy_str``). LEGACY ONLY."""

    def __init__(self, path, creator, legacy_str: str):
        super().__init__(path, creator=creator)
        assert isinstance(legacy_str, str) and legacy_str.startswith("/"), legacy_str
        self.legacy_str = legacy_str

    def _sis_hash(self):
        return sis_hash_helper(self.legacy_str)  # byte for byte what the plain string hashed to


def legacy_str_hashed(p: tk.AbstractPath, legacy_str: str | None = None) -> LegacyStrHashedPath:
    """``p`` hashing as the string the legacy site passed. A job's output: ``legacy_str`` if that was a literal, else
    ``p.get_path()`` as it was under ``LEGACY_BASE_DIR``. A creator-less file (``tk.Path("/abs/file")``, the pinned
    string): its absolute path, read at ``real_location`` of it."""
    if p.creator is None:
        assert p.path.startswith("/") and legacy_str in (None, p.path), (p.path, legacy_str)
        return LegacyStrHashedPath(real_location(p.path), None, p.path)
    s = legacy_str if legacy_str is not None else f"{LEGACY_BASE_DIR}/{p.rel_path()}"
    return LegacyStrHashedPath(p.path, p.creator, s)


def as_legacy_strings(v, depth: int = 0):
    """``v`` (a job argument) with every ``LegacyStrHashedPath`` inside it replaced by its legacy string: the argument
    as the code before 2026-11-30 passed it (for the guards). Walks lists, tuples, dicts and dataclasses."""
    import copy

    if depth > 8:
        return v
    if isinstance(v, LegacyStrHashedPath):
        return v.legacy_str
    if isinstance(v, (list, tuple)):
        return type(v)(as_legacy_strings(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return {k: as_legacy_strings(x, depth + 1) for k, x in v.items()}
    if hasattr(v, "__dataclass_fields__") and not isinstance(v, type):
        c = copy.copy(v)
        for f in v.__dataclass_fields__:
            object.__setattr__(c, f, as_legacy_strings(getattr(v, f), depth + 1))
        return c
    return v


def legacy_wrappers(v, where: str = "", depth: int = 0):
    """``(where, wrapper)`` for every ``LegacyStrHashedPath`` inside ``v``; ``where`` = the preceding flag inside an
    argument tuple (``--voice``), else the dataclass field / argument name."""
    if depth > 8:
        return
    if isinstance(v, LegacyStrHashedPath):
        yield where, v
    elif isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            prev = v[i - 1] if i and isinstance(v[i - 1], str) and v[i - 1].startswith("--") else where
            yield from legacy_wrappers(x, prev, depth + 1)
    elif isinstance(v, dict):
        for x in v.values():
            yield from legacy_wrappers(x, where, depth + 1)
    elif hasattr(v, "__dataclass_fields__") and not isinstance(v, type):
        for f in v.__dataclass_fields__:
            yield from legacy_wrappers(getattr(v, f), f"{type(v).__name__}.{f}", depth + 1)

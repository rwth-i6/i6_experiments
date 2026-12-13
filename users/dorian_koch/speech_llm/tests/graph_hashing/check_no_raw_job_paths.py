"""Guard: no job in the graph reaches into another job's work dir by a raw path.

A job's file must reach its reader as that job's OUTPUT (``job.out_x``, or ``tk.Path(rel, creator=job, ...)``), never
as ``tk.Path("/…/work/…/<Job>.<hash>/output/…")`` without a creator and never as a string inside an argument tuple.
A raw path records no dependency: Sisyphus cannot order the jobs, nothing tells the reader to wait, and every tool that
asks "who reads this job?" (cleanup, ``graph_waiting.py``) misses the reader. 2026-10-16: ``prune_checkpoints.py``
deleted ``RLFinetune.FESvleKrAwPk``'s checkpoint_1400 because ``ResolveOverlayCheckpoint.0uP0BA4mbf8b`` named the
run dir by raw path (``track_rl.py`` salvage); its 17 finished evals can no longer be re-run. This must never
happen again, nor become a pattern.

Checks every graph job's inputs (creator-less path into a job dir under work/) and attributes: a STRING naming a job
dir under work/ fails, dependency or not (2026-11-30). Until then a string plus the same output in ``extra_inputs``
was allowed; that kept a hash that moves with the setup root (a worktree view re-hashed 72 jobs). Pass the job's
``tk.Path``; the jobs declared with a string keep their hash through ``legacy_path_hash.legacy_str_hashed`` (frozen).
``KNOWN`` lists deliberate exceptions; anything else fails. ``--strict`` ignores ``KNOWN``.
Also fails on any other absolute path STRING (under ``PATH_ROOTS``) in an argument the job's hash depends on: a path
is a ``tk.Path`` (a job's output object, else ``tk.Path("<absolute path>")``), never a string (2026-11-30, the rule
that replaced ``data_files.py``). The two data files declared as strings before then hash as those strings through
``legacy_path_hash.legacy_str_hashed`` (frozen sites).
``--mutant unwrap_legacy``: every legacy wrapper replaced by its old string (= the code before 2026-11-30) -> fails
(the job-output strings and the data-file strings both).
Also fails on a ``tk.Path`` used as a dict KEY in a job's attributes that is not a recorded input: Sisyphus does not
walk dict keys, so the job runs before that path exists (``AggregateFoldersJob`` until 2026-10-29, now ``add_input``).
2026-10-16: the four sites found at creation (TEXT_PROBE_QUESTIONS, VOICE_WAVS_JOB['know'], two --voice_prompt_dir
dirs) were converted the same day, 0 hashes moved.

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/graph_hashing/check_no_raw_job_paths.py
"""

import logging
import os
import re
import sys

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

from sisyphus import tk  # noqa: E402
from sisyphus.job_path import AbstractPath  # noqa: E402
from sisyphus.loader import config_manager  # noqa: E402

#: any id length: ``hash_overwrite`` ids (``CreateVenv.moshi_family_venv_v1``) are not 12 characters
JOB_DIR = re.compile(r"(?:^|/)work/(?:.+?/)?([A-Z][A-Za-z0-9_]*\.[A-Za-z0-9_-]+)(?:/|$)")
for _s, _want in (
    ("/x/work/i6_experiments/users/a/CreateVenv.moshi_family_venv_v1/output/venv", "CreateVenv.moshi_family_venv_v1"),
    ("/x/work/a/b/RLFinetune.FESvleKrAwPk/output/checkpoints", "RLFinetune.FESvleKrAwPk"),
    ("/x/work/notes.txt", None),
):
    _m = JOB_DIR.search(_s)
    assert (_m.group(1) if _m else None) == _want, (_s, _m and _m.group(1))
#: a string under these roots is a filesystem path (a str elsewhere, e.g. ``/usr/bin/…`` or a URL, is not checked)
PATH_ROOTS = ("/rwthfs/", "/home/", "/hpcwork/", "/work/", "/p/", "/net/", "/e/")  # /e/: JUPITER
#: target job (Class.hash) -> where the raw path is built. Convert these; never add to this list.
KNOWN = {
    "CreateVenv.vllm_venv_v030": "common.py _VLLM_VENV_JOB (deliberate: hash_overwrite-fixed id, documented)",
}


def strings(v, depth=0):
    if depth > 6:
        return
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for k, x in v.items():
            yield from strings(k, depth + 1)
            yield from strings(x, depth + 1)
    elif isinstance(v, (list, tuple, set, frozenset)):
        for x in v:
            yield from strings(x, depth + 1)


def key_paths(v, depth=0):
    """Every ``tk.Path`` used as a dict key anywhere inside ``v``."""
    if depth > 6:
        return
    if isinstance(v, dict):
        for k, x in v.items():
            if isinstance(k, AbstractPath):
                yield k
            yield from key_paths(x, depth + 1)
    elif isinstance(v, (list, tuple, set, frozenset)):
        for x in v:
            yield from key_paths(x, depth + 1)


def path_strings(x, seen, out):
    """Every absolute path string (``PATH_ROOTS``) inside ``x``: containers and plain objects (rl_spec components)
    are walked; ``tk.Path`` objects and jobs are not (a path object is the right form)."""
    if id(x) in seen:
        return
    seen.add(id(x))
    if isinstance(x, str):
        if x.startswith(PATH_ROOTS):
            out.append(x)
    elif isinstance(x, dict):
        for k, v in x.items():
            path_strings(k, seen, out)
            path_strings(v, seen, out)
    elif isinstance(x, (list, tuple, set, frozenset)):
        for v in x:
            path_strings(v, seen, out)
    elif (
        hasattr(x, "__dict__")
        and not isinstance(x, (type, AbstractPath))
        and not hasattr(x, "_sis_id")
        and not callable(x)
    ):
        for v in vars(x).values():
            path_strings(v, seen, out)


def hashed_path_strings(j) -> list[tuple[str, str]]:
    """``path_strings`` of the job's arguments, only those its hash depends on (that argument changed -> new id; a
    ``CreateVenv`` with ``hash_overwrite`` hashes no argument)."""
    kw = getattr(j, "_sis_kwargs", {})
    out = []
    for name, v in kw.items():
        found = []
        path_strings(v, set(), found)
        if found and type(j).hash({**kw, name: ("__probe__", v)}) != type(j).hash(kw):
            out += [(name, s) for s in found]
    return out


def unregistered_key_paths(j) -> list[str]:
    return sorted(
        {
            f"{k}: {p}"
            for k, v in vars(j).items()
            if not k.startswith("_sis")
            for p in key_paths(v)
            if p not in j._sis_inputs
        }
    )


def main():
    strict = "--strict" in sys.argv
    config_manager.load_configs(["recipe/speech_llm/full_duplex/sis_recipe/doriank/synthetic_train_data.py"])
    if "--mutant" in sys.argv and sys.argv[sys.argv.index("--mutant") + 1] == "unwrap_legacy":
        from i6_experiments.users.dorian_koch.speech_llm.hashing.legacy_path_hash import (
            as_legacy_strings as unwrap_legacy,
        )

        for j in tk.sis_graph.jobs():
            for k, v in list(vars(j).items()):
                if not k.startswith("_sis"):
                    setattr(j, k, unwrap_legacy(v))
            j._sis_kwargs = {k: unwrap_legacy(v) for k, v in getattr(j, "_sis_kwargs", {}).items()}
    found, keyed, strs = {}, {}, {}
    for j in tk.sis_graph.jobs():
        reader = f"{type(j).__name__}.{os.path.basename(j._sis_path()).split('.')[-1]}"
        bad_keys = unregistered_key_paths(j)
        if bad_keys:
            keyed[reader] = bad_keys
        for name, s in hashed_path_strings(j):
            m = JOB_DIR.search(s)
            if m:  # a job dir, also inside an argument's dataclass (the attribute scan below walks containers only)
                found.setdefault(m.group(1), set()).add(f"{reader}.{name}")
            else:
                strs.setdefault(reader, []).append(f"{name}: {s}")
        for p in j._sis_inputs:
            if p.creator is None:
                m = JOB_DIR.search(str(p))
                if m:
                    found.setdefault(m.group(1), set()).add(f"{reader} input")
        for k, v in vars(j).items():
            if k.startswith("_sis"):
                continue
            for s in strings(v):
                m = JOB_DIR.search(s)
                if m:  # a job dir named as a string: never, even with the dependency recorded (pass the tk.Path)
                    found.setdefault(m.group(1), set()).add(f"{reader}.{k}")
    for r, ks in sorted(keyed.items()):
        print(f"FAIL  {r}: {len(ks)} tk.Path dict key(s) not recorded as inputs: {ks[:2]}")
    for r, ss in sorted(strs.items()):
        print(f"FAIL  {r}: {len(ss)} hashed path string(s), pass a tk.Path: {ss[:2]}")
    # can fail: a job holding a path only as a dict key is flagged
    from i6_experiments.users.dorian_koch.jobs.io import AggregateFoldersJob

    probe = next(j for j in tk.sis_graph.jobs() if isinstance(j, AggregateFoldersJob))
    saved = set(probe._sis_inputs)
    probe._sis_inputs.clear()
    assert unregistered_key_paths(probe), "the dict-key check does not flag an unregistered key path"
    probe._sis_inputs.update(saved)
    bad = {t: r for t, r in found.items() if strict or t not in KNOWN}
    for t, r in sorted(found.items()):
        tag = "FAIL" if t in bad else "known"
        print(f"{tag:5s} {t}  read by {len(r)}: {sorted(r)[:3]}  ({KNOWN.get(t, 'NEW raw path')})")
    if keyed:
        raise SystemExit(
            f"check_no_raw_job_paths: {len(keyed)} job(s) take a tk.Path only as a dict key (add_input it)"
        )
    if strs:
        raise SystemExit(f"check_no_raw_job_paths: {len(strs)} job(s) hash a path given as a string (pass a tk.Path)")
    if bad:
        raise SystemExit(f"check_no_raw_job_paths: {len(bad)} job dir(s) reached by raw path (pass the job's output)")
    print(
        f"check_no_raw_job_paths: OK ({len(found)} deliberate exception(s), no raw-path reader, no hashed path string)"
    )


if __name__ == "__main__":
    main()

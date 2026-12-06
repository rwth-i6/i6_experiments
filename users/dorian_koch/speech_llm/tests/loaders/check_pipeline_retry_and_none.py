"""Guard: two pipeline edge cases found in the 2026-12-03 code review, driven through the real code.

1. ``finetune_adapters._render_moshi_lib_config`` with an explicit ``None`` for ``aug_clip_peak`` / ``save_steps``
   (None = unset): it used to render ``aug_clip_peak: None`` (YAML string "None", ``float("None")`` in the launcher on
   the GPU) and ``list(None)`` (TypeError at graph time). Rendered through the real ``SpeechFinetune`` +
   ``MOSHI_LIB_ADAPTER`` and parsed back with YAML the way the launcher reads the two keys; a set value and the
   absent-key default must render as before.
2. The git-clone jobs (``InteractionBenchCode``, ``MTRCodeDownload``, ``VoiceBenchClone``) on a RETRY: a failed
   earlier attempt leaves a partial clone (``<out>.gitclone`` / a non-empty output dir, or entries already moved
   into the output) and git / the move refuse it. Each job's real ``run()`` runs against a local repo with that leftover
   in place and must end with the pinned commit checked out.

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loaders/check_pipeline_retry_and_none.py
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

import yaml  # noqa: E402
from sisyphus import tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.finetune import MOSHI_LIB_ADAPTER, SpeechFinetune  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.interaction_bench import InteractionBenchCode  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.mtr_duplexbench import MTRCodeDownload  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.voicebench import VoiceBenchClone  # noqa: E402

FAILURES: list[str] = []


def check(cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        FAILURES.append(msg)


VENV = tk.Path("/dev/null/venv/python", hash_overwrite="pipeline_guard_venv")
DATA = tk.Path("/dev/null/corpus", hash_overwrite="pipeline_guard_corpus")


def rendered(hparams):
    """The moshi_lib config the real SpeechFinetune renders for ``hparams``, parsed as the launcher parses it."""
    job = SpeechFinetune(adapter=MOSHI_LIB_ADAPTER, venv_python_path=VENV, train_data=DATA, max_steps=100,
                         hparams=hparams)  # fmt: skip
    return yaml.safe_load(MOSHI_LIB_ADAPTER.render_config(job, MOSHI_LIB_ADAPTER.batch_size, 100))


def launcher_reads(cfg):
    """``moshi_finetune_launcher``'s reads of the two keys (aug_clip_peak: None or float; save_steps: int tuple)."""
    peak = cfg.get("aug_clip_peak")
    return (None if peak is None else float(peak)), tuple(int(s) for s in (cfg.get("save_steps", ()) or ()))


def check_none_hparams():
    print("[finetune_adapters] explicit None = unset")
    for hp in ({"aug_clip_peak": None}, {"save_steps": None}):  # one at a time: each must hold on its own
        try:
            got = launcher_reads(rendered(hp))
        except Exception as e:  # noqa: BLE001 -- the old code's TypeError / ValueError is the failure being guarded
            got = f"{type(e).__name__}: {e}"
        check(got == (None, ()), f"{hp} -> (None, ()) (got {got!r})")
    check(launcher_reads(rendered({})) == (None, ()), "absent keys -> (None, ())")
    check(launcher_reads(rendered({"aug_clip_peak": 0.9, "save_steps": [10, 20]})) == (0.9, (10, 20)),
          "set values pass through (0.9, (10, 20))")  # fmt: skip


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def check_clone_retry(tmp):
    print("[git clone jobs] a retry after a failed attempt")
    src = os.path.join(tmp, "src")
    os.makedirs(src)
    git("init", "-q", src)
    Path(src, "README").write_text("pinned\n")
    git("-c", "user.name=g", "-c", "user.email=g@x", "add", "README", cwd=src)
    git("-c", "user.name=g", "-c", "user.email=g@x", "commit", "-q", "-m", "pinned", cwd=src)
    sha = git("rev-parse", "HEAD", cwd=src)
    for cls, attr in ((InteractionBenchCode, "out_dir"), (MTRCodeDownload, "out_dir"), (VoiceBenchClone, "out_repo")):
        out = os.path.join(tmp, cls.__name__, "output")
        os.makedirs(out)  # sisyphus pre-creates a directory output
        if attr == "out_dir":  # leftovers of a failed attempt: a partial clone in the temp sibling + a half-move
            os.makedirs(out + ".gitclone")
            Path(out + ".gitclone", "partial").write_text("x")
            os.makedirs(os.path.join(out, "README"))  # a moved entry that the retry's own move would collide with
            Path(out, "README", "stale").write_text("x")
        else:  # VoiceBenchClone clones straight into its output dir
            Path(out, "partial").write_text("x")
        job = cls(repo_url=src, commit=sha)
        setattr(job, attr, tk.Path(out))
        try:
            job.run()
            head = git("rev-parse", "HEAD", cwd=out)
            ok = head == sha and os.path.isfile(os.path.join(out, "README")) and not os.path.exists(out + ".gitclone")
            why = f"HEAD {head[:8]}"
        except Exception as e:  # noqa: BLE001 -- the old code's CalledProcessError is the failure being guarded
            ok, why = False, f"{type(e).__name__}: {e}"
        check(ok, f"{cls.__name__}: retry over a partial clone ends at the pinned commit ({why})")


if __name__ == "__main__":
    check_none_hparams()
    with tempfile.TemporaryDirectory(prefix="check_pipeline_retry_") as tmp:
        check_clone_retry(tmp)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)}")
        sys.exit(1)
    print("all ok")

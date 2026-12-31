"""Exec a Sisyphus worker under a job venv with torchcodec's libraries on the loader path (``common.TorchcodecWorker``).

Usage: ``<manager python> torchcodec_worker.py <venv python> <FFmpeg build dir> -- <sis> worker <job> <task> ...``.
Runs on the worker's node: a packed venv's mount (where its CUDA NPP lives) is only known there.

The worker is started through ``torchcodec_worker_sis.sh``, which stands in for ``./sis``: with ``--redirect_output``
Sisyphus re-executes ``sys.argv`` as a command, and ``./sis``'s own shebang would land that second process back in the
manager ``.venv``. The shim's settings travel in the environment, so the re-executed process gets the job venv too.
"""

import os
import sys
import sysconfig

_HERE = os.path.dirname(os.path.abspath(__file__))
_RECIPE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_HERE))))
SHIM = os.path.join(_HERE, "torchcodec_worker_sis.sh")
# The worker loads settings.py and the manager's tooling (better_exchook, ...), which a job venv lacks: the manager's
# site-packages go LAST on sys.path, so every package the job venv has (datasets, torchcodec, numpy, ...) still comes
# from the job venv. argv[0] stays the shim, so a re-executed worker comes back through it (hence exec, not
# runpy.run_path: that sets argv[0] to the script while it runs).
BOOT = (
    "import os, sys; sys.path.append(os.environ['TORCHCODEC_WORKER_PURELIB']); "
    "sys.argv[0] = os.environ['TORCHCODEC_WORKER_SHIM']; sis = os.environ['TORCHCODEC_WORKER_SIS']; "
    "exec(compile(open(sis).read(), sis, 'exec'), {'__name__': '__main__', '__file__': sis})"
)


def main() -> None:
    venv_python, ffmpeg_dir, sep, sis, *worker = sys.argv[1:]
    if sep != "--" or not worker:
        raise RuntimeError(f"usage: {sys.argv[0]} <venv python> <ffmpeg dir> -- <sis> <worker args>")
    # TID251: runs in another venv: recipe/ and sisyphus for tk
    sys.path[:0] = [_RECIPE, os.path.join(_RECIPE, "sisyphus")]  # noqa: TID251
    from sisyphus import tk

    from i6_experiments.users.dorian_koch.speech_llm.common import add_torchcodec_to_env

    env = dict(os.environ)
    add_torchcodec_to_env(env, ffmpeg_path=tk.Path(ffmpeg_dir), npp_venv_python=venv_python, venv_python=venv_python,
                          who="torchcodec_worker")  # fmt: skip
    env.update(
        TORCHCODEC_WORKER_PYTHON=venv_python,
        TORCHCODEC_WORKER_BOOT=BOOT,
        TORCHCODEC_WORKER_PURELIB=sysconfig.get_paths()["purelib"],
        TORCHCODEC_WORKER_SIS=os.path.abspath(sis),
        TORCHCODEC_WORKER_SHIM=SHIM,
    )
    print(f"[torchcodec_worker] {venv_python} LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}", flush=True)
    os.execve(SHIM, [SHIM, *worker], env)


if __name__ == "__main__":
    main()

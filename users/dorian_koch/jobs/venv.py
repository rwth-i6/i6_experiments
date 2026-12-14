from sisyphus import Job, Task, gs
import os
import platform
import shutil
import subprocess
import tempfile

from i6_experiments.users.dorian_koch.jobs import sqsh_venv

#: JUPITER (JSC) is aarch64, RZ x86_64. Read at graph time: only for ``hash_overwrite``-pinned venvs, whose hash
#: ignores the package list, so the same job (same dir) gets each cluster's variant.
AARCH64 = platform.machine() == "aarch64"
#: Directory of wheels built from source for aarch64 (no wheel on PyPI, or a CPU-only one), named by settings.py
#: (``CLUSTER_PATHS``); ``run`` puts the value in, so no cluster path enters a job's arguments.
WHEELHOUSE_ENV = "SPEECH_LLM_WHEELHOUSE"


def arch_packages(
    packages: list[list[str]], aarch64_constraints: str, replace: dict[str, str] | None = None, exact: bool = False
) -> list[list[str]]:
    """A venv's pip groups for this machine. Only for a venv with ``hash_overwrite``: the variant must not change the
    job's hash.

    :param packages: the x86_64 (RZ) pip groups, returned unchanged on x86_64.
    :param aarch64_constraints: RZ's built venv's freeze with the versions aarch64 has (e.g. the source builds'
        ``+cu130``). On aarch64 it replaces every group's ``-c <file>``; each group also gets ``--find-links`` to the
        wheelhouse, and a group with ``--index-url`` gets PyPI as an extra index (the constraints pin versions a LATER
        group installed from PyPI, e.g. fdb_asr's setuptools 81.0.0; every package is pinned, so no version moves).
    :param replace: single arguments to swap on aarch64 (a spec with no aarch64 build).
    :param exact: the RZ build is reachable only group by group (a later group overrides an earlier one's pins:
        chatterbox-tts pins torch 2.6.0, the next group installs 2.11.0+cu128), which no single constraints set
        resolves: one group installs ``aarch64_constraints`` itself, ``--no-deps``, plus the groups' VCS specs and
        index URLs, i.e. exactly RZ's package set.
    :return: the pip groups to install.
    """
    if not AARCH64:
        return packages
    if exact:
        vcs = [a for g in packages for a in g if a.startswith("git+")]
        urls = [a for g in packages for i, a in enumerate(g) if i and g[i - 1] in ("--index-url", "--extra-index-url")]
        indexes = [x for u in urls for x in ("--extra-index-url", u)]
        return [[*vcs, "-r", aarch64_constraints, "--no-deps", *indexes, "--find-links", "$" + WHEELHOUSE_ENV]]
    replace = replace or {}
    out: list[list[str]] = []
    for group in packages:
        args: list[str] = []
        i = 0
        while i < len(group):
            if group[i] == "-c":
                i += 2
                continue
            args.append(replace.get(group[i], group[i]))
            i += 1
        pypi = ["--extra-index-url", "https://pypi.org/simple"] if "--index-url" in args else []
        out.append([*args, *pypi, "-c", aarch64_constraints, "--find-links", "$" + WHEELHOUSE_ENV])
    return out


def _expand_wheelhouse(args: list[str]) -> list[str]:
    if "$" + WHEELHOUSE_ENV not in args:
        return args
    if not os.environ.get(WHEELHOUSE_ENV):
        raise RuntimeError(f"{WHEELHOUSE_ENV} is not set: settings.py's CLUSTER_PATHS must name the aarch64 wheelhouse")
    return [os.environ[WHEELHOUSE_ENV] if a == "$" + WHEELHOUSE_ENV else a for a in args]


class CreateVenv(Job):
    """A pip venv, shipped as a squashfs image (one file instead of ~60k -- see ``sqsh_venv``).

    ``run`` (login node: pip needs internet) builds the tree at ``output/venv``, through a symlink
    into ``gs.VENV_STAGING_DIR`` when the settings define one, so the transient files never land on
    the job's own volume. ``pack`` (a CPU job) replaces it with image + launcher skeleton at the same
    path and deletes the tree. ``out_python_path`` is ``output/venv/bin/python`` in both layouts, so
    consumers cannot tell them apart; for interactive use see ``output/venv/README``.

    Tasks are not hashed: finished venvs are untouched by this, and were converted in place with
    ``python sqsh_venv.py pack`` (2026-09-14).

    ``base_python``: the interpreter the venv is created from (default: the one running the job, the setup's
    Python 3.12), e.g. ``/usr/bin/python3.11`` for a package that cannot run on 3.12. ``post_install``: argument
    lists run with the venv's python after the installs and before packing (the image is read-only afterwards), e.g.
    to download a package's data. Both enter the hash only when set (existing venvs keep theirs).
    """

    def __init__(self, *, packages: list[list[str]] | None = None, hash_overwrite: str | None = None,
                 base_python: str | None = None, post_install: list[list[str]] | None = None):  # fmt: skip
        self.out_env_path = self.output_path("venv", directory=True)
        self.out_python_path = self.output_var("venv_python_path")
        self.packages = packages if packages is not None else []
        self.hash_overwrite = hash_overwrite
        self.base_python = base_python
        self.post_install = post_install or []

    @classmethod
    def hash(cls, parsed_args):
        if parsed_args.get("hash_overwrite") is not None:
            return parsed_args["hash_overwrite"]
        d = dict(**parsed_args)
        for k in ("base_python", "post_install"):
            if not d.get(k):
                d.pop(k, None)
        # d["__version"] = 5
        return super().hash(d)

    def _sis_setup_directory(self, force=False):
        # A hard kill mid-install (SIGKILL, OOM, a manager restart) skips run()'s finally and leaves output/venv a
        # symlink into a node-local /tmp tree that is gone; Sisyphus's makedirs(output/venv) then raises and takes the
        # manager down. Setup runs only before a (re)submission, never while the build runs.
        env = self.out_env_path.get_path()
        if os.path.islink(env) and not os.path.exists(env):
            os.unlink(env)
        return super()._sis_setup_directory(force=force)

    def tasks(self):
        yield Task("run", mini_task=True)  # pip needs the login node's internet
        yield Task("pack", rqmt={"cpu": 8, "mem": 8, "time": 2})

    def run(self):
        env = self.out_env_path.get_path()
        # gs.VENV_STAGING_LOCAL (a NODE-LOCAL dir on the login node, e.g. "/tmp"): build the tree there and pack it in
        # this same task, then delete it no matter what. The shared VENV_STAGING_DIR on Lustre leaked: a failed install
        # or a cancelled pack left its ~80-150k-file tree behind, and two such trees pushed /hpcwork/tt201262 over its
        # inode quota on 2026-10-01 (1060K of 1024K). A node-local tree costs no quota and cannot outlive the task.
        local_root = getattr(gs, "VENV_STAGING_LOCAL", None)
        base = None
        if local_root:
            base = tempfile.mkdtemp(prefix=f"venv-{os.path.basename(self.job_id())}-", dir=local_root)
            staging = os.path.join(base, "venv")
        else:
            staging_root = getattr(gs, "VENV_STAGING_DIR", None)
            staging = os.path.join(staging_root, os.path.basename(self.job_id())) if staging_root else None
        try:
            venv_python = sqsh_venv.create_venv(env, staging, base_python=self.base_python)
            for pkgs in self.packages:
                subprocess.check_call([venv_python, "-m", "pip", "install", *_expand_wheelhouse(pkgs)])
            for cmd in self.post_install:
                subprocess.check_call([venv_python, *cmd])
            if base is not None:
                self.pack()  # the tree exists on THIS node only: image it before the task ends
            self.out_python_path.set(venv_python)
        finally:
            if base is not None:
                shutil.rmtree(base, ignore_errors=True)
                # A failed build leaves output/venv as a symlink into the deleted tree. Sisyphus's job setup then dies
                # in os.makedirs(output/venv) (FileExistsError) and takes the MANAGER down with it (2026-10-01).
                if os.path.islink(env) and not os.path.exists(env):
                    os.unlink(env)

    def pack(self):
        env = self.out_env_path.get_path()
        packed = env + ".packed"
        if not os.path.lexists(env) and sqsh_venv.is_packed(packed):
            os.rename(packed, env)  # crashed mid-swap below: env is removed only after verify passed
        if sqsh_venv.is_packed(env):
            shutil.rmtree(env + ".tree", ignore_errors=True)  # left if the crash came after the swap
            return
        tree = os.path.realpath(env)
        if os.path.lexists(packed):
            # an earlier attempt failed after packing (e.g. in verify); sqsh_venv.pack refuses a packed root
            shutil.rmtree(packed)
        sqsh_venv.pack(tree, packed)
        # verify under a throwaway mount base, unmounted after: its squashfuse daemon would otherwise stay mounted on
        # the login node under a key no consumer computes again, pinning the image after a rebuild deletes it
        mount_base = tempfile.mkdtemp(prefix="sqsh-verify-")
        saved = os.environ.get("SQSH_VENV_MOUNT_BASE")
        os.environ["SQSH_VENV_MOUNT_BASE"] = mount_base
        try:
            sqsh_venv.verify(tree, packed)
        finally:
            if saved is None:
                os.environ.pop("SQSH_VENV_MOUNT_BASE", None)
            else:
                os.environ["SQSH_VENV_MOUNT_BASE"] = saved
            for name in os.listdir(mount_base):
                mnt = os.path.join(mount_base, name)
                if os.path.isdir(mnt) and not name.endswith(".lock"):
                    subprocess.run(["fusermount3", "-u", "-z", mnt], check=False)
            shutil.rmtree(mount_base, ignore_errors=True)
        if os.path.islink(env):
            os.remove(env)
        else:
            tree = env + ".tree"
            os.rename(env, tree)
        os.rename(packed, env)
        shutil.rmtree(tree)

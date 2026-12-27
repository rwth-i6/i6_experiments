import os
import subprocess
import tempfile
from pathlib import Path as SysPath
from typing import Iterator, Optional

from sisyphus import Job, Task, tk

from i6_experiments.users.zeyer.experiments.exp2025_07_07_in_grads.jobs.apptainer import ApptainerExeWrapperJob

_MFA_DEFINITION = SysPath(__file__).parent / "mfa.def"


class BuildApptainerImageJob(Job):
    """
    Builds an Apptainer image on the node of the manager, which needs Apptainer and the network.
    """

    def __init__(self, definition: str):
        """
        :param definition: the text of the definition file
        """
        self.definition = definition
        self.out_image = self.output_path("image.sif")

    def tasks(self) -> Iterator[Task]:
        """
        :return: the build task
        """
        yield Task("run", mini_task=True)

    def run(self) -> None:
        """
        Builds the image, with the downloaded layers and the unpacked image in a temporary folder.
        """
        definition = SysPath("image.def")
        definition.write_text(self.definition, encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="apptainer_") as folder:
            env = {**os.environ, "APPTAINER_CACHEDIR": folder, "APPTAINER_TMPDIR": folder}
            command = ["apptainer", "build", "--force", self.out_image.get_path(), str(definition)]
            subprocess.check_call(command, env=env)


def get_mfa_python_exe(image: Optional[tk.Path] = None) -> tk.Path:
    """
    :param image: Apptainer image in which MFA is installed. If None, the image is built from ``mfa.def``.
    :return: path to an executable that runs Python in the image. The container has access to the folder for temporary
        files (``TMPDIR``, or ``/tmp`` if it is not set).
    """
    if image is None:
        image = BuildApptainerImageJob(_MFA_DEFINITION.read_text(encoding="utf-8")).out_image

    return ApptainerExeWrapperJob(image, "python", bind=["${TMPDIR:-/tmp}"]).out_exe

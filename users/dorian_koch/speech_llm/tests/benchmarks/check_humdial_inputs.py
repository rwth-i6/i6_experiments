"""Guard: ``humdial_benchmark_py`` records the backend's job outputs as dependencies of ``HumDialInference``.

A backend names some job outputs only inside its driver args (``offline_extra_args``) and lists them in
``BackendSpec.extra_inputs`` so the reader waits for them (``fdb.py``, ``knowledge_benchmark.py``). Until 2026-11-30
HumDial forwarded the args but not ``extra_inputs``: a PersonaPlex custom-voice or addon-venv backend's inference
could start before that output existed. Also checks that ``extra_inputs`` never enters the hash (forwarding it moved
no job).

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/benchmarks/check_humdial_inputs.py
"""

import dataclasses
import logging
import os
import sys

sys.path.insert(0, "recipe")
sys.path.insert(0, "recipe/sisyphus")
os.environ.setdefault("CUDA_HOME", "/usr")
logging.disable(logging.WARNING)

from sisyphus import Job, tk  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.humdial import HumDialInference, humdial_benchmark_py  # noqa: E402
from i6_experiments.users.dorian_koch.speech_llm.speech_backends import BackendSpec  # noqa: E402


class _Voices(Job):
    def __init__(self):
        self.out = self.output_path("voices", directory=True)

    def tasks(self):
        return []


def main() -> int:
    voices = _Voices().out
    spec = BackendSpec(name="t", server=None, offline_module="speech_llm.full_duplex.moshi_family.x",
                       offline_extra_args=("--voice", "A.pt"),
                       extra_inputs=(voices,))  # fmt: skip
    out = humdial_benchmark_py("guard_humdial_inputs", backend=spec, venv_python=tk.Path("/usr/bin/python3"))
    inf = out["en"].replies.creator
    assert isinstance(inf, HumDialInference), inf
    assert voices in inf._sis_inputs, "the backend's extra_inputs are not a dependency of HumDialInference"
    bare = humdial_benchmark_py("guard_humdial_inputs", backend=dataclasses.replace(spec, extra_inputs=()),
                                venv_python=tk.Path("/usr/bin/python3"))["en"].replies.creator  # fmt: skip
    assert bare._sis_id() == inf._sis_id(), "extra_inputs entered the HumDialInference hash"
    print("check_humdial_inputs: extra_inputs recorded, not hashed: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

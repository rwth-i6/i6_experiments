"""Guard: our FDB fork's ``get_transcript/asr.py`` leaves no temp WAV after a transcription or a NeMo error, and
transcribes the crop (NeMo stubbed, temp root an empty dir). Mutant ``no_cleanup``; ``--asr PATH``: another copy.
Run: ``CUDA_HOME=/usr .venv/bin/python <this file> [--mutant M]`` from the setup root."""

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from _guardlib import source_mutant  # noqa: E402

ASR = f"{os.getcwd()}/recipe/moshified_fdb_v1_v15/get_transcript/asr.py"
MUTANTS = {
    "no_cleanup": (
        'with tempfile.TemporaryDirectory(prefix="fdb_asr.") as tmp_dir:',
        'for tmp_dir in [tempfile.mkdtemp(prefix="fdb_asr.")]:',
    ),
}
SR = 16000


class FakeModel:
    """``ASRModel``'s calls in asr.py; records each file it was given (and its length), raises if told to."""

    def __init__(self):
        self.seen, self.fail = [], False

    def cuda(self):
        return self

    def transcribe(self, paths, timestamps):
        assert timestamps, "asr.py asks for word timestamps"
        self.seen.append((paths[0], sf.info(paths[0]).frames))
        if self.fail:
            raise RuntimeError("NeMo failed")
        word = {"word": "hi", "start": 0.1, "end": 0.3}
        return [types.SimpleNamespace(timestamp={"word": [word]})]


def load_asr(path: str, model: FakeModel):
    """asr.py as a module, ``nemo.collections.asr`` stubbed to hand out ``model``."""
    nemo_asr = types.ModuleType("nemo.collections.asr")
    nemo_asr.models = types.SimpleNamespace(ASRModel=types.SimpleNamespace(from_pretrained=lambda **kw: model))
    for name in ("nemo", "nemo.collections"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["nemo.collections.asr"] = nemo_asr
    sys.modules["nemo.collections"].asr = nemo_asr
    spec = importlib.util.spec_from_file_location("fdb_fork_asr_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    ap.add_argument("--asr", default=ASR)
    args = ap.parse_args()
    model = FakeModel()
    mod = load_asr(args.asr, model)
    fails = []
    with tempfile.TemporaryDirectory(prefix="check_fdb_asr_tempfile.") as d:
        root, tmp_root = Path(d, "data"), Path(d, "tmp")
        (root / "item0").mkdir(parents=True)
        tmp_root.mkdir()
        sf.write(root / "item0" / "output.wav", np.random.default_rng(0).uniform(-0.1, 0.1, 2 * SR), SR)
        (root / "item0" / "interrupt.json").write_text(json.dumps([{"timestamp": [0.2, 0.5]}]))
        mutation = source_mutant(mod, "get_time_aligned_transcription", *MUTANTS[args.mutant]) if args.mutant else None
        saved = tempfile.tempdir
        tempfile.tempdir = str(tmp_root)
        try:
            with mutation or contextlib.nullcontext():
                mod.get_time_aligned_transcription(str(root), "user_interruption")
                out = json.loads((root / "item0" / "output.json").read_text())
                if out["chunks"] != [{"text": "hi", "timestamp": [0.6, 0.8]}] or model.seen[0][1] != int(1.5 * SR):
                    fails.append(f"[1] the cropped reply is transcribed, offset added: {out}, {model.seen}")
                if any(tmp_root.iterdir()):
                    fails.append(f"[1] a transcription leaves {sorted(os.listdir(tmp_root))} in the temp root")

                model.fail = True
                try:
                    mod.get_time_aligned_transcription(str(root), "user_interruption")
                    fails.append("[2] a failing model's error is swallowed")
                except RuntimeError:
                    pass
                if any(tmp_root.iterdir()):
                    fails.append(f"[2] a failing model leaves {sorted(os.listdir(tmp_root))} in the temp root")
                if not str(model.seen[-1][0]).startswith(str(tmp_root)):
                    fails.append(f"[2] the temp WAV is under the temp root: {model.seen[-1][0]}")
        finally:
            tempfile.tempdir = saved
    if fails:
        sys.exit("FAILED:\n  " + "\n  ".join(fails))
    print("check_fdb_asr_tempfile: OK")


if __name__ == "__main__":
    main()

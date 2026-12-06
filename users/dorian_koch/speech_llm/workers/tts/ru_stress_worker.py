"""Russian stress worker of ``ChatterboxInferenceV2``: stress marks (combining acute, U+0301) on Russian text, as
Chatterbox Multilingual's own tokenizer adds them when ``russian_text_stresser`` is importable
(``chatterbox.models.tokenizers.tokenizer.add_russian_stress``; its vocabulary has the mark). That package
(github.com/Vuizur/add-stress-to-epub) needs Python < 3.12 and spaCy 3.6, so it cannot live in the TTS venv; without it
upstream silently synthesizes unstressed Russian (the 2026-11-17 pilot: 525 "not available" warnings, Russian rated
worst by listeners).

Protocol as ``speech_annotate_worker``: 8-byte little-endian length + pickle on stdin / stdout, first message
``{"ready": True}``, request ``{"method", ...}`` -> ``{"result"}`` or ``{"error"}``. Method: ``stress_many(texts)`` ->
``list[str]`` (words the dictionary cannot decide stay unmarked). The dictionary must already be in the package
directory (it downloads on first use; jobs run offline).
"""

import os
import sys

try:  # imported as part of the package (tests)
    from ..worker_io import read_msg as read, write_msg as write
except ImportError:  # run as a script under the job venv: the shared helpers sit one level up, in workers/
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from worker_io import read_msg as read, write_msg as write


def serve() -> None:
    out = os.fdopen(os.dup(1), "wb")  # the protocol channel; anything else printed goes to stderr
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    from russian_text_stresser.text_stresser import RussianTextStresser

    ts = RussianTextStresser()
    write(out, {"ready": True})
    inp = sys.stdin.buffer
    while (req := read(inp)) is not None:
        try:
            if req["method"] != "stress_many":
                raise ValueError(f"unknown method {req['method']!r}")
            write(out, {"result": [ts.stress_text(t) for t in req["texts"]], "id": req.get("id")})
        except Exception as e:  # reported to the caller, which raises
            write(out, {"error": f"{type(e).__name__}: {e}", "id": req.get("id")})


if __name__ == "__main__":
    serve()

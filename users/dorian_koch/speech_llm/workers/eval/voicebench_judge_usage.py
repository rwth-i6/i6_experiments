"""Run upstream VoiceBench's ``api_judge.py`` unchanged, appending each judge call's token usage to a JSONL.

    python voicebench_judge_usage.py <usage.jsonl> <repo>/api_judge.py --src_file <responses.jsonl>

The judge's prompts, sampling and parsing stay theirs: only ``src.api.generate_text_chat`` (their retry wrapper
around the OpenAI client) is wrapped to record the response's ``usage`` before it is returned.
"""

import json
import multiprocessing
import os
import runpy
import sys
from collections.abc import Callable
from typing import Any


def _counted(inner: Callable[..., Any], usage_out: str) -> Callable[..., Any]:
    """``inner`` (upstream's ``generate_text_chat(client, **create_kwargs)`` -> an OpenAI ``ChatCompletion`` or None),
    appending ``usage`` per call to ``usage_out``."""

    def generate_text_chat(client: Any, *args: Any, **kwargs: Any) -> Any:
        response = inner(client, *args, **kwargs)
        usage = getattr(response, "usage", None)
        rec = {
            "ok": response is not None,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        }
        # one short O_APPEND write per call: the judge's 4 pool workers append concurrently
        with open(usage_out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return response

    return generate_text_chat


def main() -> None:
    usage_out, judge = sys.argv[1], os.path.abspath(sys.argv[2])
    sys.argv = [judge, *sys.argv[3:]]
    sys.path.insert(0, os.path.dirname(judge))  # noqa: TID251  an upstream checkout, not a package
    # the wrapper reaches the pool's workers only by fork (Python 3.12's Linux default, pinned here)
    multiprocessing.set_start_method("fork", force=True)
    import src.api

    # rebinding upstream's module attribute is deliberate: api_judge.py must stay byte-verbatim, and this is its
    # only call into the client (`from src.api import generate_text_chat` runs after this, in run_path)
    src.api.generate_text_chat = _counted(src.api.generate_text_chat, usage_out)
    runpy.run_path(judge, run_name="__main__")  # noqa: TID251  an upstream checkout, not a package


if __name__ == "__main__":
    main()

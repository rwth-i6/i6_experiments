"""The speech-LLM recipe code under ``users/dorian_koch``: Sisyphus Jobs and what they run.

The modules directly here are the Job modules (a job id starts with its class's module path, so they stay here; new
Jobs go into a topic subpackage), plus ``speech_backends``, ``moshi_client`` and ``unmute_backend``: the functions and
classes they define are ``BackendSpec`` fields, hashed by module and name. Everything else:

  workers/       -- scripts a job runs under its own venv (no sisyphus); ``worker_io``, ``clip_codec``,
                    ``asr_worker_client`` are the helpers they share (imported by package name: the job puts
                    ``lib/import_root`` on the script's PYTHONPATH)
  workers/tts/   -- speech synthesis and voice workers: Chatterbox, Qwen3-TTS, Parler, annotate / stress / design
  workers/eval/  -- evaluation workers: Whisper / Parakeet transcription, VoiceBench, Moshi annotation, FDB rescoring
  lib/           -- shared job-side code: the inference harness, clip and file-tree stores, the finetune adapters,
                    experiment cards, the PersonaPlex engine
  hashing/       -- hash stability: label-free hashing, legacy path strings, legacy pins
  legacy_fork/   -- the moshi-finetune fork's launcher and arrow loader (``MOSHI_ADAPTER``)
  tools/         -- command-line tools (``read_results``, ``awaited``, ``repack_clips``, ...)
  sft/           -- the SFT dialogue generator's parts
  tests/         -- the guards (``tests/run_guards.py``)
"""

import importlib
import importlib.abc
import importlib.util
import os
import sys

# Bound now, while the cwd is still the setup root: Sisyphus' recipe finder resolves ``recipe/`` against the cwd, which
# a task loses on its chdir into the work dir, so a lazy ``import speech_llm.<x>`` in ``run()`` needs the package bound.
# Not bound when missing (a setup without the speech_llm repo: only the code that uses it fails), nor when the
# ``speech_llm`` found is this package itself (a driver run by path from ``users/dorian_koch/``, whose dir is
# ``sys.path[0]``: guard tests/job_env/check_import_root.py [3]).
_spec = importlib.util.find_spec("speech_llm")
if _spec is not None and os.path.realpath(_spec.origin or "") != os.path.realpath(__file__):
    import speech_llm as _speech_llm  # noqa: F401

# Alias (2026-12-06, readability step 7): the modules below moved into subpackages. Pickled jobs name them (e.g. a
# ``LegacyStrHashedPath`` in ``hashing.legacy_path_hash``, a ``FinetuneAdapter``'s functions), and jobs started before
# the move import them lazily or run ``-m <old name>``: the old names resolve to the same module objects. Remove once
# every job started before the move has finished and no queued job's ``job.save`` names an old module.
_MOVED = {
    **dict.fromkeys(("worker_io", "clip_codec", "asr_worker_client"), "workers"),
    **dict.fromkeys(("chatterbox_benchmark_inference", "chatterbox_fast", "chatterbox_fast_mtl", "chatterbox_inference",
                     "chatterbox_v2_core", "chatterbox_v2_inference", "qwen3_tts_fast", "qwen3_tts_worker",
                     "parlertts_inference", "ru_stress_worker", "sft_parler_voices", "sft_voice_design",
                     "speech_annotate_worker", "speech_text_norm", "knowledge_voice_convert"), "workers.tts"),
    **dict.fromkeys(("parakeet_benchmark_inference", "whisper_benchmark_inference", "voicebench_data",
                     "voicebench_responses", "voicebench_score_runner", "moshi_annotate_inference",
                     "mimi_aug_probe_worker", "moshi_seeded_server", "fdb_turn_taking_v2"), "workers.eval"),
    **dict.fromkeys(("label_free_hash", "label_hash_legacy", "legacy_path_hash", "legacy_pins",
                     "knowledge_whisper_tags"), "hashing"),
    **dict.fromkeys(("awaited", "read_results", "read_benchmarks", "unused_artifacts", "repack_clips",
                     "gen_mrqa_upstream"), "tools"),
    **dict.fromkeys(("inference_harness", "personaplex_engine", "audex_audioqa", "finetune_adapters", "experiment_card",
                     "clip_store", "file_tree_store", "output_checksums", "mrqa_upstream", "sft_names"), "lib"),
    **dict.fromkeys(("moshi_arrow_config", "moshi_arrow_dataset", "moshi_finetune_launcher"), "legacy_fork"),
}  # fmt: skip


# As full_duplex/legacy_names.py; not imported: off sys.path in a sisyphus worker, and its __init__ pulls in torch.
class _MovedFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """``speech_llm.<old>`` -> the moved module itself (one module object, its own ``__name__`` / ``__spec__``)."""

    def find_spec(self, fullname, path=None, target=None):
        pkg, _, name = fullname.rpartition(".")
        if pkg != __name__ or name not in _MOVED:
            return None
        return importlib.util.spec_from_loader(fullname, self)

    @staticmethod
    def _new(fullname):
        name = fullname.rpartition(".")[2]
        return f"{__name__}.{_MOVED[name]}.{name}"

    def create_module(self, spec):
        module = importlib.import_module(self._new(spec.name))
        spec.loader_state = (module.__spec__, module.__name__)  # the import system rebinds __spec__: put it back
        return module

    def exec_module(self, module):
        module.__spec__, module.__name__ = module.__spec__.loader_state

    def get_code(self, fullname):  # ``python -m <old name>``: run the new module as __main__
        return compile(f"import runpy\nrunpy.run_module({self._new(fullname)!r}, run_name='__main__', alter_sys=True)",
                       f"<alias {fullname}>", "exec")  # fmt: skip


if not any(isinstance(f, _MovedFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _MovedFinder())

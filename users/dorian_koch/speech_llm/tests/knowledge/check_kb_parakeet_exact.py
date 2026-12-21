"""Guard (GPU, real Parakeet): the knowledge benchmark's ASR worker transcribes exactly as the old ``model.transcribe``.

``parakeet_benchmark_inference.py`` (2026-12-20) decodes with NeMo's ``NO_WHILE_LOOPS`` CUDA graphs and a direct
preprocessor -> encoder -> ``rnnt_decoder_predictions_tensor`` forward (``_transcribe_all``, ``use_direct``) instead of
``model.transcribe``. Both are exact; the batch composition is not: longest-first or batch 32 changed 1-3 of 1000
transcripts of base Moshi's n1000 tag, so the worker keeps the old batching (16, clip order; ``DEFAULT_BATCH``). The CPU
guard ``check_kb_asr_judge_speed.py`` drives the worker with a fake model; this one runs the real checkpoint on base
Moshi's knowledge-benchmark replies (n1000, Parakeet v3 tag ``moshi_family``, finished 2026-10-28):

  [1] the real caller (``load_model`` + ``_transcribe_all``) pins ``NO_WHILE_LOOPS``
  [2] on 24 clips (incl. 678 / 684 / 830, the ones the batching changes) its transcripts equal ``model.transcribe``
      with the loop decoder on the same batches, clip for clip
  [3] ``NO_WHILE_LOOPS`` survives the allocator handing its cache back (``empty_cache`` between batches, then a
      larger batch: the graphs live in PyTorch's own pool; only ``FULL_GRAPH`` crashes there,
      ``check_parakeet_worker_cache.py``)
  [4] the production path (``main()``, its own batching) over all 1000 replies equals the stored transcripts (made
      2026-10-28 by ``model.transcribe`` with NeMo's default ``FULL_GRAPH``, batch 16 in clip order): exactly on a
      94 GB H100 (their card type: c23g, login23-g-1); on any other card at most 1 clip may differ (on an 80 GB H100
      the old path itself differs from them on 1 of 1000). The loop decoder is no reference here: on a 94 GB H100 it
      differs from them on clip 197. Rows must match too: the same 1000 clip indices, no reply transcribed to empty
      that has a stored transcript.
  --mutant ignore_lengths: the direct path feeds every clip at the padded batch length -> [2] fails.
  --mutant batch32_longest_first: the 2026-12-20 batching (32, longest-first) -> [4] fails: 678 / 684 / 830.
  --mutant drop_rows: ``main`` transcribes only the first 900 clips -> [4] fails on the row set.

Run from the setup root on a GPU, in the NeMo venv (~3 min):
    CUDA_HOME=/usr <fdb_asr_venv python> \\
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/knowledge/check_kb_parakeet_exact.py [--mutant NAME]
"""

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import tempfile

SETUP = os.getcwd()
TESTS = os.path.join(SETUP, "recipe/i6_experiments/users/dorian_koch/speech_llm/tests")
WORKER = os.path.join(
    SETUP, "recipe/i6_experiments/users/dorian_koch/speech_llm/workers/eval/parakeet_benchmark_inference.py"
)
KB = "work/i6_experiments/users/dorian_koch/speech_llm/knowledge_benchmark"
#: base Moshi's knowledge-benchmark replies (an arrow clip store), its questions, and its stored transcripts
STORE = os.path.join(SETUP, KB, "MergeMoshiOutputsViaSymlinks.OuF2fDWonBe3/output/moshi_output")
REF = os.path.join(SETUP, KB, "SubsampleDataset.r3kuAFIGB7uh/output/out_hf")
STORED = os.path.join(SETUP, KB, "WhisperTranscription.O1AhfAjreO4w/output/transcriptions.jsonl")
MODEL = "nvidia/parakeet-tdt-0.6b-v3"
CLIPS = [*range(21), 678, 684, 830]
OLD_BATCH = 16
MUTANTS = ("ignore_lengths", "batch32_longest_first", "drop_rows")
FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def _texts(path: str) -> dict[int, str]:
    with open(path) as f:
        return {r["index"]: r["transcription"] for r in map(json.loads, f)}


def _transcribe_old(pbi, model, clips, todo: list[int]) -> dict[int, str]:
    """``model.transcribe`` with the loop decoder, batch ``OLD_BATCH`` over ``todo`` in the given order."""
    import torch

    pbi.configure_decoding(model, fast=False)
    out: dict[int, str] = {}
    for k in range(0, len(todo), OLD_BATCH):
        chunk = todo[k : k + OLD_BATCH]
        with torch.inference_mode():
            out.update(zip(chunk, pbi._transcribe_sub(model, pbi._load_chunk(clips, chunk), "cuda", use_direct=False)))
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mutant", choices=MUTANTS, default=None)
    args = p.parse_args()
    import torch

    sys.path.insert(0, TESTS)
    from _guardlib import patched, source_mutant

    spec = importlib.util.spec_from_file_location("pbi", WORKER)
    pbi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pbi)

    clips = pbi.open_clips(STORE)
    sizes = {i: pbi.probe_clip_size_16k(clips, i) for i in CLIPS}
    todo = sorted(CLIPS, key=lambda i: sizes[i], reverse=True)  # mixed lengths per batch of 8
    bs = 8
    model = pbi.load_model(MODEL, "cuda")
    dc = pbi._decoding_computer(model)
    check(dc.cuda_graphs_mode == dc.CudaGraphsMode.NO_WHILE_LOOPS, f"[1] load_model pins {dc.cuda_graphs_mode}")

    with contextlib.ExitStack() as st, tempfile.TemporaryDirectory(prefix="kb_parakeet_exact_") as td:
        os.chdir(td)  # write_progress writes progress.json into the cwd
        st.callback(os.chdir, SETUP)
        if args.mutant == "ignore_lengths":
            st.enter_context(
                source_mutant(
                    pbi, "_transcribe_sub", "length=lengths)", "length=torch.full_like(lengths, signal.shape[1]))"
                )
            )
        if args.mutant == "drop_rows":
            old = "valid = [(i, ex) for i, ex in enumerate(ref_ds) if i in keys and mine(i)]"
            st.enter_context(source_mutant(pbi, "main", old, old.replace("mine(i)]", "mine(i)][:900]")))
        if args.mutant == "batch32_longest_first":
            st.enter_context(patched(pbi, "DEFAULT_BATCH", 32))
            st.enter_context(
                source_mutant(
                    pbi,
                    "main",
                    "todo = [i for i, _ in valid if sizes[i] >= TARGET_SR // 100]",
                    "todo = sorted((i for i, _ in valid if sizes[i] >= TARGET_SR // 100), key=lambda i: -sizes[i])",
                )
            )
        fast = pbi._transcribe_all(model, clips, todo, "cuda", bs, fast=True, base=0, total=len(todo))
        torch.cuda.synchronize()
        torch.cuda.empty_cache()  # hands the cached blocks back: FULL_GRAPH reads freed memory after this
        big = pbi._transcribe_all(model, clips, todo, "cuda", 2 * bs, fast=True, base=0, total=len(todo))
        torch.cuda.synchronize()
        again = pbi._transcribe_all(model, clips, todo, "cuda", bs, fast=True, base=0, total=len(todo))
        torch.cuda.synchronize()
        check(
            len(big) == len(todo) and again == fast, "[3] NO_WHILE_LOOPS: batch 8 / empty_cache / 16 / 8, same result"
        )

        # [4] the production entry point, its own batching, all 1000 replies
        out_json = os.path.join(td, "prod.jsonl")
        argv = ["pbi", "--in_dir", STORE, "--reference_data", REF, "--out_json", out_json, "--model", MODEL]
        with patched(sys, "argv", argv):
            pbi.main()
        prod = _texts(out_json)

    ref = {}
    for k in range(0, len(todo), bs):  # [2]: the same batches as the fast path
        ref.update(_transcribe_old(pbi, model, clips, todo[k : k + bs]))
    differ = [i for i in todo if fast[i] != ref[i]]
    for i in differ[:5]:
        print(f"  clip {i}:\n    fast:       {fast[i]!r}\n    transcribe: {ref[i]!r}", flush=True)
    check(
        not differ, f"[2] fast path == model.transcribe (loop decoder) on {len(todo) - len(differ)}/{len(todo)} clips"
    )

    stored = _texts(STORED)
    missing, extra = sorted(set(stored) - set(prod)), sorted(set(prod) - set(stored))
    check(
        len(stored) == 1000 and not missing and not extra,
        f"[4] production rows == the 1000 stored rows: {len(prod)} rows, missing {missing[:5]}, extra {extra[:5]}",
    )
    emptied = [i for i in sorted(stored) if stored[i].strip() and not prod.get(i, "").strip()]
    check(not emptied, f"[4] no stored transcript comes back empty: {len(emptied)} do ({emptied[:5]})")
    differ = [i for i in sorted(stored) if prod.get(i) != stored[i]]
    for i in differ[:5]:
        print(f"  clip {i}:\n    production: {prod.get(i)!r}\n    stored:     {stored[i]!r}", flush=True)
    card = torch.cuda.get_device_properties(0)
    # the stored transcripts' card type (94 GB H100) must match exactly; elsewhere the old path itself differs on 1
    allowed = 0 if card.total_memory > 90 * 2**30 else 1
    check(
        len(differ) <= allowed,
        f"[4] production main() == stored transcripts on {card.name}: {len(stored) - len(differ)}/{len(stored)} "
        f"(allowed differences on this card: {allowed})",
    )
    if FAILS:
        print(f"\nFAILED ({len(FAILS)}): {FAILS}", flush=True)
        return 1
    print("\nALL PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

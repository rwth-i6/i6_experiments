"""
Parakeet (NeMo TDT) ASR transcription for knowledge benchmark replies.

Used by ``WhisperTranscription(asr="nvidia/parakeet-tdt-...")`` via subprocess, under the NeMo venv
(``fdb.fdb_asr_venv``). Same CLI and output schema as ``whisper_benchmark_inference.py``, so the job,
the per-GPU fan-out and every reader stay unchanged. No VAD: Parakeet does not hallucinate on silence
the way Whisper does, so the reply is transcribed whole.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import io
import json
import os
import time

import numpy as np
import torch
from datasets import load_from_disk

try:
    from ..worker_io import load_audio, open_clips, write_progress
except ImportError:  # run as a script under the job venv: the shared helpers sit one level up, in workers/
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from worker_io import load_audio, open_clips, write_progress


TARGET_SR = 16000
# full attention is quadratic in length; past this, switch to local attention (NeMo's long-form setting)
LOCAL_ATTN_ABOVE_S = 600
FAST_DEFAULT_BATCH = 32
LEGACY_DEFAULT_BATCH = 16


def _fast_enabled() -> bool:
    """Whether fast fp32 benchmark mode is enabled (opt-out via ``KB_FAST_PARAKEET=0`` for A/B)."""
    return os.environ.get("KB_FAST_PARAKEET", "1").strip().lower() not in ("0", "false", "no", "off")


def _decoding_computer(model):
    decoding = getattr(model, "decoding", None)
    inner = getattr(decoding, "decoding", None)
    return getattr(inner, "decoding_computer", None)


def _reset_cuda_graphs(model) -> None:
    dc = _decoding_computer(model)
    if dc is not None and hasattr(dc, "reset_cuda_graphs_state"):
        dc.reset_cuda_graphs_state()


def configure_decoding(model, *, fast: bool) -> None:
    """Pin NeMo's TDT decoder to ``NO_WHILE_LOOPS`` when ``fast``, else eager loop decoder; never ``FULL_GRAPH``."""
    from omegaconf import open_dict

    dec = model.cfg.decoding
    with open_dict(dec):
        # FULL_GRAPH captures while-loops outside PyTorch's graph pool (with_conditional_node -> illegal memory
        # access after empty_cache); NO_WHILE_LOOPS uses four PyTorch-managed torch.cuda.graph() contexts.
        dec.greedy.use_cuda_graph_decoder = bool(fast)
    model.change_decoding_strategy(dec, verbose=False)
    if fast:
        dc = _decoding_computer(model)
        assert dc is not None, "NO_WHILE_LOOPS requires NeMo's TDT label-looping decoding_computer"
        mode = dc.CudaGraphsMode.NO_WHILE_LOOPS
        dc.force_cuda_graphs_mode(mode)
        assert dc.cuda_graphs_mode == mode and dc.cuda_graphs_mode != dc.CudaGraphsMode.FULL_GRAPH, (
            f"refusing CUDA graph mode {dc.cuda_graphs_mode!r}: must be NO_WHILE_LOOPS, never FULL_GRAPH"
        )


def load_model(name: str, device: str, *, fast: bool | None = None):
    """Restore the ``.nemo`` from the HF cache without network (jobs run offline) and configure safe decoding."""
    import nemo.collections.asr as nemo_asr
    from huggingface_hub import snapshot_download

    if fast is None:
        fast = _fast_enabled()
    snap = snapshot_download(name, local_files_only=True)
    nemo_files = glob.glob(os.path.join(snap, "*.nemo"))
    assert len(nemo_files) == 1, (name, snap, nemo_files)
    model = nemo_asr.models.ASRModel.restore_from(nemo_files[0], map_location=device)
    model.eval()
    configure_decoding(model, fast=fast)
    return model


def _scaled_16k(frames: int, sr: int) -> int:
    if frames <= 0 or sr <= 0:
        return 0
    if sr == TARGET_SR:
        return int(frames)
    return round(frames * TARGET_SR / sr)


def probe_clip_size_16k(clips, i: int) -> int:
    """Estimate clip length in 16 kHz samples from metadata only (no FLAC decode or resample); falls back to
    ``load_audio`` only if metadata is unavailable."""
    import soundfile as sf

    try:
        if hasattr(clips, "_ds") and hasattr(clips, "_row"):
            row = clips._ds[clips._row[i]]
            sr = int(row["sampling_rate"])
            flac = row.get("audio_flac")
            if flac is not None:
                info = sf.info(io.BytesIO(bytes(flac)))
                return _scaled_16k(int(info.frames), int(info.samplerate) or sr)
            arr = row.get("audio")
            if arr is not None:
                return _scaled_16k(len(arr), sr)
        else:
            entry = clips[i]
            if isinstance(entry, (str, os.PathLike)):
                info = sf.info(os.fspath(entry))
                return _scaled_16k(int(info.frames), int(info.samplerate))
            if isinstance(entry, tuple) and len(entry) == 2:
                return _scaled_16k(len(entry[0]), int(entry[1]))
            if isinstance(entry, dict) and "array" in entry and "sampling_rate" in entry:
                return _scaled_16k(len(entry["array"]), int(entry["sampling_rate"]))
    except Exception:
        pass
    return load_audio(clips[i]).size


def _can_direct_transcribe(model) -> bool:
    return hasattr(model, "preprocessor") and hasattr(model, "encoder") and hasattr(model, "decoding")


def _pad_batch(audios: list[np.ndarray], device: str):
    """Pad 16 kHz waveforms to NeMo's ``TranscriptionTensorDataset`` layout (symmetric >= 1 s, then right-padded)."""
    min_samples = TARGET_SR
    lens = [max(int(a.shape[0]), min_samples) for a in audios]
    max_len = max(lens)
    buf = torch.zeros((len(audios), max_len), dtype=torch.float32)
    for row, a in enumerate(audios):
        n = int(a.shape[0])
        left = (min_samples - n) // 2 if n < min_samples else 0
        buf[row, left : left + n] = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    dev = torch.device(device)
    nb = dev.type == "cuda"
    return buf.to(dev, non_blocking=nb), torch.tensor(lens, dtype=torch.long).to(dev, non_blocking=nb)


def _transcribe_sub(model, audios: list[np.ndarray], device: str, *, use_direct: bool) -> list[str]:
    """Run one fp32 micro-batch through direct tensor forward or ``model.transcribe`` -> stripped texts."""
    if use_direct:
        signal, lengths = _pad_batch(audios, device)
        processed, processed_len = model.preprocessor(input_signal=signal, length=lengths)
        encoded, encoded_len = model.encoder(audio_signal=processed, length=processed_len)
        hyps = model.decoding.rnnt_decoder_predictions_tensor(encoded, encoded_len, return_hypotheses=True)
        del signal, lengths, processed, processed_len, encoded, encoded_len
    else:
        hyps = model.transcribe(audios, batch_size=len(audios), verbose=False)
    hyps = hyps[0] if isinstance(hyps, tuple) else hyps
    return [(h.text if hasattr(h, "text") else str(h)).strip() for h in hyps]


def _transcribe_chunk(
    model, audios: list[np.ndarray], device: str, bs_state: dict[str, int], *, use_direct: bool
) -> list[str]:
    """Transcribe ``audios`` in fp32 micro-batches capped by ``bs_state['cap']``, halving on CUDA OOM down to 1."""
    out: list[str] = []
    pos = 0
    while pos < len(audios):
        sub_bs = min(bs_state["cap"], len(audios) - pos)
        sub = audios[pos : pos + sub_bs]
        try:
            with torch.inference_mode():
                out.extend(_transcribe_sub(model, sub, device, use_direct=use_direct))
            pos += sub_bs
            continue
        except torch.OutOfMemoryError:
            if sub_bs <= 1:
                raise
        # outside the handler so failed tensors are released before resetting CUDA graphs and empty_cache
        _reset_cuda_graphs(model)
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
        bs_state["cap"] = max(1, sub_bs // 2)
        print(f"[parakeet-oom] OOM at batch {sub_bs}; cap <= {bs_state['cap']} from now on", flush=True)
    return out


def _load_chunk(clips, chunk: list[int]) -> list[np.ndarray]:
    return [load_audio(clips[i]) for i in chunk]


def _transcribe_all(
    model, clips, todo: list[int], device: str, batch_size: int, *, fast: bool, base: int, total: int
) -> dict[int, str]:
    """Transcribe ``todo`` clip indices with optional 2-thread next-batch prefetching and sticky OOM halving."""
    chunks = [todo[k : k + batch_size] for k in range(0, len(todo), batch_size)]
    use_direct = fast and _can_direct_transcribe(model)
    bs_state = {"cap": batch_size}
    texts: dict[int, str] = {}
    done = 0
    if fast and len(chunks) > 1:
        with ThreadPoolExecutor(max_workers=2) as prefetcher:
            fut = prefetcher.submit(_load_chunk, clips, chunks[0])
            for ci, chunk in enumerate(chunks):
                audios = fut.result()
                if ci + 1 < len(chunks):
                    fut = prefetcher.submit(_load_chunk, clips, chunks[ci + 1])
                texts.update(zip(chunk, _transcribe_chunk(model, audios, device, bs_state, use_direct=use_direct)))
                done += len(chunk)
                write_progress(base + done, total)
                if ci % 10 == 0:
                    print(f"Transcribed {done}/{len(todo)} clips", flush=True)
        return texts
    for ci, chunk in enumerate(chunks):
        audios = _load_chunk(clips, chunk)
        texts.update(zip(chunk, _transcribe_chunk(model, audios, device, bs_state, use_direct=use_direct)))
        done += len(chunk)
        write_progress(base + done, total)
        if ci % 10 == 0:
            print(f"Transcribed {done}/{len(todo)} clips", flush=True)
    return texts


def main():
    parser = argparse.ArgumentParser(description="Parakeet transcription for benchmark responses")
    parser.add_argument("--in_dir", required=True)
    parser.add_argument("--reference_data", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--model", default="nvidia/parakeet-tdt-0.6b-v3")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--shard", type=int, default=None)
    parser.add_argument("--num_shards", type=int, default=None)
    args = parser.parse_args()
    mine = (lambda i: True) if args.num_shards is None else (lambda i: i % args.num_shards == args.shard)

    fast = _fast_enabled()
    batch_size = (
        args.batch_size if args.batch_size is not None else (FAST_DEFAULT_BATCH if fast else LEGACY_DEFAULT_BATCH)
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    model = load_model(args.model, device)
    print(f"Loaded {args.model} on {device} in {time.time() - t0:.1f}s (fast={fast})", flush=True)

    ref_ds = load_from_disk(args.reference_data)
    clips = open_clips(args.in_dir)
    keys = set(clips.keys())  # set(clips) would iterate the lazy store by __getitem__ and decode every clip
    valid = [(i, ex) for i, ex in enumerate(ref_ds) if i in keys and mine(i)]
    absent = [i for i in range(len(ref_ds)) if mine(i) and i not in keys]
    if absent:  # by design only for a max_clips subset; otherwise a lost clip. Out of the file, never a silent 0.
        print(
            f"[asr] {len(absent)} of this shard's reference rows have no clip (first {absent[:5]}): left out; "
            f"evalstats warns on the short file and refuses to pair it",
            flush=True,
        )
    print(f"Transcribing {len(valid)}/{len(ref_ds)} clips (batch_size={batch_size}, fast={fast})", flush=True)

    # Lengths from metadata first, audio decoded per batch: avoids both double FLAC decode/resample and holding
    # every reply in RAM (~6 GB for 90 s clips at n1000).
    sizes = {i: (probe_clip_size_16k(clips, i) if fast else load_audio(clips[i]).size) for i, _ in valid}
    longest = max(sizes.values(), default=0) / TARGET_SR
    if longest > LOCAL_ATTN_ABOVE_S:
        print(f"longest clip {longest:.0f}s > {LOCAL_ATTN_ABOVE_S}s: local attention", flush=True)
        model.change_attention_model("rel_pos_local_attn", [256, 256])

    # Sub-10 ms / empty audio: an empty hypothesis (a benchmark miss), as in the Whisper worker.
    todo = [i for i, _ in valid if sizes[i] >= TARGET_SR // 100]
    if fast:
        # Longest-first groups similar lengths AND captures NO_WHILE_LOOPS CUDA graphs once on batch 0.
        todo.sort(key=lambda i: sizes[i], reverse=True)
    texts = {i: "" for i, _ in valid}
    audio_s = sum(sizes[i] for i in todo) / TARGET_SR
    t1 = time.time()
    base = len(valid) - len(todo)  # clips under 10 ms are done at once: empty hypotheses
    write_progress(base, len(valid))
    texts.update(_transcribe_all(model, clips, todo, device, batch_size, fast=fast, base=base, total=len(valid)))
    dt = time.time() - t1
    print(
        f"[asr-speed] {args.model}: {audio_s:.0f}s audio in {dt:.1f}s = {audio_s / max(dt, 1e-9):.0f}x real time",
        flush=True,
    )

    with open(args.out_json, "w") as f, open(args.out_json + ".idx", "w") as idx:
        for i, example in valid:
            idx.write(f"{i}\n")
            f.write(
                json.dumps(
                    {
                        "index": i,
                        "question": example["question"],
                        "answer": example["answer"],
                        "aliases": example["aliases"],
                        "category": example.get("category", "unknown"),
                        "transcription": texts[i],
                    }
                )
                + "\n"
            )
    print(f"Done. Wrote {len(valid)} transcriptions to {args.out_json}")


if __name__ == "__main__":
    main()

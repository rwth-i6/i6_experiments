"""ASR-transcribe our model's reply wavs and assemble VoiceBench's response JSONL schema.

Reuses the same faster-whisper + Silero-VAD approach as our WhisperTranscription worker (strips trailing
silence so Whisper doesn't hallucinate on the digital silence after the reply). Emits, per index `i` that
has a reply (a `{i}.wav`, or row `i` of an arrow clip store: `worker_io.open_clips`), one line:
`{**non_audio_fields(ref_ds[i]), 'response': transcript}` — VoiceBench's exact schema,
consumed unchanged by their scorers.
"""

import argparse
import json
import os

import torch
from datasets import load_from_disk
from faster_whisper import BatchedInferencePipeline, WhisperModel

try:
    from ..worker_io import TARGET_SR, load_audio, open_clips, write_progress
except ImportError:  # run as a script under the job venv: the shared helpers sit one level up, in workers/
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from worker_io import TARGET_SR, load_audio, open_clips, write_progress


def _load_ref_items(ref_ds_path: str, *, packed: bool) -> tuple[list[tuple[int, str | None, dict]], int]:
    """Load ``(clip_idx, subset_or_none, row_dict)`` items from a single or packed ``ref_ds``."""
    if not packed:
        ref_ds = load_from_disk(ref_ds_path)
        return [(i, None, ex) for i, ex in enumerate(ref_ds)], len(ref_ds)
    with open(os.path.join(ref_ds_path, "manifest.json")) as f:
        manifest = json.load(f)
    items = []
    for entry in manifest["subsets"]:
        subset, start, count = entry["subset"], int(entry["start"]), int(entry["count"])
        sub_ref = load_from_disk(os.path.join(ref_ds_path, subset))
        if len(sub_ref) != count:
            raise RuntimeError(f"packed ref_ds {subset}: manifest count {count} != dataset len {len(sub_ref)}")
        for local_i, ex in enumerate(sub_ref):
            items.append((start + local_i, subset, ex))
    return items, int(manifest["total"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", required=True, help="Model replies: a dir of {i}.wav or an arrow clip store")
    p.add_argument("--ref_ds", required=True, help="HF dataset of non-audio VoiceBench fields (index-aligned)")
    p.add_argument("--out_jsonl", required=True)
    p.add_argument("--model_size", default="large-v3-turbo")
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument(
        "--shard", type=int, default=None, help="per-GPU fan-out: clips i with i %% num_shards == shard"
    )
    p.add_argument("--num_shards", type=int, default=None)
    p.add_argument(
        "--packed",
        action="store_true",
        help="ref_ds is a packed manifest dir; emit [subset, record_json] lines for splitting by the job",
    )
    args = p.parse_args()
    mine = (lambda i: True) if args.num_shards is None else (lambda i: i % args.num_shards == args.shard)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(args.model_size, device=device, compute_type=compute_type)
    batched = BatchedInferencePipeline(model)

    all_items, total_refs = _load_ref_items(args.ref_ds, packed=args.packed)
    clips = open_clips(args.in_dir)
    valid = [(i, subset, ex) for i, subset, ex in all_items if i in clips and mine(i)]
    print(f"Transcribing {len(valid)}/{total_refs} replies", flush=True)

    n = 0
    write_progress(0, len(valid))
    # The .idx sidecar carries each record's clip index in file order so the job can merge per-GPU
    # parts back into clip order without touching the record schema.
    with open(args.out_jsonl, "w") as f, open(args.out_jsonl + ".idx", "w") as idx:
        for i, subset, example in valid:
            idx.write(f"{i}\n")
            audio = load_audio(clips[i])
            if audio.size < TARGET_SR // 100:
                text = ""  # silent reply -> empty hypothesis (a benchmark miss), don't feed whisper garbage
            else:
                segments, _ = batched.transcribe(
                    audio,
                    batch_size=args.batch_size,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    no_speech_threshold=0.6,
                    log_prob_threshold=-1.0,
                    compression_ratio_threshold=2.4,
                    condition_on_previous_text=False,
                )
                text = "".join(s.text for s in segments).strip()
            record = {**example, "response": text}  # example already excludes audio
            record_line = json.dumps(record, default=str)
            if args.packed:
                f.write(json.dumps([subset, record_line]) + "\n")
            else:
                f.write(record_line + "\n")
            n += 1
            if n % 10 == 0 or n == len(valid):
                write_progress(n, len(valid))
            if n % 100 == 0:
                print(f"Transcribed {n}/{len(valid)}", flush=True)
    print(f"Done. Wrote {n} responses to {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()

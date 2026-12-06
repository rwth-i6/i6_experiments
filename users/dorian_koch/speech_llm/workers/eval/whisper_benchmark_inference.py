"""
Whisper ASR transcription for knowledge benchmark Moshi responses.

Used by WhisperTranscription job via subprocess (runs inside the whisper venv).

Uses faster-whisper with Silero VAD to strip trailing silence before transcription.
This prevents Whisper from hallucinating phrases ("Thank you.") on the 16-37s of
pure digital silence that follows Moshi speech in the output wavs.
"""

import argparse
import json

import torch
from datasets import load_from_disk
from faster_whisper import WhisperModel, BatchedInferencePipeline

try:
    from ..worker_io import load_audio, open_clips, write_progress
except ImportError:  # run as a script under the job venv: the shared helpers sit one level up, in workers/
    import os
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from worker_io import load_audio, open_clips, write_progress


TARGET_SR = 16000


def main():
    parser = argparse.ArgumentParser(description="Whisper transcription for benchmark responses")
    parser.add_argument("--in_dir", required=True, help="Directory of Moshi response wav files")
    parser.add_argument("--reference_data", required=True, help="Path to reference HF dataset")
    parser.add_argument("--out_json", required=True, help="Output transcriptions jsonl path")
    parser.add_argument("--model_size", default="large-v3-turbo", help="Whisper model size")
    parser.add_argument("--batch_size", type=int, default=24, help="Batch size for faster-whisper internal chunking")
    parser.add_argument(
        "--shard", type=int, default=None, help="per-GPU fan-out: clips i with i %% num_shards == shard"
    )
    parser.add_argument("--num_shards", type=int, default=None)
    args = parser.parse_args()
    mine = (lambda i: True) if args.num_shards is None else (lambda i: i % args.num_shards == args.shard)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"Loading WhisperModel({args.model_size!r}, device={device!r}, compute_type={compute_type!r})", flush=True)
    model = WhisperModel(args.model_size, device=device, compute_type=compute_type)
    batched = BatchedInferencePipeline(model)

    ref_ds = load_from_disk(args.reference_data)

    # Examples that actually have a Moshi response wav, in dataset order.
    clips = open_clips(args.in_dir)
    valid = [(i, ex) for i, ex in enumerate(ref_ds) if i in clips and mine(i)]
    absent = [i for i in range(len(ref_ds)) if mine(i) and i not in clips]
    if absent:  # by design only for a max_clips subset; otherwise a lost clip. Out of the file, never a silent 0.
        print(
            f"[asr] {len(absent)} of this shard's reference rows have no clip (first {absent[:5]}): left out; "
            f"evalstats warns on the short file and refuses to pair it",
            flush=True,
        )
    print(f"Transcribing {len(valid)}/{len(ref_ds)} clips (batch_size={args.batch_size})", flush=True)

    n = 0
    write_progress(0, len(valid))
    # The .idx sidecar carries each record's clip index in file order so the job can merge per-GPU
    # parts back into clip order without touching the record schema.
    with open(args.out_json, "w") as f, open(args.out_json + ".idx", "w") as idx:
        for i, example in valid:
            idx.write(f"{i}\n")
            audio = load_audio(clips[i])

            # Sub-10ms / empty audio: a silent (empty) model reply. Score it as an empty
            # hypothesis (a benchmark miss) rather than feeding whisper a degenerate buffer.
            if audio.size < TARGET_SR // 100:
                print(f"clip {i}: empty/near-silent reply ({audio.size} samples) -> empty transcription", flush=True)
                text = ""
            else:
                segments, _ = batched.transcribe(
                    audio,
                    batch_size=args.batch_size,
                    # Silero VAD: skip non-speech regions (incl. trailing silence)
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    # Standard Whisper anti-hallucination thresholds
                    no_speech_threshold=0.6,
                    log_prob_threshold=-1.0,
                    compression_ratio_threshold=2.4,
                    condition_on_previous_text=False,
                )
                text = "".join(s.text for s in segments).strip()

            f.write(
                json.dumps(
                    {
                        # The CLIP index, carried explicitly. Without it the only way to join a
                        # graded row back to its reply wav / inner monologue is by row POSITION,
                        # which happens to work (this loop preserves dataset order and clip index
                        # IS the enumerate index) but is unverifiable from the file and silently
                        # wrong the moment a clip is missing -- exactly the by-position coupling
                        # that explicit keys exist to prevent. Downstream readers key
                        # on names, so an added key is backward compatible.
                        "index": i,
                        "question": example["question"],
                        "answer": example["answer"],
                        "aliases": example["aliases"],
                        "category": example.get("category", "unknown"),
                        "transcription": text,
                    }
                )
                + "\n"
            )
            n += 1
            if n % 10 == 0 or n == len(valid):
                write_progress(n, len(valid))
            if n % 100 == 0:
                print(f"Transcribed {n}/{len(valid)} clips", flush=True)

    print(f"Done. Wrote {n} transcriptions to {args.out_json}")


if __name__ == "__main__":
    main()

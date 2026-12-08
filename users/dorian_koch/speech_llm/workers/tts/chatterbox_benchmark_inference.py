"""
Single-speaker TTS inference for knowledge benchmark questions.

Used by ChatterboxSingleSpeakerInference job via subprocess
(to run inside the chatterbox venv).
"""

import argparse
import gc
import os
import random
from typing import Protocol

import numpy as np
import soundfile as sf
import torch
import torchaudio
from chatterbox.tts_turbo import ChatterboxTurboTTS
from datasets import Dataset, load_from_disk

try:  # the marker writer of the other chatterbox worker (same venv)
    from ..worker_io import write_progress
except ImportError:  # run as a script under the job venv: the shared helpers sit one level up, in workers/
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from worker_io import write_progress

# NOTE: deliberately duplicated from speech_llm/lib/clip_store.py -- see the note in
# chatterbox_inference.py. This runs under the chatterbox job venv, which has neither sisyphus nor
# i6_experiments importable (clip_store is fine on its own, but lives next to common.py whose first
# line is `from sisyphus import tk`). Keep the column names identical to clip_store's.
COL_INDEX, COL_AUDIO, COL_SR = "index", "audio", "sampling_rate"
COL_MONOLOGUE, COL_TRACE = "monologue", "trace_json"


class ClipSpool:
    """Append-only float32 spool: clips go to DISK as they are made, never accumulating in memory.

    The shape this replaces held every clip in a list and handed the whole set to
    ``Dataset.from_dict``, which copies it again into arrow -- three live copies of the corpus. On
    the 12,000-prompt rehearsal corpus that was 12.6 GB steady-state and 41.8 GB in the final
    fifteen seconds, and it OOM-killed the job three times (2026-09-07/08/09) *after* generating all
    12,000 clips. Each time the response was to raise ``rqmt["mem"]``, which moves the ceiling by one
    doubling and never removes it, because peak scaled with the corpus. Peak is now ONE clip, so the
    corpus size is bounded by disk rather than by a memory request.

    Two details are load-bearing:

    * **One file, not one per clip.** A file per clip would cost one transient inode per prompt on
      ``/hpcwork/p0023999``, whose binding limit is inodes -- which is the entire reason
      ``storage="hf"`` exists. Clips are appended to a single raw float32 file and addressed by
      ``(offset, count)``, so the spool is 1 inode at any corpus size.
    * **Raw float32, not wav.** No audio library and no 16-bit round trip, so what comes back out is
      bit-identical to what the TTS produced and the rewrite cannot alter the corpus.

    Node-local ``/tmp`` is deliberately NOT used: it is tmpfs on some nodes, which would put the
    spool back into RAM and reintroduce this bug in a form that only appears on those nodes.
    """

    def __init__(self, path):
        self.path = path
        self.spans = {}  # clip index -> (offset in samples, sample count)
        self._n = 0
        self._fh = open(path, "wb")  # noqa: SIM115  handle lives on self until close()

    def append(self, index, samples):
        """Spool one clip. Nothing is retained after this returns."""
        index = int(index)
        if index in self.spans:
            # Same rule as clip_store: downstream joins address clips BY INDEX, so a duplicate
            # silently drops one clip and misaligns every row after it. Enforced here at write
            # time, which is stricter than the post-hoc `seen` set it replaces.
            raise ValueError(f"duplicate clip index {index} -- downstream joins address clips by index")
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        self._fh.write(arr.tobytes())
        self.spans[index] = (self._n, int(arr.size))
        self._n += int(arr.size)

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def clip_features():
    """The arrow schema, DERIVED from the ``Dataset.from_dict`` call the streaming write replaces.

    Inferred from one dummy row rather than written out by hand on purpose: a hand-written schema is
    exactly how this rewrite would silently change the corpus dtype, and no reader would complain.
    """
    return Dataset.from_dict(
        {
            COL_INDEX: [0],
            COL_AUDIO: [np.zeros(1, dtype=np.float32)],
            COL_SR: [0],
            COL_MONOLOGUE: [None],
            COL_TRACE: [None],
        }
    ).features


def write_clips(out_path, spool, sample_rate):
    """Stream a :class:`ClipSpool` into one arrow dataset. Mirrors clip_store's columns.

    The generator closes over plain data (a path, a span dict, an int) and nothing else: ``datasets``
    hashes the callable with dill for its cache, so a closure over a live generator or an open file
    handle dies here with ``TypeError: cannot pickle`` (measured, not hypothetical).
    """
    spool.close()
    spans, path = spool.spans, spool.path

    def gen():
        for i in sorted(spans):
            offset, count = spans[i]
            yield {
                COL_INDEX: i,
                COL_AUDIO: np.fromfile(path, dtype=np.float32, count=count, offset=offset * 4),
                COL_SR: int(sample_rate),
                COL_MONOLOGUE: None,
                COL_TRACE: None,
            }

    # a job-local generator cache, deleted after the save (the default is the shared $HF_HOME/datasets/generator)
    import shutil
    import tempfile

    gen_cache = tempfile.mkdtemp(prefix="hf_gen_cache_", dir=os.getcwd())
    try:
        Dataset.from_generator(gen, features=clip_features(), cache_dir=gen_cache).save_to_disk(out_path)
    finally:
        shutil.rmtree(gen_cache, ignore_errors=True)


class ClipWriter(Protocol):
    """What ``main`` calls on the writer of its ``--storage`` mode: ``add`` per clip, ``finish`` once."""

    def add(self, i: int, wav: torch.Tensor, sr: int) -> None: ...  # wav: [1, T] on the CPU

    def finish(self, n_mine: int, sr: int) -> None: ...


class WavDirWriter:
    """storage="wav": one 16-bit ``<i>.wav`` per question in ``out_dir`` (the original layout, an inode per clip)."""

    def __init__(self, out_dir: str):
        self.out_dir = out_dir

    def add(self, i: int, wav: torch.Tensor, sr: int) -> None:
        torchaudio.save(os.path.join(self.out_dir, f"{i}.wav"), wav, sr)

    def finish(self, n_mine: int, sr: int) -> None:
        print(f"Done. Generated {n_mine} audio files in {self.out_dir}")


class FloatStoreWriter:
    """storage="hf": one arrow dataset (~3 inodes) of the TTS's float samples, spooled to disk clip by clip."""

    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.spool = ClipSpool(out_dir.rstrip("/") + ".spool")

    def add(self, i: int, wav: torch.Tensor, sr: int) -> None:
        self.spool.append(i, wav.numpy().reshape(-1))

    def finish(self, n_mine: int, sr: int) -> None:
        n_clips = len(self.spool.spans)
        assert n_clips == n_mine, f"spooled {n_clips} clips but this worker's shard has {n_mine} rows"
        write_clips(self.out_dir, self.spool, sr)
        os.remove(self.spool.path)
        print(f"Done. Wrote {n_clips} clips as an arrow dataset in {self.out_dir}")


class Pcm16StoreWriter(FloatStoreWriter):
    """storage="hf_pcm16": the "hf" store, but of exactly the samples the wav layout holds: each clip goes through
    WavDirWriter's 16-bit save (one scratch file, overwritten per clip) and is read back as every wav reader does."""

    def __init__(self, out_dir: str):
        super().__init__(out_dir)
        self.clip_wav = out_dir.rstrip("/") + ".clip.wav"

    def add(self, i: int, wav: torch.Tensor, sr: int) -> None:
        torchaudio.save(self.clip_wav, wav, sr)
        self.spool.append(i, sf.read(self.clip_wav, dtype="float32")[0])

    def finish(self, n_mine: int, sr: int) -> None:
        super().finish(n_mine, sr)
        if os.path.exists(self.clip_wav):
            os.remove(self.clip_wav)


def clip_writer(storage: str, out_dir: str) -> ClipWriter:
    """The writer of one ``--storage`` mode."""
    if storage == "wav":
        return WavDirWriter(out_dir)
    if storage == "hf":
        return FloatStoreWriter(out_dir)
    return Pcm16StoreWriter(out_dir)


#: Base seed for both the speaker draw and the per-clip TTS sampling. Changing it regenerates every
#: corpus this worker produces, so treat it as a version, not a knob.
SEED = 42


#: An ``rng_`` speaker is ONE draw from ``SEED`` over ``os.listdir`` order -- so which of the 128
#: user voices the benchmark asks its questions in has been a property of the FILESYSTEM, not of the
#: config. It happens to be stable on this cluster, which is why it was never noticed; the listing is
#: verifiably not in sorted order, so it is stable by luck.
#:
#: Sorting the listing is the obvious fix and is the wrong one HERE: with ``sorted()`` the same seed
#: draws ``prompt_12_prompt_0_voice_4`` instead, i.e. it would silently re-voice the benchmark and
#: make every existing knowledge number non-comparable with anything measured afterwards. So record
#: the voice that was actually used instead. This changes no past result and makes it reproducible
#: rather than incidental. `speaker_name` IS hashed, so the pin cannot live in the recipe without
#: re-hashing (and re-running) every benchmark that has ever been scored.
#:
#: Verified 2026-09-07 against the log of a finished ChatterboxSingleSpeakerInference:
#:     Using speaker: .../user_voices/prompt_9_prompt_0_voice_7.wav
PINNED_RNG_SPEAKERS = {"user_voices/rng_a": "prompt_9_prompt_0_voice_7.wav"}


def resolve_speaker_path(speaker_dir: str, speaker_name: str) -> str:
    """Resolve speaker path, supporting rng_ prefix for random selection."""
    based = os.path.basename(speaker_name)
    if based.startswith("rng_"):
        dirname = os.path.dirname(speaker_name)
        search_dir = os.path.join(speaker_dir, dirname) if dirname else speaker_dir
        pinned = PINNED_RNG_SPEAKERS.get(speaker_name)
        if pinned is not None:
            path = os.path.join(search_dir, pinned)
            assert os.path.exists(path), (
                f"pinned speaker {path} is missing. It is the voice every knowledge benchmark to "
                f"date was measured in -- falling back to a fresh draw would re-voice the benchmark "
                f"silently, so refuse instead."
            )
            return path
        # sorted(): an unsorted os.listdir makes the seeded draw depend on filesystem order, which
        # is the bug this whole block exists for. The corpus worker (chatterbox_inference.py) sorts
        # for exactly this reason; this copy did not.
        wavs = sorted(f for f in os.listdir(search_dir) if f.endswith(".wav"))
        return os.path.join(search_dir, random.choice(wavs))
    return os.path.join(speaker_dir, speaker_name + ".wav")


def main():
    parser = argparse.ArgumentParser(description="Single-speaker TTS for benchmark questions")
    parser.add_argument("--in_hf", required=True, help="Path to input HF dataset")
    parser.add_argument("--speaker_dir", required=True, help="Directory containing speaker wavs")
    parser.add_argument("--speaker_name", default="user_voices/rng_a", help="Speaker name (supports rng_ prefix)")
    parser.add_argument("--out_dir", required=True, help="Output directory for wav files / arrow dataset")
    parser.add_argument(
        "--storage",
        default="wav",
        choices=("wav", "hf", "hf_pcm16"),
        help="wav: one 16-bit <i>.wav per question (original). hf: one arrow dataset of the float samples (~3 inodes "
        "total). hf_pcm16: one arrow dataset of the samples the wav layout holds (each clip read back from its wav).",
    )
    parser.add_argument(
        "--shard", type=int, default=None, help="per-GPU fan-out: clips i with i %% num_shards == shard"
    )
    parser.add_argument("--num_shards", type=int, default=None)
    args = parser.parse_args()

    random.seed(SEED)  # speaker choice
    ds = load_from_disk(args.in_hf)
    # Strided by CLIP INDEX, never by position: clip i = row i is the benchmark's contract, and the
    # per-clip seed is SEED + i, so a shard's clips are bit-identical to a single worker's.
    mine = (lambda i: True) if args.num_shards is None else (lambda i: i % args.num_shards == args.shard)
    n_mine = sum(1 for i in range(len(ds)) if mine(i))
    print(
        f"This worker: {n_mine}/{len(ds)} clips"
        + (f" (shard {args.shard}/{args.num_shards})" if args.num_shards else "")
    )

    speaker_path = resolve_speaker_path(args.speaker_dir, args.speaker_name)
    print(f"Using speaker: {speaker_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ChatterboxTurboTTS.from_pretrained(device=device)
    torch._dynamo.config.capture_scalar_outputs = True
    torch.set_float32_matmul_precision("high")
    model.t3.inference_turbo = torch.compile(model.t3.inference_turbo, dynamic=True)

    model.prepare_conditionals(speaker_path, exaggeration=0.5, norm_loudness=True)

    os.makedirs(args.out_dir, exist_ok=True)
    writer = clip_writer(args.storage, args.out_dir)
    n_done = 0
    write_progress(0, n_mine)
    with torch.inference_mode():
        for i, example in enumerate(ds):
            if not mine(i):
                continue
            # Seed PER CLIP, from the clip's index -- not once per run. `model.generate` is a
            # SAMPLING TTS, so without a torch seed the benchmark's questions are different audio on
            # every regeneration: measured 2026-08-03, two runs of this job on the same subsample
            # gave 61 of 64 clips differing in LENGTH (worst per-sample diff 0.725, where a PCM-16
            # step is 6.1e-5). That put an unmeasured noise floor under every knowledge number and
            # made a storage-format A/B uninterpretable.
            #
            # Index-derived rather than run-level so a clip's audio does not depend on iteration
            # order: a shard, a resumed run, or a re-run of a subset all reproduce the same audio
            # for the same clip.
            torch.manual_seed(SEED + i)
            wav = model.generate(text=example["question"], audio_prompt_path=None)
            writer.add(i, wav.cpu(), model.sr)
            del wav
            n_done += 1
            if n_done % 5 == 0 or n_done == n_mine:
                write_progress(n_done, n_mine)
            if (i + 1) % 100 == 0:
                gc.collect()
                torch.cuda.empty_cache()
                print(f"Processed {i + 1}/{len(ds)} examples", flush=True)

    writer.finish(n_mine, model.sr)


if __name__ == "__main__":
    main()

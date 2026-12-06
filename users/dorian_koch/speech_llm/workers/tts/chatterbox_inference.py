import importlib
import torch
import torchaudio
from chatterbox.tts_turbo import ChatterboxTurboTTS
import argparse
import hashlib
import json
import os
import random
from typing import Any
from datasets import Features, Value, Sequence, Audio, Dataset, load_from_disk

try:  # imported as part of the package (tests)
    from . import chatterbox_fast, chatterbox_fast_mtl
    from ..clip_codec import wav_to_flac
    from ..worker_io import write_progress as _write_progress
except ImportError:  # run as a script under the job venv: the shared helpers sit one level up, in workers/
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import chatterbox_fast
    import chatterbox_fast_mtl
    from clip_codec import wav_to_flac
    from worker_io import write_progress as _write_progress

#: ``--language``: None = Chatterbox Turbo (English); a language id = Chatterbox Multilingual V3 (chatterbox_fast_mtl)
LANGUAGE = None

print("Imports successful", flush=True)


SPEAKER_ALIAS = {}

#: Base seed for speaker choice, inter-turn silence and the TTS sampling itself. Changing it
#: regenerates every corpus this worker produces, so treat it as a version, not a knob.
SEED = 42


def _audio_value(path):
    """An ``Audio()`` value for a written ``.wav``: its path (``datasets`` embeds the file's bytes under its basename)
    or, when the file is PCM_16, the same samples as exact FLAC under that same stored name (2026-10-16;
    ``clip_codec.wav_to_flac``: identical decoded arrays, ~21% of the bytes)."""
    with open(path, "rb") as f:
        flac = wav_to_flac(f.read())
    return path if flac is None else {"bytes": flac, "path": os.path.basename(path)}


def seed_for_dialogue(diag_id) -> int:
    """Stable per-dialogue seed derived from the dialogue id.

    ``hashlib``, NOT the builtin ``hash()``: Python salts ``hash()`` per process, so it would give a
    different seed on every run and defeat the whole point.

    Seeded per dialogue rather than once per run so a row's audio does not depend on iteration order
    -- a shard, a resumed run, or a re-run of a subset all reproduce the same audio for the same
    dialogue. ``model.generate`` is a SAMPLING TTS: with no torch seed the corpus is different audio
    every regeneration (measured 2026-08-03 on the benchmark twin of this worker: 61 of 64 clips
    differed in length, worst per-sample diff 0.725 vs a PCM-16 step of 6.1e-5).
    """
    return int(hashlib.sha1(str(diag_id).encode()).hexdigest()[:8], 16)


# Inter-turn silence, in seconds. Truncated Gaussian: resample until inside [-0.3, 0.6] (negative =
# the turns overlap slightly). Module-level rather than nested in main() so a guard can exercise the
# REAL sampler -- the old test re-implemented these five lines and so could not have caught a change
# to them. Draws from the module-global `random`, which main() seeds with 42.
SILENCE_MEAN, SILENCE_STD = 0.2, 0.4
SILENCE_MIN, SILENCE_MAX = -0.3, 0.6


def silence_length_sampler():
    """Sample one inter-turn silence length, resampling until within bounds."""
    val = random.gauss(SILENCE_MEAN, SILENCE_STD)
    while val < SILENCE_MIN or val > SILENCE_MAX:
        val = random.gauss(SILENCE_MEAN, SILENCE_STD)
    return val


dialogue_features = Features(
    {
        # Unique identifier for the conversation
        "id": Value("string"),
        # The full-length audio tracks, one per speaker
        "speaker_audio": Sequence(
            {
                "speaker": Value("string"),
                "audio": Audio(),  # HF converts your file paths to audio bytes here
            }
        ),
        # The chronological array of conversation turns
        "turns": Sequence(
            {
                "speaker": Value("string"),
                "start_time": Value("float32"),
                "end_time": Value("float32"),
                "text": Value("string"),
            }
        ),
    }
)


def available_speakers(speaker_dir: str) -> list[str]:
    """List available speakers based on the files in the speaker directory.
    Returns sorted list so random.choice gives the same result regardless of filesystem order."""
    return sorted(os.path.splitext(filename)[0] for filename in os.listdir(speaker_dir) if filename.endswith(".wav"))


def speaker_name_to_path(speaker_name: str, speaker_dir: str) -> str:
    speaker_name = SPEAKER_ALIAS.get(speaker_name, speaker_name)
    based = os.path.basename(speaker_name)
    if based.startswith("rng_"):
        al = available_speakers(os.path.join(speaker_dir, os.path.dirname(speaker_name)))
        # special token for random
        if len(al) == 0:
            raise ValueError(f"No available speakers in directory {os.path.dirname(speaker_name)} for random selection")
        chosen = random.choice(al)
        print(f"Randomly chose speaker {chosen} from {al} for {speaker_name}")
        return os.path.join(speaker_dir, os.path.dirname(speaker_name), chosen + ".wav")

    return os.path.join(speaker_dir, speaker_name + ".wav")


def gen_conversation(
    model, dialogue, device, speaker_dir, silence_length_sampler
) -> tuple[dict[str, torch.Tensor], list[Any], dict[str, str]]:
    """Synthesize the dialogue turn by turn and render one wav per speaker on a shared timeline: the sampled
    silence after each turn sets the next start (negative = overlap). Returns (speaker -> wav, utterances,
    speaker -> voice file)."""
    print("Generating conversation...")

    speaker_to_path = {}
    paths_used = set()

    # TODO get all speakers
    speakers = set((turn["speaker"], turn.get("exaggeration", 0.5)) for turn in dialogue)
    speak_map = {}
    for s in speakers:
        if s[0] not in speaker_to_path:
            for _ in range(5):  # try a few times to resolve random speaker if needed
                p = speaker_name_to_path(s[0], speaker_dir)
                if p not in paths_used:
                    break
            speaker_to_path[s[0]] = p
            paths_used.add(p)

        model.prepare_conditionals(speaker_to_path[s[0]], exaggeration=s[1], norm_loudness=True)
        speak_map[s] = model.conds

    # We synthesize per-speaker streams, then align them based on the sampled
    # silence lengths between consecutive turns.
    #
    # Let each speaker stream be: previous utterances + (silence/overlap) + next utterance.
    # - For silence_length > 0: insert silence after each turn for other speakers.
    # - For silence_length < 0: overlap means the *other* speaker starts their next
    #   utterance earlier by -silence_length seconds.
    #
    # To implement this robustly for all configurations, we build explicit utterance
    # start times and then render each speaker's timeline.

    # First pass: precompute each utterance wav and each utterance start time.
    utterances = []  # list of dict: speaker, wav, start_sample
    t_samples = 0
    for _idx, turn in enumerate(dialogue):
        print(f"Synthesizing {turn['speaker']}'s line...")

        if "pre_silence" in turn:
            assert turn["pre_silence"] >= 0, "Pre-silence must be non-negative"
            print(f"Adding pre-silence of {turn['pre_silence']} seconds for {turn['speaker']}")
            t_samples += int(model.sr * turn["pre_silence"])

        model.conds = speak_map[(turn["speaker"], turn.get("exaggeration", 0.5))]
        wav = model.generate(
            text=turn["text"],
            audio_prompt_path=None,  # we hack conditionals in directly
            exaggeration=turn.get("exaggeration", 0.5),
            cfg_weight=turn.get("cfg", 0.5),
        )
        model.conds = None

        wav = wav.to(device)
        start = t_samples
        utterances.append(
            {
                "speaker": turn["speaker"],
                "wav": wav,
                "start": start,
                "end": start + wav.shape[-1],
                "text": turn["text"],
            }
        )

        t_samples += wav.shape[-1]
        # Advance global time by the silence length between this and next turn.
        # Negative silence means the next turn starts earlier (overlap), so we
        # subtract samples but never let time go below current utterance start.
        silence_seconds = float(silence_length_sampler())
        delta = int(model.sr * silence_seconds)
        if silence_seconds >= 0:
            t_samples += delta
        else:
            t_samples = max(start, t_samples + delta)

    # Second pass: render per-speaker timelines using utterance start times.
    # Determine total length.
    end_samples = 0
    for u in utterances:
        end_samples = max(end_samples, u["end"])

    rendered = {}
    for s, _exagg in speakers:
        # single channel tensor
        rendered[s] = torch.zeros(1, end_samples, device=device, dtype=utterances[0]["wav"].dtype)

    for u in utterances:
        s = u["speaker"]
        st = u["start"]
        en = u["end"]
        rendered[s][0, st:en] += u["wav"][0]

    return rendered, utterances, speaker_to_path


def _prepare_dialogue(dialogue, diag_id):
    """Seed the module-global RNGs for this dialogue and normalise its turns (in place)."""
    # Per-dialogue seed: covers the TTS sampling, the speaker draw and the silence sampler, all of
    # which read the module-global RNGs. See seed_for_dialogue.
    _seed = SEED ^ seed_for_dialogue(diag_id)
    random.seed(_seed)
    torch.manual_seed(_seed)

    assert isinstance(dialogue, list), "Each line in the input text file should be a json array that contains dialogues"
    assert len(dialogue) > 0, "Each dialogue should contain at least one turn"
    assert all("speaker" in turn and "text" in turn for turn in dialogue), (
        "Each turn in the dialogue should contain 'speaker', 'text' fields"
    )

    # Some upstream dialogues emit a turn's text as a (usually single-element)
    # list instead of a string; normalize so downstream synthesis
    # (chatterbox punc_norm -> text.split()) and metadata both get a plain str.
    for turn in dialogue:
        if isinstance(turn["text"], list):
            turn["text"] = " ".join(str(t) for t in turn["text"])
    return _seed


def process_dialogue(model, dialogue, device, speaker_dir, silence_length_sampler, out_dir, diag_id, passthrough=None):
    """The per-utterance path (``--legacy_per_utterance``): upstream ``model.generate`` one turn at a time."""
    _prepare_dialogue(dialogue, diag_id)
    audios_per_speaker, utterances, speaker_to_path = gen_conversation(
        model, dialogue, device, speaker_dir, silence_length_sampler
    )
    _write_dialogue(out_dir, diag_id, model.sr, speaker_dir, audios_per_speaker, utterances, speaker_to_path,
                    passthrough)  # fmt: skip


def _write_dialogue(out_dir, diag_id, sr, speaker_dir, audios_per_speaker, utterances, speaker_to_path, passthrough):
    output_dir = os.path.join(out_dir, f"dialogue_{diag_id}")
    os.makedirs(output_dir, exist_ok=True)

    for speaker, audio in audios_per_speaker.items():
        clipped = (audio.abs() > 1.0).any().item()
        if clipped:
            print(f"Warning: audio for speaker {speaker!r} clipped; clamping to [-1, 1].")
        torch.clamp_(audio, -1.0, 1.0)
        torchaudio.save(f"{output_dir}/{speaker}.wav", audio.cpu(), sr)
        print(f"Saved {speaker}'s audio to {output_dir}/{speaker}.wav")

    # save utterances without audio as metadata.json; include resolved voice path
    metadata = [
        {
            "speaker": u["speaker"],
            "text": u["text"],
            "start_time": u["start"] / sr,
            "end_time": u["end"] / sr,
            "voice": os.path.relpath(speaker_to_path[u["speaker"]], speaker_dir),
        }
        for u in utterances
    ]
    with open(f"{output_dir}/metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    # Opt-in passthrough columns (e.g. RAG reference_text): TTS rebuilds the dataset from scratch
    # below (positional id, fixed schema), dropping all input columns -- so anything that must
    # survive TTS rides through this sidecar, re-attached per dialogue at HF export.
    if passthrough:
        with open(f"{output_dir}/passthrough.json", "w", encoding="utf-8") as f:
            json.dump(passthrough, f, ensure_ascii=False)


def _plan_dialogue(model, dialogue, diag_id, speaker_dir, silence_length_sampler, cond_cache):
    """``gen_conversation``'s speaker resolution and silence draws, in its order on the same per-dialogue seeded
    ``random`` (the TTS draws torch's RNG, not ``random``), so speakers and gaps are what the per-utterance path
    picks; plus one TTS seed per turn. Conditionals are prepared once per (voice file, exaggeration) per process."""
    _seed = _prepare_dialogue(dialogue, diag_id)
    speaker_to_path, paths_used, speak_map = {}, set(), {}
    for s in set((turn["speaker"], turn.get("exaggeration", 0.5)) for turn in dialogue):
        if s[0] not in speaker_to_path:
            for _ in range(5):  # try a few times to resolve random speaker if needed
                p = speaker_name_to_path(s[0], speaker_dir)
                if p not in paths_used:
                    break
            speaker_to_path[s[0]] = p
            paths_used.add(p)
        key = (speaker_to_path[s[0]], s[1])
        if key not in cond_cache:
            # Turbo's own generate normalizes the voice prompt's loudness; the multilingual one has no such option
            kw = {} if LANGUAGE else {"norm_loudness": True}
            model.prepare_conditionals(key[0], exaggeration=s[1], **kw)
            cond_cache[key] = model.conds
            model.conds = None
        speak_map[s] = cond_cache[key]
    items, gaps = [], []
    for idx, turn in enumerate(dialogue):
        items.append({"text": turn["text"], "cond": speak_map[(turn["speaker"], turn.get("exaggeration", 0.5))],
                      "seed": (_seed * 1009 + idx) % (2**63), "lang": LANGUAGE})  # fmt: skip
        gaps.append(float(silence_length_sampler()))
    return {"dialogue": dialogue, "speaker_to_path": speaker_to_path, "items": items, "gaps": gaps,
            "speakers": set((turn["speaker"], turn.get("exaggeration", 0.5)) for turn in dialogue)}  # fmt: skip


def _render(plan, wavs, sr, device):
    """``gen_conversation``'s timeline for already synthesized turns: pre-silence, each turn after the previous one
    plus its gap (a negative gap overlaps, never before the previous turn's start), one track per speaker."""
    utterances, t_samples = [], 0
    for turn, wav, gap in zip(plan["dialogue"], wavs, plan["gaps"]):
        if "pre_silence" in turn:
            assert turn["pre_silence"] >= 0, "Pre-silence must be non-negative"
            t_samples += int(sr * turn["pre_silence"])
        wav = torch.from_numpy(wav).to(device)[None]
        start = t_samples
        utterances.append({"speaker": turn["speaker"], "wav": wav, "start": start, "end": start + wav.shape[-1],
                           "text": turn["text"]})  # fmt: skip
        t_samples += wav.shape[-1]
        delta = int(sr * gap)
        t_samples = t_samples + delta if gap >= 0 else max(start, t_samples + delta)
    end_samples = max(u["end"] for u in utterances)
    rendered = {s: torch.zeros(1, end_samples, device=device, dtype=utterances[0]["wav"].dtype)
                for s, _ in plan["speakers"]}  # fmt: skip
    for u in utterances:
        rendered[u["speaker"]][0, u["start"] : u["end"]] += u["wav"][0]
    return rendered, utterances


def process_dialogues_batched(model, examples, device, speaker_dir, out_dir, cond_cache):
    """The default path: ``examples`` = [(diag_id, dialogue, passthrough)], every turn of every dialogue synthesized
    together by ``chatterbox_fast.synthesize`` (``chatterbox_fast_mtl.synthesize`` when ``LANGUAGE`` is set), then
    each dialogue rendered and written as ``process_dialogue`` does. No watermark (the per-utterance path applies
    upstream's Perth watermark)."""
    plans = [(i, _plan_dialogue(model, d, i, speaker_dir, silence_length_sampler, cond_cache), pt)
             for i, d, pt in examples]  # fmt: skip
    items = [it for _, p, _ in plans for it in p["items"]]
    if LANGUAGE:
        wavs = chatterbox_fast_mtl.synthesize(model, items, s3_batch=16)
    else:
        wavs = chatterbox_fast.synthesize(model, items)
    k = 0
    for i, p, pt in plans:
        n = len(p["items"])
        rendered, utterances = _render(p, wavs[k : k + n], model.sr, device)
        k += n
        _write_dialogue(out_dir, i, model.sr, speaker_dir, rendered, utterances, p["speaker_to_path"], pt)


def _select_hf_rows(args):
    """(dataset, id_base): ``--in_hf`` cut to its shard and per-GPU sub-shard; ``id_base`` = the first row's global
    id."""
    print(f"Loading dialogues from Hugging Face dataset at {args.in_hf}...")
    dataset = load_from_disk(args.in_hf)
    print("Dataset loaded successfully!")
    if args.in_hf_shard is not None and args.in_hf_num_shards is not None:
        dataset = dataset.shard(num_shards=args.in_hf_num_shards, index=args.in_hf_shard)
        print(f"Using shard {args.in_hf_shard} of {args.in_hf_num_shards}")
    id_base = 0
    if args.sub_shard is not None and args.sub_num_shards is not None:
        # Per-GPU fan-out inside the Sisyphus shard: a CONTIGUOUS slice (the same cut as
        # datasets' shard(contiguous=True)), so the global dialogue number -- which names the
        # output dir, seeds the TTS and becomes the row id -- is what a single worker would
        # have used, and the job's part-concatenation reproduces its row order exactly.
        div, mod = divmod(len(dataset), args.sub_num_shards)
        id_base = args.sub_shard * div + min(args.sub_shard, mod)
        end = id_base + div + (1 if args.sub_shard < mod else 0)
        dataset = dataset.select(range(id_base, end))
        print(f"Using sub-shard {args.sub_shard} of {args.sub_num_shards}: rows [{id_base}, {end})")
        assert len(dataset) > 0, (
            f"sub-shard {args.sub_shard}/{args.sub_num_shards} is empty -- fewer dialogues than GPUs; "
            f"the job must cap its fan-out at the row count"
        )
    return dataset, id_base


def _unwrap_dialogue(dialogue):
    """A dict-wrapped dialogue becomes its first list value; anything else is returned as is."""
    if isinstance(dialogue, dict):
        for _v in dialogue.values():
            if isinstance(_v, list):
                dialogue = _v
                break
    return dialogue


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _export_hf(args, id_base, last_diag_id, keep_cols):
    """Collect the written dialogues ``id_base..last_diag_id`` into an HF dataset at ``--out_hf``."""
    print(f"Saving output in Hugging Face dataset format to {args.out_hf}...")

    def gen():
        """Yield one HF row per written dialogue; a missing ``metadata.json`` or speaker WAV raises."""
        for i in range(id_base, last_diag_id + 1):
            dialogue_dir = os.path.join(args.out_dir, f"dialogue_{i}")
            metadata_path = os.path.join(dialogue_dir, "metadata.json")
            if not os.path.exists(metadata_path):
                raise FileNotFoundError(f"metadata.json not found for dialogue {i}")
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            speaker_audio = {}
            for item in metadata:
                speaker = item["speaker"]
                if speaker in speaker_audio:
                    continue
                audio_path = os.path.join(dialogue_dir, f"{speaker}.wav")
                if not os.path.exists(audio_path):
                    raise FileNotFoundError(f"Audio file for speaker {speaker} not found in dialogue {i}")
                speaker_audio[speaker] = _audio_value(audio_path)
            row = {
                "id": f"{args.id_prefix}dialogue_{i}",
                "speaker_audio": {
                    "speaker": list(speaker_audio.keys()),
                    "audio": list(speaker_audio.values()),
                },
                "turns": {
                    "speaker": [turn["speaker"] for turn in metadata],
                    "start_time": [turn["start_time"] for turn in metadata],
                    "end_time": [turn["end_time"] for turn in metadata],
                    "text": [turn["text"] for turn in metadata],
                },
            }
            if keep_cols:
                pj = os.path.join(dialogue_dir, "passthrough.json")
                pt = _read_json(pj) if os.path.exists(pj) else {}
                for c in keep_cols:
                    v = pt.get(c)
                    row[c] = None if v is None else str(v)
            yield row

    export_features = dialogue_features
    if keep_cols:
        export_features = Features({**dialogue_features, **{c: Value("string") for c in keep_cols}})
    # a job-local generator cache, deleted after the save: without cache_dir the whole corpus stays behind in the
    # shared $HF_HOME/datasets/generator
    import shutil
    import tempfile

    if last_diag_id < id_base:  # nothing processed (--limit 0): an empty dataset (from_generator refuses 0 rows)
        empty = Dataset.from_dict({k: [] for k in export_features}, features=export_features)
        empty.save_to_disk(args.out_hf, num_shards=1)
        print(f"Dataset saved successfully to {args.out_hf} (no dialogues)!")
        return
    gen_cache = tempfile.mkdtemp(prefix="hf_gen_cache_", dir=os.getcwd())
    try:
        dataset = Dataset.from_generator(gen, features=export_features, cache_dir=gen_cache)
        dataset.save_to_disk(args.out_hf)
        del dataset
    finally:
        shutil.rmtree(gen_cache, ignore_errors=True)
    print(f"Dataset saved successfully to {args.out_hf}!")


def _arg_parser() -> argparse.ArgumentParser:
    """main()'s arguments except ``--legacy_per_utterance`` (main adds that one itself)."""
    parser = argparse.ArgumentParser(description="Run Chatterbox TTS Inference")
    parser.add_argument(
        "--in_jsonl",
        type=str,
        required=False,
        help="Path to input JSONL file. Input JSONL file is a line separated list of json arrays that contain "
             "dialogues",
    )
    parser.add_argument(
        "--limit",
        type=int,
        required=False,
        help="Limit the number of dialogues to process. Useful for testing.",
    )
    parser.add_argument(
        "--in_hf",
        type=str,
        required=False,
        help="Path to input in Hugging Face dataset format. If provided, will ignore --in_jsonl and read dialogues "
             "from the Hugging Face dataset",
    )
    parser.add_argument(
        "--in_hf_shard",
        type=int,
        required=False,
        help="If --in_hf is provided and the dataset is sharded, provide the shard index to read from. If not "
             "provided, will read from the first shard (index 0)",
    )
    parser.add_argument(
        "--in_hf_num_shards",
        type=int,
        required=False,
        help="If --in_hf is provided and the dataset is sharded, provide the total number of shards. If not provided, "
             "will assume the dataset is not sharded",
    )
    parser.add_argument(
        "--sub_shard",
        type=int,
        required=False,
        help="Per-GPU fan-out INSIDE the --in_hf_shard: this worker's index among --sub_num_shards. "
        "A contiguous slice, so dialogue ids, seeds and output row order are identical to a single worker's.",
    )
    parser.add_argument("--sub_num_shards", type=int, required=False)
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Directory to save output audio. Each line in the input text file will be saved as a directory that "
             "contains the audio channel for every speaker",
    )
    parser.add_argument(
        "--out_hf",
        type=str,
        required=False,
        help="Path to save output in Hugging Face dataset format. If not provided, will not save in Hugging Face "
             "format",
    )
    parser.add_argument(
        "--speaker_directory",
        type=str,
        required=True,
        help="Directory that contains reference audio for each speaker.",
    )
    parser.add_argument("--speaker_alias", type=str, default="{}", help="")
    parser.add_argument(
        "--keep_columns",
        nargs="*",
        default=None,
        help="Input columns to pass through to the output unchanged (e.g. RAG reference_text).",
    )
    parser.add_argument("--chunk", type=int, default=192, help="Dialogues per batched synthesis call (default path).")
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language id (de, zh, ...): synthesize with Chatterbox Multilingual V3 (batched only). Default: Turbo.",
    )
    parser.add_argument(
        "--id_prefix",
        type=str,
        default="",
        help="Prepended to every output id (ChatterboxInference.sharded(ids_at_source=True) passes shard_{s}_).",
    )
    return parser


# chatterbox inference gets its own venv, so we let the job execute this file directly
@torch.inference_mode()
def main():
    global SPEAKER_ALIAS

    try:
        importlib.import_module("torchcodec")
    except Exception:
        print("torchcodec could not be imported. If on slurm cluster, run ml load FFmpeg")
    importlib.import_module("torchcodec")  # fail-early check that FFmpeg + torchcodec load
    # fail early. If this fails, its likely that the user doesn't have ffmpeg installed, or its broken somehow.
    # use InstallFFmpeg job here

    parser = _arg_parser()
    parser.add_argument(
        "--legacy_per_utterance",
        action="store_true",
        help="Upstream model.generate one utterance at a time (~25x slower), with the Perth watermark. Only for "
        "reproducing an old corpus's exact path; the default batched path is chatterbox_fast.",
    )
    args = parser.parse_args()

    SPEAKER_ALIAS = json.loads(args.speaker_alias)
    keep_cols = args.keep_columns or []

    random.seed(42)  # For reproducibility

    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda"
    global LANGUAGE
    LANGUAGE = args.language.lower() if args.language else None
    if LANGUAGE:
        assert not args.legacy_per_utterance, "--legacy_per_utterance is Turbo only"
        model = chatterbox_fast_mtl.load_mtl(device, "v3")
    else:
        model = ChatterboxTurboTTS.from_pretrained(device=device)

    torch.set_float32_matmul_precision("high")
    if args.legacy_per_utterance:
        print("Synthesis path: legacy per-utterance model.generate", flush=True)
        torch._dynamo.config.capture_scalar_outputs = True
        model.t3.inference_turbo = torch.compile(model.t3.inference_turbo, dynamic=True)
    else:
        name = f"chatterbox_fast_mtl, Multilingual V3, language {LANGUAGE}" if LANGUAGE else "chatterbox_fast"
        print(f"Synthesis path: batched ({name}), {args.chunk} dialogues per call", flush=True)
        (chatterbox_fast_mtl if LANGUAGE else chatterbox_fast).speed_s3gen(model)
    cond_cache = {}
    batch = []  # (diag_id, dialogue, passthrough) waiting for the batched path

    def run_batch():
        process_dialogues_batched(model, batch, device, args.speaker_directory, args.out_dir, cond_cache)
        batch.clear()

    assert args.in_jsonl is not None or args.in_hf is not None, "Either --in_jsonl or --in_hf must be provided"
    assert not (args.in_jsonl is not None and args.in_hf is not None), (
        "Cannot provide both --in_jsonl and --in_hf. Please choose one."
    )

    last_diag_id = None  # None: nothing processed (the export then holds no dialogue, never a stale dialogue_0)
    id_base = 0  # first output id; the HF path moves it to its sub-shard's start (the jsonl path's export needs it too)
    if args.in_hf is not None:
        assert args.limit is None, (
            "Limiting number of dialogues is not supported when reading from Hugging Face dataset"
        )
        dataset, id_base = _select_hf_rows(args)
        total_dialogues = len(dataset)
        _write_progress(0, total_dialogues)
        for i, example in enumerate(dataset, start=id_base):
            print(f"Processing dialogue {i}...")
            dialogue = _unwrap_dialogue(json.loads(example["dialogue"]))
            passthrough = {c: example[c] for c in keep_cols if c in example}
            last_diag_id = i
            if args.legacy_per_utterance:
                process_dialogue(
                    model,
                    dialogue,
                    device,
                    args.speaker_directory,
                    silence_length_sampler,
                    args.out_dir,
                    i,
                    passthrough=passthrough,
                )
                _write_progress(i + 1 - id_base, total_dialogues)
                continue
            batch.append((i, dialogue, passthrough))
            if len(batch) >= args.chunk or i + 1 - id_base == total_dialogues:
                run_batch()
                _write_progress(i + 1 - id_base, total_dialogues)
    else:
        with open(args.in_jsonl, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if args.limit is not None and i >= args.limit:
                    print(f"Reached limit of {args.limit} dialogues. Stopping.")
                    break
                print(f"Processing dialogue {i}...")

                # each line is a json array that contains dialogues
                dialogue = json.loads(line)
                last_diag_id = i
                if args.legacy_per_utterance:
                    process_dialogue(
                        model,
                        dialogue,
                        device,
                        args.speaker_directory,
                        silence_length_sampler,
                        args.out_dir,
                        i,
                    )
                    continue
                batch.append((i, dialogue, None))
                if len(batch) >= args.chunk:
                    run_batch()
        if batch:
            run_batch()
    print("All dialogues processed successfully!")

    if args.out_hf is not None:
        _export_hf(args, id_base, id_base - 1 if last_diag_id is None else last_diag_id, keep_cols)


if __name__ == "__main__":
    main()

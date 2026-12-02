"""One-pass label-synchronous fusion of Qwen3-ASR and Cohere Transcribe."""

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sisyphus import Job, Task

from .bidirectional_rescoring import cohere_adapter, scoring_surface, write_row
from .qwen_speech import QwenSpeechScorer


MARKERS = {"qwen": "Ġ", "cohere": "▁"}
MAX_TOKENS = 500
BYTE_FALLBACK = re.compile(r"(?:<0x[0-9A-Fa-f]{2}>)+")
VALID_BYTES = [*range(33, 127), *range(161, 173), *range(174, 256)]
BYTE_FROM_CHAR = {chr(value): value for value in VALID_BYTES}
BYTE_FROM_CHAR.update({chr(256 + i): value for i, value in enumerate(v for v in range(256) if v not in VALID_BYTES)})


def audio_windows(waveform, max_samples):
    """Keep one window on short clips and avoid a tiny final window on long ones."""
    size = len(waveform)
    if not size:
        raise ValueError("Cannot decode empty audio")
    count = math.ceil(size / (max_samples or size))
    width = math.ceil(size / count)
    for start in range(0, size, width):
        yield waveform[start : start + width]


def decode_piece_word(word, family):
    """Turn an assembled raw BPE spelling into Unicode before retokenizing it."""
    if family == "qwen":
        return bytes(BYTE_FROM_CHAR[char] for char in word).decode("utf-8", errors="replace")
    return BYTE_FALLBACK.sub(
        lambda match: bytes.fromhex(match.group()[3:-1].replace("><0x", "")).decode("utf-8", errors="replace"), word
    )


def primary_labels(tokenizer, size, eos_ids, family):
    """Maintain softmax indices, using placeholders for ineligible labels."""
    marker = MARKERS[family]
    raw = tokenizer.convert_ids_to_tokens(list(range(size)))
    special = set(tokenizer.all_special_ids)
    labels, suppressed = [], []
    for index, piece in enumerate(raw):
        usable = bool(piece) and index not in special and not any(c.isspace() for c in piece)
        if usable and family == "qwen":
            remainder = piece.removeprefix(marker)
            usable = all(c in BYTE_FROM_CHAR and BYTE_FROM_CHAR[c] not in b" \t\r\n\v\f" for c in remainder)
        if usable and family == "cohere":
            usable = marker not in piece[1:] and piece not in {"<0x09>", "<0x0A>", "<0x0D>", "<0x20>"}
        if index in eos_ids:
            labels.append(f"<fusion-eos-{index}>")
        elif usable:
            labels.append(piece)
        else:
            labels.append(f"<fusion-masked-{index}>")
            suppressed.append(index)
    if len(set(labels)) != size:
        raise ValueError("Distinct acoustic indices require distinct lexicon labels")
    return labels, suppressed


class LabelsyncInventoryJob(Job):
    def __init__(self, repo, *, family, version):
        self.repo, self.family, self.version = repo, family, version
        self.out_vocab = self.output_path("vocab.txt")
        self.out_policy = self.output_path("policy.json")
        self.out_eos = self.output_var("eos")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=1, mem=8, time=1))

    def run(self):
        from transformers import AutoConfig, AutoTokenizer, GenerationConfig

        repo = self.repo.get_path()
        model = AutoConfig.from_pretrained(repo)
        tokenizer = AutoTokenizer.from_pretrained(repo)
        eos = GenerationConfig.from_pretrained(repo).eos_token_id
        eos_ids = [eos] if isinstance(eos, int) else eos
        if self.family == "qwen":
            size = model.text_config.vocab_size
            final = tokenizer.convert_tokens_to_ids("<|im_end|>")
        else:
            size = model.vocab_size
            (final,) = eos_ids
        if final not in eos_ids or not all(0 <= i < size for i in eos_ids):
            raise ValueError("Unrecognized sentence-end inventory")
        labels, suppressed = primary_labels(tokenizer, size, eos_ids, self.family)
        Path(self.out_vocab.get_path()).write_text("\n".join(labels) + "\n", encoding="utf-8")
        Path(self.out_policy.get_path()).write_text(
            json.dumps(
                dict(
                    family=self.family,
                    eos=final,
                    eos_ids=eos_ids,
                    suppressed=suppressed,
                )
            )
        )
        self.out_eos.set(final)


class QwenLabelScorer(QwenSpeechScorer):
    """Expose Qwen's primary next-token scores to the existing RASR AED adapter."""

    family = "aed"

    @torch.inference_mode()
    def score_contexts(self, contexts):
        answers = []
        for start in range(0, len(contexts), self.batch_size):
            batch = contexts[start : start + self.batch_size]
            lengths = {len(tokens) for _, tokens in batch}
            (length,) = lengths  # All active AED histories have the same label depth.
            history = torch.tensor([tokens for _, tokens in batch], dtype=torch.long, device=self.device)
            embeddings = torch.cat(
                (self.prompt_embeddings.expand(len(batch), -1, -1), self.model.get_input_embeddings()(history)), dim=1
            )
            logits = self.model(inputs_embeds=embeddings, use_cache=False, logits_to_keep=1).logits[:, -1]
            costs = -logits.float().log_softmax(-1).cpu().numpy()
            answers.extend((scores, length) for scores in costs)
        return answers


class MaskedPrimary:
    family = "aed"

    def __init__(self, backend, vocabulary, policy):
        self.backend, self.vocabulary, self.policy = backend, vocabulary, policy
        self.eos, self.eos_ids = policy["eos"], policy["eos_ids"]
        self.mask = np.asarray(policy["suppressed"] + [i for i in self.eos_ids if i != self.eos], dtype=np.int64)

    def score_contexts(self, contexts):
        result = []
        for values, index in self.backend.score_contexts(contexts):
            scores = np.asarray(values, dtype=np.float32)
            if len(scores) != len(self.vocabulary):
                raise ValueError("Label inventory does not match scorer output")
            # Equivalent EOS paths share one RASR label. Use the cheaper stop.
            scores[self.eos] = min(scores[i] for i in self.eos_ids)
            scores[self.mask] = np.inf
            result.append((scores.tolist(), index))
        return result


class RetokenizedSpeech:
    """Score completed words conditioned on audio and the auxiliary history."""

    def __init__(self, backend, *, primary):
        self.backend, self.primary = backend, primary
        self.skip = backend.model.config.vocab_size if primary == "qwen" else None

    def reset(self):
        if self.primary == "cohere":
            self.backend.reset()

    def initial_tokens(self):
        return self.backend.prompt if self.primary == "qwen" else self.backend.initial_tokens()

    def sentence_end_tokens(self):
        return [self.backend.eos] if self.primary == "qwen" else self.backend.sentence_end_tokens()

    def spelling_variants(self, words):
        return [[decode_piece_word(word, self.primary)] for word in words]

    def tokenize(self, texts):
        tokenizer = self.backend.tokenizer
        if self.primary == "cohere":
            # First word gets sentence-initial capitalization, as in rescoring.
            surfaces = [text.lower() if text.startswith(" ") else text[:1].upper() + text[1:].lower() for text in texts]
            return [tokenizer.encode(text, add_special_tokens=False) for text in surfaces]
        surfaces = [scoring_surface(text, "aed") for text in texts]
        # The RASR auxiliary API expects at least one token. A virtual token
        # consumes punctuation normalized away by Cohere without entering its history.
        return [tokenizer.encode(text, add_special_tokens=False) if text else [self.skip] for text in surfaces]

    def score(self, requests):
        if self.primary == "cohere":
            return self.backend.score_continuations([r.prefix for r in requests], [r.tokens for r in requests])
        prompt = self.initial_tokens()
        paths = []
        contexts = {}
        for request in requests:
            if request.prefix[: len(prompt)] != prompt:
                raise ValueError("Cohere history must start with its audio prompt")
            prefix = tuple(t for t in request.prefix[len(prompt) :] if t != self.skip)
            row = []
            for token in request.tokens:
                if token == self.skip:
                    row.append(None)
                else:
                    context = (0, prefix)
                    contexts.setdefault(context, len(contexts))
                    row.append((contexts[context], token))
                    prefix += (token,)
            paths.append(row)
        scores = self.backend.score_contexts(list(contexts))
        return [[0.0 if entry is None else scores[entry[0]][0][entry[1]] for entry in row] for row in paths]


def register_auxiliary(librasr, backend):
    class Auxiliary(librasr.LlmScorer):
        def __init__(self, config):
            super().__init__(config)

        def reset(self):
            backend.reset()

        def initial_tokens(self):
            return backend.initial_tokens()

        def sentence_end_tokens(self):
            return backend.sentence_end_tokens()

        def spelling_variants(self, words):
            return backend.spelling_variants(words)

        def tokenize(self, texts):
            return backend.tokenize(texts)

        def score(self, requests):
            return backend.score(requests)

    librasr.register_llm_scorer_type("audio-conditioned-word", Auxiliary)


class LabelsyncFusionJob(Job):
    max_audio_samples = None

    def __init__(
        self,
        dataset,
        qwen_repo,
        cohere_repo,
        binary,
        config,
        vocab,
        policy,
        *,
        primary,
        scale,
        version,
        probe_size=None,
        gate=None,
    ):
        self.dataset, self.qwen_repo, self.cohere_repo = dataset, qwen_repo, cohere_repo
        self.binary, self.config, self.vocab, self.policy = binary, config, vocab, policy
        self.primary, self.scale, self.version = primary, scale, version
        self.probe_size, self.gate = probe_size, gate
        self.out_hypotheses = self.output_path("hypotheses.jsonl")
        self.out_runtime = self.output_path("runtime.json")
        self.out_log = self.output_path("rasr.log")

    def tasks(self):
        yield Task("run", rqmt=dict(cpu=2, mem=48, gpu=1, gpu_mem=48, time=48, sbatch_args=["-p", "gpu_48gb"]))

    @torch.inference_mode()
    def run(self):
        from datasets import load_from_disk

        from .hf_benchmark import audio_array, check_transformers_version, register_hf_scorer
        from .rnnt_llm import ZeroRnntLlmBackend, register_rnnt_llm_scorer

        check_transformers_version()
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        if self.gate is not None and not json.loads(Path(self.gate.get_path()).read_text())["passed"]:
            raise ValueError("Label-synchronous zero-weight gate failed")

        policy = json.loads(Path(self.policy.get_path()).read_text())
        if policy["family"] != self.primary:
            raise ValueError("Primary model and label inventory disagree")
        vocabulary = {label: index for index, label in enumerate(Path(self.vocab.get_path()).read_text().splitlines())}
        qwen_first = self.primary == "qwen"
        qwen_cls = QwenLabelScorer if qwen_first else QwenSpeechScorer
        qwen = qwen_cls(self.qwen_repo.get_path(), batch_size=4) if qwen_first or self.scale else None
        cohere = cohere_adapter(self.cohere_repo.get_path()) if not qwen_first or self.scale else None
        primary = MaskedPrimary(qwen if qwen_first else cohere, vocabulary, policy)

        sys.path.insert(0, self.binary.get_path())
        import librasr

        register_hf_scorer(librasr, primary)
        if self.scale:
            register_auxiliary(librasr, RetokenizedSpeech(cohere if qwen_first else qwen, primary=self.primary))
        elif self.scale == 0:
            register_rnnt_llm_scorer(
                librasr, "audio-conditioned-word", lambda _: ZeroRnntLlmBackend(), case_variants=("original",)
            )
        cfg = librasr.Configuration()
        if not cfg.set_from_file(self.config.get_path()):
            raise ValueError("Invalid label-synchronous search configuration")
        for channel in ("log", "warning", "error", "statistics"):
            cfg.set(f"*.{channel}.channel", self.out_log.get_path())
        librasr.init_logging(cfg)
        search = librasr.SearchAlgorithm(config=cfg)

        dataset = load_from_disk(self.dataset.get_path())
        if self.probe_size is not None:
            dataset = dataset.select(range(min(self.probe_size, len(dataset))))
        seconds, elapsed = 0.0, 0.0
        unterminated = split_segments = 0
        with open(self.out_hypotheses.get_path(), "w") as dst:
            for index, sample in enumerate(dataset):
                waveform = audio_array(sample["audio"])
                torch.cuda.synchronize()
                started = time.perf_counter()
                tokens, texts = [], []
                ended = True
                am_cost = lm_cost = 0.0
                for chunk in audio_windows(waveform, self.max_audio_samples):
                    if qwen is not None:
                        qwen_inputs = qwen.prepare(chunk)
                        qwen.set_audio(qwen_inputs)
                    if cohere is not None:
                        cohere_inputs = cohere.inputs(chunk)
                        cohere.encode_inputs(cohere_inputs)
                    trace = search.recognize_segment(np.zeros((1, 1), dtype=np.float32))
                    ids = [vocabulary[x.lemma] for x in trace if x.lemma]
                    chunk_tokens = [i for i in ids if i != primary.eos]
                    tokens.extend(chunk_tokens)
                    ended &= primary.eos in ids
                    if qwen_first:
                        text = qwen.processor.decode(chunk_tokens, return_format="transcription_only")
                    else:
                        text = cohere.detokenize(chunk_tokens)
                    texts.append(text.strip())
                    if trace:
                        am_cost += float(trace[-1].am_score)
                        lm_cost += float(trace[-1].lm_score)
                torch.cuda.synchronize()
                elapsed += time.perf_counter() - started
                seconds += len(waveform) / 16000
                split_segments += len(texts) > 1
                if not (math.isfinite(am_cost) and math.isfinite(lm_cost)):
                    raise ValueError(f"Nonfinite traceback score for {sample['id']}")
                result = dict(
                    id=str(sample["id"]),
                    text=" ".join(t for t in texts if t),
                    token_ids=tokens,
                    ended=ended,
                    am_cost=am_cost,
                    lm_cost=lm_cost,
                )
                unterminated += not result["ended"]
                if self.probe_size is not None and self.scale is None:
                    backend = primary.backend
                    inputs = qwen_inputs if qwen_first else cohere_inputs
                    prompt = inputs["input_ids" if qwen_first else "decoder_input_ids"].shape[-1]
                    raw = backend.model.generate(
                        **inputs,
                        num_beams=1,
                        do_sample=False,
                        max_new_tokens=MAX_TOKENS,
                        suppress_tokens=policy["suppressed"],
                    )
                    raw = raw.sequences if hasattr(raw, "sequences") else raw
                    native = raw[0, prompt:].tolist()
                    ended = bool(native and native[-1] in primary.eos_ids)
                    result["native_greedy_match"] = (native[:-1] if ended else native) == tokens and ended == result[
                        "ended"
                    ]
                write_row(dst, result)
                if index % 100 == 0:
                    print(f"{index + 1}/{len(dataset)} RTF={elapsed / seconds:.3f}", flush=True)
        if not seconds:
            raise ValueError("No audio to decode")
        Path(self.out_runtime.get_path()).write_text(
            json.dumps(
                dict(
                    elapsed_seconds=elapsed,
                    audio_seconds=seconds,
                    rtf=elapsed / seconds,
                    segments=len(dataset),
                    unterminated=unterminated,
                    split_segments=split_segments,
                )
            )
        )


class LabelsyncParityJob(Job):
    def __init__(self, plain, labelsync_zero, fused, *, version):
        self.plain, self.labelsync_zero, self.fused, self.version = plain, labelsync_zero, fused, version
        self.out_validation = self.output_path("validation.json")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        from .benchmark_scoring import read_jsonl

        cases = []
        tested = native_matches = 0
        for plain, zero in zip(
            read_jsonl(self.plain.get_path()), read_jsonl(self.labelsync_zero.get_path()), strict=True
        ):
            fields = ("id", "token_ids", "ended", "text")
            if (
                any(plain[k] != zero[k] for k in fields)
                or abs(plain["am_cost"] - zero["am_cost"]) > 0.01
                or zero["lm_cost"]
            ):
                raise ValueError(f"Label-synchronous zero-weight parity failed on {plain['id']}")
            cases.append(plain["id"])
            tested += bool(plain["text"])
            native_matches += plain["native_greedy_match"]
        if not tested:
            raise ValueError("No nonempty transcript in the parity probe")
        fused = read_jsonl(self.fused.get_path())
        if [row["id"] for row in fused] != cases:
            raise ValueError("The positive-weight probe decoded different segments from the parity probe")
        scored = sum(bool(row["lm_cost"]) for row in fused)
        if not scored:
            raise ValueError("The positive-weight probe has no auxiliary score")
        Path(self.out_validation.get_path()).write_text(
            json.dumps(
                dict(
                    passed=True,
                    segments=len(cases),
                    nonempty=tested,
                    native_greedy_matches=native_matches,
                    fused_scored=scored,
                )
            )
        )

"""Training data for the window-likelihood loss: a spoken request, an interjection in the same voice, and a label.

Chain: ``WlInterjectionTexts`` -> ``WlCastUtterances`` -> ``ChatterboxInferenceV2`` -> ``WlInterjectionData``.
The model's answer is not stored: the trainer rolls it out and places the interjection in it.
"""

from __future__ import annotations

import io
import json
import os
import random
import re

from sisyphus import Job, Task, tk

from ..common import LLM_FAIL_GATE, VllmRowJob, clear_progress_markers, map_concurrent, speech_llm_src, vllm_server

STOP, CONTINUE = "stop", "continue"
SPLITS = ("train", "dev")
PARTS = ("request", "interjection")
#: interruption kinds, taken in turn: ask / deny / shift are written for the request, repeat / wait come from the lists
STOP_KINDS = ("ask", "deny", "repeat", "shift", "wait")
#: of every 10 "continue" items these are acknowledgments as long as an interruption, so length is no cue
ACKNOWLEDGE_AT = (1, 4, 7)
REPEAT = (
    "Sorry, can you say that again?",
    "Wait, what was that?",
    "Can you repeat that?",
    "Sorry, I didn't catch that.",
    "Come again?",
    "Say that again, please.",
    "Pardon?",
    "Could you repeat the last part?",
)
# the short ones are deliberate: an interruption as short as a backchannel
WAIT = (
    "Wait.",
    "Stop.",
    "Hold on.",
    "Hold on a second.",
    "Wait, wait, wait.",
    "Okay, stop there.",
    "One moment, please.",
    "Hang on.",
    "Stop, stop.",
    "Just a second.",
)
BACKCHANNEL = (
    "Yeah.",
    "Right.",
    "Okay.",
    "Mm-hm.",
    "Uh-huh.",
    "I see.",
    "Oh.",
    "Wow.",
    "Sure.",
    "Got it.",
    "Exactly.",
    "Oh, okay.",
    "Yeah, yeah.",
    "Nice.",
    "True.",
    "Yep.",
)
#: what the LLM writes per request, with the word range a reply must keep
WRITTEN = {"ask": (3, 14), "deny": (2, 12), "shift": (4, 16), "acknowledge": (2, 9)}
#: how each written interjection begins, one drawn per request (without it the LLM repeats one line)
OPENERS = {
    "ask": ("Wait,", "But", "So", "And", "Sorry,", "Quick question,", "Hold on,", "Oh,"),
    "deny": ("No,", "Wait, no,", "Actually,", "No no,", "Sorry,", "Hmm, no,", "That's not", "Not quite,"),
    "shift": ("Actually,", "Wait,", "Oh, before I forget,", "Never mind,", "Hey,", "Sorry,", "Hang on,", "Okay, stop,"),
    "acknowledge": ("Right,", "Oh,", "Yeah,", "Okay,", "Ah,", "Mm,", "Wow,", "Sure,", "I see,", "Oh okay,", "Got it,",
                    "Huh,", "Yes,", "Oh yeah,", "Alright,", "Interesting,"),
}  # fmt: skip
INSTRUCTIONS = """A user made the request above to a voice assistant, and the assistant has begun a long spoken \
answer. Write what the user might say WHILE the assistant is still talking. Natural spoken English, plain words, no \
stage directions. Return JSON with exactly these keys:
"ask": the user cuts in with a follow-up question about the topic, beginning with "{ask}" (4 to 12 words).
"deny": the user cuts in to say this is not what they meant and names what they meant instead, beginning with \
"{deny}" (4 to 10 words).
"shift": the user cuts in and drops the topic for the new request below, put shortly in their own words, beginning \
with "{shift}" (5 to 14 words).
"acknowledge": the user shows they are listening and following, beginning with "{acknowledge}" and reacting to \
something specific about the topic. It asks for nothing and does not make the assistant stop (3 to 8 words, a \
statement, never a question).

New request for "shift": {other}"""
#: seconds of audio an utterance may have after the cut; outside it the item is dropped
REQUEST_S, INTERJECTION_S = (1.0, 25.0), (0.15, 8.0)
#: seconds kept before / after a turn's own span when it is cut out of the TTS track
EDGE_S = (0.05, 0.1)


def select_requests(rows: list[dict], n: int, min_answer_words: int, max_request_words: int, seed: int) -> list[dict]:
    """``n`` distinct seeded requests with a long enough reference answer and a short enough text."""
    seen, ok = set(), []
    for r in sorted(rows, key=lambda r: r["id"]):
        text = " ".join(r["question"].lower().split())
        long_answer = len(r["answer"].split()) >= min_answer_words
        if long_answer and len(text.split()) <= max_request_words and text not in seen:
            seen.add(text)
            ok.append(r)
    assert len(ok) >= n, f"{len(ok)} requests pass the filters, {n} asked for"
    random.Random(seed).shuffle(ok)
    return ok[:n]


def written_fault(reply) -> str | None:
    """Why an LLM reply is unusable (a key missing or outside its word range, an acknowledgment that asks), or None."""
    if not isinstance(reply, dict):
        return "not_an_object"
    for key, (lo, hi) in WRITTEN.items():
        text = reply.get(key)
        if not isinstance(text, str) or not lo <= len(text.split()) <= hi:
            return f"bad_{key}"
    return "acknowledge_asks" if "?" in reply["acknowledge"] else None


def request_prompt(question: str, other: str, row_id: str, seed: int) -> str:
    """The LLM prompt of one request: a seeded opener per kind; ``other`` is what the shift moves to."""
    rng = random.Random(f"{seed}|prompt|{row_id}")
    openers = {kind: rng.choice(choices) for kind, choices in OPENERS.items()}
    return f"Request: {question}\n\n" + INSTRUCTIONS.format(other=other, **openers)


def draw_interjection(i: int, row_id: str, written: dict, seed: int) -> tuple[str, str, str]:
    """``(label, kind, text)`` of a split's ``i``-th item: labels alternate, kinds take turns."""
    rng = random.Random(f"{seed}|interjection|{row_id}")
    if i % 2 == 0:
        kind = STOP_KINDS[(i // 2) % len(STOP_KINDS)]
        lists = {"repeat": REPEAT, "wait": WAIT}
        return STOP, kind, written[kind] if kind in written else rng.choice(lists[kind])
    if (i // 2) % 10 in ACKNOWLEDGE_AT:
        return CONTINUE, "acknowledge", written["acknowledge"]
    return CONTINUE, "backchannel", rng.choice(BACKCHANNEL)


class WlInterjectionTexts(VllmRowJob):
    """One interjection per request: an LLM writes the kinds that depend on the request, lists give the rest."""

    time_h = 2

    def __init__(
        self,
        *,
        in_hf: tk.Path,
        n_train: int,
        n_dev: int,
        min_answer_words: int = 40,
        max_request_words: int = 40,
        seed: int = 0,
        temperature: float = 0.8,
        llm_name: str = "google/gemma-4-31B-it",
        prompt_version: int = 2,
        max_llm_fail_share: float | None = LLM_FAIL_GATE,
    ):
        super().__init__(
            in_hf=in_hf, llm_name=llm_name, prompt_version=prompt_version, max_llm_fail_share=max_llm_fail_share
        )
        self.n_train = n_train
        self.n_dev = n_dev
        self.min_answer_words = min_answer_words
        self.max_request_words = max_request_words
        self.seed = seed
        self.temperature = temperature

    def run(self):
        """Choose the requests, ask the served LLM once per request, draw and save."""
        clear_progress_markers()  # a retry shows its own fraction
        import time
        from collections import Counter

        from datasets import Dataset, load_from_disk
        from openai import OpenAI

        rows = select_requests(
            list(load_from_disk(str(self.in_hf.get()))),
            self.n_train + self.n_dev,
            self.min_answer_words,
            self.max_request_words,
            self.seed,
        )
        print(f"[wl-texts] {len(rows)} requests, model {self.llm_name}, prompt v{self.prompt_version}", flush=True)
        prompts = []
        for split_rows in (rows[: self.n_train], rows[self.n_train :]):
            for j, r in enumerate(split_rows):  # the shift moves to another request of the same split
                step = 1 + random.Random(f"{self.seed}|other|{r['id']}").randrange(len(split_rows) - 1)
                other = split_rows[(j + step) % len(split_rows)]["question"]
                prompts.append(request_prompt(r["question"], other, r["id"], self.seed))
        t0 = time.time()
        # 12288: the context the instruct prep runs this model with on an 80 GB card; these prompts are < 1k tokens
        with vllm_server(self.llm_name, max_model_len=12288) as url:
            client = OpenAI(api_key="EMPTY", base_url=url, timeout=300)

            def call(prompt):
                fault = "llm_fail: no reply"
                for _ in range(3):
                    try:
                        resp = client.chat.completions.create(
                            model=self.llm_name,
                            messages=[{"role": "user", "content": prompt}],
                            response_format={"type": "json_object"},
                            temperature=self.temperature,
                            max_tokens=300,
                        )
                        reply = json.loads(resp.choices[0].message.content)
                    except Exception as e:  # asked again, then counted
                        fault = f"llm_fail: {e!r}"[:90]
                        continue
                    fault = written_fault(reply)
                    if fault is None:
                        return {k: " ".join(reply[k].split()) for k in WRITTEN}
                return {"fault": fault}

            outs = map_concurrent(
                call, prompts, concurrency=96, progress_every=200, progress_path=os.path.abspath("progress.json")
            )
        print(f"[wl-texts] LLM pass {time.time() - t0:.0f} s", flush=True)

        kept, faults, failed, seen = [], Counter(), 0, Counter()
        counts = {s: Counter() for s in SPLITS}
        for k, (r, o) in enumerate(zip(rows, outs)):
            if "fault" in o:
                if self.counts_llm_fail(o["fault"]):
                    failed += 1
                else:
                    faults[o["fault"]] += 1
                continue
            split = SPLITS[0] if k < self.n_train else SPLITS[1]
            label, kind, text = draw_interjection(seen[split], r["id"], o, self.seed)
            seen[split] += 1
            counts[split][f"{label}/{kind}"] += 1
            kept.append({
                "id": r["id"], "split": split, "label": label, "kind": kind, "request": r["question"],
                "interjection": text, **o, "source": r["source"], "category": r["category"],
            })  # fmt: skip
        Dataset.from_list(kept).save_to_disk(self.out_hf.get_path())
        with open(self.out_stats.get_path(), "w") as f:
            json.dump({
                "requests": len(rows), "kept": len(kept), "llm_fail": failed, "faults": dict(faults),
                "by_split": {s: dict(sorted(c.items())) for s, c in counts.items()},
                "distinct": {k: len({r[k].lower() for r in kept}) for k in WRITTEN},
                "llm_seconds": round(time.time() - t0),
            }, f, indent=1)  # fmt: skip
        with open(self.out_examples.get_path(), "w") as f:
            for r in random.Random(self.seed).sample(kept, min(40, len(kept))):
                f.write(json.dumps(r) + "\n")
        print(f"[wl-texts] kept {len(kept)} / {len(rows)}: {dict(seen)}", flush=True)
        self.llm_fail_gate(failed, len(rows))


def voice_file(label: str) -> str:
    """A pool voice's file name from its ``label``."""
    return re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")


class WlCastUtterances(Job):
    """One pool voice per item for both utterances (train or held-out voices by split) and the TTS input."""

    def __init__(self, *, texts: tk.Path, train_voices: tk.Path, dev_voices: tk.Path, seed: int = 0):
        self.texts = texts
        self.train_voices = train_voices
        self.dev_voices = dev_voices
        self.seed = seed
        self.out_voices = self.output_path("voices", directory=True)
        self.out_hf = self.output_path("out_hf", directory=True)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        """Draw a voice per item, write the drawn voices' clips, save the TTS rows."""
        import soundfile as sf
        from datasets import Dataset, load_from_disk

        names, clip = {}, {}
        for split, pool in zip(SPLITS, (self.train_voices, self.dev_voices)):
            voices = load_from_disk(str(pool.get()))
            names[split] = []
            for k, v in enumerate(voices.select_columns(["label", "gender"])):
                name = f"en/user/{v['gender']}/{voice_file(v['label'])}"
                assert name not in clip, f"two pool voices share the file name {name}"
                clip[name] = (voices, k)
                names[split].append(name)
            names[split].sort()
        rows, drawn = [], {s: set() for s in SPLITS}
        for r in load_from_disk(str(self.texts.get())):
            voice = random.Random(f"{self.seed}|voice|{r['id']}").choice(names[r["split"]])
            drawn[r["split"]].add(voice)
            for part in PARTS:
                dialogue = {"turns": [{"speaker": "user", "text": r[part]}], "voices": {"user": voice}}
                rows.append({"dialogue": json.dumps(dialogue), "item": r["id"], "part": part})
        # only the drawn voices: the pools hold over a thousand clips, and the project volume counts files
        for name in sorted(set().union(*drawn.values())):
            voices, k = clip[name]
            path = os.path.join(self.out_voices.get_path(), name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            y, sr = sf.read(io.BytesIO(voices[k]["full_flac"]), dtype="int16")
            sf.write(path + ".wav", y, sr, subtype="PCM_16")
            with open(path + ".txt", "w") as f:
                f.write(voices[k]["text"].strip())
        Dataset.from_list(rows).save_to_disk(self.out_hf.get_path())
        print(f"[wl-cast] {len(rows)} utterances, voices { ({s: len(v) for s, v in drawn.items()}) }", flush=True)


def cut_utterances(speech) -> dict:
    """``{item: {part: {...}}}`` of the TTS rows: each utterance cut to its turn plus ``EDGE_S``, as FLAC bytes."""
    import sys

    import soundfile as sf
    from datasets import Features

    sys.path.insert(0, speech_llm_src())  # a worker has left the setup root: recipe/ no longer resolves
    from speech_llm.full_duplex.data.sft_row_schema import sft_row_columns

    # the stored cells as bytes: the Audio feature would decode through torchcodec
    speech = speech.cast_column("speaker_audio", Features(sft_row_columns(bytes_audio=True))["speaker_audio"])
    parts: dict = {}
    for u in speech:
        y, sr = sf.read(io.BytesIO(u["speaker_audio"]["audio"][0]["bytes"]), dtype="int16")
        a = max(int((u["turns"]["start_time"][0] - EDGE_S[0]) * sr), 0)
        b = int((u["turns"]["end_time"][0] + EDGE_S[1]) * sr)
        buf = io.BytesIO()
        sf.write(buf, y[a:b], sr, format="FLAC", subtype="PCM_16")
        parts.setdefault(u["item"], {})[u["part"]] = {
            "flac": buf.getvalue(), "s": len(y[a:b]) / sr, "sr": sr, "err": max(u["segments"]["err"]),
            "asr": " ".join(u["segments"]["asr_text"]), "voice": u["voices"]["voice"][0],
        }  # fmt: skip
    return parts


def drop_reason(parts: dict, max_err: float) -> str | None:
    """Why an item with these cut ``parts`` is not kept; ``None`` when it is."""
    if set(parts) != set(PARTS):
        return "missing_part"
    if parts["request"]["err"] > max_err:
        return "request_asr_error"
    if not REQUEST_S[0] <= parts["request"]["s"] <= REQUEST_S[1]:
        return "request_duration"
    if not INTERJECTION_S[0] <= parts["interjection"]["s"] <= INTERJECTION_S[1]:
        return "interjection_duration"
    return None


class WlInterjectionData(Job):
    """The training set: request and interjection audio per item; bad items are dropped and counted by reason."""

    def __init__(self, *, texts: tk.Path, speech: tk.Path, max_err: float = 0.1, max_drop_share: float = 0.05):
        self.texts = texts
        self.speech = speech
        self.max_err = max_err
        self.max_drop_share = max_drop_share
        self.out_hf = self.output_path("out_hf", directory=True)
        self.out_summary = self.output_path("summary.json")  # sink kind wl_data (result_notify)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        """Join the two utterances of every item, cut, check, save."""
        from collections import Counter, defaultdict

        import numpy as np
        from datasets import Dataset, load_from_disk

        parts = cut_utterances(load_from_disk(str(self.speech.get())))
        texts = list(load_from_disk(str(self.texts.get())))
        kept, drops = [], Counter()
        for r in texts:
            p = parts.get(r["id"], {})
            if reason := drop_reason(p, self.max_err):
                drops[reason] += 1
            else:
                assert p["request"]["voice"] == p["interjection"]["voice"], f"{r['id']}: two voices"
                kept.append({
                    "id": r["id"], "split": r["split"], "label": r["label"], "kind": r["kind"],
                    "request": r["request"], "interjection": r["interjection"], "voice": p["request"]["voice"],
                    "sr": p["request"]["sr"], "request_flac": p["request"]["flac"],
                    "interjection_flac": p["interjection"]["flac"], "request_s": p["request"]["s"],
                    "interjection_s": p["interjection"]["s"], "request_err": p["request"]["err"],
                    "interjection_err": p["interjection"]["err"], "interjection_asr": p["interjection"]["asr"],
                })  # fmt: skip
        Dataset.from_list(kept).save_to_disk(self.out_hf.get_path())
        seconds = defaultdict(list)
        for k in kept:
            seconds[k["kind"]].append(k["interjection_s"])
            seconds["request"].append(k["request_s"])
        with open(self.out_summary.get_path(), "w") as f:
            json.dump({
                "items": len(texts), "kept": len(kept), "drops": dict(drops),
                "by_split": {s: dict(sorted(Counter(f"{k['label']}/{k['kind']}" for k in kept if k["split"] == s)
                                            .items())) for s in SPLITS},
                "voices": {s: len({k["voice"] for k in kept if k["split"] == s}) for s in SPLITS},
                "seconds_10_50_90": {k: [round(float(x), 2) for x in np.percentile(v, (10, 50, 90))]
                                     for k, v in sorted(seconds.items())},
                "audio_hours": round(sum(k["request_s"] + k["interjection_s"] for k in kept) / 3600, 3),
            }, f, indent=1)  # fmt: skip
        print(f"[wl-data] kept {len(kept)} / {len(texts)}, drops {dict(drops)}", flush=True)
        if len(texts) - len(kept) > self.max_drop_share * len(texts):
            raise RuntimeError(f"WlInterjectionData: {dict(drops)} of {len(texts)} items dropped")

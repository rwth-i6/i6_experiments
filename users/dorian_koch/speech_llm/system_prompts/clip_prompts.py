"""``PoolClipPrompts``: one system prompt per benchmark clip, drawn from a split of a ``SystemPromptPool``, as the
``{clip key: prompt}`` file the offline drivers read (``--clip_prompts``). Built for the knowledge benchmark under
held-out pool prompts (prompts no training run draws: the ``heldout`` split shares no n-gram with ``train``,
``pool`` module docstring)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterator

from sisyphus import Job, Task, tk


def draw_index(seed: int, key: str, n: int) -> int:
    """The pool row of clip ``key``: a hash of the seed and the key alone, so a clip keeps its prompt whatever other
    clips the file holds."""
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), 16) % n


class PoolClipPrompts(Job):
    """Per clip (the ``index`` of each row of ``questions``) a prompt drawn uniformly from the ``split`` variants of
    ``prompts`` (``SystemPromptPool.out_prompts``), without the ones that forbid questions when ``exclude_forbidding``
    (the filter of MT v10's knowledge task, ``common.rl_spec.components.PromptPool``; read by the same ``load_pool``).

    :param prompts: the pool file.
    :param questions: JSONL rows with an ``index`` (the clip key: the clip wav's stem).
    :param split: ``heldout`` or ``train``.
    :param exclude_forbidding: drop the variants labelled ``forbids_questions``.
    :param seed: the draw's seed.
    """

    def __init__(
        self, *, prompts: tk.Path, questions: tk.Path, split: str = "heldout", exclude_forbidding: bool = True,
        seed: int = 0,
    ):  # fmt: skip
        assert split in ("heldout", "train"), split
        self.prompts, self.questions = prompts, questions
        self.split, self.exclude_forbidding, self.seed = split, bool(exclude_forbidding), int(seed)
        self.out_prompts = self.output_path("prompts.json")
        self.out_stats = self.output_path("stats.json")

    def tasks(self) -> Iterator[Task]:
        yield Task("run", mini_task=True)

    def run(self) -> None:
        import sys

        from ..common import speech_llm_src

        # a worker resolves recipe imports relative to its cwd (the job dir): ``speech_llm`` is not importable there
        sys.path.insert(0, speech_llm_src())
        from speech_llm.full_duplex.common.rl.data.system_prompts import load_pool

        texts = load_pool(self.prompts.get_path(), split=self.split, exclude_forbidding=self.exclude_forbidding)
        with open(self.questions.get_path()) as f:
            keys = [str(json.loads(line)["index"]) for line in f if line.strip()]
        if len(set(keys)) != len(keys):
            raise RuntimeError(f"{self.questions}: duplicate clip keys")
        out = {k: texts[draw_index(self.seed, k, len(texts))] for k in keys}
        Path(self.out_prompts.get_path()).write_text(json.dumps(out, indent=1))
        uses = Counter(out.values())
        stats = {"clips": len(out), "pool_variants": len(texts), "distinct_prompts": len(uses),
                 "max_uses_of_one_prompt": max(uses.values()), "split": self.split,
                 "exclude_forbidding": self.exclude_forbidding, "seed": self.seed}  # fmt: skip
        Path(self.out_stats.get_path()).write_text(json.dumps(stats, indent=1))
        print(f"[pool_clip_prompts] {stats}", flush=True)

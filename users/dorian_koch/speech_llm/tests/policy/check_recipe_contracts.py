"""Recipe boundary checks. Run with the setup venv, without loading the graph."""

import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

# ruff: noqa: E402
os.environ.setdefault("CUDA_HOME", "/usr")
sys.path[:0] = ["recipe", "recipe/sisyphus"]

from speech_llm.full_duplex.common.rl_spec.components import KnowledgeQuestions, WebChannel
from speech_llm.full_duplex.sis_recipe.doriank import arm_policy as ap, benchmarks, rl_init, run_names
from speech_llm.full_duplex.sis_recipe.doriank import synthetic_train_data as entry
from speech_llm.full_duplex.sis_recipe.doriank.tracks.data import track_sft_data as data
from speech_llm.full_duplex.sis_recipe.doriank.tracks.persona import track_persona as persona
from speech_llm.full_duplex.sis_recipe.doriank.tracks.persona import track_persona_knowledge as knowledge
from speech_llm.full_duplex.sis_recipe.doriank.tracks.rl import track_rl_v2 as rl


class RecipeChecks(unittest.TestCase):
    def test_policy_whitespace(self):
        claims = dict.fromkeys(ap.CURRENT, "opt-out: unrelated to this test")
        task = NS(source=KnowledgeQuestions(questions="q", audio="a"), rollout=NS())
        job = NS(card={"inherits": claims}, tasks_=[task])
        for space in ("", " "):
            claims["knowledge"] = ap.CURRENT["knowledge"] + space
            self.assertTrue(ap.arm_errors("test", job))

    def test_audio(self):
        task = NS(source=KnowledgeQuestions(questions="q", audio="a"), rollout=NS(user_channel=WebChannel()))
        self.assertFalse(ap.observed(NS(tasks_=[task]))["audio"])

    def test_sft(self):
        from speech_llm.full_duplex.common.rl_spec.lower import web_dict

        web = web_dict(WebChannel(**rl.RL_MT_V9_WEB_PRESET, noise_pool="pool"))
        job = type("SpeechFinetune", (), {"hparams": {"user_web": web}})()
        self.assertTrue(ap.observed(job)["audio"])
        job.hparams["user_web"] = {}
        self.assertFalse(ap.observed(job)["audio"])

    def test_exemptions(self):
        job = type("RLFinetuneV2", (), {"job_id": lambda self: "RLFinetuneV2.new"})()
        for name in ("rl_grpo_new_run", "new_nonsmoke", "moshi_train_new", "moshi_train_a16_kl2"):
            self.assertTrue(run_names.needs_name(job, name), name)
        self.assertTrue(ap.arm_errors("MT v9", job))

    def test_shard_tail(self):
        corpus = NS(pool=NS(out_dir="v"), cells={}, report=NS(out_summary="report"))
        for size, limit, rows, complete in (
            (1, 1, 1, True),
            (12000, 12, 12000, True),
            (12001, 12, 12000, False),
            (12001, 13, 12001, True),
        ):
            with (
                self.subTest(size=size, limit=limit),
                patch.dict(data.SFT_FULL, cell_seeds=size),
                patch.object(data, "SFT_FULL_SHARDS", limit),
                patch.object(data, "sft_corpus", return_value=corpus) as build,
                patch.object(data.tk, "register_output") as link,
            ):
                data._register_full()
                self.assertEqual(build.call_args.args[0]["cell_seeds"], rows)
                self.assertEqual(any(c.args[1] == "report" for c in link.call_args_list), complete)

    def test_template_identity(self):
        rows = knowledge.V6_TEMPLATE_ROWS
        tts = {name: object() for name in rows}
        mix = [(NS(creator=NS(in_hf=tts[name])), rows[name] / sum(rows.values())) for name in sorted(rows)]
        a, b = [sorted(rows).index(name) for name in ("casual_brief", "qa_direct")]
        mix[a], mix[b] = mix[b], mix[a]
        with (
            patch.object(knowledge, "KnowledgeDialogueCodes", side_effect=AssertionError("too late")),
            patch.object(knowledge, "moshi_family_venv"),
            self.assertRaisesRegex(ValueError, "casual_brief"),
        ):
            knowledge.register_persona_knowledge_mix(
                None, {}, {}, triviaqa_mix_v6=mix, speakers_dir=None, loudness_norm={}, triviaqa_mix_v6_tts=tts
            )

    def test_podcast_flags(self):
        for module, flag in (
            (entry, "PODCAST_FULL"),
            (entry, "PODCAST_INGEST_VERIFIED"),
            (persona, "P4_RELEASE_TRAIN"),
        ):
            with (
                self.subTest(flag=flag),
                patch.object(module, flag, False),
                patch.object(entry, "_declare_podcast_corpora", side_effect=AssertionError("too late")),
                self.assertRaisesRegex(ValueError, flag),
            ):
                entry.py()

    def test_private_tag_collision(self):
        from speech_llm.full_duplex.sis_recipe.doriank.tracks.persona import track_persona_ab2h as groups

        kwargs = {"data": None, "n": 1, "level": "minimal", "a": ("a", None), "b": ("b", None)}
        jobs = [NS(out_dir="first"), NS(out_dir="second")]
        with (
            patch.object(persona, "persona_selfplay", return_value=NS(out_dir="sp")),
            patch.object(persona, "SelfPlayTranscribe", side_effect=jobs),
            patch.object(persona.tk, "register_output"),
            patch.object(persona, "moshi_family_venv"),
            patch.object(persona, "whisper_venv"),
        ):
            groups._take_selfplay("test_duplicate", kwargs)
            self.assertNotIn("test_duplicate", persona._SELFPLAY_ASR)
            with self.assertRaisesRegex(ValueError, "test_duplicate"):
                groups._take_selfplay("test_duplicate", kwargs)

    def test_missing_drift_inputs(self):
        with patch.object(rl, "RL_OPENYAP_DRIFT", True), self.assertRaisesRegex(ValueError, "RL_OPENYAP_DRIFT"):
            rl.register_openyap_drift({})

    def test_duplicate_runs(self):
        job = object()
        batch = {"control": job}
        self.assertEqual(run_names.merge_runs(batch, batch), batch)
        with self.assertRaisesRegex(ValueError, "control"):
            run_names.merge_runs(batch, {"control": object()})

    def test_unknown_family(self):
        with self.assertRaises(ValueError):
            rl_init.family_of(NS(model=object()))

    def test_unknown_mtr(self):
        with patch.object(benchmarks, "mtr_benchmark_py") as build, self.assertRaises(ValueError):
            benchmarks.mtr_all_dims(backend_name="test", speech_backend="test", dims=["saftey"])
        build.assert_not_called()


if __name__ == "__main__":
    unittest.main()

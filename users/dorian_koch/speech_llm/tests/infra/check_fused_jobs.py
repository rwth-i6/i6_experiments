"""Guard: ``FusedJobs`` / ``@fuse_jobs``, ``collapse_sharded_inference``, and ``common.vllm_server_pool`` (CPU, < 3 s).

Verifies:
  1. Chains + diamond/parallel DAGs fused into one ``FusedJobs`` with remapped ``tk.sis_graph.targets``
     (without patching ``tk.register_output``), ``FusedJobProxy``, and rebound absorbed-job attributes.
  2. ``join_right`` sub-paths remapped in return values, registered targets, AND excluded jobs, plus
     ``InternalRef`` resolution inside ``Task.args``.
  3. Pickle roundtrip of ``FusedJobs`` (zero live inner ``Job`` objects serialized).
  4. Already-finished pass-through, hash sensitivity to state/tasks vs hash neutrality on ``rqmt``/``label``,
     external-list redirect, runtime standalone adoption, and ``result_notify`` real-kind preservation.
  5. Branch-isolated exception handling (``FusedJobsError``), atomic per-slot commit, and resume-after-fix.
  6. Clean ``SIGTERM`` interruption (``FusedJobInterrupted``) and resume.
  7. Per-slot ``$TMPDIR`` and ``cwd`` isolation while pooled vLLM inherits outer ``$TMPDIR``.
  8. ``collapse_sharded_inference`` collapsing 3 sharded ``SpeechInference`` + ``MergeMoshiOutputsViaSymlinks``
     into 1 unsharded ``SpeechInference`` with scaled walltime, and default ``collapse_shards=False`` safety.
  9. End-to-end ``FusedJobs(runtime_hooks=(common.vllm_server_pool,))`` reusing a live server for adjacent
     matching vLLM slots, tearing down BEFORE an intervening GPU slot, and tearing down on post-server failure.
  10. Affinity ordering (CPU -> model -> ASR -> vLLM grouped by judge model) and ``VoiceBenchScore`` key.
  11. Stable membership: a member of a set-up bundle whose standalone dir finishes later (run by hand) stays in the
      bundle (same hash, its slot adopted, not rerun); a job finished before any bundle stays outside.

CAN FAIL (``--mutant``): ``no_member_check`` (a hand-finished member drops out, the bundle re-hashes),
``no_setup_record`` (setting up a bundle records no members), ``global_marker`` (any bundle's record keeps a finished
job, so another bundle's capture pulls it into this one), ``any_scope`` (records of other scopes match: an overlapping
bundle's record wins), ``stale_record`` (a deleted bundle's record still keeps a finished job),
``overwrite_record`` (a second scope forming the same bundle, or a second writer, replaces the first scope's
record: one shared file), ``no_before_skip``
(a later scope of one load re-captures earlier jobs and re-forms their bundle).
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import copy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path as FsPath
import pickle
import signal
import shutil
import tempfile
import time
from unittest import mock

from sisyphus import Job, Task, gs, tk
import sisyphus.job as _sis_job

from i6_experiments.users.dorian_koch.misc import fused_jobs as fused_jobs_mod
from i6_experiments.users.dorian_koch.speech_llm.tests._guardlib import source_mutant
from i6_experiments.users.dorian_koch.speech_llm.workers import worker_io
from i6_experiments.users.dorian_koch.misc.fused_jobs import (
    FusedJobInterrupted,
    FusedJobProxy,
    FusedJobs,
    FusedJobsError,
    SubJobSpec,
    exclude_from_fusion,
    fuse_jobs,
)
from i6_experiments.users.dorian_koch.speech_llm import common, result_notify
from i6_experiments.users.dorian_koch.speech_llm.knowledge_benchmark import (
    MergeMoshiOutputsViaSymlinks,
    WhisperTranscription,
)
from i6_experiments.users.dorian_koch.speech_llm.lib import fused_evals
from i6_experiments.users.dorian_koch.speech_llm.lib.fused_evals import (
    batch_ready_leaf_evals,
    fuse_checkpoint_evals,
    fused_scope,
    speech_llm_phase_order,
    speech_llm_resource_key,
)
from i6_experiments.users.dorian_koch.speech_llm.speech_inference import SpeechInference

_CALL_COUNTS: dict[str, int] = {}
_EXEC_ORDER: list[str] = []
_FAIL_TAGS: set[str] = set()
_SIGTERM_TAG: str | None = None


class _DummyProduce(Job):
    def __init__(self, tag: str, payload: str = "ok", *, gpu: int = 1, time_h: float = 0.5):
        self.tag = tag
        self.payload = payload
        self.out_file = self.output_path("val.txt")
        self.out_dir = self.output_path("sub_dir", directory=True)
        self.rqmt = {"gpu": gpu, "cpu": 2, "mem": 8, "time": time_h}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        _CALL_COUNTS[self.tag] = _CALL_COUNTS.get(self.tag, 0) + 1
        _EXEC_ORDER.append(self.tag)
        FsPath("local_scratch.txt").write_text(self.tag, encoding="utf-8")
        # Verify os.environ changes do not leak across slots
        assert "FUSED_ENV_LEAK_PROBE" not in os.environ, "os.environ leaked from previous slot"
        os.environ["FUSED_ENV_LEAK_PROBE"] = self.tag
        tmp = os.environ.get("TMPDIR")
        if tmp:
            p = FsPath(tmp) / "probe.txt"
            assert not p.exists(), f"TMPDIR collision for {self.tag}: {p}"
            p.write_text(self.tag, encoding="utf-8")
        if self.tag in _FAIL_TAGS:
            raise RuntimeError(f"boom:{self.tag}")
        FsPath(self.out_file.get_path()).write_text(f"{self.tag}:{self.payload}", encoding="utf-8")
        (FsPath(self.out_dir.get_path()) / "item.txt").write_text(self.payload, encoding="utf-8")
        if _SIGTERM_TAG == self.tag:
            os.kill(os.getpid(), signal.SIGTERM)


class _DummyConsume(Job):
    def __init__(self, tag: str, in_paths: list[tk.Path], *, time_h: float = 0.25):
        self.tag = tag
        self.in_paths = list(in_paths)
        self.out_summary = self.output_path("summary.json")
        self.rqmt = {"gpu": 1, "cpu": 4, "mem": 16, "time": time_h}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        _CALL_COUNTS[self.tag] = _CALL_COUNTS.get(self.tag, 0) + 1
        _EXEC_ORDER.append(self.tag)
        if self.tag in _FAIL_TAGS:
            raise RuntimeError(f"boom:{self.tag}")
        vals = [FsPath(p.get_path()).read_text(encoding="utf-8").strip() for p in self.in_paths]
        FsPath(self.out_summary.get_path()).write_text(json.dumps({"tag": self.tag, "inputs": vals}), encoding="utf-8")


class _DummyTaskArgConsume(Job):
    """Job passing an internal ``tk.Path`` via ``Task(..., args=[...])`` to verify arg hydration."""

    def __init__(self, tag: str, in_path: tk.Path):
        self.tag = tag
        self.in_path = in_path
        self.out_file = self.output_path("out.txt")

    def tasks(self):
        yield Task("run", args=[[self.in_path]], mini_task=True)

    def run(self, p: tk.Path):
        FsPath(self.out_file.get_path()).write_text(FsPath(p.get_path()).read_text(encoding="utf-8"), encoding="utf-8")


class _DummyVllmJob(Job):
    """Minimal job calling ``common.vllm_server`` to test end-to-end pool integration inside ``FusedJobs``."""

    def __init__(self, tag: str, llm_name: str, deps: list[tk.Path] = (), *, fail_after_server: bool = False):
        self.tag = tag
        self.llm_name = llm_name
        self.deps = list(deps)
        self.fail_after_server = fail_after_server
        self.out_file = self.output_path("out.txt")
        self.rqmt = {"gpu": 1, "cpu": 2, "mem": 8, "time": 0.5}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        _EXEC_ORDER.append(self.tag)
        with common.vllm_server(self.llm_name) as url:
            FsPath(self.out_file.get_path()).write_text(f"{self.tag}:{url}", encoding="utf-8")
        if self.fail_after_server:
            raise RuntimeError(f"post_vllm_fail:{self.tag}")


def _setup_job_dirs(job: FusedJobs) -> None:
    os.makedirs(job._sis_path(gs.JOB_WORK_DIR, abspath=True), exist_ok=True)
    os.makedirs(job._sis_path(gs.JOB_OUTPUT, abspath=True), exist_ok=True)
    for d in job._sis_output_dirs:
        os.makedirs(d.get_path(), exist_ok=True)


def _reset_state() -> None:
    _CALL_COUNTS.clear()
    _EXEC_ORDER.clear()
    _FAIL_TAGS.clear()
    global _SIGTERM_TAG
    _SIGTERM_TAG = None


def test_chain_diamond_join_right_task_args_and_isolation(base_dir: str) -> None:
    _reset_state()
    registry: dict[str, Job] = {}
    before_targets = set(tk.sis_graph.targets)
    orig_reg_fn = tk.register_output

    @fuse_jobs(label="diamond_test", min_time_h=0.5)
    def build():
        assert tk.register_output is orig_reg_fn
        a = _DummyProduce("a", "alpha", time_h=0.5)
        b = _DummyProduce("b", "beta", time_h=0.5)
        c = _DummyConsume("c", [a.out_file, b.out_file], time_h=0.25)
        d = _DummyTaskArgConsume("d_args", a.out_file)
        registry["c"] = c
        tk.register_output("test/c_summary", c.out_summary)
        tk.register_output("test/a_joined", a.out_dir.join_right("item.txt"))
        return {
            "a": a,
            "c": c,
            "d_out": d.out_file,
            "c_path": c.out_summary,
            "a_joined": a.out_dir.join_right("item.txt"),
        }

    res = build()
    new_targets = list(tk.sis_graph.targets - before_targets)
    assert isinstance(res["c"], FusedJobProxy)
    fused = res["c"].fused_job
    assert isinstance(fused, FusedJobs) and len(fused.specs) == 4
    assert all(isinstance(s, SubJobSpec) for s in fused.specs)
    assert res["c_path"].creator is fused
    assert res["a_joined"].creator is fused and res["a_joined"].path.endswith("/sub_dir/item.txt")
    assert res["c"].out_summary.creator is fused and registry["c"].out_summary.creator is fused
    assert len(new_targets) == 2 and all(p.creator is fused for t in new_targets for p in t.required_full_list)
    assert fused.rqmt["gpu"] == 1 and fused.rqmt["cpu"] == 4 and fused.rqmt["mem"] == 16
    assert abs(fused.rqmt["time"] - 1.25) < 1e-6

    unpickled = pickle.loads(pickle.dumps(fused))
    assert isinstance(unpickled, FusedJobs) and len(unpickled.specs) == 4

    tmp_root = os.path.join(base_dir, "node_tmp")
    os.makedirs(tmp_root, exist_ok=True)
    orig_tmp = os.environ.get("TMPDIR")
    os.environ["TMPDIR"] = tmp_root
    try:
        _setup_job_dirs(unpickled)
        unpickled.run()
    finally:
        if orig_tmp is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = orig_tmp

    assert os.listdir(tmp_root) == [], f"leaked TMPDIR subdirs: {os.listdir(tmp_root)}"
    data = json.loads(FsPath(res["c_path"].get_path()).read_text(encoding="utf-8"))
    assert data == {"tag": "c", "inputs": ["a:alpha", "b:beta"]}, data
    assert FsPath(res["a_joined"].get_path()).read_text(encoding="utf-8") == "alpha"
    assert FsPath(res["d_out"].get_path()).read_text(encoding="utf-8") == "a:alpha"
    assert unpickled.completed_fraction() == 1.0
    print("[ok] 1-3 & 7: chain/diamond, join_right, Task.args InternalRef, no tk patch, pickle, TMPDIR isolation")


def test_branch_isolated_error_and_resume() -> None:
    _reset_state()
    _FAIL_TAGS.add("bad1")

    with fuse_jobs(label="err_resume", continue_on_error=True) as ctx:
        g1 = _DummyProduce("good1", "ok1")
        g2 = _DummyConsume("good2", [g1.out_file])
        b1 = _DummyProduce("bad1", "ok_bad")
        b2 = _DummyConsume("bad2", [b1.out_file])

    fused = ctx.fused_job
    assert fused is not None
    _setup_job_dirs(fused)

    try:
        fused.run()
        raise AssertionError("expected FusedJobsError")
    except FusedJobsError as err:
        assert len(err.succeeded) == 2 and len(err.failed) == 1 and len(err.skipped) == 1

    assert _CALL_COUNTS == {"good1": 1, "good2": 1, "bad1": 1}, _CALL_COUNTS
    bad_slot = next(s.slot for s in fused.specs if s.state.get("tag") == "bad1")
    assert os.path.isfile(fused._fail_marker(bad_slot))

    _FAIL_TAGS.clear()
    fused.run()
    assert _CALL_COUNTS == {"good1": 1, "good2": 1, "bad1": 2, "bad2": 1}, _CALL_COUNTS
    g2_out = json.loads(FsPath(ctx.remap(g2.out_summary).get_path()).read_text(encoding="utf-8"))
    b2_out = json.loads(FsPath(ctx.remap(b2.out_summary).get_path()).read_text(encoding="utf-8"))
    assert g2_out["inputs"] == ["good1:ok1"] and b2_out["inputs"] == ["bad1:ok_bad"]
    print("[ok] 5: branch-isolated error handling & atomic per-slot resume")


def test_sigterm_interrupt_and_resume() -> None:
    _reset_state()
    global _SIGTERM_TAG
    _SIGTERM_TAG = "sig1"

    with fuse_jobs(label="sig_test") as ctx:
        s1 = _DummyProduce("sig1", "v1")
        s2 = _DummyConsume("sig2", [s1.out_file])

    fused = ctx.fused_job
    assert fused is not None
    _setup_job_dirs(fused)
    try:
        fused.run()
        raise AssertionError("expected FusedJobInterrupted")
    except FusedJobInterrupted:
        pass
    assert _CALL_COUNTS == {"sig1": 1}, _CALL_COUNTS
    assert abs((fused.completed_fraction() or 0.0) - 0.5) < 1e-6

    _SIGTERM_TAG = None
    fused.run()
    assert _CALL_COUNTS == {"sig1": 1, "sig2": 1}, _CALL_COUNTS
    out = json.loads(FsPath(ctx.remap(s2.out_summary).get_path()).read_text(encoding="utf-8"))
    assert out["inputs"] == ["sig1:v1"]
    print("[ok] 6: SIGTERM clean interruption and resume")


def test_passthrough_hashing_notify_and_adoption() -> None:
    _reset_state()
    pre = _DummyProduce("pre_finished", "cached")
    os.makedirs(pre._sis_path(gs.JOB_OUTPUT, abspath=True), exist_ok=True)
    os.makedirs(pre._sis_path(gs.JOB_WORK_DIR, abspath=True), exist_ok=True)
    FsPath(pre.out_file.get_path()).write_text("pre_finished:cached", encoding="utf-8")
    os.makedirs(pre.out_dir.get_path(), exist_ok=True)
    (FsPath(pre._sis_path(abspath=True)) / "finished").write_text("", encoding="utf-8")
    pre._sis_is_finished = True

    # Default min_jobs=2 leaves a single-job leaf standalone
    with fuse_jobs(label="single_leaf_skip") as ctx_skip:
        _DummyConsume("single_leaf", [pre.out_file])
    assert ctx_skip.fused_job is None

    # Nested fuse_jobs scopes pass through transparently to the outermost scope
    with fuse_jobs(label="outer_nest") as ctx_outer:
        n1 = _DummyProduce("nest1", "v1")
        with fuse_jobs(label="inner_nest") as ctx_inner:
            _DummyConsume("nest2", [n1.out_file])
    assert ctx_inner.fused_job is None and ctx_outer.fused_job is not None and len(ctx_outer.fused_job.specs) == 2

    # fused_scope(False, ...) recursively suppresses inner fused_scope(True, ...)
    with fused_scope(False, "outer_off"), fused_scope(True, "inner_on") as ctx_suppressed:
        o1 = _DummyProduce("off1", "v1")
        o2 = _DummyConsume("off2", [o1.out_file])
    assert ctx_suppressed.fused_job is None and o2.out_summary.creator is o2

    with fuse_jobs(label="pass_test_a", min_time_h=0.5, min_jobs=1) as ctx_a:
        post = _DummyConsume("post_after_pre", [pre.out_file])

    fused_a = ctx_a.fused_job
    assert fused_a is not None and len(fused_a.specs) == 1
    assert any(p.creator is pre for p in fused_a.external_inputs)
    # source_class_for resolves real inner class name for result_notify
    assert result_notify._creator_class_name(ctx_a.remap(post.out_summary)) == "_DummyConsume"

    fused_b = FusedJobs(
        specs=fused_a.specs,
        external_inputs=fused_a.external_inputs,
        rqmt={"gpu": 1, "cpu": 8, "mem": 64, "time": 9.0},
        label="totally_different_label",
        continue_on_error=False,
    )
    assert fused_a._sis_id() == fused_b._sis_id()

    # Multi-arg Task walltime scales with len(args)
    class _MultiArg(Job):
        def __init__(self):
            self.out = self.output_path("o.txt")

        def tasks(self):
            yield Task("run", args=[1, 2, 3], rqmt={"gpu": 1, "cpu": 2, "mem": 8, "time": 0.5})

    with fuse_jobs(label="multi_arg_rqmt", min_jobs=1) as ctx_ma:
        _MultiArg()
    assert ctx_ma.fused_job is not None and abs(ctx_ma.fused_job.rqmt["time"] - 1.5) < 1e-6

    s0 = fused_a.specs[0]
    mutated = SubJobSpec(
        slot=s0.slot,
        cls_module=s0.cls_module,
        cls_name=s0.cls_name,
        orig_sis_id=s0.orig_sis_id,
        state={**s0.state, "tag": "mutated_payload"},
        deps=s0.deps,
        outputs=s0.outputs,
        tasks=s0.tasks,
        resource_key=s0.resource_key,
        adoptable=s0.adoptable,
    )
    fused_mut = FusedJobs(specs=[mutated], external_inputs=fused_a.external_inputs, rqmt=fused_a.rqmt)
    assert fused_mut._sis_id() != fused_a._sis_id(), "hash must cover executable state (with adoptable unchanged)"

    _setup_job_dirs(fused_a)
    fused_a.run()
    out = json.loads(FsPath(ctx_a.remap(post.out_summary).get_path()).read_text(encoding="utf-8"))
    assert out["inputs"] == ["pre_finished:cached"]

    deferred_group: list[tk.Path] = []

    class _ExcludedSink(Job):
        def __init__(self, p: tk.Path, extra_only: tk.Path):
            self.p = p
            self.add_input(extra_only)
            self.out_digest = self.output_path("digest.json")

        def tasks(self):
            yield Task("run", mini_task=True)

    with fuse_jobs(label="deferred_ref_test", exclude=(_ExcludedSink,), min_jobs=1) as ctx_d:
        prod = _DummyProduce("ext_ref_prod", "hello")
        deferred_group.append(prod.out_file)
        sink = _ExcludedSink(prod.out_dir.join_right("item.txt"), prod.out_dir.join_right("extra_only.txt"))
    assert deferred_group[0].creator is ctx_d.fused_job
    assert sink.p.creator is ctx_d.fused_job and sink.p in sink._sis_inputs
    assert len(sink._sis_inputs) == 2 and all(p.creator is ctx_d.fused_job for p in sink._sis_inputs)

    # Pass mutating upstream A marks A AND transitive downstream B adoptable=False
    def _mutate_pass(jobs):
        jobs[0].payload = "rewritten_by_pass"
        return jobs, {}

    with fuse_jobs(label="pass_mut_test", passes=(_mutate_pass,), min_jobs=1) as ctx_pm:
        pm_a = _DummyProduce("pass_mut_prod", "orig")
        _DummyConsume("pass_mut_down", [pm_a.out_file])
    assert ctx_pm.fused_job is not None
    assert all(not s.adoptable for s in ctx_pm.fused_job.specs), [s.adoptable for s in ctx_pm.fused_job.specs]

    with fuse_jobs(label="adopt_test", min_jobs=1) as ctx_ad:
        ad = _DummyProduce("adopt_me", "standalone_val")
    fused_ad = ctx_ad.fused_job
    assert fused_ad is not None
    orig_root = FsPath(gs.BASE_DIR) / gs.WORK_DIR / fused_ad.specs[0].orig_sis_id
    (orig_root / gs.JOB_OUTPUT / "sub_dir").mkdir(parents=True, exist_ok=True)
    (orig_root / gs.JOB_OUTPUT / "val.txt").write_text("adopt_me:standalone_val", encoding="utf-8")
    (orig_root / "finished").write_text("", encoding="utf-8")
    _setup_job_dirs(fused_ad)
    fused_ad.run()
    assert _CALL_COUNTS.get("adopt_me", 0) == 0
    assert FsPath(ctx_ad.remap(ad.out_file).get_path()).read_text(encoding="utf-8") == "adopt_me:standalone_val"
    # Manually constructed mutated spec (adoptable=False) must NOT adopt the original standalone output
    s_ad = fused_ad.specs[0]
    non_adopt = FusedJobs(
        specs=[
            SubJobSpec(
                slot=s_ad.slot,
                cls_module=s_ad.cls_module,
                cls_name=s_ad.cls_name,
                orig_sis_id=s_ad.orig_sis_id,
                state={**s_ad.state, "payload": "fresh_payload"},
                deps=s_ad.deps,
                outputs=s_ad.outputs,
                tasks=s_ad.tasks,
                resource_key=s_ad.resource_key,
            )
        ],
        external_inputs=(),
        rqmt=fused_ad.rqmt,
    )
    _setup_job_dirs(non_adopt)
    non_adopt.run()
    assert _CALL_COUNTS.get("adopt_me", 0) == 1
    print("[ok] 4: pass-through, state hash, result_notify real kind, external/join_right redirect, adoption")


def test_collapse_sharded_inference() -> None:
    in_dir = tk.Path("/tmp/fake_questions_dir")
    ref = tk.Path("/tmp/fake_ref.json")
    venv = tk.Path("/tmp/fake_venv/bin/python")
    with fuse_checkpoint_evals(label="shard_default_keep") as ctx_keep:
        shards_k = [SpeechInference(mode="knowledge", in_dir=in_dir, shard=i, num_shards=3, seed=111) for i in range(3)]
        merged_k = MergeMoshiOutputsViaSymlinks(in_dirs=[s.out_dir for s in shards_k])
        WhisperTranscription(venv_python_path=venv, in_dir=merged_k.out_merged, reference_data=ref)
    assert ctx_keep.fused_job is not None and len(ctx_keep.fused_job.specs) == 5

    with fuse_checkpoint_evals(label="shard_collapse_test", collapse_shards=True) as ctx:
        shards = [SpeechInference(mode="knowledge", in_dir=in_dir, shard=i, num_shards=3, seed=1234) for i in range(3)]
        merged = MergeMoshiOutputsViaSymlinks(in_dirs=[s.out_dir for s in shards])
        tr = WhisperTranscription(venv_python_path=venv, in_dir=merged.out_merged, reference_data=ref)

    fused = ctx.fused_job
    assert fused is not None
    cls_names = [s.cls_name for s in fused.specs]
    assert cls_names == ["SpeechInference", "WhisperTranscription"], cls_names
    si_spec, tr_spec = fused.specs
    assert si_spec.state["shard"] is None and si_spec.state["num_shards"] is None
    assert si_spec.state["seed"] == 1234
    assert tr_spec.deps == (si_spec.slot,)
    assert fused.rqmt["time"] >= 4.75, fused.rqmt  # 3 * 1.5h + 0.25h
    assert ctx.remap(merged.out_merged).creator is fused
    assert ctx.remap(tr.out_json).creator is fused
    print("[ok] 8: collapse_sharded_inference opt-in, walltime scaling, and default-off safety")


def test_end_to_end_vllm_pool_no_oom_tmpdir_and_failure(base_dir: str) -> None:
    _reset_state()
    events: list[str] = []
    server_tmpdirs: list[str | None] = []

    @contextmanager
    def _fake_managed(cmd, *, port, env=None, **kw):
        model = cmd[cmd.index("--model") + 1]
        events.append(f"start:{model}")
        server_tmpdirs.append((env or {}).get("TMPDIR"))
        try:
            yield port
        finally:
            events.append(f"close:{model}")

    def _rk(job: Job):
        if isinstance(job, _DummyVllmJob):
            return ("vllm", job.llm_name)
        if job.tag.startswith("cpu_"):
            return ("cpu",)
        if job.tag.startswith("asr_"):
            return ("asr", "whisper")
        return ("model", "ppx")

    outer_tmp = os.path.join(base_dir, "outer_tmp")
    os.makedirs(outer_tmp, exist_ok=True)
    orig_tmp = os.environ.get("TMPDIR")
    os.environ["TMPDIR"] = outer_tmp
    try:
        with (
            mock.patch.object(common, "managed_subprocess_server", side_effect=_fake_managed),
            mock.patch.object(common, "vllm_python", return_value="/fake/vllm/python"),
            mock.patch.object(common, "visible_gpus", return_value=[0]),
            mock.patch.object(common._VllmServerPool, "_is_alive", return_value=True),
        ):
            # Case A: v1 -> mid_gpu -> (v2, v3): closes BEFORE mid_gpu, reuses across v2 & v3, keeps outer TMPDIR
            with fuse_jobs(
                label="e2e_vllm_pool",
                resource_key_fn=_rk,
                phase_order_fn=speech_llm_phase_order,
                runtime_hooks=(common.vllm_server_pool,),
            ) as ctx:
                v1 = _DummyVllmJob("v1", "modelA")
                mid = _DummyConsume("mid_gpu", [v1.out_file])
                _DummyVllmJob("v2", "modelA", deps=[mid.out_summary])
                _DummyVllmJob("v3", "modelA", deps=[mid.out_summary])
                _DummyProduce("cpu_first")
                _DummyProduce("asr_mid")

            fused = ctx.fused_job
            assert fused is not None
            _setup_job_dirs(fused)
            fused.run()

            assert _EXEC_ORDER[0] == "cpu_first" and _EXEC_ORDER[1] == "asr_mid", _EXEC_ORDER
            assert _EXEC_ORDER[2] == "v1" and _EXEC_ORDER[3] == "mid_gpu", _EXEC_ORDER
            assert set(_EXEC_ORDER[4:]) == {"v2", "v3"}, _EXEC_ORDER
            assert events == ["start:modelA", "close:modelA", "start:modelA", "close:modelA"], events
            assert all(t == outer_tmp for t in server_tmpdirs), (
                f"pooled vLLM must use outer TMPDIR, got {server_tmpdirs}"
            )

            # Case B: v_fail raises AFTER exiting vllm_server() -> retained server MUST close before next slot!
            events.clear()
            with fuse_jobs(
                label="e2e_vllm_post_fail",
                resource_key_fn=_rk,
                phase_order_fn=speech_llm_phase_order,
                runtime_hooks=(common.vllm_server_pool,),
            ) as ctx_f:
                _DummyVllmJob("v_fail", "modelA", fail_after_server=True)
                _DummyVllmJob("v_next", "modelA")
            fused_f = ctx_f.fused_job
            assert fused_f is not None
            _setup_job_dirs(fused_f)
            try:
                fused_f.run()
                raise AssertionError("expected FusedJobsError")
            except FusedJobsError:
                pass
            # Server started by v_fail MUST have closed on error before v_next ran!
            assert events == ["start:modelA", "close:modelA", "start:modelA", "close:modelA"], events
    finally:
        if orig_tmp is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = orig_tmp

    vb_gpu = type(
        "VoiceBenchScore",
        (),
        {
            "local_judge_model": "google/gemma-4-31B-it",
            "judge_model": "gpt-4o-mini",
            "tasks": lambda self: [Task("run", rqmt={"gpu": 1})],
        },
    )()
    vb_cpu = type(
        "VoiceBenchScore",
        (),
        {"local_judge_model": None, "judge_model": "gpt-4o-mini", "tasks": lambda self: [Task("run", rqmt={"cpu": 2})]},
    )()
    assert speech_llm_resource_key(vb_gpu) == ("vllm", "google/gemma-4-31B-it")
    assert speech_llm_resource_key(vb_cpu) == ("cpu",)
    print("[ok] 9-10: vllm_server_pool outer TMPDIR, teardown on GPU switch & post-server failure, phase order, VB key")


class _DummyRootMini(Job):
    """Simulates a 1-second login-node mini_task (like ResolveOverlayCheckpoint) shared across sibling scopes."""

    def __init__(self, tag: str):
        self.tag = tag
        self.out_ckpt = self.output_path("ckpt.bin")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        _EXEC_ORDER.append(f"mini:{self.tag}")
        with open(self.out_ckpt.get_path(), "w", encoding="utf-8") as f:
            f.write(f"ckpt:{self.tag}")


class _DummyInnerMini(Job):
    """Simulates a non-root mini_task (like MergeMoshiOutputs) that depends on an internal GPU job."""

    def __init__(self, tag: str, dep: tk.Path):
        self.tag = tag
        self.dep = dep
        self.out_merged = self.output_path("merged.txt")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        _EXEC_ORDER.append(f"inner_mini:{self.tag}")
        with open(self.dep.get_path(), encoding="utf-8") as f:
            data = f.read()
        with open(self.out_merged.get_path(), "w", encoding="utf-8") as f:
            f.write(f"merged({data})")


@dataclass
class _DcHolder:
    """Dataclass container holding a ``SisPath`` plus ``init=False`` scalar and container fields."""

    path: tk.Path
    tag: str = "dc"
    derived: str = field(init=False)
    meta_list: list[str] = field(init=False)
    meta_dict: dict[str, int] = field(init=False)

    def __post_init__(self):
        self.derived = f"post:{self.tag}"
        self.meta_list = [self.tag]
        self.meta_dict = {self.tag: 1}


class _DcConsumer(Job):
    """Consumes a ``SisPath`` wrapped inside a dataclass attribute."""

    def __init__(self, holder: _DcHolder):
        self.holder = holder
        self.out_res = self.output_path("res.txt")

    def tasks(self):
        yield Task("run", rqmt={"gpu": 1, "cpu": 1, "mem": 4, "time": 0.5})

    def run(self):
        with open(self.holder.path.get_path(), encoding="utf-8") as f:
            val = f.read()
        with open(self.out_res.get_path(), "w", encoding="utf-8") as f:
            f.write(f"{self.holder.derived}:{val}")


def test_skip_root_mini_tasks_and_exclude_from_fusion() -> None:
    """Shared root mini_task stays outside sibling FusedJobs; exclude_from_fusion drops assertion-only jobs."""
    _reset_state()
    with fuse_jobs(label="scope_a", skip_root_mini_tasks=True) as ctx_a:
        root = _DummyRootMini("shared_ckpt")
        g1 = _DummyConsume("gpu_a", [root.out_ckpt])
        m1 = _DummyInnerMini("merge_a", g1.out_summary)
        with exclude_from_fusion():
            dead_probe = _DummyProduce("assertion_only_probe")
        tk.register_output("mini_test/a", m1.out_merged)

    with fuse_jobs(label="scope_b", skip_root_mini_tasks=True) as ctx_b:
        root_again = _DummyRootMini("shared_ckpt")
        g2 = _DummyConsume("gpu_b", [root_again.out_ckpt])
        m2 = _DummyInnerMini("merge_b", g2.out_summary)
        tk.register_output("mini_test/b", m2.out_merged)

    assert root_again is root
    assert ctx_a.fused_job is not None and ctx_b.fused_job is not None
    assert [s.cls_name for s in ctx_a.fused_job.specs] == ["_DummyConsume", "_DummyInnerMini"]
    assert [s.cls_name for s in ctx_b.fused_job.specs] == ["_DummyConsume", "_DummyInnerMini"]
    assert all(s.orig_sis_id != dead_probe._sis_id() for s in ctx_a.fused_job.specs)
    assert root.out_ckpt.creator is root
    assert not any(isinstance(getattr(inp, "creator", None), FusedJobs) for inp in ctx_b.fused_job._sis_inputs)
    assert m1.out_merged.creator is ctx_a.fused_job
    assert m2.out_merged.creator is ctx_b.fused_job
    with fuse_jobs(label="scope_single", skip_root_mini_tasks=True, min_jobs=2) as ctx_s:
        r_single = _DummyRootMini("single_ckpt")
        g_single = _DummyConsume("gpu_single", [r_single.out_ckpt])
        tk.register_output("mini_test/s", g_single.out_summary)
    assert ctx_s.fused_job is None
    print("[ok] 11: skip_root_mini_tasks & exclude_from_fusion")


def test_batch_ready_leaf_evals_real_keys_and_dataclass(base_dir: str) -> None:
    """Leaf batching shares 1 live vLLM server, stays hash-stable when upstreams finish/leaves append, real keys."""
    from i6_experiments.users.dorian_koch.speech_llm.fdb_upstream.jobs import FDBUpstreamJudge
    from i6_experiments.users.dorian_koch.speech_llm.knowledge_benchmark import LLMGrading as RealLLMGrading
    from i6_experiments.users.dorian_koch.speech_llm.moshirag_qa_bench import MRQAScore
    from speech_llm.full_duplex.evaluations.openaudiobench.score import OABScore

    # 1. Real Speech-LLM judge classes (not type() fakes) produce exact GPU vs CPU resource keys
    real_llm = RealLLMGrading(in_json=tk.Path("/fake/tr.jsonl"), llm_name="google/gemma-4-31B-it")
    assert speech_llm_resource_key(real_llm) == ("vllm", "google/gemma-4-31B-it")
    real_fdb_api = FDBUpstreamJudge(
        code=tk.Path("/fake/code"),
        tasks={"interruption": (tk.Path("/fake/a"), tk.Path("/fake/t"))},
        datasets={"interruption": tk.Path("/fake/d")},
        eval_python=tk.Path("/fake/py"),
        judge="openai",
    )
    real_fdb_gpu = FDBUpstreamJudge(
        code=tk.Path("/fake/code"),
        tasks={"interruption": (tk.Path("/fake/a"), tk.Path("/fake/t"))},
        datasets={"interruption": tk.Path("/fake/d")},
        eval_python=tk.Path("/fake/py"),
        judge="openai/gpt-oss-120b",
    )
    assert speech_llm_resource_key(real_fdb_api) == ("cpu",)
    assert speech_llm_resource_key(real_fdb_gpu) == ("vllm", "openai/gpt-oss-120b")
    real_mrqa = MRQAScore(
        responses=tk.Path("/fake/r.jsonl"), asr=None, judge_llm="google/gemma-3-27b-it", sources=("monologue",)
    )
    assert speech_llm_resource_key(real_mrqa) == ("vllm", "google/gemma-3-27b-it")
    real_oab_gpu = OABScore(data_dirs={}, replies={}, judge="google/gemma-3-27b-it")
    real_oab_api = OABScore(data_dirs={}, replies={}, judge="gpt-4o-2024-08-06")
    assert speech_llm_resource_key(real_oab_gpu) == ("vllm", "google/gemma-3-27b-it")
    assert speech_llm_resource_key(real_oab_api) == ("cpu",)

    # 2. Hash stability (immune to upstream completion + appending new leaf after full chunk) + pooled vLLM reuse
    def _build_leaf_graph(*, finish_upstream: bool, extra_leaf: bool) -> list[FusedJobs]:
        _reset_state()
        _sis_job.created_jobs.clear()
        tk.sis_graph.targets.clear()
        up = _DummyProduce("up_src")
        if finish_upstream:
            _setup_job_dirs(up)
            FsPath(up.out_file.get_path()).write_text("up_src:ok", encoding="utf-8")
            FsPath(up._sis_path(gs.JOB_FINISHED_MARKER, abspath=True)).write_text("", encoding="utf-8")
        g1 = _DummyVllmJob("leaf_1", "modelA", deps=[up.out_file])
        g2 = _DummyVllmJob("leaf_2", "modelA", deps=[up.out_file])
        g_other = _DummyVllmJob("leaf_other", "modelB")
        tk.register_output("leaf/g1", g1.out_file)
        tk.register_output("leaf/g2", g2.out_file)
        tk.register_output("leaf/other", g_other.out_file)
        if extra_leaf:
            g3 = _DummyVllmJob("leaf_3", "modelA", deps=[up.out_file])
            tk.register_output("leaf/g3", g3.out_file)
        with (
            mock.patch.object(fused_evals, "_batchable_leaf_types", return_value=(_DummyVllmJob,)),
            mock.patch.object(
                fused_evals,
                "speech_llm_resource_key",
                side_effect=lambda j: ("vllm", j.llm_name) if isinstance(j, _DummyVllmJob) else None,
            ),
        ):
            return batch_ready_leaf_evals(max_vllm_batch=2, min_jobs=2, reuse_vllm=True)

    b_unfin = _build_leaf_graph(finish_upstream=False, extra_leaf=False)
    b_fin = _build_leaf_graph(finish_upstream=True, extra_leaf=False)
    b_appended = _build_leaf_graph(finish_upstream=True, extra_leaf=True)
    assert len(b_unfin) == 1 and len(b_fin) == 1 and len(b_appended) == 1
    assert b_unfin[0]._sis_id() == b_fin[0]._sis_id() == b_appended[0]._sis_id(), (
        "Leaf batch hash MUST stay identical when an upstream finishes or a trailing leaf is appended"
    )

    events: list[str] = []

    @contextmanager
    def _fake_managed(cmd, *, port, env=None, **kw):
        model = cmd[cmd.index("--model") + 1]
        events.append(f"start:{model}")
        try:
            yield port
        finally:
            events.append(f"close:{model}")

    with (
        mock.patch.object(common, "managed_subprocess_server", side_effect=_fake_managed),
        mock.patch.object(common, "vllm_python", return_value="/fake/vllm/python"),
        mock.patch.object(common, "visible_gpus", return_value=[0]),
        mock.patch.object(common._VllmServerPool, "_is_alive", return_value=True),
    ):
        fused = b_fin[0]
        _setup_job_dirs(fused)
        fused.run()
    assert events == ["start:modelA", "close:modelA"], f"expected 1 shared vLLM server, got {events}"

    # 3. Dataclass containers (e.g. OABReplies) use dataclasses.replace and convert internal SisPaths to InternalRef
    _reset_state()
    with fuse_jobs(label="dc_test") as ctx_dc:
        dp = _DummyProduce("dc_src")
        dc = _DcConsumer(_DcHolder(path=dp.out_file, tag="ok"))
        tk.register_output("dc_test/out", dc.out_res)
    assert ctx_dc.fused_job is not None
    assert len(ctx_dc.fused_job.external_inputs) == 0, "dataclass internal dep must not leak to external_inputs"
    _setup_job_dirs(ctx_dc.fused_job)
    ctx_dc.fused_job.run()
    with open(dc.out_res.get_path(), encoding="utf-8") as f:
        assert f.read() == "post:ok:dc_src:ok"
    print("[ok] 12: leaf batching (hash stability + pooled vLLM reuse), real judge keys & dataclass replace")



def test_acyclic_exclude_and_dataclass_collect_paths() -> None:
    """Shared upstream jobs inside ``exclude_from_fusion`` stay acyclic; ``collect_paths`` handles init=False fields."""
    from i6_experiments.users.dorian_koch.misc.fused_jobs import collect_paths

    _reset_state()
    _sis_job.created_jobs.clear()
    tk.sis_graph.targets.clear()
    with fuse_jobs(label="shared_tts_test") as ctx_a:
        with exclude_from_fusion():
            prep = _DummyProduce("prep_q")
            tts = _DummyConsume("tts_q", [prep.out_file])
        infer = _DummyConsume("infer_m", [tts.out_summary])
        grade = _DummyConsume("grade_m", [infer.out_summary])
        tk.register_output("acyclic/grade", grade.out_summary)
    assert ctx_a.fused_job is not None
    assert [s.cls_name for s in ctx_a.fused_job.specs] == ["_DummyConsume", "_DummyConsume"]
    assert prep.out_file.creator is prep and tts.out_summary.creator is tts
    assert tts.out_summary in ctx_a.fused_job.external_inputs
    assert not any(isinstance(getattr(p, "creator", None), FusedJobs) for p in tts._sis_inputs)

    found: list = []
    collect_paths(_DcHolder(path=tk.Path("/fake/p"), tag="x"), found)
    assert len(found) == 1
    # Shared root CreateVenv stays outside fuse_checkpoint_evals so sibling evals never chain on a fused venv
    from i6_experiments.users.dorian_koch.jobs.venv import CreateVenv

    _sis_job.created_jobs.clear()
    tk.sis_graph.targets.clear()
    with fuse_checkpoint_evals(label="venv_excl_a") as ctx_v1:
        venv_job = CreateVenv(packages=["pytest"], hash_overwrite="test_shared_venv")
        g_v1 = _DummyConsume("use_v1", [venv_job.out_python_path])
        g_v2 = _DummyConsume("use_v2", [g_v1.out_summary])
        tk.register_output("venv_excl/a", g_v2.out_summary)
    assert ctx_v1.fused_job is not None
    assert venv_job.out_python_path.creator is venv_job
    assert all(s.cls_name != "CreateVenv" for s in ctx_v1.fused_job.specs)
    # Downstream exclude_from_fusion() job (e.g. login-node OpenAI API judge) stays outside GPU FusedJobs
    # and has its _sis_inputs safely re-hashed to point at the FusedJobs outputs
    _sis_job.created_jobs.clear()
    tk.sis_graph.targets.clear()
    with fuse_jobs(label="api_judge_downstream") as ctx_api:
        g_a = _DummyProduce("gpu_a")
        g_b = _DummyConsume("gpu_b", [g_a.out_file])
        with exclude_from_fusion():
            api_j = _DummyInnerMini("openai_api_judge", g_b.out_summary)
        tk.register_output("api_down/out", api_j.out_merged)
    assert ctx_api.fused_job is not None
    assert api_j.out_merged.creator is api_j
    assert all(s.orig_sis_id != api_j._sis_id() for s in ctx_api.fused_job.specs)
    assert api_j.dep.creator is ctx_api.fused_job
    assert any(getattr(inp, "creator", None) is ctx_api.fused_job for inp in api_j._sis_inputs)
    print("[ok] 13: acyclic & downstream exclude_from_fusion, CreateVenv exclusion & zero-copy collect_paths")


def test_fused_sharded_merge_reuse_and_reply_key() -> None:
    """Fused sharded inference reuses its merge (all-fused and partial-finish) and preserves ``reply_key``."""
    from i6_experiments.users.dorian_koch.speech_llm.knowledge_benchmark import (
        reply_key,
        sharded_knowledge_inference,
    )

    _reset_state()
    _sis_job.created_jobs.clear()
    tk.sis_graph.targets.clear()
    in_tts = tk.Path("/fake/tts_dir")
    venv = tk.Path("/fake/venv_py")
    plain_merge = sharded_knowledge_inference(num_shards=2, venv_python_path=venv, in_dir=in_tts)
    expected_rk = reply_key(plain_merge)

    # All-fused shards
    _sis_job.created_jobs.clear()
    tk.sis_graph.targets.clear()
    with fuse_jobs(label="kb_tag_a") as ctx_kb1:
        m1 = sharded_knowledge_inference(num_shards=2, venv_python_path=venv, in_dir=in_tts)
        w1 = WhisperTranscription(venv_python_path=venv, in_dir=m1, reference_data=tk.Path("/fake/ref"))
        tk.register_output("sharded/a", w1.out_json)
    assert ctx_kb1.fused_job is not None
    assert reply_key(m1) == expected_rk
    with fuse_jobs(label="kb_tag_b"):
        m2 = sharded_knowledge_inference(num_shards=2, venv_python_path=venv, in_dir=in_tts)
    assert m2.creator is ctx_kb1.fused_job and m2.path == m1.path
    assert reply_key(m2) == expected_rk

    # Partial finish: shard 0 finished standalone, shard 1 + merge absorbed into FusedJobs
    _sis_job.created_jobs.clear()
    tk.sis_graph.targets.clear()
    s0 = SpeechInference(mode="knowledge", shard=0, num_shards=2, venv_python_path=venv, in_dir=in_tts)
    _setup_job_dirs(s0)
    FsPath(s0._sis_path(gs.JOB_FINISHED_MARKER, abspath=True)).write_text("", encoding="utf-8")
    with fuse_jobs(label="kb_partial_a") as ctx_part:
        mp1 = sharded_knowledge_inference(num_shards=2, venv_python_path=venv, in_dir=in_tts)
        wp1 = WhisperTranscription(venv_python_path=venv, in_dir=mp1, reference_data=tk.Path("/fake/ref"))
        tk.register_output("sharded/part_a", wp1.out_json)
    assert ctx_part.fused_job is not None
    assert reply_key(mp1) == expected_rk
    with fuse_jobs(label="kb_partial_b"):
        mp2 = sharded_knowledge_inference(num_shards=2, venv_python_path=venv, in_dir=in_tts)
    assert mp2.creator is ctx_part.fused_job and mp2.path == mp1.path
    assert reply_key(mp2) == expected_rk
    # Exact-set guard: both subset (missing standalone shard 0) and superset must NOT match the 2-shard merge
    s1 = SpeechInference(mode="knowledge", shard=1, num_shards=2, venv_python_path=venv, in_dir=in_tts)
    assert s1.out_dir.creator is ctx_part.fused_job
    assert FusedJobs.find_fused_consumer("MergeMoshiOutputsViaSymlinks", [s1.out_dir], "moshi_output") is None
    assert (
        FusedJobs.find_fused_consumer(
            "MergeMoshiOutputsViaSymlinks", [s0.out_dir, s1.out_dir, tk.Path("/fake/extra")], "moshi_output"
        )
        is None
    )
    matched = FusedJobs.find_fused_consumer("MergeMoshiOutputsViaSymlinks", [s0.out_dir, s1.out_dir], "moshi_output")
    assert matched is not None and matched.path == mp1.path
    print("[ok] 14: fused sharded merge reuse (full + partial finish), exact-set match & reply_key")


def test_real_class_leaf_batch_with_finished_sink() -> None:
    """Unmocked real judge classes batch by vLLM model and stay hash-stable after ``ResultNotify`` finishes."""
    from i6_experiments.users.dorian_koch.speech_llm.knowledge_benchmark import LLMGrading as RealLLMGrading
    from i6_experiments.users.dorian_koch.speech_llm.moshirag_qa_bench import MRQAScore
    from i6_experiments.users.dorian_koch.speech_llm.result_notify import ResultNotify
    from speech_llm.full_duplex.evaluations.openaudiobench.score import OABScore

    def _build_real_leaf_batch(*, finish_sink: bool) -> list[FusedJobs]:
        _reset_state()
        _sis_job.created_jobs.clear()
        tk.sis_graph.targets.clear()
        l1 = RealLLMGrading(in_json=tk.Path("/fake/tr1.jsonl"), llm_name="google/gemma-4-31B-it")
        l2 = RealLLMGrading(in_json=tk.Path("/fake/tr2.jsonl"), llm_name="google/gemma-4-31B-it")
        m_gpu = MRQAScore(
            responses=tk.Path("/fake/r1.jsonl"), asr=None, judge_llm="google/gemma-3-27b-it", sources=("monologue",)
        )
        o_gpu = OABScore(data_dirs={}, replies={}, judge="google/gemma-3-27b-it")
        o_api = OABScore(data_dirs={}, replies={}, judge="gpt-4o-2024-08-06")
        sink = ResultNotify(tag="kb_l1", results={"summary": l1.out_summary})
        if finish_sink:
            _setup_job_dirs(sink)
            FsPath(sink._sis_path(gs.JOB_FINISHED_MARKER, abspath=True)).write_text("", encoding="utf-8")
        for out_name, path in [
            ("real/l1", l1.out_summary),
            ("real/l2", l2.out_summary),
            ("real/sink", next(iter(sink._sis_outputs.values()))),
            ("real/m_gpu", m_gpu.out_summary),
            ("real/o_gpu", o_gpu.out_summary),
            ("real/o_api", o_api.out_summary),
        ]:
            tk.register_output(out_name, path)
        return batch_ready_leaf_evals(max_vllm_batch=12, min_jobs=2, reuse_vllm=True)

    rb1 = _build_real_leaf_batch(finish_sink=False)
    rb2 = _build_real_leaf_batch(finish_sink=True)
    assert len(rb1) == 2 and len(rb2) == 2, f"expected 2 real model batches, got {len(rb1)}, {len(rb2)}"
    assert [b._sis_id() for b in rb1] == [b._sis_id() for b in rb2], "finished ResultNotify must not shift batch hash"
    assert sorted(len(b.specs) for b in rb1) == [2, 2]
    print("[ok] 15: unmocked real-class leaf batching & finished ResultNotify stability")

class _MutatingConfigJob(Job):
    """Mutates shared config, intra-slot aliases, and ``init=False`` dataclass state to verify deepcopy isolation."""

    def __init__(self, tag: str, cfg: dict, holder: _DcHolder):
        self.tag = tag
        self.cfg = cfg
        self.items_alias = cfg["items"]
        self.holder = holder
        self.out_seen = self.output_path("seen.json")

    def tasks(self):
        yield Task("run", rqmt={"cpu": 1, "mem": 2, "time": 0.1})

    def run(self):
        assert self.items_alias is self.cfg["items"], "intra-slot list alias must be preserved"
        seen = {"items": list(self.cfg["items"]), "meta_list": list(self.holder.meta_list)}
        self.items_alias.pop(0)
        self.holder.meta_list.append("mutated_in_run")
        with open(self.out_seen.get_path(), "w", encoding="utf-8") as f:
            json.dump(seen, f)


def test_slot_mutable_state_isolation() -> None:
    """Verify per-slot isolation while preserving intra-slot aliases and mutated ``init=False`` dataclass fields."""
    _reset_state()
    _sis_job.created_jobs.clear()
    tk.sis_graph.targets.clear()
    shared_cfg = {"items": ["a", "b"]}
    holder = _DcHolder(path=tk.Path("/fake/p"), tag="base")
    holder.meta_list.append("selected")  # post-__post_init__ mutation on init=False field
    with fuse_jobs(label="mut_iso") as ctx:
        j1 = _MutatingConfigJob("m1", shared_cfg, holder)
        j2 = _MutatingConfigJob("m2", shared_cfg, holder)
        tk.register_output("mut_iso/j1", j1.out_seen)
        tk.register_output("mut_iso/j2", j2.out_seen)
    assert ctx.fused_job is not None
    _setup_job_dirs(ctx.fused_job)
    ctx.fused_job.run()
    for j in (j1, j2):
        with open(j.out_seen.get_path(), encoding="utf-8") as f:
            assert json.load(f) == {"items": ["a", "b"], "meta_list": ["base", "selected"]}
    assert shared_cfg["items"] == ["a", "b"]
    assert holder.meta_list == ["base", "selected"]
    for spec in ctx.fused_job.specs:
        assert spec.state["cfg"]["items"] == ["a", "b"]
        assert spec.state["holder"].meta_list == ["base", "selected"]
    print("[ok] 16: deepcopy slot isolation (preserves intra-slot aliases & init=False dataclass state)")


def test_reconstruct_subjob_imports_recipe_pkg_after_chdir() -> None:
    """Verify sub-job module imports find ``recipe/`` top-level packages after ``Task.run`` chdirs into ``work/``."""
    import importlib
    import sys
    import sisyphus.loader as _sis_loader
    from i6_experiments.users.dorian_koch.misc.fused_jobs import SubJobSpec, _reconstruct_subjob

    old_base = gs.BASE_DIR
    old_cwd = os.getcwd()
    old_sys_path = list(sys.path)
    pkg_name = "_fused_chdir_test_pkg"
    mod_name = "_fused_chdir_test_subjob"
    with tempfile.TemporaryDirectory(prefix="fused_import_paths_") as base_tmp:
        recipe_dir = os.path.join(base_tmp, "recipe")
        work_dir = os.path.join(base_tmp, "work", "job")
        sub_work = os.path.join(work_dir, "sub_work")
        sub_out = os.path.join(work_dir, "sub_out")
        os.makedirs(os.path.join(recipe_dir, pkg_name), exist_ok=True)
        os.makedirs(sub_work, exist_ok=True)
        os.makedirs(sub_out, exist_ok=True)
        with open(os.path.join(recipe_dir, pkg_name, "__init__.py"), "w", encoding="utf-8") as f:
            f.write("VALUE = 42\n")
        with open(os.path.join(recipe_dir, f"{mod_name}.py"), "w", encoding="utf-8") as f:
            f.write(
                f"import {pkg_name}\n"
                "class DummySubJob:\n"
                f"    seen = {pkg_name}.VALUE\n"
            )
        try:
            gs.BASE_DIR = base_tmp
            # Simulate sis worker: RecipeFinder resolves relative IMPORT_PATHS against cwd, then Task.run chdirs.
            if _sis_loader.RecipeFinder not in sys.meta_path:
                sys.meta_path.append(_sis_loader.RecipeFinder)
            os.chdir(work_dir)
            importlib.invalidate_caches()
            # Pre-check: without _ensure_import_paths(), RecipeFinder fails after chdir into work/.
            try:
                importlib.import_module(pkg_name)
                raise AssertionError(f"Expected ModuleNotFoundError for {pkg_name} after chdir")
            except ModuleNotFoundError:
                pass
            spec = SubJobSpec(
                slot="00_DummySubJob_test",
                cls_module=mod_name,
                cls_name="DummySubJob",
                orig_sis_id="test/DummySubJob.000000000000",
                state={},
                tasks=(),
                outputs=(),
                deps=(),
                resource_key=("cpu", "DummySubJob"),
            )
            obj = _reconstruct_subjob(spec, sub_work=sub_work, sub_out=sub_out, resolver=lambda r: tk.Path("/tmp"))
            assert obj.seen == 42
        finally:
            os.chdir(old_cwd)
            gs.BASE_DIR = old_base
            sys.path[:] = old_sys_path
            sys.modules.pop(mod_name, None)
            sys.modules.pop(pkg_name, None)
            importlib.invalidate_caches()
    print("[ok] 17: _reconstruct_subjob anchors relative IMPORT_PATHS to BASE_DIR after chdir into work/")


def test_member_stays_after_standalone_finish() -> None:
    _reset_state()

    def declare():
        _sis_job.created_jobs.clear()
        with fuse_jobs(label="stable_members") as ctx:
            legacy = _DummyProduce("stable_legacy", "vl")
            a = _DummyProduce("stable_a", "va")
            _DummyConsume("stable_b", [a.out_file, legacy.out_file])
        return ctx.fused_job, a, legacy

    def finish_standalone(job):
        root = FsPath(gs.BASE_DIR, job._sis_path())
        (root / gs.JOB_OUTPUT / "sub_dir").mkdir(parents=True, exist_ok=True)
        (root / gs.JOB_OUTPUT / "val.txt").write_text(f"{job.tag}:{job.payload}", encoding="utf-8")
        (root / "finished").write_text("", encoding="utf-8")

    old_cwd = os.getcwd()
    os.chdir(gs.BASE_DIR)  # ``_sis_finished`` looks relative to cwd, as in the manager
    try:
        _, _, legacy = declare()
        finish_standalone(legacy)  # finished before any bundle held it
        fused1, a, legacy = declare()
        ids1 = {s.orig_sis_id for s in fused1.specs}
        assert legacy._sis_id() not in ids1 and a._sis_id() in ids1, "legacy finished job captured, or a missing"
        fused1._sis_setup_directory()
        finish_standalone(a)  # someone runs a's standalone dir by hand
        fused2, a2, _ = declare()
        assert a2._sis_finished(), "test setup: a's standalone dir is not finished"
        assert fused2 is not None and fused2._sis_id() == fused1._sis_id(), "a hand-finished member dropped out"
        _setup_job_dirs(fused2)
        fused2.run()
        assert _CALL_COUNTS.get("stable_a", 0) == 0 and _CALL_COUNTS.get("stable_b") == 1, _CALL_COUNTS
        # another bundle capturing the pre-bundle finished job (include_finished) leaves it out of this one
        _sis_job.created_jobs.clear()
        with fuse_jobs(label="stable_other", include_finished=True) as ctx_o:
            other_legacy = _DummyProduce("stable_legacy", "vl")
            _DummyConsume("stable_other_c", [other_legacy.out_file])
        ctx_o.fused_job._sis_setup_directory()
        fused3, _, legacy3 = declare()
        ids3 = {s.orig_sis_id for s in fused3.specs} if fused3 is not None else set()
        assert fused3 is not None and fused3._sis_id() == fused1._sis_id() and legacy3._sis_id() not in ids3, (
            "another bundle's capture pulled a finished job into this one"
        )

        def scope(tags):  # bundle over producers ``tags`` (shared tags = the same jobs)
            _sis_job.created_jobs.clear()
            with fuse_jobs(label="stable_scope") as ctx:
                prods = {t: _DummyProduce(t, "v") for t in tags}
            return ctx.fused_job, prods

        # overlapping scopes {o_a, o_b, o_c} and {o_a, o_b} (set up later: the newer record): after o_a and o_c finish
        # standalone, each scope keeps its own bundle
        big, prods = scope(["o_a", "o_b", "o_c"])
        big._sis_setup_directory()
        small, _ = scope(["o_a", "o_b"])
        with mock.patch("time.time_ns", return_value=time.time_ns() + 10**12):  # strictly newer than big's
            small._sis_setup_directory()
        finish_standalone(prods["o_a"])
        finish_standalone(prods["o_c"])
        big2, _ = scope(["o_a", "o_b", "o_c"])
        assert big2 is not None and big2._sis_id() == big._sis_id(), "an overlapping bundle's record won"
        small2, _ = scope(["o_a", "o_b"])
        assert small2 is not None and small2._sis_id() == small._sis_id(), "the smaller scope lost its bundle"

        # two scopes forming the SAME bundle (the extra job already finished in one) keep a record each: after a
        # member finishes standalone, the first scope still reproduces the bundle
        _, prods = scope(["s_c"])
        finish_standalone(prods["s_c"])
        first, prods = scope(["s_a", "s_b"])
        first._sis_setup_directory()
        same, _ = scope(["s_a", "s_b", "s_c"])
        assert same is not None and same._sis_id() == first._sis_id(), "test setup: the scopes form different bundles"
        # two writers (e.g. the manager and a steward review load), each with its own scope and no knowledge of the
        # other's record: neither loses the other's
        first_view, same_view = copy.copy(first), copy.copy(same)
        first_view.capture, same_view.capture = first.capture, same.capture
        same_view._record_members()
        first_view._record_members()
        same._sis_setup_directory()
        finish_standalone(prods["s_a"])
        first2, _ = scope(["s_a", "s_b"])
        assert first2 is not None and first2._sis_id() == first._sis_id(), "a second scope overwrote the first's record"
        same2, _ = scope(["s_a", "s_b", "s_c"])
        assert same2 is not None and same2._sis_id() == first._sis_id(), "the second writer's record was lost"

        # within ONE config load no second scope re-forms an existing bundle (so one capture per bundle object is
        # enough): a later fuse_jobs scope skips the jobs created before it; re-fusing them explicitly gives another
        # bundle, since their outputs already point into the first
        _sis_job.created_jobs.clear()
        with fuse_jobs(label="stable_one_load") as ctx_one:
            k_a, k_b = _DummyProduce("k_a", "v"), _DummyProduce("k_b", "v")
        with fuse_jobs(label="stable_one_load") as ctx_two:
            _DummyProduce("k_a", "v"), _DummyProduce("k_b", "v"), _DummyProduce("k_c", "v")
        assert ctx_two.fused_job is not ctx_one.fused_job, "a second scope of one load re-formed the same bundle"
        again = fused_jobs_mod.fuse_existing_jobs([k_a, k_b], label="stable_one_load", consumers=[])
        assert again is not ctx_one.fused_job, "re-fusing a bundle's jobs in one load returned the same bundle"

        # a deleted bundle's record keeps nothing: its finished member falls back to staying outside
        gone, prods = scope(["g_a", "g_b"])
        gone._sis_setup_directory()
        finish_standalone(prods["g_a"])
        shutil.rmtree(os.path.join(gs.BASE_DIR, gone._sis_path()))
        gone2, prods2 = scope(["g_a", "g_b"])
        assert gone2 is None or prods2["g_a"]._sis_id() not in {s.orig_sis_id for s in gone2.specs}, (
            "a deleted bundle's record pulled its finished member back in"
        )
    finally:
        os.chdir(old_cwd)
    print("[ok] 18: a bundle member finished standalone stays in the bundle (adopted); a pre-bundle one stays out")


def test_record_readable_as_its_directory(base_dir: str) -> None:
    for mode, want in ((0o770, 0o660), (0o700, 0o600)):
        d = FsPath(base_dir, f"records_{mode:o}")
        d.mkdir()
        d.chmod(mode)
        fused_jobs_mod._atomic_write_json(str(d / "r.json"), {"a": 1})
        got = (d / "r.json").stat().st_mode & 0o777
        assert got == want, f"a record in a {mode:o} directory has mode {got:o}: a second user's graph cannot read it"
    print("[ok] 19: a written record is readable by whoever its directory lets in")


MUTANTS = {
    "record_owner_only": lambda: source_mutant(
        worker_io, "write_json_atomic", "os.chmod(tmp, os.stat(d).st_mode & 0o664)", "pass"
    ),
    "no_member_check": lambda: source_mutant(
        fused_jobs_mod, "_select_fusable_jobs", " or j._sis_id() in keep]", "]"
    ),
    "global_marker": lambda: source_mutant(
        fused_jobs_mod, "_resumed_members", "    for bid in sorted(",
        "    return {j for j in finished_ids if _read_lines(_member_marker(j))}\n    for bid in sorted(",
    ),
    "any_scope": lambda: source_mutant(fused_jobs_mod, "_resumed_members", "rec.scope == scope and ", ""),
    "stale_record": lambda: source_mutant(
        fused_jobs_mod, "_resumed_members", "continue  # a deleted bundle", "pass  # a deleted bundle"
    ),
    "overwrite_record": lambda: source_mutant(
        FusedJobs, "_record_members", 'f"{cap.key()}.json"', '"shared.json"'
    ),
    "no_before_skip": lambda: source_mutant(
        fused_jobs_mod._FuseContext, "_collect_captured_jobs", "self._before_ids | self._excluded_ids",
        "self._excluded_ids",
    ),
    "no_setup_record": lambda: source_mutant(FusedJobs, "_sis_setup_directory", "self._record_members()", "pass"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    args = ap.parse_args()
    with ExitStack() as stack:
        if args.mutant:
            stack.enter_context(MUTANTS[args.mutant]())
        _main()


def _main() -> None:
    old_base = gs.BASE_DIR
    old_work = gs.WORK_DIR
    with tempfile.TemporaryDirectory(prefix="check_fused_jobs_") as tmp:
        gs.BASE_DIR = tmp
        gs.WORK_DIR = "work"
        _sis_job.created_jobs.clear()
        tk.sis_graph.targets.clear()
        try:
            test_chain_diamond_join_right_task_args_and_isolation(tmp)
            test_branch_isolated_error_and_resume()
            test_sigterm_interrupt_and_resume()
            test_passthrough_hashing_notify_and_adoption()
            test_collapse_sharded_inference()
            test_end_to_end_vllm_pool_no_oom_tmpdir_and_failure(tmp)
            test_skip_root_mini_tasks_and_exclude_from_fusion()
            test_batch_ready_leaf_evals_real_keys_and_dataclass(tmp)
            test_acyclic_exclude_and_dataclass_collect_paths()
            test_fused_sharded_merge_reuse_and_reply_key()
            test_real_class_leaf_batch_with_finished_sink()
            test_slot_mutable_state_isolation()
            test_reconstruct_subjob_imports_recipe_pkg_after_chdir()
            test_member_stays_after_standalone_finish()
            test_record_readable_as_its_directory(tmp)
        finally:
            gs.BASE_DIR = old_base
            gs.WORK_DIR = old_work
            _sis_job.created_jobs.clear()
            tk.sis_graph.targets.clear()
    print("ALL check_fused_jobs checks passed.")


if __name__ == "__main__":
    main()

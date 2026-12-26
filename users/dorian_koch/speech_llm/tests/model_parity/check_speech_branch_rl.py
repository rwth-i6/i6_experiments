"""Guard: RL v2 from a speech-branch SFT adapter (``PersonaPlexModel(init_lora=..., stack_init_lora=True)``).

WHY. An SFT adapter with ``speech_branch.`` keys (``moshi_family.modules.speech_branch``) carries a second stack of the
top ``k`` temporal layers that shares the trunk's frozen weights. RL must rebuild exactly that model: attach the branch
before its own LoRA, keep the SFT adapter unmerged (a merge into the shared weights moves trunk and branch alike),
train the branch's LoRA from the audio terms only, and save checkpoints every eval re-attaches. Each can go wrong and
still train with a plausible loss. Driven through the real callers: ``rl.v2.model.load_policy`` (the policy),
``personaplex.engine.PersonaPlexModel`` (the eval engine), ``rl.rollouts.ppx_rollout.teacher_forced_logprobs`` (the
GRPO / KL log-probs), the SFT anchor's ``_ForwardTrain`` (audio CE) and ``rl.v2.launcher_v2.save_checkpoint``.

  1. STEP 0 = THE SFT MODEL: the policy built from the overlay == the inference engine on that overlay, bit for bit:
     ``forward_train`` text and audio logits and forced ``LMGen.step`` logits; ``ppx_rollout.set_lm_context`` (long
     self-play calls, merged rows) sets the branch's attention context too; the policy engine's own B=1 streaming
     state (opened and, on CUDA, graph-captured in its ``__init__``, before the stack; ``rows_per_call`` 1, ``reply``)
     samples what a B=1 state opened afresh on the finished policy samples.
  2. LOSS SCOPE: the GRPO text log-probs give the branch's LoRA no gradient and the trunk's top-k LoRA some; the audio
     CE gives the trunk's top-k LoRA no gradient and the branch's LoRA some; every branch LoRA tensor is in the
     optimizer's parameters.
  3. ROUND TRIP: moved RL adapters, saved by ``save_checkpoint`` (SFT + RL at rank 2r), re-attach the branch through
     the engine: its adapter tensors are exactly SFT + RL concatenated, and its outputs the policy's (fp32: 1% of the
     RL adapters' effect; bf16: 10%).
  4. (``--real``, CUDA only) THE RUNS' FAST PATHS: with ``apply_train_perf(fused_lora_add, compile_depformer)`` (the
     no-KL arm's perf) the streaming step compiles (inductor) with the stacked adapter and its logits stay the eager
     ones (10% of the RL adapters' effect). Found by the RL smoke (2026-12-16): inductor could not lower the fused
     LoRA ``addmm`` on the stacked base (``NotImplementedError: View``); not reproducible on CPU.
  5. MERGED-LORA DECODE (``FastTrainPerf.decode_merged_lora``, on from ``rl2-2026-12-16``, through ``load_policy``):
     a branch layer and its trunk twin share one frozen weight, so an in-place merge into it added both adapters, for
     both (logits 0.03 off on the tiny model; found by the RL V2 feature-pair list, rl_v2.md). Now the sharing layers
     get a GPU buffer and every other layer stays in place; in place, as the buffer and in place under
     ``batch_invariant`` the no-grad forwards inside ``decode_merged`` (and the learner's ``train_merged_bi_lora``
     grad forwards) are the unmerged ones (1% of the RL adapters' effect; bf16 10%), the weights are back after each
     scope, and with ``--real`` + BI the decode-merged text logits == the train-merged ones and pi_old (no-grad merged
     ``teacher_forced_logprobs``) == pi_theta (unmerged and premerged) bit for bit (KL 0).

Modes: default = a tiny random PersonaPlex ``LMModel`` (real class, 4 layers, k 2) with the real Mimi, CPU, ~1 min;
``--real`` = the released 7B on one GPU (k 8, LoRA r128, bf16), ~3 min. ``--mutant M`` breaks one thing and must FAIL
(exit != 0): ``merge`` (the SFT adapter folded into the shared frozen weights), ``no_branch`` (the policy ignores the
overlay's branch), ``branch_frozen`` (branch LoRA left out of the optimizer), ``trunk_hidden`` (the depformer reads the
trunk), ``save_drops_branch`` (the checkpoint loses the branch keys), ``context_trunk_only`` (``set_lm_context``, the
rollouts' KV context change, misses the branch), ``double_add`` (shared frozen weights merged in place, as before
the fix: [5]); ``--real`` only: ``compile_fused`` (the fused ``addmm`` also under compile), ``stale_b1``
(``load_policy`` keeps the B=1 CUDA graphs captured before the stack).

    ./hpc-venv.py --cluster i6-rz moshi_family_venv_v1 --sh 'cd <setup> && python \
        recipe/i6_experiments/users/dorian_koch/speech_llm/tests/model_parity/check_speech_branch_rl.py \
        [--real] [--mutant M]'
"""

import argparse
import gc
from collections import Counter
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/: _tiny_ppx

import torch

from speech_llm.full_duplex.moshi_family.build import LoraConfig
from speech_llm.full_duplex.moshi_family.modules import lora as lora_mod
from speech_llm.full_duplex.moshi_family.modules.lora import LoRALinear, adapters_disabled, decode_merged
from speech_llm.full_duplex.moshi_family.modules.transformer import StreamingMultiheadAttention
from speech_llm.full_duplex.moshi_family.modules import speech_branch as sb
from speech_llm.full_duplex.internal_models.personaplex import engine, finetune_launcher
from speech_llm.full_duplex.internal_models.personaplex.models import LMGen
from speech_llm.full_duplex.internal_models.personaplex.engine import (  # bound before a mutant replaces the module's
    _reopen_streaming,
)
from speech_llm.full_duplex.internal_models.personaplex.models import lm as ppx_lm
from speech_llm.full_duplex.internal_models.personaplex.offline import warmup
from speech_llm.full_duplex.moshi_family.rl import lora_utils
from speech_llm.full_duplex.moshi_family.rl.lora_utils import (  # bound before a mutant replaces the module's
    combined_lora_state,
)
from speech_llm.full_duplex.moshi_family.rl.rollouts import ppx_rollout
from speech_llm.full_duplex.moshi_family.rl.rollouts.ppx_rollout import teacher_forced_logprobs
from speech_llm.full_duplex.moshi_family.rl.v2 import launcher_v2
from speech_llm.full_duplex.moshi_family.rl.v2.model import load_policy
from speech_llm.full_duplex.moshi_family.training.train_loop import is_lora_param, save_trained_params
from speech_llm.full_duplex.moshi_family.training.train_perf import apply_train_perf
from speech_llm.full_duplex.common.rl_spec.components import (
    FastTrainPerf,
    HistoricTrainPerf,
    PersonaPlexModel,
    T1Sampler,
)

from _tiny_ppx import install_tiny_loaders  # noqa: E402

MUTANTS = ["merge", "no_branch", "branch_frozen", "trunk_hidden", "save_drops_branch", "context_trunk_only",
           "compile_fused", "stale_b1", "double_add"]  # fmt: skip
LATE = ("no_branch", "stale_b1")  # installed after the reference engine is built
ap = argparse.ArgumentParser()
ap.add_argument("--real", action="store_true")
ap.add_argument("--mutant", choices=MUTANTS)
args = ap.parse_args()

DEV = "cuda" if args.real else "cpu"
K = 8 if args.real else 2
RANK = 128 if args.real else 4
B, T = 2, (40 if args.real else 16)
HF_REPO = "nvidia/personaplex-7b-v1"


if not args.real:  # the tiny LM wherever the released checkpoint would load (the real Mimi and tokenizer stay)
    install_tiny_loaders(patch_hf_download=False)

g = torch.Generator().manual_seed(1)
CODES = torch.randint(0, 50, (B, 17, T), generator=g)
CODES[:, 0] = torch.randint(0, 100, (B, T), generator=g)
CODES = CODES.to(DEV)
TARGET = torch.randint(4, 100, (B, 1, T), generator=g).to(DEV)  # the "sampled" text tokens (never PAD)


def sft_overlay(tmp: Path) -> Path:
    """An SFT adapter with a speech branch from the PersonaPlex launcher itself (``_load_model`` + ``_set_trainable``,
    ``speech_branch_layers`` K), every adapter moved; saved with its ``config.json`` as a checkpoint is."""
    knobs = SimpleNamespace(hf_repo=HF_REPO, train_scope="lora", user_text_loss_weight=None,
                            user_text_input_stream=False, user_text_layer=None, speech_branch_layers=K,
                            lora_frozen_bottom_layers=0, lora_rank=RANK, lora_scaling=2.0, grad_ckpt=True,
                            contiguous_step_inputs=False,
                            fused_causal_attention=False, fused_lora_add=False)  # fmt: skip
    model, _head, _stream = finetune_launcher._load_model(knobs, device=DEV, log=print)
    finetune_launcher._set_trainable(model, knobs, fsdp=False, log=print)
    with torch.no_grad():
        for i, (name, p) in enumerate(model.named_parameters()):
            if "lora_B" in name:
                p.normal_(0, 0.02, generator=torch.Generator(p.device).manual_seed(i))
    path = tmp / "sft" / "lora.safetensors"
    saved = save_trained_params(path, model, predicate=is_lora_param)
    assert sb.branch_layers(saved) == K, sorted(saved)[:3]
    (path.parent / "config.json").write_text(json.dumps({"lora": {"enable": True, "rank": RANK, "scaling": 2.0}}))
    return path


def b1_tokens(model: engine.PersonaPlexModel) -> torch.Tensor:
    """``model``'s B=1 streaming state as it stands (on CUDA: its captured graphs), reset in place (the warm-up's
    unseeded samples out of its caches; the graphs stay), stepped on the user codes and sampled (seeded); before
    :func:`outputs` closes it."""
    model.lm_gen.reset_streaming()
    torch.manual_seed(0)
    out = []
    with torch.no_grad():
        for t in range(T):
            tok = model.lm_gen.step(CODES[:1, 9:17, t : t + 1])
            if tok is not None:
                out.append(tok.cpu())
    return torch.cat(out, -1)


def outputs(model: engine.PersonaPlexModel) -> dict[str, torch.Tensor]:
    """``forward_train`` text / audio logits and the forced ``LMGen`` ones of an engine's LM (streaming closed)."""
    engine._leave_streaming(model.mimi, model.other_mimi, model.lm_gen)
    lm = model.lm_gen.lm_model
    with torch.no_grad():
        o = lm.forward_train(CODES)
        out = {"train_text": torch.nan_to_num(o.text_logits.float()), "train_audio": torch.nan_to_num(o.logits.float())}
        gen = LMGen(lm, device=DEV, use_sampling=False, return_logits=True)
        text, audio = [], []
        with gen.streaming(B):
            for t in range(T):
                _, logits = gen.step(input_tokens=CODES[:, 9:17, t : t + 1], moshi_tokens=CODES[:, 1:9, t : t + 1],
                                     text_token=CODES[:, 0, t])  # fmt: skip
                if logits is not None:
                    text.append(logits[0].float())
                    audio.append(logits[1].float())
    out["stream_text"], out["stream_audio"] = torch.stack(text), torch.stack(audio)
    return {k: v.cpu() for k, v in out.items()}


def diff(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> str:
    return ", ".join(f"{k} {(a[k] - b[k]).abs().max().item():.3g}" for k in a)


def eval_engine(overlay: Path, rank: int) -> engine.PersonaPlexModel:
    """The eval path: ``PersonaPlexModel`` with ``overlay`` (re-attaches its branch) and a LoRA of ``rank``; frozen as
    the policy's frozen weights and stacked SFT adapter are (``requires_grad`` picks another matmul path for the
    depformer's strided step inputs, ulp apart)."""
    model = engine.PersonaPlexModel(HF_REPO, device=DEV, overlay=str(overlay), lora=LoraConfig(rank=rank, scaling=2.0))
    model.lm_gen.lm_model.requires_grad_(False)
    return model


def grads(lm: ppx_lm.LMModel, loss: torch.Tensor) -> dict[str, float]:
    """Gradient norm per group of LoRA tensors after ``loss.backward()``: the branch, the trunk's top-k layers."""
    lm.zero_grad(set_to_none=True)
    loss.backward()
    top = tuple(f"transformer.layers.{i}." for i in range(len(lm.transformer.layers) - K, len(lm.transformer.layers)))
    out = {"branch": 0.0, "trunk_top": 0.0}
    for name, p in lm.named_parameters():
        if is_lora_param(name) and p.grad is not None:
            key = "branch" if name.startswith("speech_branch.") else "trunk_top" if name.startswith(top) else None
            if key:
                out[key] += float(p.grad.float().square().sum())
    lm.zero_grad(set_to_none=True)
    return out


def apply_mutant() -> None:
    if args.mutant == "merge":  # the SFT delta folded into each layer's frozen weight, shared trunk <-> branch
        import safetensors.torch as st

        def merged(lm: torch.nn.Module, path: str) -> dict:
            sft = st.load_file(path)
            for name, m in lm.named_modules():
                if isinstance(m, LoRALinear):
                    a, b = sft[f"{name}.lora_A.weight"], sft[f"{name}.lora_B.weight"]
                    w = m.frozen_W.weight
                    with torch.no_grad():
                        w.copy_((w.float() + (b.to(w.device).float() @ a.to(w.device).float()) * m.scaling).to(w.dtype))
            return sft

        lora_utils.stack_init_lora = merged
    elif args.mutant == "no_branch":  # installed after the reference engine attached its branch
        sb.overlay_branch_layers = lambda overlay: 0
    elif args.mutant == "branch_frozen":
        orig = lora_utils.trainable_lora_params

        def no_branch_params(lm: torch.nn.Module, lm_b: torch.nn.Module | None) -> tuple[list, list]:
            params, names = orig(lm, lm_b)
            keep = [i for i, n in enumerate(names) if not n.startswith("speech_branch.")]
            for i in set(range(len(names))) - set(keep):
                params[i].requires_grad = False
            return [params[i] for i in keep], [names[i] for i in keep]

        lora_utils.trainable_lora_params = no_branch_params
    elif args.mutant == "trunk_hidden":  # the depformer reads the trunk's hidden
        orig_hidden = sb.hidden_states
        ppx_lm.hidden_states = lambda lm, x, **kw: (lambda h: (h, h))(orig_hidden(lm, x, **kw)[0])
    elif args.mutant == "context_trunk_only":  # the rollouts' KV context change misses the branch
        from speech_llm.full_duplex.moshi_family.modules.transformer import set_attention_context

        def trunk_only(lm_model: ppx_lm.LMModel, context: int | None) -> None:
            set_attention_context(lm_model.transformer, context)
            lm_model.context = context

        ppx_rollout.set_lm_context = trunk_only
    elif args.mutant == "save_drops_branch":
        orig_combined = lora_utils.combined_lora_state

        def dropped(sft: dict, rl: dict) -> dict:
            return {k: v for k, v in orig_combined(sft, rl).items() if not k.startswith("speech_branch.")}

        lora_utils.combined_lora_state = dropped
    elif args.mutant == "compile_fused":  # LoRALinear._forward before the fix: the fused addmm on every path

        def fused_always(self: LoRALinear, x: torch.Tensor, base: torch.Tensor | None = None) -> torch.Tensor:
            base = self._base(x) if base is None else base
            h = self.lora_A(x)
            out = torch.addmm(base.reshape(-1, base.shape[-1]), h.reshape(-1, h.shape[-1]), self.lora_B.weight.t(),
                              alpha=self.scaling)  # fmt: skip
            return out.view(base.shape)

        LoRALinear._forward = fused_always
    elif args.mutant == "stale_b1":  # load_policy without the re-open after the stack (its warm-up replays the graphs)
        engine._reopen_streaming = lambda model, B: None
    elif args.mutant == "double_add":  # enable_decode_merge before the fix: shared frozen weights merged in place
        lora_mod._shares_frozen = lambda layers: [False] * len(layers)


def main() -> None:
    if args.mutant not in LATE:
        apply_mutant()
    # removed on any exit: a --mutant run is expected to fail mid-way
    with tempfile.TemporaryDirectory(prefix="check_speech_branch_rl_") as d:
        overlay = run(Path(d))
        gc.collect()  # [1]-[3]'s models gone before [5] loads three more (--real: one 80 GB card)
        if args.real:
            torch.cuda.empty_cache()
        merged_decode(overlay)
    print("OK")


def run(tmp: Path) -> Path:
    overlay = sft_overlay(tmp)
    if args.real:
        torch.cuda.empty_cache()

    # [1] the policy at step 0 == the eval engine on the SFT overlay
    ref_engine = eval_engine(overlay, RANK)
    ref = outputs(ref_engine)
    del ref_engine
    spec = PersonaPlexModel(hf_repo=HF_REPO, sampler=T1Sampler(), perf=HistoricTrainPerf(), lora_rank=RANK,
                            init_lora=str(overlay), context_frames=3000 if args.real else 64, stable_softmax=True,
                            stack_init_lora=True)  # fmt: skip
    if args.mutant in LATE:
        apply_mutant()
    torch.manual_seed(0)
    policy = load_policy(spec, SimpleNamespace(device=DEV, log=print))
    lm = policy.lm
    assert getattr(lm, sb.ATTR, None) is not None, "[1] the policy has no speech branch"
    live_b1 = b1_tokens(policy.model)
    _reopen_streaming(policy.model, 1)  # a B=1 state opened and warmed up afresh, on the finished policy
    warmup(policy.model.mimi, policy.model.other_mimi, policy.model.lm_gen, DEV, policy.model.frame_size)
    fresh_b1 = b1_tokens(policy.model)
    assert live_b1.shape == fresh_b1.shape and torch.equal(live_b1, fresh_b1), (
        f"[1] the engine's B=1 state is not the policy's (stale CUDA graphs?): {live_b1.shape} vs {fresh_b1.shape}, "
        f"{(live_b1 != fresh_b1).float().mean() if live_b1.shape == fresh_b1.shape else 1:.0%} of tokens differ"
    )
    got = outputs(policy.model)
    assert all(torch.equal(ref[k], got[k]) for k in ref), f"[1] policy at step 0 != the engine: {diff(ref, got)}"
    ctx0 = lm.context
    ppx_rollout.set_lm_context(lm, 7)  # what stream_scope / merged-row calls do before re-opening the KV caches
    attn = [
        m for stack in sb.temporal_stacks(lm) for m in stack.modules() if isinstance(m, StreamingMultiheadAttention)
    ]
    ctxs = {m.context for m in attn}
    assert ctxs == {7}, f"[1] set_lm_context left attention contexts {ctxs} (the branch's?)"
    ppx_rollout.set_lm_context(lm, ctx0)
    print(f"[1] step 0: policy (k={K}, SFT adapter stacked) == eval engine, train + streaming logits bit-identical; "
          "the rollouts' context change reaches the branch; B=1 engine state is the policy's")  # fmt: skip

    # [2] loss scope through the real loss forwards, on moved RL adapters (B = 0 gives A no gradient)
    branch_names = {n for n, _ in lm.named_parameters() if n.startswith("speech_branch.") and is_lora_param(n)}
    assert branch_names and branch_names <= set(policy.lora_names), (
        f"[2] {len(branch_names - set(policy.lora_names))} of {len(branch_names)} branch LoRA tensors not trained"
    )
    with torch.no_grad():
        for i, p in enumerate(policy.lora_params):
            if "lora_B" in policy.lora_names[i]:
                p.normal_(0, 0.02, generator=torch.Generator(p.device).manual_seed(i))
    codes = torch.cat([CODES, TARGET], dim=1)
    with torch.enable_grad():
        logp, mask = teacher_forced_logprobs(lm, codes)
        g_text = grads(lm, -(logp * mask).sum())
        out = finetune_launcher._ForwardTrain(lm)(CODES)
        audio = torch.nan_to_num(out.logits.float())  # [B, dep_q, T, card]
        g_audio = grads(lm, audio.logsumexp(-1).mean())
    assert g_text["branch"] == 0.0 and g_text["trunk_top"] > 0, f"[2] GRPO text log-probs: {g_text}"
    assert g_audio["trunk_top"] == 0.0 and g_audio["branch"] > 0, f"[2] audio CE: {g_audio}"
    print(f"[2] loss scope: text -> trunk top-{K} only {g_text}; audio -> branch only {g_audio}; "
          f"{len(branch_names)} branch LoRA tensors trained")  # fmt: skip

    trained = outputs(policy.model)
    eff = max((ref[k] - trained[k]).abs().max().item() for k in trained)

    # [4] the runs' fast paths: fused LoRA add + compiled depformer step, with the stacked adapter
    if args.real:
        apply_train_perf(lm, fused_lora_add=True, compile_depformer=True)
        fast = outputs(policy.model)
        worst = max((fast[k] - trained[k]).abs().max().item() for k in trained)
        assert worst * 10 < eff, f"[4] fused + compiled ({eff=:.3g}): {diff(fast, trained)}"
        lm.compile_depformer_step = False
        for m in lm.modules():
            if isinstance(m, LoRALinear):
                m.fused_add = False
        print(f"[4] fused LoRA add + compiled depformer step: compiles; max diff {worst:.2g} vs RL's effect {eff:.2g}")

    # [3] the saved checkpoint (SFT + RL, rank 2r) re-attaches through the engine
    opt = torch.optim.AdamW(policy.lora_params, lr=0.0)
    out_dir = tmp / "rl"
    launcher_v2.save_checkpoint(out_dir, 1, policy=policy, optimizer=opt, lora_name="rl_lora.safetensors",
                                rng_extra=lambda: {}, log=print)  # fmt: skip
    (ckpt,) = [d for d in out_dir.rglob("lora.safetensors") if d.parent.name != "sft"]
    assert sb.overlay_branch_layers(str(ckpt)) == K, f"[3] the checkpoint holds no k={K} branch: {ckpt}"
    rl_state = {n: p.detach().cpu() for n, p in zip(policy.lora_names, policy.lora_params, strict=True)}
    want = combined_lora_state(policy.init_sft, rl_state)
    del policy, lm, opt
    if args.real:
        torch.cuda.empty_cache()
    model = eval_engine(ckpt, 2 * RANK)
    got_state = {k: v.cpu() for k, v in model.lm_gen.lm_model.state_dict().items() if is_lora_param(k)}
    assert set(got_state) == set(want), f"[3] adapter keys: {sorted(set(got_state) ^ set(want))[:4]}"
    bad = [k for k in want if not torch.equal(got_state[k], want[k].to(got_state[k].dtype))]
    assert not bad, f"[3] {len(bad)} adapter tensors != SFT + RL: {bad[:4]}"
    again = outputs(model)
    # not bit-exact: rank 2r sums SFT + RL in one product (bf16 in --real: a few % of RL's effect after 32 layers)
    worst = max((again[k] - trained[k]).abs().max().item() for k in trained)
    assert worst * (10 if args.real else 100) < eff, f"[3] round trip ({eff=:.3g}): {diff(again, trained)}"
    print(f"[3] round trip: {ckpt.name} (rank {2 * RANK}) re-attaches k={K}; max diff {worst:.2g} vs RL's effect "
          f"{eff:.2g}")  # fmt: skip
    return overlay


def train_logits(lm: ppx_lm.LMModel) -> dict[str, torch.Tensor]:
    o = lm.forward_train(CODES)
    return {"text": torch.nan_to_num(o.text_logits.float()), "audio": torch.nan_to_num(o.logits.float())}


def merged_decode(overlay: Path) -> None:
    """[5] ``decode_merged_lora`` (``load_policy``'s ``_fast_train_perf``) on the branch policy: in place, as the GPU
    buffer, and in place under ``batch_invariant``. The layers sharing a frozen weight (branch + trunk twin) get a GPU
    buffer, the others stay in place; the no-grad forwards inside ``decode_merged`` and the grad forwards inside
    ``train_merged_bi_lora`` are the unmerged ones (``--real`` + BI: decode == trainer bit for bit, the KL-0 property),
    and the weights are back after each scope."""
    for inplace, bi in ((True, False), (False, False), (True, True)):
        perf = FastTrainPerf(contiguous_step_inputs=False, fused_causal_attention=bi, fused_lora_add=False,
                             depformer_skip_masked=False, decode_attention=bi, decode_merged_lora=True,
                             decode_merged_lora_inplace=inplace, batch_invariant=bi)  # fmt: skip
        spec = PersonaPlexModel(hf_repo=HF_REPO, sampler=T1Sampler(), perf=perf, lora_rank=RANK, init_lora=str(overlay),
                                context_frames=3000 if args.real else 64, stable_softmax=True, stack_init_lora=True)
        how = ("in place" if inplace else "GPU buffer") + (", batch_invariant" if bi else "")
        torch.manual_seed(0)
        policy = load_policy(spec, SimpleNamespace(device=DEV, log=print))
        engine._leave_streaming(policy.model.mimi, policy.model.other_mimi, policy.model.lm_gen)
        lm = policy.lm
        with torch.no_grad():
            for i, p in enumerate(policy.lora_params):
                if "lora_B" in policy.lora_names[i]:
                    p.normal_(0, 0.02, generator=torch.Generator(p.device).manual_seed(i))
            plain = train_logits(lm)
            with adapters_disabled(lm):
                eff = max((train_logits(lm)[k] - plain[k]).abs().max().item() for k in plain)
            with decode_merged(lm, batch=B, kind="knowledge"):
                merged = train_logits(lm)
            after = train_logits(lm)
        worst = max((merged[k] - plain[k]).abs().max().item() for k in plain)
        assert worst * (10 if args.real else 100) < eff, f"[5] merged ({how}) != unmerged: {worst:.3g}, {eff=:.3g}"
        assert all(torch.equal(after[k], plain[k]) for k in plain), f"[5] weights not restored after the scope ({how})"
        line = f"[5] merged decode ({how}): max diff {worst:.2g} vs RL's effect {eff:.2g}; restored"
        if bi:  # the learner's merge (fwd_theta), with gradients
            with lora_mod.train_merged_bi_lora(lm):
                trained = {k: v.detach() for k, v in train_logits(lm).items()}
            with torch.no_grad():
                again = train_logits(lm)
            tw = max((trained[k] - plain[k]).abs().max().item() for k in plain)
            dt = (trained["text"] - merged["text"]).abs().max().item()  # the text head (the depformer is not BI)
            assert tw * (10 if args.real else 100) < eff, f"[5] train merge ({how}) != unmerged: {tw:.3g}, {eff=:.3g}"
            assert all(torch.equal(again[k], plain[k]) for k in plain), "[5] weights not restored after train merge"
            if args.real:
                assert dt == 0.0, f"[5] {how}: rollout (decode merge) != learner (train merge) text logits: {dt:.3g}"
            line += f"; train merge max diff {tw:.2g}, decode vs train text logits {dt:.2g}"
            # pi_old (the rollout core's no-grad merged teacher-forced pass) vs pi_theta (the learner's, premerged)
            codes = torch.cat([CODES, TARGET], dim=1)
            with torch.no_grad(), decode_merged(lm):
                lp_old, mask = teacher_forced_logprobs(lm, codes)
            lp_tr = teacher_forced_logprobs(lm, codes)[0].detach()
            with lora_mod.train_merged_bi_lora(lm):
                lp_pm = teacher_forced_logprobs(lm, codes)[0].detach()
            d = (lp_pm - lp_old)[mask].float()
            kl = float((d.exp() - d - 1.0).mean())  # k3 estimate of KL(pi_old || pi_theta)
            dlp = max(float(d.abs().max()), float((lp_tr - lp_old)[mask].abs().max()))
            if args.real:
                assert dlp == 0.0, f"[5] {how}: pi_old != pi_theta: max |dlogp| {dlp:.3g}, KL {kl:.3g}"
            line += f"; pi_old vs pi_theta max |dlogp| {dlp:.2g}, KL {kl:.2g} (n={int(mask.sum())} tokens)"
        # the layers sharing a frozen weight, counted here (not by the code under test): exactly those on the buffer
        layers = [m for m in lm.modules() if isinstance(m, LoRALinear)]
        users = Counter(m.frozen_W.weight.untyped_storage().data_ptr() for m in layers)
        shared = [m for m in layers if users[m.frozen_W.weight.untyped_storage().data_ptr()] > 1]
        if inplace:
            own = sum(m._decode_base_cpu is not None for m in layers)
            assert shared and lora_mod.decode_merge_buffered(lm) == len(shared) and own == len(layers) - len(shared), (
                f"[5] {how}: {lora_mod.decode_merge_buffered(lm)} buffered, {own} in place, {len(shared)} shared"
            )
        gb = sum(m.decode_weight.numel() * m.decode_weight.element_size() for m in shared) / 2**30
        print(f"{line}; {len(shared)} shared layers on a GPU buffer ({gb:.2f} GiB)")
        del policy, lm, layers, shared
        gc.collect()
        if args.real:
            torch.cuda.empty_cache()


main()  # a --mutant run must fail (run_guards --mutants)

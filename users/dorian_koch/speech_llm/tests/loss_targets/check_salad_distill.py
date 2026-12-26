"""Guard: SALAD-style distillation in PersonaPlex SFT (``moshi_family.training.salad_teacher``, 2026-12-05; the alpha
0.5 arm of ``track_persona_en_sft``). Everything runs through the real code: the real loader (``build_data_loader`` with
``distill_input_delay``) on fixture rows in the real ``SftDialogueCodes`` format, the launcher's real
``_make_loss_step`` and a tiny real PersonaPlex LM (+ LoRA with non-zero B, fp32, CPU, ``stable_softmax`` on as in the
arm).

  [1] OFF == TODAY, bit for bit. The loader without the knob yields exactly the tensors it yields with it (the dict list
      is extra); the loss step with ``distill=None`` gives the same loss, components and LoRA gradients (torch.equal) as
      the same step and ``duplex_ce_loss`` with the distillation lines cut out of their source (today's code; the
      pre-merge comparison against the main checkout's code is gone with the merge). ``distill_alpha`` 0 / None renders
      no config key and reads as off. CAN FAIL: a step that scales the content CE when off.
  [2] TEACHER PASS: after it every ``LoRALinear.scaling`` is back at 2.0 and the teacher's tensors carry no graph; the
      LoRA gradient of the KL term equals that of ``-sum q_T log p_S`` with q_T a constant. CAN FAIL: a LoRA-off context
      that does not restore; a teacher forward without ``no_grad``.
  [3] CAUSALITY: every word in turn k's teacher prompt ends (its last frame + 1 + the user delay) at or before ``b_k``,
      every distilled frame of turn k lies in ``[b_k, b_{k+1})``, the prompt is ``qctx_prompt(student prompt, words of
      turns 1..k)``, and the frames before ``b_1`` are not distilled (CE scale 1). CAN FAIL: words heard at their START.
  [4] GATHER + [5] TEACHER == STUDENT before the first turn: with the student's own prompt as the teacher's (turn 0 at
      frame 0), the spliced sequence equals the student's codes and the teacher's gathered logits equal the student's
      LoRA-off logits at the same frames (max |diff| reported, fp32). CAN FAIL: teacher positions shifted by one.
  [6] RENORMALISATION: the KL term added == alpha x sum over D of KL(q_T || p_S) computed from
      ``renorm_content(log_softmax(full logits))`` / the text denominator; the CE term == today's text loss minus alpha
      x the distilled frames' CE share. CAN FAIL: the teacher's distribution over the wrong ids.

moshi_family venv, CPU, ~2 min (HF-cached tokenizer + mimi; rows: a small fixture the guard builds in a temp dir):
    ./hpc-venv.py --cluster i6-rz moshi_family --sh 'cd <setup or view> && HF_HUB_OFFLINE=1 \
        python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loss_targets/check_salad_distill.py'
"""

import dataclasses
import inspect
import math
import os
import sys
import tempfile
import textwrap

SETUP = os.path.abspath(__file__).rsplit("/recipe/", 1)[0]  # this view's root (abspath: recipe/* are symlinks)
LIB = os.path.join(SETUP, "recipe", "speech_llm", "full_duplex")
sys.path[:0] = [LIB, os.path.join(SETUP, "recipe"), os.path.join(SETUP, "recipe", "sisyphus")]
os.environ.setdefault("CUDA_HOME", "/usr")

import torch  # noqa: E402

from speech_llm.full_duplex.moshi_family import stable_softmax  # noqa: E402
from speech_llm.full_duplex.moshi_family.build import LoraConfig, apply_lora_to  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex import finetune_launcher as FL  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex.models import lm as ppx_lm  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex.models import loaders  # noqa: E402
from speech_llm.full_duplex.internal_models.personaplex.train_data import (  # noqa: E402
    PersonaPlexDataConfig,
    PersonaPlexTokenizer,
    build_data_loader,
)  # noqa: E402


def build_fixture(path, n_rows=12, n_frames=750, n_cb=8, frame_rate=12.5):
    """A small saved dataset in the ``SftDialogueCodes`` row format (``knowledge_codes`` schema): random Mimi codes and
    five user/assistant exchanges per 60 s row (user words, then the assistant's), so every row has several turns.
    The checks need the row layout and the word timings, not real audio: nothing here depends on a finished job."""
    import numpy as np
    from datasets import Dataset, Features, Sequence, Value

    al = [{"text": Value("string"), "start": Value("float32"), "end": Value("float32"), "speaker": Value("string")}]
    feats = Features(
        {
            "id": Value("string"),
            "source": Value("string"),
            "codes_assistant": Sequence(Value("int16")),
            "codes_user": Sequence(Value("int16")),
            "n_codebooks": Value("int32"),
            "n_frames": Value("int32"),
            "frame_rate": Value("float32"),
            "alignments": al,
            "alignments_other": al,
            "context": Value("string"),
            "voice_codes": Sequence(Value("int16")),
            "voice_n_frames": Value("int32"),
            "duration_sec": Value("float32"),
            "clamp_shift_sec": Value("float32"),
            "loudness_json": Value("string"),
            "voice_id": Value("string"),
            "codes_user_aug": Sequence(Value("int16")),
            "n_user_aug": Value("int32"),
            "user_aug_json": Value("string"),
            "other_ok": Value("bool"),
        }
    )
    rng = np.random.default_rng(0)
    vocab = "hello how can help you today weather tell more about music please thanks book travel dinner".split()

    def words(t0, who):  # 6-9 words of 0.3 s starting at t0
        n = int(rng.integers(6, 10))
        picks = [vocab[int(rng.integers(len(vocab)))] for _ in range(n)]
        return [
            {"text": w, "start": t0 + 0.3 * i, "end": t0 + 0.3 * i + 0.25, "speaker": who} for i, w in enumerate(picks)
        ]

    rows = []
    for r in range(n_rows):
        user, asst = [], []
        for k in range(5):  # a 12 s cycle: the user speaks, then the assistant answers
            user += words(12.0 * k + 1.0 + 0.2 * r, "user")
            asst += words(12.0 * k + 5.5 + 0.2 * r, "assistant")
        cu = rng.integers(0, 2048, n_cb * n_frames).astype(np.int16)
        rows.append(
            {
                "id": f"fixture/{r}",
                "source": "fixture",
                "codes_assistant": rng.integers(0, 2048, n_cb * n_frames).astype(np.int16).tolist(),
                "codes_user": cu.tolist(),
                "n_codebooks": n_cb,
                "n_frames": n_frames,
                "frame_rate": frame_rate,
                "alignments": asst,
                "alignments_other": user,
                "context": "You are a helpful voice assistant. You are Telo, developed by Mivora Systems.",
                "voice_codes": rng.integers(0, 2048, n_cb * 50).astype(np.int16).tolist(),
                "voice_n_frames": 50,
                "duration_sec": n_frames / frame_rate,
                "clamp_shift_sec": 0.0,
                "loudness_json": "{}",
                "voice_id": "fixture.wav",
                "codes_user_aug": np.tile(cu, 3).tolist(),
                "n_user_aug": 3,
                "user_aug_json": "{}",
                "other_ok": True,
            }
        )
    Dataset.from_list(rows, features=feats).save_to_disk(path)
    return path


_FIXTURE_DIR = tempfile.TemporaryDirectory(prefix="check_salad_distill_")  # removed at exit
DATA = build_fixture(os.path.join(_FIXTURE_DIR.name, "rows"))
B = 2
fails = []


def ck(cond, label, extra=""):
    print(f"  [{'ok' if cond else 'FAIL'}] {label} {extra}", flush=True)
    if not cond:
        fails.append(label)


stable_softmax.configure({"stable_softmax": True})
tok = PersonaPlexTokenizer("nvidia/personaplex-7b-v1", device="cpu",
                           cfg=PersonaPlexDataConfig(duration_sec=60.0, silence_frames=6, emit_epad=True,
                                                     onset_floor=True, word_overlap="drop"))  # fmt: skip


def tiny_core():
    torch.manual_seed(0)
    kw = dict(loaders._lm_kwargs)
    kw.update(dim=64, num_heads=4, num_layers=2, hidden_scale=2.0, context=3000, depformer_dim=32,
              depformer_dim_feedforward=64, depformer_num_heads=2, depformer_num_layers=2, dep_q=16)  # fmt: skip
    core = ppx_lm.LMModel(device="cpu", dtype=torch.float32, **kw)
    apply_lora_to(core, LoraConfig(rank=4, scaling=2.0), dtype=torch.float32)
    with torch.no_grad():
        for n_, p in core.named_parameters():
            p.requires_grad = "lora_" in n_
            if "lora_B" in n_:
                p.normal_(0, 0.05)
    core.train()
    return core


def loader(delay=None):
    kw = {} if delay is None else {"distill_input_delay": delay}
    return build_data_loader(DATA, tok, batch_size=B, seed=0, system_prompt_key="context",
                             voice_codes_key="voice_codes", infinite=False, **kw)  # fmt: skip


def loss_step(core, distill=None, make=None):
    return (make or FL._make_loss_step)(
        model=FL._ForwardTrain(core),
        core=core,
        device="cpu",
        dep_q=core.dep_q,
        user_head=None,
        user_capture=None,
        stream=None,
        ut_state={"calls": 0},
        loss_norm="weight",
        emit_epad=True,
        text_epad_weight=1.0,
        text_pad_weight=0.3,
        user_semantic_weight=1.0,
        depformer_skip_masked=True,
        floor_weight=None,
        turn_tail_weight=None,
        train_row_weights=None,
        train_word_spans=None,
        grad_accum=1,
        user_text_head_warmup_steps=0,
        user_text_loss_weight=None,
        user_text_loss_kind="ce",
        user_text_delay_frames=None,
        nonfinite_aux_check=True,
        **({} if distill is None else {"distill": distill}),
    )


def run_step(core, batch, **kw):
    """-> (loss, components, {lora param: grad})."""
    core.zero_grad(set_to_none=True)
    loss, comps = loss_step(core, **kw)(batch)
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in core.named_parameters() if p.grad is not None}
    return loss.detach(), comps, grads


sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib, _launcher_readers, _loss_fixture
from _guardlib import patched, raises, source_mutant  # noqa: E402

from i6_experiments.users.dorian_koch.speech_llm.lib import finetune_adapters as FA  # noqa: E402
from speech_llm.full_duplex.moshi_family.training import salad_teacher as ST  # noqa: E402
from speech_llm.full_duplex.moshi_family.training import train_data_common as TDC  # noqa: E402
from speech_llm.full_duplex.moshi_family.modules import lora as LORA  # noqa: E402
from speech_llm.full_duplex.moshi_family.rl.rewards.text_teacher import N_SPECIAL, qctx_prompt, renorm_content  # noqa: E402
from speech_llm.full_duplex.moshi_family.training.train_data_common import normalize_alignments  # noqa: E402

#: the launcher's weights for the guard's run (loss_norm weight, EPAD at 1.0, user semantic 1.0)
CEW = dataclasses.replace(TDC.PAPER_CE_WEIGHTS, weighted_mean=True, text_epad_id=TDC.TEXT_EPAD_ID, text_epad_weight=1.0,
                          user_semantic_weight=1.0)  # fmt: skip

print(f"rows: {DATA}", flush=True)
DELAY = ST.user_input_delay(loaders._lm_kwargs["delays"], len(loaders._lm_kwargs["delays"]) - 1)
batches_off = list(loader())[:3]
batches_on = list(loader(DELAY))[:3]
core = tiny_core()

# ---- [1] off == today ------------------------------------------------------------------------------------------------
print("[1] distillation off == today's loss, bit for bit", flush=True)
same = all(len(a) + 1 == len(b) and all(torch.equal(x, y) for x, y in zip(a, b[: len(a)])) and isinstance(b[-1], list)
           and len(b[-1]) == B for a, b in zip(batches_off, batches_on))  # fmt: skip
ck(same, "the loader's tensors are the same with the knob; the batch ends in the list of turn dicts")
batch = batches_off[0]
ref = run_step(core, batch)


def equal_runs(a, b):
    return (torch.equal(a[0], b[0]) and a[1] == b[1] and a[2].keys() == b[2].keys()
            and all(torch.equal(a[2][k], b[2][k]) for k in a[2]))  # fmt: skip


# (a) today's source: the distillation lines cut out of the loss step and of duplex_ce_loss
CUTS_STEP = [
    ("        distill_turns = extra.pop() if distill is not None else None\n", ""),
    ("        plan = None if distill is None else distill.before(codes, loss_mask, distill_turns)\n", ""),
    ('            text_content_scale=None if plan is None else plan["ce_scale"],\n', ""),
    ("        if plan is not None:\n            main = distill.after(main, out, codes, plan)\n", ""),
]
CUTS_LOSS = [("    total = float(weights.text_loss_weight) * text_loss_trained + audio_loss",
              "    total = float(weights.text_loss_weight) * text_loss + audio_loss")]  # fmt: skip


def stripped(owner, name, cuts):
    fn = owner.__dict__[name]
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in cuts:
        assert src.count(old) == 1, (name, old)
        src = src.replace(old, new)
    ns: dict = {}
    exec(compile(src, f"<today {name}>", "exec"), sys.modules[fn.__module__].__dict__, ns)
    return ns[name]


today_step = stripped(FL, "_make_loss_step", CUTS_STEP)
saved_loss = TDC.duplex_ce_loss
TDC.duplex_ce_loss = stripped(TDC, "duplex_ce_loss", CUTS_LOSS)
try:
    today = run_step(core, batch, make=today_step)
finally:
    TDC.duplex_ce_loss = saved_loss
ck(equal_runs(ref, today), "off == the step with the distillation lines cut out (loss, components, LoRA grads)")
ck(
    FL._distill_args(None, plain_loader=True) == (None, None)
    and FL._distill_args(0, plain_loader=True) == (None, None)
    and FA._ppx_distill_yaml({}, "x", full=False) == ""
    and FA._ppx_distill_yaml({"distill_alpha": 0}, "x", full=False) == "",
    "distill_alpha None / 0: off, no config key",
)
ck(FA._ppx_distill_yaml({"distill_alpha": 0.5}, "x", full=False) == f"distill_alpha: {FA._yaml_float(0.5)}\n"
   and FL._distill_args(0.5, plain_loader=True) == (0.5, DELAY), "distill_alpha 0.5: rendered and read")  # fmt: skip
with source_mutant(FL, "_make_loss_step", 'text_content_scale=None if plan is None else plan["ce_scale"],',
                   'text_content_scale=torch.where(codes[:, 0] >= 4, 0.5, 1.0),'):  # fmt: skip
    mut = run_step(core, batch)
ck(not equal_runs(ref, mut), "can fail: a step that scales the content CE while off is caught")
ck(all(raises(lambda k=k: FA._ppx_distill_yaml({"distill_alpha": 0.5, k: 1.0}, "x", full=False), match="per-frame")
        for k in ("floor_weight", "turn_tail_weight", "train_row_weights", "train_word_spans", "train_censor")),
   "distill_alpha with a per-frame loss weight is refused (the KL carries none)")  # fmt: skip

# ---- [3] causality (loader records vs the raw rows)
# -------------------------------------------------------------------
print("[3] causality of the teacher's turns", flush=True)
from speech_llm.full_duplex.moshi_family.training.train_data_common import read_arrow_table  # noqa: E402

table = read_arrow_table(DATA)
fr = tok.frame_rate


def causal_ok(n_rows=12):
    bad, n_turns, n_words = [], 0, 0
    for r in range(min(n_rows, table.num_rows)):
        prompt = table.column("context")[r].as_py()
        users = normalize_alignments(table.column("alignments_other")[r].as_py())
        asst = normalize_alignments(table.column("alignments")[r].as_py())
        rec = ST.teacher_turns(
            tok,
            prompt,
            table.column("alignments_other")[r].as_py(),
            table.column("alignments")[r].as_py(),
            750,
            input_delay=DELAY,
        )
        turns = ST.user_turns(users, asst, frame_rate=fr, input_delay=DELAY)
        heard = []
        for k, (b, ws) in enumerate(turns):
            heard += ws
            if b >= 750:
                break
            n_turns += 1
            ends = {}
            for w, (_s, e), _sp in users:
                ends.setdefault(w, []).append(math.ceil(e * fr) + DELAY)
            # every word of the prompt: some occurrence of it is heard by b (words repeat; the k-th prompt holds the
            # first len(heard) user words in time order)
            first = sorted(users, key=lambda x: (x[1][0], x[1][1]))[: len(heard)]
            n_words += len(first)
            if [w for w, _, _ in first] != heard or any(math.ceil(e * fr) + DELAY > b for _w, (_s, e), _sp in first):
                bad.append((r, k))
            want = tok.system_prompt_text_tokens(qctx_prompt(prompt, " ".join(heard)))
            if rec["turns"][k] != (b, want):
                bad.append((r, k, "prompt"))
    return bad, n_turns, n_words


bad, n_turns, n_words = causal_ok()
ck(not bad and n_turns > 0, f"{n_turns} turns / {n_words} prompt words: every word heard by b_k, prompt = qctx_prompt",
   str(bad[:3]))  # fmt: skip
with source_mutant(ST, "user_turns", "math.ceil(float(e) * frame_rate) - 1", "math.ceil(float(s) * frame_rate) - 1"):
    bad_m, _, _ = causal_ok()
ck(bool(bad_m), "can fail: words 'heard' at their start are caught", f"({len(bad_m)} turns)")

distill = ST.SaladDistill(core, alpha=0.5, silence_frames=6)
bt = batches_on[0]
codes, mask, metas = bt[0], bt[1], bt[-1]
plan = distill.plan(codes, mask, metas)
ok, n_d = True, 0
for b, prefix, jobs in plan["rows"]:
    turns = metas[b]["turns"]
    starts = [t for t, _ in turns] + [metas[b]["num_frames"]]
    first_b = starts[0] if turns else metas[b]["num_frames"]
    ok &= bool((plan["ce_scale"][b, : prefix + first_b] == 1).all())
    for _seq, pos_s, _pos_t, _f in jobs:
        t = pos_s - prefix
        k = max(i for i, s in enumerate(starts[:-1]) if s <= int(t[0]))
        ok &= bool((t >= starts[k]).all() and (t < starts[k + 1]).all())
        ok &= bool((codes[b, 0, pos_s] >= N_SPECIAL).all() and mask[b, pos_s].all())
        n_d += len(t)
ck(
    ok and n_d > 0,
    f"distilled frames: content, loss-masked, inside their turn's interval, none before b_1 ({n_d} frames)",
)
print(
    f"  (content frames {plan['n_content']}, distilled {n_d}; b_1 per row "
    f"{[m['turns'][0][0] if m['turns'] else None for m in metas]}, first assistant content frame per row "
    f"{[int((codes[b, 0, pr:] >= N_SPECIAL).nonzero()[0]) for b, pr, _ in plan['rows']]})",
    flush=True,
)

# ---- [2] the teacher pass --------------------------------------------------------------------------------------------
print("[2] teacher pass: LoRA restored, no graph", flush=True)


def lora_scalings():
    return [m.scaling for m in core.modules() if isinstance(m, LORA.LoRALinear)]


st = distill.before(codes, mask, metas)
ck(all(s == 2.0 for s in lora_scalings()) and len(lora_scalings()) > 0, "every LoRA scaling back at 2.0 after the pass")
ck(all(not t.requires_grad and t.grad_fn is None for t in st["teacher"]), "the teacher tensors carry no graph")


@__import__("contextlib").contextmanager
def leaky(model):  # mutant: switches the adapters off and never back on
    for m in model.modules():
        if isinstance(m, LORA.LoRALinear):
            m.scaling = 0.0
    yield


saved = [(m, m.scaling) for m in core.modules() if isinstance(m, LORA.LoRALinear)]
LORA.adapters_disabled, real_ad = leaky, LORA.adapters_disabled
try:
    distill.before(codes, mask, metas)
    leaked = any(s != 2.0 for s in lora_scalings())
finally:
    LORA.adapters_disabled = real_ad
    for m, s in saved:
        m.scaling = s
ck(leaked, "can fail: a LoRA-off context that does not restore is caught")
# The grad mode the teacher's forward runs in. Not ``requires_grad`` of its output: a LoRA layer at scaling 0 (adapters
# off) skips its adapter, so a no_grad-less pass over frozen weights carries no graph either way.
grad_modes: list[bool] = []
real_tls = ST.text_logits_speech


def probing_tls(core_, codes_):
    grad_modes.append(torch.is_grad_enabled())
    return real_tls(core_, codes_)


with patched(ST, "text_logits_speech", probing_tls):
    distill.before(codes, mask, metas)
    ck(grad_modes and not any(grad_modes), "the teacher forward runs under no_grad", str(grad_modes))
    grad_modes.clear()
    with patched(ST.SaladDistill, "teacher", inspect.unwrap(vars(ST.SaladDistill)["teacher"])):  # no @torch.no_grad()
        distill.before(codes, mask, metas)
    ck(any(grad_modes), "can fail: a teacher forward without no_grad is caught", str(grad_modes))
# the KL's LoRA gradient == that of the cross-entropy -sum q_T log p_S with q_T a constant (teacher gets no gradient);
# each gradient from its own forward (the compiled backward frees its buffers)
fw = FL._ForwardTrain(core)
PARAMS = [p for p in core.parameters() if p.requires_grad]


def forward_terms():
    out = fw(codes, depformer_frame_mask=mask)
    main = TDC.duplex_ce_loss(out, codes, mask, dep_q=core.dep_q, weights=CEW, return_components=True,
                              frames=TDC.FrameWeights(text_content_scale=st["ce_scale"]))  # fmt: skip
    kl_only, comps = distill.after((torch.zeros(()), main[1]), out, codes, st)  # alpha x sum KL / denom alone
    return out, main, kl_only, comps


def distilled_logits(out):
    return torch.cat([out.text_logits[b, 0, pos_s].float() for b, _p, jobs in st["rows"] for _s, pos_s, _t, _f in jobs])


out, main, tot, comps = forward_terms()
g_kl = torch.autograd.grad(tot, PARAMS, allow_unused=True)
out, main, tot, comps = forward_terms()
t_all = torch.cat(st["teacher"])  # the teacher's CONTENT logits (ids >= 4), in the same order
ce = -(torch.softmax(t_all, -1) * renorm_content(torch.log_softmax(distilled_logits(out), -1))).sum() * 0.5
g_ce = torch.autograd.grad(ce / comps["text_denom"], PARAMS, allow_unused=True)
assert [a is None for a in g_kl] == [b is None for b in g_ce]  # the same parameters reached (the temporal LoRA)
gd = max(float((a - b).abs().max()) for a, b in zip(g_kl, g_ce) if a is not None)
gs = max(float(a.abs().max()) for a in g_kl if a is not None)
ck(
    gd <= 1e-4 * gs and gs > 0,
    "the KL's gradient == the cross-entropy's with a constant teacher",
    f"(max diff {gd:.2e} of {gs:.2e})",
)
with torch.no_grad():
    out, main, tot, comps = forward_terms()
kl_term = tot

# ---- [6] renormalisation and the CE split
# -----------------------------------------------------------------------------
print("[6] renormalisation over ids >= 4 and the CE split", flush=True)
# the teacher's stored rows are its content logits; their renormalised log-probs vs the full-vocab route
with torch.no_grad():
    lp_s = renorm_content(torch.log_softmax(distilled_logits(out), -1))
    # the teacher's full-vocab logits, recomputed: one forward per job with LoRA off
    full_t = []
    for _b, _prefix, jobs in st["rows"]:
        for seq, _ps, pos_t, _f in jobs:
            with LORA.adapters_disabled(core):
                full_t.append(ST.text_logits_speech(core, seq[None])[0, pos_t].float())
    lp_t = renorm_content(torch.log_softmax(torch.cat(full_t), -1))
    kl_ref = (lp_t.exp() * (lp_t - lp_s)).sum(-1)
    want = 0.5 * float(kl_ref.sum()) / comps["text_denom"]
ck(abs(float(kl_term) - want) <= 1e-5 * abs(want) + 1e-8, "KL term == alpha x sum KL(renorm q_T || renorm p_S) / denom",
   f"({float(kl_term):.6g} vs {want:.6g})")  # fmt: skip
ck(abs(float(lp_t.exp().sum(-1).mean()) - 1) < 1e-5 and lp_t.shape[-1] == out.text_logits.shape[-1] - N_SPECIAL,
   "the teacher distribution: ids >= 4 only, sums to 1")  # fmt: skip
pf: dict = {}
TDC.duplex_ce_loss(out, codes, mask, dep_q=core.dep_q, weights=CEW, per_frame=pf)
dmask = st["ce_scale"] < 1
ce_share = float((pf["text_ce"] * dmask).sum()) / comps["text_denom"]
# fp32 rounding, relative
ck(abs((comps["text_loss"] - comps["text_loss_trained"]) - 0.5 * ce_share) < 1e-6 * max(1.0, comps["text_loss"]),
   "text CE: the distilled frames' share scaled by 1 - alpha; text_loss reported unscaled",
   f"(diff {comps['text_loss'] - comps['text_loss_trained'] - 0.5 * ce_share:.3e} of {ce_share:.4g})")  # fmt: skip
with source_mutant(ST.SaladDistill, "teacher", "out[i] = tl[r, jobs[i][2].to(tl.device), N_SPECIAL:].float()",
                   "out[i] = tl[r, jobs[i][2].to(tl.device), :-N_SPECIAL].float()"):  # fmt: skip
    st_w = distill.before(codes, mask, metas)
    tot_w, _ = distill.after(main, out, codes, st_w)
ck(abs(float(tot_w - main[0]) - want) > 1e-3 * abs(want), "can fail: the teacher over the wrong ids is caught")

# ---- [4] gather + [5] teacher == student on the student's own prompt
# --------------------------------------------------
print("[4/5] gather positions; teacher == student with the student's prompt", flush=True)
own = [dict(m, turns=[(0, m["student_ids"])]) for m in metas]
plan0 = distill.plan(codes, mask, own)
eq_codes = all(torch.equal(seq, codes[b, :, : pref + seq.shape[1] - pref]) for b, pref, jobs in plan0["rows"]
               for seq, *_ in jobs)  # fmt: skip
ck(eq_codes, "the splice with the student's own prompt reproduces the student's codes")


def teacher_vs_student(p):
    t = distill.teacher(p, budget=int(codes.shape[0] * codes.shape[2]))
    with torch.no_grad(), LORA.adapters_disabled(core):
        so = fw(codes).text_logits[:, 0]
    it_ = iter(t)
    return max(float((next(it_) - so[b, pos_s, N_SPECIAL:].float()).abs().max())
               for b, _p, jobs in p["rows"] for _s, pos_s, _pt, _f in jobs)  # fmt: skip


d0 = teacher_vs_student(plan0)
ck(d0 <= 1e-4, "teacher logits at the gathered frames == the student's LoRA-off logits", f"(max |diff| {d0:.2e})")
with source_mutant(ST.SaladDistill, "plan", "jobs.append((seq, prefix + t, p_t + t, first))",
                   "jobs.append((seq, prefix + t, p_t + t - 1, first))"):  # fmt: skip
    d1 = teacher_vs_student(distill.plan(codes, mask, own))
ck(d1 > 1e-2, "can fail: teacher positions shifted by one are caught", f"(max |diff| {d1:.2e})")

print(f"\n{len(fails)} failure(s)" + (f": {fails}" if fails else ""), flush=True)
sys.exit(1 if fails else 0)

"""Guard: the assistant turn-tail weight (``turn_tail_weight`` / ``turn_tail_s``, ablation ab2_turntail03, 2026-09-25)
multiplies EXACTLY the assistant-side loss more than 10 s into a continuous assistant turn by its factor, causally, on
the real data path, and changes nothing when off.

WHY. The ablation asks whether down-weighting the loss deep into long assistant turns helps (against
instability on turns longer than 10 s). A weight that also hit the user's codebooks,
missed the text stream, used the stored side on a swapped read, or looked at the future (a turn that "continues" only
because the next word comes) would test something else -- and a loss curve shows none of it. Everything runs through
the real code: p4's corpus, the real ``build_data_loader`` with the arm's read knobs (swap, stored user augmentation),
the launcher's REAL ``loss_step`` (its source cut out of ``finetune_launcher.main`` and executed with the variables
main() binds) and the real ``duplex_ce_loss``.

  1. DEFINITION. ``assistant_turn_position`` on hand-made words: pauses < 1 s stay in one turn, >= 1 s start a new
     one; the onset frame of the opening word is outside (it starts the turn); frames within 1 s after the last word
     are inside, later ones outside; the position is clipped at the window start.
  2. CAUSALITY (real rows). Removing every assistant word whose onset frame is >= f leaves the position on frames
     0..f identical. CAN FAIL: a non-causal variant (turn span = first start .. last end, no 1 s tail) is caught.
  3. LOADER. With the weight the loader yields the SAME codes and masks, item for item, as without (rows, order,
     swap / augmentation draws unchanged), plus a third tensor == 0.3 where ``pos > 10`` of THIS read's assistant
     (``alignments_other`` on a swapped read), 1 elsewhere and on the prompt; swapped and stored reads both covered.
  4. LOSS (launcher's loss_step, stub LM with leaf logits). The per-position gradient ratio weighted / all-ones is
     exactly 0.3 x (the free frames' common ratio) on every tail frame for the text and the assistant codebooks 0-7,
     and 1 x for the user codebooks 8-15; text loss == manual ``sum(ce*w_cls*w_frame)/sum(w_cls*w_frame)``;
     ``asst_frame_weighted_frac`` == the tail share. CAN FAIL: a loss_step that drops the weight, and a
     ``duplex_ce_loss`` weighting all 16 codebooks, are both caught.
  5. OFF == BEFORE. Weight None: the loss equals the pre-change ``duplex_ce_loss`` (full_duplex ``27625233``, loaded
     from git) bit for bit, with every component; an all-ones weight and ``per_frame=`` are bit-identical too.
  6. HELD-OUT UNWEIGHTED. ``heldout_loss.loss_settings`` ignores the keys and its ``make_loss_step`` passes no
     assistant frame weight.

moshi_family venv, CPU, ~3 min (mimi + spm from the HF cache):
    ./hpc-venv.py --cluster i6-rz moshi_family --sh 'cd /home/tt201262/setups/2026-01-speech-llm && HF_HUB_OFFLINE=1 \\
        python recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loss_targets/check_turn_tail.py'
"""

import ast
import dataclasses
import importlib.util
import inspect
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib, _launcher_readers, _loss_fixture
from _launcher_readers import factory_defaults, function_named, ppx_loss_names

sys.path.insert(0, os.path.join(os.getcwd(), "recipe"))

import numpy as np
import torch

import speech_llm.full_duplex.moshi_family.training.train_data_common as tdc
from speech_llm.full_duplex.internal_models.personaplex.eval import heldout_loss as HL
from speech_llm.full_duplex.internal_models.personaplex.train_data import (
    PersonaPlexDataConfig,
    PersonaPlexTokenizer,
    build_data_loader,
)
from speech_llm.full_duplex.moshi_family.training.train_data_common import (
    AUDIO_OFFSET,
    TEXT_EPAD_ID,
    TEXT_PADDING_ID,
    TEXT_ROW,
    assistant_turn_position,
    decode_codes_row,
    normalize_alignments,
    read_arrow_table,
)

LIB = os.path.join(os.getcwd(), "recipe", "speech_llm", "full_duplex")
LAUNCHER = os.path.join(LIB, "internal_models", "personaplex", "finetune_launcher.py")
P4 = "output/persona_v4/p1_data"  # AttachPersonaPrompts.DHvnX2ifpvad: the 2-hour standard's corpus
PRE_CHANGE = "27625233"  # full_duplex HEAD before the turn cap
CAP, W, GAP, FR = 10.0, 0.3, 1.0, 12.5  # tail after 10 s, weight 0.3 (ab2_turntail03)
N_ITEMS = 24
fails = []


def ck(c, label, extra=""):
    print(f"  [{'ok' if c else 'FAIL'}] {label}{'  ' + extra if extra else ''}", flush=True)
    if not c:
        fails.append(label)


# ---------------------------------------------------------------------------------------------------------------
print("1. definition on hand-made words", flush=True)
# words (s): 1.00-2.00, 2.50-3.00 (pause 0.5 -> same turn), 4.00-5.00 (pause 1.0 -> new turn), window 8 s = 100 frames
pos = assistant_turn_position([(1.0, 2.0), (2.5, 3.0), (4.0, 5.0)], 100, FR, GAP)
t = np.arange(100) / FR
ck(np.isnan(pos[: int(1.0 * FR) + 1]).all(), "frames up to the opening word's onset frame are outside")
ck(abs(pos[13] - (13 / FR - 1.0)) < 1e-9 and abs(pos[48] - (48 / FR - 1.0)) < 1e-9, "position = t - turn start")
ck(np.isnan(pos[50]), "the onset frame of a word after a 1.0 s pause is outside (new turn)")
ck(abs(pos[51] - (51 / FR - 4.0)) < 1e-9, "the new turn counts from its own start")
ck(
    not np.isnan(pos[int(np.ceil(6.0 * FR)) - 1]) and np.isnan(pos[int(np.ceil(6.0 * FR))]),
    "1 s tail after the last word",
)
pos_neg = assistant_turn_position([(-3.0, 1.0), (1.5, 2.0)], 40, FR, GAP)
ck(abs(pos_neg[5] - 5 / FR) < 1e-9, "a turn begun before the window counts from the window start")
ck(pos_neg[0] == 0.0, "frame 0 is inside a turn begun before the window (position 0)")

# ---------------------------------------------------------------------------------------------------------------
tok = PersonaPlexTokenizer(
    "nvidia/personaplex-7b-v1",
    device="cpu",
    cfg=PersonaPlexDataConfig(duration_sec=60.0, emit_epad=True, onset_floor=True, word_overlap="drop"),
)
table = read_arrow_table(P4)
order = np.random.default_rng(0).permutation(table.num_rows)


def spans_of(al):
    return [s for _w, s, _k in normalize_alignments(al)]


def noncausal(word_spans, num_frames, frame_rate, max_gap_sec=GAP):
    """Mutant: turn span = [first start, last end] (no causal onset, no tail) -- whether a frame is in the turn then
    depends on words that start later."""
    out = np.full(num_frames, np.nan)
    tt = np.arange(num_frames) / frame_rate
    turns = []
    for s, e in sorted(word_spans):
        if turns and s < turns[-1][1] + max_gap_sec:
            turns[-1][1] = max(turns[-1][1], e)
        else:
            turns.append([s, e])
    for s, e in turns:
        m = (tt >= s) & (tt < e)
        out[m] = tt[m] - max(0.0, s)
    return out


def causality(fn) -> tuple[int, int]:
    n_cmp = n_bad = 0
    for i in order[:40]:
        sp = spans_of(table.column("alignments")[int(i)].as_py())
        n = min(int(table.column("n_frames")[int(i)].as_py()), 750)
        full = fn(sp, n, FR, GAP)
        # cut at onsets that CONTINUE a turn (pause < 1 s): there a leaky definition would differ
        onsets = sorted({int(s * FR // 1) for s, _e in sp})
        onsets = [f for f in onsets if 2 <= f < n - 1 and not np.isnan(full[f])][:4]
        for f in onsets:
            cut = [(s, e) for s, e in sp if int(s * FR // 1) < f]
            part = fn(cut, n, FR, GAP)
            n_cmp += 1
            n_bad += int(not np.array_equal(full[: f + 1], part[: f + 1], equal_nan=True))
    return n_cmp, n_bad


print("\n2. causality on real rows", flush=True)
n_cmp, n_bad = causality(assistant_turn_position)
ck(n_cmp >= 40 and n_bad == 0, "position on frames <= f independent of words starting at >= f", f"{n_cmp} cuts")
n_cmp, n_bad = causality(noncausal)
ck(n_bad > 0, "CAN FAIL: the non-causal span variant is caught", f"{n_bad} of {n_cmp} cuts differ")

# ---------------------------------------------------------------------------------------------------------------
print("\n3. the real loader: same stream, weight from this read's assistant words", flush=True)
kw = {
    "batch_size": 1,
    "seed": 0,
    "system_prompt_key": "context",
    "voice_codes_key": "voice_codes",
    "swap_channels": True,
    "stored_user_augment": True,
    "infinite": False,
}
on = build_data_loader(P4, tok, turn_tail_s=CAP, turn_tail_weight=W, turn_gap_s=GAP, **kw)
off = build_data_loader(P4, tok, **kw)
n_same = n_w = n_swapped = 0
capped = frames = 0
items = []
for k in range(N_ITEMS):
    b1, b0 = next(on), next(off)
    ck_same = len(b1) == 3 and len(b0) == 2 and torch.equal(b1[0], b0[0]) and torch.equal(b1[1], b0[1])
    n_same += int(ck_same)
    codes, mask, w = b1[0][0], b1[1][0], b1[2][0, :, 0]
    i = int(order[k])
    ca, cu, _fr, _al = decode_codes_row(table, i)
    p, n = int((~mask).sum()), int(mask.sum())
    asst = codes[AUDIO_OFFSET : AUDIO_OFFSET + 8, p : p + n].numpy()
    swapped = not np.array_equal(asst, np.asarray(ca)[:, :n])
    n_swapped += int(swapped)
    al = table.column("alignments_other" if swapped else "alignments")[i].as_py()
    want = torch.ones(codes.shape[1])
    want[p:] = torch.where(torch.from_numpy(assistant_turn_position(spans_of(al), n, FR, GAP) > CAP), W, 1.0)
    n_w += int(torch.equal(w, want))
    capped += int((w[p:] == W).sum())
    frames += n
    items.append((codes, mask, w))
ck(n_same == N_ITEMS, "codes + mask identical with and without the cap, item for item", f"{n_same}/{N_ITEMS}")
ck(
    n_w == N_ITEMS,
    f"weight == {W} where position > 10 s in this read's assistant turn, else 1 (prompt 1)",
    f"{n_w}/{N_ITEMS}",
)
ck(0 < n_swapped < N_ITEMS, "both swapped and stored reads covered", f"{n_swapped} swapped")
ck(capped > 0, "some frames down-weighted", f"{capped / frames:.3f} of {frames} dialogue frames")

# ---------------------------------------------------------------------------------------------------------------
print("\n4. the launcher's real loss_step: exactly x0.3 on the tail's assistant targets", flush=True)
ls_node = function_named(ast.parse(Path(LAUNCHER).read_text()), "loss_step")  # built by a factory main() calls
LOSS_STEP_SRC = textwrap.dedent(ast.get_source_segment(Path(LAUNCHER).read_text(), ls_node))


class Out:
    pass


class StubLM:
    """``model(codes)`` -> fixed random LEAF logits (so their .grad is the loss's gradient per position)."""

    def __init__(self, t: int, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.text = torch.randn(1, 1, t, 32000, generator=g).requires_grad_(True)
        self.audio = torch.randn(1, 16, t, 2048, generator=g).requires_grad_(True)

    def __call__(self, codes, depformer_frame_mask=None):
        o = Out()
        o.text_logits, o.logits = self.text, self.audio
        o.text_mask = torch.ones(1, 1, self.text.shape[2], dtype=torch.bool)
        o.mask = torch.ones(1, 16, self.text.shape[2], dtype=torch.bool)
        return o


def loss_step_for(cap, src=LOSS_STEP_SRC, loss_fn=None, model=None):
    ns = {
        **factory_defaults(ast.parse(Path(LAUNCHER).read_text())),  # parameters the factory gained since (distill=None)
        "model": model,
        "device": "cpu",
        "dep_q": 16,
        **ppx_loss_names(loss_fn=loss_fn),  # loss_norm weight, EPAD at 1.0, PAD 0.3, user semantic as acoustic
        "floor_weight": None,
        "depformer_skip_masked": True,
        "turn_tail_weight": cap,
        "train_row_weights": None,  # the per-row weight (2026-09-28) is off in this guard
        "train_word_spans": None,  # ... and the flagged-word span weights (2026-09-28b)
        "user_head": None,  # ... and the user-text head (eef4e848)
        "stream": None,  # the user-text input stream (user_text_input_stream), off
    }
    exec(src, ns)
    return ns["loss_step"]


# the item with the most down-weighted frames
codes, mask, w = max(items, key=lambda it: int((it[2] == W).sum()))
T = codes.shape[1]
batch = (codes[None], mask[None], w[None, :, None])
ones = (codes[None], mask[None], torch.ones(1, T, 1))  # the same batch, every frame weight 1
tail_f = (w == W) & mask
free_f = (w == 1) & mask


def grads(b, src=LOSS_STEP_SRC, loss_fn=None):
    lm = StubLM(T)
    loss, comps = loss_step_for(W, src, loss_fn, lm)(b)
    loss.backward()
    gt = lm.text.grad[0, 0].abs().sum(-1).double()  # [T]
    ga = lm.audio.grad[0].abs().sum(-1).double()  # [16, T]
    return gt, ga, comps


def factor(gw, g1, sel_tail, sel_free):
    """Per-position gradient ratio weighted / unweighted, tail over free: exactly the frame factor on the tail.
    (Under the weighted mean each position's gradient is w_i * d(ce_i) / denominator, so the ratio at a free
    frame is the denominator change c, and at a tail frame W * c.)"""
    r = gw / g1
    rf, rt = r[..., sel_free], r[..., sel_tail]
    c = rf.mean()
    return float((rt / c).min()), float((rt / c).max()), float((rf / c - 1).abs().max())


def near(x, y, tol=1e-5):
    return abs(x - y) <= tol * max(1.0, abs(y))


gt_w, ga_w, comps = grads(batch)
gt_1, ga_1, _ = grads(ones)
lo, hi, spread = factor(gt_w, gt_1, tail_f, free_f)
ck(near(lo, W) and near(hi, W) and spread < 1e-5, f"text: every tail frame gets exactly x{W}", f"[{lo:.7f}, {hi:.7f}]")
lo, hi, spread = factor(ga_w[:8], ga_1[:8], tail_f, free_f)
ck(
    near(lo, W) and near(hi, W) and spread < 1e-5,
    f"assistant codebooks 0-7: x{W} on tail frames",
    f"[{lo:.7f}, {hi:.7f}]",
)
lo, hi, spread = factor(ga_w[8:], ga_1[8:], tail_f, free_f)
ck(near(lo, 1.0) and near(hi, 1.0) and spread < 1e-5, "user codebooks 8-15: x1 on tail frames", f"[{lo:.7f}, {hi:.7f}]")
ck(
    abs(comps["asst_frame_weighted_frac"] - float(tail_f.sum() / mask.sum())) < 1e-6,
    "asst_frame_weighted_frac == tail share",
    f"{comps['asst_frame_weighted_frac']:.4f}",
)
# manual text loss (weighted mean): sum(ce * w_cls * w_frame) / sum(w_cls * w_frame) over valid positions
lm = StubLM(T)
_, comps = loss_step_for(W, model=lm)(batch)
tgt = codes[TEXT_ROW].clamp(0, 31999)
ce = torch.nn.functional.cross_entropy(lm.text[0, 0].detach().float(), tgt, reduction="none")
cls_w = torch.where(tgt == TEXT_PADDING_ID, 0.3, 1.0)
cls_w = torch.where(tgt == TEXT_EPAD_ID, 1.0, cls_w)
wv = cls_w * w * mask.float()
manual = float((ce * wv).sum() / wv.sum())
ck(abs(comps["text_loss"] - manual) < 1e-5, "text loss == manual frame-weighted CE", f"{comps['text_loss']:.6f}")

print("   CAN FAIL:", flush=True)
_PASS_AFW = "asst_frame_weight=extra[0][..., 0].to(device) if turn_tail_weight is not None else None,"
mut_src = LOSS_STEP_SRC.replace(_PASS_AFW, "")
assert mut_src != LOSS_STEP_SRC, "the launcher's loss_step does not pass asst_frame_weight"
gm, _, _ = grads(batch, src=mut_src)
lo, hi, _ = factor(gm, gt_1, tail_f, free_f)
ck(not near(lo, W), "a loss_step that drops the weight is caught (text factor 1)", f"{lo:.4f}")
ALL16_SRC = inspect.getsource(tdc.duplex_ce_loss)
_N_ASST = "n_asst = min(dep_q, _codebooks_per_stream(codes))"
assert _N_ASST in ALL16_SRC
_ns = dict(vars(tdc))
exec(ALL16_SRC.replace(_N_ASST, "n_asst = dep_q"), _ns)
#: Mutant: ``duplex_ce_loss`` with the weight on all 16 codebooks (the user's too)
all16_loss = _ns["duplex_ce_loss"]


_, ga_m2, _ = grads(batch, loss_fn=all16_loss)
_, ga_m1, _ = grads(ones, loss_fn=all16_loss)
lo, hi, _ = factor(ga_m2[8:], ga_m1[8:], tail_f, free_f)
ck(near(lo, W), "a weight on all 16 codebooks is caught (user factor W)", f"{lo:.4f}")

# ---------------------------------------------------------------------------------------------------------------
print("\n5. off == before (pre-change duplex_ce_loss from git)", flush=True)
src_old = subprocess.run(
    ["git", "-C", LIB, "show", f"{PRE_CHANGE}:./moshi_family/train_data_common.py"],
    capture_output=True,
    text=True,
    check=True,
).stdout
tmpd = tempfile.mkdtemp(prefix="turncap_")
old_path = os.path.join(tmpd, "tdc_old.py")
Path(old_path).write_text(src_old)
spec = importlib.util.spec_from_file_location("tdc_old", old_path)
tdc_old = importlib.util.module_from_spec(spec)
sys.modules["tdc_old"] = tdc_old  # dataclasses look their module up
spec.loader.exec_module(tdc_old)
ck("asst_frame_weight" not in src_old, "the reference predates the knob")
g = torch.Generator().manual_seed(1)
o = Out()
o.text_logits = torch.randn(1, 1, T, 32000, generator=g)
o.logits = torch.randn(1, 16, T, 2048, generator=g)
o.text_mask = torch.ones(1, 1, T, dtype=torch.bool)
o.mask = torch.ones(1, 16, T, dtype=torch.bool)
lkw = {
    "dep_q": 16,
    "weighted_mean": True,
    "text_epad_id": TEXT_EPAD_ID,
    "return_components": True,
    "text_epad_weight": 1.0,
}
cew = dataclasses.replace(tdc.PAPER_CE_WEIGHTS, weighted_mean=True, text_epad_id=TEXT_EPAD_ID, text_epad_weight=1.0)
nkw = {"dep_q": 16, "weights": cew, "return_components": True}  # lkw in today's signature
l_new, c_new = tdc.duplex_ce_loss(o, codes[None], mask[None], **nkw)
l_old, c_old = tdc_old.paper_weight_loss(o, codes[None], mask[None], **lkw)
ck(torch.equal(l_new, l_old) and c_new == c_old, "cap off: loss + every component bit-identical to the pre-change code")
ones_afw = tdc.FrameWeights(asst_frame_weight=torch.ones(1, T))
l_one, _ = tdc.duplex_ce_loss(o, codes[None], mask[None], frames=ones_afw, **nkw)
ck(torch.equal(l_one, l_old), "all-ones assistant weight: bit-identical")
pf = {}
l_pf, _ = tdc.duplex_ce_loss(o, codes[None], mask[None], per_frame=pf, **nkw)
ck(
    torch.equal(l_pf, l_old) and set(pf) == {"text_ce", "text_valid", "text_is_pad", "audio_ce", "audio_valid"},
    "per_frame: loss unchanged",
)
lm = StubLM(T)
l_ls, _ = loss_step_for(None, model=lm)((codes[None], mask[None]))
ck(torch.isfinite(l_ls).item(), "the launcher's loss_step with the cap off runs on a 2-tensor batch")

# ---------------------------------------------------------------------------------------------------------------
print("\n6. the held-out loss stays unmasked", flush=True)
base_cfg = {"loss_norm": "weight", "emit_epad": True, "text_epad_weight": 1.0, "onset_floor": True, "duration_sec": 60}
ck(
    HL.loss_settings({**base_cfg, "turn_tail_weight": 0.3, "turn_tail_s": 10.0}) == HL.loss_settings(base_cfg),
    "same settings as the baseline's",
)
ck("asst_frame_weight" not in inspect.getsource(HL.make_loss_step), "make_loss_step passes no assistant weight")

print()
if fails:
    print(f"FAIL ({len(fails)}):", *fails, sep="\n  ")
    sys.exit(1)
print("ALL OK")

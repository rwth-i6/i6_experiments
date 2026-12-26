"""Guard: our duplex loss, at ``weighted_mean=True``, equals the reference ``compute_loss_with_mask``
exactly -- and at the default it does NOT, by a measured, stream-dependent factor.

The deviation this exists for (paper audit, 2026-09-09): ``duplex_ce_loss`` has always divided each
half by the NUMBER of valid positions, while the Moshi paper's eq. 7 and the reference fork
(``moshi_finetune/finetune/loss.py``: ``sum(loss * weights) / sum(weights)``) divide by the SUM OF
THE WEIGHTS. Every finished run's docstring claimed "moshi-finetune parity" for the weights and
nobody looked at the denominator. The consequence is not a global scale (Adam removes that) but a
different constant per half: the audio term comes out ~7.5x smaller than the reference's and the
text term ~0.68x, so the text stream weighs ~5x more against the audio than the paper's "same
importance to the text token and the combined audio tokens".

Drives the REAL reference function on the same random logits/targets/masks, including the EPAD id
in the padding set as the reference's ``train.py`` passes it, and asserts:
  * exact equality at ``weighted_mean=True`` for both halves and the total;
  * inequality at the default, with the ratio in the range the arithmetic above predicts -- so the
    guard cannot pass by the two paths sharing a bug;
  * the launcher reads the knob unconditionally and every loss call site takes weights that carry it.

Run from the setup root:
    CUDA_HOME=/usr .venv/bin/python
    recipe/i6_experiments/users/dorian_koch/speech_llm/tests/loss_targets/check_loss_parity.py
"""

import os
import re
import sys
from dataclasses import replace
from pathlib import Path

SETUP = next(p for p in Path(__file__).absolute().parents if (p / "recipe").is_dir())
sys.path.insert(0, str(SETUP / "recipe"))
sys.path.insert(0, str(SETUP / "recipe" / "sisyphus"))
os.environ.setdefault("CUDA_HOME", "/usr")

import torch  # noqa: E402

from speech_llm.full_duplex.moshi_family.training.train_data_common import (  # noqa: E402
    AUDIO_OFFSET,
    TEXT_EPAD_ID,
    TEXT_PADDING_ID,
    CeWeights,
    duplex_ce_loss,
)
from moshi_finetune.finetune.loss import compute_loss_with_mask  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # the tests/ root: _guardlib, _launcher_readers, _loss_fixture
from _loss_fixture import AUDIO_OTHER, B, CARD, DEP_Q, T, TEXT_PAD, loss_fixture  # noqa: E402


def _fixture(seed: int):
    return loss_fixture(seed)


def _reference(codes, out, loss_mask):
    """The reference fork's two calls, as ``train.py`` makes them, with our frame mask folded into
    its target masks (the fork has no separate per-frame mask)."""
    text_mask = out.text_mask & loss_mask[:, None, :]
    audio_mask = out.mask & loss_mask[:, None, :]
    text = compute_loss_with_mask(
        torch.nan_to_num(out.text_logits),
        codes[:, :AUDIO_OFFSET],
        text_mask,
        mode="text",
        text_padding_weight=TEXT_PAD,
        text_padding_ids={TEXT_PADDING_ID, TEXT_EPAD_ID},
    )
    # first_codebook_weight_multiplier=100 is the fork's 1.0 : 0.01; the A-series 0.02 is 1/0.02
    audio = compute_loss_with_mask(
        torch.nan_to_num(out.logits),
        codes[:, AUDIO_OFFSET : AUDIO_OFFSET + DEP_Q],
        audio_mask,
        mode="audio",
        first_codebook_weight_multiplier=1.0 / AUDIO_OTHER,
    )
    return text, audio


def _ours(codes, out, loss_mask, weighted_mean):
    weights = CeWeights(
        other_audio_weight=AUDIO_OTHER, text_pad_weight=TEXT_PAD, text_epad_id=TEXT_EPAD_ID, weighted_mean=weighted_mean
    )
    return duplex_ce_loss(out, codes, loss_mask, dep_q=DEP_Q, weights=weights, return_components=True)


def check_weighted_mean_matches_reference():
    for seed in (0, 1, 2):
        codes, out, loss_mask = _fixture(seed)
        ref_text, ref_audio = _reference(codes, out, loss_mask)
        total, parts = _ours(codes, out, loss_mask, weighted_mean=True)
        assert torch.isfinite(total), total
        torch.testing.assert_close(torch.tensor(parts["text_loss"]), ref_text, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(torch.tensor(parts["audio_loss"]), ref_audio, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(total, ref_text + ref_audio, rtol=1e-5, atol=1e-6)
    print("PASS  weighted_mean=True == the reference compute_loss_with_mask, both halves, 3 seeds")


def check_default_differs_by_the_predicted_factor():
    """The scaling under the old normalisation, per half: audio ~ (1 + 0.02*7)/8 = 0.1425 of the
    reference (exactly sum(w)/count over valid positions), text ~ (0.35 + 0.65*0.3) of it. The
    ratio between the two halves is what changes the training signal; assert it."""
    codes, out, loss_mask = _fixture(3)
    ref_text, ref_audio = _reference(codes, out, loss_mask)
    _, ours = _ours(codes, out, loss_mask, weighted_mean=False)
    audio_ratio = ours["audio_loss"] / float(ref_audio)
    text_ratio = ours["text_loss"] / float(ref_text)
    assert 0.12 < audio_ratio < 0.17, audio_ratio  # the semantic weight over 8 codebooks
    assert 0.45 < text_ratio < 0.85, text_ratio  # padding share x its weight
    imbalance = text_ratio / audio_ratio
    assert imbalance > 3.0, imbalance
    print(
        f"PASS  the default is NOT the reference: audio x{audio_ratio:.3f}, text x{text_ratio:.3f} -> "
        f"text weighs {imbalance:.1f}x more against audio than the paper intends"
    )


def check_masked_positions_do_not_leak():
    """Under both normalisations a NaN logit at a masked position must not reach the loss."""
    codes, out, loss_mask = _fixture(4)
    for wm in (False, True):
        total, _ = _ours(codes, out, loss_mask, weighted_mean=wm)
        assert torch.isfinite(total), (wm, total)
    print("PASS  masked positions never leak, under either denominator")


def _two_stream_fixture(seed: int):
    """``_fixture`` with PersonaPlex's two-stream audio target: dep_q=16 logits (assistant 0-7, user 8-15)."""
    g = torch.Generator().manual_seed(100 + seed)
    codes, out, loss_mask = _fixture(seed)
    out.logits = torch.randn(B, 16, T, CARD, generator=g)
    out.mask = torch.rand(B, 16, T, generator=g) > 0.1
    out.logits[~out.mask] = float("nan")
    return codes, out, loss_mask


def _audio_by_hand(codes, out, loss_mask, weights):
    """Eq. 7's audio half with explicit per-codebook weights: sum(w_k * CE_k) / sum(w_k) over valid positions."""
    import torch.nn.functional as F

    k = len(weights)
    valid = (out.mask[:, :k] & loss_mask[:, None, :]).float()
    ce = F.cross_entropy(
        torch.nan_to_num(out.logits[:, :k]).float().reshape(-1, CARD),
        codes[:, AUDIO_OFFSET : AUDIO_OFFSET + k].reshape(-1),
        reduction="none",
    ).view(B, k, T)
    w = torch.tensor(weights, dtype=torch.float32)[None, :, None] * valid
    return (ce * w).sum() / w.sum()


def check_user_semantic_weight():
    """``user_semantic_weight`` (ablation ab2_usersem, 2026-09-25): None is bit-identical to not passing it; a value
    lands on codebook dep_q // 2 (= 8, the user's semantic codebook at dep_q=16) and nowhere else; the text half is
    untouched; a one-stream target (odd dep_q) is refused. Mutants (the weight on codebook 7 or 9, or on 0) fail."""
    for seed in (5, 6):
        codes, out, loss_mask = _two_stream_fixture(seed)
        for wm in (False, True):
            w = CeWeights(
                other_audio_weight=AUDIO_OTHER, text_pad_weight=TEXT_PAD, text_epad_id=TEXT_EPAD_ID, weighted_mean=wm
            )
            kw = {"dep_q": 16, "return_components": True}
            t0, p0 = duplex_ce_loss(out, codes, loss_mask, weights=w, **kw)
            t1, p1 = duplex_ce_loss(out, codes, loss_mask, weights=replace(w, user_semantic_weight=None), **kw)
            assert torch.equal(t0, t1) and p0 == p1, "user_semantic_weight=None must be bit-identical"
            t2, p2 = duplex_ce_loss(out, codes, loss_mask, weights=replace(w, user_semantic_weight=1.0), **kw)
            assert p2["text_loss"] == p0["text_loss"], "the text half must not move"
            assert not torch.isclose(t2, t0), "a user semantic weight of 1.0 must change the audio half"
            if not wm:
                continue
            base = [1.0] + [AUDIO_OTHER] * 15
            want = base.copy()
            want[8] = 1.0
            torch.testing.assert_close(torch.tensor(p2["audio_loss"]), _audio_by_hand(codes, out, loss_mask, want))
            torch.testing.assert_close(torch.tensor(p0["audio_loss"]), _audio_by_hand(codes, out, loss_mask, base))
            for wrong in (7, 9):
                mut = base.copy()
                mut[wrong] = 1.0
                got = _audio_by_hand(codes, out, loss_mask, mut)
                assert not torch.isclose(torch.tensor(p2["audio_loss"]), got), f"mutant (codebook {wrong}) not caught"
    try:
        duplex_ce_loss(
            out,
            codes,
            loss_mask,
            dep_q=7,
            weights=CeWeights(other_audio_weight=AUDIO_OTHER, text_pad_weight=TEXT_PAD, user_semantic_weight=1.0),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("an odd dep_q (no user stream) must be refused")
    print(
        "PASS  user_semantic_weight: None bit-identical; "
        "the weight lands on codebook dep_q//2 = 8 only (mutants 7/9 fail)"
    )


def check_wiring():
    launcher = (SETUP / "recipe/speech_llm/full_duplex/internal_models/moshi/finetune_launcher.py").read_text()
    assert re.search(r'^\s*loss_norm = str\(cfg\.get\("loss_norm", "count"\)\)', launcher, re.M), (
        "the launcher must read loss_norm unconditionally (report_unread_config is strict)"
    )
    # every loss call takes the arm's or the fork's weights, and both builders forward the knob
    calls = launcher.count("duplex_ce_loss(")
    built = len(re.findall(r"duplex_ce_loss\([^\n]*\bweights=(?:arm_|fork_)?weights\b", launcher))
    assert calls >= 3 and built == calls, f"{calls} duplex_ce_loss call sites, {built} take the built weights"
    from types import SimpleNamespace

    from speech_llm.full_duplex.internal_models.moshi import finetune_launcher as ML

    for wm in (False, True):
        kn = SimpleNamespace(audio_other_weight=0.02, text_pad_weight=0.3, text_pad_target_share=None,
                             text_loss_weight=1.0, weighted_mean=wm)  # fmt: skip
        assert ML._arm_ce_weights(kn, None).weighted_mean is wm and ML._fork_ce_weights(kn, None).weighted_mean is wm
    template = (SETUP / "recipe/i6_experiments/users/dorian_koch/speech_llm/lib/finetune_adapters.py").read_text()
    assert 'loss_norm: {hp.get("loss_norm", "count")}' in template, "the template must render loss_norm"
    from speech_llm.full_duplex.sis_recipe.doriank.train_config import MOSHI_WEIGHTS, PERSONAPLEX_WEIGHTS, Loss

    assert "loss_norm" not in MOSHI_WEIGHTS.to_hparams() and "loss_norm" not in PERSONAPLEX_WEIGHTS.to_hparams(), (
        "the presets must not emit loss_norm, or every finished run re-hashes"
    )
    assert Loss(norm="weight").to_hparams() == {"loss_norm": "weight"}
    print("PASS  launcher reads + forwards loss_norm at every call site; presets stay hash-stable")


def check_ppx_loss_weight_wiring():
    """The PersonaPlex launcher reads ``text_pad_weight`` / ``user_semantic_weight`` unconditionally, defaults PAD to
    ``PAPER_CE_WEIGHTS``' (so an old config means what it meant), and passes both at every ``personaplex_ce_weights``
    call, which puts them in the weights; the held-out loss (``heldout_loss.make_loss_step``) does the same; the
    renderer emits the keys only when set."""
    from speech_llm.full_duplex.internal_models.personaplex.train_data import personaplex_ce_weights
    from speech_llm.full_duplex.moshi_family.training.train_data_common import PAPER_CE_WEIGHTS

    ppx = SETUP / "recipe/speech_llm/full_duplex/internal_models/personaplex"
    launcher = (ppx / "finetune_launcher.py").read_text()
    default = PAPER_CE_WEIGHTS.text_pad_weight
    for key in ("text_pad_weight", "user_semantic_weight"):
        assert re.search(rf'^    {key} = cfg\.get\("{key}"\)$', launcher, re.M), f"{key}: not read unconditionally"
    assert re.search(rf"^    text_pad_weight = {default} if text_pad_weight is None", launcher, re.M), (
        f"the launcher's PAD default must be PAPER_CE_WEIGHTS' ({default})"
    )
    for name, src in (("launcher", launcher), ("heldout_loss", (ppx / "eval" / "heldout_loss.py").read_text())):
        # the keywords INSIDE each personaplex_ce_weights(...) call (the user-text head's add_user_text_loss call
        # passes text_pad_weight too, 2026-10-12), and every loss call takes those weights
        blocks = re.findall(r"personaplex_ce_weights\(\n(.*?)\n\s*\)", src, re.S)
        calls = len(blocks)
        assert calls == src.count("personaplex_ce_weights(\n"), f"{name}: a weights call the block regex missed"
        val = {"launcher": "{k}", "heldout_loss": 'settings["{k}"]'}[name]  # the configured value, not a constant
        for kw in (f"{k}={val.format(k=k)}" for k in ("text_pad_weight", "user_semantic_weight")):
            n = sum(kw in b for b in blocks)
            assert calls == 1 and n == calls, f"{name}: {calls} personaplex_ce_weights calls, {n} pass {kw}"
        n_loss = src.count("duplex_ce_loss(")
        assert n_loss >= 1 and len(re.findall(r"duplex_ce_loss\([^)]*\bweights=weights\b", src)) == n_loss, name
    w = personaplex_ce_weights(loss_norm="weight", emit_epad=True, text_pad_weight=0.5, text_epad_weight=None,
                               user_semantic_weight=1.0)  # fmt: skip
    assert (w.text_pad_weight, w.user_semantic_weight, w.weighted_mean) == (0.5, 1.0, True), w
    from speech_llm.full_duplex.internal_models.personaplex.eval.heldout_loss import loss_settings

    s = loss_settings({})
    assert s["text_pad_weight"] == default and s["user_semantic_weight"] is None, s
    template = (SETUP / "recipe/i6_experiments/users/dorian_koch/speech_llm/lib/finetune_adapters.py").read_text()
    for key in ("text_pad_weight", "user_semantic_weight"):
        assert re.search(rf'if hp\.get\("{key}"\) is not None:\n +\w+ = f"{key}: ', template), (
            f"renderer: {key} not render-if-set"
        )
    print(
        f"PASS  PersonaPlex launcher + held-out loss read/forward text_pad_weight (default {default}) and "
        "user_semantic_weight"
    )


if __name__ == "__main__":
    check_weighted_mean_matches_reference()
    check_default_differs_by_the_predicted_factor()
    check_masked_positions_do_not_leak()
    check_user_semantic_weight()
    check_wiring()
    check_ppx_loss_weight_wiring()
    print("ALL PASS")

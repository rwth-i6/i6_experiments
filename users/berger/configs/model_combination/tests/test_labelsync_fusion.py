from types import SimpleNamespace

import numpy as np
import pytest

from i6_experiments.users.berger.model_pipelines.common import labelsync_fusion as fusion


def test_long_audio_windows_reassemble_without_dropping_samples_or_leaving_short_tail():
    waveform = np.arange(41)
    windows = list(fusion.audio_windows(waveform, 40))
    assert [len(window) for window in windows] == [21, 20]
    np.testing.assert_array_equal(np.concatenate(windows), waveform)
    assert len(list(fusion.audio_windows(waveform[:40], 40))) == 1
    with pytest.raises(ValueError, match="empty audio"):
        list(fusion.audio_windows(waveform[:0], 40))


def test_assembled_words_decode_byte_pieces_before_auxiliary_tokenization():
    bytes_as_chars = {byte: char for char, byte in fusion.BYTE_FROM_CHAR.items()}
    raw = "".join(bytes_as_chars[b] for b in "café".encode())
    assert fusion.decode_piece_word(raw, "qwen") == "café"
    assert fusion.decode_piece_word("caf<0xC3><0xA9>", "cohere") == "café"


def test_primary_mask_keeps_output_ids_and_collapses_equivalent_qwen_eos():
    tokenizer = SimpleNamespace(
        convert_ids_to_tokens=lambda _: ["word", "Ġword", "ĠĠ", "<doc-eos>", "<turn-eos>", None],
        all_special_ids=[3, 4],
    )
    labels, invalid = fusion.primary_labels(tokenizer, 6, [3, 4], "qwen")
    assert labels[:2] == ["word", "Ġword"]
    assert invalid == [2, 5]
    base = SimpleNamespace(score_contexts=lambda _: [([2.0, 3.0, 0.0, 1.0, 4.0, 0.0], 0)])
    scorer = fusion.MaskedPrimary(base, labels, dict(eos=4, eos_ids=[3, 4], suppressed=invalid))
    ((costs, t),) = scorer.score_contexts([(0, ())])
    np.testing.assert_array_equal(costs, [2.0, 3.0, np.inf, np.inf, 1.0, np.inf])
    assert t == 0


def test_ignored_punctuation_adds_no_cost_or_auxiliary_history():
    def costs(contexts):
        assert contexts == [(0, (1,)), (0, (1, 2))]
        return [([2.0, 3.0, 4.0], 0), ([5.0, 6.0, 7.0], 1)]

    backend = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(vocab_size=3)),
        prompt=[42],
        score_contexts=costs,
    )
    scorer = fusion.RetokenizedSpeech(backend, primary="qwen")
    requests = [SimpleNamespace(prefix=[42, 1, 3], tokens=[3, 2, 0])]
    assert scorer.score(requests) == [[0.0, 4.0, 5.0]]

"""Local check of greedy_error_breakdown.compute_greedy_breakdown on a tiny synthetic set (python3 <file>)."""
from i6_experiments.users.hilmes.tools.greedy_error_breakdown import (
    compute_greedy_breakdown, drop_position, sub_class)


def test_classes():
    assert sub_class("WILL", "WL") == "drop" and drop_position("WILL", "WL") == "inner"
    assert sub_class("WERE", "ERE") == "drop" and drop_position("WERE", "ERE") == "prefix"
    assert sub_class("THE", "TH") == "drop" and drop_position("THE", "TH") == "suffix"
    assert sub_class("A", "AN") == "add"
    assert sub_class("MAN", "MEN") == "mixed"


def test_breakdown():
    ref = {"u1": "IF WE WILL GO", "u2": "THE MAN HAS A DOG", "u3": "GO NOW"}
    words = {"IF", "WE", "WILL", "GO", "NOW", "THE", "MAN", "MEN", "HAS", "A", "DOG", "AS"}
    dig_g = {"u1": "IF WE WILL GO", "u2": "THE MAN HAS A DOGG", "u3": "GO NOW"}
    dig_l = {"u1": "IF WE WILL GO", "u2": "THE MAN HAS A DOG", "u3": "GO NOW"}
    # device greedy: F, WL (non-word drops), MEN (real), AS (real drop), GO deleted
    dev_g = {"c1": {"u1": "F WE WL GO", "u2": "THE MEN AS A DOGG", "u3": "NOW"}}
    dev_l = {"c1": {"u1": "IF WE WILL GO", "u2": "THE MEN HAS A DOG", "u3": "NOW"}}
    stats, rows, report = compute_greedy_breakdown(ref, words, dig_g, dig_l, dev_g, dev_l)
    assert stats["n_ref"] == 11
    assert stats["systems"]["digital_greedy"]["hyp_nonwords"] == 1
    assert stats["device"]["greedy"]["c1"]["hyp_nonwords"] == 3
    assert stats["new_sub_classes"]["drop / non-word"] == [2]
    assert stats["new_sub_classes"]["drop / real word"] == [1]
    assert stats["new_sub_classes"]["mixed / real word"] == [1]
    assert stats["drop_position"] == {"prefix": [2], "inner": [1], "suffix": [0]}
    fate = stats["lm_fate"]
    assert fate["sub_nonword_drop"]["n"] == [2] and fate["sub_nonword_drop"]["lm_correct"] == [2]
    assert fate["sub_real"]["n"] == [2] and fate["sub_real"]["lm_correct"] == [1]
    assert fate["sub_real"]["lm_wrong_device"] == [1]
    assert fate["del"]["n"] == [1] and fate["del"]["lm_wrong_device"] == [1]
    assert fate["all"]["n"] == [5] and len(rows) == 5
    assert stats["lm_residual"] == {"greedy_wrong": [2], "greedy_correct": [0]}
    assert "1. Non-words" in report and "MAN -> MEN" in report


if __name__ == "__main__":
    test_classes()
    test_breakdown()
    print("ok")

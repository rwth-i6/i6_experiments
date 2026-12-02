from i6_experiments.users.berger.model_pipelines.common import union_rescoring as fusion


def pool(*texts):
    return [{"text": text} for text in texts]


def test_merge_deduplicates_and_retains_both_source_ranks():
    merged = fusion.merge_candidates(pool("a  b", "c"), pool("d", "a b"))
    assert merged == [
        {"text": "a b", "ranks": {"qwen": 0, "cohere": 1}},
        {"text": "c", "ranks": {"qwen": 1}},
        {"text": "d", "ranks": {"cohere": 0}},
    ]
    assert [x["text"] for x in merged if fusion.in_budget(x, 1)] == ["a b", "d"]


def test_combined_scores_are_independent_of_candidate_source_and_obey_budget():
    candidates = [
        dict(text="a", ranks={"qwen": 0}, qwen_cost=1, cohere_cost=4),
        dict(text="b", ranks={"cohere": 0}, qwen_cost=2, cohere_cost=1),
        dict(text="c", ranks={"cohere": 8}, qwen_cost=1, cohere_cost=0.5),
    ]
    first, costs = fusion.ranked_pool(candidates, "8+8", 1)
    assert first["text"] == "b"
    assert [c["combined_cost"] for c in costs] == [5, 3]
    assert fusion.ranked_pool(candidates, "16+16", 1)[0]["text"] == "c"


def test_unscoreable_candidates_and_first_best_fallback():
    qwen = dict(text="a", ranks={"qwen": 0}, qwen_cost=2, cohere_cost=None)
    cohere = dict(text="b", ranks={"cohere": 0}, qwen_cost=1, cohere_cost=None)
    assert fusion.ranked_pool([qwen, cohere], "16+16", 1)[0] == dict(qwen, combined_cost=None)
    assert fusion.ranked_pool([qwen, cohere], "16+16", 0)[0] == dict(cohere, combined_cost=1)

import pandas as pd
import pytest
from pathlib import Path

from synthetic_rec_eval.evaluation.item_knn import (
    basket_pair_statistics, build_basket_item_knn, item_knn_ranking,
    item_knn_scores, query_context_weights,
)


def events(rows):
    frame = pd.DataFrame(
        rows, columns=["order_id", "user_id", "item_id", "timestamp"]
    )
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    return frame


def test_pair_counts_are_binary_per_basket_and_do_not_split_orders():
    frame = events([
        ("o1", "u1", "a", "2020-01-01"),
        ("o1", "u1", "a", "2020-01-01"),  # duplicate row
        ("o1", "u1", "b", "2020-01-01"),
        ("o1", "u1", "c", "2020-01-01"),
        ("o2", "u2", "a", "2020-01-02"),
        ("o2", "u2", "b", "2020-01-02"),
    ])
    stats = basket_pair_statistics(frame)
    assert stats.training_baskets == 2
    assert stats.basket_support == {"a": 2, "b": 2, "c": 1}
    assert stats.pair_support == {("a", "b"): 2, ("a", "c"): 1, ("b", "c"): 1}


def test_cosine_shrinkage_and_top_k_have_expected_effect():
    stats = basket_pair_statistics(events([
        ("o1", "u1", "a", "2020-01-01"), ("o1", "u1", "b", "2020-01-01"),
        ("o2", "u2", "a", "2020-01-02"), ("o2", "u2", "b", "2020-01-02"),
        ("o3", "u3", "a", "2020-01-03"), ("o3", "u3", "c", "2020-01-03"),
    ]))
    raw = build_basket_item_knn(stats, neighbor_k=2, shrinkage=0)
    shrunk = build_basket_item_knn(stats, neighbor_k=1, shrinkage=10)
    assert raw.neighbors["a"][0][0] == "b"
    assert shrunk.neighbors["a"][0][0] == "b"
    assert shrunk.neighbors["a"][0][1] < raw.neighbors["a"][0][1]
    assert len(shrunk.neighbors["a"]) == 1


def test_ranking_places_model_candidates_before_fallback_and_exclusions_last():
    stats = basket_pair_statistics(events([
        ("o1", "u1", "a", "2020-01-01"), ("o1", "u1", "b", "2020-01-01"),
    ]))
    model = build_basket_item_knn(stats, 10, 0)
    ranking, candidates = item_knn_ranking(
        model, {"a": 1}, {"a", "b", "c"}, {"c": 100, "a": 2, "b": 1}
    )
    assert ranking == ["b", "c", "a"]
    assert candidates == 1
    unseen, _ = item_knn_ranking(
        model, {"a": 1}, {"a", "b", "c"}, {"c": 100}, excluded_items={"a"}
    )
    assert unseen == ["b", "c", "a"]


def test_context_uses_complete_most_recent_basket_and_can_decay():
    history = events([
        ("o1", "u1", "a", "2020-01-01"),
        ("o2", "u1", "b", "2020-02-01"),
        ("o2", "u1", "c", "2020-02-01"),
    ])
    context = query_context_weights(history, "2020-03-01", query_baskets=1)
    assert context == {"b": 1.0, "c": 1.0}
    decayed = query_context_weights(
        history, "2020-03-01", query_baskets=2, half_life_days=30
    )
    assert set(decayed) == {"a", "b", "c"}
    assert decayed["b"] == pytest.approx(decayed["c"])
    assert decayed["b"] > decayed["a"]


def test_integrity_and_future_history_fail_loudly():
    invalid = events([
        ("o1", "u1", "a", "2020-01-01"),
        ("o1", "u2", "b", "2020-01-01"),
    ])
    with pytest.raises(ValueError, match="one user"):
        basket_pair_statistics(invalid)
    with pytest.raises(ValueError, match="strictly pre-query"):
        query_context_weights(invalid.iloc[:1], "2019-01-01", 1)


def test_r2_script_supports_portable_release_paths_and_isolated_output():
    source = Path("scripts/evaluate_b2b_recommender_r2.py").read_text(encoding="utf-8")
    assert "manifest_path.parent.joinpath(*relative_parts)" in source
    assert '"--output-dir"' in source

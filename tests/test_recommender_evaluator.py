import json

import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.recommenders import (
    deterministic_ranking, evaluate_ranking, global_popularity_scores,
    personal_history_ranking, ranking_metrics, recency_popularity_scores,
)


def test_perfect_and_imperfect_ranking_metrics():
    perfect = ranking_metrics(["a", "b", "c", "d"], {"a", "b"}, [2, 4])
    assert perfect["recall_at_2"] == 1
    assert perfect["ndcg_at_2"] == 1
    assert perfect["hit_rate_at_2"] == 1
    assert perfect["map_at_10"] == 1
    miss = ranking_metrics(["c", "d", "a", "b"], {"a", "b"}, [2, 4])
    assert miss["recall_at_2"] == 0
    assert miss["hit_rate_at_2"] == 0
    assert miss["recall_at_4"] == 1
    assert 0 < miss["ndcg_at_4"] < 1


def test_deterministic_ranking_is_full_catalog_and_breaks_ties_by_item_id():
    ranking = deterministic_ranking(["c", "a", "b"], {"c": 2, "b": 2})
    assert ranking == ["b", "c", "a"]
    with pytest.raises(ValueError, match="outside the catalog"):
        deterministic_ranking(["a"], {"x": 1})


def test_popularity_and_recency_scores_have_expected_order():
    frame = pd.DataFrame({
        "item_id": ["old", "old", "new"],
        "timestamp": pd.to_datetime(
            ["2020-01-01", "2020-01-01", "2020-12-31"], utc=True
        ),
    })
    assert global_popularity_scores(frame).idxmax() == "old"
    scores = recency_popularity_scores(frame, "2020-12-31", 30)
    assert scores["new"] > scores["old"]
    with pytest.raises(ValueError, match="after its cutoff"):
        recency_popularity_scores(frame, "2019-12-31", 30)


def test_personal_history_is_frequency_then_recency_then_item_id():
    history = pd.DataFrame({
        "item_id": ["a", "a", "b", "c"],
        "timestamp": pd.to_datetime(
            ["2020-01-01", "2020-02-01", "2020-03-01", "2020-01-01"], utc=True
        ),
    })
    ranking = personal_history_ranking(
        history, ["a", "b", "c", "d"],
        pd.Series({"d": 100, "c": 1, "b": 1, "a": 1}),
    )
    assert ranking == ["a", "b", "c", "d"]


def test_personal_history_uses_popularity_only_for_unseen_fallback_items():
    history = pd.DataFrame({
        "item_id": ["seen"],
        "timestamp": pd.to_datetime(["2020-01-01"], utc=True),
    })
    ranking = personal_history_ranking(
        history, ["seen", "rare", "popular"],
        pd.Series({"seen": 1, "rare": 2, "popular": 1000}),
    )
    # A seen item always remains first even if an unseen item is globally popular.
    assert ranking == ["seen", "popular", "rare"]


def test_personal_history_fallback_rejects_out_of_catalog_items():
    history = pd.DataFrame({
        "item_id": ["a"],
        "timestamp": pd.to_datetime(["2020-01-01"], utc=True),
    })
    with pytest.raises(ValueError, match="outside the catalog"):
        personal_history_ranking(history, ["a"], pd.Series({"x": 10}))


def test_evaluator_keeps_seen_items_and_separates_repeat_and_novel():
    query = pd.Series({
        "in_catalog_target_items": json.dumps(["a", "b"]),
    })
    result = evaluate_ranking(
        ["a", "c", "b"], query, {"a"}, {"a", "b", "c"},
        pd.Series({"a": 5, "b": 2, "c": 1}), cutoffs=(1, 3),
    )
    assert result["recall_at_1"] == pytest.approx(.5)
    assert result["repeat_target_recall_at_1"] == 1
    assert result["novel_target_recall_at_1"] == 0
    assert result["novel_target_recall_at_3"] == 1


def test_metrics_reject_duplicate_ranking_and_empty_target():
    with pytest.raises(ValueError, match="duplicate"):
        ranking_metrics(["a", "a"], {"a"})
    with pytest.raises(ValueError, match="at least one"):
        ranking_metrics(["a"], set())

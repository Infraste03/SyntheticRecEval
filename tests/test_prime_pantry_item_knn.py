import json

import pandas as pd

from synthetic_rec_eval.evaluation.prime_pantry_item_knn import (
    build_item_knn, evaluate_item_knn, fit_cointeraction_statistics,
    rank_item_knn,
)


def test_item_knn_uses_user_cointeraction_not_timestamp_baskets():
    training = pd.DataFrame({
        "user_id": ["u1", "u1", "u2", "u2", "u3"],
        "item_id": ["a", "b", "a", "b", "c"],
        "timestamp": pd.to_datetime([
            "2016-01-01", "2016-06-01", "2016-02-01", "2016-09-01", "2016-03-01"
        ], utc=True),
    })
    stats = fit_cointeraction_statistics(training)
    assert stats.pair_user_support[("a", "b")] == 2
    model = build_item_knn(stats, {"a", "b", "c"}, k=20, shrinkage=10, minimum_support=2)
    assert model.neighbors["a"][0][0] == "b"


def test_diagonal_is_absent_and_unseen_excludes_history():
    training = pd.DataFrame({
        "user_id": ["u1", "u1", "u2", "u2"], "item_id": ["a", "b", "a", "b"]
    })
    model = build_item_knn(
        fit_cointeraction_statistics(training), {"a", "b", "c"}, 20, 10, 2
    )
    assert all(neighbor != "a" for neighbor, _ in model.neighbors["a"])
    assert "a" not in rank_item_knn(model, {"a"}, unseen_only=True)


def test_query_uses_real_history_and_reports_ranking_metrics():
    training = pd.DataFrame({
        "user_id": ["s1", "s1", "s2", "s2"], "item_id": ["a", "b", "a", "b"]
    })
    model = build_item_knn(
        fit_cointeraction_statistics(training), {"a", "b", "c"}, 20, 10, 2
    )
    queries = pd.DataFrame([{
        "query_id": "q1", "user_id": "real-user", "cohort": "events_1",
        "in_catalog_target_items": json.dumps(["b"]),
        "novel_target_items": json.dumps(["b"]),
    }])
    result = evaluate_item_knn(model, queries, {"real-user": {"a"}}, "unseen_only", 10)
    assert result.iloc[0].recall_at_10 == 1.0
    assert json.loads(result.iloc[0].recommended_items)[0] == "b"

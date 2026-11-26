import json

import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.prime_pantry_baselines import (
    deterministic_ranking, evaluate_baseline_queries, popularity_scores,
    select_time_decay, summarize_query_metrics, time_decayed_popularity_scores,
)


def training():
    return pd.DataFrame({
        "user_id": ["u1", "u1", "u2", "u2"],
        "item_id": ["a", "b", "a", "c"],
        "timestamp": pd.to_datetime([
            "2016-01-01", "2016-09-30", "2016-01-02", "2016-10-02"
        ], utc=True),
        "rating": [5, 4, 5, 4],
    })


def queries():
    return pd.DataFrame([{
        "query_id": "q1", "user_id": "u1", "cohort": "events_2_5",
        "in_catalog_target_items": json.dumps(["a", "c"]),
        "novel_target_items": json.dumps(["c", "x"]),
    }])


def test_popularity_ranking_is_deterministic_for_zero_and_tied_scores():
    scores = popularity_scores(training(), {"a", "b", "c", "d"})
    assert deterministic_ranking(scores) == ["a", "b", "c", "d"]


def test_time_decay_rewards_recent_events():
    scores = time_decayed_popularity_scores(
        training(), {"a", "b", "c"}, "2016-10-02T23:59:59Z", 7
    )
    ranking = deterministic_ranking(scores)
    assert ranking[:2] == ["c", "b"]


def test_repeat_allowed_and_unseen_only_use_different_candidate_sets():
    ranking = ["a", "b", "c", "d"]
    seen = {"u1": {"a", "b"}}
    repeat = evaluate_baseline_queries(ranking, queries(), seen, "repeat_allowed", k=2)
    unseen = evaluate_baseline_queries(ranking, queries(), seen, "unseen_only", k=2)
    assert repeat.iloc[0].recall_at_2 == pytest.approx(0.5)
    assert json.loads(repeat.iloc[0].recommended_items) == ["a", "b"]
    assert unseen.iloc[0].recall_at_2 == pytest.approx(1.0)
    assert json.loads(unseen.iloc[0].recommended_items) == ["c", "d"]


def test_summary_is_macro_average_and_selection_uses_registered_tiebreaks():
    frame = pd.DataFrame({
        "recall_at_10": [0.0, 1.0], "ndcg_at_10": [0.0, 0.5],
        "hit_rate_at_10": [0.0, 1.0], "map_at_10": [0.0, 0.25],
    })
    summary = summarize_query_metrics(frame)
    assert summary["recall_at_10"] == pytest.approx(0.5)
    candidates = pd.DataFrame([
        {"candidate_order": 1, "half_life_days": 30,
         "ndcg_at_10": 0.2, "recall_at_10": 0.3},
        {"candidate_order": 0, "half_life_days": 7,
         "ndcg_at_10": 0.2, "recall_at_10": 0.3},
    ])
    assert select_time_decay(candidates).half_life_days == 7

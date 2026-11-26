import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.prime_pantry_final_test_protocol import (
    build_prime_pantry_final_test_queries,
)


PROTOCOL = {
    "training_end": "2020-01-31T23:59:59Z",
    "validation_start": "2020-02-01T00:00:00Z",
    "validation_end": "2020-02-29T23:59:59Z",
    "test_start": "2020-03-01T00:00:00Z",
    "test_end": "2020-03-31T23:59:59Z",
    "positive_rating_threshold": 4.0,
    "test_query": "first_positive_test_timestamp_per_eligible_user",
    "same_timestamp_policy": "union_positive_item_targets_preserve_review_events",
    "inference_history": "all_real_positive_events_strictly_before_query",
    "model_training_window": "frozen_original_training_only",
    "catalog": "positive_items_in_real_training",
    "test_may_not_fit_select_or_modify_any_model": True,
}


def events():
    rows = [
        ("e1", "u1", "a", "2020-01-01", 5),
        ("e2", "u1", "b", "2020-02-10", 5),
        ("e3", "u1", "a", "2020-03-05", 5),
        ("e4", "u1", "c", "2020-03-05", 4),
        ("e5", "u1", "b", "2020-03-20", 5),
        ("e6", "u2", "a", "2020-03-02", 5),
        ("e7", "u3", "d", "2020-01-02", 5),
        ("e8", "u3", "d", "2020-03-03", 2),
    ]
    return pd.DataFrame(rows, columns=["event_id", "user_id", "item_id", "timestamp", "rating"])


def test_final_queries_use_frozen_training_and_prequery_real_positive_history():
    result = build_prime_pantry_final_test_queries(events(), PROTOCOL)
    assert len(result.queries) == 1
    query = result.queries.iloc[0]
    assert query.user_id == "u1"
    assert query.target_item_count == 2
    assert query.in_catalog_target_count == 1
    assert query.repeat_target_count == 1
    assert query.novel_target_count == 1
    assert query.history_positive_event_count == 2
    assert result.catalog == {"a", "d"}
    assert result.summary["new_positive_test_users_excluded"] == 1
    assert result.checks.status.eq("PASS").all()


def test_final_query_builder_excludes_events_after_registered_test_end():
    frame = events()
    frame.loc[len(frame)] = ["late", "u1", "a", "2020-04-01", 5]
    result = build_prime_pantry_final_test_queries(frame, PROTOCOL)
    assert result.summary["raw_rows_after_test_end_excluded"] == 1
    assert result.queries.iloc[0].query_timestamp == pd.Timestamp("2020-03-05", tz="UTC")


def test_final_query_builder_rejects_protocol_that_allows_model_changes():
    protocol = dict(PROTOCOL)
    protocol["test_may_not_fit_select_or_modify_any_model"] = False
    with pytest.raises(ValueError, match="may not modify models"):
        build_prime_pantry_final_test_queries(events(), protocol)

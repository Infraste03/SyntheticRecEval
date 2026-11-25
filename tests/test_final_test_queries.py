import json

import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.final_test_protocol import build_final_test_queries


PROTOCOL = {
    "training_end": "2020-01-02T23:59:59Z",
    "validation_start": "2020-01-03T00:00:00Z",
    "validation_end": "2020-01-04T23:59:59Z",
    "test_start": "2020-01-05T00:00:00Z",
    "test_end": "2020-01-06T23:59:59Z",
    "same_timestamp_policy": "union_target_items_preserve_order_ids",
}


def events():
    return pd.DataFrame([
        ("u1", "o1", "a", "2020-01-01"),
        ("u1", "o1", "b", "2020-01-01"),
        ("u1", "v1", "c", "2020-01-03"),
        ("u1", "t1", "a", "2020-01-05"),
        ("u1", "t2", "c", "2020-01-05"),
        ("u1", "t2", "z", "2020-01-05"),
        ("new", "t3", "a", "2020-01-05"),
    ], columns=["user_id", "order_id", "item_id", "timestamp"])


def test_final_query_uses_training_cohort_and_prequery_real_history():
    result = build_final_test_queries(events(), PROTOCOL)
    assert len(result.queries) == 1
    query = result.queries.iloc[0]
    assert query.user_id == "u1"
    assert query.training_order_count == 1
    assert query.history_order_count == 2
    assert query.target_order_count == 2
    assert set(json.loads(query.target_items)) == {"a", "c", "z"}
    assert set(json.loads(query.in_catalog_target_items)) == {"a"}
    assert set(json.loads(query.out_of_catalog_target_items)) == {"c", "z"}
    assert result.summary["new_test_users_excluded"] == 1
    assert result.checks.status.eq("PASS").all()


def test_events_after_test_end_fail_loudly():
    frame = pd.concat([
        events(),
        pd.DataFrame([("u1", "late", "a", "2020-01-07")], columns=events().columns),
    ], ignore_index=True)
    with pytest.raises(ValueError, match="after test_end"):
        build_final_test_queries(frame, PROTOCOL)


def test_history_is_strictly_before_unioned_same_timestamp_target():
    result = build_final_test_queries(events(), PROTOCOL)
    query = result.queries.iloc[0]
    assert query.last_history_timestamp < query.query_timestamp
    assert query.repeat_target_count == 2
    assert query.novel_target_count == 1


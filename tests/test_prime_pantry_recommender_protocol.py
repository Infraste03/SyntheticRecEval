import json

import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.prime_pantry_recommender_protocol import (
    analytical_positive_reviews,
    build_prime_pantry_validation_protocol,
)


PROTOCOL = {
    "train_end": "2016-10-02T23:59:59Z",
    "validation_start": "2016-10-03T00:00:00Z",
    "validation_end": "2017-10-02T23:59:59Z",
    "test_start": "2017-10-03T00:00:00Z",
    "test_end": "2018-10-02T23:59:59Z",
    "primary_preprocessing": "raw",
    "positive_rating_threshold": 4.0,
    "query_policy": "first_positive_timestamp_per_returning_user",
    "same_timestamp_policy": "union_positive_item_targets_preserve_review_events",
    "history_policy": "real_positive_events_strictly_before_query",
    "catalog_policy": "positive_items_in_real_training",
    "eligibility": {
        "require_positive_real_training_history": True,
        "require_positive_validation_target": True,
        "require_in_catalog_target_for_ranking": True,
    },
}


def events(rows):
    frame = pd.DataFrame(
        rows, columns=["user_id", "item_id", "timestamp", "rating", "event_id"]
    )
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame["basket_id"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    frame["order_id"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    return frame


def test_r0_uses_positive_reviews_and_builds_leakage_safe_query():
    frame = events([
        ("u1", "a", "2016-01-01", 5, "e1"),
        ("u1", "b", "2016-02-01", 2, "e2"),  # not positive
        ("u2", "c", "2016-03-01", 4, "e3"),  # no validation return
        ("u1", "a", "2017-01-10", 4, "e4"),  # repeat, in catalog
        ("u1", "x", "2017-01-10", 5, "e5"),  # novel, out of catalog
        ("u3", "d", "2017-02-01", 5, "e6"),  # new validation user
    ])
    result = build_prime_pantry_validation_protocol(frame, PROTOCOL)
    assert set(result.catalog.item_id) == {"a", "c"}
    assert len(result.queries) == 1
    query = result.queries.iloc[0]
    assert query.user_id == "u1"
    assert json.loads(query.target_items) == ["a", "x"]
    assert json.loads(query.in_catalog_target_items) == ["a"]
    assert json.loads(query.out_of_catalog_target_items) == ["x"]
    assert query.history_positive_event_count == 1
    assert query.repeat_target_count == 1
    assert query.novel_target_count == 1
    assert result.summary["validation_new_users_excluded"] == 1
    assert result.summary["validation_target_catalog_coverage"] == pytest.approx(0.5)
    assert result.summary["analytical_test_boundary"] == (
        "TEST_EVENTS_NOT_PASSED_TO_BUILDER"
    )
    assert result.summary["test_status"] == "SEALED_NOT_ANALYZED"
    assert (result.checks.status == "PASS").all()


def test_same_timestamp_reviews_remain_events_but_targets_are_unioned():
    frame = events([
        ("u1", "a", "2016-01-01", 5, "e1"),
        ("u1", "a", "2017-01-10", 4, "e2"),
        ("u1", "a", "2017-01-10", 4, "e3"),  # raw duplicate retained
        ("u1", "b", "2017-01-10", 5, "e4"),
    ])
    query = build_prime_pantry_validation_protocol(frame, PROTOCOL).queries.iloc[0]
    assert query.target_positive_event_count == 3
    assert json.loads(query.target_event_ids) == ["e2", "e3", "e4"]
    assert json.loads(query.target_items) == ["a", "b"]
    assert query.target_item_count == 2


def test_first_positive_timestamp_ignores_earlier_low_rating_review():
    frame = events([
        ("u1", "a", "2016-01-01", 5, "e1"),
        ("u1", "b", "2016-11-01", 1, "e2"),
        ("u1", "c", "2017-02-01", 4, "e3"),
    ])
    query = build_prime_pantry_validation_protocol(frame, PROTOCOL).queries.iloc[0]
    assert query.query_timestamp == pd.Timestamp("2017-02-01", tz="UTC")
    assert query.history_positive_event_count == 1


def test_r0_rejects_any_test_event_at_api_boundary():
    frame = events([
        ("u1", "a", "2016-01-01", 5, "e1"),
        ("u1", "a", "2017-10-03", 5, "e2"),
    ])
    with pytest.raises(ValueError, match="sealed-test violation"):
        build_prime_pantry_validation_protocol(frame, PROTOCOL)


def test_reviews_reject_invented_orders_or_baskets():
    frame = events([("u1", "a", "2016-01-01", 5, "e1")])
    frame.loc[0, "order_id"] = "invented-order"
    with pytest.raises(ValueError, match="invented order"):
        analytical_positive_reviews(frame, 4.0)
    frame.loc[0, "order_id"] = pd.NA
    frame.loc[0, "basket_id"] = "invented-basket"
    with pytest.raises(ValueError, match="invented basket"):
        analytical_positive_reviews(frame, 4.0)


def test_primary_r0_rejects_unregistered_threshold():
    protocol = dict(PROTOCOL)
    protocol["positive_rating_threshold"] = 3.0
    frame = events([("u1", "a", "2016-01-01", 5, "e1")])
    with pytest.raises(ValueError, match="threshold 4.0"):
        build_prime_pantry_validation_protocol(frame, protocol)

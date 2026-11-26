from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

import pandas as pd

from synthetic_rec_eval.evaluation.prime_pantry_recommender_protocol import (
    COHORT_ORDER,
    _cohort_label,
    analytical_positive_reviews,
)


@dataclass(frozen=True)
class PrimePantryFinalTestQueries:
    training_events: pd.DataFrame
    test_events: pd.DataFrame
    catalog: set[str]
    queries: pd.DataFrame
    checks: pd.DataFrame
    summary: dict[str, Any]


def _json(values) -> str:
    return json.dumps(sorted({str(value) for value in values}), separators=(",", ":"))


def _query_id(user_id: str, timestamp: pd.Timestamp) -> str:
    token = f"prime-pantry-final-test|{user_id}|{timestamp.isoformat()}"
    return f"b2c-test-query:{hashlib.sha256(token.encode()).hexdigest()[:20]}"


def build_prime_pantry_final_test_queries(
    events: pd.DataFrame, protocol: dict,
) -> PrimePantryFinalTestQueries:
    train_end = pd.to_datetime(protocol["training_end"], utc=True)
    validation_start = pd.to_datetime(protocol["validation_start"], utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)
    test_start = pd.to_datetime(protocol["test_start"], utc=True)
    test_end = pd.to_datetime(protocol["test_end"], utc=True)
    if not train_end < validation_start <= validation_end < test_start <= test_end:
        raise ValueError("Final temporal windows must be ordered and disjoint")
    expected = {
        "test_query": "first_positive_test_timestamp_per_eligible_user",
        "same_timestamp_policy": "union_positive_item_targets_preserve_review_events",
        "inference_history": "all_real_positive_events_strictly_before_query",
        "model_training_window": "frozen_original_training_only",
        "catalog": "positive_items_in_real_training",
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f"Unsupported final-test {key}: {protocol.get(key)!r}")
    if protocol.get("test_may_not_fit_select_or_modify_any_model") is not True:
        raise ValueError("Final test may not modify models")
    threshold = float(protocol["positive_rating_threshold"])
    if threshold != 4.0:
        raise ValueError("Final test requires the locked positive threshold 4.0")

    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    if frame.empty:
        raise ValueError("Final-test input is empty")
    rows_after_test_end = int((frame["timestamp"] > test_end).sum())
    # The raw Amazon file is loaded as one ingestion object and may extend
    # beyond the registered analytical horizon.  Enforce the horizon before
    # constructing any analytical event, query, target, or metric.
    frame = frame[frame["timestamp"] <= test_end].copy()
    if frame.empty:
        raise ValueError("No event remains at or before final test_end")
    analytical = analytical_positive_reviews(frame, threshold)
    training = analytical[analytical["timestamp"] <= train_end].copy()
    test = analytical[
        analytical["timestamp"].between(test_start, test_end, inclusive="both")
    ].copy()
    if training.empty or test.empty:
        raise ValueError("Positive training and test windows must be non-empty")

    catalog = set(training["item_id"].astype(str))
    training_users = set(training["user_id"].astype(str))
    test_users = set(test["user_id"].astype(str))
    eligible_users = sorted(training_users & test_users)
    cohorts = training.groupby("user_id", as_index=False).agg(
        training_positive_events=("event_id", "size"),
        training_unique_items=("item_id", "nunique"),
    )
    cohorts["cohort"] = cohorts["training_positive_events"].map(_cohort_label)
    cohort_by_user = cohorts.assign(user_id=cohorts.user_id.astype(str)).set_index("user_id")

    rows = []
    for user_id in eligible_users:
        user_test = test[test["user_id"].astype(str) == user_id]
        query_timestamp = user_test["timestamp"].min()
        target = user_test[user_test["timestamp"] == query_timestamp]
        history = analytical[
            (analytical["user_id"].astype(str) == user_id)
            & (analytical["timestamp"] < query_timestamp)
        ]
        if history.empty or not (history["timestamp"] < query_timestamp).all():
            raise RuntimeError(f"Invalid pre-query history for {user_id}")
        target_items = set(target["item_id"].astype(str))
        history_items = set(history["item_id"].astype(str))
        in_catalog = target_items & catalog
        out_catalog = target_items - catalog
        cohort = cohort_by_user.loc[user_id]
        rows.append({
            "query_id": _query_id(user_id, query_timestamp),
            "user_id": user_id,
            "query_timestamp": query_timestamp,
            "target_event_ids": _json(target["event_id"].astype(str)),
            "target_positive_event_count": int(len(target)),
            "target_items": _json(target_items),
            "target_item_count": len(target_items),
            "in_catalog_target_items": _json(in_catalog),
            "in_catalog_target_count": len(in_catalog),
            "out_of_catalog_target_items": _json(out_catalog),
            "out_of_catalog_target_count": len(out_catalog),
            "repeat_target_items": _json(target_items & history_items),
            "repeat_target_count": len(target_items & history_items),
            "novel_target_items": _json(target_items - history_items),
            "novel_target_count": len(target_items - history_items),
            "history_positive_event_count": int(len(history)),
            "history_item_count": len(history_items),
            "last_history_timestamp": history["timestamp"].max(),
            "training_positive_event_count": int(cohort.training_positive_events),
            "cohort": cohort.cohort,
            "evaluable": bool(in_catalog),
        })
    queries = pd.DataFrame(rows)
    checks = [
        ("one_query_per_eligible_user", len(queries) == len(eligible_users)),
        ("queries_unique", not queries["query_id"].duplicated().any()),
        ("query_timestamps_in_test", queries["query_timestamp"].between(
            test_start, test_end, inclusive="both").all()),
        ("histories_strictly_prequery", (
            queries["last_history_timestamp"] < queries["query_timestamp"]
        ).all()),
        ("query_users_have_positive_training", set(queries["user_id"]) <= training_users),
        ("targets_nonempty", (queries["target_item_count"] > 0).all()),
        ("target_catalog_partition_exact", (
            queries["in_catalog_target_count"] + queries["out_of_catalog_target_count"]
            == queries["target_item_count"]
        ).all()),
        ("repeat_novel_partition_exact", (
            queries["repeat_target_count"] + queries["novel_target_count"]
            == queries["target_item_count"]
        ).all()),
        ("same_timestamp_reviews_preserved", (
            queries["target_positive_event_count"] >= queries["target_item_count"]
        ).all()),
        ("cohorts_training_only", queries["cohort"].isin(COHORT_ORDER).all()),
    ]
    check_frame = pd.DataFrame([
        {"check": name, "status": "PASS" if bool(passed) else "FAIL"}
        for name, passed in checks
    ])
    if check_frame["status"].eq("FAIL").any():
        failed = check_frame.loc[check_frame.status == "FAIL", "check"].tolist()
        raise RuntimeError(f"Final-test query invariants failed: {failed}")

    target_total = int(queries["target_item_count"].sum())
    in_catalog_total = int(queries["in_catalog_target_count"].sum())
    summary = {
        "training_positive_events": int(len(training)),
        "training_users": int(training["user_id"].nunique()),
        "catalog_items": len(catalog),
        "positive_test_users": int(test["user_id"].nunique()),
        "eligible_test_users": len(eligible_users),
        "evaluable_test_users": int(queries["evaluable"].sum()),
        "test_target_items": target_total,
        "in_catalog_test_target_items": in_catalog_total,
        "target_catalog_coverage": in_catalog_total / target_total if target_total else None,
        "new_positive_test_users_excluded": len(test_users - training_users),
        "raw_rows_after_test_end_excluded": rows_after_test_end,
        "test_queries_materialized": True,
        "models_fitted_or_selected": False,
        "test_metrics_computed": False,
    }
    return PrimePantryFinalTestQueries(
        training_events=training,
        test_events=test,
        catalog=catalog,
        queries=queries,
        checks=check_frame,
        summary=summary,
    )

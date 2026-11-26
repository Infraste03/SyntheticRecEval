from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

import pandas as pd


COHORT_ORDER = ["events_1", "events_2_5", "events_6_20", "events_21_plus"]


@dataclass(frozen=True)
class PrimePantryValidationProtocol:
    analytical_events: pd.DataFrame
    training_events: pd.DataFrame
    validation_events: pd.DataFrame
    catalog: pd.DataFrame
    cohorts: pd.DataFrame
    queries: pd.DataFrame
    checks: pd.DataFrame
    summary: dict[str, Any]


def _utc(value) -> pd.Timestamp:
    return pd.to_datetime(value, utc=True)


def _json(values) -> str:
    return json.dumps(sorted({str(value) for value in values}), separators=(",", ":"))


def _query_id(user_id: str, timestamp: pd.Timestamp) -> str:
    token = f"prime-pantry-validation|{user_id}|{timestamp.isoformat()}"
    return f"b2c-query:{hashlib.sha256(token.encode()).hexdigest()[:20]}"


def _cohort_label(event_count: int) -> str:
    if event_count == 1:
        return "events_1"
    if event_count <= 5:
        return "events_2_5"
    if event_count <= 20:
        return "events_6_20"
    return "events_21_plus"


def _check_rows(checks: list[tuple[str, bool, str]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"check": name, "status": "PASS" if passed else "FAIL", "detail": detail}
        for name, passed, detail in checks
    ])


def _validate_protocol(protocol: dict) -> tuple[pd.Timestamp, ...]:
    train_end = _utc(protocol["train_end"])
    validation_start = _utc(protocol["validation_start"])
    validation_end = _utc(protocol["validation_end"])
    test_start = _utc(protocol["test_start"])
    test_end = _utc(protocol["test_end"])
    if not train_end < validation_start <= validation_end < test_start <= test_end:
        raise ValueError("Temporal windows must be ordered and non-overlapping")
    expected = {
        "primary_preprocessing": "raw",
        "query_policy": "first_positive_timestamp_per_returning_user",
        "same_timestamp_policy": "union_positive_item_targets_preserve_review_events",
        "history_policy": "real_positive_events_strictly_before_query",
        "catalog_policy": "positive_items_in_real_training",
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f"Unsupported {key}: {protocol.get(key)!r}")
    eligibility = protocol.get("eligibility", {})
    if not all(eligibility.get(key) is True for key in (
        "require_positive_real_training_history",
        "require_positive_validation_target",
        "require_in_catalog_target_for_ranking",
    )):
        raise ValueError("R0 requires all registered eligibility safeguards")
    threshold = float(protocol["positive_rating_threshold"])
    if threshold != 4.0:
        raise ValueError("Primary R0 requires the preregistered rating threshold 4.0")
    return train_end, validation_start, validation_end, test_start, test_end


def analytical_positive_reviews(events: pd.DataFrame, threshold: float) -> pd.DataFrame:
    required = {"user_id", "item_id", "timestamp", "rating", "event_id"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Prime Pantry events missing columns: {sorted(missing)}")
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame["rating"] = pd.to_numeric(frame.rating, errors="raise")
    if frame[list(required)].isna().any().any():
        raise ValueError("Prime Pantry reviews contain null required event fields")
    if frame.event_id.astype(str).duplicated().any():
        raise ValueError("Prime Pantry event_id must identify one review record")
    if "order_id" in frame and frame.order_id.notna().any():
        raise ValueError("Prime Pantry reviews must not contain invented order identifiers")
    if "basket_id" in frame and frame.basket_id.notna().any():
        raise ValueError("Prime Pantry reviews must not contain invented basket identifiers")
    positive = frame[frame.rating >= float(threshold)].copy()
    return positive.sort_values(
        ["timestamp", "user_id", "event_id"], kind="stable"
    ).reset_index(drop=True)


def build_prime_pantry_validation_protocol(
    events: pd.DataFrame, protocol: dict,
) -> PrimePantryValidationProtocol:
    (
        train_end, validation_start, validation_end, _test_start, _test_end,
    ) = _validate_protocol(protocol)

    # Hard analytical boundary: callers may pass only development data. The
    # builder rejects, and therefore cannot inspect, any event in the test window.
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    if frame.empty:
        raise ValueError("Prime Pantry development data is empty")
    if (frame.timestamp > validation_end).any():
        raise ValueError("B2C R0 received an event after validation_end (sealed-test violation)")

    threshold = float(protocol["positive_rating_threshold"])
    analytical = analytical_positive_reviews(frame, threshold)
    training = analytical[analytical.timestamp <= train_end].copy()
    validation = analytical[
        analytical.timestamp.between(validation_start, validation_end, inclusive="both")
    ].copy()
    if training.empty:
        raise ValueError("Positive Prime Pantry training view is empty")

    catalog = training.groupby("item_id", as_index=False).agg(
        training_positive_events=("event_id", "size"),
        training_users=("user_id", "nunique"),
        first_training_timestamp=("timestamp", "min"),
        last_training_timestamp=("timestamp", "max"),
        mean_training_rating=("rating", "mean"),
    )
    catalog = catalog.sort_values(
        ["training_positive_events", "item_id"],
        ascending=[False, True], kind="stable",
    ).reset_index(drop=True)
    catalog["popularity_rank"] = range(1, len(catalog) + 1)
    catalog_items = set(catalog.item_id.astype(str))

    cohorts = training.groupby("user_id", as_index=False).agg(
        training_positive_events=("event_id", "size"),
        training_unique_items=("item_id", "nunique"),
        first_training_timestamp=("timestamp", "min"),
        last_training_timestamp=("timestamp", "max"),
    )
    cohorts["cohort"] = cohorts.training_positive_events.map(_cohort_label)
    training_users = set(cohorts.user_id.astype(str))
    validation_users = set(validation.user_id.astype(str))
    returning_users = training_users & validation_users
    new_validation_users = validation_users - training_users

    query_rows: list[dict[str, Any]] = []
    for user_id in sorted(returning_users):
        user_validation = validation[validation.user_id.astype(str) == user_id]
        query_timestamp = user_validation.timestamp.min()
        target = user_validation[user_validation.timestamp == query_timestamp]
        target_items = set(target.item_id.astype(str))
        history = analytical[
            (analytical.user_id.astype(str) == user_id)
            & (analytical.timestamp < query_timestamp)
        ]
        seen_items = set(history.item_id.astype(str))
        in_catalog = target_items & catalog_items
        out_catalog = target_items - catalog_items
        repeat_targets = target_items & seen_items
        novel_targets = target_items - seen_items
        cohort_row = cohorts[cohorts.user_id.astype(str) == user_id].iloc[0]
        query_rows.append({
            "query_id": _query_id(user_id, query_timestamp),
            "user_id": user_id,
            "query_timestamp": query_timestamp,
            "target_event_ids": _json(target.event_id.astype(str)),
            "target_positive_event_count": int(len(target)),
            "target_items": _json(target_items),
            "target_item_count": len(target_items),
            "in_catalog_target_items": _json(in_catalog),
            "in_catalog_target_count": len(in_catalog),
            "out_of_catalog_target_items": _json(out_catalog),
            "out_of_catalog_target_count": len(out_catalog),
            "repeat_target_items": _json(repeat_targets),
            "repeat_target_count": len(repeat_targets),
            "novel_target_items": _json(novel_targets),
            "novel_target_count": len(novel_targets),
            "history_positive_event_count": int(len(history)),
            "history_item_count": len(seen_items),
            "last_history_timestamp": history.timestamp.max(),
            "training_positive_event_count": int(cohort_row.training_positive_events),
            "cohort": cohort_row.cohort,
            "evaluable": bool(in_catalog),
        })

    query_columns = [
        "query_id", "user_id", "query_timestamp", "target_event_ids",
        "target_positive_event_count", "target_items", "target_item_count",
        "in_catalog_target_items", "in_catalog_target_count",
        "out_of_catalog_target_items", "out_of_catalog_target_count",
        "repeat_target_items", "repeat_target_count", "novel_target_items",
        "novel_target_count", "history_positive_event_count", "history_item_count",
        "last_history_timestamp", "training_positive_event_count", "cohort", "evaluable",
    ]
    queries = pd.DataFrame(query_rows, columns=query_columns)

    query_users = set(queries.user_id.astype(str))
    target_total = int(queries.target_item_count.sum()) if len(queries) else 0
    in_catalog_total = int(queries.in_catalog_target_count.sum()) if len(queries) else 0
    checks = [
        ("input_development_only", bool((frame.timestamp <= validation_end).all()),
         f"max_timestamp={frame.timestamp.max()}"),
        ("raw_records_not_deduplicated", len(frame) == len(events),
         f"development_rows={len(frame)}"),
        ("reviews_have_no_orders", "order_id" not in frame or not frame.order_id.notna().any(),
         "order_id remains null"),
        ("reviews_have_no_baskets", "basket_id" not in frame or not frame.basket_id.notna().any(),
         "basket_id remains null"),
        ("positive_threshold_fixed", threshold == 4.0, f"threshold={threshold}"),
        ("training_at_or_before_cutoff", bool((training.timestamp <= train_end).all()),
         f"max={training.timestamp.max()}"),
        ("validation_inside_window", bool(validation.empty or validation.timestamp.between(
            validation_start, validation_end, inclusive="both"
        ).all()), f"positive_events={len(validation)}"),
        ("catalog_positive_training_only",
         bool((catalog.last_training_timestamp <= train_end).all()), f"items={len(catalog)}"),
        ("one_query_per_returning_user", len(queries) == len(query_users) == len(returning_users),
         f"queries={len(queries)}, returning_users={len(returning_users)}"),
        ("new_validation_users_excluded", not bool(query_users & new_validation_users),
         f"new_positive_validation_users={len(new_validation_users)}"),
        ("query_users_have_positive_training_history", query_users <= training_users,
         f"query_users={len(query_users)}"),
        ("query_timestamps_in_validation", bool(queries.empty or queries.query_timestamp.between(
            validation_start, validation_end, inclusive="both"
        ).all()), f"queries={len(queries)}"),
        ("history_strictly_precedes_query", bool(queries.empty or (
            queries.last_history_timestamp < queries.query_timestamp
        ).all()), "strict timestamp comparison"),
        ("targets_nonempty", bool(queries.empty or (queries.target_item_count > 0).all()),
         f"distinct_target_items={target_total}"),
        ("target_catalog_partition_exact", bool(queries.empty or (
            queries.in_catalog_target_count + queries.out_of_catalog_target_count
            == queries.target_item_count
        ).all()), "in_catalog + out_of_catalog = target"),
        ("repeat_novel_partition_exact", bool(queries.empty or (
            queries.repeat_target_count + queries.novel_target_count
            == queries.target_item_count
        ).all()), "repeat + novel = target"),
        ("same_timestamp_reviews_preserved", bool(queries.empty or (
            queries.target_positive_event_count >= queries.target_item_count
        ).all()), "events are preserved; item targets are unioned"),
        ("test_window_sealed", True, "builder API rejects timestamp > validation_end"),
    ]
    check_frame = _check_rows(checks)
    if (check_frame.status == "FAIL").any():
        failures = check_frame.loc[check_frame.status == "FAIL", "check"].tolist()
        raise RuntimeError(f"Prime Pantry validation protocol checks failed: {failures}")

    cohorts = cohorts.merge(
        queries[["user_id", "evaluable"]].assign(validation_returned=True),
        on="user_id", how="left",
    )
    cohorts["validation_returned"] = cohorts.validation_returned.fillna(False).astype(bool)
    cohorts["evaluable"] = cohorts.evaluable.fillna(False).astype(bool)
    cohort_summary = []
    for label in [*COHORT_ORDER, "all"]:
        subset = cohorts if label == "all" else cohorts[cohorts.cohort == label]
        cohort_summary.append({
            "cohort": label,
            "training_users": len(subset),
            "validation_returning_users": int(subset.validation_returned.sum()),
            "validation_evaluable_users": int(subset.evaluable.sum()),
        })

    summary = {
        "primary_preprocessing": "raw",
        "positive_rating_threshold": threshold,
        "development_rows": int(len(frame)),
        "training_positive_events": int(len(training)),
        "training_users": int(training.user_id.nunique()),
        "catalog_items": int(len(catalog)),
        "validation_positive_events": int(len(validation)),
        "validation_positive_users": int(validation.user_id.nunique()),
        "validation_new_users_excluded": int(len(new_validation_users)),
        "validation_returning_users": int(len(returning_users)),
        "validation_queries": int(len(queries)),
        "validation_evaluable_users": int(queries.evaluable.sum()) if len(queries) else 0,
        "validation_same_timestamp_multi_event_queries": int(
            (queries.target_positive_event_count > 1).sum()
        ) if len(queries) else 0,
        "validation_target_items": target_total,
        "validation_in_catalog_target_items": in_catalog_total,
        "validation_target_catalog_coverage": (
            in_catalog_total / target_total if target_total else None
        ),
        "cohorts": cohort_summary,
        # This status is scoped to the analytical builder. The immutable raw
        # source may be read by the ingestion boundary before it is filtered.
        "analytical_test_boundary": "TEST_EVENTS_NOT_PASSED_TO_BUILDER",
        "test_status": "SEALED_NOT_ANALYZED",
    }
    return PrimePantryValidationProtocol(
        analytical_events=analytical,
        training_events=training,
        validation_events=validation,
        catalog=catalog,
        cohorts=cohorts,
        queries=queries,
        checks=check_frame,
        summary=summary,
    )

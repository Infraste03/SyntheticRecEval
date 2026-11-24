from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

import pandas as pd


COHORT_ORDER = ["orders_1_5", "orders_6_20", "orders_21_plus"]


@dataclass(frozen=True)
class ValidationProtocol:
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
    token = f"validation|{user_id}|{timestamp.isoformat()}"
    return f"query:{hashlib.sha256(token.encode()).hexdigest()[:20]}"


def _cohort_label(order_count: int) -> str:
    if order_count <= 5:
        return "orders_1_5"
    if order_count <= 20:
        return "orders_6_20"
    return "orders_21_plus"


def analytical_order_items(events: pd.DataFrame) -> pd.DataFrame:
    required = {"user_id", "item_id", "timestamp", "order_id"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"B2B events missing columns: {sorted(missing)}")
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    if frame[list(required)].isna().any().any():
        raise ValueError("B2B order-item events contain null required identifiers")
    integrity = frame.groupby("order_id").agg(
        users=("user_id", "nunique"), timestamps=("timestamp", "nunique")
    )
    invalid = integrity[(integrity.users != 1) | (integrity.timestamps != 1)]
    if not invalid.empty:
        raise ValueError(
            "ORDER_ID must identify exactly one user and timestamp; invalid="
            f"{invalid.index.astype(str).tolist()[:5]}"
        )
    return (
        frame.drop_duplicates(["order_id", "item_id"], keep="first")
        .sort_values(["timestamp", "order_id", "item_id"], kind="stable")
        .reset_index(drop=True)
    )


def _check_rows(checks: list[tuple[str, bool, str]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"check": name, "status": "PASS" if passed else "FAIL", "detail": detail}
        for name, passed, detail in checks
    ])


def build_validation_protocol(events: pd.DataFrame, protocol: dict) -> ValidationProtocol:
    train_end = _utc(protocol["train_end"])
    validation_start = _utc(protocol["validation_start"])
    validation_end = _utc(protocol["validation_end"])
    test_start = _utc(protocol["test_start"])
    test_end = _utc(protocol["test_end"])
    if not train_end < validation_start <= validation_end < test_start <= test_end:
        raise ValueError("Temporal windows must be ordered and non-overlapping")
    policy = protocol.get("same_timestamp_order_policy")
    if policy != "union_target_items_preserve_order_ids":
        raise ValueError("Unsupported same-timestamp order policy")

    # The caller must pass development data only.  This is a hard API barrier:
    # R0 cannot inspect, count, or materialize any test event.
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    if (frame.timestamp > validation_end).any():
        raise ValueError("R0 received an event after validation_end (sealed-test violation)")
    analytical = analytical_order_items(frame)
    training = analytical[analytical.timestamp <= train_end].copy()
    validation = analytical[
        analytical.timestamp.between(validation_start, validation_end, inclusive="both")
    ].copy()
    if training.empty:
        raise ValueError("Training analytical view is empty")

    catalog = training.groupby("item_id", as_index=False).agg(
        training_interactions=("order_id", "size"),
        training_orders=("order_id", "nunique"),
        training_users=("user_id", "nunique"),
        first_training_timestamp=("timestamp", "min"),
        last_training_timestamp=("timestamp", "max"),
    )
    catalog = catalog.sort_values(
        ["training_interactions", "item_id"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    catalog["popularity_rank"] = range(1, len(catalog) + 1)
    catalog_items = set(catalog.item_id.astype(str))

    train_orders = training[["user_id", "order_id", "timestamp"]].drop_duplicates()
    cohorts = train_orders.groupby("user_id", as_index=False).agg(
        training_orders=("order_id", "nunique"),
        first_training_timestamp=("timestamp", "min"),
        last_training_timestamp=("timestamp", "max"),
    )
    cohorts["cohort"] = cohorts.training_orders.map(_cohort_label)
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
        target_orders = set(target.order_id.astype(str))
        history = analytical[
            (analytical.user_id.astype(str) == user_id)
            & (analytical.timestamp < query_timestamp)
        ]
        history_orders = history[["order_id", "timestamp"]].drop_duplicates()
        last_history_timestamp = history.timestamp.max()
        last_basket = history[history.timestamp == last_history_timestamp]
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
            "target_order_ids": _json(target_orders),
            "target_order_count": len(target_orders),
            "target_items": _json(target_items),
            "target_item_count": len(target_items),
            "in_catalog_target_items": _json(in_catalog),
            "in_catalog_target_count": len(in_catalog),
            "out_of_catalog_target_items": _json(out_catalog),
            "out_of_catalog_target_count": len(out_catalog),
            "repeat_target_count": len(repeat_targets),
            "novel_target_count": len(novel_targets),
            "history_order_count": history_orders.order_id.nunique(),
            "history_item_count": len(seen_items),
            "last_history_timestamp": last_history_timestamp,
            "last_basket_items": _json(last_basket.item_id.astype(str)),
            "training_order_count": int(cohort_row.training_orders),
            "cohort": cohort_row.cohort,
            "evaluable": bool(in_catalog),
        })
    queries = pd.DataFrame(query_rows)
    if queries.empty:
        queries = pd.DataFrame(columns=[
            "query_id", "user_id", "query_timestamp", "target_order_ids",
            "target_order_count", "target_items", "target_item_count",
            "in_catalog_target_items", "in_catalog_target_count",
            "out_of_catalog_target_items", "out_of_catalog_target_count",
            "repeat_target_count", "novel_target_count", "history_order_count",
            "history_item_count", "last_history_timestamp", "last_basket_items",
            "training_order_count", "cohort", "evaluable",
        ])

    query_users = set(queries.user_id.astype(str))
    target_total = int(queries.target_item_count.sum()) if len(queries) else 0
    in_catalog_total = int(queries.in_catalog_target_count.sum()) if len(queries) else 0
    checks = [
        ("input_development_only", bool((frame.timestamp <= validation_end).all()),
         f"max_timestamp={frame.timestamp.max()}"),
        ("analytical_order_item_unique",
         not analytical.duplicated(["order_id", "item_id"]).any(),
         f"rows={len(analytical)}"),
        ("training_at_or_before_cutoff", bool((training.timestamp <= train_end).all()),
         f"max={training.timestamp.max()}"),
        ("validation_inside_window", bool(validation.empty or (
            validation.timestamp.between(validation_start, validation_end, inclusive="both").all()
        )), f"rows={len(validation)}"),
        ("catalog_training_only", bool((catalog.last_training_timestamp <= train_end).all()),
         f"items={len(catalog)}"),
        ("one_query_per_returning_user", len(queries) == len(query_users) == len(returning_users),
         f"queries={len(queries)}, returning_users={len(returning_users)}"),
        ("new_validation_users_excluded", not bool(query_users & new_validation_users),
         f"new_validation_users={len(new_validation_users)}"),
        ("query_users_have_training_history", query_users <= training_users,
         f"query_users={len(query_users)}"),
        ("query_timestamps_in_validation", bool(queries.empty or queries.query_timestamp.between(
            validation_start, validation_end, inclusive="both"
        ).all()), f"queries={len(queries)}"),
        ("history_strictly_precedes_query", bool(queries.empty or (
            queries.last_history_timestamp < queries.query_timestamp
        ).all()), "strict timestamp comparison"),
        ("targets_nonempty", bool(queries.empty or (queries.target_item_count > 0).all()),
         f"target_items={target_total}"),
        ("target_catalog_partition_exact", bool(queries.empty or (
            queries.in_catalog_target_count + queries.out_of_catalog_target_count
            == queries.target_item_count
        ).all()), "in_catalog + out_of_catalog = target"),
        ("repeat_novel_partition_exact", bool(queries.empty or (
            queries.repeat_target_count + queries.novel_target_count
            == queries.target_item_count
        ).all()), "repeat + novel = target"),
        ("same_timestamp_orders_unioned", bool(queries.empty or (
            queries.target_order_count >= 1
        ).all()), f"multi_order_queries={int((queries.target_order_count > 1).sum())}"),
        ("test_window_sealed", True, "builder API rejects timestamp > validation_end"),
    ]
    check_frame = _check_rows(checks)
    if (check_frame.status == "FAIL").any():
        failures = check_frame.loc[check_frame.status == "FAIL", "check"].tolist()
        raise RuntimeError(f"Validation protocol checks failed: {failures}")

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
            "cohort": label, "training_users": len(subset),
            "validation_returning_users": int(subset.validation_returned.sum()),
            "validation_evaluable_users": int(subset.evaluable.sum()),
        })
    summary = {
        "training_rows_raw_input": int((frame.timestamp <= train_end).sum()),
        "training_order_item_pairs": int(len(training)),
        "training_orders": int(training.order_id.nunique()),
        "training_users": int(training.user_id.nunique()),
        "catalog_items": int(len(catalog)),
        "validation_order_item_pairs": int(len(validation)),
        "validation_orders": int(validation.order_id.nunique()),
        "validation_users": int(validation.user_id.nunique()),
        "validation_new_users_excluded": int(len(new_validation_users)),
        "validation_returning_users": int(len(returning_users)),
        "validation_queries": int(len(queries)),
        "validation_evaluable_users": int(queries.evaluable.sum()) if len(queries) else 0,
        "validation_multi_order_first_timestamp_queries": int(
            (queries.target_order_count > 1).sum()
        ) if len(queries) else 0,
        "validation_target_items": target_total,
        "validation_in_catalog_target_items": in_catalog_total,
        "validation_target_catalog_coverage": (
            in_catalog_total / target_total if target_total else None
        ),
        "cohorts": cohort_summary,
        "test_status": "SEALED_NOT_MATERIALIZED",
    }
    return ValidationProtocol(
        analytical_events=analytical, training_events=training,
        validation_events=validation, catalog=catalog, cohorts=cohorts,
        queries=queries, checks=check_frame, summary=summary,
    )

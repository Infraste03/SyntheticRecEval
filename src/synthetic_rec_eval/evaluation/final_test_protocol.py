from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import pandas as pd

from synthetic_rec_eval.evaluation.recommender_protocol import (
    _cohort_label, analytical_order_items,
)


@dataclass(frozen=True)
class FinalTestQueries:
    training_events: pd.DataFrame
    test_events: pd.DataFrame
    catalog: set[str]
    queries: pd.DataFrame
    checks: pd.DataFrame
    summary: dict


def _json(values) -> str:
    return json.dumps(sorted({str(value) for value in values}), separators=(",", ":"))


def _query_id(user_id: str, timestamp: pd.Timestamp) -> str:
    token = f"final-test|{user_id}|{timestamp.isoformat()}"
    return f"test-query:{hashlib.sha256(token.encode()).hexdigest()[:20]}"


def build_final_test_queries(events: pd.DataFrame, protocol: dict) -> FinalTestQueries:
    """Materialize the once-only real temporal test queries.

    Cohorts and catalog are defined strictly at the training cutoff. Inference
    histories may include later real events, but always strictly precede the
    user's first test timestamp. No target information enters a history.
    """
    train_end = pd.to_datetime(protocol["training_end"], utc=True)
    validation_start = pd.to_datetime(protocol["validation_start"], utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)
    test_start = pd.to_datetime(protocol["test_start"], utc=True)
    test_end = pd.to_datetime(protocol["test_end"], utc=True)
    if not train_end < validation_start <= validation_end < test_start <= test_end:
        raise ValueError("Final temporal windows must be ordered and disjoint")
    if protocol["same_timestamp_policy"] != "union_target_items_preserve_order_ids":
        raise ValueError("Unsupported final-test same-timestamp policy")

    analytical = analytical_order_items(events)
    if (analytical.timestamp > test_end).any():
        raise ValueError("Final-test builder received an event after test_end")
    training = analytical[analytical.timestamp <= train_end].copy()
    test = analytical[
        analytical.timestamp.between(test_start, test_end, inclusive="both")
    ].copy()
    if training.empty or test.empty:
        raise ValueError("Training and test windows must both be non-empty")
    catalog = set(training.item_id.astype(str))
    train_orders = training[["user_id", "order_id", "timestamp"]].drop_duplicates()
    cohorts = train_orders.groupby("user_id", as_index=False).agg(
        training_orders=("order_id", "nunique")
    )
    cohorts["cohort"] = cohorts.training_orders.map(_cohort_label)
    cohort_by_user = cohorts.set_index(cohorts.user_id.astype(str))
    eligible_users = sorted(
        set(training.user_id.astype(str)) & set(test.user_id.astype(str))
    )

    rows = []
    for user_id in eligible_users:
        user_test = test[test.user_id.astype(str) == user_id]
        query_time = user_test.timestamp.min()
        target = user_test[user_test.timestamp == query_time]
        history = analytical[
            (analytical.user_id.astype(str) == user_id)
            & (analytical.timestamp < query_time)
        ].copy()
        if history.empty or not (history.timestamp < query_time).all():
            raise RuntimeError(f"Invalid final history for user {user_id}")
        target_items = set(target.item_id.astype(str))
        history_items = set(history.item_id.astype(str))
        in_catalog = target_items & catalog
        out_catalog = target_items - catalog
        cohort = cohort_by_user.loc[user_id]
        rows.append({
            "query_id": _query_id(user_id, query_time),
            "user_id": user_id,
            "query_timestamp": query_time,
            "target_order_ids": _json(target.order_id.astype(str)),
            "target_order_count": int(target.order_id.nunique()),
            "target_items": _json(target_items),
            "target_item_count": len(target_items),
            "in_catalog_target_items": _json(in_catalog),
            "in_catalog_target_count": len(in_catalog),
            "out_of_catalog_target_items": _json(out_catalog),
            "out_of_catalog_target_count": len(out_catalog),
            "repeat_target_count": len(target_items & history_items),
            "novel_target_count": len(target_items - history_items),
            "history_order_count": int(history.order_id.nunique()),
            "history_item_count": len(history_items),
            "last_history_timestamp": history.timestamp.max(),
            "training_order_count": int(cohort.training_orders),
            "cohort": cohort.cohort,
            "evaluable": bool(in_catalog),
        })
    queries = pd.DataFrame(rows)
    checks = [
        ("one_query_per_eligible_user", len(queries) == len(eligible_users)),
        ("queries_unique", not queries.query_id.duplicated().any()),
        ("query_timestamps_in_test", queries.query_timestamp.between(
            test_start, test_end, inclusive="both"
        ).all()),
        ("histories_strictly_prequery",
         (queries.last_history_timestamp < queries.query_timestamp).all()),
        ("cohorts_training_only", (queries.training_order_count >= 1).all()),
        ("target_catalog_partition_exact", (
            queries.in_catalog_target_count + queries.out_of_catalog_target_count
            == queries.target_item_count
        ).all()),
        ("repeat_novel_partition_exact", (
            queries.repeat_target_count + queries.novel_target_count
            == queries.target_item_count
        ).all()),
        ("new_test_users_excluded", set(queries.user_id) <= set(training.user_id.astype(str))),
    ]
    check_frame = pd.DataFrame([
        {"check": name, "status": "PASS" if bool(passed) else "FAIL"}
        for name, passed in checks
    ])
    if (check_frame.status == "FAIL").any():
        raise RuntimeError("Final-test query invariants failed")
    summary = {
        "training_users": int(training.user_id.nunique()),
        "catalog_items": len(catalog),
        "raw_test_users": int(test.user_id.nunique()),
        "eligible_test_users": len(eligible_users),
        "evaluable_test_users": int(queries.evaluable.sum()),
        "test_target_items": int(queries.target_item_count.sum()),
        "in_catalog_test_target_items": int(queries.in_catalog_target_count.sum()),
        "target_catalog_coverage": float(
            queries.in_catalog_target_count.sum() / queries.target_item_count.sum()
        ) if queries.target_item_count.sum() else None,
        "new_test_users_excluded": int(
            len(set(test.user_id.astype(str)) - set(training.user_id.astype(str)))
        ),
        "test_queries_materialized": True,
        "models_fitted_or_selected": False,
        "test_metrics_computed": False,
    }
    return FinalTestQueries(training, test, catalog, queries, check_frame, summary)


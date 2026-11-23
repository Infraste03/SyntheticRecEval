import math

import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.behavioral_tables import (
    behavioral_metrics_by_cohort,
    popularity_comparison_metrics,
    prepare_b2b_behavior,
)


def artificial_events() -> pd.DataFrame:
    rows = []
    # u1: two orders, one later repeat of a, and a duplicate order-item row.
    for order, date, items in [
        ("o1", "2027-01-01", ["a", "b", "a"]),
        ("o2", "2027-12-20", ["a", "c"]),
    ]:
        for item in items:
            rows.append((order, "u1", item, date))
    # u2: six single-item orders, no repeated item.
    for number, item in enumerate("defghi", start=1):
        rows.append((f"p{number}", "u2", item, f"2027-06-{number:02d}"))
    return pd.DataFrame(
        rows, columns=["order_id", "user_id", "item_id", "timestamp"]
    )


def metric_value(table: pd.DataFrame, cohort: str, metric: str) -> float:
    row = table[(table.cohort == cohort) & (table.metric == metric)]
    assert len(row) == 1
    return float(row.iloc[0].value)


def test_profiles_count_orders_and_remove_only_order_item_duplicates():
    pairs, orders, profiles = prepare_b2b_behavior(
        artificial_events(), "2027-12-20T23:59:59Z"
    )
    assert len(pairs) == 10
    assert len(orders) == 8
    u1 = profiles.set_index("user_id").loc["u1"]
    assert u1.orders == 2
    assert u1.interactions == 4
    assert u1.unique_items == 3
    assert u1.repeats == 1
    assert u1.repeat_rate == pytest.approx(0.25)
    assert u1.orders_last_90_days == 1


def test_behavioral_table_uses_fixed_activity_cohorts_and_repeat_denominators():
    metrics, _ = behavioral_metrics_by_cohort(
        artificial_events(), "2027-12-20T23:59:59Z", set("abcdefghi")
    )
    assert metric_value(metrics, "orders_1_5", "users") == 1
    assert metric_value(metrics, "orders_6_20", "users") == 1
    assert metric_value(metrics, "orders_21_plus", "users") == 0
    assert metric_value(metrics, "orders_1_5", "aggregate_repeat_rate") == pytest.approx(0.25)
    assert metric_value(metrics, "all_users", "aggregate_repeat_rate") == pytest.approx(0.1)
    assert metric_value(metrics, "orders_1_5", "active_within_365_days_rate") == 1


def test_popularity_comparison_has_zero_js_and_unit_rank_for_identical_counts():
    _, popularity = behavioral_metrics_by_cohort(
        artificial_events(), "2027-12-20T23:59:59Z", set("abcdefghi")
    )
    comparison = popularity_comparison_metrics(popularity, popularity)
    for cohort in popularity:
        js = metric_value(comparison, cohort, "item_popularity_js_divergence")
        spearman = metric_value(comparison, cohort, "item_popularity_spearman")
        # The empty 21+ cohort has a constant zero vector, so rank correlation
        # and divergence are deliberately undefined rather than artificial.
        if cohort == "orders_21_plus":
            assert math.isnan(js)
            assert math.isnan(spearman)
        else:
            assert js == 0
            assert spearman == pytest.approx(1.0)
            weighted = metric_value(
                comparison, cohort, "item_popularity_weighted_spearman"
            )
            if cohort != "orders_6_20":
                assert weighted == pytest.approx(1.0)
            else:
                assert math.isnan(weighted)
            assert metric_value(
                comparison, cohort, "top_10pct_item_overlap_rate"
            ) == pytest.approx(1.0)


def test_popularity_identity_control_detects_head_item_replacement():
    real = {"all_users": pd.Series(
        [10.0, 8.0, 2.0, 1.0], index=["a", "b", "c", "d"]
    )}
    synthetic = {"all_users": pd.Series(
        [9.0, 10.0, 1.0, 2.0], index=["a", "b", "c", "d"]
    )}
    comparison = popularity_comparison_metrics(
        real, synthetic, top_fractions=(0.25, 0.50),
        real_frequency_thresholds=(2,),
    )
    assert metric_value(
        comparison, "all_users", "top_25pct_item_overlap_rate"
    ) == 0.0
    assert metric_value(
        comparison, "all_users", "top_50pct_item_overlap_rate"
    ) == 1.0
    assert metric_value(
        comparison, "all_users", "item_popularity_weighted_spearman"
    ) < 1.0


def test_behavioral_table_rejects_events_after_training_cutoff():
    leaked = artificial_events()
    leaked.loc[len(leaked)] = ["future", "u1", "z", "2027-12-21"]
    with pytest.raises(ValueError, match="after the training cutoff"):
        prepare_b2b_behavior(leaked, "2027-12-20T23:59:59Z")

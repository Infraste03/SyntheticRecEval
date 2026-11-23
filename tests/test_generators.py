import pandas as pd
import pytest

from synthetic_rec_eval.generators import B2BGenerator, PrimePantryGenerator
from synthetic_rec_eval.generators.b2b import (
    _normalize_maturity_by_user, _pool_short_history_profiles,
)
from synthetic_rec_eval.evaluation import b2b_fidelity_metrics


def b2b_fixture():
    rows = [
        ("u1", "a", "2026-01-01", "o1"),
        ("u1", "b", "2026-01-01", "o1"),
        ("u1", "a", "2026-03-01", "o2"),
        ("u2", "c", "2026-02-01", "o3"),
        ("u2", "c", "2026-04-01", "o4"),
        ("u3", "d", "2026-05-01", "o5"),
    ]
    frame = pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp", "order_id"])
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame["event_id"] = [f"e{i}" for i in range(len(frame))]
    frame["basket_id"] = frame.order_id
    return frame


@pytest.mark.parametrize("strategy", ["aggregate", "behavior_aware", "structure_aware"])
def test_b2b_generators_are_reproducible_and_preserve_order_structure(strategy):
    real = b2b_fixture()
    first = B2BGenerator(strategy, seed=17).fit(real, "2026-12-31").generate().events
    second = B2BGenerator(strategy, seed=17).fit(real, "2026-12-31").generate().events
    pd.testing.assert_frame_equal(first, second)
    assert first.user_id.nunique() == real.user_id.nunique()
    assert first.order_id.nunique() == real.order_id.nunique()
    assert first.item_id.nunique() == real.item_id.nunique()
    assert first.timestamp.max() <= pd.Timestamp("2026-12-31", tz="UTC")
    assert not set(first.user_id) & set(real.user_id)
    checks = first.groupby("order_id").agg(users=("user_id", "nunique"), dates=("timestamp", "nunique"))
    assert checks.users.eq(1).all() and checks.dates.eq(1).all()
    assert not first.duplicated(["order_id", "item_id"]).any()


def prime_fixture():
    rows = [
        ("u1", "a", 5.0, "2015-01-01"),
        ("u1", "b", 4.0, "2015-02-01"),
        ("u2", "a", 1.0, "2015-01-15"),
        ("u3", "c", 5.0, "2015-03-01"),
        ("u3", "c", 5.0, "2015-03-01"),
    ]
    frame = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame["event_id"] = [f"r{i}" for i in range(len(frame))]
    return frame


@pytest.mark.parametrize("strategy", ["aggregate", "behavior_aware", "structure_aware"])
def test_prime_generators_preserve_exact_margins_without_orders(strategy):
    real = prime_fixture()
    synthetic = PrimePantryGenerator(strategy, seed=23).fit(
        real, "2015-12-31"
    ).generate().events
    assert len(synthetic) == len(real)
    assert synthetic.user_id.nunique() == real.user_id.nunique()
    assert synthetic.item_id.value_counts().sort_index().equals(
        real.item_id.value_counts().sort_index()
    )
    assert synthetic.rating.value_counts().sort_index().equals(
        real.rating.value_counts().sort_index()
    )
    assert synthetic.order_id.isna().all() and synthetic.basket_id.isna().all()
    assert synthetic.timestamp.max() <= pd.Timestamp("2015-12-31", tz="UTC")


def test_generators_reject_future_events():
    real = b2b_fixture()
    with pytest.raises(ValueError, match="leakage"):
        B2BGenerator("aggregate", 1).fit(real, "2026-01-15")


def test_behavior_aware_b2b_reports_repeat_interval_distribution():
    real = b2b_fixture()
    synthetic = B2BGenerator("behavior_aware", seed=19).fit(
        real, "2026-12-31"
    ).generate().events
    metrics = b2b_fidelity_metrics(synthetic, "2026-12-31")
    assert metrics["repeat_interval_q10_days"] <= metrics["repeat_interval_q90_days"]
    assert metrics["repeat_interval_mean_days"] > 0


def test_maturity_normalization_is_neutral_within_user():
    orders = pd.DataFrame({
        "user_id": ["u1", "u1", "u1"],
        "timestamp": pd.to_datetime(
            ["2026-01-01", "2026-02-01", "2026-03-01"], utc=True
        ),
        "basket_size": [2, 2, 2],
        "repeat_probability": [0.1, 0.2, 0.4],
        "maturity_multiplier": [0.5, 1.0, 2.0],
    })
    normalized, expected = _normalize_maturity_by_user(
        orders, catalog_size=100, apply_maturity=True
    )
    # The first order is ineligible. Weighted over the two eligible orders,
    # the original per-user probability (0.2) is restored.
    assert normalized.repeat_probability.tolist() == pytest.approx([
        0.1 / 1.5, 0.2 / 1.5, 0.4 / 1.5
    ])
    assert expected == pytest.approx(0.8)


def test_short_history_pooling_shrinks_only_eligible_profiles():
    profiles = pd.DataFrame({
        "order_count": [1, 5, 6], "stratum": ["2-5", "2-5", "6-20"],
        "smoothed_repeat_rate": [0.0, 1.0, 0.8],
        # Keep these integer typed to reproduce the real fitted profile schema.
        "recency_days": [10, 110, 50],
        "history_span_days": [0, 100, 200],
    })
    pooled = _pool_short_history_profiles(profiles, strength=5.0, max_orders=5)
    assert pooled.loc[0, "recency_days"] > 10.0
    assert pooled.loc[1, "recency_days"] < 110.0
    assert pooled.loc[2, "recency_days"] == 50.0
    assert pooled.loc[2, "smoothed_repeat_rate"] == 0.8


def test_marginal_popularity_is_explicitly_structure_only():
    with pytest.raises(ValueError, match="only for structure_aware"):
        B2BGenerator(
            "behavior_aware", seed=1, marginal_popularity_strength=0.5
        )
    with pytest.raises(ValueError, match="cannot be negative"):
        B2BGenerator(
            "structure_aware", seed=1, marginal_popularity_strength=-0.1
        )


def test_g3p_preserves_schema_and_reports_calibration_metadata():
    result = B2BGenerator(
        "structure_aware", seed=29, marginal_popularity_strength=0.5
    ).fit(b2b_fixture(), "2026-12-31").generate()
    assert result.events.order_id.nunique() == b2b_fixture().order_id.nunique()
    assert result.events.item_id.nunique() == b2b_fixture().item_id.nunique()
    calibration = result.metadata["marginal_popularity_calibration"]
    assert calibration["enabled"] is True
    assert calibration["strength"] == 0.5


import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.phase_c_freeze import (
    paired_privacy_checks,
    paired_utility_checks,
)


def test_fidelity_gate_uses_paired_increase_in_error():
    rows = []
    for seed, baseline_error, candidate_error in [(1, 0.02, 0.025), (2, 0.03, 0.035)]:
        rows.extend([
            {"seed": seed, "variant": "G3-U2", "category": "fidelity",
             "metric": "m", "value": 1.0, "absolute_error": baseline_error},
            {"seed": seed, "variant": "G3-U2S", "category": "fidelity",
             "metric": "m", "value": 1.0, "absolute_error": candidate_error},
        ])
    result = paired_utility_checks(pd.DataFrame(rows), "fidelity", {"m": 0.01})
    assert result.loc[0, "decision_quantity"] == pytest.approx(0.005)
    assert result.loc[0, "status"] == "PASS"


def test_structure_gate_rejects_excessive_drop():
    rows = []
    for seed in [1, 2]:
        rows.extend([
            {"seed": seed, "variant": "G3-U2", "category": "structure",
             "metric": "m", "value": 0.50, "absolute_error": 0.0},
            {"seed": seed, "variant": "G3-U2S", "category": "structure",
             "metric": "m", "value": 0.45, "absolute_error": 0.0},
        ])
    result = paired_utility_checks(pd.DataFrame(rows), "structure", {"m": 0.02})
    assert result.loc[0, "decision_quantity"] == pytest.approx(0.05)
    assert result.loc[0, "status"] == "FAIL"


def test_privacy_gate_pairs_u2s_directly_with_u2():
    rows = []
    partition = 0
    for repeat in [1, 2, 3]:
        for fold in [1, 2]:
            partition += 1
            rows.extend([
                {"repeat": repeat, "fold": fold, "partition": partition,
                 "activity_stratum": "orders_1_5", "variant": "G3-U2",
                 "auc": 0.60},
                {"repeat": repeat, "fold": fold, "partition": partition,
                 "activity_stratum": "orders_1_5", "variant": "G3-U2S",
                 "auc": 0.55},
            ])
    result = paired_privacy_checks(
        pd.DataFrame(rows), "orders_1_5", ["auc"], ["auc"]
    )
    assert result.loc[0, "candidate_minus_baseline"] == pytest.approx(-0.05)
    assert result.loc[0, "status"] == "PASS"

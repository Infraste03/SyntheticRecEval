import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_b2b_final_test", ROOT / "scripts/run_b2b_final_test.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_holm_adjustment_is_monotone_and_bounded():
    raw = np.array([0.01, 0.04, 0.03, 0.20, 0.001])
    adjusted = MODULE.holm_adjust(raw)
    assert np.all((0 <= adjusted) & (adjusted <= 1))
    order = np.argsort(raw)
    assert np.all(np.diff(adjusted[order]) >= 0)
    assert np.all(adjusted >= raw)


def test_condition_identifier_is_order_independent_and_sensitive():
    left = MODULE.condition_id({"model": "x", "seed": 1})
    reordered = MODULE.condition_id({"seed": 1, "model": "x"})
    changed = MODULE.condition_id({"model": "x", "seed": 2})
    assert left == reordered
    assert left != changed


def test_runner_requires_lock_and_declares_resume_and_no_selection_code():
    source = (ROOT / "scripts/run_b2b_final_test.py").read_text(encoding="utf-8")
    assert "final_test_execution_authorized" in source
    assert "protocol changed after lock" in source
    assert 'parser.add_argument("--resume"' in source
    assert "hyperparameter_selection" not in source


def test_tifu_final_histories_are_filtered_to_frozen_training_catalog():
    source = (ROOT / "scripts/run_b2b_final_test.py").read_text(encoding="utf-8")
    assert "catalog_histories" in source
    assert "history.item_id.astype(str).isin(catalog)" in source
    assert "queries, catalog_histories, catalog" in source

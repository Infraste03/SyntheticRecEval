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


def test_rank_correlations_do_not_require_scipy_and_handle_reverse_order():
    spearman, kendall = MODULE.rank_correlations([1, 2, 3, 4], [1, 2, 3, 4])
    assert spearman == 1.0
    assert kendall == 1.0
    spearman, kendall = MODULE.rank_correlations([1, 2, 3, 4], [4, 3, 2, 1])
    assert spearman == -1.0
    assert kendall == -1.0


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


def test_reporting_only_resume_ignores_only_runner_hash():
    import shutil
    tmp_path = ROOT / "results" / ".test_reporting_only_resume"
    if tmp_path.exists():
        shutil.rmtree(tmp_path)
    tmp_path.mkdir(parents=True)
    old = {
        "protocol_sha256": "protocol", "runner_sha256": "old",
        "model": "x", "variant": "real_training", "generator_seed": None,
    }
    key = MODULE.condition_id(old)
    (tmp_path / f"{key}.json").write_text(
        __import__("json").dumps({"condition": old}), encoding="utf-8"
    )
    import pandas as pd
    pd.DataFrame({"query_id": ["q"]}).to_parquet(tmp_path / f"{key}.parquet")
    new = {**old, "runner_sha256": "new"}
    try:
        path, reused = MODULE.save_or_reuse(
            tmp_path, new, lambda: (_ for _ in ()).throw(AssertionError("rebuilt")), True
        )
        assert reused
        assert path.name == f"{key}.parquet"
    finally:
        shutil.rmtree(tmp_path)

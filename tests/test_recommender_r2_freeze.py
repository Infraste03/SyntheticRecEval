import json
from pathlib import Path


def test_r2_freeze_script_contains_hard_leakage_and_hash_guards():
    source = Path("scripts/freeze_b2b_recommender_r2.py").read_text(encoding="utf-8")
    required = [
        "test_remained_sealed",
        "all_r2_output_hashes_unchanged",
        "selected_parameters_match_manifest",
        "paired_bootstrap_complete",
        "hyperparameter_bootstrap_complete",
        "next_phase_authorized",
    ]
    assert all(guard in source for guard in required)


def test_current_r2_manifest_declares_no_test_use_when_available():
    path = Path("results/recommenders/b2b/v1/r2/r2_manifest.json")
    if not path.exists():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["status"] == "PASS"
    assert manifest["test_queries_loaded"] is False
    assert manifest["test_metrics_computed"] is False

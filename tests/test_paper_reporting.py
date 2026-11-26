from pathlib import Path
import shutil

import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.paper_reporting import (
    METRICS, PRIMARY_MODELS, SOURCES, primary_contrasts, primary_metrics,
    verify_checksum_register,
)


def test_primary_metrics_rejects_missing_factorial_cell():
    rows = []
    for model in PRIMARY_MODELS:
        for source in SOURCES:
            for metric in METRICS:
                rows.append({"model": model, "source": source, "task": "repeat_allowed", "cohort": "all", "metric": metric, "users": 3, "mean": .1, "condition_std": .01, "conditions": 1})
    frame = pd.DataFrame(rows)
    assert len(primary_metrics(frame)) == 40
    with pytest.raises(RuntimeError, match="Expected 40"):
        primary_metrics(frame.iloc[:-1])


def test_primary_contrasts_marks_holm_significance():
    pairs = [("G1", "Real"), ("G2", "Real"), ("G3-U2S", "Real"), ("G2", "G1"), ("G3-U2S", "G2")]
    rows = []
    for model in PRIMARY_MODELS:
        for metric in METRICS:
            for left, right in pairs:
                rows.append({"model": model, "task": "repeat_allowed", "cohort": "all", "metric": metric, "left_source": left, "right_source": right, "users": 3, "delta_left_minus_right": -.1, "ci95_lower": -.2, "ci95_upper": 0, "two_sided_p": .01, "holm_adjusted_p": .04})
    result = primary_contrasts(pd.DataFrame(rows))
    assert len(result) == 50
    assert result.holm_significant_0_05.all()


def test_checksum_verification_detects_changed_file():
    test_dir = Path(__file__).resolve().parents[1] / "results" / ".test_paper_reporting"
    if test_dir.exists():
        shutil.rmtree(test_dir)
    test_dir.mkdir(parents=True)
    try:
        item = test_dir / "item.txt"
        item.write_text("original", encoding="utf-8")
        import hashlib
        digest = hashlib.sha256(item.read_bytes()).hexdigest()
        register = test_dir / "checks.csv"
        register.write_text(f"relative_path,sha256,bytes\nitem.txt,{digest},{item.stat().st_size}\n", encoding="utf-8")
        assert verify_checksum_register(test_dir, register)["registered_files"] == 1
        item.write_text("changed", encoding="utf-8")
        with pytest.raises(RuntimeError, match="HASH_MISMATCH"):
            verify_checksum_register(test_dir, register)
    finally:
        shutil.rmtree(test_dir)

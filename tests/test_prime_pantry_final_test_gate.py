from pathlib import Path
import json

import pytest
import yaml

from scripts.run_prime_pantry_final_test import verify_execution_authorization


def test_final_runner_refuses_to_open_without_pretest_lock(tmp_path: Path):
    config = {
        "experiment": {"pretest_lock": str(tmp_path / "missing-lock.json")}
    }
    config_path = tmp_path / "protocol.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(RuntimeError, match="pretest lock is missing"):
        verify_execution_authorization(config, config_path)


def test_final_runner_refuses_a_changed_frozen_source(tmp_path: Path):
    config_path = tmp_path / "protocol.yaml"
    source = tmp_path / "source.py"
    lock_path = tmp_path / "lock.json"
    source.write_text("original\n", encoding="utf-8")
    config = {"experiment": {"pretest_lock": str(lock_path)}}
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    from synthetic_rec_eval.generators.common import file_sha256
    lock_path.write_text(json.dumps({
        "status": "PASS",
        "phase": "B2C_FINAL_TEST_PROTOCOL_LOCK",
        "final_test_execution_authorized": True,
        "protocol_sha256": file_sha256(config_path),
        "locked_sources": {str(source): file_sha256(source)},
    }), encoding="utf-8")
    source.write_text("changed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed after lock"):
        verify_execution_authorization(config, config_path)

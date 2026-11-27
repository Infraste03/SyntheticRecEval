from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.evaluation.mechanism_specificity import (
    prepare_release_user_effects,
    specificity_inference,
    specificity_user_table,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(config_path: Path, input_dir: Path, output_dir: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest_path = input_dir / "manifest.json"
    per_user_path = input_dir / "validation_metrics_per_user.parquet"
    if not manifest_path.is_file() or not per_user_path.is_file():
        raise FileNotFoundError("Multi-seed mechanism-stress artifacts are incomplete")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gates = {
        "status_pass": manifest.get("status") == "PASS",
        "validation_only": manifest.get("analysis_status")
        == "exploratory_post_hoc_validation_only",
        "test_not_used": manifest.get("test_data_used") is False,
        "final_outputs_not_used": manifest.get("final_test_outputs_used") is False,
        "ten_generator_seeds": len(manifest.get("seeds", [])) == 10,
        "config_matches_run": sha256(config_path) == manifest.get("config_sha256"),
        "config_forbids_test": config["experiment"]["test_data_permitted"] is False,
        "config_forbids_final_outputs":
            config["experiment"]["final_test_outputs_permitted"] is False,
    }
    failed = [name for name, passed in gates.items() if not passed]
    if failed:
        raise RuntimeError(f"Specificity analysis safety gates failed: {failed}")

    per_user = pd.read_parquet(per_user_path)
    prepared = prepare_release_user_effects(per_user)
    contrasts = specificity_user_table(prepared)
    expected = 2 * 4 * 10 * int(manifest["validation_queries"])
    if len(contrasts) != expected:
        raise RuntimeError(f"Expected {expected} paired user contrasts, found {len(contrasts)}")
    inference = specificity_inference(
        contrasts,
        resamples=int(config["evaluation"]["bootstrap_resamples"]),
        random_seed=int(config["evaluation"]["bootstrap_seed"]) + 101,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    contrasts.to_parquet(output_dir / "specificity_per_user.parquet", index=False)
    seed_effects = contrasts.groupby(
        ["metric", "comparator_model", "generator_seed"], as_index=False
    ).specificity_contrast.mean()
    seed_effects.to_csv(output_dir / "specificity_by_seed.csv", index=False)
    inference.to_csv(output_dir / "specificity_inference.csv", index=False)
    checks = pd.DataFrame([
        {"check": name, "status": "PASS" if passed else "FAIL"}
        for name, passed in gates.items()
    ])
    checks.to_csv(output_dir / "specificity_checks.csv", index=False)
    result_manifest = {
        "status": "PASS",
        "phase": "B2B_MECHANISM_SPECIFICITY",
        "analysis_status": "exploratory_post_hoc_validation_only",
        "contrast": "(rewired-control)_basket_item_knn_minus_(rewired-control)_comparator",
        "negative_value_interpretation":
            "basket rewiring harms Basket Item-kNN more than the comparator",
        "generator_seeds": manifest["seeds"],
        "validation_users": int(manifest["validation_queries"]),
        "comparisons": len(inference),
        "bootstrap_resamples": int(config["evaluation"]["bootstrap_resamples"]),
        "multiplicity": "Benjamini-Hochberg within metric across four comparators",
        "test_data_used": False,
        "final_test_outputs_used": False,
        "models_refitted": False,
        "generator_retuning_authorized": False,
        "input_manifest_sha256": sha256(manifest_path),
        "input_per_user_sha256": sha256(per_user_path),
        "config_sha256": sha256(config_path),
        "significant_fdr_comparisons": int(inference.fdr_significant.sum()),
    }
    (output_dir / "specificity_manifest.json").write_text(
        json.dumps(result_manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result_manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/experiments/b2b_mechanism_stress.yaml"
    )
    parser.add_argument(
        "--input-dir", default="results/mechanism_stress/b2b/v1/multi_seed"
    )
    parser.add_argument(
        "--output-dir", default="results/mechanism_stress/b2b/v1/specificity"
    )
    args = parser.parse_args()
    run(Path(args.config), Path(args.input_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()


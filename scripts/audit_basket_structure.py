from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_b2b
from synthetic_rec_eval.evaluation import basket_neighbor_hit_rate, neighbor_model_diagnostics
from synthetic_rec_eval.generators.structure import fit_basket_neighbors

CONTEXT_COLUMNS = ["PROJECT_ID", "MACHINE_ID", "PRODUCT_MODEL_ID"]
STRATEGIES = ["aggregate", "behavior_aware", "structure_aware"]


def _load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _fold(value: str, folds: int) -> int:
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % folds


def _cross_fitted_real(events: pd.DataFrame, folds: int) -> pd.DataFrame:
    assignments = pd.DataFrame({"order_id": events.order_id.drop_duplicates()})
    assignments["fold"] = assignments.order_id.astype(str).map(lambda value: _fold(value, folds))
    frame = events.merge(assignments, on="order_id", how="left", validate="many_to_one")
    rows = []
    for fold in range(folds):
        fitted, held_out = frame[frame.fold != fold], frame[frame.fold == fold]
        rows.append({
            "protocol": "order_cross_fit", "fold": fold,
            "fit_orders": int(fitted.order_id.nunique()),
            "evaluation_orders": int(held_out.order_id.nunique()),
            "neighbor_hit_rate": basket_neighbor_hit_rate(
                held_out, fit_basket_neighbors(fitted)
            ),
        })
        print(f"  completed cross-fit fold {fold + 1}/{folds}", flush=True)

    orders = events[["order_id", "timestamp"]].drop_duplicates().sort_values(
        ["timestamp", "order_id"]
    )
    boundary = max(int(np.floor(0.8 * len(orders))), 1)
    early_ids = set(orders.iloc[:boundary].order_id)
    late_ids = set(orders.iloc[boundary:].order_id)
    early = events[events.order_id.isin(early_ids)]
    late = events[events.order_id.isin(late_ids)]
    rows.append({
        "protocol": "temporal_80_20", "fold": pd.NA,
        "fit_orders": len(early_ids), "evaluation_orders": len(late_ids),
        "neighbor_hit_rate": basket_neighbor_hit_rate(late, fit_basket_neighbors(early)),
    })
    return pd.DataFrame(rows)


def _load_raw_context(config: dict, train_end: pd.Timestamp) -> pd.DataFrame:
    ds = config["dataset"]
    paths = sorted(Path(ds["input_dir"]).glob(ds.get("file_glob", "*.csv")))
    usecols = ["ORDER_ID", "ITEM_ID", "REQUEST_DATE", *CONTEXT_COLUMNS]
    raw = pd.concat([
        pd.read_csv(path, sep=ds.get("separator", ";"), dtype="string", usecols=usecols)
        for path in paths
    ], ignore_index=True)
    raw["REQUEST_DATE"] = pd.to_datetime(raw.REQUEST_DATE, utc=True)
    return raw[raw.REQUEST_DATE <= train_end].copy()


def _context_diagnostics(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = raw.drop_duplicates(["ORDER_ID", "ITEM_ID", *CONTEXT_COLUMNS])
    for column in CONTEXT_COLUMNS:
        observed = base[base[column].notna()]
        per_order = observed.groupby("ORDER_ID")[column].nunique()
        equal_pairs = total_pairs = 0
        for order_id, group in observed.groupby("ORDER_ID", sort=False):
            records = group[["ITEM_ID", column]].drop_duplicates().sort_values("ITEM_ID")
            values = records[column].astype(str).tolist()
            for left in range(len(values)):
                candidates = [index for index in range(len(values)) if index != left]
                if len(candidates) > 10:
                    start = _fold(f"{order_id}|{left}|{column}", len(candidates))
                    candidates = [
                        candidates[(start + offset) % len(candidates)] for offset in range(10)
                    ]
                equal_pairs += sum(values[left] == values[right] for right in candidates)
                total_pairs += len(candidates)
        rows.append({
            "context": column,
            "non_null_row_rate": float(base[column].notna().mean()),
            "unique_values": int(observed[column].nunique()),
            "orders_with_context": int(observed.ORDER_ID.nunique()),
            "orders_single_context_rate": float((per_order <= 1).mean()),
            "mean_unique_contexts_per_order": float(per_order.mean()),
            "within_order_pair_same_context_rate": (
                equal_pairs / total_pairs if total_pairs else float("nan")
            ),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit B2B basket structure out of sample")
    parser.add_argument("--config", default="configs/experiments/b2b_generators.yaml")
    parser.add_argument("--synthetic-seed", type=int, default=1101)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output-dir", default="results/basket_structure_audit")
    args = parser.parse_args()
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")

    experiment = _load_yaml(args.config)
    dataset_config = _load_yaml(experiment["experiment"]["dataset_config"])
    train_end = pd.to_datetime(experiment["protocol"]["train_end"], utc=True)
    print("Loading normalized B2B training data ...", flush=True)
    events, _ = load_b2b(dataset_config)
    training = events[pd.to_datetime(events.timestamp, utc=True) <= train_end].copy()
    training = training.drop_duplicates(["order_id", "item_id"])
    reference = fit_basket_neighbors(training)
    support = training.item_id.astype(str).value_counts()

    print(f"Running {args.folds}-fold real-order cross-fit ...", flush=True)
    cross_fit = _cross_fitted_real(training, args.folds)

    seed_dir = Path(experiment["experiment"]["output_dir"]) / f"seed_{args.synthetic_seed:06d}"
    rows = []
    for strategy in STRATEGIES:
        path = seed_dir / f"{strategy}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        print(f"Comparing neighbor model: {strategy} ...", flush=True)
        synthetic = pd.read_parquet(path)
        diagnostics = neighbor_model_diagnostics(
            reference, fit_basket_neighbors(synthetic), support
        )
        rows.extend(
            {"generator": strategy, "metric": metric, "value": value}
            for metric, value in diagnostics.items()
        )
        rows.append({
            "generator": strategy,
            "metric": "neighbor_hit_against_full_real_graph",
            "value": basket_neighbor_hit_rate(synthetic, reference),
        })

    print("Auditing raw context columns ...", flush=True)
    context = _context_diagnostics(_load_raw_context(dataset_config, train_end))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cross_fit.to_csv(output / "real_out_of_sample.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "neighbor_model_diagnostics.csv", index=False)
    context.to_csv(output / "context_diagnostics.csv", index=False)
    (output / "summary.json").write_text(json.dumps({
        "train_end": str(train_end),
        "training_orders": int(training.order_id.nunique()),
        "training_items": int(training.item_id.nunique()),
        "synthetic_seed": args.synthetic_seed,
        "folds": args.folds,
    }, indent=2), encoding="utf-8")
    print(f"Audit completed: {output}", flush=True)


if __name__ == "__main__":
    main()

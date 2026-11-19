from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate G1/G2 fidelity over registered seeds")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", help="Default: <input-dir>/fidelity_across_seeds.csv")
    parser.add_argument(
        "--seeds", nargs="+", type=int,
        help="Optional explicit seed allow-list (prevents pilot runs entering the summary)",
    )
    args = parser.parse_args()
    root = Path(args.input_dir)
    files = sorted(root.glob("seed_*/fidelity_metrics.csv"))
    if args.seeds is not None:
        allowed = set(args.seeds)
        files = [
            path for path in files
            if int(path.parent.name.removeprefix("seed_")) in allowed
        ]
    if not files:
        raise FileNotFoundError(f"No seed_*/fidelity_metrics.csv files under {root}")
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        frame["seed"] = int(path.parent.name.removeprefix("seed_"))
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    per_seed_path = root / "fidelity_all_seeds.csv"
    combined.to_csv(per_seed_path, index=False)
    summary = combined.groupby(["metric", "generator"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        real=("real", "first"),
        synthetic_mean=("synthetic", "mean"),
        synthetic_std=("synthetic", "std"),
        synthetic_q025=("synthetic", lambda values: values.quantile(0.025)),
        synthetic_q975=("synthetic", lambda values: values.quantile(0.975)),
        absolute_error_mean=("absolute_error", "mean"),
        relative_error_mean=("relative_error", "mean"),
    )
    output = Path(args.output) if args.output else root / "fidelity_across_seeds.csv"
    summary.to_csv(output, index=False)
    print(f"Aggregated {len(files)} seeds into {output}")


if __name__ == "__main__":
    main()


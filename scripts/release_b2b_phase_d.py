from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_b2b
from synthetic_rec_eval.evaluation.release import (
    b2b_release_checks, checks_pass, frame_content_sha256,
    normalize_release_frame, release_counts, write_checks,
)
from synthetic_rec_eval.generators import B2BGenerator
from synthetic_rec_eval.generators.common import file_sha256
from synthetic_rec_eval.generators.structure import fit_basket_neighbors


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def git_output(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True,
        text=True, capture_output=True,
    )
    return result.stdout.strip()


def require_clean_git() -> tuple[str, str]:
    status = git_output("status", "--porcelain")
    if status:
        raise RuntimeError(
            "The Phase-D release requires a clean Git worktree. Commit the frozen "
            "code and configuration before building the release."
        )
    return git_output("rev-parse", "HEAD"), git_output("branch", "--show-current")


def source_manifest(dataset_config: dict) -> list[dict]:
    dataset = dataset_config["dataset"]
    paths = sorted(Path(dataset["input_dir"]).glob(dataset.get("file_glob", "*.csv")))
    return [
        {"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha256(path)}
        for path in paths
    ]


def validate_protocol(protocol: dict) -> None:
    train_end = pd.to_datetime(protocol["train_end"], utc=True)
    validation_start = pd.to_datetime(protocol["validation_start"], utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)
    test_start = pd.to_datetime(protocol["test_start"], utc=True)
    test_end = pd.to_datetime(protocol["test_end"], utc=True)
    if not train_end < validation_start <= validation_end < test_start <= test_end:
        raise ValueError("Release windows must be ordered and non-overlapping")


def validate_phase_c(config: dict, decision_path: Path) -> dict:
    if not decision_path.exists():
        raise FileNotFoundError(f"Missing Phase-C freeze decision: {decision_path}")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if decision.get("overall_status") != "PASS":
        raise RuntimeError("Phase C is not frozen with an overall PASS")
    frozen = decision["frozen_parameters"]
    candidate = config["variants"]["structure_aware_u2s"]
    expected = {
        "min_user_support": int(candidate["basket_neighbor_min_user_support"]),
        "pooling_strength": float(candidate["short_history_pooling_strength"]),
        "short_history_max_orders": int(candidate["short_history_max_orders"]),
    }
    observed = {
        "min_user_support": int(frozen["min_user_support"]),
        "pooling_strength": float(frozen["pooling_strength"]),
        "short_history_max_orders": int(frozen["short_history_max_orders"]),
    }
    if observed != expected:
        raise ValueError(f"Phase-D G3-U2S parameters differ from Phase C: {expected} != {observed}")
    return decision


def load_release_context(config_path: Path) -> dict:
    config = load_yaml(config_path)
    release = config["release"]
    validate_protocol(config["protocol"])
    generator_config_path = ROOT / release["generator_config"]
    generator_config = load_yaml(generator_config_path)
    dataset_config_path = ROOT / release["dataset_config"]
    dataset_config = load_yaml(dataset_config_path)
    phase_c_path = ROOT / release["phase_c_decision"]
    phase_c = validate_phase_c(config, phase_c_path)
    events, load_report = load_b2b(dataset_config)
    events["timestamp"] = pd.to_datetime(events.timestamp, utc=True)
    train_end = pd.to_datetime(config["protocol"]["train_end"], utc=True)
    training_raw = events[events.timestamp <= train_end].copy()
    real_training = normalize_release_frame(
        training_raw.drop_duplicates(["order_id", "item_id"], keep="first")
    )
    if real_training.empty:
        raise ValueError("The real training release is empty")
    expected_counts = release_counts(real_training)
    real_ids = {
        column: set(real_training[column].dropna().astype(str))
        for column in ("user_id", "order_id", "event_id")
    }
    return {
        "config": config, "release": release,
        "generator_config": generator_config,
        "generator_config_path": generator_config_path,
        "dataset_config": dataset_config,
        "dataset_config_path": dataset_config_path,
        "phase_c": phase_c, "phase_c_path": phase_c_path,
        "events": events, "training_raw": training_raw,
        "real_training": real_training, "expected_counts": expected_counts,
        "real_ids": real_ids, "load_report": load_report,
        "train_end": train_end,
    }


def build_generator(context: dict, variant_name: str, seed: int) -> B2BGenerator:
    variant = context["config"]["variants"][variant_name]
    defaults = context["generator_config"]["generator"]
    support = int(variant.get("basket_neighbor_min_user_support", 1))
    neighbor_model = None
    if variant["strategy"] == "structure_aware":
        neighbor_model = fit_basket_neighbors(
            context["training_raw"], min_user_support=support
        )
    return B2BGenerator(
        strategy=variant["strategy"], seed=int(seed),
        repeat_prior_strength=defaults["repeat_prior_strength"],
        cooccurrence_strength=defaults["cooccurrence_strength"],
        basket_coherence_strength=defaults["basket_coherence_strength"],
        repeat_structure_candidate_dates=defaults["repeat_structure_candidate_dates"],
        basket_neighbor_min_user_support=support,
        short_history_pooling_strength=float(
            variant.get("short_history_pooling_strength", 0.0)
        ),
        short_history_max_orders=int(variant.get("short_history_max_orders", 5)),
        precomputed_basket_neighbors=neighbor_model,
    )


def environment_manifest() -> dict:
    packages = {}
    for name in ("numpy", "pandas", "pyarrow", "PyYAML"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }


def artifact_manifest(
    path: Path, events: pd.DataFrame, checks: list[dict],
    variant: str, label: str, seed: int | None,
    metadata_path: Path | None = None,
) -> dict:
    manifest = {
        "variant": variant, "label": label, "seed": seed,
        "path": str(path), "bytes": path.stat().st_size,
        "file_sha256": file_sha256(path),
        "content_sha256": frame_content_sha256(events),
        "counts": release_counts(events),
        "checks_status": "PASS" if checks_pass(checks) else "FAIL",
    }
    if metadata_path is not None:
        manifest["metadata_path"] = str(metadata_path)
        manifest["metadata_sha256"] = file_sha256(metadata_path)
    return manifest


def build_release(config_path: Path, resume: bool) -> None:
    git_commit, git_branch = require_clean_git()
    context = load_release_context(config_path)
    config, release = context["config"], context["release"]
    output = ROOT / release["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    config_hash = file_sha256(config_path)

    real_path = output / "real_training_analytical.parquet"
    real_checks_path = output / "real_training_checks.csv"
    real_checks = b2b_release_checks(
        context["real_training"], context["train_end"],
        expected_counts=context["expected_counts"], synthetic=False,
    )
    if not checks_pass(real_checks):
        raise RuntimeError("Real analytical training view failed release invariants")
    context["real_training"].to_parquet(real_path, index=False)
    write_checks(real_checks_path, real_checks)
    artifacts = [artifact_manifest(
        real_path, context["real_training"], real_checks,
        "real_training", "Real", None,
    )]

    variants = list(config["variants"])
    seeds = list(map(int, release["seeds"]))
    if len(seeds) < 10 or len(seeds) != len(set(seeds)):
        raise ValueError("Phase-D release requires at least 10 unique seeds")
    total = len(seeds) * len(variants)
    completed = 0
    for seed in seeds:
        seed_dir = output / f"seed_{seed:06d}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        for variant_name in variants:
            completed += 1
            variant = config["variants"][variant_name]
            path = seed_dir / f"{variant_name}.parquet"
            checks_path = seed_dir / f"{variant_name}_checks.csv"
            metadata_path = seed_dir / f"{variant_name}_metadata.json"
            if resume and path.exists() and metadata_path.exists():
                generated = normalize_release_frame(pd.read_parquet(path))
                print(f"[{completed}/{total}] Reusing {variant_name}, seed={seed}", flush=True)
            else:
                print(f"[{completed}/{total}] Generating {variant_name}, seed={seed}", flush=True)
                result = (
                    build_generator(context, variant_name, seed)
                    .fit(context["training_raw"], context["train_end"])
                    .generate()
                )
                generated = normalize_release_frame(result.events)
                metadata_path.write_text(
                    json.dumps(result.metadata, indent=2, default=json_default),
                    encoding="utf-8",
                )
            checks = b2b_release_checks(
                generated, context["train_end"],
                expected_counts=context["expected_counts"], synthetic=True,
                real_identifiers=context["real_ids"],
            )
            if not checks_pass(checks):
                write_checks(checks_path, checks)
                raise RuntimeError(f"Release invariants failed for {variant_name}, seed={seed}")
            if not (resume and path.exists()):
                generated.to_parquet(path, index=False)
            write_checks(checks_path, checks)
            artifact = artifact_manifest(
                path, generated, checks, variant_name, variant["label"], seed,
                metadata_path,
            )
            artifact["generator_parameters"] = variant
            artifacts.append(artifact)

    manifest = {
        "release_name": release["name"],
        "status": "PASS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": {"commit": git_commit, "branch": git_branch, "worktree_clean": True},
        "config": {"path": str(config_path), "sha256": config_hash},
        "generator_config": {
            "path": str(context["generator_config_path"]),
            "sha256": file_sha256(context["generator_config_path"]),
        },
        "dataset_config": {
            "path": str(context["dataset_config_path"]),
            "sha256": file_sha256(context["dataset_config_path"]),
        },
        "phase_c_decision": {
            "path": str(context["phase_c_path"]),
            "sha256": file_sha256(context["phase_c_path"]),
            "overall_status": context["phase_c"]["overall_status"],
        },
        "protocol": config["protocol"],
        "test_window_used_for_generation_or_selection": False,
        "real_preprocessing": {
            "source_rows_in_training": int(len(context["training_raw"])),
            "analytical_rows": int(len(context["real_training"])),
            "transformation": "drop duplicate ORDER_ID-ITEM_ID rows, keep first",
            "source_files_unchanged": True,
        },
        "load_report": context["load_report"],
        "source_files": source_manifest(context["dataset_config"]),
        "environment": environment_manifest(),
        "seeds": seeds,
        "artifacts": artifacts,
    }
    manifest_path = output / "release_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pd.DataFrame(artifacts).to_csv(output / "release_index.csv", index=False)
    print(f"Phase-D release completed: {output}", flush=True)


def audit_release(config_path: Path, replay_seed: int | None) -> None:
    git_commit, _git_branch = require_clean_git()
    context = load_release_context(config_path)
    config, release = context["config"], context["release"]
    output = ROOT / release["output_dir"]
    manifest_path = output / "release_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Build the Phase-D release first: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit_rows: list[dict] = []

    def add(scope: str, check: str, passed: bool, detail: str) -> None:
        audit_rows.append({
            "scope": scope, "check": check,
            "status": "PASS" if passed else "FAIL", "detail": detail,
        })

    add("release", "git_commit_unchanged", manifest["git"]["commit"] == git_commit,
        f"release={manifest['git']['commit']}, current={git_commit}")
    add("release", "config_hash_unchanged",
        manifest["config"]["sha256"] == file_sha256(config_path),
        manifest["config"]["sha256"])
    current_sources = source_manifest(context["dataset_config"])
    add("release", "source_hashes_unchanged",
        manifest["source_files"] == current_sources,
        f"registered_files={len(current_sources)}")
    add("release", "test_window_not_used",
        manifest["test_window_used_for_generation_or_selection"] is False,
        "generation and selection use training only")

    artifacts_by_key = {
        (item["variant"], item.get("seed")): item for item in manifest["artifacts"]
    }
    for artifact in manifest["artifacts"]:
        path = Path(artifact["path"])
        scope = f"{artifact['variant']}/seed={artifact.get('seed')}"
        add(scope, "file_exists", path.exists(), str(path))
        if not path.exists():
            continue
        frame = normalize_release_frame(pd.read_parquet(path))
        add(scope, "file_sha256", file_sha256(path) == artifact["file_sha256"], path.name)
        add(scope, "content_sha256",
            frame_content_sha256(frame) == artifact["content_sha256"], path.name)
        metadata_path = artifact.get("metadata_path")
        if metadata_path is not None:
            metadata_file = Path(metadata_path)
            add(scope, "metadata_exists", metadata_file.exists(), str(metadata_file))
            if metadata_file.exists():
                add(scope, "metadata_sha256",
                    file_sha256(metadata_file) == artifact["metadata_sha256"],
                    metadata_file.name)
        synthetic = artifact["variant"] != "real_training"
        checks = b2b_release_checks(
            frame, context["train_end"], context["expected_counts"], synthetic,
            context["real_ids"],
        )
        add(scope, "all_invariants", checks_pass(checks),
            f"checks={len(checks)}")

    if replay_seed is not None:
        if replay_seed not in list(map(int, release["seeds"])):
            raise ValueError(f"Replay seed {replay_seed} is not part of the release")
        for variant_name in config["variants"]:
            regenerated = normalize_release_frame(
                build_generator(context, variant_name, replay_seed)
                .fit(context["training_raw"], context["train_end"])
                .generate().events
            )
            expected = artifacts_by_key[(variant_name, replay_seed)]["content_sha256"]
            observed = frame_content_sha256(regenerated)
            add(f"{variant_name}/seed={replay_seed}", "exact_replay",
                observed == expected, f"expected={expected}, observed={observed}")

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(output / "release_audit.csv", index=False)
    failures = audit[audit.status == "FAIL"]
    summary = {
        "status": "PASS" if failures.empty else "FAIL",
        "checks": int(len(audit)), "failures": int(len(failures)),
        "replay_seed": replay_seed,
        "audited_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "release_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    if not failures.empty:
        print(failures.to_string(index=False), flush=True)
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build or audit the frozen B2B Phase-D recommender input release"
    )
    parser.add_argument("mode", choices=["build", "audit"])
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/experiments/b2b_phase_d_release.yaml"),
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="In build mode, reuse existing Parquet artifacts after rechecking them",
    )
    parser.add_argument(
        "--replay-seed", type=int,
        help="In audit mode, regenerate this seed in memory and require exact content hashes",
    )
    args = parser.parse_args()
    if args.mode == "build":
        if args.replay_seed is not None:
            parser.error("--replay-seed is valid only in audit mode")
        build_release(args.config, args.resume)
    else:
        if args.resume:
            parser.error("--resume is valid only in build mode")
        replay_seed = args.replay_seed
        if replay_seed is None:
            replay_seed = int(load_yaml(args.config)["release"]["replay_seed"])
        audit_release(args.config, replay_seed)


if __name__ == "__main__":
    main()


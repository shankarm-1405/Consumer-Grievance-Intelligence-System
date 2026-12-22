"""End-to-end local reproducibility orchestrator (Phase 6).

Reuses the existing Phase 2, 4, 5, and 6 modules without duplicating model
logic. Never downloads or transmits data, and prints concise status messages
only (zero raw rows, zero derived metrics).

Usage:
    python reproduce.py --mode synthetic
    python reproduce.py --mode synthetic --regenerate-synthetic
    python reproduce.py --mode real --config config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import evaluate
from scripts import build_features, train_models
from src.evaluation.metrics import DEFAULT_BOOTSTRAP_REPS
from src.preprocessing.schema_adapter import (
    SchemaAdapterError,
    build_real_schema_adapter,
)
from src.synthetic_generator import RANDOM_SEED, run_synthetic_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the local P4 pipeline (seed=42) end to end."
    )
    parser.add_argument(
        "--mode",
        choices=("synthetic", "real"),
        default="synthetic",
        help="Execution mode (default: synthetic).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPS,
        help=f"Bootstrap replicates for evaluation CIs (default: {DEFAULT_BOOTSTRAP_REPS}).",
    )
    parser.add_argument(
        "--regenerate-synthetic",
        action="store_true",
        help="Regenerate data/synthetic/*.parquet before running downstream phases.",
    )
    return parser.parse_args(argv)


def run_synthetic_reproduction(
    project_root: Path,
    config_path: Path,
    n_bootstrap: int,
    regenerate_synthetic: bool,
) -> int:
    syn_data_dir = project_root / "data" / "synthetic"
    required_sources = [
        syn_data_dir / "dt_registry.parquet",
        syn_data_dir / "dt_observations.parquet",
        syn_data_dir / "dt_events.parquet",
        syn_data_dir / "dt_labels.parquet",
    ]
    if regenerate_synthetic or not all(p.exists() for p in required_sources):
        run_synthetic_pipeline(project_root=project_root, seed=RANDOM_SEED)

    rc = build_features.run_synthetic(project_root)
    if rc != 0:
        return rc

    rc = train_models.run_synthetic(project_root, config_path)
    if rc != 0:
        return rc

    evaluate.run_synthetic_evaluation(
        project_root=project_root,
        config_path=config_path,
        n_bootstrap=n_bootstrap,
    )

    print("Reproducibility run completed (mode=synthetic, seed=42).")
    print("Generated outputs under outputs/synthetic/ and models/synthetic/.")
    print("No real data accessed; no raw records or numeric metrics printed.")
    return 0


def run_real_reproduction(config_path: Path) -> int:
    try:
        build_real_schema_adapter(config_path)
    except (SchemaAdapterError, ValueError) as exc:
        print(f"Real-data reproduction refused: {exc}", file=sys.stderr)
        return 1
    print(
        "Real-data reproduction refused: official Data Guide mappings and local "
        "dataset validation must be completed before running real-data evaluation.",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    if args.mode == "real":
        return run_real_reproduction(cfg_path)
    return run_synthetic_reproduction(
        project_root=PROJECT_ROOT,
        config_path=cfg_path,
        n_bootstrap=args.n_bootstrap,
        regenerate_synthetic=args.regenerate_synthetic,
    )


if __name__ == "__main__":
    raise SystemExit(main())

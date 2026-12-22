"""CLI orchestrator for Phase 5 baseline and ML model training (synthetic only).

Usage:
    python scripts/train_models.py --mode synthetic
    python scripts/train_models.py --mode real --config config.yaml

Rules:
- Defaults to ``synthetic`` mode.
- Refuses ``real`` mode when ``config.yaml`` ``schema_mapping`` is empty.
- Uses ``train_seen`` for fitting and ``val_seen`` for selection and threshold
  tuning ONLY. ``test_seen`` and ``holdout_test`` are NEVER accessed here.
- Saves model binaries under ``models/synthetic/`` and validation artifacts
  under ``outputs/synthetic/``.
- NEVER overwrites ``outputs/synthetic/dt_predictions.parquet`` (Phase 2).
- Prints concise status messages only (no raw rows, no test metrics).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.alert_threshold import tune_weekly_alert_threshold
from src.models.baseline import load_baseline_config, score_baseline
from src.models.boosted_model import save_boosted_model, train_boosted_model
from src.models.dataset_builder import build_train_val_datasets
from src.models.logistic_model import save_logistic_model, train_logistic_model
from src.models.model_selection import select_best_ml_model
from src.preprocessing.schema_adapter import (
    SchemaAdapterError,
    build_real_schema_adapter,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Phase 5 baseline and ML candidates on synthetic data only."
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
    return parser.parse_args(argv)


def _load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError("config.yaml root must be a mapping.")
    return data


def _resolve_weekly_capacity(config: dict[str, Any]) -> int:
    ops = config.get("operations") or {}
    crew = ops.get("crew_capacity") or {}
    total = crew.get("total_weekly_capacity")
    if total is None:
        crews = crew.get("crews_available")
        per_crew = crew.get("inspections_per_crew_per_week")
        if crews is not None and per_crew is not None:
            total = int(crews) * int(per_crew)
    if total is None or int(total) <= 0:
        raise ValueError(
            "Invalid or unset operations.crew_capacity.total_weekly_capacity in config.yaml."
        )
    return int(total)


def run_synthetic(project_root: Path, config_path: Path) -> int:
    config = _load_config(config_path)
    seed = int((config.get("reproducibility") or {}).get("random_seed", 42))
    weekly_capacity = _resolve_weekly_capacity(config)
    baseline_cfg = load_baseline_config(config)

    syn_out_dir = project_root / "outputs" / "synthetic"
    syn_models_dir = project_root / "models" / "synthetic"
    syn_out_dir.mkdir(parents=True, exist_ok=True)
    syn_models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build leakage-safe train_seen and val_seen ONLY
    # (test_seen and holdout_test are never loaded into modeling frames!)
    datasets = build_train_val_datasets(
        features_path=syn_out_dir / "dt_features.parquet",
        labels_path=syn_out_dir / "dt_feature_labels.parquet",
        splits_path=syn_out_dir / "dt_splits.parquet",
        expected_preprocessed_path=syn_out_dir / "dt_features_preprocessed.parquet",
    )

    # 2. Reference baseline on validation only
    baseline_val = score_baseline(datasets.val_raw_features, baseline_cfg)

    # 3. Train ML candidates strictly on train_seen; predict probabilities on val_seen only
    logistic_model = train_logistic_model(
        datasets.x_train, datasets.y_train, datasets.x_val, random_state=seed
    )
    boosted_model = train_boosted_model(
        datasets.x_train, datasets.y_train, datasets.x_val, random_state=seed
    )

    # 4. Validation-only model selection (baseline is reference only)
    selection = select_best_ml_model(
        val_keys=datasets.val_keys,
        y_val=datasets.y_val,
        baseline_scores=baseline_val.scores.to_numpy(dtype=float),
        baseline_eligible=baseline_val.is_eligible.to_numpy(dtype=bool),
        logistic_val_probs=logistic_model.val_probabilities,
        boosted_val_probs=boosted_model.val_probabilities,
        weekly_capacity=weekly_capacity,
    )

    selected_name = selection.selected_model_name
    selected_val_probs = (
        logistic_model.val_probabilities
        if selected_name == "logistic_regression"
        else boosted_model.val_probabilities
    )
    selected_artifact = (
        {
            "estimator": logistic_model.pipeline,
            "feature_columns": list(logistic_model.feature_columns),
            "metadata": logistic_model.metadata,
        }
        if selected_name == "logistic_regression"
        else {
            "estimator": boosted_model.estimator,
            "feature_columns": list(boosted_model.feature_columns),
            "metadata": boosted_model.metadata,
        }
    )

    # 5. Validation-only advisory alert threshold tuning under weekly crew capacity
    threshold_res = tune_weekly_alert_threshold(
        val_keys=datasets.val_keys,
        val_scores=selected_val_probs,
        is_eligible=baseline_val.is_eligible.to_numpy(dtype=bool),
        y_val=datasets.y_val,
        weekly_capacity=weekly_capacity,
        selected_model_name=selected_name,
    )

    # 6. Persist model artifacts under models/synthetic/
    logistic_path = save_logistic_model(
        logistic_model, syn_models_dir / "logistic_model.joblib"
    )
    boosted_path = save_boosted_model(
        boosted_model, syn_models_dir / "boosted_model.joblib"
    )
    selected_path = syn_models_dir / "selected_model.joblib"
    joblib.dump(selected_artifact, selected_path)

    preprocessor_path = syn_models_dir / "preprocessor.joblib"
    joblib.dump(
        {
            "preprocessor": datasets.preprocessor,
            "feature_columns_in": list(datasets.train_raw_features.columns),
            "feature_columns_out": list(datasets.feature_columns),
            "dropped_columns": datasets.dropped_columns,
        },
        preprocessor_path,
    )

    # 7. Save validation predictions (never touch dt_predictions.parquet!)
    val_pred_df = pd.DataFrame(
        {
            "dt_ref": datasets.val_keys["dt_ref"].astype(str).to_numpy(),
            "prediction_date": datasets.val_keys["prediction_date"].astype(str).to_numpy(),
            "y_val": datasets.y_val.to_numpy(dtype=int),
            "data_flag": baseline_val.data_flags.astype(str).to_numpy(),
            "is_eligible": baseline_val.is_eligible.to_numpy(dtype=bool),
            "baseline_score": baseline_val.scores.to_numpy(dtype=float),
            "logistic_score": logistic_model.val_probabilities,
            "boosted_score": boosted_model.val_probabilities,
            "selected_score": selected_val_probs,
            "weekly_rank": threshold_res.weekly_ranks.to_numpy(dtype=float),
            "advisory_alert": threshold_res.alert_flags.to_numpy(dtype=int),
        }
    )
    val_pred_path = syn_out_dir / "validation_predictions.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)

    # 8. Save selection and threshold JSON artifacts (no raw rows, no test metrics)
    dependency_versions: dict[str, str] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "boosted_library": boosted_model.metadata["library"],
        "boosted_library_version": boosted_model.metadata["library_version"],
    }

    selection_payload: dict[str, Any] = {
        "selected_model_name": selected_name,
        "candidate_model_names": ["logistic_regression", "gradient_boosted_trees"],
        "reference_model_name": "baseline",
        "baseline_available_rules": list(baseline_val.available_rules),
        "baseline_unavailable_rules": baseline_val.unavailable_rules,
        "validation_selection_method": selection.selection_rationale,
        "validation_metrics_by_model": selection.candidate_metrics,
        "boosted_backend_details": {
            "estimator_class": boosted_model.metadata["estimator_class"],
            "fallback_used": boosted_model.metadata["fallback_used"],
            "fallback_reason": boosted_model.metadata["fallback_reason"],
            "class_weight_method": boosted_model.metadata["class_weight_method"],
        },
        "weekly_crew_capacity": weekly_capacity,
        "selected_threshold": threshold_res.threshold,
        "seed": seed,
        "synthetic_only": True,
        "test_and_holdout_used": False,
        "advisory_only": True,
        "dependency_versions": dependency_versions,
        "dropped_columns_reasons": datasets.dropped_columns,
        "limitations": list(selection.limitations),
    }
    selection_json_path = syn_out_dir / "model_selection.json"
    selection_json_path.write_text(
        json.dumps(selection_payload, indent=2), encoding="utf-8"
    )

    threshold_json_path = syn_out_dir / "alert_threshold.json"
    threshold_json_path.write_text(
        json.dumps(threshold_res.policy_summary, indent=2), encoding="utf-8"
    )

    # Concise status output only (no raw rows, no numeric metric dump)
    print("Phase 5 synthetic model training completed (validation-only selection).")
    print(f"Models saved:          {logistic_path.relative_to(project_root)}, {boosted_path.relative_to(project_root)}, {selected_path.relative_to(project_root)}, {preprocessor_path.relative_to(project_root)}")
    print(f"Outputs saved:         {val_pred_path.relative_to(project_root)}, {selection_json_path.relative_to(project_root)}, {threshold_json_path.relative_to(project_root)}")
    print(f"Selected ML model:     {selected_name}")
    print(f"Boosted backend:       {boosted_model.metadata['estimator_class']} (fallback={boosted_model.metadata['fallback_used']})")
    print(f"Baseline rules active: {list(baseline_val.available_rules)} (unavailable: {list(baseline_val.unavailable_rules.keys())})")
    print(f"Weekly crew capacity:  {weekly_capacity}")
    print("Test & holdout splits: UNTOUCHED (Phase 5 rule enforced)")
    print("Synthetic only:        YES (not real-world predictive performance)")
    return 0


def run_real(config_path: Path) -> int:
    try:
        build_real_schema_adapter(config_path)
    except (SchemaAdapterError, ValueError) as exc:
        print(f"Real-data training refused: {exc}", file=sys.stderr)
        return 1
    print(
        "Real-data training refused: official Data Guide mappings and local "
        "validation must be completed before enabling real-data model training.",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    if args.mode == "real":
        return run_real(cfg_path)
    return run_synthetic(PROJECT_ROOT, cfg_path)


if __name__ == "__main__":
    raise SystemExit(main())

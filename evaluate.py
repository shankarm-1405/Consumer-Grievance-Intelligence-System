"""Phase 6 local evaluation script for P4 — Predictive Maintenance of DTs.

Evaluates three models side by side:
1. Transparent inspection baseline (rule-based reference)
2. Logistic Regression
3. Gradient-Boosted Trees (existing Phase 5 scikit-learn / LightGBM backend)

Metrics (computed separately per split: ``val_seen``, ``test_seen``, ``holdout_test``):
- Recall at 30 days
- Precision
- PR-AUC (continuous scores)
- False alarms per 100 DTs
- Median warning lead time (days)
- DT-level 95% bootstrap confidence intervals (seed 42, 1,000 replicates)

STRICT SECURITY & LEAKAGE RULES:
- Never downloads or transmits data.
- Never prints raw data rows, DT identifiers, or real-data metrics.
- Never retunes thresholds on test or whole-DT holdout splits.
- Synthetic results are written strictly to ``outputs/synthetic/results.json``
  and ``outputs/synthetic/charts/``.
- Real evaluation (when official Data Guide mappings are configured locally)
  writes strictly to gitignored ``outputs/real/results.json`` and
  ``outputs/real/charts/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import (
    DEFAULT_BOOTSTRAP_REPS,
    DEFAULT_HORIZON_DAYS,
    DEFAULT_SEED,
    apply_threshold_and_capacity,
    evaluate_predictions_with_bootstrap,
    generate_aggregate_charts,
)
from src.models.alert_threshold import tune_weekly_alert_threshold
from src.models.baseline import load_baseline_config, score_baseline
from src.preprocessing.schema_adapter import (
    SchemaAdapterError,
    build_real_schema_adapter,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local Phase 6 evaluation and generate aggregate-only charts."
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
        help=f"Number of DT-level bootstrap replicates (default: {DEFAULT_BOOTSTRAP_REPS}).",
    )
    return parser.parse_args(argv)


def _load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError("config.yaml root must be a YAML mapping.")
    return data


def _config_fingerprint(config_path: Path) -> str:
    """Return non-sensitive SHA-256 prefix of config.yaml for reproducibility."""
    raw = config_path.read_bytes()
    return hashlib.sha256(raw).hexdigest()[:12]


def _extract_failure_dates_by_dt(events_path: Path) -> dict[str, list[pd.Timestamp]]:
    """Load failure timestamps strictly for post-hoc lead-time evaluation."""
    if not events_path.exists():
        return {}
    ev_df = pd.read_parquet(events_path)
    if "event_type" not in ev_df.columns or "event_date" not in ev_df.columns:
        return {}
    fails = ev_df[ev_df["event_type"] == "FAILURE"].copy()
    if fails.empty:
        return {}
    fails["_ev_dt"] = pd.to_datetime(fails["event_date"]).dt.normalize()
    result: dict[str, list[pd.Timestamp]] = {}
    for dt_ref, grp in fails.groupby("dt_ref"):
        result[str(dt_ref)] = sorted(grp["_ev_dt"].tolist())
    return result


def _compare_recall_vs_baseline(
    split_models: dict[str, Any],
    selected_model_name: str,
    target_gain: float = 0.20,
) -> dict[str, Any]:
    base_recall = ((split_models.get("baseline") or {}).get("metrics") or {}).get("recall_30d")
    sel_recall = ((split_models.get(selected_model_name) or {}).get("metrics") or {}).get("recall_30d")

    if base_recall is None or sel_recall is None:
        return {
            "selected_model_name": selected_model_name,
            "baseline_recall_30d": base_recall,
            "selected_recall_30d": sel_recall,
            "recall_gain_pp": None,
            "target_20pp_improvement_achieved": None,
            "note": "Recall undefined for baseline or selected model on this split.",
        }

    gain = round(float(sel_recall) - float(base_recall), 6)
    achieved = bool(gain >= target_gain)
    return {
        "selected_model_name": selected_model_name,
        "baseline_recall_30d": base_recall,
        "selected_recall_30d": sel_recall,
        "recall_gain_pp": round(gain * 100.0, 2),
        "target_20pp_improvement_achieved": achieved,
        "note": (
            "Target >= +20 percentage-point recall gain achieved on this split."
            if achieved
            else "Target >= +20 percentage-point recall gain NOT achieved on this split."
        ),
    }


def _evaluate_split(
    split_name: str,
    split_df: pd.DataFrame,
    raw_feat_cols: list[str],
    preprocessor: Any,
    logistic_estimator: Any,
    boosted_estimator: Any,
    baseline_cfg: Any,
    model_thresholds: dict[str, float],
    weekly_capacity: int,
    failure_dates_by_dt: dict[str, list[pd.Timestamp]],
    n_bootstrap: int,
    seed: int,
    horizon_days: int,
) -> dict[str, Any]:
    keys = split_df[["dt_ref", "prediction_date"]].copy().reset_index(drop=True)
    y_true = split_df["failure_within_30d"].astype(int).reset_index(drop=True)
    raw_x = split_df[raw_feat_cols].copy().reset_index(drop=True)

    # Reuse training-fitted preprocessor without refitting
    x_proc = preprocessor.transform(raw_x)

    base_res = score_baseline(raw_x, baseline_cfg)
    base_scores = base_res.scores.to_numpy(dtype=float)
    base_elig = base_res.is_eligible.to_numpy(dtype=bool)

    lr_scores = np.asarray(logistic_estimator.predict_proba(x_proc)[:, 1], dtype=float)
    gb_scores = np.asarray(boosted_estimator.predict_proba(x_proc)[:, 1], dtype=float)
    # Apply the same data-quality eligibility guardrail when forming alerts
    ml_elig = base_elig

    model_specs = [
        ("baseline", base_scores, base_elig),
        ("logistic_regression", lr_scores, ml_elig),
        ("gradient_boosted_trees", gb_scores, ml_elig),
    ]

    models_out: dict[str, Any] = {}
    for idx, (m_name, scores, elig) in enumerate(model_specs):
        thr = float(model_thresholds[m_name])
        alerts, _ = apply_threshold_and_capacity(
            keys_df=keys,
            scores=scores,
            is_eligible=elig,
            threshold=thr,
            weekly_capacity=weekly_capacity,
        )
        eval_frame = pd.DataFrame(
            {
                "dt_ref": keys["dt_ref"].astype(str).to_numpy(),
                "prediction_date": keys["prediction_date"].astype(str).to_numpy(),
                "y_true": y_true.to_numpy(dtype=int),
                "score": scores,
                "is_eligible": elig,
                "alert_flag": alerts,
            }
        )
        res = evaluate_predictions_with_bootstrap(
            eval_df=eval_frame,
            failure_dates_by_dt=failure_dates_by_dt,
            n_bootstrap=n_bootstrap,
            random_seed=seed,
            horizon_days=horizon_days,
        )
        res["validation_selected_threshold"] = thr
        models_out[m_name] = res

    return {
        "split_name": split_name,
        "n_rows": int(len(split_df)),
        "n_unique_dts": int(keys["dt_ref"].nunique()) if len(keys) > 0 else 0,
        "models": models_out,
    }


def run_synthetic_evaluation(
    project_root: Path = PROJECT_ROOT,
    config_path: Path | None = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPS,
) -> Path:
    """Run complete Phase 6 evaluation on synthetic data and save artifacts."""
    cfg_path = config_path or (project_root / "config.yaml")
    config = _load_config(cfg_path)
    seed = int((config.get("reproducibility") or {}).get("random_seed", DEFAULT_SEED))
    horizon_days = int(
        (config.get("prediction") or {}).get("prediction_horizon_days", DEFAULT_HORIZON_DAYS)
    )
    baseline_cfg = load_baseline_config(config)

    syn_data_dir = project_root / "data" / "synthetic"
    syn_out_dir = project_root / "outputs" / "synthetic"
    syn_models_dir = project_root / "models" / "synthetic"
    syn_charts_dir = syn_out_dir / "charts"

    required_files = [
        syn_out_dir / "dt_features.parquet",
        syn_out_dir / "dt_feature_labels.parquet",
        syn_out_dir / "dt_splits.parquet",
        syn_out_dir / "model_selection.json",
        syn_out_dir / "alert_threshold.json",
        syn_models_dir / "logistic_model.joblib",
        syn_models_dir / "boosted_model.joblib",
        syn_models_dir / "preprocessor.joblib",
    ]
    for req in required_files:
        if not req.exists():
            raise FileNotFoundError(
                f"Required upstream artifact missing: {req}. "
                "Run Phase 4 (scripts/build_features.py) and Phase 5 (scripts/train_models.py) first."
            )

    features_df = pd.read_parquet(syn_out_dir / "dt_features.parquet")
    labels_df = pd.read_parquet(syn_out_dir / "dt_feature_labels.parquet")
    splits_df = pd.read_parquet(syn_out_dir / "dt_splits.parquet")

    selection_info = json.loads((syn_out_dir / "model_selection.json").read_text(encoding="utf-8"))
    threshold_info = json.loads((syn_out_dir / "alert_threshold.json").read_text(encoding="utf-8"))
    selected_model_name = str(selection_info["selected_model_name"])
    weekly_capacity = int(threshold_info["weekly_crew_capacity"])
    persisted_selected_threshold = float(threshold_info["threshold"])

    lr_bundle = joblib.load(syn_models_dir / "logistic_model.joblib")
    gb_bundle = joblib.load(syn_models_dir / "boosted_model.joblib")
    prep_bundle = joblib.load(syn_models_dir / "preprocessor.joblib")

    preprocessor = prep_bundle["preprocessor"]
    raw_feat_cols = list(prep_bundle["feature_columns_in"])
    lr_est = lr_bundle["estimator"]
    gb_est = gb_bundle["estimator"]

    failure_dates_by_dt = _extract_failure_dates_by_dt(syn_data_dir / "dt_events.parquet")

    full = (
        splits_df[["dt_ref", "prediction_date", "split", "is_dt_holdout"]]
        .merge(features_df, on=["dt_ref", "prediction_date"], how="inner")
        .merge(
            labels_df[["dt_ref", "prediction_date", "failure_within_30d"]],
            on=["dt_ref", "prediction_date"],
            how="inner",
        )
        .sort_values(["dt_ref", "prediction_date"], kind="mergesort")
        .reset_index(drop=True)
    )

    val_seen_df = full[(full["split"] == "val") & (~full["is_dt_holdout"].astype(bool))].reset_index(drop=True)
    test_seen_df = full[(full["split"] == "test") & (~full["is_dt_holdout"].astype(bool))].reset_index(drop=True)
    holdout_test_df = full[(full["split"] == "test") & (full["is_dt_holdout"].astype(bool))].reset_index(drop=True)

    # Derive reference thresholds strictly from val_seen ONLY (never test/holdout!)
    val_keys = val_seen_df[["dt_ref", "prediction_date"]].copy()
    val_y = val_seen_df["failure_within_30d"].astype(int)
    val_raw_x = val_seen_df[raw_feat_cols].copy()
    val_proc_x = preprocessor.transform(val_raw_x)
    val_base = score_baseline(val_raw_x, baseline_cfg)
    val_lr = np.asarray(lr_est.predict_proba(val_proc_x)[:, 1], dtype=float)
    val_gb = np.asarray(gb_est.predict_proba(val_proc_x)[:, 1], dtype=float)
    val_elig = val_base.is_eligible.to_numpy(dtype=bool)

    model_thresholds: dict[str, float] = {
        "baseline": tune_weekly_alert_threshold(
            val_keys, val_base.scores.to_numpy(dtype=float), val_elig, val_y, weekly_capacity, "baseline"
        ).threshold,
        "logistic_regression": tune_weekly_alert_threshold(
            val_keys, val_lr, val_elig, val_y, weekly_capacity, "logistic_regression"
        ).threshold,
        "gradient_boosted_trees": tune_weekly_alert_threshold(
            val_keys, val_gb, val_elig, val_y, weekly_capacity, "gradient_boosted_trees"
        ).threshold,
    }
    # Always preserve the exact persisted validation threshold for the selected model
    model_thresholds[selected_model_name] = persisted_selected_threshold

    splits_out: dict[str, Any] = {}
    for split_name, sub_df in (
        ("val_seen", val_seen_df),
        ("test_seen", test_seen_df),
        ("holdout_test", holdout_test_df),
    ):
        splits_out[split_name] = _evaluate_split(
            split_name=split_name,
            split_df=sub_df,
            raw_feat_cols=raw_feat_cols,
            preprocessor=preprocessor,
            logistic_estimator=lr_est,
            boosted_estimator=gb_est,
            baseline_cfg=baseline_cfg,
            model_thresholds=model_thresholds,
            weekly_capacity=weekly_capacity,
            failure_dates_by_dt=failure_dates_by_dt,
            n_bootstrap=n_bootstrap,
            seed=seed,
            horizon_days=horizon_days,
        )

    recall_target_checks = {
        "test_seen": _compare_recall_vs_baseline(splits_out["test_seen"]["models"], selected_model_name),
        "holdout_test": _compare_recall_vs_baseline(splits_out["holdout_test"]["models"], selected_model_name),
    }

    results_payload: dict[str, Any] = {
        "evaluation_mode": "synthetic",
        "is_synthetic": True,
        "warning": (
            "SYNTHETIC TESTING RESULTS ONLY. Never present these figures as "
            "real-world predictive performance or include them in the hackathon "
            "deck or technical note."
        ),
        "selected_model_name": selected_model_name,
        "model_names": ["baseline", "logistic_regression", "gradient_boosted_trees"],
        "split_names": ["val_seen", "test_seen", "holdout_test"],
        "validation_selected_thresholds": model_thresholds,
        "weekly_crew_capacity": weekly_capacity,
        "threshold_tuning_policy": threshold_info.get("tie_breaking_rule"),
        "target_20pp_recall_improvement": recall_target_checks,
        "splits": splits_out,
        "reproducibility": {
            "random_seed": seed,
            "prediction_horizon_days": horizon_days,
            "n_bootstrap_replicates": int(n_bootstrap),
            "config_sha256_prefix": _config_fingerprint(cfg_path),
            "dataset_identifier": "synthetic_seed_42_phase2",
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "sklearn_version": sklearn.__version__,
            "boosted_backend": gb_bundle["metadata"].get("estimator_class"),
            "boosted_fallback_used": gb_bundle["metadata"].get("fallback_used"),
        },
        "limitations": [
            "Results reflect artificial synthetic data only and do not measure real DT risk.",
            "Small synthetic test_seen and holdout_test splits contain few positive events, yielding wide bootstrap intervals.",
            "Thresholds were tuned on val_seen only and never modified after viewing test or holdout outcomes.",
        ],
    }

    results_path = syn_out_dir / "results.json"
    results_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    # Generate aggregate-only evaluation charts for protected test_seen split
    generate_aggregate_charts(
        results_payload,
        charts_dir=syn_charts_dir,
        split_name="test_seen",
        is_synthetic=True,
    )

    return results_path


def run_real_evaluation(config_path: Path) -> int:
    """Gate real-data evaluation safely until official mappings are configured."""
    try:
        build_real_schema_adapter(config_path)
    except (SchemaAdapterError, ValueError) as exc:
        print(f"Real-data evaluation refused: {exc}", file=sys.stderr)
        return 1
    print(
        "Real-data evaluation refused: official challenge dataset and local "
        "validated models must be configured before writing outputs/real/results.json.",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    if args.mode == "real":
        return run_real_evaluation(cfg_path)

    results_path = run_synthetic_evaluation(
        project_root=PROJECT_ROOT,
        config_path=cfg_path,
        n_bootstrap=args.n_bootstrap,
    )
    print("Phase 6 synthetic evaluation completed.")
    print(f"Results written: {results_path.relative_to(PROJECT_ROOT)}")
    print("Charts written:  outputs\\synthetic\\charts\\ (5 aggregate-only PNGs)")
    print("Note: Synthetic results only — outputs/real/results.json was NOT touched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

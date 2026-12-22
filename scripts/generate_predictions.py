"""Phase 7 prediction, risk-band classification, and explainability pipeline.

Generates strictly validated 10-column prediction tables:
1. dt_ref (masked ``DT-XXXX``)
2. prediction_date
3. risk_score (``NaN`` on ``INSUFFICIENT DATA`` — never disguised as ``0.0``)
4. risk_band (``HIGH``, ``MEDIUM``, ``LOW``, ``INSUFFICIENT DATA``)
5. data_flag
6. reason_1
7. reason_2
8. reason_3
9. load_trend_json
10. temp_trend_json

Output paths:
- Synthetic: ``outputs/synthetic/dt_predictions.parquet``
- Real (future local only): ``outputs/real/dt_predictions.parquet``

Refuses real-data execution while ``config.yaml`` ``schema_mapping`` is empty.
Never fabricates SHAP values when SHAP is unavailable.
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
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.risk_bands import (
    INSUFFICIENT_DATA,
    classify_risk_bands,
    load_risk_band_config,
)
from src.explainability.shap_explainer import explain_predictions_with_shap
from src.output_contract import (
    MASKED_DT_REF_PATTERN,
    OUTPUT_COLUMNS,
    validate_output_dataframe,
    validate_output_file,
)
from src.preprocessing.schema_adapter import (
    SchemaAdapterError,
    build_real_schema_adapter,
)

TREND_DAYS: int = 14


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Phase 7 contract-compliant risk predictions and explanations."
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
        raise ValueError("config.yaml root must be a YAML mapping.")
    return data


def _ensure_masked_dt_refs(series: pd.Series) -> pd.Series:
    """Guarantee every output dt_ref matches masked format ``^DT-\\d{4,}$``."""
    raw_vals = series.astype(str).tolist()
    if all(MASKED_DT_REF_PATTERN.match(v) for v in raw_vals):
        return series.astype(str)
    unique_sorted = sorted(set(raw_vals))
    mapping = {orig: f"DT-{idx + 1:04d}" for idx, orig in enumerate(unique_sorted)}
    return pd.Series([mapping[v] for v in raw_vals], index=series.index, dtype="object")


def _build_strict_past_trend_json(
    obs_by_dt: dict[str, pd.DataFrame],
    dt_ref: str,
    prediction_date_str: str,
    value_col: str,
    window_days: int = TREND_DAYS,
) -> str:
    """Build RFC 8259 JSON trend strictly over half-open ``[T - W, T)``."""
    pred_dt = pd.Timestamp(prediction_date_str).normalize()
    start_dt = pred_dt - pd.Timedelta(days=window_days)
    end_dt = pred_dt - pd.Timedelta(days=1)
    date_grid = pd.date_range(start=start_dt, end=end_dt, freq="D")

    lookup: dict[str, float | None] = {}
    dt_obs = obs_by_dt.get(dt_ref)
    if dt_obs is not None and not dt_obs.empty:
        sub = dt_obs[(dt_obs["_obs_dt"] >= start_dt) & (dt_obs["_obs_dt"] < pred_dt)]
        for _, row in sub.iterrows():
            val = row[value_col]
            if pd.isna(val):
                lookup[row["obs_date"]] = None
            else:
                lookup[row["obs_date"]] = round(float(val), 2)

    dates_list = [d.strftime("%Y-%m-%d") for d in date_grid]
    values_list = [lookup.get(ds, None) for ds in dates_list]
    return json.dumps(
        {"dates": dates_list, "values": values_list},
        allow_nan=False,
        separators=(",", ":"),
    )


def run_synthetic_predictions(project_root: Path, config_path: Path) -> int:
    config = _load_config(config_path)
    rb_cfg = load_risk_band_config(config)
    exp_cfg = config.get("explainability") or {}
    shap_enabled = bool(exp_cfg.get("shap_enabled", True))
    max_reasons = int(exp_cfg.get("max_reasons", 3))
    seed = int(exp_cfg.get("random_seed", (config.get("reproducibility") or {}).get("random_seed", 42)))

    syn_data_dir = project_root / "data" / "synthetic"
    syn_out_dir = project_root / "outputs" / "synthetic"
    syn_models_dir = project_root / "models" / "synthetic"
    syn_out_dir.mkdir(parents=True, exist_ok=True)

    required = [
        syn_data_dir / "dt_observations.parquet",
        syn_out_dir / "dt_features.parquet",
        syn_out_dir / "dt_splits.parquet",
        syn_models_dir / "selected_model.joblib",
        syn_models_dir / "preprocessor.joblib",
    ]
    for req in required:
        if not req.exists():
            print(
                f"Error: Missing required artifact '{req}'. Run Phases 2, 4, and 5 first.",
                file=sys.stderr,
            )
            return 1

    obs_df = pd.read_parquet(syn_data_dir / "dt_observations.parquet")
    obs_df["_obs_dt"] = pd.to_datetime(obs_df["obs_date"]).dt.normalize()
    obs_by_dt = {str(k): grp for k, grp in obs_df.groupby("dt_ref", sort=False)}

    features_df = pd.read_parquet(syn_out_dir / "dt_features.parquet")
    splits_df = pd.read_parquet(syn_out_dir / "dt_splits.parquet")

    sel_bundle = joblib.load(syn_models_dir / "selected_model.joblib")
    prep_bundle = joblib.load(syn_models_dir / "preprocessor.joblib")
    estimator = sel_bundle["estimator"]
    model_name = str(sel_bundle["metadata"].get("model_name", "selected_model"))
    preprocessor = prep_bundle["preprocessor"]
    raw_feat_cols = list(prep_bundle["feature_columns_in"])

    # Score non-embargo weekly rows (or all complete-horizon feature rows)
    features_sorted = features_df.sort_values(
        ["dt_ref", "prediction_date"], kind="mergesort"
    ).reset_index(drop=True)
    raw_x = features_sorted[raw_feat_cols].copy()
    x_proc = preprocessor.transform(raw_x)
    raw_probs = np.asarray(estimator.predict_proba(x_proc)[:, 1], dtype=float)

    # Background slice strictly from train_seen (never test/holdout!)
    train_seen_keys = splits_df.loc[
        (splits_df["split"] == "train") & (~splits_df["is_dt_holdout"].astype(bool)),
        ["dt_ref", "prediction_date"],
    ]
    bg_raw = train_seen_keys.merge(features_sorted, on=["dt_ref", "prediction_date"], how="inner")
    x_background = preprocessor.transform(bg_raw[raw_feat_cols])

    # Classify risk bands with strict INSUFFICIENT DATA guardrails
    risk_res = classify_risk_bands(
        raw_features=raw_x,
        raw_scores=raw_probs,
        cfg=rb_cfg,
        required_features=(),
    )
    is_eligible = (risk_res.risk_bands != INSUFFICIENT_DATA).to_numpy(dtype=bool)

    # Run optional SHAP explainability (records unavailable honestly if missing)
    exp_res = explain_predictions_with_shap(
        estimator=estimator,
        x_background=x_background,
        x_explain=x_proc,
        is_eligible=is_eligible,
        flag_messages=risk_res.flag_messages,
        shap_enabled=shap_enabled,
        max_reasons=max_reasons,
        random_seed=seed,
    )

    masked_refs = _ensure_masked_dt_refs(features_sorted["dt_ref"])
    pred_dates = features_sorted["prediction_date"].astype(str)

    load_trends: list[str] = []
    temp_trends: list[str] = []
    for dt_ref_orig, p_date in zip(features_sorted["dt_ref"].astype(str), pred_dates):
        load_trends.append(
            _build_strict_past_trend_json(obs_by_dt, dt_ref_orig, p_date, "load_kva")
        )
        temp_trends.append(
            _build_strict_past_trend_json(obs_by_dt, dt_ref_orig, p_date, "oil_temp_c")
        )

    out_df = pd.DataFrame(
        {
            "dt_ref": masked_refs.to_numpy(),
            "prediction_date": pred_dates.to_numpy(),
            "risk_score": risk_res.risk_scores.to_numpy(dtype=float),
            "risk_band": risk_res.risk_bands.astype(str).to_numpy(),
            "data_flag": risk_res.data_flags.astype(str).to_numpy(),
            "reason_1": [r[0] for r in exp_res.reasons],
            "reason_2": [r[1] for r in exp_res.reasons],
            "reason_3": [r[2] for r in exp_res.reasons],
            "load_trend_json": load_trends,
            "temp_trend_json": temp_trends,
        },
        columns=list(OUTPUT_COLUMNS),
    )

    validate_output_dataframe(out_df)

    out_path = syn_out_dir / "dt_predictions.parquet"
    out_df.to_parquet(out_path, index=False)

    # Confirm persisted Parquet round-trip also passes contract
    validate_output_file(out_path)

    status_payload: dict[str, Any] = {
        "mode": "synthetic",
        "is_synthetic": True,
        "selected_model_name": model_name,
        "output_path": str(out_path.relative_to(project_root)),
        "row_count": int(len(out_df)),
        "column_count": int(len(out_df.columns)),
        "columns": list(out_df.columns),
        "risk_band_counts": out_df["risk_band"].value_counts().sort_index().to_dict(),
        "data_flag_counts": out_df["data_flag"].value_counts().sort_index().to_dict(),
        "risk_band_thresholds": {
            "high_min_probability": rb_cfg.high_min_probability,
            "medium_min_probability": rb_cfg.medium_min_probability,
            "min_history_days": rb_cfg.min_history_days,
            "max_missing_fraction": rb_cfg.max_missing_fraction,
            "max_data_age_days": rb_cfg.max_data_age_days,
        },
        "explainability": {
            "shap_enabled_in_config": shap_enabled,
            "shap_available": exp_res.shap_available,
            "status": exp_res.status,
            "explainer_type": exp_res.explainer_type,
            "shap_version": exp_res.shap_version,
            "unavailable_reason": exp_res.unavailable_reason,
            "fabricated_explanations": False,
        },
        "note": (
            "Synthetic outputs only. Never present as real-world predictions "
            "or copy to outputs/real/dt_predictions.parquet."
        ),
    }
    status_path = syn_out_dir / "explainability_status.json"
    status_path.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")

    print("Phase 7 synthetic predictions generated and contract-validated.")
    print(f"Predictions output: {out_path.relative_to(project_root)} ({len(out_df)} rows x {len(out_df.columns)} cols)")
    print(f"Status metadata:    {status_path.relative_to(project_root)}")
    print(f"SHAP status:        {exp_res.status} (available={exp_res.shap_available})")
    print(f"Risk bands present: {sorted(out_df['risk_band'].unique().tolist())}")
    print("Real outputs:       outputs/real/dt_predictions.parquet NOT touched.")
    return 0


def run_real_predictions(config_path: Path) -> int:
    try:
        build_real_schema_adapter(config_path)
    except (SchemaAdapterError, ValueError) as exc:
        print(f"Real-data prediction generation refused: {exc}", file=sys.stderr)
        return 1
    print(
        "Real-data prediction generation refused: official dataset, local "
        "models, and calibrated thresholds must be validated locally first.",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    if args.mode == "real":
        return run_real_predictions(cfg_path)
    return run_synthetic_predictions(PROJECT_ROOT, cfg_path)


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI entry point for Phase 4 leakage-safe feature pipeline.

Usage:
    python scripts/build_features.py --mode synthetic
    python scripts/build_features.py --mode real --config config.yaml

Rules:
- In ``synthetic`` mode, reads only ``data/synthetic/*.parquet`` and writes
  feature/label/split artifacts ONLY under ``outputs/synthetic/``.
- NEVER overwrites ``outputs/synthetic/dt_predictions.parquet`` (Phase 2).
- In ``real`` mode, refuses to run while ``config.yaml`` ``schema_mapping`` is
  empty, and never writes real-derived outputs into ``outputs/synthetic/``.
- Prints concise aggregate summaries only (no raw rows).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_builder import build_features
from src.features.label_builder import build_real_labels, build_synthetic_labels
from src.preprocessing.preprocessor import LeakageSafePreprocessor
from src.preprocessing.schema_adapter import (
    SchemaAdapterError,
    build_real_schema_adapter,
    build_synthetic_schema,
)
from src.preprocessing.time_split import create_chronological_splits


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build weekly leakage-safe features, separate labels, and chronological splits."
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


def run_synthetic(project_root: Path) -> int:
    data_dir = project_root / "data" / "synthetic"
    out_dir = project_root / "outputs" / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    obs_path = data_dir / "dt_observations.parquet"
    events_path = data_dir / "dt_events.parquet"
    if not obs_path.exists() or not events_path.exists():
        print(
            "Error: Synthetic source Parquet files not found under data/synthetic/. "
            "Run scripts/generate_synthetic.py first.",
            file=sys.stderr,
        )
        return 1

    obs_df = pd.read_parquet(obs_path)
    events_df = pd.read_parquet(events_path)
    schema = build_synthetic_schema()

    # 1. Build strictly historical weekly features (labels/failures excluded)
    feat_res = build_features(
        observations_df=obs_df,
        schema=schema,
        events_df=events_df,
        windows_days=(7, 30, 90),
    )

    # 2. Construct synthetic forward 30d labels strictly separately
    max_obs_dt = pd.to_datetime(obs_df[schema.observation_timestamp]).max()
    label_res = build_synthetic_labels(
        prediction_keys=feat_res.features[["dt_ref", "prediction_date"]],
        events_df=events_df,
        schema=schema,
        max_observation_date=max_obs_dt,
        horizon_days=30,
    )

    # Restrict features to complete-horizon keys ONLY (keep labels separate!)
    complete_keys = label_res.labels[["dt_ref", "prediction_date"]]
    features_df = complete_keys.merge(
        feat_res.features, on=["dt_ref", "prediction_date"], how="inner"
    ).sort_values(["dt_ref", "prediction_date"], kind="mergesort").reset_index(drop=True)
    labels_df = label_res.labels.sort_values(
        ["dt_ref", "prediction_date"], kind="mergesort"
    ).reset_index(drop=True)

    # 3. Create chronological train/val/test splits + whole-DT holdout
    split_res = create_chronological_splits(
        keys_df=complete_keys,
        horizon_days=30,
        embargo_days=30,
        holdout_fraction=0.20,
        random_seed=42,
    )
    splits_df = split_res.assignments

    # 4. Fit training-only imputer on train_seen subset ONLY; transform non-embargo rows
    meta_df = splits_df[["dt_ref", "prediction_date", "split", "is_dt_holdout"]]
    aligned_feat = meta_df.merge(
        features_df, on=["dt_ref", "prediction_date"], how="inner"
    )
    train_seen_mask = (aligned_feat["split"] == "train") & (~aligned_feat["is_dt_holdout"])
    non_embargo_mask = aligned_feat["split"] != "embargo"

    feat_cols_only = list(features_df.columns)
    preprocessor = LeakageSafePreprocessor()
    preprocessor.fit(aligned_feat.loc[train_seen_mask, feat_cols_only])

    transformed_parts: list[pd.DataFrame] = []
    for subset_name, mask in (
        ("train_seen", train_seen_mask),
        ("train_holdout", (aligned_feat["split"] == "train") & (aligned_feat["is_dt_holdout"])),
        ("val", aligned_feat["split"] == "val"),
        ("test", aligned_feat["split"] == "test"),
    ):
        if int(mask.sum()) == 0:
            continue
        sub_meta = aligned_feat.loc[
            mask, ["dt_ref", "prediction_date", "split", "is_dt_holdout"]
        ].reset_index(drop=True)
        sub_x = preprocessor.transform(aligned_feat.loc[mask, feat_cols_only])
        # Avoid duplicate key columns
        extra_cols = [c for c in sub_x.columns if c not in {"dt_ref", "prediction_date"}]
        transformed_parts.append(pd.concat([sub_meta, sub_x[extra_cols]], axis=1))

    preprocessed_df = (
        pd.concat(transformed_parts, ignore_index=True)
        .sort_values(["dt_ref", "prediction_date"], kind="mergesort")
        .reset_index(drop=True)
    )
    assert len(preprocessed_df) == int(non_embargo_mask.sum())

    # 5. Save synthetic artifacts (NEVER touching dt_predictions.parquet)
    features_path = out_dir / "dt_features.parquet"
    labels_path = out_dir / "dt_feature_labels.parquet"
    splits_path = out_dir / "dt_splits.parquet"
    preprocessed_path = out_dir / "dt_features_preprocessed.parquet"

    features_df.to_parquet(features_path, index=False)
    labels_df.to_parquet(labels_path, index=False)
    splits_df.to_parquet(splits_path, index=False)
    preprocessed_df.to_parquet(preprocessed_path, index=False)

    s = split_res.summary
    print("Synthetic Phase 4 feature pipeline completed (no models trained).")
    print(f"Features output:        {features_path.relative_to(project_root)} ({features_df.shape})")
    print(f"Labels output:          {labels_path.relative_to(project_root)} ({labels_df.shape})")
    print(f"Splits output:          {splits_path.relative_to(project_root)} ({splits_df.shape})")
    print(f"Preprocessed output:    {preprocessed_path.relative_to(project_root)} ({preprocessed_df.shape})")
    print(f"Weekly pred dates:      {len(feat_res.prediction_dates)} total, {label_res.excluded_incomplete_horizon} row(s) excluded (incomplete 30d horizon)")
    print(f"Failure events ignored: {feat_res.failure_events_excluded} (never passed to features)")
    print(f"Train date range:       {s['train_date_range']} (label end {s['train_label_horizon_end']})")
    print(f"Embargo train->val:     {s['embargo_train_to_val_days']} days")
    print(f"Val date range:         {s['val_date_range']} (label end {s['val_label_horizon_end']})")
    print(f"Embargo val->test:      {s['embargo_val_to_test_days']} days")
    print(f"Test date range:        {s['test_date_range']} (label end {s['test_label_horizon_end']})")
    print(f"Split rows (non-emb):   train_seen={s['rows_train_seen']}, val_seen={s['rows_val_seen']}, test_seen={s['rows_test_seen']}, holdout_test={s['rows_holdout_test']}")
    print(f"Embargo rows excluded:  {s['rows_embargo_excluded']}")
    print(f"Holdout DTs:            {s['holdout_dt_count']}/{s['total_dts']} (excluded from train_seen)")
    print(f"Label balance (all):    pos={label_res.positive_count}, neg={label_res.negative_count}")
    return 0


def run_real(config_path: Path) -> int:
    try:
        schema = build_real_schema_adapter(config_path)
        build_real_labels(schema)
    except (SchemaAdapterError, ValueError, NotImplementedError) as exc:
        print(f"Real-data execution refused: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "real":
        return run_real(Path(args.config))
    return run_synthetic(PROJECT_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())

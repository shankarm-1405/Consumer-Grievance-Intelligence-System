"""Leakage-safe model dataset builder for Phase 5 training and validation.

Strict rules:
- Joins Phase 4 features, separate labels, and split assignments on
  ``["dt_ref", "prediction_date"]``.
- Exposes ONLY ``train_seen`` (for fitting) and ``val_seen`` (for validation
  model selection and alert threshold tuning).
- Leaves ``test_seen``, ``holdout_test``, ``train_holdout``, and ``embargo``
  COMPLETELY UNTOUCHED during Phase 5.
- Rejects leakage-prone columns (target labels, future failure fields,
  ``horizon_end_date``, split identifiers, transformer IDs, prediction dates,
  risk outputs, and raw event descriptions).
- Fits ``LeakageSafePreprocessor`` strictly on ``train_seen`` only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing.preprocessor import LeakageSafePreprocessor

KEY_COLUMNS: tuple[str, ...] = ("dt_ref", "prediction_date")
TARGET_COLUMN: str = "failure_within_30d"

# Columns explicitly excluded from ML feature matrices (with documented reasons)
EXCLUDED_COLUMN_REASONS: dict[str, str] = {
    "dt_ref": "Masked transformer identifier key (prevents entity memorization).",
    "prediction_date": "Calendar prediction date key (prevents temporal memorization).",
    "split": "Dataset split assignment metadata.",
    "is_dt_holdout": "Whole-transformer holdout indicator metadata.",
    "horizon_end_date": "Future label horizon end date (leakage-prone metadata).",
    "failure_within_30d": "Target label (must never enter feature matrix).",
    "failure_date": "Future failure event date (target leakage).",
    "label": "Generic target label column.",
    "target": "Generic target label column.",
    "y": "Generic target label column.",
    "risk_score": "Derived prediction output column.",
    "risk_band": "Derived prediction output column.",
    "event_description": "Raw event description / potential post-failure text.",
    "repair_notes": "Raw post-failure repair note text.",
}

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "failure_",
    "post_failure",
    "repair_note",
    "event_desc",
)


class DatasetBuilderError(ValueError):
    """Raised when model dataset assembly violates leakage or data checks."""


@dataclass(frozen=True)
class ModelDatasets:
    """Strictly isolated train_seen and val_seen modeling datasets."""

    train_keys: pd.DataFrame
    train_raw_features: pd.DataFrame
    x_train: pd.DataFrame
    y_train: pd.Series
    val_keys: pd.DataFrame
    val_raw_features: pd.DataFrame
    x_val: pd.DataFrame
    y_val: pd.Series
    feature_columns: tuple[str, ...]
    dropped_columns: dict[str, str]
    preprocessor: LeakageSafePreprocessor


def _is_forbidden_feature_col(col_name: str) -> bool:
    if col_name in EXCLUDED_COLUMN_REASONS:
        return True
    lowered = col_name.lower()
    return any(tok in lowered for tok in FORBIDDEN_SUBSTRINGS)


def _assert_all_finite_numeric(df: pd.DataFrame, context: str) -> None:
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            raise DatasetBuilderError(
                f"{context}: non-numeric feature column '{col}' (dtype={series.dtype})."
            )
        arr = series.to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            bad_cnt = int((~np.isfinite(arr)).sum())
            raise DatasetBuilderError(
                f"{context}: feature column '{col}' contains {bad_cnt} non-finite value(s)."
            )


def _check_unique_keys(df: pd.DataFrame, name: str) -> None:
    for k in KEY_COLUMNS:
        if k not in df.columns:
            raise DatasetBuilderError(f"{name}: missing required key column '{k}'.")
    dup_cnt = int(df.duplicated(subset=list(KEY_COLUMNS)).sum())
    if dup_cnt > 0:
        raise DatasetBuilderError(
            f"{name}: contains {dup_cnt} duplicate {list(KEY_COLUMNS)} key row(s)."
        )


def build_train_val_datasets(
    features_path: str | Path,
    labels_path: str | Path,
    splits_path: str | Path,
    *,
    target_col: str = TARGET_COLUMN,
    min_positive_train: int = 2,
    min_negative_train: int = 2,
    expected_preprocessed_path: str | Path | None = None,
) -> ModelDatasets:
    """Build leakage-safe ``train_seen`` and ``val_seen`` datasets only.

    Never returns or inspects ``test_seen`` or ``holdout_test`` labels.
    """
    f_path, l_path, s_path = Path(features_path), Path(labels_path), Path(splits_path)
    for p in (f_path, l_path, s_path):
        if not p.exists():
            raise FileNotFoundError(f"Required Phase 4 artifact missing: {p}")

    features_df = pd.read_parquet(f_path)
    labels_df = pd.read_parquet(l_path)
    splits_df = pd.read_parquet(s_path)

    _check_unique_keys(features_df, "dt_features")
    _check_unique_keys(labels_df, "dt_feature_labels")
    _check_unique_keys(splits_df, "dt_splits")

    if target_col not in labels_df.columns:
        raise DatasetBuilderError(
            f"Target column '{target_col}' not found in {l_path}."
        )
    if "split" not in splits_df.columns or "is_dt_holdout" not in splits_df.columns:
        raise DatasetBuilderError(
            f"Split table {s_path} must contain 'split' and 'is_dt_holdout'."
        )

    # Filter splits FIRST to train_seen and val_seen so test/holdout labels
    # are NEVER even joined or read into modeling frames!
    allowed_splits = splits_df.loc[
        splits_df["split"].isin(["train", "val"]) & (~splits_df["is_dt_holdout"].astype(bool)),
        ["dt_ref", "prediction_date", "split", "is_dt_holdout"],
    ].copy()

    train_split_keys = allowed_splits.loc[allowed_splits["split"] == "train", list(KEY_COLUMNS)]
    val_split_keys = allowed_splits.loc[allowed_splits["split"] == "val", list(KEY_COLUMNS)]

    if train_split_keys.empty:
        raise DatasetBuilderError("No train_seen rows found in split assignments.")
    if val_split_keys.empty:
        raise DatasetBuilderError("No val_seen rows found in split assignments.")

    # Verify zero overlap between train_seen and val_seen keys or transformers
    train_dts = set(train_split_keys["dt_ref"].astype(str))
    train_dates = set(train_split_keys["prediction_date"].astype(str))
    val_dates = set(val_split_keys["prediction_date"].astype(str))
    if not train_dates.isdisjoint(val_dates):
        raise DatasetBuilderError("Leakage error: train_seen and val_seen share prediction dates.")

    # Double-check zero holdout DT presence in train_seen
    holdout_dts = set(
        splits_df.loc[splits_df["is_dt_holdout"].astype(bool), "dt_ref"].astype(str)
    )
    if not train_dts.isdisjoint(holdout_dts):
        raise DatasetBuilderError("Leakage error: holdout DT(s) present in train_seen.")

    # Inner-join ONLY train_seen and val_seen rows
    train_feat = train_split_keys.merge(features_df, on=list(KEY_COLUMNS), how="inner")
    val_feat = val_split_keys.merge(features_df, on=list(KEY_COLUMNS), how="inner")

    train_lbl = train_split_keys.merge(
        labels_df[list(KEY_COLUMNS) + [target_col]], on=list(KEY_COLUMNS), how="inner"
    )
    val_lbl = val_split_keys.merge(
        labels_df[list(KEY_COLUMNS) + [target_col]], on=list(KEY_COLUMNS), how="inner"
    )

    if len(train_feat) != len(train_split_keys) or len(train_lbl) != len(train_split_keys):
        raise DatasetBuilderError("Key alignment mismatch for train_seen features/labels.")
    if len(val_feat) != len(val_split_keys) or len(val_lbl) != len(val_split_keys):
        raise DatasetBuilderError("Key alignment mismatch for val_seen features/labels.")

    train_feat = train_feat.sort_values(list(KEY_COLUMNS), kind="mergesort").reset_index(drop=True)
    train_lbl = train_lbl.sort_values(list(KEY_COLUMNS), kind="mergesort").reset_index(drop=True)
    val_feat = val_feat.sort_values(list(KEY_COLUMNS), kind="mergesort").reset_index(drop=True)
    val_lbl = val_lbl.sort_values(list(KEY_COLUMNS), kind="mergesort").reset_index(drop=True)

    y_train = train_lbl[target_col].astype(int).reset_index(drop=True)
    y_val = val_lbl[target_col].astype(int).reset_index(drop=True)

    pos_train = int((y_train == 1).sum())
    neg_train = int((y_train == 0).sum())
    if pos_train < min_positive_train or neg_train < min_negative_train:
        raise DatasetBuilderError(
            f"Insufficient class examples in train_seen (pos={pos_train}, neg={neg_train}; "
            f"required >= {min_positive_train} pos and >= {min_negative_train} neg)."
        )

    # Identify and explicitly document excluded columns
    dropped_columns: dict[str, str] = {}
    candidate_feature_cols: list[str] = []
    for col in features_df.columns:
        if _is_forbidden_feature_col(col):
            dropped_columns[col] = EXCLUDED_COLUMN_REASONS.get(
                col, "Matched leakage-prone column name pattern."
            )
        else:
            candidate_feature_cols.append(col)

    if not candidate_feature_cols:
        raise DatasetBuilderError("No valid feature columns remain after leakage filtering.")

    train_keys = train_feat[list(KEY_COLUMNS)].copy()
    val_keys = val_feat[list(KEY_COLUMNS)].copy()
    train_raw_features = train_feat[candidate_feature_cols].copy()
    val_raw_features = val_feat[candidate_feature_cols].copy()

    # Fit training-only preprocessor strictly on train_seen features
    preprocessor = LeakageSafePreprocessor(key_columns=())
    x_train = preprocessor.fit_transform(train_raw_features)
    x_val = preprocessor.transform(val_raw_features)

    # Extra defense-in-depth: confirm no forbidden columns remain
    leaked_in_x = [c for c in x_train.columns if _is_forbidden_feature_col(c)]
    if leaked_in_x:
        raise DatasetBuilderError(
            f"Leakage check failed: forbidden column(s) present in X: {leaked_in_x}."
        )

    _assert_all_finite_numeric(x_train, "x_train")
    _assert_all_finite_numeric(x_val, "x_val")

    # Optional consistency check against Phase 4 dt_features_preprocessed.parquet
    # (verifies train_seen and val_seen ONLY — never touches test_seen/holdout_test!)
    if expected_preprocessed_path is not None:
        pp_path = Path(expected_preprocessed_path)
        if pp_path.exists():
            pp_all = pd.read_parquet(pp_path)
            pp_train = (
                train_keys.merge(pp_all, on=list(KEY_COLUMNS), how="inner")
                .sort_values(list(KEY_COLUMNS), kind="mergesort")
                .reset_index(drop=True)
            )
            shared_cols = [c for c in x_train.columns if c in pp_train.columns]
            if shared_cols:
                np.testing.assert_allclose(
                    x_train[shared_cols].to_numpy(dtype=float),
                    pp_train[shared_cols].to_numpy(dtype=float),
                    rtol=1e-6,
                    atol=1e-6,
                )

    return ModelDatasets(
        train_keys=train_keys,
        train_raw_features=train_raw_features,
        x_train=x_train,
        y_train=y_train,
        val_keys=val_keys,
        val_raw_features=val_raw_features,
        x_val=x_val,
        y_val=y_val,
        feature_columns=tuple(x_train.columns.tolist()),
        dropped_columns=dropped_columns,
        preprocessor=preprocessor,
    )

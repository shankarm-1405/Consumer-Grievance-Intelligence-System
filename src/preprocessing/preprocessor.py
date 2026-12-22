"""Leakage-safe preprocessing and training-only imputation.

Phase 4 rules:
- No model training.
- Fit imputation statistics strictly on the training split ONLY.
- Reuse fitted transformations identically on validation and test splits.
- Preserve explicit missingness indicators and data-quality flags so missing
  data is never disguised as genuine observed LOW-risk information.
- Reject target/label columns if accidentally passed as input features.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

KEY_COLUMNS: tuple[str, ...] = ("dt_ref", "prediction_date")

# Quality flag columns that are preserved directly without median imputation
DATA_QUALITY_FLAG_COLUMNS: tuple[str, ...] = (
    "missing_data_flag",
    "stale_data_flag",
    "insufficient_history_flag",
)

DEFAULT_FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "failure_within_30d",
        "target",
        "label",
        "y",
        "failure_date",
        "horizon_end_date",
        "risk_score",
        "risk_band",
    }
)

MISSING_CATEGORY_SENTINEL: str = "__MISSING__"


class PreprocessorError(ValueError):
    """Raised when preprocessing inputs or fitted state are invalid."""


class LeakageSafePreprocessor:
    """Fit-on-train-only imputer preserving missingness indicators and flags."""

    def __init__(
        self,
        key_columns: Iterable[str] = KEY_COLUMNS,
        quality_flag_columns: Iterable[str] = DATA_QUALITY_FLAG_COLUMNS,
        forbidden_columns: Iterable[str] = DEFAULT_FORBIDDEN_COLUMNS,
    ) -> None:
        self.key_columns = tuple(key_columns)
        self.quality_flag_columns = tuple(quality_flag_columns)
        self.forbidden_columns = frozenset(forbidden_columns)

        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.flag_cols_: list[str] = []
        self.numeric_medians_: dict[str, float] = {}
        self.numeric_all_missing_in_train_: set[str] = set()
        self.is_fitted_: bool = False

    def _validate_input_frame(self, df: pd.DataFrame, context: str) -> None:
        if not isinstance(df, pd.DataFrame):
            raise PreprocessorError(
                f"{context}: expected pandas.DataFrame, got {type(df).__name__}."
            )
        if len(df) == 0:
            raise PreprocessorError(f"{context}: input DataFrame is empty.")

        forbidden_present = sorted(self.forbidden_columns.intersection(df.columns))
        if forbidden_present:
            raise PreprocessorError(
                f"{context}: forbidden target/leakage column(s) present in feature matrix: "
                f"{forbidden_present}."
            )

    def fit(self, x_train: pd.DataFrame) -> LeakageSafePreprocessor:
        """Fit imputation rules strictly on training features only."""
        self._validate_input_frame(x_train, context="Preprocessor.fit")

        self.numeric_cols_ = []
        self.categorical_cols_ = []
        self.flag_cols_ = []
        self.numeric_medians_ = {}
        self.numeric_all_missing_in_train_ = set()

        key_set = set(self.key_columns)
        flag_set = set(self.quality_flag_columns)

        for col in x_train.columns:
            if col in key_set:
                continue
            if col in flag_set:
                self.flag_cols_.append(col)
                continue
            series = x_train[col]
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
                series
            ):
                self.numeric_cols_.append(col)
                valid = series.replace([np.inf, -np.inf], np.nan).dropna()
                if valid.empty:
                    # Sentinel 0.0 is paired with explicit __is_missing=1 indicator
                    self.numeric_medians_[col] = 0.0
                    self.numeric_all_missing_in_train_.add(col)
                else:
                    self.numeric_medians_[col] = float(valid.median())
            else:
                self.categorical_cols_.append(col)

        self.is_fitted_ = True
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Transform a feature frame using training-fitted statistics only."""
        if not self.is_fitted_:
            raise PreprocessorError(
                "LeakageSafePreprocessor must be fitted on training data before transform()."
            )
        self._validate_input_frame(x, context="Preprocessor.transform")

        required_cols = (
            [c for c in self.key_columns if c in x.columns]
            + self.flag_cols_
            + self.numeric_cols_
            + self.categorical_cols_
        )
        missing_cols = [c for c in required_cols if c not in x.columns]
        if missing_cols:
            raise PreprocessorError(
                f"Preprocessor.transform: missing expected column(s): {missing_cols}."
            )

        out_parts: dict[str, pd.Series] = {}

        # Preserve key columns verbatim (never imputed)
        for col in self.key_columns:
            if col in x.columns:
                out_parts[col] = x[col].reset_index(drop=True)

        # Preserve data-quality flags verbatim (never disguised as LOW risk)
        for col in self.flag_cols_:
            out_parts[col] = x[col].reset_index(drop=True)

        # Numeric columns: apply training median + explicit missingness indicator
        for col in self.numeric_cols_:
            raw = x[col].reset_index(drop=True).astype(float)
            clean = raw.replace([np.inf, -np.inf], np.nan)
            is_missing = clean.isna().astype("int8")
            imputed = clean.fillna(self.numeric_medians_[col])
            out_parts[col] = imputed
            out_parts[f"{col}__is_missing"] = is_missing

        # Categorical columns: replace missing with explicit sentinel + indicator
        for col in self.categorical_cols_:
            raw = x[col].reset_index(drop=True)
            is_missing = raw.isna().astype("int8")
            filled = raw.astype(object).where(~raw.isna(), MISSING_CATEGORY_SENTINEL).astype(str)
            out_parts[col] = filled
            out_parts[f"{col}__is_missing"] = is_missing

        return pd.DataFrame(out_parts)

    def fit_transform(self, x_train: pd.DataFrame) -> pd.DataFrame:
        """Fit on training data and transform it in one step."""
        return self.fit(x_train).transform(x_train)

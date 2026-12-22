"""Shared prediction output contract and strict validator.

Reusable by both synthetic demonstration pipelines and future real-data
pipelines. Never silently coerces, drops, or modifies invalid data.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

OUTPUT_COLUMNS: tuple[str, ...] = (
    "dt_ref",
    "prediction_date",
    "risk_score",
    "risk_band",
    "data_flag",
    "reason_1",
    "reason_2",
    "reason_3",
    "load_trend_json",
    "temp_trend_json",
)

VALID_RISK_BANDS: frozenset[str] = frozenset(
    {
        "HIGH",
        "MEDIUM",
        "LOW",
        "INSUFFICIENT DATA",
    }
)

MASKED_DT_REF_PATTERN: re.Pattern[str] = re.compile(r"^DT-\d{4,}$")
ISO_DATE_PATTERN: re.Pattern[str] = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_NON_EMPTY_TEXT_COLUMNS: tuple[str, ...] = (
    "data_flag",
    "reason_1",
    "reason_2",
    "reason_3",
)
_TREND_JSON_COLUMNS: tuple[str, ...] = (
    "load_trend_json",
    "temp_trend_json",
)


class OutputContractError(ValueError):
    """Raised when a prediction table violates the shared output contract."""


def _is_valid_date_value(value: Any) -> bool:
    """Return True if value represents a valid calendar date."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if pd.isna(value):
        return False
    if isinstance(value, pd.Timestamp):
        return True
    if isinstance(value, dt.datetime):
        return True
    if isinstance(value, dt.date):
        return True
    if isinstance(value, str):
        if not ISO_DATE_PATTERN.match(value):
            return False
        try:
            dt.date.fromisoformat(value)
        except ValueError:
            return False
        return True
    return False


def _validate_trend_json(value: Any, col_name: str, row_idx: Any) -> str | None:
    """Validate a single trend JSON string; return an error message or None."""
    if not isinstance(value, str):
        return (
            f"Column '{col_name}' row {row_idx}: expected JSON string, "
            f"got {type(value).__name__}."
        )
    if not value.strip():
        return f"Column '{col_name}' row {row_idx}: empty JSON string."

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        return (
            f"Column '{col_name}' row {row_idx}: invalid JSON ({exc.msg})."
        )

    if not isinstance(parsed, dict):
        return (
            f"Column '{col_name}' row {row_idx}: JSON payload must be an object "
            "containing 'dates' and 'values' lists."
        )

    dates = parsed.get("dates")
    values = parsed.get("values")
    if not isinstance(dates, list) or not isinstance(values, list):
        return (
            f"Column '{col_name}' row {row_idx}: JSON object must contain "
            "'dates' and 'values' as lists."
        )
    if len(dates) != len(values):
        return (
            f"Column '{col_name}' row {row_idx}: 'dates' length ({len(dates)}) "
            f"does not match 'values' length ({len(values)})."
        )

    for idx, d_val in enumerate(dates):
        if not isinstance(d_val, str) or not _is_valid_date_value(d_val):
            return (
                f"Column '{col_name}' row {row_idx}: invalid date entry "
                f"at dates[{idx}]."
            )

    for idx, v_val in enumerate(values):
        if v_val is None:
            continue
        if isinstance(v_val, bool) or not isinstance(v_val, (int, float)):
            return (
                f"Column '{col_name}' row {row_idx}: invalid non-numeric entry "
                f"at values[{idx}]."
            )
        if not math.isfinite(v_val):
            return (
                f"Column '{col_name}' row {row_idx}: non-finite number "
                f"at values[{idx}]."
            )

    return None


def validate_output_dataframe(
    df: pd.DataFrame,
    *,
    allow_empty: bool = False,
) -> None:
    """Validate a prediction DataFrame against the 10-column output contract.

    Does not mutate ``df`` under any circumstances.

    Args:
        df: Candidate prediction DataFrame.
        allow_empty: If False (default), reject DataFrames with zero rows.

    Raises:
        OutputContractError: If one or more contract rules are violated.
    """
    if not isinstance(df, pd.DataFrame):
        raise OutputContractError(
            f"Expected pandas.DataFrame, got {type(df).__name__}."
        )

    errors: list[str] = []
    actual_cols = tuple(df.columns.tolist())
    expected_set = set(OUTPUT_COLUMNS)
    actual_set = set(actual_cols)

    missing_cols = [c for c in OUTPUT_COLUMNS if c not in actual_set]
    extra_cols = [c for c in actual_cols if c not in expected_set]

    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}.")
    if extra_cols:
        errors.append(f"Unexpected extra columns: {extra_cols}.")
    if not missing_cols and not extra_cols and actual_cols != OUTPUT_COLUMNS:
        errors.append(
            f"Column order mismatch. Expected {list(OUTPUT_COLUMNS)}, "
            f"got {list(actual_cols)}."
        )

    # Return early if schema itself is invalid so row checks never raise KeyError.
    if errors:
        raise OutputContractError(
            "Output contract validation failed:\n- " + "\n- ".join(errors)
        )

    if len(df) == 0 and not allow_empty:
        raise OutputContractError(
            "Output contract validation failed:\n- DataFrame contains zero rows."
        )

    # Required non-null check across all columns.
    # Exception: risk_score may be NaN ONLY when risk_band == "INSUFFICIENT DATA"
    # so unavailable predictions are never disguised as 0.0 (zero risk).
    for col in OUTPUT_COLUMNS:
        if col == "risk_score":
            non_insufficient_mask = df["risk_band"].astype(str) != "INSUFFICIENT DATA"
            null_bad_count = int((df["risk_score"].isna() & non_insufficient_mask).sum())
            if null_bad_count > 0:
                errors.append(
                    f"Column 'risk_score' contains {null_bad_count} missing/null value(s) "
                    "on non-'INSUFFICIENT DATA' row(s)."
                )
        else:
            null_count = int(df[col].isna().sum())
            if null_count > 0:
                errors.append(
                    f"Column '{col}' contains {null_count} missing/null value(s)."
                )

    # dt_ref: masked identifier format (e.g., DT-0001)
    bad_dt_refs: list[str] = []
    for row_idx, val in df["dt_ref"].items():
        if not isinstance(val, str) or not MASKED_DT_REF_PATTERN.match(val):
            bad_dt_refs.append(str(row_idx))
            if len(bad_dt_refs) >= 5:
                break
    if bad_dt_refs:
        errors.append(
            "Column 'dt_ref' contains unmasked or invalid identifier(s) "
            f"(expected pattern '^DT-\\d{{4,}}$') at row(s): {bad_dt_refs}."
        )

    # prediction_date: valid calendar date
    bad_dates: list[str] = []
    for row_idx, val in df["prediction_date"].items():
        if not _is_valid_date_value(val):
            bad_dates.append(str(row_idx))
            if len(bad_dates) >= 5:
                break
    if bad_dates:
        errors.append(
            "Column 'prediction_date' contains invalid date value(s) "
            f"at row(s): {bad_dates}."
        )

    # risk_score: numeric (non-bool), finite, within [0.0, 1.0]
    risk_series = df["risk_score"]
    if pd.api.types.is_bool_dtype(risk_series) or not pd.api.types.is_numeric_dtype(
        risk_series
    ):
        errors.append(
            f"Column 'risk_score' must be numeric (non-boolean), "
            f"got dtype '{risk_series.dtype}'."
        )
    else:
        bad_scores: list[str] = []
        for row_idx, val in risk_series.items():
            if pd.isna(val):
                continue  # Already reported by null check
            fval = float(val)
            if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
                bad_scores.append(str(row_idx))
                if len(bad_scores) >= 5:
                    break
        if bad_scores:
            errors.append(
                "Column 'risk_score' must be finite and within [0.0, 1.0]; "
                f"invalid value(s) at row(s): {bad_scores}."
            )

    # risk_band: must belong to allowed set
    bad_bands: list[str] = []
    for row_idx, val in df["risk_band"].items():
        if pd.isna(val):
            continue
        if not isinstance(val, str) or val not in VALID_RISK_BANDS:
            bad_bands.append(str(row_idx))
            if len(bad_bands) >= 5:
                break
    if bad_bands:
        errors.append(
            f"Column 'risk_band' must be one of {sorted(VALID_RISK_BANDS)}; "
            f"invalid value(s) at row(s): {bad_bands}."
        )

    # Non-empty string fields
    for col in _NON_EMPTY_TEXT_COLUMNS:
        bad_text: list[str] = []
        for row_idx, val in df[col].items():
            if pd.isna(val):
                continue
            if not isinstance(val, str) or not val.strip():
                bad_text.append(str(row_idx))
                if len(bad_text) >= 5:
                    break
        if bad_text:
            errors.append(
                f"Column '{col}' must contain non-empty strings; "
                f"invalid value(s) at row(s): {bad_text}."
            )

    # Trend JSON fields
    for col in _TREND_JSON_COLUMNS:
        col_errors = 0
        for row_idx, val in df[col].items():
            if pd.isna(val):
                continue
            err = _validate_trend_json(val, col, row_idx)
            if err is not None:
                errors.append(err)
                col_errors += 1
                if col_errors >= 5:
                    errors.append(
                        f"Column '{col}': additional JSON validation errors omitted."
                    )
                    break

    if errors:
        raise OutputContractError(
            "Output contract validation failed:\n- " + "\n- ".join(errors)
        )


def validate_output_file(
    path: str | Path,
    *,
    allow_empty: bool = False,
) -> pd.DataFrame:
    """Load a Parquet prediction file and validate it against the contract.

    Args:
        path: Path to the Parquet file.
        allow_empty: If False (default), reject files with zero rows.

    Returns:
        The validated DataFrame (unmodified).

    Raises:
        FileNotFoundError: If the Parquet file does not exist.
        OutputContractError: If validation fails.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Prediction file not found: {file_path}")
    df = pd.read_parquet(file_path)
    validate_output_dataframe(df, allow_empty=allow_empty)
    return df

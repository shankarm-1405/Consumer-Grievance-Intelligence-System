"""Local-only, privacy-safe dataset profiling script.

Current phase: Phase 3 — Local Data Profiling Only.

STRICT PRIVACY & SECURITY GUARANTEES:
- Runs 100% locally with zero network access or external uploads.
- NEVER prints raw rows, head/tail records, or arbitrary sample values.
- NEVER writes profiling reports, JSON summaries, or derived statistics to disk.
- NEVER modifies, copies, drops, imputes, or deletes input data.
- NEVER assumes official hackathon dataset column names. Domain-specific checks
  (identifier, timestamp, target/label, non-negative, categorical, ordering,
  and leakage indicators) run ONLY when explicitly configured inside
  ``config.yaml`` under ``schema_mapping``.

Usage examples:
    python scripts/data_profile.py --input data/real/<file>
    python scripts/data_profile.py --input data/real/<file> --format csv
    python scripts/data_profile.py --input data/synthetic/dt_observations.parquet --config config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

SUPPORTED_FORMATS: tuple[str, ...] = ("csv", "parquet", "excel")
EXTENSION_TO_FORMAT: dict[str, str] = {
    ".csv": "csv",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".xlsx": "excel",
}

# Expected mapping category keys for future official Data Guide configuration.
# These are abstract role names ONLY — NOT assumed dataset column names.
MAPPING_CATEGORIES: tuple[str, ...] = (
    "transformer_id",
    "observation_timestamp",
    "load",
    "rated_load",
    "temperature",
    "voltage",
    "oil_test_fields",
    "fault_events",
    "repair_events",
    "failure_label",
)

# Categories whose explicitly mapped numeric fields are checked for negatives
# when configured via schema_mapping (never assumed for arbitrary columns).
DEFAULT_NON_NEGATIVE_CATEGORIES: tuple[str, ...] = (
    "load",
    "rated_load",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run a local-only, privacy-safe profiling report on a CSV, Parquet, "
            "or Excel (.xlsx) dataset. Never prints raw rows or writes output files."
        )
    )
    parser.add_argument(
        "--input",
        dest="input_path",
        type=str,
        default=None,
        help="Path to the local input dataset file (CSV, Parquet, or .xlsx).",
    )
    parser.add_argument(
        "--format",
        dest="file_format",
        type=str,
        choices=SUPPORTED_FORMATS,
        default=None,
        help="Optional explicit input format override (csv, parquet, or excel).",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default="config.yaml",
        help="Path to project configuration YAML (default: config.yaml).",
    )
    return parser.parse_args(argv)


def load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate basic YAML configuration without modifying it."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    if not config_path.is_file():
        raise ValueError(f"Configuration path is not a file: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Configuration file root must be a YAML mapping.")
    return data


def detect_format(input_path: Path, explicit_format: str | None) -> str:
    """Determine file format from explicit flag or file extension."""
    if explicit_format is not None:
        return explicit_format.lower()
    suffix = input_path.suffix.lower()
    fmt = EXTENSION_TO_FORMAT.get(suffix)
    if fmt is None:
        supported = ", ".join(sorted(EXTENSION_TO_FORMAT.keys()))
        raise ValueError(
            f"Unsupported file format for '{input_path.name}' "
            f"(extension '{suffix or '<none>'}'). Supported extensions: {supported}. "
            "You may also specify --format csv|parquet|excel."
        )
    return fmt


def read_dataset(input_path: Path, file_format: str) -> pd.DataFrame:
    """Read a local dataset file without modifying it."""
    if file_format == "csv":
        return pd.read_csv(input_path)
    if file_format == "parquet":
        return pd.read_parquet(input_path)
    if file_format == "excel":
        try:
            return pd.read_excel(input_path, engine="openpyxl")
        except ImportError as exc:
            raise ImportError(
                "Reading Excel (.xlsx) files requires the 'openpyxl' package, "
                "which is not installed in the current Python environment."
            ) from exc
    raise ValueError(
        f"Unsupported format '{file_format}'. Allowed: {', '.join(SUPPORTED_FORMATS)}."
    )


def _as_column_list(value: Any) -> list[str]:
    """Normalize a schema_mapping entry (string or list of strings) to a list."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(item) for item in value if isinstance(item, str) and item.strip()]
    return []


def _extract_non_negative_columns(schema_mapping: dict[str, Any]) -> list[str]:
    """Extract explicitly configured non-negative column names."""
    cols: list[str] = []
    cols.extend(_as_column_list(schema_mapping.get("non_negative_fields")))
    for category in DEFAULT_NON_NEGATIVE_CATEGORIES:
        cols.extend(_as_column_list(schema_mapping.get(category)))
    return list(dict.fromkeys(cols))


def _extract_categorical_expectations(schema_mapping: dict[str, Any]) -> dict[str, list[str]]:
    """Extract optional explicit expected category sets from schema_mapping.

    Expected optional format in config.yaml (only when populated by user):
        schema_mapping:
          expected_categories:
            <source_col>: [<allowed_value_1>, <allowed_value_2>]
    """
    raw = schema_mapping.get("expected_categories")
    if not isinstance(raw, dict):
        return {}
    result: dict[str, list[str]] = {}
    for col, allowed in raw.items():
        if isinstance(col, str) and isinstance(allowed, list) and allowed:
            result[col] = [str(v) for v in allowed]
    return result


def _is_datetime_series(series: pd.Series) -> bool:
    """Return True if a series already has a datetime dtype."""
    return pd.api.types.is_datetime64_any_dtype(series)


def _format_pct(count: int, total: int) -> str:
    """Format a percentage safely when total may be zero."""
    if total == 0:
        return "0.00%"
    return f"{(count / total) * 100.0:.2f}%"


def _safe_nunique(series: pd.Series) -> str:
    """Compute non-null unique count safely for any dtype."""
    try:
        return str(int(series.nunique(dropna=True)))
    except TypeError:
        # Unhashable entries (e.g., lists/dicts inside a column)
        return "N/A (unhashable)"


def _candidate_identifier_columns(df: pd.DataFrame) -> list[str]:
    """Flag purely statistical high-cardinality columns (no name guessing)."""
    n_rows = len(df)
    if n_rows == 0:
        return []
    candidates: list[str] = []
    for col in df.columns:
        series = df[col]
        # Skip floats and booleans as statistical ID candidates
        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_float_dtype(series):
            continue
        non_null = int(series.notna().sum())
        if non_null == 0:
            continue
        try:
            nunique = int(series.nunique(dropna=True))
        except TypeError:
            continue
        if nunique == non_null:
            candidates.append(str(col))
    return candidates


def profile_dataframe(
    df: pd.DataFrame,
    input_path: Path,
    file_format: str,
    schema_mapping: dict[str, Any],
) -> None:
    """Print an aggregate-only profiling report to stdout. Never prints raw values."""
    n_rows, n_cols = df.shape
    duplicate_rows = int(df.duplicated().sum()) if n_rows > 0 else 0
    mapping_configured = bool(schema_mapping)

    print("=" * 72)
    print("LOCAL DATA PROFILING REPORT (AGGREGATE METRICS ONLY — NO RAW ROWS)")
    print("=" * 72)
    print(f"File name:         {input_path.name}")
    print(f"Detected format:   {file_format}")
    print(f"Rows:              {n_rows}")
    print(f"Columns:           {n_cols}")
    print(f"Duplicate rows:    {duplicate_rows} ({_format_pct(duplicate_rows, n_rows)})")
    print(
        f"Schema mapping:    {'CONFIGURED' if mapping_configured else 'NOT CONFIGURED (empty)'}"
    )

    if not mapping_configured:
        print(
            "Note: Official schema mapping is empty in config.yaml. "
            "Domain-specific checks (identifier, timestamp, target/label, "
            "load, temperature, voltage, oil, event, ordering, and leakage "
            "indicators) are DISABLED. No official column names are inferred."
        )

    # Column overview
    print("\n--- Column Summary ---")
    header = (
        f"{'Column':<30} {'Dtype':<18} {'Missing':>10} {'Missing%':>9} {'Unique':>10}"
    )
    print(header)
    print("-" * len(header))
    warnings: list[str] = []

    if duplicate_rows > 0:
        warnings.append(f"Found {duplicate_rows} exact duplicate row(s).")

    for col in df.columns:
        series = df[col]
        missing_cnt = int(series.isna().sum())
        missing_pct_str = _format_pct(missing_cnt, n_rows)
        unique_str = _safe_nunique(series)
        col_label = str(col)
        print(
            f"{col_label:<30} {str(series.dtype):<18} {missing_cnt:>10} "
            f"{missing_pct_str:>9} {unique_str:>10}"
        )
        if n_rows > 0 and missing_cnt == n_rows:
            warnings.append(f"Column '{col_label}' is 100% missing.")
        elif n_rows > 0 and (missing_cnt / n_rows) > 0.30:
            warnings.append(
                f"Column '{col_label}' has high missingness ({missing_pct_str})."
            )

    # Numeric column summary statistics (aggregates only; no sample values)
    numeric_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    print("\n--- Numeric Summary Statistics ---")
    if not numeric_cols:
        print("No numeric columns detected.")
    else:
        num_header = (
            f"{'Column':<26} {'Count':>8} {'Mean':>12} {'Std':>12} "
            f"{'Min':>12} {'Median':>12} {'Max':>12} {'Neg#':>8}"
        )
        print(num_header)
        print("-" * len(num_header))
        for col in numeric_cols:
            s = df[col].dropna()
            cnt = int(len(s))
            if cnt == 0:
                print(f"{str(col):<26} {0:>8} {'N/A':>12} {'N/A':>12} {'N/A':>12} {'N/A':>12} {'N/A':>12} {0:>8}")
                continue
            neg_cnt = int((s < 0).sum())
            mean_v = float(s.mean())
            std_v = float(s.std(ddof=1)) if cnt > 1 else 0.0
            min_v = float(s.min())
            med_v = float(s.median())
            max_v = float(s.max())
            print(
                f"{str(col):<26} {cnt:>8} {mean_v:>12.4f} {std_v:>12.4f} "
                f"{min_v:>12.4f} {med_v:>12.4f} {max_v:>12.4f} {neg_cnt:>8}"
            )
            if not np.isfinite(s.to_numpy(dtype=float)).all():
                warnings.append(
                    f"Numeric column '{col}' contains non-finite value(s) (inf/-inf)."
                )

    # Datetime-typed columns already present (generic; never guessing string columns)
    datetime_cols = [c for c in df.columns if _is_datetime_series(df[c])]
    print("\n--- Date/Datetime Column Validity & Range ---")
    if datetime_cols:
        for col in datetime_cols:
            s = df[col]
            invalid_cnt = int(s.isna().sum())
            valid_s = s.dropna()
            if valid_s.empty:
                print(f"- {col}: 0 valid dates, {invalid_cnt} missing/invalid (NaT)")
            else:
                print(
                    f"- {col}: valid={len(valid_s)}, missing/invalid={invalid_cnt}, "
                    f"min={valid_s.min().date().isoformat()}, "
                    f"max={valid_s.max().date().isoformat()}"
                )
    else:
        print(
            "No native datetime-typed columns detected. String/object date "
            "columns are not guessed unless mapped in config.yaml."
        )

    # Statistical candidate identifier columns (only exact uniqueness, no name guessing)
    print("\n--- Candidate Unique Identifier Columns (Statistical Only) ---")
    id_candidates = _candidate_identifier_columns(df)
    if id_candidates:
        print(
            "Columns with 100% unique non-null values (not assumed to be "
            f"official IDs): {id_candidates}"
        )
    else:
        print("None (no non-float/non-bool column has 100% unique non-null values).")

    # Domain-specific checks ONLY when schema_mapping is explicitly configured
    print("\n--- Domain-Specific Checks (Official Schema Mapping) ---")
    if not mapping_configured:
        print("Disabled: config.yaml schema_mapping is empty.")
        print(
            "Supported future mapping categories (not assumed column names): "
            f"{list(MAPPING_CATEGORIES)}"
        )
    else:
        _run_mapped_domain_checks(df, schema_mapping, warnings)

    # Data quality warnings summary
    print("\n--- Data Quality Warnings ---")
    if not warnings:
        print("No automated warnings triggered.")
    else:
        for w in warnings:
            print(f"- {w}")

    print("\n" + "=" * 72)
    print("END OF LOCAL REPORT — No files written. No raw records printed.")
    print("=" * 72)


def _run_mapped_domain_checks(
    df: pd.DataFrame,
    schema_mapping: dict[str, Any],
    warnings: list[str],
) -> None:
    """Execute domain-specific checks strictly using user-configured mappings."""
    id_cols = _as_column_list(schema_mapping.get("transformer_id"))
    ts_cols = _as_column_list(schema_mapping.get("observation_timestamp"))
    target_cols = _as_column_list(schema_mapping.get("failure_label"))
    non_neg_cols = _extract_non_negative_columns(schema_mapping)
    cat_expectations = _extract_categorical_expectations(schema_mapping)

    print(f"Mapped identifier column(s): {id_cols or 'none'}")
    print(f"Mapped timestamp column(s):  {ts_cols or 'none'}")
    print(f"Mapped target/label col(s):  {target_cols or 'none'}")

    # Check mapped columns exist
    for category, mapped in schema_mapping.items():
        if category == "expected_categories":
            continue
        for col in _as_column_list(mapped):
            if col not in df.columns:
                warnings.append(
                    f"Mapped column '{col}' (category '{category}') is missing from dataset."
                )

    # Timestamp validity & range checks on mapped timestamp columns
    parsed_ts: dict[str, pd.Series] = {}
    for col in ts_cols:
        if col not in df.columns:
            continue
        raw_non_null = int(df[col].notna().sum())
        dt_series = pd.to_datetime(df[col], errors="coerce")
        valid_s = dt_series.dropna()
        invalid_parsed = max(0, raw_non_null - int(len(valid_s)))
        parsed_ts[col] = dt_series
        if valid_s.empty:
            print(f"Timestamp '{col}': 0 valid dates, {invalid_parsed} invalid parse(s).")
            warnings.append(f"Mapped timestamp column '{col}' has no valid dates.")
        else:
            print(
                f"Timestamp '{col}': valid={len(valid_s)}, invalid_parse={invalid_parsed}, "
                f"min={valid_s.min().date().isoformat()}, "
                f"max={valid_s.max().date().isoformat()}"
            )
            if invalid_parsed > 0:
                warnings.append(
                    f"Mapped timestamp column '{col}' contains {invalid_parsed} invalid date value(s)."
                )
            if not id_cols:
                is_ordered = bool(valid_s.is_monotonic_increasing)
                if not is_ordered:
                    warnings.append(
                        f"Mapped timestamp column '{col}' is not monotonically increasing."
                    )

    # Duplicate transformer identifier checks
    for id_col in id_cols:
        if id_col not in df.columns:
            continue
        n_rows = len(df)
        dup_id_cnt = int(df[id_col].duplicated(keep=False).sum())
        if ts_cols:
            valid_ts = [c for c in ts_cols if c in df.columns]
            for ts_col in valid_ts:
                dup_pairs = int(df.duplicated(subset=[id_col, ts_col]).sum())
                if dup_pairs > 0:
                    warnings.append(
                        f"Found {dup_pairs} duplicate ({id_col}, {ts_col}) row(s)."
                    )
                # Ordering check per mapped transformer ID
                tmp = pd.DataFrame({id_col: df[id_col], "_ts": parsed_ts.get(ts_col)})
                tmp = tmp.dropna(subset=[id_col, "_ts"])
                unordered_entities = 0
                for _, grp in tmp.groupby(id_col, sort=False):
                    if not bool(grp["_ts"].is_monotonic_increasing):
                        unordered_entities += 1
                if unordered_entities > 0:
                    warnings.append(
                        f"Timestamp ordering issue in '{ts_col}' for "
                        f"{unordered_entities} entity group(s) of '{id_col}'."
                    )
        else:
            if dup_id_cnt > 0:
                print(
                    f"Identifier '{id_col}': {dup_id_cnt}/{n_rows} rows share a "
                    "repeated identifier (no timestamp column mapped to check uniqueness)."
                )

    # Negative value checks ONLY on explicitly mapped non-negative fields
    for col in non_neg_cols:
        if col not in df.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            neg_cnt = int((df[col].dropna() < 0).sum())
            if neg_cnt > 0:
                warnings.append(
                    f"Explicitly mapped non-negative field '{col}' contains {neg_cnt} negative value(s)."
                )

    # Unexpected categorical values (counts only — never print raw category values)
    for col, allowed_list in cat_expectations.items():
        if col not in df.columns:
            warnings.append(f"Expected-categories column '{col}' is missing from dataset.")
            continue
        non_null_s = df[col].dropna().astype(str)
        allowed_set = set(allowed_list)
        unexpected_mask = ~non_null_s.isin(allowed_set)
        unexpected_rows = int(unexpected_mask.sum())
        if unexpected_rows > 0:
            unexpected_distinct = int(non_null_s[unexpected_mask].nunique())
            warnings.append(
                f"Mapped categorical column '{col}' has {unexpected_rows} row(s) across "
                f"{unexpected_distinct} unexpected distinct value(s)."
            )

    # Missing target labels & leakage indicator checks
    for t_col in target_cols:
        if t_col not in df.columns:
            continue
        missing_lbl = int(df[t_col].isna().sum())
        if missing_lbl > 0:
            warnings.append(
                f"Mapped target/label column '{t_col}' has {missing_lbl} missing value(s)."
            )
        # Check for exact-match or near-perfect linear leakage indicators
        t_valid = df[t_col]
        if t_valid.notna().any():
            t_is_num = pd.api.types.is_numeric_dtype(t_valid) and not pd.api.types.is_bool_dtype(t_valid)
            for other_col in df.columns:
                if other_col == t_col or other_col in id_cols or other_col in ts_cols:
                    continue
                if df[other_col].dtype == t_valid.dtype and df[other_col].equals(t_valid):
                    warnings.append(
                        f"Potential target leakage: column '{other_col}' is identical to mapped target '{t_col}'."
                    )
                    continue
                if (
                    t_is_num
                    and pd.api.types.is_numeric_dtype(df[other_col])
                    and not pd.api.types.is_bool_dtype(df[other_col])
                ):
                    pair = df[[t_col, other_col]].dropna()
                    if len(pair) >= 5 and pair[t_col].nunique() > 1 and pair[other_col].nunique() > 1:
                        corr = float(pair[t_col].corr(pair[other_col]))
                        if np.isfinite(corr) and abs(corr) >= 0.99:
                            warnings.append(
                                f"Potential target leakage: numeric column '{other_col}' "
                                f"has near-perfect correlation (|r|={abs(corr):.3f}) with '{t_col}'."
                            )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning an explicit process exit code."""
    args = parse_args(argv)

    if not args.input_path:
        print(
            "No --input path provided.\n"
            "Usage: python scripts/data_profile.py --input PATH "
            "[--format csv|parquet|excel] [--config config.yaml]"
        )
        return 0

    input_path = Path(args.input_path)
    config_path = Path(args.config_path)

    if not input_path.exists():
        print(f"Error: Input dataset not found: {input_path}", file=sys.stderr)
        return 1
    if not input_path.is_file():
        print(f"Error: Input path is not a readable file: {input_path}", file=sys.stderr)
        return 1

    try:
        config = load_config(config_path)
    except Exception as exc:
        print(f"Error: Could not load configuration '{config_path}': {exc}", file=sys.stderr)
        return 1

    raw_mapping = config.get("schema_mapping")
    schema_mapping = raw_mapping if isinstance(raw_mapping, dict) else {}

    try:
        file_format = detect_format(input_path, args.file_format)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        df = read_dataset(input_path, file_format)
    except ImportError as exc:
        print(f"Error: Missing dependency — {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: Could not read file '{input_path}' as {file_format}: {exc}", file=sys.stderr)
        return 1

    profile_dataframe(
        df=df,
        input_path=input_path,
        file_format=file_format,
        schema_mapping=schema_mapping,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

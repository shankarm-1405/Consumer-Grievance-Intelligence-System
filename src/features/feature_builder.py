"""Leakage-safe historical feature builder for weekly DT predictions.

Every feature computed for prediction date ``T`` uses observations and events
available STRICTLY BEFORE ``T`` using the half-open interval ``[T - W, T)``
(where ``W`` is 7, 30, or 90 days) or ``(-inf, T)`` for cumulative recency
metrics (latest oil test, days since last repair, history span).

Safeguards:
- Never accepts target labels.
- Never uses ``FAILURE`` events as input features (explicitly filtered out as
  defense-in-depth even if a combined event table is passed).
- Never backfills using future observations.
- Never imputes missing values (training-only imputation lives in
  ``src/preprocessing/preprocessor.py``).
- Handles duplicate timestamps deterministically (mean aggregation for numeric
  fields) and records duplicate counts inside ``dup_obs_timestamps_90d``.
- Normalizes timezone-aware and naive timestamps explicitly to UTC-naive dates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.preprocessing.schema_adapter import (
    CanonicalSchema,
    normalize_timestamp_series,
    validate_events_table,
    validate_observations_table,
)

DEFAULT_WINDOWS_DAYS: tuple[int, ...] = (7, 30, 90)
WEEKLY_FREQ_DAYS: int = 7

# Data-quality flag thresholds (aligned with Phase 2 synthetic definitions)
MIN_HISTORY_DAYS: int = 30
MAX_STALE_DAYS: int = 14
MAX_MISSING_FRACTION_30D: float = 0.35


@dataclass(frozen=True)
class FeatureBuildResult:
    """Built feature table and non-sensitive audit metadata."""

    features: pd.DataFrame
    prediction_dates: tuple[str, ...]
    duplicate_obs_rows_collapsed: int
    invalid_obs_timestamps: int
    invalid_event_timestamps: int
    failure_events_excluded: int


def _linear_slope_per_day(dates: pd.Series, values: pd.Series) -> float:
    """Return OLS linear slope (units per day) or NaN if < 2 valid points."""
    mask = values.notna() & dates.notna()
    if int(mask.sum()) < 2:
        return float("nan")
    x = (dates[mask] - dates[mask].min()).dt.total_seconds().to_numpy(dtype=float) / 86400.0
    y = values[mask].to_numpy(dtype=float)
    x_centered = x - x.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom <= 0.0:
        return float("nan")
    return float(np.dot(x_centered, y - y.mean()) / denom)


def generate_weekly_prediction_dates(
    min_obs_date: pd.Timestamp,
    max_obs_date: pd.Timestamp,
    max_window_days: int = 90,
    freq_days: int = WEEKLY_FREQ_DAYS,
) -> list[pd.Timestamp]:
    """Generate deterministic weekly prediction dates ``T``.

    Starts at ``min_obs_date + max_window_days`` so the first prediction date
    has a full lookback window available strictly before ``T``.
    """
    start = min_obs_date.normalize() + pd.Timedelta(days=max_window_days)
    end = max_obs_date.normalize()
    if start > end:
        return []
    dates: list[pd.Timestamp] = []
    current = start
    while current <= end:
        dates.append(current)
        current = current + pd.Timedelta(days=freq_days)
    return dates


def _deduplicate_observations(
    obs_df: pd.DataFrame,
    schema: CanonicalSchema,
) -> tuple[pd.DataFrame, int, int]:
    """Normalize timestamps and collapse duplicate (dt_ref, obs_dt) rows."""
    id_col = schema.transformer_id
    ts_col = schema.observation_timestamp

    work = obs_df.copy()
    parsed_ts, invalid_ts = normalize_timestamp_series(
        work[ts_col], context="Observations timestamp"
    )
    work["_obs_dt"] = parsed_ts.dt.normalize()
    work = work.dropna(subset=[id_col, "_obs_dt"])

    # Sort deterministically before duplicate detection
    work = work.sort_values([id_col, "_obs_dt"], kind="mergesort")
    dup_flag = work.duplicated(subset=[id_col, "_obs_dt"], keep=False)
    dup_row_count = int(dup_flag.sum())

    if dup_row_count == 0:
        work["_dup_count"] = 0
        return work.reset_index(drop=True), 0, invalid_ts

    # Track duplicate counts per (dt_ref, obs_dt) and average numeric columns only
    numeric_cols: list[str] = []
    for opt in (schema.load, schema.rated_load, schema.voltage):
        if opt is not None and opt not in numeric_cols:
            numeric_cols.append(opt)
    for col in schema.temperature:
        if col not in numeric_cols:
            numeric_cols.append(col)
    for col in schema.oil_test_fields:
        if col not in numeric_cols:
            numeric_cols.append(col)

    agg_spec: dict[str, str] = {col: "mean" for col in numeric_cols if col in work.columns}
    group_sizes = work.groupby([id_col, "_obs_dt"], sort=True).size().rename("_group_size")
    dedup = work.groupby([id_col, "_obs_dt"], sort=True, as_index=False).agg(agg_spec)
    dedup["_dup_count"] = (group_sizes.to_numpy() - 1).astype(int)
    collapsed = int(len(work) - len(dedup))
    return dedup.reset_index(drop=True), collapsed, invalid_ts


def _prepare_non_failure_events(
    events_df: pd.DataFrame | None,
    schema: CanonicalSchema,
) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Extract strictly fault and repair events; explicitly exclude FAILURE records."""
    empty_df = pd.DataFrame(columns=[schema.transformer_id, "_ev_dt"])
    if events_df is None or events_df.empty:
        return empty_df, empty_df, 0, 0

    validate_events_table(events_df, schema)
    assert schema.event_timestamp is not None and schema.event_type is not None

    work = events_df.copy()
    failure_excluded = 0
    if schema.failure_event_label is not None:
        is_failure = work[schema.event_type] == schema.failure_event_label
        failure_excluded = int(is_failure.sum())
        work = work[~is_failure].copy()

    if work.empty:
        return empty_df, empty_df, 0, failure_excluded

    ev_ts, invalid_ev_ts = normalize_timestamp_series(
        work[schema.event_timestamp], context="Events timestamp"
    )
    work["_ev_dt"] = ev_ts.dt.normalize()
    work = work.dropna(subset=[schema.transformer_id, "_ev_dt"])

    if schema.fault_event_label is not None:
        faults_df = work[work[schema.event_type] == schema.fault_event_label][
            [schema.transformer_id, "_ev_dt"]
        ].sort_values([schema.transformer_id, "_ev_dt"], kind="mergesort")
    else:
        faults_df = empty_df.copy()

    if schema.repair_event_label is not None:
        repairs_df = work[work[schema.event_type] == schema.repair_event_label][
            [schema.transformer_id, "_ev_dt"]
        ].sort_values([schema.transformer_id, "_ev_dt"], kind="mergesort")
    else:
        repairs_df = empty_df.copy()

    return faults_df, repairs_df, invalid_ev_ts, failure_excluded


def build_features(
    observations_df: pd.DataFrame,
    schema: CanonicalSchema,
    events_df: pd.DataFrame | None = None,
    prediction_dates: Sequence[pd.Timestamp | str] | None = None,
    windows_days: Sequence[int] = DEFAULT_WINDOWS_DAYS,
) -> FeatureBuildResult:
    """Build weekly leakage-safe historical feature rows for each transformer.

    Every feature at prediction date ``T`` inspects strictly ``obs_dt < T``
    (and ``event_dt < T``). No target labels or failure records are used.
    """
    validate_observations_table(observations_df, schema)
    sorted_windows = tuple(sorted(set(int(w) for w in windows_days)))
    if not sorted_windows or any(w <= 0 for w in sorted_windows):
        raise ValueError("windows_days must contain positive integers.")
    max_window = max(sorted_windows)

    obs, collapsed_dups, invalid_obs_ts = _deduplicate_observations(
        observations_df, schema
    )
    if obs.empty:
        raise ValueError("No valid observations remain after timestamp normalization.")

    faults_df, repairs_df, invalid_ev_ts, failure_excluded = _prepare_non_failure_events(
        events_df, schema
    )

    id_col = schema.transformer_id
    if prediction_dates is None:
        pred_dts = generate_weekly_prediction_dates(
            min_obs_date=obs["_obs_dt"].min(),
            max_obs_date=obs["_obs_dt"].max(),
            max_window_days=max_window,
            freq_days=WEEKLY_FREQ_DAYS,
        )
    else:
        pred_dts = sorted(pd.Timestamp(d).normalize() for d in prediction_dates)

    if not pred_dts:
        raise ValueError(
            "Dataset timeline is too short to generate any weekly prediction date "
            f"with a {max_window}-day prior lookback window."
        )

    dt_refs = sorted(str(x) for x in obs[id_col].unique())
    obs_by_dt = {str(k): grp for k, grp in obs.groupby(id_col, sort=False)}
    faults_by_dt = {
        str(k): grp for k, grp in faults_df.groupby(id_col, sort=False)
    } if not faults_df.empty else {}
    repairs_by_dt = {
        str(k): grp for k, grp in repairs_df.groupby(id_col, sort=False)
    } if not repairs_df.empty else {}

    # Core measurement columns for data-coverage/staleness checks
    core_cols: list[str] = []
    if schema.load is not None:
        core_cols.append(schema.load)
    if schema.temperature:
        core_cols.append(schema.temperature[0])

    rows: list[dict[str, Any]] = []
    for dt_ref in dt_refs:
        dt_obs_all = obs_by_dt[dt_ref]
        dt_faults_all = faults_by_dt.get(dt_ref)
        dt_repairs_all = repairs_by_dt.get(dt_ref)

        for pred_dt in pred_dts:
            # STRICT half-open cut: strictly BEFORE prediction date T (no same-day/future!)
            hist_obs = dt_obs_all[dt_obs_all["_obs_dt"] < pred_dt]

            rec: dict[str, Any] = {
                "dt_ref": dt_ref,
                "prediction_date": pred_dt.strftime("%Y-%m-%d"),
            }

            # History span & staleness (strictly prior to T)
            if hist_obs.empty:
                history_span_days = 0
                valid_hist = hist_obs
                days_since_last_valid = float("nan")
            else:
                history_span_days = int((pred_dt - hist_obs["_obs_dt"].min()).days)
                valid_hist = (
                    hist_obs.dropna(subset=core_cols) if core_cols else hist_obs
                )
                if valid_hist.empty:
                    days_since_last_valid = float("nan")
                else:
                    days_since_last_valid = float(
                        (pred_dt - valid_hist["_obs_dt"].max()).days
                    )

            # Half-open window slices [T - W, T)
            win_slices: dict[int, pd.DataFrame] = {}
            for w in sorted_windows:
                w_start = pred_dt - pd.Timedelta(days=w)
                win_slices[w] = hist_obs[hist_obs["_obs_dt"] >= w_start]

            # Duplicate timestamp count inside longest window
            max_slice = win_slices[max_window]
            rec["dup_obs_timestamps_90d"] = int(max_slice["_dup_count"].sum()) if not max_slice.empty else 0

            # Data quality coverage over each window
            for w in sorted_windows:
                w_df = win_slices[w]
                valid_w = w_df.dropna(subset=core_cols) if core_cols else w_df
                rec[f"obs_coverage_{w}d"] = round(float(len(valid_w) / float(w)), 4)

            missing_frac_30d = 1.0 - rec.get("obs_coverage_30d", 0.0)
            rec["missing_frac_30d"] = round(float(missing_frac_30d), 4)
            rec["days_since_last_valid_obs"] = days_since_last_valid
            rec["history_span_days"] = int(history_span_days)
            rec["missing_data_flag"] = int(missing_frac_30d > MAX_MISSING_FRACTION_30D)
            rec["stale_data_flag"] = int(
                np.isnan(days_since_last_valid) or days_since_last_valid > MAX_STALE_DAYS
            )
            rec["insufficient_history_flag"] = int(history_span_days < MIN_HISTORY_DAYS)

            # LOAD features
            if schema.load is not None:
                load_col = schema.load
                for w in sorted_windows:
                    w_df = win_slices[w]
                    s_load = w_df[load_col].dropna()
                    rec[f"load_mean_{w}d"] = float(s_load.mean()) if not s_load.empty else float("nan")
                    rec[f"load_peak_{w}d"] = float(s_load.max()) if not s_load.empty else float("nan")
                    if schema.rated_load is not None:
                        pair = w_df[[load_col, schema.rated_load]].dropna()
                        pair = pair[pair[schema.rated_load] > 0]
                        if pair.empty:
                            rec[f"load_ratio_mean_{w}d"] = float("nan")
                            rec[f"load_above_rated_frac_{w}d"] = float("nan")
                            rec[f"load_above_rated_days_{w}d"] = float("nan")
                        else:
                            above = pair[load_col] > pair[schema.rated_load]
                            rec[f"load_ratio_mean_{w}d"] = float(
                                (pair[load_col] / pair[schema.rated_load]).mean()
                            )
                            rec[f"load_above_rated_frac_{w}d"] = float(above.mean())
                            rec[f"load_above_rated_days_{w}d"] = float(above.sum())

                w30_df = win_slices.get(30, win_slices[max_window])
                rec["load_trend_30d"] = (
                    _linear_slope_per_day(w30_df["_obs_dt"], w30_df[load_col])
                    if not w30_df.empty
                    else float("nan")
                )

            # TEMPERATURE features (per mapped temperature column)
            for t_col in schema.temperature:
                for w in sorted_windows:
                    s_temp = win_slices[w][t_col].dropna()
                    rec[f"{t_col}_mean_{w}d"] = float(s_temp.mean()) if not s_temp.empty else float("nan")
                    rec[f"{t_col}_peak_{w}d"] = float(s_temp.max()) if not s_temp.empty else float("nan")
                w30_df = win_slices.get(30, win_slices[max_window])
                rec[f"{t_col}_trend_30d"] = (
                    _linear_slope_per_day(w30_df["_obs_dt"], w30_df[t_col])
                    if not w30_df.empty
                    else float("nan")
                )

            # VOLTAGE features
            if schema.voltage is not None:
                v_col = schema.voltage
                for w in sorted_windows:
                    s_volt = win_slices[w][v_col].dropna().abs()
                    rec[f"volt_abs_dev_mean_{w}d"] = float(s_volt.mean()) if not s_volt.empty else float("nan")
                    rec[f"volt_abs_dev_peak_{w}d"] = float(s_volt.max()) if not s_volt.empty else float("nan")

            # OIL-TEST features (latest recorded strictly < T)
            if schema.oil_test_fields:
                oil_cols = list(schema.oil_test_fields)
                oil_hist = hist_obs.dropna(subset=oil_cols, how="all")
                if oil_hist.empty:
                    for o_col in oil_cols:
                        rec[f"{o_col}_latest"] = float("nan")
                    rec["oil_test_age_days"] = float("nan")
                else:
                    latest_oil_dt = oil_hist["_obs_dt"].max()
                    rec["oil_test_age_days"] = float((pred_dt - latest_oil_dt).days)
                    for o_col in oil_cols:
                        non_null_oil = hist_obs.dropna(subset=[o_col])
                        rec[f"{o_col}_latest"] = (
                            float(non_null_oil.iloc[-1][o_col])
                            if not non_null_oil.empty
                            else float("nan")
                        )

            # FAULT event counts over [T - W, T)
            for w in sorted_windows:
                if dt_faults_all is None or dt_faults_all.empty:
                    rec[f"fault_count_{w}d"] = 0
                else:
                    w_start = pred_dt - pd.Timedelta(days=w)
                    mask = (dt_faults_all["_ev_dt"] >= w_start) & (
                        dt_faults_all["_ev_dt"] < pred_dt
                    )
                    rec[f"fault_count_{w}d"] = int(mask.sum())

            # REPAIR recency strictly < T
            if dt_repairs_all is None or dt_repairs_all.empty:
                rec["days_since_last_repair"] = float("nan")
            else:
                past_repairs = dt_repairs_all[dt_repairs_all["_ev_dt"] < pred_dt]
                rec["days_since_last_repair"] = (
                    float((pred_dt - past_repairs["_ev_dt"].max()).days)
                    if not past_repairs.empty
                    else float("nan")
                )

            rows.append(rec)

    features_df = pd.DataFrame(rows)
    return FeatureBuildResult(
        features=features_df,
        prediction_dates=tuple(d.strftime("%Y-%m-%d") for d in pred_dts),
        duplicate_obs_rows_collapsed=collapsed_dups,
        invalid_obs_timestamps=invalid_obs_ts,
        invalid_event_timestamps=invalid_ev_ts,
        failure_events_excluded=failure_excluded,
    )

"""Leakage-safe forward 30-day failure label construction.

Strictly separated from feature engineering (``feature_builder.py``).
- Synthetic mode: computes binary label ``1`` iff an artificial ``FAILURE``
  event occurs in ``(prediction_date, prediction_date + horizon_days]``.
  Excludes prediction rows whose full horizon extends past
  ``max_observation_date``.
- Real mode: disabled unless an official confirmed target label exists in
  ``config.yaml`` ``schema_mapping``. Never infers that absence of a recorded
  failure means no failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.preprocessing.schema_adapter import (
    CanonicalSchema,
    SchemaAdapterError,
    normalize_timestamp_series,
    validate_events_table,
)


class LabelBuilderError(ValueError):
    """Raised when label construction cannot proceed safely."""


@dataclass(frozen=True)
class LabelBuildResult:
    """Separate label table and audit metadata."""

    labels: pd.DataFrame
    excluded_incomplete_horizon: int
    positive_count: int
    negative_count: int
    max_observation_date: str


def build_synthetic_labels(
    prediction_keys: pd.DataFrame,
    events_df: pd.DataFrame,
    schema: CanonicalSchema,
    max_observation_date: pd.Timestamp | str,
    horizon_days: int = 30,
) -> LabelBuildResult:
    """Construct binary 30-day forward failure labels for synthetic data only.

    Args:
        prediction_keys: DataFrame containing ``dt_ref`` and ``prediction_date``.
        events_df: Synthetic events table containing ``FAILURE`` records.
        schema: Internal synthetic schema (must have ``is_synthetic=True``).
        max_observation_date: Latest date observed in the synthetic timeline.
        horizon_days: Forward observation horizon in calendar days (default 30).

    Returns:
        ``LabelBuildResult`` containing labels for complete horizons only.
    """
    if not schema.is_synthetic:
        raise LabelBuilderError(
            "build_synthetic_labels() is restricted to synthetic schemas only."
        )
    if horizon_days <= 0:
        raise LabelBuilderError("horizon_days must be a positive integer.")
    if "dt_ref" not in prediction_keys.columns or "prediction_date" not in prediction_keys.columns:
        raise LabelBuilderError(
            "prediction_keys must contain 'dt_ref' and 'prediction_date'."
        )

    validate_events_table(events_df, schema)
    assert schema.event_timestamp is not None
    assert schema.event_type is not None
    assert schema.failure_event_label is not None

    max_obs_dt = pd.Timestamp(max_observation_date).normalize()

    # Extract synthetic FAILURE event timestamps only
    fail_df = events_df[events_df[schema.event_type] == schema.failure_event_label].copy()
    failure_dates_by_dt: dict[str, list[pd.Timestamp]] = {}
    if not fail_df.empty:
        ev_ts, _ = normalize_timestamp_series(
            fail_df[schema.event_timestamp],
            context="Synthetic failure events",
        )
        fail_df["_ev_dt"] = ev_ts
        fail_df = fail_df.dropna(subset=["_ev_dt"])
        for dt_ref, grp in fail_df.groupby(schema.transformer_id):
            failure_dates_by_dt[str(dt_ref)] = sorted(grp["_ev_dt"].tolist())

    rows: list[dict[str, Any]] = []
    excluded_incomplete = 0

    keys = prediction_keys[["dt_ref", "prediction_date"]].copy()
    keys["_pred_dt"], _ = normalize_timestamp_series(
        keys["prediction_date"], context="Label prediction_date"
    )
    keys = keys.sort_values(["dt_ref", "_pred_dt"], kind="mergesort")

    for _, row in keys.iterrows():
        pred_dt = row["_pred_dt"]
        if pd.isna(pred_dt):
            raise LabelBuilderError("prediction_keys contains an invalid prediction_date.")
        horizon_end = pred_dt + pd.Timedelta(days=horizon_days)

        # Exclude rows without a complete 30-day forward observation horizon
        if horizon_end > max_obs_dt:
            excluded_incomplete += 1
            continue

        dt_ref = str(row["dt_ref"])
        fail_dates = failure_dates_by_dt.get(dt_ref, [])
        # Strictly future half-open horizon: (T, T + horizon_days]
        label = int(any(pred_dt < fd <= horizon_end for fd in fail_dates))
        rows.append(
            {
                "dt_ref": dt_ref,
                "prediction_date": pred_dt.strftime("%Y-%m-%d"),
                "failure_within_30d": label,
                "horizon_end_date": horizon_end.strftime("%Y-%m-%d"),
            }
        )

    labels_df = pd.DataFrame(
        rows,
        columns=["dt_ref", "prediction_date", "failure_within_30d", "horizon_end_date"],
    )
    pos_cnt = int((labels_df["failure_within_30d"] == 1).sum()) if not labels_df.empty else 0
    neg_cnt = int((labels_df["failure_within_30d"] == 0).sum()) if not labels_df.empty else 0

    return LabelBuildResult(
        labels=labels_df,
        excluded_incomplete_horizon=excluded_incomplete,
        positive_count=pos_cnt,
        negative_count=neg_cnt,
        max_observation_date=max_obs_dt.strftime("%Y-%m-%d"),
    )


def build_real_labels(schema: CanonicalSchema) -> None:
    """Placeholder gate for real-data labels — disabled without confirmed Data Guide."""
    if schema.is_synthetic:
        raise SchemaAdapterError("build_real_labels() requires a non-synthetic schema.")
    if not schema.target_label:
        raise LabelBuilderError(
            "Real-data label construction is disabled: no official 'target_label' "
            "is configured in config.yaml schema_mapping. Absence of a recorded "
            "failure must NEVER be inferred as a negative label."
        )
    raise NotImplementedError(
        "Official real-data label extraction is deferred until the official "
        "Data Guide is reviewed locally and label semantics are confirmed."
    )

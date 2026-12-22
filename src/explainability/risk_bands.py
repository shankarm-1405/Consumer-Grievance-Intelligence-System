"""Configuration-driven risk-band classification and data-quality guardrails.

Four supported risk bands:
- ``HIGH``: data-sufficient prediction with ``risk_score >= high_min_probability``
- ``MEDIUM``: data-sufficient prediction with ``medium_min_probability <= risk_score < high_min_probability``
- ``LOW``: data-sufficient prediction with ``risk_score < medium_min_probability``
- ``INSUFFICIENT DATA``: missing, stale, short-history, missing required feature,
  or invalid/non-finite/out-of-range risk score.

Critical safety invariants:
- Missing or stale data is NEVER classified as ``LOW``.
- Unavailable predictions receive ``risk_score = NaN`` (never disguised as ``0.0``).
- Data-quality flags are never silently ignored.
- Thresholds come strictly from ``config.yaml`` (validation-selected or
  explicitly configured), never tuned on protected test data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

HIGH = "HIGH"
MEDIUM = "MEDIUM"
LOW = "LOW"
INSUFFICIENT_DATA = "INSUFFICIENT DATA"


@dataclass(frozen=True)
class RiskBandConfig:
    """Risk-band and data-quality thresholds loaded from ``config.yaml``."""

    high_min_probability: float
    medium_min_probability: float
    min_history_days: int | None
    max_missing_fraction: float | None
    max_data_age_days: int | None


@dataclass(frozen=True)
class RiskClassificationResult:
    """Classified risk scores, bands, and data-quality flags."""

    risk_scores: pd.Series
    risk_bands: pd.Series
    data_flags: pd.Series
    flag_messages: pd.Series


def load_risk_band_config(config: dict[str, Any]) -> RiskBandConfig:
    """Load and validate risk-band thresholds from parsed ``config.yaml``."""
    rb = config.get("risk_bands") or {}
    thr = rb.get("thresholds") or {}

    high_thr = thr.get("high_min_probability")
    med_thr = thr.get("medium_min_probability")
    if high_thr is None or med_thr is None:
        raise ValueError(
            "config.yaml risk_bands.thresholds must configure both "
            "'high_min_probability' and 'medium_min_probability'."
        )
    high_f = float(high_thr)
    med_f = float(med_thr)
    if not (0.0 <= med_f < high_f <= 1.0):
        raise ValueError(
            f"Invalid risk-band thresholds: require 0 <= medium ({med_f}) "
            f"< high ({high_f}) <= 1."
        )

    min_hist = thr.get("min_history_days")
    max_miss = thr.get("max_missing_fraction")
    max_age = thr.get("max_data_age_days")

    return RiskBandConfig(
        high_min_probability=high_f,
        medium_min_probability=med_f,
        min_history_days=int(min_hist) if min_hist is not None else None,
        max_missing_fraction=float(max_miss) if max_miss is not None else None,
        max_data_age_days=int(max_age) if max_age is not None else None,
    )


def classify_risk_bands(
    raw_features: pd.DataFrame,
    raw_scores: np.ndarray | pd.Series,
    cfg: RiskBandConfig,
    *,
    required_features: tuple[str, ...] = (),
) -> RiskClassificationResult:
    """Classify rows into HIGH / MEDIUM / LOW / INSUFFICIENT DATA safely.

    Never converts missing scores to ``0.0`` and never assigns ``LOW`` to any
    row with missing, stale, short-history, or invalid prediction scores.
    """
    n_rows = len(raw_features)
    score_arr = np.asarray(raw_scores, dtype=float)
    if len(score_arr) != n_rows:
        raise ValueError(
            f"Length mismatch: raw_features has {n_rows} rows, raw_scores has {len(score_arr)}."
        )

    missing_req = [c for c in required_features if c not in raw_features.columns]

    out_scores: list[float] = []
    out_bands: list[str] = []
    out_flags: list[str] = []
    out_msgs: list[str] = []

    has_hist = "history_span_days" in raw_features.columns
    has_miss_frac = "missing_frac_30d" in raw_features.columns
    has_miss_flag = "missing_data_flag" in raw_features.columns
    has_stale_flag = "stale_data_flag" in raw_features.columns
    has_short_flag = "insufficient_history_flag" in raw_features.columns
    has_age = "days_since_last_valid_obs" in raw_features.columns

    for i in range(n_rows):
        row = raw_features.iloc[i]
        raw_s = float(score_arr[i]) if i < len(score_arr) else float("nan")

        # 1. Missing required feature schema columns
        if missing_req:
            out_scores.append(float("nan"))
            out_bands.append(INSUFFICIENT_DATA)
            out_flags.append("MISSING_REQUIRED_FEATURES")
            out_msgs.append(
                f"Unavailable: missing required feature column(s): {', '.join(missing_req)}"
            )
            continue

        # 2. Short history check (flag or configurable min_history_days)
        short_by_flag = has_short_flag and (
            pd.isna(row["insufficient_history_flag"])
            or int(row["insufficient_history_flag"]) == 1
        )
        short_by_cfg = (
            cfg.min_history_days is not None
            and has_hist
            and (
                pd.isna(row["history_span_days"])
                or float(row["history_span_days"]) < cfg.min_history_days
            )
        )
        if short_by_flag or short_by_cfg:
            out_scores.append(float("nan"))
            out_bands.append(INSUFFICIENT_DATA)
            out_flags.append("SHORT_HISTORY")
            hist_val = row["history_span_days"] if has_hist else None
            if hist_val is not None and not pd.isna(hist_val):
                out_msgs.append(
                    f"Insufficient history: only {int(float(hist_val))}d prior to prediction date"
                )
            else:
                out_msgs.append("Insufficient history: operating history length unavailable")
            continue

        # 3. Data freshness / stale check (ONLY when age/stale field actually exists!)
        stale_by_flag = has_stale_flag and (
            pd.isna(row["stale_data_flag"]) or int(row["stale_data_flag"]) == 1
        )
        stale_by_cfg = (
            cfg.max_data_age_days is not None
            and has_age
            and (
                pd.isna(row["days_since_last_valid_obs"])
                or float(row["days_since_last_valid_obs"]) > cfg.max_data_age_days
            )
        )
        if stale_by_flag or stale_by_cfg:
            out_scores.append(float("nan"))
            out_bands.append(INSUFFICIENT_DATA)
            out_flags.append("STALE_DATA")
            age_val = row["days_since_last_valid_obs"] if has_age else None
            if age_val is not None and not pd.isna(age_val):
                out_msgs.append(
                    f"Stale telemetry: {int(float(age_val))}d since last valid observation"
                )
            else:
                out_msgs.append("Stale telemetry: observation freshness unavailable")
            continue

        # 4. Missing data check (flag or configurable max_missing_fraction)
        miss_by_flag = has_miss_flag and (
            pd.isna(row["missing_data_flag"]) or int(row["missing_data_flag"]) == 1
        )
        miss_by_cfg = (
            cfg.max_missing_fraction is not None
            and has_miss_frac
            and (
                pd.isna(row["missing_frac_30d"])
                or float(row["missing_frac_30d"]) > cfg.max_missing_fraction
            )
        )
        if miss_by_flag or miss_by_cfg:
            out_scores.append(float("nan"))
            out_bands.append(INSUFFICIENT_DATA)
            out_flags.append("MISSING_DATA")
            mf_val = row["missing_frac_30d"] if has_miss_frac else None
            if mf_val is not None and not pd.isna(mf_val):
                out_msgs.append(
                    f"Incomplete data: {float(mf_val) * 100.0:.0f}% missing in 30d window"
                )
            else:
                out_msgs.append("Incomplete data: required observations missing")
            continue

        # 5. Invalid, non-finite, or out-of-range prediction score
        if not math.isfinite(raw_s) or raw_s < 0.0 or raw_s > 1.0:
            out_scores.append(float("nan"))
            out_bands.append(INSUFFICIENT_DATA)
            out_flags.append("INVALID_SCORE")
            out_msgs.append("Unavailable: model returned missing or out-of-range risk score")
            continue

        # 6. Sufficiently supported prediction -> HIGH / MEDIUM / LOW
        rounded = round(raw_s, 6)
        out_scores.append(rounded)
        out_flags.append("OK")
        out_msgs.append("Data coverage and freshness meet configured thresholds")
        if rounded >= cfg.high_min_probability:
            out_bands.append(HIGH)
        elif rounded >= cfg.medium_min_probability:
            out_bands.append(MEDIUM)
        else:
            out_bands.append(LOW)

    return RiskClassificationResult(
        risk_scores=pd.Series(out_scores, index=raw_features.index, dtype="float64", name="risk_score"),
        risk_bands=pd.Series(out_bands, index=raw_features.index, dtype="object", name="risk_band"),
        data_flags=pd.Series(out_flags, index=raw_features.index, dtype="object", name="data_flag"),
        flag_messages=pd.Series(out_msgs, index=raw_features.index, dtype="object", name="flag_message"),
    )

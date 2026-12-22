"""Transparent rule-based inspection baseline (reference method, NOT ML).

Combines three rules using configuration from ``config.yaml``:
1. Fixed-interval inspection scheduling (uses ``days_since_last_repair`` or
   ``history_span_days`` divided by ``fixed_interval_days``).
2. Overload rule (uses ``load_ratio_mean_30d`` vs ``overload_ratio_threshold``
   and ``load_above_rated_frac_30d`` when present).
3. Oil-temperature warning rule (uses ``oil_temp_c_mean_30d`` vs configured
   ``oil_temp_warning_c`` ONLY when both feature and threshold exist).

Safeguards:
- Missing, stale, or short-history rows are marked ``is_eligible=False`` and
  receive ``risk_score=NaN`` (never classified as LOW risk).
- Unavailable rules are reported explicitly instead of guessing defaults.
- Uses zero future observations or target labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BaselineConfig:
    """Rule thresholds read from ``config.yaml`` (synthetic demo assumptions)."""

    fixed_interval_days: float | None
    overload_ratio_threshold: float | None
    oil_temp_warning_c: float | None
    weight_fixed_interval: float
    weight_overload: float
    weight_oil_temperature: float


@dataclass(frozen=True)
class BaselineResult:
    """Baseline scores, data-eligibility mask, and rule availability audit."""

    scores: pd.Series
    is_eligible: pd.Series
    data_flags: pd.Series
    available_rules: tuple[str, ...]
    unavailable_rules: dict[str, str]


def load_baseline_config(config: dict[str, Any]) -> BaselineConfig:
    """Extract baseline settings from parsed ``config.yaml``."""
    section = config.get("baseline") or {}
    weights = section.get("weights") or {}
    return BaselineConfig(
        fixed_interval_days=(
            float(section["fixed_interval_days"])
            if section.get("fixed_interval_days") is not None
            else None
        ),
        overload_ratio_threshold=(
            float(section["overload_ratio_threshold"])
            if section.get("overload_ratio_threshold") is not None
            else None
        ),
        oil_temp_warning_c=(
            float(section["oil_temp_warning_c"])
            if section.get("oil_temp_warning_c") is not None
            else None
        ),
        weight_fixed_interval=float(weights.get("fixed_interval", 0.30)),
        weight_overload=float(weights.get("overload", 0.40)),
        weight_oil_temperature=float(weights.get("oil_temperature", 0.30)),
    )


def score_baseline(
    raw_features: pd.DataFrame,
    baseline_cfg: BaselineConfig,
) -> BaselineResult:
    """Compute transparent baseline reference scores without fitting."""
    n_rows = len(raw_features)
    available_rules: list[str] = []
    unavailable_rules: dict[str, str] = {}
    active_weights: dict[str, float] = {}
    component_arrays: dict[str, np.ndarray] = {}

    # 1. Fixed-interval scheduling rule
    has_repair_age = "days_since_last_repair" in raw_features.columns
    has_span = "history_span_days" in raw_features.columns
    if baseline_cfg.fixed_interval_days is None or baseline_cfg.fixed_interval_days <= 0:
        unavailable_rules["fixed_interval"] = "fixed_interval_days not configured."
    elif not (has_repair_age or has_span):
        unavailable_rules["fixed_interval"] = "Neither days_since_last_repair nor history_span_days available."
    else:
        age = (
            raw_features["days_since_last_repair"].astype(float).to_numpy()
            if has_repair_age
            else np.full(n_rows, np.nan)
        )
        if has_span:
            span = raw_features["history_span_days"].astype(float).to_numpy()
            age = np.where(np.isnan(age), span, age)
        comp = np.clip(age / baseline_cfg.fixed_interval_days, 0.0, 1.0)
        component_arrays["fixed_interval"] = np.where(np.isnan(comp), 0.0, comp)
        active_weights["fixed_interval"] = baseline_cfg.weight_fixed_interval
        available_rules.append("fixed_interval")

    # 2. Overload rule
    if baseline_cfg.overload_ratio_threshold is None:
        unavailable_rules["overload"] = "overload_ratio_threshold not configured."
    elif "load_ratio_mean_30d" not in raw_features.columns:
        unavailable_rules["overload"] = "load_ratio_mean_30d feature unavailable."
    else:
        ratio = raw_features["load_ratio_mean_30d"].astype(float).to_numpy()
        thr = baseline_cfg.overload_ratio_threshold
        # Smooth ramp from (thr - 0.30) -> 0.0 up to (thr + 0.25) -> 1.0
        ramp = np.clip((ratio - (thr - 0.30)) / 0.55, 0.0, 1.0)
        if "load_above_rated_frac_30d" in raw_features.columns:
            above = raw_features["load_above_rated_frac_30d"].astype(float).to_numpy()
            above_clean = np.where(np.isnan(above), 0.0, above)
            comp = np.clip(0.65 * ramp + 0.35 * above_clean, 0.0, 1.0)
        else:
            comp = ramp
        component_arrays["overload"] = np.where(np.isnan(comp), np.nan, comp)
        active_weights["overload"] = baseline_cfg.weight_overload
        available_rules.append("overload")

    # 3. Oil-temperature warning rule
    if baseline_cfg.oil_temp_warning_c is None:
        unavailable_rules["oil_temperature"] = "oil_temp_warning_c threshold not configured."
    elif "oil_temp_c_mean_30d" not in raw_features.columns:
        unavailable_rules["oil_temperature"] = "oil_temp_c_mean_30d feature unavailable."
    else:
        temp = raw_features["oil_temp_c_mean_30d"].astype(float).to_numpy()
        warn_t = baseline_cfg.oil_temp_warning_c
        # Smooth ramp from (warn_t - 20 C) -> 0.0 up to (warn_t + 15 C) -> 1.0
        comp = np.clip((temp - (warn_t - 20.0)) / 35.0, 0.0, 1.0)
        component_arrays["oil_temperature"] = np.where(np.isnan(comp), np.nan, comp)
        active_weights["oil_temperature"] = baseline_cfg.weight_oil_temperature
        available_rules.append("oil_temperature")

    # Data-quality eligibility: missing/stale/short-history MUST NOT become LOW
    missing_f = (
        raw_features["missing_data_flag"].fillna(1).astype(int).to_numpy()
        if "missing_data_flag" in raw_features.columns
        else np.zeros(n_rows, dtype=int)
    )
    stale_f = (
        raw_features["stale_data_flag"].fillna(1).astype(int).to_numpy()
        if "stale_data_flag" in raw_features.columns
        else np.zeros(n_rows, dtype=int)
    )
    short_f = (
        raw_features["insufficient_history_flag"].fillna(1).astype(int).to_numpy()
        if "insufficient_history_flag" in raw_features.columns
        else np.zeros(n_rows, dtype=int)
    )

    data_flags_list: list[str] = []
    eligible_mask = np.ones(n_rows, dtype=bool)
    for i in range(n_rows):
        if short_f[i] == 1:
            data_flags_list.append("SHORT_HISTORY")
            eligible_mask[i] = False
        elif stale_f[i] == 1:
            data_flags_list.append("STALE_DATA")
            eligible_mask[i] = False
        elif missing_f[i] == 1:
            data_flags_list.append("MISSING_DATA")
            eligible_mask[i] = False
        else:
            data_flags_list.append("OK")

    total_w = sum(active_weights.values())
    scores = np.full(n_rows, np.nan, dtype=float)
    if total_w > 0.0:
        for i in range(n_rows):
            if not eligible_mask[i]:
                continue
            num = 0.0
            den = 0.0
            for rule_name, weight in active_weights.items():
                val = component_arrays[rule_name][i]
                if not np.isnan(val):
                    num += weight * float(val)
                    den += weight
            if den > 0.0:
                scores[i] = round(float(np.clip(num / den, 0.0, 1.0)), 6)
            else:
                eligible_mask[i] = False
                data_flags_list[i] = "MISSING_DATA"

    return BaselineResult(
        scores=pd.Series(scores, index=raw_features.index, name="baseline_score"),
        is_eligible=pd.Series(eligible_mask, index=raw_features.index, name="is_eligible"),
        data_flags=pd.Series(data_flags_list, index=raw_features.index, name="data_flag"),
        available_rules=tuple(available_rules),
        unavailable_rules=unavailable_rules,
    )

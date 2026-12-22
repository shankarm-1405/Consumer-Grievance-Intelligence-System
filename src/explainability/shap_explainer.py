"""Optional SHAP explainability module with honest unavailability handling.

Strict rules:
- Uses ``shap`` ONLY when installed and compatible in the runtime environment.
- NEVER fabricates SHAP values or substitutes unsupported explanations.
- If ``shap`` is missing or fails at runtime, records explainability status as
  ``unavailable`` with the exact error reason and preserves the prediction
  pipeline cleanly.
- Translates ONLY confirmed feature names present in the model matrix into
  plain engineering language, preserving contribution direction (increases vs
  decreases predicted risk) and never claiming causation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

UNAVAILABLE_SHAP_REASON: str = "Explanation unavailable: SHAP not installed or failed"


@dataclass(frozen=True)
class ExplainabilityResult:
    """Per-row plain-language reasons plus honest SHAP execution status."""

    reasons: list[tuple[str, str, str]]
    shap_available: bool
    status: str
    explainer_type: str | None
    shap_version: str | None
    unavailable_reason: str | None


def _base_feature_description(col_name: str) -> str:
    """Map confirmed Phase 4 feature names to plain engineering phrases.

    Falls back to the literal column name if a future feature is unmapped —
    never invents domain meanings for unknown columns.
    """
    if col_name.endswith("__is_missing"):
        base = col_name[: -len("__is_missing")]
        return f"Missingness indicator for {base}"

    m = re.match(r"^load_mean_(\d+)d$", col_name)
    if m:
        return f"Average load over past {m.group(1)}d"
    m = re.match(r"^load_peak_(\d+)d$", col_name)
    if m:
        return f"Peak load over past {m.group(1)}d"
    m = re.match(r"^load_ratio_mean_(\d+)d$", col_name)
    if m:
        return f"Average load-to-rated ratio over past {m.group(1)}d"
    m = re.match(r"^load_above_rated_frac_(\d+)d$", col_name)
    if m:
        return f"Share of readings above rated load ({m.group(1)}d)"
    m = re.match(r"^load_above_rated_days_(\d+)d$", col_name)
    if m:
        return f"Days above rated load ({m.group(1)}d)"
    if col_name == "load_trend_30d":
        return "30-day load trend"

    m = re.match(r"^oil_temp_c_mean_(\d+)d$", col_name)
    if m:
        return f"Average oil temperature over past {m.group(1)}d"
    m = re.match(r"^oil_temp_c_peak_(\d+)d$", col_name)
    if m:
        return f"Peak oil temperature over past {m.group(1)}d"
    if col_name == "oil_temp_c_trend_30d":
        return "30-day oil temperature trend"

    m = re.match(r"^winding_temp_c_mean_(\d+)d$", col_name)
    if m:
        return f"Average winding temperature over past {m.group(1)}d"
    m = re.match(r"^winding_temp_c_peak_(\d+)d$", col_name)
    if m:
        return f"Peak winding temperature over past {m.group(1)}d"
    if col_name == "winding_temp_c_trend_30d":
        return "30-day winding temperature trend"

    m = re.match(r"^volt_abs_dev_mean_(\d+)d$", col_name)
    if m:
        return f"Average voltage deviation over past {m.group(1)}d"
    m = re.match(r"^volt_abs_dev_peak_(\d+)d$", col_name)
    if m:
        return f"Peak voltage deviation over past {m.group(1)}d"

    if col_name == "oil_test_age_days":
        return "Age of most recent oil test"
    if col_name == "oil_bdv_kv_latest":
        return "Latest oil breakdown voltage (BDV) reading"
    if col_name == "oil_moisture_ppm_latest":
        return "Latest oil moisture reading"

    m = re.match(r"^fault_count_(\d+)d$", col_name)
    if m:
        return f"Historical fault count over past {m.group(1)}d"
    if col_name == "days_since_last_repair":
        return "Days since last recorded repair"

    m = re.match(r"^obs_coverage_(\d+)d$", col_name)
    if m:
        return f"Observation coverage over past {m.group(1)}d"
    if col_name == "missing_frac_30d":
        return "Missing observation fraction (30d)"
    if col_name == "days_since_last_valid_obs":
        return "Days since last valid observation"
    if col_name == "history_span_days":
        return "Available historical span"
    if col_name == "dup_obs_timestamps_90d":
        return "Duplicate timestamps in past 90d"
    if col_name == "missing_data_flag":
        return "Missing-data quality flag"
    if col_name == "stale_data_flag":
        return "Stale-data quality flag"
    if col_name == "insufficient_history_flag":
        return "Insufficient-history quality flag"

    return f"Feature '{col_name}'"


def format_shap_contribution(col_name: str, shap_value: float) -> str:
    """Format a single SHAP contribution without implying proven causation."""
    phrase = _base_feature_description(col_name)
    direction = (
        "associated with higher predicted risk"
        if shap_value > 0
        else "associated with lower predicted risk"
    )
    return f"{phrase} ({direction})"


def _extract_positive_class_shap_matrix(shap_values: Any) -> np.ndarray:
    """Normalize SHAP output across versions into 2D ``(n_rows, n_features)``."""
    arr = shap_values.values if hasattr(shap_values, "values") else shap_values
    if isinstance(arr, list):
        # Older SHAP binary classifiers return [class_0_matrix, class_1_matrix]
        arr = arr[1] if len(arr) >= 2 else arr[0]
    np_arr = np.asarray(arr, dtype=float)
    if np_arr.ndim == 3 and np_arr.shape[2] >= 2:
        np_arr = np_arr[:, :, 1]
    if np_arr.ndim != 2:
        raise ValueError(f"Unexpected SHAP array shape: {np_arr.shape}")
    return np_arr


def explain_predictions_with_shap(
    estimator: Any,
    x_background: pd.DataFrame,
    x_explain: pd.DataFrame,
    *,
    is_eligible: np.ndarray,
    flag_messages: pd.Series,
    shap_enabled: bool = True,
    max_reasons: int = 3,
    random_seed: int = 42,
) -> ExplainabilityResult:
    """Compute SHAP top-k plain-language reasons or honestly report unavailable.

    Never fabricates SHAP values or substitutes unsupported heuristics.
    """
    n_rows = len(x_explain)
    max_reasons = max(1, min(3, int(max_reasons)))
    elig_arr = np.asarray(is_eligible, dtype=bool)

    def _unavailable_result(reason_text: str, shap_ver: str | None = None) -> ExplainabilityResult:
        reasons_out: list[tuple[str, str, str]] = []
        for i in range(n_rows):
            if not elig_arr[i]:
                msg = str(flag_messages.iloc[i])
                reasons_out.append(
                    (
                        msg,
                        "Prediction withheld: insufficient data (not classified as LOW)",
                        "Explanation unavailable: insufficient supporting telemetry",
                    )
                )
            else:
                reasons_out.append(
                    (
                        reason_text,
                        "No additional supported feature attribution available",
                        "No additional supported feature attribution available",
                    )
                )
        return ExplainabilityResult(
            reasons=reasons_out,
            shap_available=False,
            status="unavailable",
            explainer_type=None,
            shap_version=shap_ver,
            unavailable_reason=reason_text,
        )

    if not shap_enabled:
        return _unavailable_result(
            "Explanation unavailable: SHAP disabled in config.yaml"
        )

    try:
        import shap  # type: ignore[import-not-found]
    except Exception as exc:
        return _unavailable_result(
            f"Explanation unavailable: SHAP not installed ({type(exc).__name__}: {exc})"
        )

    shap_ver = str(getattr(shap, "__version__", "unknown"))
    feature_names = list(x_explain.columns)

    try:
        # Select appropriate SHAP explainer for the actual fitted estimator type
        est_name = type(estimator).__name__
        if hasattr(estimator, "named_steps") and "clf" in estimator.named_steps:
            # sklearn Pipeline (e.g., StandardScaler + LogisticRegression)
            scaler = estimator.named_steps.get("scaler")
            clf = estimator.named_steps["clf"]
            bg_arr = scaler.transform(x_background) if scaler is not None else x_background.to_numpy(dtype=float)
            ex_arr = scaler.transform(x_explain) if scaler is not None else x_explain.to_numpy(dtype=float)
            explainer = shap.LinearExplainer(clf, bg_arr, seed=random_seed)
            explainer_type = "shap.LinearExplainer"
            raw_shap = explainer.shap_values(ex_arr)
        elif est_name in {
            "LGBMClassifier",
            "HistGradientBoostingClassifier",
            "RandomForestClassifier",
            "GradientBoostingClassifier",
        }:
            explainer = shap.TreeExplainer(estimator)
            explainer_type = "shap.TreeExplainer"
            raw_shap = explainer.shap_values(x_explain.to_numpy(dtype=float))
        else:
            return _unavailable_result(
                f"Explanation unavailable: unsupported estimator type '{est_name}' for SHAP",
                shap_ver=shap_ver,
            )

        shap_matrix = _extract_positive_class_shap_matrix(raw_shap)
        if shap_matrix.shape != (n_rows, len(feature_names)):
            return _unavailable_result(
                f"Explanation unavailable: SHAP shape mismatch {shap_matrix.shape}",
                shap_ver=shap_ver,
            )
    except Exception as exc:
        return _unavailable_result(
            f"Explanation unavailable: SHAP execution failed ({type(exc).__name__}: {exc})",
            shap_ver=shap_ver,
        )

    reasons_out: list[tuple[str, str, str]] = []
    for i in range(n_rows):
        if not elig_arr[i]:
            msg = str(flag_messages.iloc[i])
            reasons_out.append(
                (
                    msg,
                    "Prediction withheld: insufficient data (not classified as LOW)",
                    "Explanation unavailable: insufficient supporting telemetry",
                )
            )
            continue

        row_vals = shap_matrix[i]
        # Rank strictly by absolute SHAP magnitude, breaking ties deterministically by name
        candidates = [
            (abs(float(row_vals[j])), feature_names[j], float(row_vals[j]))
            for j in range(len(feature_names))
            if np.isfinite(row_vals[j]) and abs(float(row_vals[j])) > 1e-12
        ]
        candidates.sort(key=lambda item: (-item[0], item[1]))
        top_texts = [
            format_shap_contribution(col_name, s_val)
            for _, col_name, s_val in candidates[:max_reasons]
        ]
        while len(top_texts) < 3:
            top_texts.append("No additional supported feature contribution")
        reasons_out.append((top_texts[0], top_texts[1], top_texts[2]))

    return ExplainabilityResult(
        reasons=reasons_out,
        shap_available=True,
        status="available",
        explainer_type=explainer_type,
        shap_version=shap_ver,
        unavailable_reason=None,
    )

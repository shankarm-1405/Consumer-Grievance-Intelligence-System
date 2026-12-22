"""Smoke tests for Phase 7 risk bands, data-quality guardrails, and SHAP fallback."""

from __future__ import annotations

import json
import math
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import generate_predictions
from src.explainability.risk_bands import (
    HIGH,
    INSUFFICIENT_DATA,
    LOW,
    MEDIUM,
    RiskBandConfig,
    classify_risk_bands,
)
from src.explainability.shap_explainer import (
    explain_predictions_with_shap,
    format_shap_contribution,
)
from src.output_contract import (
    OUTPUT_COLUMNS,
    OutputContractError,
    validate_output_dataframe,
    validate_output_file,
)


def _sample_cfg() -> RiskBandConfig:
    return RiskBandConfig(
        high_min_probability=0.50,
        medium_min_probability=0.25,
        min_history_days=30,
        max_missing_fraction=0.35,
        max_data_age_days=14,
    )


def test_all_four_risk_bands_and_no_zero_risk_for_insufficient() -> None:
    feats = pd.DataFrame(
        {
            "history_span_days": [90, 90, 90, 90, 90, 10],
            "days_since_last_valid_obs": [1, 1, 1, 1, 20, 1],
            "missing_frac_30d": [0.0, 0.0, 0.0, 0.6, 0.0, 0.0],
            "missing_data_flag": [0, 0, 0, 1, 0, 0],
            "stale_data_flag": [0, 0, 0, 0, 1, 0],
            "insufficient_history_flag": [0, 0, 0, 0, 0, 1],
        }
    )
    scores = np.array([0.80, 0.35, 0.10, 0.05, 0.02, 0.01])
    res = classify_risk_bands(feats, scores, _sample_cfg())

    assert res.risk_bands.tolist() == [
        HIGH,
        MEDIUM,
        LOW,
        INSUFFICIENT_DATA,
        INSUFFICIENT_DATA,
        INSUFFICIENT_DATA,
    ]
    # Unavailable predictions MUST be NaN (never disguised as 0.0 or LOW)
    for idx in (3, 4, 5):
        assert math.isnan(res.risk_scores.iloc[idx])
        assert res.risk_bands.iloc[idx] != LOW


def test_invalid_score_and_missing_required_feature_become_insufficient() -> None:
    feats = pd.DataFrame(
        {
            "history_span_days": [90, 90],
            "days_since_last_valid_obs": [1, 1],
            "missing_frac_30d": [0.0, 0.0],
        }
    )
    res_bad_score = classify_risk_bands(feats, np.array([np.nan, 1.5]), _sample_cfg())
    assert (res_bad_score.risk_bands == INSUFFICIENT_DATA).all()
    assert (res_bad_score.data_flags == "INVALID_SCORE").all()

    res_missing_col = classify_risk_bands(
        feats,
        np.array([0.2, 0.2]),
        _sample_cfg(),
        required_features=("nonexistent_feature",),
    )
    assert (res_missing_col.risk_bands == INSUFFICIENT_DATA).all()
    assert (res_missing_col.data_flags == "MISSING_REQUIRED_FEATURES").all()


def test_output_contract_allows_nan_only_for_insufficient_data() -> None:
    base = pd.DataFrame(
        {
            "dt_ref": ["DT-0001", "DT-0002"],
            "prediction_date": ["2025-07-08", "2025-07-08"],
            "risk_score": [np.nan, 0.15],
            "risk_band": ["INSUFFICIENT DATA", "LOW"],
            "data_flag": ["MISSING_DATA", "OK"],
            "reason_1": ["Incomplete data", "No supported reason"],
            "reason_2": ["Withheld", "No supported reason"],
            "reason_3": ["Unavailable", "No supported reason"],
            "load_trend_json": ['{"dates":["2025-07-07"],"values":[null]}'] * 2,
            "temp_trend_json": ['{"dates":["2025-07-07"],"values":[null]}'] * 2,
        }
    )
    validate_output_dataframe(base)  # Valid!

    bad = base.copy()
    bad.loc[1, "risk_score"] = np.nan  # NaN on LOW must FAIL!
    with pytest.raises(OutputContractError):
        validate_output_dataframe(bad)


def test_shap_unavailable_never_fabricates_values() -> None:
    x = pd.DataFrame({"load_mean_30d": [10.0, 20.0]})
    res = explain_predictions_with_shap(
        estimator=object(),
        x_background=x,
        x_explain=x,
        is_eligible=np.array([True, False]),
        flag_messages=pd.Series(["OK", "Stale telemetry: 20d"]),
        shap_enabled=False,
    )
    assert res.shap_available is False
    assert res.status == "unavailable"
    assert "disabled" in res.reasons[0][0].lower()
    assert "Stale telemetry" in res.reasons[1][0]


def test_plain_language_formatter_preserves_direction() -> None:
    pos = format_shap_contribution("load_mean_30d", 0.42)
    neg = format_shap_contribution("oil_bdv_kv_latest", -0.18)
    assert "higher predicted risk" in pos
    assert "lower predicted risk" in neg
    assert "causes" not in pos.lower() and "causes" not in neg.lower()


def test_real_mode_refuses_empty_mapping() -> None:
    assert generate_predictions.run_real_predictions(PROJECT_ROOT / "config.yaml") == 1
    assert not (PROJECT_ROOT / "outputs" / "real" / "dt_predictions.parquet").exists()


def test_synthetic_phase7_output_contract_and_masking() -> None:
    out_path = PROJECT_ROOT / "outputs" / "synthetic" / "dt_predictions.parquet"
    if not out_path.exists():
        pytest.skip("Run python scripts/generate_predictions.py --mode synthetic first.")
    df = validate_output_file(out_path)
    assert tuple(df.columns) == OUTPUT_COLUMNS
    assert len(df.columns) == 10
    assert all(re.match(r"^DT-\d{4,}$", str(x)) for x in df["dt_ref"])
    non_ok = df[df["data_flag"] != "OK"]
    assert not non_ok.empty
    assert (non_ok["risk_band"] == INSUFFICIENT_DATA).all()
    assert non_ok["risk_score"].isna().all()
    status_path = PROJECT_ROOT / "outputs" / "synthetic" / "explainability_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["is_synthetic"] is True
    assert status["explainability"]["fabricated_explanations"] is False

"""Lightweight Phase 6 smoke tests for evaluation metrics, bootstrap, and gates."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import evaluate
from src.evaluation.metrics import (
    apply_threshold_and_capacity,
    evaluate_predictions_with_bootstrap,
)
from src.output_contract import validate_output_file


def test_metrics_and_bootstrap_reproducible() -> None:
    df = pd.DataFrame(
        {
            "dt_ref": ["DT-0001", "DT-0001", "DT-0002", "DT-0002", "DT-0003", "DT-0003"],
            "prediction_date": [
                "2025-07-08",
                "2025-07-15",
                "2025-07-08",
                "2025-07-15",
                "2025-07-08",
                "2025-07-15",
            ],
            "y_true": [1, 1, 0, 0, 0, 0],
            "score": [0.9, 0.85, 0.7, 0.2, 0.1, 0.05],
            "is_eligible": [True, True, True, True, True, True],
            "alert_flag": [1, 1, 1, 0, 0, 0],
        }
    )
    fail_map = {"DT-0001": [pd.Timestamp("2025-07-22")]}
    r1 = evaluate_predictions_with_bootstrap(df, fail_map, n_bootstrap=50, random_seed=42)
    r2 = evaluate_predictions_with_bootstrap(df, fail_map, n_bootstrap=50, random_seed=42)

    assert r1 == r2
    m = r1["metrics"]
    assert m["recall_30d"] == 1.0
    assert m["precision"] == pytest.approx(2.0 / 3.0, rel=1e-5)
    assert m["false_alarms_per_100_dts"] == pytest.approx(100.0 / 3.0, rel=1e-5)
    assert m["median_warning_lead_time_days"] == 14.0
    assert m["pr_auc"] == 1.0


def test_undefined_metrics_return_none() -> None:
    df = pd.DataFrame(
        {
            "dt_ref": ["DT-0001", "DT-0002"],
            "prediction_date": ["2025-07-08", "2025-07-08"],
            "y_true": [0, 0],
            "score": [0.1, 0.2],
            "is_eligible": [True, True],
            "alert_flag": [0, 0],
        }
    )
    res = evaluate_predictions_with_bootstrap(df, {}, n_bootstrap=20, random_seed=42)
    m = res["metrics"]
    assert m["recall_30d"] is None
    assert m["precision"] is None
    assert m["pr_auc"] is None
    assert m["median_warning_lead_time_days"] is None
    assert m["false_alarms_per_100_dts"] == 0.0


def test_capacity_cap_and_deterministic_tie_break() -> None:
    keys = pd.DataFrame(
        {
            "dt_ref": ["DT-0004", "DT-0002", "DT-0003", "DT-0001"],
            "prediction_date": ["2025-07-08"] * 4,
        }
    )
    scores = np.array([0.8, 0.8, 0.8, 0.8])
    elig = np.array([True, True, True, True])
    alerts, _ = apply_threshold_and_capacity(
        keys, scores, elig, threshold=0.5, weekly_capacity=2
    )
    picked = sorted(keys.loc[alerts == 1, "dt_ref"].tolist())
    assert picked == ["DT-0001", "DT-0002"]


def test_real_mode_refuses_empty_schema_mapping() -> None:
    rc = evaluate.run_real_evaluation(PROJECT_ROOT / "config.yaml")
    assert rc == 1


def test_synthetic_phase6_artifacts_and_phase2_contract() -> None:
    res_path = PROJECT_ROOT / "outputs" / "synthetic" / "results.json"
    if not res_path.exists():
        pytest.skip("Run python evaluate.py --mode synthetic first.")
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    assert payload["is_synthetic"] is True
    assert set(payload["split_names"]) == {"val_seen", "test_seen", "holdout_test"}
    assert set(payload["model_names"]) == {
        "baseline",
        "logistic_regression",
        "gradient_boosted_trees",
    }
    assert not (PROJECT_ROOT / "outputs" / "real" / "results.json").exists()
    validate_output_file(PROJECT_ROOT / "outputs" / "synthetic" / "dt_predictions.parquet")

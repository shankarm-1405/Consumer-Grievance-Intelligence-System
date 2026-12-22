"""Phase 9 comprehensive QA suite: integration, contract, quality, dashboard,
failure-handling, and reproducibility tests (synthetic data only).
"""

from __future__ import annotations

import pathlib
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import evaluate
from scripts import build_features, generate_predictions, train_models
from src.dashboard.actions import (
    ADVISORY_EXPORT_LABEL,
    build_monday_crew_csv,
    save_engineer_decision,
)
from src.dashboard.components import (
    SYNTHETIC_BANNER_TEXT,
    build_data_flag_figure,
    build_risk_band_distribution_figure,
    build_score_histogram_figure,
    build_trend_figure,
    format_risk_score,
    safe_parse_trend_json,
)
from src.dashboard.data_loader import (
    REAL_MODE,
    SYNTHETIC_MODE,
    load_app_config,
    load_predictions_for_mode,
)
from src.evaluation.metrics import evaluate_predictions_with_bootstrap
from src.explainability.risk_bands import (
    HIGH,
    INSUFFICIENT_DATA,
    LOW,
    MEDIUM,
    RiskBandConfig,
    classify_risk_bands,
)
from src.explainability.shap_explainer import explain_predictions_with_shap
from src.output_contract import (
    OUTPUT_COLUMNS,
    OutputContractError,
    validate_output_dataframe,
)
from src.synthetic_generator import (
    RANDOM_SEED,
    generate_synthetic_source_data,
    run_synthetic_pipeline,
)


def _valid_contract_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dt_ref": ["DT-0001", "DT-0002"],
            "prediction_date": ["2025-07-08", "2025-07-08"],
            "risk_score": [0.75, np.nan],
            "risk_band": ["HIGH", "INSUFFICIENT DATA"],
            "data_flag": ["OK", "STALE_DATA"],
            "reason_1": ["Reason A", "Stale telemetry"],
            "reason_2": ["Reason B", "Withheld"],
            "reason_3": ["Reason C", "Unavailable"],
            "load_trend_json": ['{"dates":["2025-07-07"],"values":[120.5]}'] * 2,
            "temp_trend_json": ['{"dates":["2025-07-07"],"values":[64.2]}'] * 2,
        },
        columns=list(OUTPUT_COLUMNS),
    )


# ---------------------------------------------------------------------------
# 1. Isolated End-to-End Integration Workflow
# ---------------------------------------------------------------------------
def test_complete_synthetic_workflow_isolated(tmp_path: pathlib.Path) -> None:
    cfg_text = (PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8")
    tmp_cfg = tmp_path / "config.yaml"
    tmp_cfg.write_text(cfg_text, encoding="utf-8")
    cfg = yaml.safe_load(cfg_text)

    # 1. Synthetic generation
    run_synthetic_pipeline(project_root=tmp_path, seed=RANDOM_SEED, num_transformers=30)

    # 2. Feature engineering + splits + training-only preprocessing
    assert build_features.run_synthetic(tmp_path) == 0

    # 3. Baseline + ML training + validation-only selection + threshold tuning
    assert train_models.run_synthetic(tmp_path, tmp_cfg) == 0

    # 4. Evaluation (fast bootstrap count for unit test runtime)
    res_path = evaluate.run_synthetic_evaluation(
        project_root=tmp_path, config_path=tmp_cfg, n_bootstrap=25
    )
    assert res_path.exists()

    # 5. Risk-band & explanation prediction pipeline (10-column contract)
    assert generate_predictions.run_synthetic_predictions(tmp_path, tmp_cfg) == 0

    # 6. Dashboard loading & contract validation
    load_res = load_predictions_for_mode(SYNTHETIC_MODE, tmp_path, cfg)
    assert load_res.ok is True and load_res.df is not None
    assert tuple(load_res.df.columns) == OUTPUT_COLUMNS
    validate_output_dataframe(load_res.df)

    # 7. Portfolio aggregation figures render without DT IDs
    fig_rb = build_risk_band_distribution_figure(load_res.df)
    fig_df = build_data_flag_figure(load_res.df)
    fig_hist, _ = build_score_histogram_figure(load_res.df)
    assert fig_rb is not None and fig_df is not None
    assert "DT-0001" not in fig_rb.to_json()
    assert "DT-0001" not in fig_df.to_json()
    if fig_hist is not None:
        assert "DT-0001" not in fig_hist.to_json()

    # 8. Monday crew-list export excludes LOW & INSUFFICIENT DATA
    csv_bytes, count = build_monday_crew_csv(load_res.df)
    text = csv_bytes.decode("utf-8")
    assert ADVISORY_EXPORT_LABEL in text or count == 0
    if count > 0:
        assert ",LOW," not in text
        assert ",INSUFFICIENT DATA," not in text


# ---------------------------------------------------------------------------
# 2. Output Contract Strict Validation Tests
# ---------------------------------------------------------------------------
def test_output_contract_rejects_all_invalid_mutations() -> None:
    base = _valid_contract_df()
    validate_output_dataframe(base)

    # Extra column rejected
    with pytest.raises(OutputContractError):
        validate_output_dataframe(base.assign(unexpected=1))

    # Missing column rejected
    with pytest.raises(OutputContractError):
        validate_output_dataframe(base.drop(columns=["temp_trend_json"]))

    # Wrong column order rejected
    with pytest.raises(OutputContractError):
        validate_output_dataframe(base[list(reversed(OUTPUT_COLUMNS))])

    # Wrong column name rejected
    with pytest.raises(OutputContractError):
        validate_output_dataframe(base.rename(columns={"dt_ref": "transformer_id"}))

    # Invalid risk band rejected
    bad = base.copy()
    bad.loc[0, "risk_band"] = "CRITICAL"
    with pytest.raises(OutputContractError):
        validate_output_dataframe(bad)

    # Out-of-range / non-finite risk scores rejected
    for bad_score in (-0.01, 1.01, float("inf"), float("-inf")):
        bad = base.copy()
        bad.loc[0, "risk_score"] = bad_score
        with pytest.raises(OutputContractError):
            validate_output_dataframe(bad)

    # NaN score rejected for HIGH/MEDIUM/LOW (allowed ONLY for INSUFFICIENT DATA)
    bad = base.copy()
    bad.loc[0, "risk_score"] = np.nan
    with pytest.raises(OutputContractError):
        validate_output_dataframe(bad)

    # Unmasked DT reference rejected
    bad = base.copy()
    bad.loc[0, "dt_ref"] = "FEEDER_SUB_99"
    with pytest.raises(OutputContractError):
        validate_output_dataframe(bad)

    # Invalid prediction date rejected
    bad = base.copy()
    bad.loc[0, "prediction_date"] = "2025-13-45"
    with pytest.raises(OutputContractError):
        validate_output_dataframe(bad)

    # Empty DataFrame rejected by default
    with pytest.raises(OutputContractError):
        validate_output_dataframe(base.iloc[0:0])


# ---------------------------------------------------------------------------
# 3. Risk Bands, Non-Finite Values & SHAP Fallback Tests
# ---------------------------------------------------------------------------
def test_risk_bands_edge_cases_and_non_finite() -> None:
    cfg = RiskBandConfig(0.5, 0.25, min_history_days=30, max_missing_fraction=0.35, max_data_age_days=14)
    feats = pd.DataFrame(
        {
            "history_span_days": [90, 90, 90, 90, 90],
            "days_since_last_valid_obs": [1, 1, 1, 1, 1],
            "missing_frac_30d": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    scores = np.array([0.5, 0.25, 0.2499, float("inf"), float("-inf")])
    res = classify_risk_bands(feats, scores, cfg)
    assert res.risk_bands.tolist() == [HIGH, MEDIUM, LOW, INSUFFICIENT_DATA, INSUFFICIENT_DATA]
    assert res.risk_scores.iloc[3:].isna().all()

    # SHAP unavailable must never crash or fabricate values
    exp = explain_predictions_with_shap(
        estimator=object(),
        x_background=pd.DataFrame({"a": [1.0]}),
        x_explain=pd.DataFrame({"a": [1.0]}),
        is_eligible=np.array([True]),
        flag_messages=pd.Series(["OK"]),
        shap_enabled=True,
    )
    assert exp.shap_available is False and exp.status == "unavailable"


# ---------------------------------------------------------------------------
# 4. Dashboard Workflow Tests (AppTest, Synthetic Only)
# ---------------------------------------------------------------------------
def test_dashboard_full_interactive_workflow() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert SYNTHETIC_BANNER_TEXT in " ".join(m.value for m in at.markdown)

    # Filter, search, sort controls on Weekly Risk Queue
    band_ms = [m for m in at.multiselect if m.label == "Risk bands"][0]
    band_ms.set_value(["HIGH", "INSUFFICIENT DATA"])
    sort_sb = [s for s in at.selectbox if s.label == "Sort order"][0]
    sort_sb.set_value("DT reference (A → Z)")
    search_ti = [t for t in at.text_input if "Search masked DT" in t.label][0]
    search_ti.set_value("DT-")
    at.run()
    assert not at.exception

    # Open DT Detail via callback button
    open_btn = [b for b in at.button if "Open DT Detail" in b.label][0]
    open_btn.click()
    at.run()
    assert not at.exception
    assert at.sidebar.radio[1].value == "DT Detail"

    # Reject without reason shows error (does not crash or write file)
    rej_btn = [b for b in at.button if b.label == "Reject inspection"][0]
    rej_btn.click()
    at.run()
    assert not at.exception
    assert len(at.error) >= 1

    # Back to Queue works
    back_btn = [b for b in at.button if "Back to Weekly Risk Queue" in b.label][0]
    back_btn.click()
    at.run()
    assert not at.exception
    assert at.sidebar.radio[1].value == "Weekly Risk Queue"

    # Portfolio Summary loads & renders charts + export button
    at.sidebar.radio[1].set_value("Portfolio Summary")
    at.run()
    assert not at.exception
    assert SYNTHETIC_BANNER_TEXT in " ".join(m.value for m in at.markdown)

    # Refresh button works without crashing
    ref_btn = [b for b in at.sidebar.button if b.label == "Refresh data"][0]
    ref_btn.click()
    at.run()
    assert not at.exception


# ---------------------------------------------------------------------------
# 5. Failure-Handling Tests
# ---------------------------------------------------------------------------
def test_failure_handling_scenarios(tmp_path: pathlib.Path) -> None:
    # Missing synthetic prediction file
    res_miss_syn = load_predictions_for_mode(SYNTHETIC_MODE, tmp_path, {"schema_mapping": {}})
    assert res_miss_syn.ok is False and "not found" in (res_miss_syn.error_message or "").lower()

    # Missing real prediction file even if mapping is populated
    res_miss_real = load_predictions_for_mode(REAL_MODE, tmp_path, {"schema_mapping": {"transformer_id": "x"}})
    assert res_miss_real.ok is False and "not been generated" in (res_miss_real.error_message or "").lower()

    # Invalid Parquet file
    syn_dir = tmp_path / "outputs" / "synthetic"
    syn_dir.mkdir(parents=True)
    (syn_dir / "dt_predictions.parquet").write_bytes(b"NOT_A_PARQUET_FILE")
    res_corrupt = load_predictions_for_mode(SYNTHETIC_MODE, tmp_path, {"schema_mapping": {}})
    assert res_corrupt.ok is False and "could not be read" in (res_corrupt.error_message or "").lower()

    # Empty prediction file (0 rows)
    _valid_contract_df().iloc[0:0].to_parquet(syn_dir / "dt_predictions.parquet", index=False)
    res_empty = load_predictions_for_mode(SYNTHETIC_MODE, tmp_path, {"schema_mapping": {}})
    assert res_empty.ok is False and "zero rows" in (res_empty.error_message or "").lower()

    # Unsupported data source mode
    res_bad_mode = load_predictions_for_mode("cloud_api", tmp_path, {"schema_mapping": {}})
    assert res_bad_mode.ok is False and "unsupported" in (res_bad_mode.error_message or "").lower()

    # Missing config.yaml
    cfg_none, cfg_err = load_app_config(tmp_path / "missing.yaml")
    assert cfg_none is None and cfg_err is not None

    # Invalid trend JSON handled safely
    fig_bad, err_bad = build_trend_figure("{broken", "Load", "kVA", "#0F3D3A")
    assert fig_bad is None and err_bad is not None
    _, _, err_all_null = safe_parse_trend_json('{"dates":["2025-07-07"],"values":[null]}')
    assert err_all_null is not None
    assert format_risk_score(np.nan) == "Unavailable"

    # CSV write failure handled gracefully (mock os.replace raising OSError)
    with patch("src.dashboard.actions.os.replace", side_effect=OSError("disk full")):
        r_fail = save_engineer_decision(
            SYNTHETIC_MODE, tmp_path, "DT-0001", "2025-07-08", "APPROVE", "ok"
        )
    assert r_fail.ok is False and "unable to save" in r_fail.message.lower()


# ---------------------------------------------------------------------------
# 6. Reproducibility Tests (Seed 42)
# ---------------------------------------------------------------------------
def test_reproducibility_seed_42() -> None:
    reg1, obs1, evt1, lbl1 = generate_synthetic_source_data(seed=RANDOM_SEED, num_transformers=30)
    reg2, obs2, evt2, lbl2 = generate_synthetic_source_data(seed=RANDOM_SEED, num_transformers=30)
    pd.testing.assert_frame_equal(reg1, reg2)
    pd.testing.assert_frame_equal(obs1, obs2)
    pd.testing.assert_frame_equal(evt1, evt2)
    pd.testing.assert_frame_equal(lbl1, lbl2)

    df = pd.DataFrame(
        {
            "dt_ref": ["DT-0001", "DT-0002", "DT-0003", "DT-0004"],
            "prediction_date": ["2025-07-08"] * 4,
            "y_true": [1, 0, 1, 0],
            "score": [0.9, 0.4, 0.7, 0.1],
            "is_eligible": [True, True, True, True],
            "alert_flag": [1, 0, 1, 0],
        }
    )
    e1 = evaluate_predictions_with_bootstrap(df, {}, n_bootstrap=40, random_seed=RANDOM_SEED)
    e2 = evaluate_predictions_with_bootstrap(df, {}, n_bootstrap=40, random_seed=RANDOM_SEED)
    assert e1 == e2

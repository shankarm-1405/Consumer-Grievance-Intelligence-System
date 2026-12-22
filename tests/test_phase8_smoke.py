"""Phase 8 dashboard logic and Streamlit AppTest smoke tests."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.actions import (
    ADVISORY_EXPORT_LABEL,
    build_monday_crew_csv,
    load_decision_log,
    save_engineer_decision,
)
from src.dashboard.components import (
    SYNTHETIC_BANNER_TEXT,
    format_risk_score,
    safe_parse_trend_json,
)
from src.dashboard.data_loader import (
    REAL_MODE,
    SYNTHETIC_MODE,
    load_app_config,
    load_predictions_for_mode,
)


def test_real_mode_refuses_unavailable_data_without_fallback() -> None:
    cfg, err = load_app_config(PROJECT_ROOT / "config.yaml")
    assert err is None and cfg is not None
    res = load_predictions_for_mode(REAL_MODE, PROJECT_ROOT, cfg)
    assert res.ok is False
    assert res.df is None
    assert "schema" in (res.error_message or "").lower()


def test_synthetic_loader_validates_contract() -> None:
    cfg, err = load_app_config(PROJECT_ROOT / "config.yaml")
    assert err is None and cfg is not None
    res = load_predictions_for_mode(SYNTHETIC_MODE, PROJECT_ROOT, cfg)
    assert res.ok is True
    assert res.df is not None
    assert len(res.df.columns) == 10


def test_loader_rejects_corrupt_schema_gracefully(tmp_path: pathlib.Path) -> None:
    syn_dir = tmp_path / "outputs" / "synthetic"
    syn_dir.mkdir(parents=True)
    bad_df = pd.DataFrame({"wrong_col": [1, 2]})
    bad_df.to_parquet(syn_dir / "dt_predictions.parquet", index=False)

    res = load_predictions_for_mode(SYNTHETIC_MODE, tmp_path, {"schema_mapping": {}})
    assert res.ok is False
    assert res.df is None
    assert "schema validation failed" in (res.error_message or "").lower()


def test_trend_json_safe_parser_and_score_formatting() -> None:
    dates, vals, err = safe_parse_trend_json('{"dates":["2025-07-07"],"values":[42.5]}')
    assert err is None and dates == ["2025-07-07"] and vals == [42.5]

    _, _, err_bad = safe_parse_trend_json("{malformed-json")
    assert err_bad is not None

    assert format_risk_score(np.nan) == "Unavailable"
    assert format_risk_score(None) == "Unavailable"
    assert format_risk_score(0.41234) == "0.4123"


def test_approve_reject_and_duplicate_protection(tmp_path: pathlib.Path) -> None:
    # Reject without reason must fail
    r_fail = save_engineer_decision(
        SYNTHETIC_MODE, tmp_path, "DT-0001", "2025-07-08", "REJECT", "   "
    )
    assert r_fail.ok is False

    # Valid reject saves locally
    r_rej = save_engineer_decision(
        SYNTHETIC_MODE, tmp_path, "DT-0001", "2025-07-08", "REJECT", "Scheduled shutdown"
    )
    assert r_rej.ok is True

    # Duplicate reject blocked
    r_dup = save_engineer_decision(
        SYNTHETIC_MODE, tmp_path, "DT-0001", "2025-07-08", "REJECT", "Repeated click"
    )
    assert r_dup.ok is False and "duplicate" in r_dup.message.lower()

    # Valid approve saves locally
    r_app = save_engineer_decision(
        SYNTHETIC_MODE, tmp_path, "DT-0002", "2025-07-08", "APPROVE", ""
    )
    assert r_app.ok is True

    log_df = load_decision_log(SYNTHETIC_MODE, tmp_path)
    assert len(log_df) == 2
    assert set(log_df["action"]) == {"APPROVE", "REJECT"}


def test_monday_crew_csv_excludes_low_and_insufficient() -> None:
    df = pd.DataFrame(
        {
            "dt_ref": ["DT-0001", "DT-0002", "DT-0003", "DT-0004"],
            "prediction_date": ["2025-07-08"] * 4,
            "risk_score": [0.85, 0.30, 0.10, np.nan],
            "risk_band": ["HIGH", "MEDIUM", "LOW", "INSUFFICIENT DATA"],
            "data_flag": ["OK", "OK", "OK", "STALE_DATA"],
            "reason_1": ["r1", "r2", "r3", "r4"],
        }
    )
    csv_bytes, count = build_monday_crew_csv(df, prediction_date="2025-07-08")
    text = csv_bytes.decode("utf-8")
    assert count == 2
    assert ADVISORY_EXPORT_LABEL in text
    assert "DT-0001" in text and "DT-0002" in text
    assert "DT-0003" not in text and "DT-0004" not in text


def test_streamlit_apptest_all_screens_and_banner() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Banner visible on Weekly Risk Queue
    all_md = " ".join(m.value for m in at.markdown)
    assert SYNTHETIC_BANNER_TEXT in all_md

    # Switch to DT Detail and confirm banner persists
    at.sidebar.radio[1].set_value("DT Detail")
    at.run()
    assert not at.exception
    assert SYNTHETIC_BANNER_TEXT in " ".join(m.value for m in at.markdown)

    # Switch to Portfolio Summary and confirm banner persists
    at.sidebar.radio[1].set_value("Portfolio Summary")
    at.run()
    assert not at.exception
    assert SYNTHETIC_BANNER_TEXT in " ".join(m.value for m in at.markdown)

    # Switch to Real Local Data and confirm safe refusal (no silent fallback!)
    at.sidebar.radio[0].set_value("Real Local Data")
    at.run()
    assert not at.exception
    assert len(at.warning) >= 1
    assert SYNTHETIC_BANNER_TEXT not in " ".join(m.value for m in at.markdown)

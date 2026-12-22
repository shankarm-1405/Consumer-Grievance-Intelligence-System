"""Team GLIMMER — Predictive Maintenance of Distribution Transformers (DTs).

Odisha Energy Innovation Hackathon 2027 — Stage 2 Prototype (Phase 8).
Launch locally on Windows PowerShell from C:\\Users\\shank\\Downloads\\P4:

    streamlit run app.py

Security & isolation:
- Local execution only; zero external APIs or uploads.
- Reads ONLY validated 10-column prediction Parquet files:
  * Synthetic mode: outputs/synthetic/dt_predictions.parquet
  * Real mode:      outputs/real/dt_predictions.parquet
- Synthetic mode displays a permanent warning banner on every screen.
- Real mode stays unavailable until config.yaml schema_mapping is populated
  and outputs/real/dt_predictions.parquet exists locally.
- All outputs and engineer review logs are strictly advisory only.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.components import render_page_header, render_synthetic_banner
from src.dashboard.data_loader import (
    REAL_MODE,
    SYNTHETIC_MODE,
    LoadResult,
    check_real_mode_availability,
    load_app_config,
    load_predictions_for_mode,
)
from src.dashboard.screens import (
    SCREEN_DETAIL,
    SCREEN_QUEUE,
    SCREEN_SUMMARY,
    render_dt_detail,
    render_portfolio_summary,
    render_weekly_risk_queue,
)
from src.theme import get_streamlit_css


@st.cache_data(ttl=60, show_spinner=False)
def _cached_load(mode: str, cache_version: int) -> LoadResult:
    """Short-TTL cached loader keyed explicitly by mode and refresh counter."""
    _ = cache_version
    config, _ = load_app_config(PROJECT_ROOT / "config.yaml")
    return load_predictions_for_mode(mode=mode, project_root=PROJECT_ROOT, config=config)


def main() -> None:
    st.set_page_config(
        page_title="Team GLIMMER | DT Predictive Maintenance",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(get_streamlit_css(), unsafe_allow_html=True)

    if "active_screen" not in st.session_state:
        st.session_state["active_screen"] = SCREEN_QUEUE
    if "cache_version" not in st.session_state:
        st.session_state["cache_version"] = 0

    config, cfg_error = load_app_config(PROJECT_ROOT / "config.yaml")

    with st.sidebar:
        st.markdown("## ⚡ Team GLIMMER")
        st.caption("Odisha Energy Innovation Hackathon 2027 · Problem 4")
        st.divider()

        source_label = st.radio(
            "Data source",
            options=["Synthetic Demo", "Real Local Data"],
            index=0,
            key="data_source_radio",
        )
        mode = SYNTHETIC_MODE if source_label == "Synthetic Demo" else REAL_MODE

        st.divider()
        screen = st.radio(
            "Navigation",
            options=[SCREEN_QUEUE, SCREEN_DETAIL, SCREEN_SUMMARY],
            key="active_screen",
        )

        st.divider()
        if st.button("Refresh data", key="sidebar_refresh_btn", width="stretch"):
            st.cache_data.clear()
            st.session_state["cache_version"] += 1
            st.rerun()

        st.divider()
        st.caption(
            "Local-only prototype · Advisory recommendations only. "
            "No automatic crew dispatch. No external data transmission."
        )

    # Permanent banner on EVERY screen when Synthetic mode is active
    if mode == SYNTHETIC_MODE:
        render_synthetic_banner()

    if cfg_error is not None:
        st.error(cfg_error)
        return

    # Explicit Real-mode gate: never silently fall back to synthetic data
    if mode == REAL_MODE:
        real_ok, real_reason = check_real_mode_availability(config, PROJECT_ROOT)
        if not real_ok:
            render_page_header(
                "Real Local Data Mode Unavailable",
                "Real mode never falls back to synthetic data.",
            )
            st.warning(real_reason)
            st.info(
                "To enable Real mode locally: (1) place official data inside data/real/, "
                "(2) populate schema_mapping in config.yaml from the official Data Guide, "
                "and (3) run the local pipeline to produce outputs/real/dt_predictions.parquet."
            )
            return

    load_res = _cached_load(mode, st.session_state["cache_version"])
    if not load_res.ok or load_res.df is None:
        render_page_header(
            "Prediction Data Unavailable",
            f"Active mode: {mode.upper()}",
        )
        st.error(load_res.error_message or "Predictions could not be loaded.")
        return

    df = load_res.df
    if screen == SCREEN_QUEUE:
        render_weekly_risk_queue(df)
    elif screen == SCREEN_DETAIL:
        render_dt_detail(
            df=df,
            mode=mode,
            project_root=PROJECT_ROOT,
            explainability_status=load_res.explainability_status,
        )
    else:
        render_portfolio_summary(df=df, file_mtime_local=load_res.file_mtime_local)


if __name__ == "__main__":
    main()

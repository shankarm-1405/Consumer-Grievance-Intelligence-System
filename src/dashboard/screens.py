"""Dashboard screens: Weekly Risk Queue, DT Detail, and Portfolio Summary."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.dashboard.actions import (
    ADVISORY_EXPORT_LABEL,
    build_monday_crew_csv,
    load_decision_log,
    save_engineer_decision,
)
from src.dashboard.components import (
    build_data_flag_figure,
    build_risk_band_distribution_figure,
    build_score_histogram_figure,
    build_trend_figure,
    format_risk_score,
    render_kpi_card,
    render_page_header,
    render_risk_badge_html,
)
from src.theme import ACCENT, DEEP_GREEN

SCREEN_QUEUE = "Weekly Risk Queue"
SCREEN_DETAIL = "DT Detail"
SCREEN_SUMMARY = "Portfolio Summary"

_SCORED_BANDS = ("HIGH", "MEDIUM", "LOW")


def _remaining_reason_indicator(row: pd.Series) -> str:
    extra = 0
    for col in ("reason_2", "reason_3"):
        text = str(row.get(col, "")).strip()
        lowered = text.lower()
        if (
            text
            and "no additional supported" not in lowered
            and "explanation unavailable" not in lowered
        ):
            extra += 1
    if extra == 0:
        return "—"
    return f"+{extra} more"


def _navigate_to_detail(dt_ref: str, prediction_date: str) -> None:
    st.session_state["selected_dt_ref"] = dt_ref
    st.session_state["selected_prediction_date"] = prediction_date
    st.session_state["active_screen"] = SCREEN_DETAIL


def _navigate_to_queue() -> None:
    st.session_state["active_screen"] = SCREEN_QUEUE


def render_weekly_risk_queue(df: pd.DataFrame) -> None:
    """Screen 1: Ranked weekly risk queue with separate INSUFFICIENT DATA section."""
    render_page_header(
        "Weekly Risk Queue",
        "Advisory inspection prioritization ranked by risk score. "
        "Insufficient-data assets are separated from LOW-risk assets.",
    )

    all_dates = sorted(df["prediction_date"].astype(str).unique().tolist(), reverse=True)
    if not all_dates:
        st.warning("No prediction dates available in the loaded file.")
        return

    c1, c2, c3, c4 = st.columns([1.2, 1.5, 1.2, 1.2])
    with c1:
        selected_date = st.selectbox(
            "Prediction date",
            options=all_dates,
            index=0,
            key="queue_date_filter",
        )
    with c2:
        selected_bands = st.multiselect(
            "Risk bands",
            options=["HIGH", "MEDIUM", "LOW", "INSUFFICIENT DATA"],
            default=["HIGH", "MEDIUM", "LOW", "INSUFFICIENT DATA"],
            key="queue_band_filter",
        )
    with c3:
        search_query = st.text_input(
            "Search masked DT ref",
            value="",
            placeholder="e.g. DT-0001",
            key="queue_dt_search",
        ).strip().upper()
    with c4:
        sort_choice = st.selectbox(
            "Sort order",
            options=[
                "Risk score (High → Low)",
                "Risk score (Low → High)",
                "DT reference (A → Z)",
            ],
            index=0,
            key="queue_sort_order",
        )

    filtered = df[df["prediction_date"].astype(str) == selected_date].copy()
    if selected_bands:
        filtered = filtered[filtered["risk_band"].astype(str).isin(selected_bands)]
    else:
        filtered = filtered.iloc[0:0]

    if search_query:
        filtered = filtered[
            filtered["dt_ref"].astype(str).str.upper().str.contains(search_query, regex=False)
        ]

    scored_df = filtered[filtered["risk_band"].astype(str).isin(_SCORED_BANDS)].copy()
    insuff_df = filtered[filtered["risk_band"].astype(str) == "INSUFFICIENT DATA"].copy()

    if not scored_df.empty:
        if sort_choice == "Risk score (High → Low)":
            scored_df = scored_df.sort_values(
                by=["risk_score", "dt_ref"], ascending=[False, True], kind="mergesort"
            )
        elif sort_choice == "Risk score (Low → High)":
            scored_df = scored_df.sort_values(
                by=["risk_score", "dt_ref"], ascending=[True, True], kind="mergesort"
            )
        else:
            scored_df = scored_df.sort_values(by=["dt_ref"], ascending=[True], kind="mergesort")

    if not insuff_df.empty:
        insuff_df = insuff_df.sort_values(by=["dt_ref"], ascending=[True], kind="mergesort")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Scored Assets", str(len(scored_df)))
    with k2:
        render_kpi_card("HIGH Risk", str(int((scored_df["risk_band"] == "HIGH").sum())), accent=True)
    with k3:
        render_kpi_card("MEDIUM Risk", str(int((scored_df["risk_band"] == "MEDIUM").sum())))
    with k4:
        render_kpi_card("Insufficient Data", str(len(insuff_df)))

    st.subheader("Scored Distribution Transformers (HIGH / MEDIUM / LOW)")
    if scored_df.empty:
        st.info("No scored assets match the current filters.")
    else:
        display_scored = pd.DataFrame(
            {
                "DT Ref": scored_df["dt_ref"].astype(str),
                "Prediction Date": scored_df["prediction_date"].astype(str),
                "Risk Score": [format_risk_score(v) for v in scored_df["risk_score"]],
                "Risk Band": scored_df["risk_band"].astype(str),
                "Data Flag": scored_df["data_flag"].astype(str),
                "Top Explanation": scored_df["reason_1"].astype(str),
                "Other Reasons": [_remaining_reason_indicator(r) for _, r in scored_df.iterrows()],
            }
        )
        st.dataframe(display_scored, width="stretch", hide_index=True)

    st.subheader("Insufficient Data Assets (Separated — NOT LOW Risk)")
    st.markdown(
        '<div class="glimmer-note">'
        "Assets listed below lack adequate coverage, freshness, or history. "
        "Their risk score is unavailable (never shown as 0.0) and they are NOT classified as LOW."
        "</div>",
        unsafe_allow_html=True,
    )
    if insuff_df.empty:
        st.info("No insufficient-data assets match the current filters.")
    else:
        display_insuff = pd.DataFrame(
            {
                "DT Ref": insuff_df["dt_ref"].astype(str),
                "Prediction Date": insuff_df["prediction_date"].astype(str),
                "Risk Score": ["Unavailable"] * len(insuff_df),
                "Risk Band": insuff_df["risk_band"].astype(str),
                "Data Flag": insuff_df["data_flag"].astype(str),
                "Limitation Reason": insuff_df["reason_1"].astype(str),
            }
        )
        st.dataframe(display_insuff, width="stretch", hide_index=True)

    # Functional navigation to DT Detail
    st.divider()
    nav_candidates = sorted(filtered["dt_ref"].astype(str).unique().tolist())
    if nav_candidates:
        nc1, nc2 = st.columns([2.2, 1.0])
        with nc1:
            chosen_dt = st.selectbox(
                "Select a masked DT to inspect details, trends, and review actions",
                options=nav_candidates,
                key="queue_inspect_select",
            )
        with nc2:
            st.write("")
            st.write("")
            st.button(
                "Open DT Detail →",
                key="queue_open_detail_btn",
                width="stretch",
                on_click=_navigate_to_detail,
                args=(chosen_dt, selected_date),
            )


def render_dt_detail(
    df: pd.DataFrame,
    mode: str,
    project_root: Path,
    explainability_status: dict[str, Any] | None,
) -> None:
    """Screen 2: Detailed single-DT view with Plotly trends and local review actions."""
    render_page_header(
        "Distribution Transformer Detail",
        "Inspect masked asset risk status, supported explanations, historical trends, "
        "and record local advisory review decisions.",
    )

    st.button(
        "← Back to Weekly Risk Queue",
        key="detail_back_btn",
        on_click=_navigate_to_queue,
    )

    all_dts = sorted(df["dt_ref"].astype(str).unique().tolist())
    default_dt = st.session_state.get("selected_dt_ref")
    dt_idx = all_dts.index(default_dt) if default_dt in all_dts else 0

    sc1, sc2 = st.columns(2)
    with sc1:
        selected_dt = st.selectbox("Masked DT Reference", options=all_dts, index=dt_idx, key="detail_dt_select")

    dt_rows = df[df["dt_ref"].astype(str) == selected_dt]
    dt_dates = sorted(dt_rows["prediction_date"].astype(str).unique().tolist(), reverse=True)
    default_date = st.session_state.get("selected_prediction_date")
    date_idx = dt_dates.index(default_date) if default_date in dt_dates else 0

    with sc2:
        selected_date = st.selectbox("Prediction Date", options=dt_dates, index=date_idx, key="detail_date_select")

    st.session_state["selected_dt_ref"] = selected_dt
    st.session_state["selected_prediction_date"] = selected_date

    match = dt_rows[dt_rows["prediction_date"].astype(str) == selected_date]
    if match.empty:
        st.warning("Selected DT/date record was not found.")
        return
    row = match.iloc[0]

    risk_band = str(row["risk_band"])
    risk_score_display = format_risk_score(row["risk_score"])
    data_flag = str(row["data_flag"])

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("DT Reference", selected_dt)
    with m2:
        st.markdown(
            f"""
            <div class="glimmer-kpi glimmer-kpi-accent">
                <div class="glimmer-kpi-label">Risk Band</div>
                <div style="margin-top:0.35rem;">{render_risk_badge_html(risk_band)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        render_kpi_card("Risk Score", risk_score_display)
    with m4:
        render_kpi_card("Data Quality Flag", data_flag)

    if risk_band == "INSUFFICIENT DATA":
        st.markdown(
            '<div class="glimmer-note">'
            "This prediction is withheld due to insufficient data quality or freshness. "
            "It is NOT a zero-risk or LOW-risk asset."
            "</div>",
            unsafe_allow_html=True,
        )

    # Explanations
    st.subheader("Top Supported Explanations")
    if explainability_status is not None:
        exp_meta = explainability_status.get("explainability") or {}
        if not exp_meta.get("shap_available", True):
            st.caption(
                f"Explainability status: {exp_meta.get('status', 'unavailable')} — "
                f"{exp_meta.get('unavailable_reason', 'SHAP not installed')}. "
                "No SHAP values have been fabricated."
            )

    for idx, col in enumerate(("reason_1", "reason_2", "reason_3"), start=1):
        text = str(row[col]).strip()
        st.markdown(
            f'<div class="glimmer-reason-card"><strong>Reason {idx}:</strong> '
            f"{html.escape(text)}</div>",
            unsafe_allow_html=True,
        )

    # Trend charts
    st.subheader("Recent Historical Trends")
    tc1, tc2 = st.columns(2)
    with tc1:
        load_fig, load_err = build_trend_figure(
            row["load_trend_json"], "Load Trend (kVA)", "Load (kVA)", DEEP_GREEN
        )
        if load_fig is not None:
            st.plotly_chart(load_fig, width="stretch")
        else:
            st.info(f"Load trend unavailable: {load_err}")

    with tc2:
        temp_fig, temp_err = build_trend_figure(
            row["temp_trend_json"], "Oil Temperature Trend (°C)", "Oil Temp (°C)", ACCENT
        )
        if temp_fig is not None:
            st.plotly_chart(temp_fig, width="stretch")
        else:
            st.info(f"Temperature trend unavailable: {temp_err}")

    # Local engineer review (Approve / Reject)
    st.divider()
    st.subheader("Engineer Advisory Review (Local Log Only)")
    st.caption(
        "Advisory review decision only. Approving or rejecting does NOT schedule "
        "a field visit or dispatch a crew automatically."
    )

    reason_input = st.text_input(
        "Review reason (required for Reject; optional note for Approve)",
        value="",
        key=f"review_reason_{selected_dt}_{selected_date}",
    )

    b1, b2, _ = st.columns([1.1, 1.1, 2.0])
    with b1:
        approve_clicked = st.button(
            "Approve inspection",
            key=f"approve_btn_{selected_dt}_{selected_date}",
            width="stretch",
        )
    with b2:
        reject_clicked = st.button(
            "Reject inspection",
            key=f"reject_btn_{selected_dt}_{selected_date}",
            width="stretch",
        )

    if approve_clicked:
        res = save_engineer_decision(
            mode=mode,
            project_root=project_root,
            dt_ref=selected_dt,
            prediction_date=selected_date,
            action="APPROVE",
            reason=reason_input,
        )
        if res.ok:
            st.success(res.message)
        else:
            st.error(res.message)

    if reject_clicked:
        res = save_engineer_decision(
            mode=mode,
            project_root=project_root,
            dt_ref=selected_dt,
            prediction_date=selected_date,
            action="REJECT",
            reason=reason_input,
        )
        if res.ok:
            st.success(res.message)
        else:
            st.error(res.message)

    # Show existing local decisions for this masked DT
    log_df = load_decision_log(mode, project_root)
    dt_log = log_df[log_df["dt_ref"].astype(str) == selected_dt]
    if not dt_log.empty:
        st.markdown("**Recorded Local Review Decisions for this DT**")
        st.dataframe(
            dt_log[["prediction_date", "action", "reason", "recorded_at_local"]],
            width="stretch",
            hide_index=True,
        )


def render_portfolio_summary(
    df: pd.DataFrame,
    file_mtime_local: str | None,
) -> None:
    """Screen 3: Aggregate-only portfolio overview and Monday crew CSV export."""
    render_page_header(
        "Portfolio Summary",
        "Aggregate risk-band overview, data-coverage summary, and advisory Monday "
        "inspection list export. No individual DT IDs appear in aggregate charts.",
    )

    all_dates = sorted(df["prediction_date"].astype(str).unique().tolist(), reverse=True)
    scope_options = ["Latest week (" + all_dates[0] + ")"] + [
        f"Week: {d}" for d in all_dates[1:]
    ] + ["All prediction weeks"]
    chosen_scope = st.selectbox("Summary scope", options=scope_options, index=0, key="summary_scope")

    export_date: str | None
    if chosen_scope.startswith("Latest week"):
        scoped_df = df[df["prediction_date"].astype(str) == all_dates[0]].copy()
        export_date = all_dates[0]
    elif chosen_scope.startswith("Week: "):
        d_val = chosen_scope.replace("Week: ", "", 1)
        scoped_df = df[df["prediction_date"].astype(str) == d_val].copy()
        export_date = d_val
    else:
        scoped_df = df.copy()
        export_date = None

    total_rows = int(len(scoped_df))
    high_cnt = int((scoped_df["risk_band"] == "HIGH").sum())
    med_cnt = int((scoped_df["risk_band"] == "MEDIUM").sum())
    low_cnt = int((scoped_df["risk_band"] == "LOW").sum())
    insuff_cnt = int((scoped_df["risk_band"] == "INSUFFICIENT DATA").sum())
    eligible_cnt = total_rows - insuff_cnt
    coverage_pct = f"{(eligible_cnt / total_rows) * 100.0:.1f}%" if total_rows > 0 else "0.0%"
    refresh_label = file_mtime_local or "Unavailable"

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    with r1c1:
        render_kpi_card("Total Assets Scored", str(total_rows))
    with r1c2:
        render_kpi_card("HIGH Risk", str(high_cnt), accent=True)
    with r1c3:
        render_kpi_card("MEDIUM Risk", str(med_cnt))
    with r1c4:
        render_kpi_card("LOW Risk", str(low_cnt))

    r2c1, r2c2, r2c3 = st.columns([1.0, 1.0, 2.0])
    with r2c1:
        render_kpi_card("Insufficient Data", str(insuff_cnt))
    with r2c2:
        render_kpi_card("Data Coverage", coverage_pct)
    with r2c3:
        render_kpi_card("Last Prediction Refresh", refresh_label)

    # Aggregate-only Plotly charts (zero DT IDs)
    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(build_risk_band_distribution_figure(scoped_df), width="stretch")
    with ch2:
        st.plotly_chart(build_data_flag_figure(scoped_df), width="stretch")

    hist_fig, _ = build_score_histogram_figure(scoped_df)
    if hist_fig is not None:
        st.plotly_chart(hist_fig, width="stretch")
    else:
        st.info("No valid numeric risk scores are available in the selected scope.")

    # Export Monday crew list (HIGH & MEDIUM only; excludes INSUFFICIENT DATA & LOW)
    st.divider()
    st.subheader("Export Monday Crew List")
    st.markdown(
        f'<div class="glimmer-note"><strong>{html.escape(ADVISORY_EXPORT_LABEL)}</strong><br/>'
        "Includes ONLY eligible HIGH and MEDIUM recommendations. "
        "LOW and INSUFFICIENT DATA assets are excluded. This CSV is advisory only — "
        "it does not automatically dispatch or schedule maintenance crews.</div>",
        unsafe_allow_html=True,
    )

    try:
        csv_bytes, export_count = build_monday_crew_csv(df, prediction_date=export_date)
        st.caption(
            f"Export preview counts — Eligible HIGH/MEDIUM: **{export_count}** | "
            f"Excluded LOW: **{low_cnt}** | Excluded INSUFFICIENT DATA: **{insuff_cnt}**"
        )
        fname_suffix = export_date if export_date is not None else "all_weeks"
        st.download_button(
            label="Export Monday crew list",
            data=csv_bytes,
            file_name=f"advisory_monday_crew_list_{fname_suffix}.csv",
            mime="text/csv",
            key="export_monday_crew_btn",
        )
    except ValueError as exc:
        st.error(str(exc))

"""Reusable UI components and Plotly charts for the Team GLIMMER dashboard."""

from __future__ import annotations

import html
import json
import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.theme import ACCENT, CREAM, DEEP_GREEN, OBSIDIAN, PEARL, RISK_BADGE_STYLES

SYNTHETIC_BANNER_TEXT: str = "SYNTHETIC DEMO DATA – NOT REAL-WORLD PERFORMANCE"
_BAND_ORDER: tuple[str, ...] = ("HIGH", "MEDIUM", "LOW", "INSUFFICIENT DATA")
_BAND_COLORS: dict[str, str] = {
    "HIGH": "#8B1E24",
    "MEDIUM": "#C9893C",
    "LOW": DEEP_GREEN,
    "INSUFFICIENT DATA": "#595959",
}


def render_synthetic_banner() -> None:
    """Render the permanent synthetic-mode warning banner on every screen."""
    st.markdown(
        f'<div class="glimmer-synth-banner">{html.escape(SYNTHETIC_BANNER_TEXT)}</div>',
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent engineering dashboard page header."""
    st.markdown(
        f"""
        <div class="glimmer-header">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, *, accent: bool = False) -> None:
    """Render a crisp KPI metric card."""
    extra = " glimmer-kpi-accent" if accent else ""
    st.markdown(
        f"""
        <div class="glimmer-kpi{extra}">
            <div class="glimmer-kpi-label">{html.escape(label)}</div>
            <div class="glimmer-kpi-value">{html.escape(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_badge_html(risk_band: str) -> str:
    """Return an HTML pill badge for one of the four contract risk bands."""
    style = RISK_BADGE_STYLES.get(
        risk_band, {"bg": "#4A4A4A", "fg": PEARL, "border": OBSIDIAN}
    )
    return (
        f'<span class="glimmer-badge" style="background:{style["bg"]};'
        f'color:{style["fg"]};border:1px solid {style["border"]};">'
        f"{html.escape(risk_band)}</span>"
    )


def format_risk_score(val: Any) -> str:
    """Format risk score cleanly without ever turning missing scores into zero."""
    if val is None or pd.isna(val):
        return "Unavailable"
    fval = float(val)
    if not math.isfinite(fval):
        return "Unavailable"
    return f"{fval:.4f}"


def safe_parse_trend_json(raw_json: Any) -> tuple[list[str], list[float | None], str | None]:
    """Parse trend JSON safely without crashing on missing or malformed payloads."""
    if raw_json is None or (isinstance(raw_json, float) and math.isnan(raw_json)):
        return [], [], "Trend data is missing."
    if not isinstance(raw_json, str) or not raw_json.strip():
        return [], [], "Trend data is empty."
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return [], [], "Trend data contains malformed JSON."
    if not isinstance(parsed, dict):
        return [], [], "Trend JSON payload is not an object."

    dates = parsed.get("dates")
    values = parsed.get("values")
    if not isinstance(dates, list) or not isinstance(values, list) or len(dates) != len(values):
        return [], [], "Trend JSON must contain matching 'dates' and 'values' lists."
    if len(dates) == 0:
        return [], [], "No historical trend observations are available."

    clean_dates: list[str] = []
    clean_values: list[float | None] = []
    for d_val, v_val in zip(dates, values):
        clean_dates.append(str(d_val))
        if v_val is None:
            clean_values.append(None)
        elif isinstance(v_val, bool) or not isinstance(v_val, (int, float)):
            clean_values.append(None)
        elif not math.isfinite(v_val):
            clean_values.append(None)
        else:
            clean_values.append(float(v_val))

    if all(v is None for v in clean_values):
        return clean_dates, clean_values, "All readings in the trend window are missing."

    return clean_dates, clean_values, None


def build_trend_figure(
    raw_json: Any,
    title: str,
    y_label: str,
    line_color: str,
) -> tuple[go.Figure | None, str | None]:
    """Build a Plotly line chart from trend JSON, keeping missing days as gaps."""
    dates, values, err = safe_parse_trend_json(raw_json)
    if err is not None:
        return None, err

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=values,
            mode="lines+markers",
            line=dict(color=line_color, width=2.5),
            marker=dict(color=line_color, size=6),
            connectgaps=False,
            hovertemplate="Date: %{x}<br>" + y_label + ": %{y:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color=DEEP_GREEN, size=15)),
        xaxis=dict(title="Date", gridcolor="#DFDDD5", showline=True, linecolor="#B8B4A8"),
        yaxis=dict(title=y_label, gridcolor="#DFDDD5", showline=True, linecolor="#B8B4A8"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=OBSIDIAN),
        margin=dict(l=52, r=20, t=48, b=46),
        height=310,
    )
    return fig, None


def build_risk_band_distribution_figure(df: pd.DataFrame) -> go.Figure:
    """Aggregate Plotly bar chart of risk-band counts (NO DT identifiers)."""
    counts = df["risk_band"].astype(str).value_counts().to_dict()
    labels = list(_BAND_ORDER)
    vals = [int(counts.get(b, 0)) for b in labels]
    colors = [_BAND_COLORS[b] for b in labels]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=vals,
                marker_color=colors,
                marker_line=dict(color=OBSIDIAN, width=0.8),
                text=[str(v) for v in vals],
                textposition="outside",
                hovertemplate="Risk band: %{x}<br>Records: %{y}<extra></extra>",
            )
        ]
    )
    max_y = max(vals) if vals else 1
    fig.update_layout(
        title=dict(text="Risk-Band Distribution (Aggregate)", font=dict(color=DEEP_GREEN, size=15)),
        xaxis=dict(title="Risk Band"),
        yaxis=dict(title="Prediction Records", range=[0, max(1, max_y) * 1.2], gridcolor="#DFDDD5"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=OBSIDIAN),
        margin=dict(l=48, r=20, t=48, b=44),
        height=320,
    )
    return fig


def build_data_flag_figure(df: pd.DataFrame) -> go.Figure:
    """Aggregate Plotly bar chart of data-quality flags (NO DT identifiers)."""
    vc = df["data_flag"].astype(str).value_counts().sort_index()
    labels = vc.index.tolist()
    vals = [int(v) for v in vc.values.tolist()]
    colors = [DEEP_GREEN if lbl == "OK" else ACCENT for lbl in labels]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=vals,
                marker_color=colors,
                marker_line=dict(color=OBSIDIAN, width=0.8),
                text=[str(v) for v in vals],
                textposition="outside",
                hovertemplate="Flag: %{x}<br>Records: %{y}<extra></extra>",
            )
        ]
    )
    max_y = max(vals) if vals else 1
    fig.update_layout(
        title=dict(text="Data-Quality Status Breakdown (Aggregate)", font=dict(color=DEEP_GREEN, size=15)),
        xaxis=dict(title="Data Flag"),
        yaxis=dict(title="Prediction Records", range=[0, max(1, max_y) * 1.2], gridcolor="#DFDDD5"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=OBSIDIAN),
        margin=dict(l=48, r=20, t=48, b=44),
        height=320,
    )
    return fig


def build_score_histogram_figure(df: pd.DataFrame) -> tuple[go.Figure | None, int]:
    """Aggregate risk-score histogram for valid scored rows only (NO DT IDs)."""
    valid_scores = df["risk_score"].dropna().astype(float)
    valid_scores = valid_scores[valid_scores.apply(math.isfinite)]
    excluded = int(len(df) - len(valid_scores))
    if valid_scores.empty:
        return None, excluded

    fig = go.Figure(
        data=[
            go.Histogram(
                x=valid_scores.tolist(),
                nbinsx=20,
                marker_color=ACCENT,
                marker_line=dict(color=PEARL, width=0.8),
                hovertemplate="Score bin: %{x:.2f}<br>Count: %{y}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(
            text=f"Distribution of Valid Risk Scores (Excluded Unavailable: {excluded})",
            font=dict(color=DEEP_GREEN, size=15),
        ),
        xaxis=dict(title="Risk Score (0–1)", range=[0.0, 1.0]),
        yaxis=dict(title="Prediction Records", gridcolor="#DFDDD5"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=OBSIDIAN),
        margin=dict(l=48, r=20, t=48, b=44),
        height=300,
    )
    return fig, excluded

"""Reusable visual theme constants and CSS generator for the Streamlit dashboard.

Palette:
- OBSIDIAN:   #161616 (primary dark text / borders)
- PEARL:      #F2F1ED (main neutral canvas)
- DEEP_GREEN: #0F3D3A (sidebar / engineering utility anchor)
- CREAM:      #F5DABE (soft surface cards / highlights)
- ACCENT:     #8A2BE2 (interactive actions / focus highlights)
"""

OBSIDIAN = "#161616"
PEARL = "#F2F1ED"
DEEP_GREEN = "#0F3D3A"
CREAM = "#F5DABE"
ACCENT = "#8A2BE2"

# Semantic risk-band styling built strictly around the project palette
RISK_BADGE_STYLES: dict[str, dict[str, str]] = {
    "HIGH": {"bg": "#8B1E24", "fg": "#F2F1ED", "border": "#5C1216"},
    "MEDIUM": {"bg": CREAM, "fg": OBSIDIAN, "border": "#B87A3B"},
    "LOW": {"bg": DEEP_GREEN, "fg": PEARL, "border": "#082624"},
    "INSUFFICIENT DATA": {"bg": "#4A4A4A", "fg": PEARL, "border": OBSIDIAN},
}


def get_streamlit_css() -> str:
    """Return a reusable CSS block for Streamlit dashboard styling."""
    return f"""
<style>
    :root {{
        --glimmer-obsidian: {OBSIDIAN};
        --glimmer-pearl: {PEARL};
        --glimmer-deep-green: {DEEP_GREEN};
        --glimmer-cream: {CREAM};
        --glimmer-accent: {ACCENT};
    }}

    .stApp {{
        background-color: {PEARL};
        color: {OBSIDIAN};
    }}

    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }}

    section[data-testid="stSidebar"] {{
        background-color: {DEEP_GREEN};
        color: {PEARL};
    }}

    section[data-testid="stSidebar"] * {{
        color: {PEARL};
    }}

    section[data-testid="stSidebar"] .stButton > button {{
        background-color: {CREAM};
        color: {OBSIDIAN};
        font-weight: 600;
        border: 1px solid {OBSIDIAN};
        border-radius: 6px;
    }}

    section[data-testid="stSidebar"] .stButton > button * {{
        color: {OBSIDIAN};
    }}

    section[data-testid="stSidebar"] .stButton > button:hover {{
        background-color: {ACCENT};
        color: {PEARL};
        border-color: {PEARL};
    }}

    section[data-testid="stSidebar"] .stButton > button:hover * {{
        color: {PEARL};
    }}

    .glimmer-synth-banner {{
        background-color: {OBSIDIAN};
        color: {CREAM};
        border: 2px solid {ACCENT};
        border-radius: 8px;
        padding: 0.7rem 1rem;
        margin-bottom: 1rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-align: center;
        font-size: 0.92rem;
    }}

    .glimmer-header {{
        border-bottom: 2px solid {DEEP_GREEN};
        padding-bottom: 0.6rem;
        margin-bottom: 1rem;
    }}

    .glimmer-header h1 {{
        color: {DEEP_GREEN};
        font-size: 1.7rem;
        margin: 0 0 0.15rem 0;
        font-weight: 700;
    }}

    .glimmer-header p {{
        color: {OBSIDIAN};
        opacity: 0.85;
        margin: 0;
        font-size: 0.95rem;
    }}

    .glimmer-card {{
        background-color: {CREAM};
        color: {OBSIDIAN};
        border: 1px solid {DEEP_GREEN};
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.65rem;
    }}

    .glimmer-kpi {{
        background-color: #FFFFFF;
        color: {OBSIDIAN};
        border: 1px solid #D5D2C9;
        border-top: 4px solid {DEEP_GREEN};
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.5rem;
    }}

    .glimmer-kpi-accent {{
        border-top-color: {ACCENT};
    }}

    .glimmer-kpi-label {{
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #4A4A4A;
        margin-bottom: 0.25rem;
    }}

    .glimmer-kpi-value {{
        font-size: 1.5rem;
        font-weight: 700;
        color: {OBSIDIAN};
        line-height: 1.2;
    }}

    .glimmer-badge {{
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.78rem;
        letter-spacing: 0.03em;
    }}

    .glimmer-reason-card {{
        background-color: #FFFFFF;
        color: {OBSIDIAN};
        border-left: 4px solid {ACCENT};
        border-top: 1px solid #DFDDD5;
        border-right: 1px solid #DFDDD5;
        border-bottom: 1px solid #DFDDD5;
        border-radius: 6px;
        padding: 0.7rem 0.9rem;
        margin-bottom: 0.5rem;
        font-size: 0.92rem;
    }}

    .glimmer-note {{
        background-color: {CREAM};
        color: {OBSIDIAN};
        border-left: 4px solid {DEEP_GREEN};
        border-radius: 4px;
        padding: 0.6rem 0.9rem;
        font-size: 0.86rem;
        margin-top: 0.5rem;
        margin-bottom: 0.75rem;
    }}

    .glimmer-accent {{
        color: {ACCENT};
    }}

    .stButton > button {{
        background-color: {ACCENT};
        color: {PEARL};
        border: none;
        border-radius: 6px;
        font-weight: 600;
    }}

    .stButton > button:hover {{
        background-color: {DEEP_GREEN};
        color: {CREAM};
    }}
</style>
""".strip()

"""Shared Streamlit UI styling, Navy/Cyan sidebar theme, Light/Dark mode CSS, and KPI helpers."""

import streamlit as st


def init_session_defaults() -> None:
    defaults = {
        "theme_mode": "Light",
        "table_page_size": 20,
        "chart_height": 380,
        "show_chart_captions": True,
        "dataset_cache_buster": 0,
        "ml_retrain_token": 0,
        "latest_insight": None,
        "latest_prediction": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def is_dark_mode() -> bool:
    return st.session_state.get("theme_mode", "Light") == "Dark"


def inject_custom_css() -> None:
    dark = is_dark_mode()
    app_bg = "#060D1A" if dark else "#F8FAFC"
    card_bg = "#0B172A" if dark else "#FFFFFF"
    card_border = "#1E293B" if dark else "#E2E8F0"
    text_main = "#F1F5F9" if dark else "#0F172A"
    text_muted = "#94A3B8" if dark else "#475569"
    input_bg = "#0F1F38" if dark else "#FFFFFF"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        .stApp {{
            background-color: {app_bg};
            color: {text_main};
        }}

        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            max-width: 1380px;
        }}

        /* Deep Navy & Cyan Sidebar */
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #060D1A 0%, #0A192F 55%, #0F2942 100%) !important;
            border-right: 1px solid rgba(34, 211, 238, 0.14);
        }}

        [data-testid="stSidebar"] * {{
            color: #E2E8F0;
        }}

        [data-testid="stSidebar"] .block-container {{
            padding-top: 1rem;
            padding-bottom: 1rem;
        }}

        /* Inputs & Widgets readability in both Light and Dark mode */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        .stNumberInput input,
        .stTextInput input {{
            background-color: {input_bg} !important;
            color: {text_main} !important;
            border-color: {card_border} !important;
            border-radius: 10px !important;
        }}

        /* Header Banner */
        .diab-page-header {{
            background: linear-gradient(135deg, #0A192F 0%, #0F2942 60%, #0891B2 100%);
            border-radius: 16px;
            padding: 20px 24px;
            color: #FFFFFF;
            margin-bottom: 18px;
            box-shadow: 0 10px 25px -5px rgba(10, 25, 47, 0.18);
        }}
        .diab-page-header h1 {{
            margin: 0;
            font-size: 1.45rem;
            font-weight: 800;
            color: #FFFFFF !important;
            letter-spacing: -0.01em;
        }}
        .diab-page-header p {{
            margin: 6px 0 0 0;
            font-size: 0.87rem;
            color: #CFFAFE !important;
            line-height: 1.45;
        }}

        /* KPI Cards */
        .diab-kpi {{
            background-color: {card_bg};
            border: 1px solid {card_border};
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 4px 14px rgba(15, 41, 66, 0.05);
            transition: transform 0.18s ease, border-color 0.18s ease;
            height: 100%;
        }}
        .diab-kpi:hover {{
            transform: translateY(-2px);
            border-color: #06B6D4;
        }}
        .diab-kpi-label {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {text_muted};
        }}
        .diab-kpi-value {{
            font-size: 1.6rem;
            font-weight: 800;
            color: {text_main};
            margin-top: 6px;
            line-height: 1.15;
        }}
        .diab-kpi-sub {{
            font-size: 0.76rem;
            color: #0891B2;
            font-weight: 600;
            margin-top: 6px;
        }}

        /* Section Cards */
        .diab-card {{
            background-color: {card_bg};
            border: 1px solid {card_border};
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 14px;
            box-shadow: 0 4px 14px rgba(15, 41, 66, 0.04);
        }}
        .diab-card h3 {{
            margin: 0 0 8px 0;
            font-size: 1.02rem;
            font-weight: 700;
            color: {text_main};
        }}
        .diab-muted {{
            color: {text_muted};
            font-size: 0.85rem;
        }}

        /* Sidebar Brand & Footer */
        .sidebar-brand {{
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(34, 211, 238, 0.22);
            border-radius: 14px;
            padding: 14px;
            margin-bottom: 12px;
        }}
        .sidebar-brand-title {{
            font-size: 1.08rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            color: #FFFFFF !important;
        }}
        .sidebar-brand-title span {{
            color: #22D3EE !important;
        }}
        .sidebar-brand-sub {{
            font-size: 0.72rem;
            color: #94A3B8 !important;
            margin-top: 3px;
        }}
        .sidebar-footer {{
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 11px 13px;
            margin-top: 12px;
            font-size: 0.74rem;
            color: #CBD5E1 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, description: str, badge: str = "DIABETECH AI") -> None:
    st.markdown(
        f"""
        <div class="diab-page-header">
            <div style="font-size:0.7rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#67E8F9;margin-bottom:4px;">
                {badge}
            </div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    st.markdown(
        f"""
        <div class="diab-kpi">
            <div class="diab-kpi-label">{label}</div>
            <div class="diab-kpi-value">{value}</div>
            <div class="diab-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

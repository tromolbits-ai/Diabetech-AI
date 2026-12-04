"""Main Streamlit Cloud entrypoint for DIABETECH AI Healthcare Analytics Dashboard."""

import importlib.util
from pathlib import Path

import streamlit as st
from streamlit_option_menu import option_menu

from utils.data_loader import get_dataset_or_stop, get_dataset_overview
from utils.model_training import get_ml_bundle
from utils.ui import init_session_defaults, inject_custom_css

st.set_page_config(
    page_title="DIABETECH AI — Smarter Diabetes Analysis",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_defaults()
inject_custom_css()

PAGES_DIR = Path(__file__).resolve().parent / "pages"

MENU_ITEMS = [
    ("Overview Dashboard", "speedometer2", "1_Overview_Dashboard.py"),
    ("Data Exploration", "search", "2_Data_Exploration.py"),
    ("Dataset", "database", "3_Dataset.py"),
    ("Data Visualization", "bar-chart-line", "4_Data_Visualization.py"),
    ("ML Performance", "cpu", "5_ML_Performance.py"),
    ("AI Risk Prediction", "activity", "6_AI_Risk_Prediction.py"),
    ("AI Insight Generator", "stars", "7_AI_Insight_Generator.py"),
    ("AI Assistant", "robot", "8_AI_Assistant.py"),
    ("Prediction History", "clock-history", "9_Prediction_History.py"),
    ("Reports & Export", "file-earmark-arrow-down", "10_Reports_Export.py"),
    ("Settings", "gear", "11_Settings.py"),
]


def _load_page_module(filename: str):
    path = PAGES_DIR / filename
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Pre-validate dataset and cached ML resources gracefully
df = get_dataset_or_stop()
ov = get_dataset_overview(len(df), cache_buster=st.session_state.get("dataset_cache_buster", 0))
ml_meta = get_ml_bundle(st.session_state.get("ml_retrain_token", 0))["metadata"]

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">DIABETECH <span>AI</span></div>
            <div class="sidebar-brand-sub">Smarter Diabetes Analysis with AI</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected = option_menu(
        menu_title=None,
        options=[m[0] for m in MENU_ITEMS],
        icons=[m[1] for m in MENU_ITEMS],
        default_index=0,
        styles={
            "container": {
                "padding": "0!important",
                "background-color": "transparent",
            },
            "icon": {"color": "#22D3EE", "font-size": "15px"},
            "nav-link": {
                "font-size": "13px",
                "font-weight": "500",
                "text-align": "left",
                "margin": "3px 0px",
                "padding": "9px 12px",
                "border-radius": "10px",
                "color": "#CBD5E1",
                "transition": "all 0.18s ease",
                "--hover-color": "rgba(6, 182, 212, 0.16)",
            },
            "nav-link-selected": {
                "background": "linear-gradient(90deg, #06B6D4 0%, #0284C7 100%)",
                "color": "#FFFFFF",
                "font-weight": "700",
                "box-shadow": "0 4px 12px rgba(6, 182, 212, 0.28)",
            },
        },
    )

    st.markdown(
        f"""
        <div class="sidebar-footer">
            <div style="font-weight:700;color:#67E8F9;margin-bottom:3px;">● Dataset Aktif</div>
            <div><code>{ov['dataset_file']}</code> ({ov['total_rows']:,} baris)</div>
            <div style="margin-top:4px;">Best ML: <b>{ml_meta['best_model']['short_name'] if 'short_name' in ml_meta['best_model'] else ml_meta['best_model']['name']}</b></div>
            <div style="margin-top:6px;opacity:0.75;font-size:0.68rem;">DIABETECH AI v1.0.0 • Edukasi &amp; Riset</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

active_file = next(m[2] for m in MENU_ITEMS if m[0] == selected)
page_module = _load_page_module(active_file)
page_module.render()

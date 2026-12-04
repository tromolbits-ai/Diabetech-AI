"""Page 11: Settings & System Status."""

import streamlit as st

from utils.data_loader import get_dataset_or_stop, get_dataset_overview
from utils.database import get_storage_status
from utils.model_training import get_ml_bundle
from utils.ui import inject_custom_css, render_kpi_card, render_page_header


def render() -> None:
    df = get_dataset_or_stop()
    buster = st.session_state.get("dataset_cache_buster", 0)
    retrain_token = st.session_state.get("ml_retrain_token", 0)

    ov = get_dataset_overview(len(df), cache_buster=buster)
    ml_meta = get_ml_bundle(retrain_token)["metadata"]
    storage = get_storage_status()

    render_page_header(
        "Settings & Configuration",
        "Pengaturan tema Light/Dark, preferensi tabel dan visualisasi, status dataset asli, status model Machine Learning, serta kontrol cache.",
    )

    # Status KPIs
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card("Status Dataset", "Aktif & Valid", f"{ov['dataset_file']} ({ov['total_rows']:,} baris)")
    with s2:
        render_kpi_card("Status Model ML", "4 Pipeline Siap", f"Terbaik: {ml_meta['best_model']['name']}")
    with s3:
        render_kpi_card("Versi Aplikasi", "v1.0.0", "DIABETECH AI Cloud Edition")
    with s4:
        render_kpi_card("Penyimpanan Riwayat", storage["label"], "Prediction & Chat DB")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Pengaturan Tampilan & Preferensi")
        theme_choice = st.radio(
            "Tema Dashboard (Light / Dark Mode)",
            ["Light", "Dark"],
            index=0 if st.session_state.get("theme_mode", "Light") == "Light" else 1,
            horizontal=True,
        )
        if theme_choice != st.session_state.get("theme_mode"):
            st.session_state["theme_mode"] = theme_choice
            st.rerun()

        page_size = st.selectbox(
            "Jumlah Baris Default Tabel Dataset",
            [10, 20, 50, 100],
            index=[10, 20, 50, 100].index(st.session_state.get("table_page_size", 20)),
        )
        st.session_state["table_page_size"] = page_size

        chart_h = st.slider(
            "Tinggi Grafik Visualisasi (px)",
            min_value=280,
            max_value=520,
            step=20,
            value=int(st.session_state.get("chart_height", 370)),
        )
        st.session_state["chart_height"] = chart_h

        show_notes = st.checkbox(
            "Tampilkan keterangan interpretasi di bawah grafik",
            value=bool(st.session_state.get("show_chart_captions", True)),
        )
        st.session_state["show_chart_captions"] = show_notes

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Refresh Dataset", use_container_width=True):
                st.cache_data.clear()
                st.session_state["dataset_cache_buster"] = buster + 1
                st.success("Cache dataset dibersihkan dan dimuat ulang dari CSV asli.")
                st.rerun()
        with b2:
            if st.button("Reset Pengaturan", use_container_width=True):
                st.session_state["theme_mode"] = "Light"
                st.session_state["table_page_size"] = 20
                st.session_state["chart_height"] = 370
                st.session_state["show_chart_captions"] = True
                st.success("Pengaturan dikembalikan ke bawaan.")
                st.rerun()

    with right:
        st.subheader("Informasi Aplikasi, Dataset & Model")
        st.markdown(
            f"""
            <div class="diab-card">
                <h3>DIABETECH AI — v1.0.0</h3>
                <p style="font-size:0.85rem;margin-bottom:8px;"><b>Tagline:</b> Smarter Diabetes Analysis with Artificial Intelligence</p>
                <p style="font-size:0.85rem;margin-bottom:8px;"><b>Penelitian:</b> Visualisasi dan Klasifikasi Risiko Diabetes Menggunakan Algoritma Support Vector Machine, Naive Bayes, Decision Tree, dan Random Forest.</p>
                <hr style="margin:10px 0;opacity:0.2;">
                <p style="font-size:0.83rem;margin-bottom:4px;"><b>File Dataset:</b> <code>{ov['relative_path']}</code> ({ov['total_rows']:,} baris × {ov['total_columns']} kolom)</p>
                <p style="font-size:0.83rem;margin-bottom:4px;"><b>Outcome 0 / Outcome 1:</b> {ov['outcome_0_count']:,} ({ov['outcome_0_pct']}%) / {ov['outcome_1_count']:,} ({ov['outcome_1_pct']}%)</p>
                <p style="font-size:0.83rem;margin-bottom:4px;"><b>Terakhir Training ML:</b> <code>{ml_meta['trained_at']}</code> (Random State {ml_meta['random_state']})</p>
                <p style="font-size:0.83rem;margin-bottom:0;"><b>Catatan Persistensi:</b> {storage['note']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    st.set_page_config(page_title="Settings | DIABETECH AI", layout="wide")
    inject_custom_css()
    render()

"""Page 2: Data Exploration."""

import streamlit as st

from utils.data_loader import (
    FEATURE_COLUMNS,
    get_dataset_or_stop,
    get_dataset_overview,
    get_descriptive_statistics,
)
from utils.reports import build_dataset_csv
from utils.ui import inject_custom_css, is_dark_mode, render_kpi_card, render_page_header
from utils.visualization import plot_feature_boxplot, plot_feature_histogram


def render() -> None:
    df = get_dataset_or_stop()
    buster = st.session_state.get("dataset_cache_buster", 0)
    ov = get_dataset_overview(len(df), cache_buster=buster)
    stats_df = get_descriptive_statistics(cache_buster=buster)
    dark = is_dark_mode()

    render_page_header(
        "Data Exploration",
        "Eksplorasi interaktif seluruh 3.000 observasi dengan pencarian, filter multikriteria, statistik deskriptif, dan distribusi fitur.",
    )

    if st.button("Reset Filter"):
        for k in ["exp_search", "exp_outcome", "exp_age", "exp_glu", "exp_bmi"]:
            if k in st.session_state:
                del st.session_state[k]
        st.rerun()

    f1, f2, f3 = st.columns([2, 1, 1])
    with f1:
        search_q = st.text_input("Cari data di seluruh kolom", key="exp_search", placeholder="Ketik angka, misal 179 atau 38.0...")
    with f2:
        outcome_opt = st.selectbox("Filter Outcome", ["Semua", "0 (Tidak Diabetes)", "1 (Diabetes)"], key="exp_outcome")
    with f3:
        max_preview = st.selectbox("Baris Preview", [20, 50, 100, 300, 3000], index=1)

    s1, s2, s3 = st.columns(3)
    with s1:
        age_range = st.slider("Filter Age (Tahun)", int(df["Age"].min()), int(df["Age"].max()), (int(df["Age"].min()), int(df["Age"].max())), key="exp_age")
    with s2:
        glu_range = st.slider("Filter Glucose (mg/dL)", float(df["Glucose"].min()), float(df["Glucose"].max()), (float(df["Glucose"].min()), float(df["Glucose"].max())), key="exp_glu")
    with s3:
        bmi_range = st.slider("Filter BMI (kg/m²)", float(df["BMI"].min()), float(df["BMI"].max()), (float(df["BMI"].min()), float(df["BMI"].max())), key="exp_bmi")

    filtered = df[
        (df["Age"] >= age_range[0]) & (df["Age"] <= age_range[1]) &
        (df["Glucose"] >= glu_range[0]) & (df["Glucose"] <= glu_range[1]) &
        (df["BMI"] >= bmi_range[0]) & (df["BMI"] <= bmi_range[1])
    ].copy()

    if outcome_opt.startswith("0"):
        filtered = filtered[filtered["Outcome"] == 0]
    elif outcome_opt.startswith("1"):
        filtered = filtered[filtered["Outcome"] == 1]

    if search_q.strip():
        q = search_q.strip().lower()
        mask = filtered.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
        filtered = filtered[mask]

    # Info KPIs
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Baris Terfilter", f"{len(filtered):,}", f"dari {ov['total_rows']:,} baris")
    with k2:
        render_kpi_card("Jumlah Kolom", f"{ov['total_columns']}", "8 fitur + 1 target")
    with k3:
        render_kpi_card("Missing Values", f"{ov['missing_values']}", "100% lengkap")
    with k4:
        render_kpi_card("Duplikasi Data", f"{ov['duplicate_rows']}", "0 baris duplikat")
    with k5:
        pct_match = round((len(filtered) / len(df)) * 100, 1) if len(df) else 0
        render_kpi_card("Cakupan Filter", f"{pct_match}%", "Proporsi data tampil")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    d_col1, d_col2 = st.columns([3, 1])
    with d_col1:
        st.subheader("Tabel Preview Dataset")
    with d_col2:
        st.download_button(
            "Download Dataset CSV",
            data=build_dataset_csv(),
            file_name="data_kel_visdat.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.dataframe(filtered.head(max_preview), use_container_width=True, height=360)

    st.subheader("Statistik Deskriptif Lengkap")
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    st.subheader("Distribusi Setiap Fitur")
    chosen_feat = st.selectbox("Pilih fitur untuk dianalisis distribusinya", FEATURE_COLUMNS, index=1)
    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(plot_feature_histogram(filtered if len(filtered) > 0 else df, chosen_feat, dark_mode=dark), use_container_width=True)
    with c_right:
        st.plotly_chart(plot_feature_boxplot(filtered if len(filtered) > 0 else df, chosen_feat, dark_mode=dark), use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Data Exploration | DIABETECH AI", layout="wide")
    inject_custom_css()
    render()

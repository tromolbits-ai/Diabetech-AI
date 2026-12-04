"""Page 4: Comprehensive Interactive Data Visualization."""

import streamlit as st

from utils.data_loader import (
    FEATURE_COLUMNS,
    get_correlation_data,
    get_dataset_or_stop,
    get_group_summaries,
)
from utils.ui import inject_custom_css, is_dark_mode, render_page_header
from utils.visualization import (
    plot_correlation_heatmap,
    plot_feature_boxplot,
    plot_feature_histogram,
    plot_group_comparison,
    plot_outcome_bar,
    plot_outcome_donut,
    plot_scatter_vars,
)


def render() -> None:
    df = get_dataset_or_stop()
    buster = st.session_state.get("dataset_cache_buster", 0)
    dark = is_dark_mode()
    h = st.session_state.get("chart_height", 370)
    show_notes = st.session_state.get("show_chart_captions", True)

    corr_df, corr_rank = get_correlation_data(cache_buster=buster)
    groups = get_group_summaries(cache_buster=buster)

    render_page_header(
        "Data Visualization Studio",
        "Visualisasi interaktif lengkap dari data aktual: Outcome, seluruh distribusi atribut, Box Plot, Scatter Plot antarvariabel, dan Correlation Heatmap.",
    )

    tabs = st.tabs(
        [
            "1. Outcome & Distribusi Fitur",
            "2. Analisis Glucose, BMI, Age & BP",
            "3. Box Plot & Scatter Antarvariabel",
            "4. Correlation Heatmap",
        ]
    )

    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_outcome_donut(df, dark_mode=dark, height=h), use_container_width=True)
        with c2:
            st.plotly_chart(plot_outcome_bar(df, dark_mode=dark, height=h), use_container_width=True)

        st.subheader("Distribusi Seluruh Atribut Numerik")
        bins = st.slider("Jumlah Bins Histogram", 10, 40, 24)
        grid_pairs = [
            ("Glucose", "BMI"),
            ("Age", "BloodPressure"),
            ("Insulin", "Pregnancies"),
            ("SkinThickness", "DiabetesPedigreeFunction"),
        ]
        for left_f, right_f in grid_pairs:
            ca, cb = st.columns(2)
            with ca:
                st.plotly_chart(plot_feature_histogram(df, left_f, nbins=bins, dark_mode=dark, height=340), use_container_width=True)
            with cb:
                st.plotly_chart(plot_feature_histogram(df, right_f, nbins=bins, dark_mode=dark, height=340), use_container_width=True)

    with tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_feature_boxplot(df, "Glucose", dark_mode=dark, height=h), use_container_width=True)
            if show_notes:
                st.caption("Glucose vs Outcome: Rata-rata dan median Glucose pasien Outcome 1 jauh lebih tinggi dibanding Outcome 0.")
        with c2:
            st.plotly_chart(plot_feature_boxplot(df, "BMI", dark_mode=dark, height=h), use_container_width=True)
            if show_notes:
                st.caption("BMI vs Outcome: Kelompok Outcome 1 memiliki distribusi BMI yang bergeser lebih tinggi.")

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(plot_scatter_vars(df, "Glucose", "BMI", dark_mode=dark, height=h), use_container_width=True)
        with c4:
            st.plotly_chart(plot_scatter_vars(df, "Age", "Glucose", dark_mode=dark, height=h), use_container_width=True)

        c5, c6 = st.columns(2)
        with c5:
            st.plotly_chart(
                plot_group_comparison(groups["age_groups"], "Kelompok Usia", "Kelompok Usia vs Outcome", dark_mode=dark, height=340),
                use_container_width=True,
            )
        with c6:
            st.plotly_chart(
                plot_group_comparison(groups["bmi_categories"], "Kategori BMI", "Kategori WHO BMI vs Outcome", dark_mode=dark, height=340),
                use_container_width=True,
            )

    with tabs[2]:
        st.subheader("Eksplorasi Interaktif Box Plot & Scatter Plot Antarvariabel")
        s1, s2, s3 = st.columns(3)
        with s1:
            box_var = st.selectbox("Variabel Box Plot (vs Outcome)", FEATURE_COLUMNS, index=1)
        with s2:
            scatter_x = st.selectbox("Variabel Sumbu X (Scatter)", FEATURE_COLUMNS, index=7)
        with s3:
            scatter_y = st.selectbox("Variabel Sumbu Y (Scatter)", FEATURE_COLUMNS, index=1)

        out_filter = st.radio("Filter Kelas pada Scatter Plot", ["Semua Data (3.000)", "Hanya Outcome 0", "Hanya Outcome 1"], horizontal=True)
        scatter_df = df
        if out_filter == "Hanya Outcome 0":
            scatter_df = df[df["Outcome"] == 0]
        elif out_filter == "Hanya Outcome 1":
            scatter_df = df[df["Outcome"] == 1]

        ca, cb = st.columns(2)
        with ca:
            st.plotly_chart(plot_feature_boxplot(df, box_var, dark_mode=dark, height=400), use_container_width=True)
        with cb:
            st.plotly_chart(plot_scatter_vars(scatter_df, scatter_x, scatter_y, dark_mode=dark, height=400), use_container_width=True)

    with tabs[3]:
        st.plotly_chart(plot_correlation_heatmap(corr_df, dark_mode=dark, height=520), use_container_width=True)
        st.subheader("Peringkat Korelasi Fitur terhadap Outcome")
        st.dataframe(corr_rank, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Data Visualization | DIABETECH AI", layout="wide")
    inject_custom_css()
    render()

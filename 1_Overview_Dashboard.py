"""Page 1: Overview Dashboard."""

import streamlit as st

from utils.data_loader import (
    get_correlation_data,
    get_dataset_or_stop,
    get_dataset_overview,
    get_descriptive_statistics,
    get_group_summaries,
)
from utils.model_training import get_ml_bundle
from utils.ui import inject_custom_css, is_dark_mode, render_kpi_card, render_page_header
from utils.visualization import (
    plot_feature_boxplot,
    plot_feature_histogram,
    plot_group_comparison,
    plot_outcome_bar,
    plot_outcome_donut,
)


def render() -> None:
    df = get_dataset_or_stop()
    buster = st.session_state.get("dataset_cache_buster", 0)
    retrain_token = st.session_state.get("ml_retrain_token", 0)
    dark = is_dark_mode()
    chart_h = st.session_state.get("chart_height", 360)

    ov = get_dataset_overview(len(df), cache_buster=buster)
    stats_df = get_descriptive_statistics(cache_buster=buster)
    _, corr_rank = get_correlation_data(cache_buster=buster)
    groups = get_group_summaries(cache_buster=buster)
    ml_meta = get_ml_bundle(retrain_token)["metadata"]

    render_page_header(
        "Overview Dashboard — DIABETECH AI",
        "Visualisasi dan Klasifikasi Risiko Diabetes Menggunakan Algoritma Support Vector Machine, Naive Bayes, Decision Tree, dan Random Forest.",
        badge="Smarter Diabetes Analysis with Artificial Intelligence",
    )

    # 5 Required KPI Cards
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total Dataset", f"{ov['total_rows']:,}", f"{ov['total_columns']} kolom asli")
    with c2:
        render_kpi_card("Diabetes Indicated", f"{ov['outcome_1_count']:,}", "Outcome = 1")
    with c3:
        render_kpi_card("No Diabetes Indicated", f"{ov['outcome_0_count']:,}", "Outcome = 0")
    with c4:
        render_kpi_card("Diabetes Percentage", f"{ov['outcome_1_pct']}%", f"Rasio {ov['imbalance_ratio']}:1")
    with c5:
        render_kpi_card("Missing Values", f"{ov['missing_values']}", f"Duplikat: {ov['duplicate_rows']}")

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # Row 1: Outcome & Glucose Distribution
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(plot_outcome_donut(df, dark_mode=dark, height=chart_h), use_container_width=True)
    with col_b:
        st.plotly_chart(plot_feature_histogram(df, "Glucose", dark_mode=dark, height=chart_h), use_container_width=True)

    # Row 2: BMI Distribution & Kelompok Usia
    col_c, col_d = st.columns(2)
    with col_c:
        st.plotly_chart(plot_feature_histogram(df, "BMI", dark_mode=dark, height=chart_h), use_container_width=True)
    with col_d:
        st.plotly_chart(
            plot_group_comparison(
                groups["age_groups"],
                "Kelompok Usia",
                "Distribusi Outcome Berdasarkan Kelompok Usia",
                dark_mode=dark,
                height=chart_h,
            ),
            use_container_width=True,
        )

    # Row 3: Perbandingan Glucose & BMI berdasarkan Outcome
    col_e, col_f = st.columns(2)
    with col_e:
        st.plotly_chart(plot_feature_boxplot(df, "Glucose", dark_mode=dark, height=chart_h), use_container_width=True)
    with col_f:
        st.plotly_chart(plot_feature_boxplot(df, "BMI", dark_mode=dark, height=chart_h), use_container_width=True)

    # Row 4: Outcome Bar + Short Insight + Descriptive Summary
    left, right = st.columns([1.2, 1.8])
    with left:
        st.plotly_chart(plot_outcome_bar(df, dark_mode=dark, height=340), use_container_width=True)
    with right:
        top_corr = corr_rank.iloc[0]
        second_corr = corr_rank.iloc[1]
        best_m = ml_meta["best_model"]
        top_age = groups["age_groups"].sort_values("Persentase Diabetes (%)", ascending=False).iloc[0]
        st.markdown(
            f"""
            <div class="diab-card">
                <h3>Insight Singkat dari Data Aktual</h3>
                <ul style="margin:0;padding-left:18px;line-height:1.7;font-size:0.87rem;">
                    <li><b>Integritas Dataset:</b> Sumber <code>{ov['dataset_file']}</code> memuat <b>{ov['total_rows']:,}</b> baris dengan <b>0 missing value</b> dan <b>0 data duplikat</b>.</li>
                    <li><b>Distribusi Kelas:</b> <b>{ov['outcome_0_count']:,} ({ov['outcome_0_pct']}%)</b> pasien Outcome 0 dan <b>{ov['outcome_1_count']:,} ({ov['outcome_1_pct']}%)</b> pasien Outcome 1.</li>
                    <li><b>Prediktor Terkuat:</b> <b>{top_corr['Fitur']}</b> (r = <code>{top_corr['Korelasi (r)']}</code>) dan <b>{second_corr['Fitur']}</b> (r = <code>{second_corr['Korelasi (r)']}</code>).</li>
                    <li><b>Kelompok Usia Risiko Tertinggi:</b> <b>{top_age['Kelompok Usia']}</b> dengan persentase diabetes <b>{top_age['Persentase Diabetes (%)']}%</b>.</li>
                    <li><b>Model Terbaik Multikriteria:</b> <b>{best_m['name']}</b> (Accuracy <b>{best_m['test_metrics']['accuracy']}%</b>, Recall <b>{best_m['test_metrics']['recall']}%</b>, F1-Score <b>{best_m['test_metrics']['f1_score']}%</b>).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Ringkasan Statistik Dataset (n = 3.000)")
    st.dataframe(stats_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Overview Dashboard | DIABETECH AI", layout="wide")
    inject_custom_css()
    render()

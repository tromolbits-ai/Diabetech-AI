"""Page 10: Reports & Export Center."""

import streamlit as st

from utils.reports import (
    build_dataset_csv,
    build_dataset_pdf,
    build_insight_pdf,
    build_insights_csv,
    build_ml_evaluation_csv,
    build_ml_pdf,
    build_predictions_csv,
    build_predictions_pdf,
    build_statistics_csv,
    build_statistics_pdf,
    build_visualization_pdf,
    build_visualization_summary_csv,
)
from utils.ui import inject_custom_css, render_page_header


def render() -> None:
    retrain_token = st.session_state.get("ml_retrain_token", 0)

    render_page_header(
        "Reports & Export Center",
        "Unduh 6 jenis laporan penelitian DIABETECH AI dalam format CSV maupun PDF yang dihasilkan langsung dari data aktual.",
    )

    report_items = [
        {
            "title": "1. Dataset Report",
            "desc": "Data mentah asli data_kel_visdat.csv (3.000 baris × 9 kolom) beserta ringkasan struktur variabel.",
            "csv_fn": build_dataset_csv,
            "csv_name": "data_kel_visdat.csv",
            "pdf_fn": build_dataset_pdf,
            "pdf_name": "diabetech_dataset_report.pdf",
        },
        {
            "title": "2. Statistical Analysis Report",
            "desc": "Statistik deskriptif lengkap (Mean, Median, Std, Q1, Q3, Min, Max) dan korelasi Pearson terhadap Outcome.",
            "csv_fn": build_statistics_csv,
            "csv_name": "diabetech_statistical_analysis.csv",
            "pdf_fn": build_statistics_pdf,
            "pdf_name": "diabetech_statistical_report.pdf",
        },
        {
            "title": "3. Visualization Report",
            "desc": "Rekapitulasi distribusi segmen Usia, Kategori WHO BMI, Kadar Glukosa, dan Tekanan Darah per Outcome.",
            "csv_fn": build_visualization_summary_csv,
            "csv_name": "diabetech_visualization_summary.csv",
            "pdf_fn": build_visualization_pdf,
            "pdf_name": "diabetech_visualization_report.pdf",
        },
        {
            "title": "4. Machine Learning Report",
            "desc": "Evaluasi lengkap SVM, Naive Bayes, Decision Tree, Random Forest (Hold-out 20%, 10-Fold CV, Confusion Matrix).",
            "csv_fn": lambda: build_ml_evaluation_csv(retrain_token),
            "csv_name": "diabetech_ml_evaluation.csv",
            "pdf_fn": lambda: build_ml_pdf(retrain_token),
            "pdf_name": "diabetech_ml_report.pdf",
        },
        {
            "title": "5. Prediction Report",
            "desc": "Rekapitulasi riwayat prediksi risiko pasien beserta perbandingan hasil keempat algoritma.",
            "csv_fn": build_predictions_csv,
            "csv_name": "diabetech_prediction_history.csv",
            "pdf_fn": build_predictions_pdf,
            "pdf_name": "diabetech_prediction_report.pdf",
        },
        {
            "title": "6. AI Insight Report",
            "desc": "9 bagian analisis otomatis dan kesimpulan penelitian dari AI Insight Generator.",
            "csv_fn": lambda: build_insights_csv(retrain_token),
            "csv_name": "diabetech_ai_insight.csv",
            "pdf_fn": lambda: build_insight_pdf(retrain_token),
            "pdf_name": "diabetech_ai_insight_report.pdf",
        },
    ]

    for i in range(0, len(report_items), 2):
        cols = st.columns(2)
        for j in range(2):
            item = report_items[i + j]
            with cols[j]:
                st.markdown(
                    f"""
                    <div class="diab-card">
                        <h3>{item['title']}</h3>
                        <p class="diab-muted" style="margin:0;">{item['desc']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                b1, b2 = st.columns(2)
                with b1:
                    st.download_button(
                        "Download CSV",
                        data=item["csv_fn"](),
                        file_name=item["csv_name"],
                        mime="text/csv",
                        key=f"csv_{i+j}",
                        use_container_width=True,
                    )
                with b2:
                    st.download_button(
                        "Download PDF",
                        data=item["pdf_fn"](),
                        file_name=item["pdf_name"],
                        mime="application/pdf",
                        key=f"pdf_{i+j}",
                        use_container_width=True,
                    )


if __name__ == "__main__":
    st.set_page_config(page_title="Reports & Export | DIABETECH AI", layout="wide")
    inject_custom_css()
    render()

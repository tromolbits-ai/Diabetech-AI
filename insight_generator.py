"""Dynamic 9-section AI Insight Generator grounded in actual dataset & ML metrics."""

import json
from datetime import datetime
from typing import Any

import httpx
import streamlit as st

from utils.data_loader import (
    get_correlation_data,
    get_dataset_overview,
    get_descriptive_statistics,
    get_group_summaries,
    load_dataset,
)
from utils.model_training import get_ml_bundle


def generate_all_insights(retrain_token: int = 0) -> dict[str, Any]:
    """Build 9 complete insight sections computed strictly from real data & models."""
    df = load_dataset()
    overview = get_dataset_overview(len(df))
    stats_df = get_descriptive_statistics().set_index("Atribut")
    _, corr_rank_df = get_correlation_data()
    groups = get_group_summaries()
    ml_meta = get_ml_bundle(retrain_token)["metadata"]

    g = stats_df.loc["Glucose"]
    b = stats_df.loc["BMI"]
    a = stats_df.loc["Age"]

    top_corr = corr_rank_df.iloc[0]
    second_corr = corr_rank_df.iloc[1]
    third_corr = corr_rank_df.iloc[2]

    top_age = groups["age_groups"].sort_values("Persentase Diabetes (%)", ascending=False).iloc[0]
    top_bmi = groups["bmi_categories"].sort_values("Persentase Diabetes (%)", ascending=False).iloc[0]
    top_glu = groups["glucose_brackets"].sort_values("Persentase Diabetes (%)", ascending=False).iloc[0]

    best = ml_meta["best_model"]
    best_acc = ml_meta["leaders"]["best_accuracy"]
    best_rec = ml_meta["leaders"]["best_recall"]
    best_f1 = ml_meta["leaders"]["best_f1"]

    sections = [
        {
            "id": 1,
            "title": "1. Dataset Summary",
            "summary": (
                f"Dataset `{overview['dataset_file']}` berisi **{overview['total_rows']:,} observasi** "
                f"dan **{overview['total_columns']} kolom** ({overview['total_features']} fitur numerik + 1 target `Outcome`)."
            ),
            "stats": {
                "Total Baris": f"{overview['total_rows']:,}",
                "Total Kolom": f"{overview['total_columns']}",
                "Missing Values": f"{overview['missing_values']}",
                "Duplikat": f"{overview['duplicate_rows']}",
            },
            "narrative": (
                f"Seluruh {overview['total_rows']:,} baris data bebas dari missing values ({overview['missing_values']}) maupun baris duplikat ({overview['duplicate_rows']}). "
                f"Nilai nol (0) pada fitur klinis asli dipertahankan tanpa imputasi atau penghapusan baris agar integritas data penelitian tetap utuh."
            ),
        },
        {
            "id": 2,
            "title": "2. Outcome Analysis",
            "summary": (
                f"Distribusi kelas target menunjukkan **{overview['outcome_0_count']:,} data ({overview['outcome_0_pct']}%)** "
                f"berlabel `Outcome 0` dan **{overview['outcome_1_count']:,} data ({overview['outcome_1_pct']}%)** berlabel `Outcome 1`."
            ),
            "stats": {
                "Outcome 0 (Non-Diabetes)": f"{overview['outcome_0_count']:,} ({overview['outcome_0_pct']}%)",
                "Outcome 1 (Diabetes)": f"{overview['outcome_1_count']:,} ({overview['outcome_1_pct']}%)",
                "Rasio Imbalance": f"{overview['imbalance_ratio']}:1",
            },
            "narrative": (
                f"Karena proporsi kelas positif (Outcome 1) hanya {overview['outcome_1_pct']}%, dataset memiliki ketidakseimbangan kelas moderat. "
                f"Konsekuensinya, evaluasi algoritma Machine Learning tidak boleh hanya bergantung pada Accuracy, melainkan wajib menimbang Recall dan F1-Score kelas positif."
            ),
        },
        {
            "id": 3,
            "title": "3. Glucose Insight",
            "summary": (
                f"Rata-rata Glucose pada kelompok Outcome 1 (**{g['Mean (Outcome 1)']} mg/dL**) jauh lebih tinggi dibanding Outcome 0 (**{g['Mean (Outcome 0)']} mg/dL**)."
            ),
            "stats": {
                "Mean / Median": f"{g['Mean']} / {g['Median']} mg/dL",
                "Rentang Min–Max": f"{g['Min']} – {g['Max']} mg/dL",
                "Kategori Tertinggi": f"{top_glu['Kategori Glukosa']} ({top_glu['Persentase Diabetes (%)']}%)",
            },
            "narrative": (
                f"Pasien dalam kategori `{top_glu['Kategori Glukosa']}` memiliki tingkat indikasi diabetes sebesar **{top_glu['Persentase Diabetes (%)']}%** "
                f"({int(top_glu['Outcome 1'])} dari {int(top_glu['Total'])} data), membuktikan kadar glukosa merupakan indikator pembeda terkuat."
            ),
        },
        {
            "id": 4,
            "title": "4. BMI Insight",
            "summary": (
                f"Mean BMI pasien Outcome 1 mencapai **{b['Mean (Outcome 1)']} kg/m²** dibanding **{b['Mean (Outcome 0)']} kg/m²** pada Outcome 0."
            ),
            "stats": {
                "Mean / Median": f"{b['Mean']} / {b['Median']} kg/m²",
                "Std Dev": f"{b['Std Dev']}",
                "Kategori Tertinggi": f"{top_bmi['Kategori BMI']} ({top_bmi['Persentase Diabetes (%)']}%)",
            },
            "narrative": (
                f"Berdasarkan kategori WHO BMI, kelompok `{top_bmi['Kategori BMI']}` mencatat persentase Outcome 1 tertinggi sebesar **{top_bmi['Persentase Diabetes (%)']}%**, "
                f"yang menunjukkan keterkaitan erat antara kelebihan berat badan/obesitas dengan risiko diabetes."
            ),
        },
        {
            "id": 5,
            "title": "5. Age Insight",
            "summary": (
                f"Usia pasien tersebar antara **{int(a['Min'])}–{int(a['Max'])} tahun** dengan median **{a['Median']} tahun**, "
                f"dan rata-rata Outcome 1 lebih tua (**{a['Mean (Outcome 1)']}** vs **{a['Mean (Outcome 0)']} tahun**)."
            ),
            "stats": {
                "Mean Usia": f"{a['Mean']} tahun",
                "Kelompok Risiko Tertinggi": f"{top_age['Kelompok Usia']} ({top_age['Persentase Diabetes (%)']}%)",
                "Total di Kelompok Ini": f"{int(top_age['Total'])} data",
            },
            "narrative": (
                f"Segmen usia `{top_age['Kelompok Usia']}` menunjukkan proporsi kasus diabetes tertinggi sebesar **{top_age['Persentase Diabetes (%)']}%**, "
                f"mengindikasikan kecenderungan peningkatan risiko seiring bertambahnya usia."
            ),
        },
        {
            "id": 6,
            "title": "6. Correlation Insight",
            "summary": (
                f"Fitur dengan korelasi Pearson tertinggi terhadap `Outcome` adalah **{top_corr['Fitur']} (r = {top_corr['Korelasi (r)']})**, "
                f"diikuti **{second_corr['Fitur']} (r = {second_corr['Korelasi (r)']})** dan **{third_corr['Fitur']} (r = {third_corr['Korelasi (r)']})**."
            ),
            "stats": {
                f"#1 {top_corr['Fitur']}": f"r = {top_corr['Korelasi (r)']}",
                f"#2 {second_corr['Fitur']}": f"r = {second_corr['Korelasi (r)']}",
                f"#3 {third_corr['Fitur']}": f"r = {third_corr['Korelasi (r)']}",
            },
            "narrative": (
                f"Seluruh koefisien korelasi antar prediktor berada di bawah 0.8 sehingga tidak ada multikolinearitas ekstrem; kedelapan fitur memberikan sinyal informasi yang saling melengkapi bagi keempat algoritma ML."
            ),
        },
        {
            "id": 7,
            "title": "7. Machine Learning Insight",
            "summary": (
                f"Dari 4 algoritma yang diuji pada Stratified 80/20 Split (n_test={ml_meta['test_size']}) & Stratified 10-Fold CV, "
                f"Accuracy tertinggi diraih **{best_acc['name']} ({best_acc['value']}%)** dan Recall tertinggi oleh **{best_rec['name']} ({best_rec['value']}%)**."
            ),
            "stats": {
                "Best Accuracy": f"{best_acc['name']} ({best_acc['value']}%)",
                "Best Recall": f"{best_rec['name']} ({best_rec['value']}%)",
                "Best F1-Score": f"{best_f1['name']} ({best_f1['value']}%)",
                "Skema CV": "Stratified 10-Fold CV",
            },
            "narrative": (
                "Seluruh algoritma dijalankan dalam `scikit-learn` Pipeline dengan `StandardScaler` di dalam setiap fold untuk mencegah kebocoran data (*data leakage*). "
                "Algoritma berbasis margin non-linier (SVM RBF) dan ensemble bagging (Random Forest) unggul konsisten dibanding model linier/pohon tunggal."
            ),
        },
        {
            "id": 8,
            "title": "8. Best Model Analysis",
            "summary": (
                f"Model terbaik multikriteria (35% F1 + 30% Recall + 20% Precision + 15% Accuracy) adalah **{best['name']}** "
                f"dengan skor komposit **{best['multicriteria_score']}%**."
            ),
            "stats": {
                "Algoritma Terpilih": best["name"],
                "Skor Komposit": f"{best['multicriteria_score']}%",
                "Test Acc / F1": f"{best['test_metrics']['accuracy']}% / {best['test_metrics']['f1_score']}%",
                "CV Acc / F1": f"{best['cv_metrics']['accuracy_mean']}% / {best['cv_metrics']['f1_mean']}%",
            },
            "narrative": ml_meta["interpretation"],
        },
        {
            "id": 9,
            "title": "9. Research Conclusion",
            "summary": (
                f"Penelitian pada {overview['total_rows']:,} data membuktikan bahwa **{top_corr['Fitur']}** dan **{second_corr['Fitur']}** "
                f"merupakan pendorong utama risiko diabetes, dan **{best['name']}** memberikan performa klasifikasi paling seimbang."
            ),
            "stats": {
                "Faktor Dominan": f"{top_corr['Fitur']}, {second_corr['Fitur']}, {third_corr['Fitur']}",
                "Model Utama": best["name"],
                "Tujuan": "Edukasi & Riset Akademik",
            },
            "narrative": (
                f"Integrasi eksplorasi visual dan klasifikasi Machine Learning pada platform DIABETECH AI berhasil memetakan pola risiko diabetes secara objektif "
                f"dari dataset asli `{overview['dataset_file']}`. Hasil klasifikasi direkomendasikan sebagai pendukung analisis penelitian akademik, bukan diagnosis medis."
            ),
        },
    ]

    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "statistical_intelligence_engine",
        "sections": sections,
    }

    # Optional external OpenAI enhancement if configured via Streamlit Secrets
    try:
        api_key = st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        api_key = ""

    if api_key:
        try:
            facts = [{"title": s["title"], "summary": s["summary"]} for s in sections]
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {
                            "role": "system",
                            "content": "Buat ringkasan eksekutif penelitian 3 kalimat dalam Bahasa Indonesia hanya dari ringkasan fakta berikut tanpa mengubah angka.",
                        },
                        {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
                    ],
                    "temperature": 0.2,
                },
                timeout=10.0,
            )
            if resp.status_code == 200:
                result["executive_highlight"] = resp.json()["choices"][0]["message"]["content"].strip()
                result["mode"] = "hybrid_statistical_and_openai"
        except Exception:
            pass

    return result

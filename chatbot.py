"""Grounded DIABETECH AI Assistant chatbot engine using actual dataset, ML, and predictions."""

from utils.data_loader import (
    get_correlation_data,
    get_dataset_overview,
    get_descriptive_statistics,
    get_group_summaries,
    load_dataset,
)
from utils.database import load_prediction_history
from utils.insight_generator import generate_all_insights
from utils.model_training import get_ml_bundle


def answer_user_question(user_message: str, retrain_token: int = 0) -> str:
    """Answer user question strictly based on live dataset, ML evaluation, and prediction history."""
    q = user_message.lower().strip()
    df = load_dataset()
    overview = get_dataset_overview(len(df))
    stats = get_descriptive_statistics().set_index("Atribut")
    _, corr_rank = get_correlation_data()
    groups = get_group_summaries()
    ml = get_ml_bundle(retrain_token)["metadata"]
    models_by_key = {m["key"]: m for m in ml["models"]}

    if any(k in q for k in ["prediksi saya", "hasil prediksi", "prediksi terakhir", "riwayat prediksi"]):
        history = load_prediction_history()
        if not history:
            return (
                "Belum ada riwayat prediksi tersimpan. Silakan buka halaman **AI Risk Prediction**, "
                "masukkan 8 atribut kesehatan, lalu tekan **Predict Risk**."
            )
        p = history[0]
        return (
            f"**Hasil Prediksi Terbaru (`{p['prediction_code']}`, {p['created_at']}):**\n"
            f"- **Model Utama ({p['primary_model']}):** Outcome **{p['primary_prediction']}** (Probabilitas: `{p['primary_probability']}%`)\n"
            f"- **4 Algoritma:** SVM=`{p['svm_prediction']}` ({p['svm_probability']}%), Naive Bayes=`{p['nb_prediction']}` ({p['nb_probability']}%), "
            f"Decision Tree=`{p['dt_prediction']}` ({p['dt_probability']}%), Random Forest=`{p['rf_prediction']}` ({p['rf_probability']}%)\n"
            f"- **Konsensus:** {p['consensus']}"
        )

    if any(k in q for k in ["confusion matrix", "matriks konfusi", "false negative", "false positive", "tp", "tn"]):
        lines = [
            f"- **{m['name']}**: TN=`{m['confusion_matrix']['tn']}`, FP=`{m['confusion_matrix']['fp']}`, "
            f"FN=`{m['confusion_matrix']['fn']}`, TP=`{m['confusion_matrix']['tp']}`"
            for m in ml["models"]
        ]
        return (
            f"**Hasil Confusion Matrix (Data Uji `n={ml['test_size']}`):**\n"
            + "\n".join(lines)
            + "\n\n- **TN/TP** adalah prediksi benar; **FP** adalah alarm palsu (Outcome 0 diprediksi 1); "
            "**FN** adalah kasus risiko Outcome 1 yang terlewat (*missed risk*)."
        )

    if any(k in q for k in ["recall terbaik", "recall paling", "sensitivitas"]):
        br = ml["leaders"]["best_recall"]
        lines = "\n".join(
            f"- **{m['name']}**: Test Recall `{m['test_metrics']['recall']}%` | 10-Fold CV Recall `{m['cv_metrics']['recall_mean']}%`"
            for m in ml["models"]
        )
        return f"**Algoritma dengan Recall Terbaik (Hold-out Test):** **{br['name']} ({br['value']}%)**\n\n{lines}"

    if any(k in q for k in ["accuracy terbaik", "akurasi terbaik", "model terbaik", "algoritma terbaik"]):
        ba = ml["leaders"]["best_accuracy"]
        bm = ml["best_model"]
        return (
            f"- **Accuracy Tertinggi:** **{ba['name']} ({ba['value']}%)**\n"
            f"- **Model Terbaik Multikriteria:** **{bm['name']}** dengan skor komposit `{bm['multicriteria_score']}%` "
            f"(Acc `{bm['test_metrics']['accuracy']}%`, Prec `{bm['test_metrics']['precision']}%`, Recall `{bm['test_metrics']['recall']}%`, F1 `{bm['test_metrics']['f1_score']}%`)."
        )

    if any(k in q for k in ["bandingkan", "perbandingan", "svm dan random forest", "svm vs random forest", "evaluasi", "keempat algoritma"]):
        rows = "\n".join(
            f"- **{m['name']}**: Acc `{m['test_metrics']['accuracy']}%` | Prec `{m['test_metrics']['precision']}%` | Recall `{m['test_metrics']['recall']}%` | F1 `{m['test_metrics']['f1_score']}%` | CV Acc `{m['cv_metrics']['accuracy_mean']}%`"
            for m in ml["models"]
        )
        svm = models_by_key["svm"]
        rf = models_by_key["random_forest"]
        return (
            f"**Perbandingan 4 Algoritma ML (Split 80/20 + Stratified 10-Fold CV):**\n{rows}\n\n"
            f"**Ringkasan SVM vs Random Forest:** SVM unggul pada Hold-out Accuracy (`{svm['test_metrics']['accuracy']}%` vs `{rf['test_metrics']['accuracy']}%`) "
            f"dan F1 (`{svm['test_metrics']['f1_score']}%`), sedangkan Random Forest unggul tipis pada 10-Fold CV Recall (`{rf['cv_metrics']['recall_mean']}%` vs `{svm['cv_metrics']['recall_mean']}%`)."
        )

    if any(k in q for k in ["korelasi", "variabel yang paling", "paling berpengaruh", "paling tinggi"]):
        lines = "\n".join(
            f"{i + 1}. **{row['Fitur']}**: r = `{row['Korelasi (r)']}` ({row['Arah']}, {row['Kekuatan']})"
            for i, (_, row) in enumerate(corr_rank.iterrows())
        )
        top = corr_rank.iloc[0]
        return f"**Korelasi Fitur terhadap `Outcome`:**\n{lines}\n\n**Tertinggi:** **{top['Fitur']}** (`r = {top['Korelasi (r)']}`)."

    if any(k in q for k in ["glucose", "glukosa"]):
        g = stats.loc["Glucose"]
        b_lines = "\n".join(
            f"- {r['Kategori Glukosa']}: {int(r['Total'])} data (Tingkat diabetes **{r['Persentase Diabetes (%)']}%**)"
            for _, r in groups["glucose_brackets"].iterrows()
        )
        return (
            f"**Distribusi & Pola Glucose (`n={overview['total_rows']:,}`):**\n"
            f"- Mean: `{g['Mean']}` mg/dL | Median: `{g['Median']}` | Std: `{g['Std Dev']}` | Rentang: `{g['Min']}–{g['Max']}`\n"
            f"- Rata-rata Outcome 0 = `{g['Mean (Outcome 0)']}` vs Outcome 1 = `{g['Mean (Outcome 1)']}` mg/dL\n\n{b_lines}"
        )

    if any(k in q for k in ["bmi", "berat badan", "obesitas"]):
        b = stats.loc["BMI"]
        c_lines = "\n".join(
            f"- {r['Kategori BMI']}: {int(r['Total'])} data (Tingkat diabetes **{r['Persentase Diabetes (%)']}%**)"
            for _, r in groups["bmi_categories"].iterrows()
        )
        return (
            f"**Analisis BMI (`n={overview['total_rows']:,}`):**\n"
            f"- Mean: `{b['Mean']}` kg/m² | Median: `{b['Median']}` | Rentang: `{b['Min']}–{b['Max']}`\n"
            f"- Outcome 0 = `{b['Mean (Outcome 0)']}` vs Outcome 1 = `{b['Mean (Outcome 1)']}` kg/m²\n\n{c_lines}"
        )

    if any(k in q for k in ["usia", "umur", "age"]):
        a = stats.loc["Age"]
        a_lines = "\n".join(
            f"- {r['Kelompok Usia']}: {int(r['Total'])} data (Tingkat diabetes **{r['Persentase Diabetes (%)']}%**)"
            for _, r in groups["age_groups"].iterrows()
        )
        return (
            f"**Analisis Usia (`Age`):** Mean `{a['Mean']}` thn, Median `{a['Median']}` thn, Rentang `{int(a['Min'])}–{int(a['Max'])}` thn.\n\n{a_lines}"
        )

    if any(k in q for k in ["jumlah data diabetes", "outcome 0", "outcome 1", "distribusi outcome", "total dataset", "berapa jumlah", "berapa baris"]):
        return (
            f"**Statistik Dataset `{overview['dataset_file']}`:**\n"
            f"- **Total Data:** `{overview['total_rows']:,}` baris × `{overview['total_columns']}` kolom\n"
            f"- **Outcome 0 (Tidak Terindikasi Diabetes):** `{overview['outcome_0_count']:,}` data (`{overview['outcome_0_pct']}%`)\n"
            f"- **Outcome 1 (Terindikasi Diabetes):** `{overview['outcome_1_count']:,}` data (`{overview['outcome_1_pct']}%`)\n"
            f"- **Missing Values:** `{overview['missing_values']}` | **Duplikat:** `{overview['duplicate_rows']}`"
        )

    if any(k in q for k in ["kesimpulan", "rangkuman", "hasil penelitian", "insight"]):
        ins = generate_all_insights(retrain_token)
        last = ins["sections"][-1]
        return f"**{last['title']}**\n\n{last['summary']}\n\n{last['narrative']}"

    domain_terms = [
        "diabetes", "dataset", "data", "outcome", "glucose", "bmi", "age", "usia",
        "insulin", "blood", "skin", "pregnancies", "pedigree", "svm", "naive bayes",
        "decision tree", "random forest", "model", "algoritma", "akurasi", "accuracy",
        "recall", "precision", "f1", "prediksi", "risiko", "korelasi", "confusion", "matrix",
    ]
    if not any(t in q for t in domain_terms):
        return (
            "Maaf, pertanyaan tersebut berada di luar cakupan penelitian **DIABETECH AI**. "
            "Saya hanya menjawab berdasarkan dataset asli `data_kel_visdat.csv` (3.000 data), hasil evaluasi 4 algoritma ML, "
            "serta riwayat prediksi yang tersimpan."
        )

    top = corr_rank.iloc[0]
    bm = ml["best_model"]
    return (
        f"Ringkasan cepat dari data aktual (`{overview['dataset_file']}`, n={overview['total_rows']:,}):\n"
        f"- **Outcome 0:** {overview['outcome_0_count']:,} ({overview['outcome_0_pct']}%) | **Outcome 1:** {overview['outcome_1_count']:,} ({overview['outcome_1_pct']}%)\n"
        f"- **Korelasi Tertinggi:** {top['Fitur']} (r = `{top['Korelasi (r)']}`)\n"
        f"- **Model Terbaik Multikriteria:** {bm['name']} (Acc `{bm['test_metrics']['accuracy']}%`, F1 `{bm['test_metrics']['f1_score']}%`)"
    )

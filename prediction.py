"""Real-time multi-model risk prediction helper using trained scikit-learn Pipelines."""

from datetime import datetime
from typing import Any

import pandas as pd

from utils.data_loader import FEATURE_COLUMNS, load_dataset
from utils.model_training import MODEL_SPECS, get_ml_bundle


def run_prediction(user_input: dict[str, float | int], retrain_token: int = 0) -> dict[str, Any]:
    """Predict diabetes risk simultaneously across SVM, Naive Bayes, Decision Tree, and Random Forest."""
    bundle = get_ml_bundle(retrain_token)
    meta = bundle["metadata"]
    pipelines = bundle["pipelines"]
    best_key = meta["best_model"]["key"]

    df_input = pd.DataFrame([user_input])[FEATURE_COLUMNS]
    df_ref = load_dataset()

    models_out = []
    positive_votes = 0

    for key, spec in MODEL_SPECS.items():
        pipe = pipelines[key]
        pred = int(pipe.predict(df_input)[0])
        prob_pos = None
        prob_neg = None
        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba(df_input)[0]
            prob_neg = round(float(probs[0]) * 100, 2)
            prob_pos = round(float(probs[1]) * 100, 2)
        if pred == 1:
            positive_votes += 1

        models_out.append(
            {
                "key": key,
                "name": spec["name"],
                "short_name": spec["short_name"],
                "prediction": pred,
                "label": "Terindikasi Risiko Diabetes (Outcome 1)" if pred == 1 else "Tidak Terindikasi (Outcome 0)",
                "probability_positive": prob_pos,
                "probability_negative": prob_neg,
                "is_primary": key == best_key,
            }
        )

    primary = next(m for m in models_out if m["is_primary"])

    if positive_votes == 4:
        consensus = "Konsensus Penuh (4/4): Seluruh algoritma memprediksi Risiko Diabetes (Outcome 1)"
    elif positive_votes == 0:
        consensus = "Konsensus Penuh (0/4): Seluruh algoritma memprediksi Tidak Terindikasi (Outcome 0)"
    else:
        consensus = f"Prediksi Beragam: {positive_votes}/4 algoritma memprediksi Outcome 1, {4 - positive_votes}/4 memprediksi Outcome 0"

    comparisons = []
    for col in ["Glucose", "BMI", "Age", "BloodPressure", "Insulin", "DiabetesPedigreeFunction"]:
        val = float(user_input[col])
        m0 = float(df_ref.loc[df_ref["Outcome"] == 0, col].mean())
        m1 = float(df_ref.loc[df_ref["Outcome"] == 1, col].mean())
        comparisons.append(
            {
                "Fitur": col,
                "Input Anda": val,
                "Rata-rata Outcome 0": round(m0, 2),
                "Rata-rata Outcome 1": round(m1, 2),
                "Lebih Dekat Ke": "Outcome 1 (Diabetes)" if abs(val - m1) < abs(val - m0) else "Outcome 0 (Non-Diabetes)",
            }
        )

    explanation = (
        f"Model utama ({primary['name']}) memprediksi **{primary['label']}**"
        + (f" dengan probabilitas kelas positif **{primary['probability_positive']}%**." if primary["probability_positive"] is not None else ".")
        + f" {consensus}. "
        f"Dibandingkan rata-rata dataset asli (n=3.000): Glucose input = {user_input['Glucose']} "
        f"(Outcome 0: {comparisons[0]['Rata-rata Outcome 0']}, Outcome 1: {comparisons[0]['Rata-rata Outcome 1']}); "
        f"BMI input = {user_input['BMI']} (Outcome 0: {comparisons[1]['Rata-rata Outcome 0']}, Outcome 1: {comparisons[1]['Rata-rata Outcome 1']}); "
        f"Age input = {user_input['Age']} thn."
    )

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pred_code = f"PRED-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    return {
        "prediction_code": pred_code,
        "created_at": now_str,
        "input": user_input,
        "models": models_out,
        "primary_model": primary,
        "positive_votes": positive_votes,
        "consensus": consensus,
        "comparisons": comparisons,
        "explanation": explanation,
        "disclaimer": (
            "Disclaimer Medis: Hasil klasifikasi ini dihasilkan oleh model Machine Learning untuk tujuan "
            "edukasi dan penelitian akademik, BUKAN merupakan diagnosis medis klinis."
        ),
    }

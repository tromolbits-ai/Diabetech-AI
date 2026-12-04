"""Page 6: AI Risk Prediction."""

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.database import save_prediction_record
from utils.prediction import run_prediction
from utils.ui import inject_custom_css, is_dark_mode, render_page_header


def render() -> None:
    dark = is_dark_mode()
    retrain_token = st.session_state.get("ml_retrain_token", 0)

    render_page_header(
        "AI Risk Prediction",
        "Masukkan 8 atribut klinis pasien untuk menjalankan klasifikasi simultan menggunakan 4 model Machine Learning terlatih.",
    )

    if "pred_inputs" not in st.session_state:
        st.session_state["pred_inputs"] = {
            "Pregnancies": 2,
            "Glucose": 120.0,
            "BloodPressure": 72.0,
            "SkinThickness": 22.0,
            "Insulin": 95.0,
            "BMI": 31.5,
            "DiabetesPedigreeFunction": 0.45,
            "Age": 36,
        }

    p1, p2, p3 = st.columns([1, 1, 2])
    with p1:
        if st.button("Isi Profil Risiko Rendah", use_container_width=True):
            st.session_state["pred_inputs"] = {
                "Pregnancies": 1, "Glucose": 92.0, "BloodPressure": 68.0, "SkinThickness": 16.0,
                "Insulin": 72.0, "BMI": 23.8, "DiabetesPedigreeFunction": 0.24, "Age": 26,
            }
            st.rerun()
    with p2:
        if st.button("Isi Profil Risiko Tinggi", use_container_width=True):
            st.session_state["pred_inputs"] = {
                "Pregnancies": 5, "Glucose": 176.0, "BloodPressure": 82.0, "SkinThickness": 26.0,
                "Insulin": 185.0, "BMI": 38.4, "DiabetesPedigreeFunction": 0.89, "Age": 46,
            }
            st.rerun()

    defaults = st.session_state["pred_inputs"]
    with st.form("prediction_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=int(defaults["Pregnancies"]))
            insulin = st.number_input("Insulin (mu U/ml)", min_value=0.0, max_value=900.0, value=float(defaults["Insulin"]))
        with c2:
            glucose = st.number_input("Glucose (mg/dL)", min_value=0.0, max_value=350.0, value=float(defaults["Glucose"]))
            bmi = st.number_input("BMI (kg/m²)", min_value=0.0, max_value=80.0, value=float(defaults["BMI"]), step=0.1)
        with c3:
            bp = st.number_input("BloodPressure (mm Hg)", min_value=0.0, max_value=220.0, value=float(defaults["BloodPressure"]))
            dpf = st.number_input("DiabetesPedigreeFunction", min_value=0.0, max_value=3.5, value=float(defaults["DiabetesPedigreeFunction"]), step=0.01)
        with c4:
            skin = st.number_input("SkinThickness (mm)", min_value=0.0, max_value=120.0, value=float(defaults["SkinThickness"]))
            age = st.number_input("Age (Tahun)", min_value=1, max_value=120, value=int(defaults["Age"]))

        b1, b2 = st.columns([2, 1])
        with b1:
            submitted = st.form_submit_button("Predict Risk", type="primary", use_container_width=True)
        with b2:
            reset_clicked = st.form_submit_button("Reset Form", use_container_width=True)

    if reset_clicked:
        st.session_state["pred_inputs"] = {
            "Pregnancies": 2, "Glucose": 120.0, "BloodPressure": 72.0, "SkinThickness": 22.0,
            "Insulin": 95.0, "BMI": 31.5, "DiabetesPedigreeFunction": 0.45, "Age": 36,
        }
        st.session_state["latest_prediction"] = None
        st.rerun()

    if submitted:
        payload = {
            "Pregnancies": int(pregnancies),
            "Glucose": float(glucose),
            "BloodPressure": float(bp),
            "SkinThickness": float(skin),
            "Insulin": float(insulin),
            "BMI": float(bmi),
            "DiabetesPedigreeFunction": float(dpf),
            "Age": int(age),
        }
        st.session_state["pred_inputs"] = payload
        with st.spinner("Menjalankan klasifikasi melalui 4 Pipeline ML..."):
            res = run_prediction(payload, retrain_token=retrain_token)
            res["saved_to_db"] = False
            st.session_state["latest_prediction"] = res

    res = st.session_state.get("latest_prediction")
    if res:
        primary = res["primary_model"]
        if primary["prediction"] == 1:
            st.error(f"### {primary['label']} — Probabilitas Risiko: {primary['probability_positive']}% ({primary['name']})")
        else:
            st.success(f"### {primary['label']} — Probabilitas Risiko: {primary['probability_positive']}% ({primary['name']})")

        st.info(f"**{res['consensus']}**")

        cols = st.columns(4)
        for idx, m in enumerate(res["models"]):
            with cols[idx]:
                tag = " (UTAMA)" if m["is_primary"] else ""
                st.metric(
                    label=f"{m['short_name']}{tag}",
                    value=f"Outcome {m['prediction']}",
                    delta=f"Prob. Diabetes: {m['probability_positive']}%",
                )

        left, right = st.columns(2)
        with left:
            prob_df = pd.DataFrame(
                [
                    {
                        "Algoritma": m["short_name"],
                        "Probabilitas Risiko (%)": m["probability_positive"] or 0.0,
                        "Prediksi": f"Outcome {m['prediction']}",
                    }
                    for m in res["models"]
                ]
            )
            fig = px.bar(
                prob_df,
                x="Algoritma",
                y="Probabilitas Risiko (%)",
                color="Prediksi",
                text="Probabilitas Risiko (%)",
                color_discrete_map={"Outcome 0": "#06B6D4", "Outcome 1": "#E11D48"},
                title="Perbandingan Probabilitas Risiko 4 Algoritma",
            )
            fig.update_layout(
                height=340,
                yaxis_range=[0, 105],
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0" if dark else "#0F172A"),
            )
            st.plotly_chart(fig, use_container_width=True)

        with right:
            st.markdown("**Perbandingan Input terhadap Rata-rata Dataset Asli**")
            st.dataframe(pd.DataFrame(res["comparisons"]), use_container_width=True, hide_index=True)

        st.markdown(res["explanation"])
        st.warning(res["disclaimer"])

        s_col1, s_col2 = st.columns([1.5, 2.5])
        with s_col1:
            if res.get("saved_to_db"):
                st.success(f"Tersimpan dengan kode `{res['prediction_code']}`.")
            else:
                if st.button("Simpan Hasil ke Riwayat Database", type="primary", use_container_width=True):
                    save_prediction_record(res)
                    res["saved_to_db"] = True
                    st.session_state["latest_prediction"] = res
                    st.rerun()


if __name__ == "__main__":
    st.set_page_config(page_title="AI Risk Prediction | DIABETECH AI", layout="wide")
    inject_custom_css()
    render()

"""Page 9: Prediction History."""

from datetime import datetime
import pandas as pd
import streamlit as st

from utils.database import delete_prediction_by_id, get_storage_status, load_prediction_history
from utils.reports import build_predictions_csv
from utils.ui import inject_custom_css, render_kpi_card, render_page_header


def render() -> None:
    render_page_header(
        "Prediction History",
        "Riwayat lengkap seluruh klasifikasi risiko diabetes beserta input kesehatan, hasil keempat algoritma, filter tanggal/hasil, dan ekspor CSV.",
    )

    storage = get_storage_status()
    records = load_prediction_history()

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Total Prediksi", f"{len(records)}", "Tersimpan di database")
    with c2:
        pos_cnt = sum(1 for r in records if int(r.get("primary_prediction", 0)) == 1)
        render_kpi_card("Hasil Outcome 1", f"{pos_cnt}", "Terindikasi risiko diabetes")
    with c3:
        render_kpi_card("Status Penyimpanan", storage["label"], "Backend database aktif")

    st.info(storage["note"])

    if not records:
        st.warning("Belum ada riwayat prediksi yang tersimpan. Lakukan simulasi pada menu **AI Risk Prediction** terlebih dahulu.")
        st.download_button(
            "Download Template CSV Riwayat",
            data=build_predictions_csv(),
            file_name="diabetech_prediction_history.csv",
            mime="text/csv",
        )
        return

    df_hist = pd.DataFrame(records)
    df_hist["date_only"] = pd.to_datetime(df_hist["created_at"], errors="coerce").dt.date

    # Filters: Date Range, Outcome Result, Search
    f1, f2, f3, f4 = st.columns([1.4, 1, 1.3, 1])
    with f1:
        valid_dates = df_hist["date_only"].dropna()
        min_d = valid_dates.min() if len(valid_dates) else datetime.today().date()
        max_d = valid_dates.max() if len(valid_dates) else datetime.today().date()
        date_range = st.date_input("Filter Tanggal", value=(min_d, max_d))
    with f2:
        res_filter = st.selectbox("Filter Hasil Utama", ["Semua", "Outcome 0", "Outcome 1"])
    with f3:
        search_txt = st.text_input("Cari Kode / Model", placeholder="PRED-...")
    with f4:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        st.download_button(
            "Download CSV",
            data=build_predictions_csv(),
            file_name="diabetech_prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

    filtered = df_hist.copy()
    if isinstance(date_range, tuple) and len(date_range) == 2:
        d_start, d_end = date_range
        filtered = filtered[(filtered["date_only"] >= d_start) & (filtered["date_only"] <= d_end)]
    if res_filter == "Outcome 0":
        filtered = filtered[filtered["primary_prediction"] == 0]
    elif res_filter == "Outcome 1":
        filtered = filtered[filtered["primary_prediction"] == 1]
    if search_txt.strip():
        q = search_txt.strip().lower()
        filtered = filtered[
            filtered["prediction_code"].str.lower().str.contains(q)
            | filtered["primary_model"].str.lower().str.contains(q)
        ]

    display_cols = [
        "id", "prediction_code", "created_at", "glucose", "bmi", "age",
        "svm_prediction", "nb_prediction", "dt_prediction", "rf_prediction",
        "primary_model", "primary_prediction", "primary_probability",
    ]
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

    # Detail & Delete
    if len(filtered) > 0:
        st.subheader("Detail & Manajemen Catatan Prediksi")
        codes = filtered["prediction_code"].tolist()
        chosen_code = st.selectbox("Pilih Kode Prediksi", codes)
        row = filtered[filtered["prediction_code"] == chosen_code].iloc[0]

        d_left, d_right = st.columns([3, 1])
        with d_left:
            st.markdown(
                f"""
                - **Kode:** `{row['prediction_code']}` | **Waktu:** `{row['created_at']}`
                - **Input Kesehatan:** Pregnancies=`{row['pregnancies']}`, Glucose=`{row['glucose']}`, BP=`{row['blood_pressure']}`, Skin=`{row['skin_thickness']}`, Insulin=`{row['insulin']}`, BMI=`{row['bmi']}`, DPF=`{row['diabetes_pedigree_function']}`, Age=`{row['age']}`
                - **Hasil 4 Algoritma:** SVM=`{row['svm_prediction']}` ({row['svm_probability']}%), NB=`{row['nb_prediction']}` ({row['nb_probability']}%), DT=`{row['dt_prediction']}` ({row['dt_probability']}%), RF=`{row['rf_prediction']}` ({row['rf_probability']}%)
                - **Konsensus:** {row['consensus']}
                - **Penjelasan:** {row['explanation']}
                """
            )
        with d_right:
            if st.button("Hapus Riwayat Ini", type="secondary", use_container_width=True):
                delete_prediction_by_id(int(row["id"]))
                st.success(f"Riwayat `{chosen_code}` dihapus.")
                st.rerun()


if __name__ == "__main__":
    st.set_page_config(page_title="Prediction History | DIABETECH AI", layout="wide")
    inject_custom_css()
    render()

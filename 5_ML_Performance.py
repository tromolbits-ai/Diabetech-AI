"""Page 5: Machine Learning Performance & Evaluation."""

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.model_training import get_ml_bundle
from utils.ui import inject_custom_css, is_dark_mode, render_kpi_card, render_page_header
from utils.visualization import plot_confusion_matrix_fig, plot_ml_metrics_bar, plot_ml_radar


def render() -> None:
    dark = is_dark_mode()
    retrain_token = st.session_state.get("ml_retrain_token", 0)
    bundle = get_ml_bundle(retrain_token)
    meta = bundle["metadata"]

    render_page_header(
        "Machine Learning Performance",
        "Evaluasi komparatif Support Vector Machine (RBF), Gaussian Naive Bayes, Decision Tree, dan Random Forest pada dataset asli tanpa data leakage.",
    )

    best = meta["best_model"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Model Terbaik Multikriteria", best["name"], f"Skor Komposit {best['multicriteria_score']}%")
    with c2:
        render_kpi_card("Data Training (80%)", f"{meta['train_size']:,}", f"Random State = {meta['random_state']}")
    with c3:
        render_kpi_card("Data Testing (20%)", f"{meta['test_size']:,}", "Stratified Split")
    with c4:
        render_kpi_card("Metode Evaluasi", f"{meta['cv_folds']}-Fold CV", "Pipeline StandardScaler")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Action bar for retraining
    r_left, r_right = st.columns([3.5, 1])
    with r_left:
        st.info(f"**Strategi Validasi:** {meta['split_strategy']} | Terakhir dilatih: `{meta['trained_at']}`")
    with r_right:
        if st.button("Latih Ulang 4 Model", use_container_width=True):
            st.session_state["ml_retrain_token"] = retrain_token + 1
            st.rerun()

    # Comparison Table
    st.subheader("Tabel Performa 4 Algoritma (Hold-out Test & 10-Fold Stratified CV)")
    table_rows = []
    for m in meta["models"]:
        tm = m["test_metrics"]
        cv = m["cv_metrics"]
        table_rows.append(
            {
                "Algoritma": m["name"],
                "Accuracy (%)": tm["accuracy"],
                "Precision (%)": tm["precision"],
                "Recall (%)": tm["recall"],
                "F1-Score (%)": tm["f1_score"],
                "ROC-AUC (%)": tm["roc_auc"],
                "10-Fold CV Acc (%)": f"{cv['accuracy_mean']} ± {cv['accuracy_std']}",
                "10-Fold CV F1 (%)": f"{cv['f1_mean']} ± {cv['f1_std']}",
                "Skor Multikriteria (%)": m["multicriteria_score"],
            }
        )
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    # Bar & Radar Charts
    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(plot_ml_metrics_bar(meta["models"], dark_mode=dark), use_container_width=True)
    with ch2:
        st.plotly_chart(plot_ml_radar(meta["models"], dark_mode=dark), use_container_width=True)

    # Confusion Matrix & Classification Report
    st.subheader("Confusion Matrix & Classification Report")
    model_names = [m["name"] for m in meta["models"]]
    chosen_name = st.selectbox("Pilih Algoritma untuk Inspeksi Detail", model_names, index=model_names.index(best["name"]))
    active = next(m for m in meta["models"] if m["name"] == chosen_name)

    cm_col, cr_col = st.columns([1, 1.3])
    with cm_col:
        st.plotly_chart(plot_confusion_matrix_fig(active["confusion_matrix"], active["name"], dark_mode=dark), use_container_width=True)
    with cr_col:
        st.markdown(f"**Classification Report — {active['name']}**")
        st.caption(active["algorithm_desc"])
        cr_rows = []
        for cls_name in ["Outcome 0", "Outcome 1", "macro avg", "weighted avg"]:
            row = active["classification_report"].get(cls_name)
            if row:
                cr_rows.append(
                    {
                        "Kelas": cls_name,
                        "Precision (%)": round(row["precision"] * 100, 2),
                        "Recall (%)": round(row["recall"] * 100, 2),
                        "F1-Score (%)": round(row["f1-score"] * 100, 2),
                        "Support": int(row["support"]),
                    }
                )
        st.dataframe(pd.DataFrame(cr_rows), use_container_width=True, hide_index=True)

    # Feature Importance (Random Forest)
    rf = next((m for m in meta["models"] if m["key"] == "random_forest"), None)
    if rf and rf.get("feature_importance"):
        imp_df = pd.DataFrame(rf["feature_importance"])
        fig_imp = px.bar(
            imp_df.sort_values("importance", ascending=True),
            x="importance",
            y="feature",
            orientation="h",
            title="Feature Importance (Random Forest)",
            color_discrete_sequence=["#06B6D4"],
        )
        fig_imp.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown(
        f"""
        <div class="diab-card">
            <h3>Interpretasi Hasil Evaluasi</h3>
            <p style="margin:0;font-size:0.88rem;line-height:1.6;">{meta['interpretation']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    st.set_page_config(page_title="ML Performance | DIABETECH AI", layout="wide")
    inject_custom_css()
    render()

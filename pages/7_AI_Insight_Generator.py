"""Page 7: AI Insight Generator."""

import streamlit as st

from utils.insight_generator import generate_all_insights
from utils.reports import build_insight_pdf, build_insights_csv
from utils.ui import inject_custom_css, render_page_header


def render() -> None:
    retrain_token = st.session_state.get("ml_retrain_token", 0)

    render_page_header(
        "AI Insight Generator",
        "Menghasilkan 9 bagian analisis penelitian otomatis dari dataset asli data_kel_visdat.csv, pola korelasi, dan evaluasi 4 model Machine Learning.",
    )

    if st.session_state.get("latest_insight") is None:
        st.session_state["latest_insight"] = generate_all_insights(retrain_token)

    c1, c2, c3 = st.columns([1.4, 1, 1])
    with c1:
        if st.button("Generate AI Insights", type="primary", use_container_width=True):
            with st.spinner("Menganalisis dataset aktual dan metrik model..."):
                st.session_state["latest_insight"] = generate_all_insights(retrain_token)
                st.rerun()
    with c2:
        st.download_button(
            "Export Insight (PDF)",
            data=build_insight_pdf(retrain_token),
            file_name="diabetech_ai_insight.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with c3:
        st.download_button(
            "Export Insight (CSV)",
            data=build_insights_csv(retrain_token),
            file_name="diabetech_ai_insight.csv",
            mime="text/csv",
            use_container_width=True,
        )

    insight = st.session_state["latest_insight"]
    st.caption(f"Dihasilkan pada: `{insight['generated_at']}` | Engine: `{insight['mode']}`")

    if insight.get("executive_highlight"):
        st.info(f"**Ringkasan Eksekutif AI:** {insight['executive_highlight']}")

    for sec in insight["sections"]:
        with st.expander(sec["title"], expanded=True):
            st.markdown(sec["summary"])
            stat_cols = st.columns(len(sec["stats"]))
            for idx, (label, val) in enumerate(sec["stats"].items()):
                with stat_cols[idx]:
                    st.metric(label=label, value=str(val))
            st.markdown(sec["narrative"])


if __name__ == "__main__":
    st.set_page_config(page_title="AI Insight Generator | DIABETECH AI", layout="wide")
    inject_custom_css()
    render()

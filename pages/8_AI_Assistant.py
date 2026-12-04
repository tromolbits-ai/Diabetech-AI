"""Page 8: DIABETECH AI Assistant Chatbot."""

from datetime import datetime
import streamlit as st

from utils.chatbot import answer_user_question
from utils.database import clear_chat_entries, load_chat_history, save_chat_entry
from utils.ui import inject_custom_css, render_page_header

SUGGESTED_QUESTIONS = [
    "Berapa jumlah data diabetes?",
    "Apa variabel yang paling berkorelasi dengan Outcome?",
    "Bagaimana distribusi Glucose?",
    "Algoritma mana yang memiliki Recall terbaik?",
    "Jelaskan hasil Confusion Matrix.",
    "Apa kesimpulan analisis dataset?",
    "Jelaskan hasil prediksi saya.",
]


def render() -> None:
    retrain_token = st.session_state.get("ml_retrain_token", 0)

    render_page_header(
        "DIABETECH AI Assistant",
        "Chatbot analitik interaktif yang menjawab pertanyaan berdasarkan dataset asli, korelasi, evaluasi 4 algoritma ML, dan riwayat prediksi Anda.",
    )

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = load_chat_history()

    top_l, top_r = st.columns([3, 1])
    with top_l:
        st.markdown("**Suggested Questions (Klik untuk bertanya langsung):**")
    with top_r:
        if st.button("Hapus Percakapan", use_container_width=True):
            clear_chat_entries()
            st.session_state["chat_messages"] = []
            st.rerun()

    sq_cols = st.columns(3)
    selected_prompt = None
    for idx, q in enumerate(SUGGESTED_QUESTIONS):
        with sq_cols[idx % 3]:
            if st.button(q, key=f"sq_{idx}", use_container_width=True):
                selected_prompt = q

    st.divider()

    # Conversation Area
    if not st.session_state["chat_messages"]:
        with st.chat_message("assistant"):
            st.markdown(
                "Halo! Saya **DIABETECH AI Assistant**. Saya terhubung langsung ke dataset `data_kel_visdat.csv` (3.000 data) "
                "dan hasil evaluasi 4 model ML (SVM, Naive Bayes, Decision Tree, Random Forest). Silakan pilih pertanyaan di atas atau ketik pertanyaan Anda di bawah."
            )

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["message"])

    # Chat Input (also supports form/send button feel cleanly)
    user_text = st.chat_input("Ketik pertanyaan tentang dataset, korelasi, ML, atau prediksi...")
    final_prompt = selected_prompt or user_text

    if final_prompt:
        now_u = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state["chat_messages"].append({"role": "user", "message": final_prompt, "created_at": now_u})
        save_chat_entry("user", final_prompt, now_u)

        reply = answer_user_question(final_prompt, retrain_token=retrain_token)
        now_b = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state["chat_messages"].append({"role": "assistant", "message": reply, "created_at": now_b})
        save_chat_entry("assistant", reply, now_b)
        st.rerun()


if __name__ == "__main__":
    st.set_page_config(page_title="AI Assistant | DIABETECH AI", layout="wide")
    inject_custom_css()
    render()

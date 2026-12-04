"""Page 3: Dataset Schema, Dictionary, Pagination & Complete Table."""

import math
import pandas as pd
import streamlit as st

from utils.data_loader import ALL_COLUMNS, get_dataset_or_stop, get_dataset_overview
from utils.reports import build_dataset_csv
from utils.ui import inject_custom_css, render_kpi_card, render_page_header


def render() -> None:
    df = get_dataset_or_stop()
    buster = st.session_state.get("dataset_cache_buster", 0)
    ov = get_dataset_overview(len(df), cache_buster=buster)

    render_page_header(
        "Dataset Asli — data_kel_visdat.csv",
        "Kamus variabel lengkap (tipe data, jumlah nilai unik, missing values, statistik per kolom, dan arti klinis) serta tabel data berhalaman.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Nama File", ov["dataset_file"], ov["relative_path"])
    with c2:
        render_kpi_card("Total Baris", f"{ov['total_rows']:,}", "Tanpa data sintetis")
    with c3:
        render_kpi_card("Total Kolom", f"{ov['total_columns']}", "8 fitur + Outcome")
    with c4:
        render_kpi_card("Integritas", "100% Bersih", f"Missing: {ov['missing_values']} | Dup: {ov['duplicate_rows']}")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Column Dictionary & Search
    col_head, col_btn = st.columns([3, 1])
    with col_head:
        st.subheader("Detail & Statistik Setiap Variabel")
    with col_btn:
        st.download_button(
            "Ekspor CSV Asli",
            data=build_dataset_csv(),
            file_name="data_kel_visdat.csv",
            mime="text/csv",
            use_container_width=True,
        )

    col_search = st.text_input("Cari nama kolom atau deskripsi variabel", placeholder="Contoh: Glucose, BMI, Outcome...")
    meta_df = pd.DataFrame(ov["columns_meta"])
    if col_search.strip():
        q = col_search.strip().lower()
        meta_df = meta_df[
            meta_df["Kolom"].str.lower().str.contains(q) | meta_df["Deskripsi"].str.lower().str.contains(q)
        ]
    st.dataframe(meta_df, use_container_width=True, hide_index=True)

    # Full Dataset Table with Filters & Pagination
    st.subheader("Tabel Dataset Lengkap (3.000 Baris)")
    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    with f1:
        row_search = st.text_input("Filter/Cari nilai baris", key="ds_row_search", placeholder="Cari angka...")
    with f2:
        out_filter = st.selectbox("Outcome", ["Semua", "0", "1"], key="ds_out_filter")
    with f3:
        sort_col = st.selectbox("Urutkan Kolom", ["Index Asli"] + ALL_COLUMNS)
    with f4:
        page_size = st.selectbox(
            "Baris per Halaman",
            [10, 20, 50, 100],
            index=[10, 20, 50, 100].index(st.session_state.get("table_page_size", 20)),
        )

    view_df = df.copy()
    view_df.insert(0, "Row_ID", range(1, len(view_df) + 1))

    if out_filter in ("0", "1"):
        view_df = view_df[view_df["Outcome"] == int(out_filter)]
    if row_search.strip():
        q = row_search.strip().lower()
        mask = view_df.astype(str).apply(lambda c: c.str.lower().str.contains(q, regex=False)).any(axis=1)
        view_df = view_df[mask]
    if sort_col != "Index Asli":
        view_df = view_df.sort_values(by=sort_col, ascending=True)

    total_filtered = len(view_df)
    total_pages = max(1, math.ceil(total_filtered / page_size))
    p1, p2 = st.columns([1, 3])
    with p1:
        current_page = st.number_input("Halaman", min_value=1, max_value=total_pages, value=1, step=1)
    with p2:
        st.info(f"Menampilkan halaman **{current_page}** dari **{total_pages}** ({total_filtered:,} baris terfilter dari 3.000 baris).")

    start = (current_page - 1) * page_size
    end = start + page_size
    st.dataframe(view_df.iloc[start:end], use_container_width=True, hide_index=True, height=420)


if __name__ == "__main__":
    st.set_page_config(page_title="Dataset | DIABETECH AI", layout="wide")
    inject_custom_css()
    render()

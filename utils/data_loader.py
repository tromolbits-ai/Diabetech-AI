"""Authentic dataset loader and statistical computation utilities for DIABETECH AI."""

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRIMARY_DATASET = PROJECT_ROOT / "dataset" / "data_kel_visdat.csv"
FALLBACK_DATASET = PROJECT_ROOT / "data_kel_visdat.csv"

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COLUMN = "Outcome"
ALL_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

ATTRIBUTE_DESCRIPTIONS = {
    "Pregnancies": "Jumlah kehamilan yang dialami pasien (kali).",
    "Glucose": "Konsentrasi glukosa plasma 2 jam pada tes toleransi glukosa oral (mg/dL).",
    "BloodPressure": "Tekanan darah diastolik (mm Hg).",
    "SkinThickness": "Ketebalan lipatan kulit triseps (mm).",
    "Insulin": "Kadar insulin serum 2 jam (mu U/ml).",
    "BMI": "Indeks Massa Tubuh / Body Mass Index (kg/m²).",
    "DiabetesPedigreeFunction": "Skor probabilitas riwayat genetik/silsilah diabetes keluarga.",
    "Age": "Usia pasien dalam tahun.",
    "Outcome": "Variabel target indikasi diabetes (0 = Tidak Terindikasi, 1 = Terindikasi).",
}


def resolve_dataset_path() -> Path:
    """Resolve relative path to data_kel_visdat.csv or raise FileNotFoundError."""
    if PRIMARY_DATASET.exists():
        return PRIMARY_DATASET
    if FALLBACK_DATASET.exists():
        return FALLBACK_DATASET
    raise FileNotFoundError(
        "Dataset asli 'data_kel_visdat.csv' tidak ditemukan pada folder 'dataset/' maupun root proyek. "
        "Harap tempatkan file CSV asli terlebih dahulu."
    )


@st.cache_data(show_spinner="Memuat dataset asli data_kel_visdat.csv...")
def load_dataset(cache_buster: int = 0) -> pd.DataFrame:
    """Load authentic data_kel_visdat.csv without modifying rows, columns, or zero values."""
    _ = cache_buster
    csv_path = resolve_dataset_path()
    df = pd.read_csv(csv_path)
    missing_cols = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan pada CSV: {missing_cols}")
    if len(df) == 0:
        raise ValueError("Dataset kosong (0 baris).")
    return df[ALL_COLUMNS].copy()


def get_dataset_or_stop() -> pd.DataFrame:
    """Load dataset for Streamlit pages with graceful error display if missing."""
    buster = st.session_state.get("dataset_cache_buster", 0)
    try:
        return load_dataset(cache_buster=buster)
    except Exception as exc:
        st.error(f"Gagal memuat dataset asli `data_kel_visdat.csv`: {exc}")
        st.stop()


@st.cache_data
def get_dataset_overview(df_len: int = 3000, cache_buster: int = 0) -> dict[str, Any]:
    """Compute dataset overview metrics directly from the loaded CSV."""
    _ = df_len
    df = load_dataset(cache_buster=cache_buster)
    total_rows = int(len(df))
    total_cols = int(len(df.columns))
    vc = df["Outcome"].value_counts().to_dict()
    o0 = int(vc.get(0, 0))
    o1 = int(vc.get(1, 0))
    missing_total = int(df.isnull().sum().sum())
    dup_rows = int(df.duplicated().sum())

    col_meta = []
    for col in df.columns:
        s = df[col]
        col_meta.append(
            {
                "Kolom": col,
                "Tipe Data": str(s.dtype),
                "Unique Values": int(s.nunique()),
                "Missing Values": int(s.isnull().sum()),
                "Nilai Nol (0)": int((s == 0).sum()),
                "Min": round(float(s.min()), 4),
                "Mean": round(float(s.mean()), 4),
                "Median": round(float(s.median()), 4),
                "Std Dev": round(float(s.std(ddof=1)), 4),
                "Max": round(float(s.max()), 4),
                "Deskripsi": ATTRIBUTE_DESCRIPTIONS.get(col, ""),
            }
        )

    return {
        "dataset_file": resolve_dataset_path().name,
        "relative_path": str(resolve_dataset_path().relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "total_rows": total_rows,
        "total_columns": total_cols,
        "total_features": len(FEATURE_COLUMNS),
        "outcome_0_count": o0,
        "outcome_1_count": o1,
        "outcome_0_pct": round((o0 / total_rows) * 100, 2) if total_rows else 0.0,
        "outcome_1_pct": round((o1 / total_rows) * 100, 2) if total_rows else 0.0,
        "imbalance_ratio": round(o0 / o1, 2) if o1 else 0.0,
        "missing_values": missing_total,
        "duplicate_rows": dup_rows,
        "columns_meta": col_meta,
    }


@st.cache_data
def get_descriptive_statistics(cache_buster: int = 0) -> pd.DataFrame:
    """Compute complete descriptive statistics table for all 9 columns."""
    df = load_dataset(cache_buster=cache_buster)
    rows = []
    for col in ALL_COLUMNS:
        s = df[col].astype(float)
        q1 = float(s.quantile(0.25))
        med = float(s.quantile(0.50))
        q3 = float(s.quantile(0.75))
        rows.append(
            {
                "Atribut": col,
                "Count": int(len(s)),
                "Mean": round(float(s.mean()), 3),
                "Median": round(med, 3),
                "Std Dev": round(float(s.std(ddof=1)), 3),
                "Min": round(float(s.min()), 3),
                "Q1 (25%)": round(q1, 3),
                "Q3 (75%)": round(q3, 3),
                "IQR": round(q3 - q1, 3),
                "Max": round(float(s.max()), 3),
                "Mean (Outcome 0)": round(float(df.loc[df["Outcome"] == 0, col].mean()), 3),
                "Mean (Outcome 1)": round(float(df.loc[df["Outcome"] == 1, col].mean()), 3),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data
def get_correlation_data(cache_buster: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return full Pearson correlation matrix and Outcome correlation ranking."""
    df = load_dataset(cache_buster=cache_buster)
    corr = df.corr(method="pearson").round(4)

    ranking = []
    for col in FEATURE_COLUMNS:
        val = float(corr.loc[col, "Outcome"])
        strength = (
            "Kuat"
            if abs(val) >= 0.5
            else "Sedang"
            if abs(val) >= 0.3
            else "Lemah-Sedang"
            if abs(val) >= 0.15
            else "Lemah"
        )
        ranking.append(
            {
                "Fitur": col,
                "Korelasi (r)": round(val, 4),
                "|r|": round(abs(val), 4),
                "Arah": "Positif" if val >= 0 else "Negatif",
                "Kekuatan": strength,
            }
        )
    ranking_df = pd.DataFrame(ranking).sort_values("|r|", ascending=False).reset_index(drop=True)
    return corr, ranking_df


@st.cache_data
def get_group_summaries(cache_buster: int = 0) -> dict[str, pd.DataFrame]:
    """Compute Age group, BMI WHO category, Glucose bracket, and BloodPressure summaries."""
    df = load_dataset(cache_buster=cache_buster)

    def summarize(conds: list[tuple[str, pd.Series]], label_col: str) -> pd.DataFrame:
        out = []
        for label, mask in conds:
            sub = df[mask]
            tot = int(len(sub))
            o0 = int((sub["Outcome"] == 0).sum())
            o1 = int((sub["Outcome"] == 1).sum())
            out.append(
                {
                    label_col: label,
                    "Total": tot,
                    "Outcome 0": o0,
                    "Outcome 1": o1,
                    "Persentase Diabetes (%)": round((o1 / tot) * 100, 2) if tot else 0.0,
                }
            )
        return pd.DataFrame(out)

    age_df = summarize(
        [
            ("21–30 Tahun", (df["Age"] >= 21) & (df["Age"] <= 30)),
            ("31–40 Tahun", (df["Age"] >= 31) & (df["Age"] <= 40)),
            ("41–50 Tahun", (df["Age"] >= 41) & (df["Age"] <= 50)),
            ("51–60 Tahun", (df["Age"] >= 51) & (df["Age"] <= 60)),
            (">60 Tahun", df["Age"] > 60),
        ],
        "Kelompok Usia",
    )

    bmi_df = summarize(
        [
            ("Underweight (<18.5)", df["BMI"] < 18.5),
            ("Normal (18.5–24.9)", (df["BMI"] >= 18.5) & (df["BMI"] < 25.0)),
            ("Overweight (25.0–29.9)", (df["BMI"] >= 25.0) & (df["BMI"] < 30.0)),
            ("Obesitas (>=30.0)", df["BMI"] >= 30.0),
        ],
        "Kategori BMI",
    )

    glu_df = summarize(
        [
            ("Normal (<100)", df["Glucose"] < 100),
            ("Prediabetes (100–125)", (df["Glucose"] >= 100) & (df["Glucose"] <= 125)),
            ("Tinggi (>=126)", df["Glucose"] >= 126),
        ],
        "Kategori Glukosa",
    )

    bp_df = summarize(
        [
            ("Rendah (<60)", df["BloodPressure"] < 60),
            ("Normal (60–79)", (df["BloodPressure"] >= 60) & (df["BloodPressure"] < 80)),
            ("Pra-Hipertensi (80–89)", (df["BloodPressure"] >= 80) & (df["BloodPressure"] < 90)),
            ("Tinggi (>=90)", df["BloodPressure"] >= 90),
        ],
        "Kategori Tekanan Darah",
    )

    return {
        "age_groups": age_df,
        "bmi_categories": bmi_df,
        "glucose_brackets": glu_df,
        "bp_brackets": bp_df,
    }

"""CSV and ReportLab PDF generators for all 6 report categories in DIABETECH AI."""

import io
from datetime import datetime
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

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


def build_dataset_csv() -> bytes:
    return load_dataset().to_csv(index=False).encode("utf-8")


def build_statistics_csv() -> bytes:
    return get_descriptive_statistics().to_csv(index=False).encode("utf-8")


def build_visualization_summary_csv() -> bytes:
    groups = get_group_summaries()
    frames = []
    for key, gdf in groups.items():
        temp = gdf.copy()
        temp.insert(0, "Kelompok Analisis", key)
        temp.columns = ["Kelompok Analisis", "Kategori", "Total", "Outcome 0", "Outcome 1", "Persentase Diabetes (%)"]
        frames.append(temp)
    return pd.concat(frames, ignore_index=True).to_csv(index=False).encode("utf-8")


def build_ml_evaluation_csv(retrain_token: int = 0) -> bytes:
    ml = get_ml_bundle(retrain_token)["metadata"]
    rows = []
    for m in ml["models"]:
        c_mat = m["confusion_matrix"]
        rows.append(
            {
                "Algorithm": m["name"],
                "Holdout_Accuracy_%": m["test_metrics"]["accuracy"],
                "Holdout_Precision_%": m["test_metrics"]["precision"],
                "Holdout_Recall_%": m["test_metrics"]["recall"],
                "Holdout_F1_Score_%": m["test_metrics"]["f1_score"],
                "Holdout_ROC_AUC_%": m["test_metrics"]["roc_auc"],
                "CV10_Accuracy_Mean_%": m["cv_metrics"]["accuracy_mean"],
                "CV10_F1_Mean_%": m["cv_metrics"]["f1_mean"],
                "Multicriteria_Score_%": m["multicriteria_score"],
                "TN": c_mat["tn"],
                "FP": c_mat["fp"],
                "FN": c_mat["fn"],
                "TP": c_mat["tp"],
                "Is_Best_Model": m["key"] == ml["best_model"]["key"],
            }
        )
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def build_predictions_csv() -> bytes:
    history = load_prediction_history()
    if not history:
        cols = [
            "prediction_code", "created_at", "pregnancies", "glucose", "blood_pressure",
            "skin_thickness", "insulin", "bmi", "diabetes_pedigree_function", "age",
            "svm_prediction", "nb_prediction", "dt_prediction", "rf_prediction",
            "primary_model", "primary_prediction", "primary_probability", "consensus",
        ]
        return pd.DataFrame(columns=cols).to_csv(index=False).encode("utf-8")
    return pd.DataFrame(history).to_csv(index=False).encode("utf-8")


def build_insights_csv(retrain_token: int = 0) -> bytes:
    ins = generate_all_insights(retrain_token)
    rows = [
        {"Section": s["title"], "Summary": s["summary"], "Narrative": s["narrative"]}
        for s in ins["sections"]
    ]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def _pdf_doc(title: str, subtitle: str, elements_builder) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm
    )
    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0F2942")
    cyan = colors.HexColor("#0891B2")
    slate = colors.HexColor("#334155")

    t_style = ParagraphStyle("T", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=17, textColor=navy, spaceAfter=4)
    s_style = ParagraphStyle("S", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5, textColor=cyan, spaceAfter=12)
    h_style = ParagraphStyle("H", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, textColor=navy, spaceBefore=10, spaceAfter=5)
    b_style = ParagraphStyle("B", parent=styles["Normal"], fontName="Helvetica", fontSize=9, leading=13, textColor=slate, spaceAfter=5)

    def make_table(data: list[list[Any]], widths=None) -> Table:
        tbl = Table(data, colWidths=widths, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8),
                    ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 1), (-1, -1), 7.8),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        return tbl

    story = [
        Paragraph(title, t_style),
        Paragraph(f"{subtitle} | Dicetak: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", s_style),
    ]
    elements_builder(story, h_style, b_style, make_table)
    story.append(Spacer(1, 8))
    story.append(Paragraph("<i>Catatan: Dokumen ini dihasilkan otomatis dari data aktual DIABETECH AI untuk tujuan edukasi dan penelitian akademik.</i>", b_style))
    doc.build(story)
    return buf.getvalue()


def build_dataset_pdf() -> bytes:
    ov = get_dataset_overview(len(load_dataset()))
    def builder(story, h_style, b_style, make_table):
        story.append(Paragraph("Informasi Dataset Asli", h_style))
        story.append(Paragraph(f"File: {ov['dataset_file']} | Total Baris: {ov['total_rows']:,} | Total Kolom: {ov['total_columns']} | Missing: {ov['missing_values']} | Duplikat: {ov['duplicate_rows']}.", b_style))
        rows = [["Kolom", "Tipe", "Unique", "Missing", "Min", "Mean", "Max"]] + [
            [c["Kolom"], c["Tipe Data"], str(c["Unique Values"]), str(c["Missing Values"]), str(c["Min"]), str(c["Mean"]), str(c["Max"])]
            for c in ov["columns_meta"]
        ]
        story.append(make_table(rows, widths=[4.2*cm, 2.0*cm, 2.0*cm, 2.0*cm, 2.2*cm, 2.5*cm, 2.5*cm]))
    return _pdf_doc("DIABETECH AI — Dataset Report", "Struktur dan Kualitas Dataset data_kel_visdat.csv", builder)


def build_statistics_pdf() -> bytes:
    stats_df = get_descriptive_statistics()
    _, corr_rank = get_correlation_data()
    def builder(story, h_style, b_style, make_table):
        story.append(Paragraph("Statistik Deskriptif (n = 3.000)", h_style))
        rows = [["Atribut", "Mean", "Median", "Std", "Min", "Q1", "Q3", "Max"]] + [
            [r["Atribut"], str(r["Mean"]), str(r["Median"]), str(r["Std Dev"]), str(r["Min"]), str(r["Q1 (25%)"]), str(r["Q3 (75%)"]), str(r["Max"])]
            for _, r in stats_df.iterrows()
        ]
        story.append(make_table(rows, widths=[3.9*cm, 1.9*cm, 1.9*cm, 1.9*cm, 1.8*cm, 1.9*cm, 1.9*cm, 2.0*cm]))
        story.append(Paragraph("Korelasi Pearson terhadap Outcome", h_style))
        crows = [["Fitur", "Korelasi (r)", "Arah", "Kekuatan"]] + [
            [r["Fitur"], str(r["Korelasi (r)"]), r["Arah"], r["Kekuatan"]] for _, r in corr_rank.iterrows()
        ]
        story.append(make_table(crows, widths=[5.5*cm, 3.5*cm, 4.0*cm, 4.2*cm]))
    return _pdf_doc("DIABETECH AI — Statistical Analysis Report", "Statistik Deskriptif & Korelasi Fitur", builder)


def build_visualization_pdf() -> bytes:
    groups = get_group_summaries()
    def builder(story, h_style, b_style, make_table):
        for title, gdf in [
            ("Distribusi Kelompok Usia vs Outcome", groups["age_groups"]),
            ("Kategori WHO BMI vs Outcome", groups["bmi_categories"]),
            ("Kategori Kadar Glukosa vs Outcome", groups["glucose_brackets"]),
            ("Kategori Tekanan Darah vs Outcome", groups["bp_brackets"]),
        ]:
            story.append(Paragraph(title, h_style))
            rows = [list(gdf.columns)] + gdf.values.tolist()
            story.append(make_table(rows, widths=[5.5*cm, 2.5*cm, 3.0*cm, 3.0*cm, 3.4*cm]))
    return _pdf_doc("DIABETECH AI — Visualization Summary Report", "Ringkasan Segmen & Distribusi Visual", builder)


def build_ml_pdf(retrain_token: int = 0) -> bytes:
    ml = get_ml_bundle(retrain_token)["metadata"]
    def builder(story, h_style, b_style, make_table):
        story.append(Paragraph("Evaluasi 4 Algoritma Machine Learning", h_style))
        story.append(Paragraph(f"Strategi: {ml['split_strategy']} | Model Terbaik: <b>{ml['best_model']['name']}</b> ({ml['best_model']['multicriteria_score']}%)", b_style))
        rows = [["Algoritma", "Acc(%)", "Prec(%)", "Rec(%)", "F1(%)", "CV Acc(%)", "TN/FP/FN/TP"]]
        for m in ml["models"]:
            cm_d = m["confusion_matrix"]
            rows.append([
                m["short_name"], f"{m['test_metrics']['accuracy']:.2f}", f"{m['test_metrics']['precision']:.2f}",
                f"{m['test_metrics']['recall']:.2f}", f"{m['test_metrics']['f1_score']:.2f}",
                f"{m['cv_metrics']['accuracy_mean']:.2f}", f"{cm_d['tn']}/{cm_d['fp']}/{cm_d['fn']}/{cm_d['tp']}",
            ])
        story.append(make_table(rows, widths=[3.5*cm, 1.9*cm, 1.9*cm, 1.9*cm, 1.9*cm, 2.3*cm, 4.0*cm]))
        story.append(Spacer(1, 6))
        story.append(Paragraph(ml["interpretation"], b_style))
    return _pdf_doc("DIABETECH AI — Machine Learning Report", "Perbandingan SVM, Naive Bayes, Decision Tree, dan Random Forest", builder)


def build_predictions_pdf() -> bytes:
    history = load_prediction_history()
    def builder(story, h_style, b_style, make_table):
        story.append(Paragraph(f"Riwayat Prediksi Risiko Diabetes (Total: {len(history)})", h_style))
        if not history:
            story.append(Paragraph("Belum ada riwayat prediksi yang tersimpan.", b_style))
            return
        rows = [["Kode", "Waktu", "Glu", "BMI", "Age", "SVM", "NB", "DT", "RF", "Utama"]]
        for p in history[:25]:
            rows.append([
                p["prediction_code"], str(p["created_at"])[:16], str(p["glucose"]), str(p["bmi"]),
                str(p["age"]), str(p["svm_prediction"]), str(p["nb_prediction"]),
                str(p["dt_prediction"]), str(p["rf_prediction"]), f"Out {p['primary_prediction']}",
            ])
        story.append(make_table(rows, widths=[3.1*cm, 2.9*cm, 1.3*cm, 1.3*cm, 1.2*cm, 1.1*cm, 1.1*cm, 1.1*cm, 1.1*cm, 3.0*cm]))
    return _pdf_doc("DIABETECH AI — Prediction Report", "Rekapitulasi Hasil Prediksi Risiko Pasien", builder)


def build_insight_pdf(retrain_token: int = 0) -> bytes:
    ins = generate_all_insights(retrain_token)
    def builder(story, h_style, b_style, make_table):
        for sec in ins["sections"]:
            story.append(Paragraph(sec["title"], h_style))
            story.append(Paragraph(sec["summary"].replace("**", ""), b_style))
            srows = [["Indikator", "Nilai"]] + [[k, str(v)] for k, v in sec["stats"].items()]
            story.append(make_table(srows, widths=[6.5*cm, 10.7*cm]))
            story.append(Spacer(1, 4))
            story.append(Paragraph(sec["narrative"].replace("**", ""), b_style))
    return _pdf_doc("DIABETECH AI — AI Insight Report", "9 Bagian Analisis Otomatis Penelitian", builder)

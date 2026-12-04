"""Plotly interactive visualization builders for DIABETECH AI."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _theme_layout(fig: go.Figure, dark_mode: bool = False, height: int = 380) -> go.Figure:
    font_color = "#E2E8F0" if dark_mode else "#0F172A"
    grid_color = "rgba(148, 163, 184, 0.16)" if dark_mode else "rgba(15, 41, 66, 0.08)"
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=42, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=font_color, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor=grid_color, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=grid_color, zeroline=False)
    return fig


def plot_outcome_donut(df: pd.DataFrame, dark_mode: bool = False, height: int = 360) -> go.Figure:
    counts = df["Outcome"].value_counts().sort_index()
    labels = ["Outcome 0 (Tidak Diabetes)", "Outcome 1 (Diabetes)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=["#06B6D4", "#0F2942"]),
                textinfo="percent+value",
                hovertemplate="%{label}<br>Jumlah: %{value:,}<br>Persentase: %{percent}<extra></extra>",
            )
        ]
    )
    fig.update_layout(title="Distribusi Kelas Target (Outcome)")
    return _theme_layout(fig, dark_mode=dark_mode, height=height)


def plot_outcome_bar(df: pd.DataFrame, dark_mode: bool = False, height: int = 360) -> go.Figure:
    counts = df["Outcome"].value_counts().sort_index()
    total = len(df)
    o0, o1 = int(counts.get(0, 0)), int(counts.get(1, 0))
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Outcome 0 (Non-Diabetes)", "Outcome 1 (Diabetes)"],
                y=[o0, o1],
                text=[f"{o0:,} ({o0/total*100:.2f}%)", f"{o1:,} ({o1/total*100:.2f}%)"],
                textposition="auto",
                marker_color=["#06B6D4", "#E11D48"],
            )
        ]
    )
    fig.update_layout(title="Jumlah Data per Outcome", yaxis_title="Jumlah Pasien")
    return _theme_layout(fig, dark_mode=dark_mode, height=height)


def plot_feature_histogram(
    df: pd.DataFrame, feature: str, nbins: int = 24, dark_mode: bool = False, height: int = 360
) -> go.Figure:
    temp = df[[feature, "Outcome"]].copy()
    temp["Status"] = temp["Outcome"].map({0: "Outcome 0 (Non-Diabetes)", 1: "Outcome 1 (Diabetes)"})
    fig = px.histogram(
        temp,
        x=feature,
        color="Status",
        nbins=nbins,
        barmode="overlay",
        opacity=0.72,
        color_discrete_map={
            "Outcome 0 (Non-Diabetes)": "#06B6D4",
            "Outcome 1 (Diabetes)": "#E11D48",
        },
        title=f"Distribusi {feature} Berdasarkan Outcome",
    )
    fig.update_layout(xaxis_title=feature, yaxis_title="Frekuensi")
    return _theme_layout(fig, dark_mode=dark_mode, height=height)


def plot_feature_boxplot(
    df: pd.DataFrame, feature: str, dark_mode: bool = False, height: int = 360
) -> go.Figure:
    temp = df[[feature, "Outcome"]].copy()
    temp["Status"] = temp["Outcome"].map({0: "Outcome 0 (Non-Diabetes)", 1: "Outcome 1 (Diabetes)"})
    fig = px.box(
        temp,
        x="Status",
        y=feature,
        color="Status",
        points="outliers",
        color_discrete_map={
            "Outcome 0 (Non-Diabetes)": "#06B6D4",
            "Outcome 1 (Diabetes)": "#E11D48",
        },
        title=f"Box Plot {feature} Berdasarkan Outcome",
    )
    fig.update_layout(xaxis_title="", yaxis_title=feature)
    return _theme_layout(fig, dark_mode=dark_mode, height=height)


def plot_group_comparison(
    group_df: pd.DataFrame, x_col: str, title: str, dark_mode: bool = False, height: int = 360
) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Bar(name="Outcome 0", x=group_df[x_col], y=group_df["Outcome 0"], marker_color="#06B6D4"),
            go.Bar(name="Outcome 1", x=group_df[x_col], y=group_df["Outcome 1"], marker_color="#E11D48"),
        ]
    )
    fig.update_layout(barmode="group", title=title, xaxis_title=x_col, yaxis_title="Jumlah Pasien")
    return _theme_layout(fig, dark_mode=dark_mode, height=height)


def plot_scatter_vars(
    df: pd.DataFrame, x_col: str, y_col: str, dark_mode: bool = False, height: int = 400
) -> go.Figure:
    temp = df[[x_col, y_col, "Outcome"]].copy()
    temp["Status"] = temp["Outcome"].map({0: "Outcome 0 (Non-Diabetes)", 1: "Outcome 1 (Diabetes)"})
    fig = px.scatter(
        temp,
        x=x_col,
        y=y_col,
        color="Status",
        opacity=0.62,
        color_discrete_map={
            "Outcome 0 (Non-Diabetes)": "#06B6D4",
            "Outcome 1 (Diabetes)": "#E11D48",
        },
        title=f"Scatter Plot: {x_col} vs {y_col} (n = {len(df):,})",
    )
    return _theme_layout(fig, dark_mode=dark_mode, height=height)


def plot_correlation_heatmap(corr_df: pd.DataFrame, dark_mode: bool = False, height: int = 500) -> go.Figure:
    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale=[[0.0, "#E11D48"], [0.5, "#F8FAFC"], [1.0, "#0891B2"]],
        zmin=-1,
        zmax=1,
        title="Correlation Heatmap Seluruh Atribut Numerik (Pearson r)",
    )
    return _theme_layout(fig, dark_mode=dark_mode, height=height)


def plot_ml_metrics_bar(models: list[dict], dark_mode: bool = False, height: int = 380) -> go.Figure:
    names = [m["short_name"] for m in models]
    fig = go.Figure(
        data=[
            go.Bar(name="Accuracy", x=names, y=[m["test_metrics"]["accuracy"] for m in models], marker_color="#0F2942"),
            go.Bar(name="Precision", x=names, y=[m["test_metrics"]["precision"] for m in models], marker_color="#06B6D4"),
            go.Bar(name="Recall", x=names, y=[m["test_metrics"]["recall"] for m in models], marker_color="#38BDF8"),
            go.Bar(name="F1-Score", x=names, y=[m["test_metrics"]["f1_score"] for m in models], marker_color="#10B981"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Perbandingan Performa 4 Algoritma ML (Hold-out Test %)",
        yaxis_title="Persentase (%)",
        yaxis_range=[50, 100],
    )
    return _theme_layout(fig, dark_mode=dark_mode, height=height)


def plot_ml_radar(models: list[dict], dark_mode: bool = False, height: int = 400) -> go.Figure:
    categories = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    colors = ["#0F2942", "#06B6D4", "#F59E0B", "#10B981"]
    fig = go.Figure()
    for idx, m in enumerate(models):
        tm = m["test_metrics"]
        vals = [tm["accuracy"], tm["precision"], tm["recall"], tm["f1_score"], tm["roc_auc"]]
        fig.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=m["short_name"],
                line=dict(color=colors[idx % len(colors)]),
                opacity=0.65,
            )
        )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[60, 100])),
        title="Radar Chart Perbandingan Multimetrik",
    )
    return _theme_layout(fig, dark_mode=dark_mode, height=height)


def plot_confusion_matrix_fig(cm_dict: dict, model_name: str, dark_mode: bool = False, height: int = 330) -> go.Figure:
    z = [[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]]
    labels = [
        [f"TN: {cm_dict['tn']}", f"FP: {cm_dict['fp']}"],
        [f"FN: {cm_dict['fn']}", f"TP: {cm_dict['tp']}"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Prediksi 0 (Non-Diabetes)", "Prediksi 1 (Diabetes)"],
            y=["Aktual 0", "Aktual 1"],
            text=labels,
            texttemplate="%{text}",
            colorscale=[[0, "#ECFEFF"], [1, "#0891B2"]],
            showscale=False,
        )
    )
    fig.update_layout(title=f"Confusion Matrix — {model_name}")
    fig.update_yaxes(autorange="reversed")
    return _theme_layout(fig, dark_mode=dark_mode, height=height)

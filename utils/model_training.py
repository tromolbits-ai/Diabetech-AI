"""Machine Learning training, 10-Fold Stratified CV evaluation, and Joblib caching for Streamlit."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from utils.data_loader import FEATURE_COLUMNS, PROJECT_ROOT, TARGET_COLUMN, load_dataset

TRAINED_MODELS_DIR = PROJECT_ROOT / "trained_models"
RANDOM_STATE = 42

MODEL_SPECS = {
    "svm": {
        "key": "svm",
        "name": "Support Vector Machine",
        "short_name": "SVM (RBF)",
        "desc": "SVC kernel RBF + StandardScaler dalam Pipeline untuk pemisahan batas non-linier.",
        "factory": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
            ]
        ),
    },
    "naive_bayes": {
        "key": "naive_bayes",
        "name": "Gaussian Naive Bayes",
        "short_name": "Naive Bayes",
        "desc": "GaussianNB + StandardScaler dalam Pipeline probabilistik berbasis Teorema Bayes.",
        "factory": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", GaussianNB()),
            ]
        ),
    },
    "decision_tree": {
        "key": "decision_tree",
        "name": "Decision Tree",
        "short_name": "Decision Tree",
        "desc": "DecisionTreeClassifier berbasis pemisahan Gini Impurity dalam Pipeline.",
        "factory": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ]
        ),
    },
    "random_forest": {
        "key": "random_forest",
        "name": "Random Forest",
        "short_name": "Random Forest",
        "desc": "Ensemble 200 Decision Tree (bagging) dengan random_state konsisten.",
        "factory": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1)),
            ]
        ),
    },
}


def _meta_path() -> Path:
    return TRAINED_MODELS_DIR / "evaluation_metadata.json"


def _pipeline_path(key: str) -> Path:
    return TRAINED_MODELS_DIR / f"{key}_pipeline.joblib"


@st.cache_resource(show_spinner="Memuat atau melatih 4 Pipeline Machine Learning...")
def get_ml_bundle(force_retrain_token: int = 0) -> dict[str, Any]:
    """Load persisted Joblib pipelines & metadata or train cleanly without data leakage."""
    _ = force_retrain_token
    TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    meta_file = _meta_path()

    if (
        force_retrain_token == 0
        and meta_file.exists()
        and all(_pipeline_path(k).exists() for k in MODEL_SPECS)
    ):
        with open(meta_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        pipelines = {k: joblib.load(_pipeline_path(k)) for k in MODEL_SPECS}
        return {"metadata": metadata, "pipelines": pipelines}

    df = load_dataset()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    models_results = []
    pipelines = {}

    for key, spec in MODEL_SPECS.items():
        cv_pipe = spec["factory"]()
        cv_scores = cross_validate(cv_pipe, X, y, cv=cv, scoring=scoring, n_jobs=1)

        pipe = spec["factory"]()
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        auc = float(roc_auc_score(y_test, y_prob)) if y_prob is not None else 0.0

        cv_acc = float(np.mean(cv_scores["test_accuracy"]))
        cv_prec = float(np.mean(cv_scores["test_precision"]))
        cv_rec = float(np.mean(cv_scores["test_recall"]))
        cv_f1 = float(np.mean(cv_scores["test_f1"]))
        cv_auc = float(np.mean(cv_scores["test_roc_auc"]))

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]
        report = classification_report(
            y_test,
            y_pred,
            target_names=["Outcome 0", "Outcome 1"],
            output_dict=True,
            zero_division=0,
        )

        multicriteria = (
            0.35 * ((f1 + cv_f1) / 2.0)
            + 0.30 * ((rec + cv_rec) / 2.0)
            + 0.20 * ((prec + cv_prec) / 2.0)
            + 0.15 * ((acc + cv_acc) / 2.0)
        )

        clf = pipe.named_steps["clf"]
        feat_imp = None
        if hasattr(clf, "feature_importances_"):
            feat_imp = [
                {"feature": col, "importance": round(float(imp), 4)}
                for col, imp in sorted(
                    zip(FEATURE_COLUMNS, clf.feature_importances_),
                    key=lambda x: x[1],
                    reverse=True,
                )
            ]

        joblib.dump(pipe, _pipeline_path(key))
        pipelines[key] = pipe

        models_results.append(
            {
                "key": key,
                "name": spec["name"],
                "short_name": spec["short_name"],
                "algorithm_desc": spec["desc"],
                "test_metrics": {
                    "accuracy": round(acc * 100, 2),
                    "precision": round(prec * 100, 2),
                    "recall": round(rec * 100, 2),
                    "f1_score": round(f1 * 100, 2),
                    "roc_auc": round(auc * 100, 2),
                },
                "cv_metrics": {
                    "accuracy_mean": round(cv_acc * 100, 2),
                    "accuracy_std": round(float(np.std(cv_scores["test_accuracy"])) * 100, 2),
                    "precision_mean": round(cv_prec * 100, 2),
                    "precision_std": round(float(np.std(cv_scores["test_precision"])) * 100, 2),
                    "recall_mean": round(cv_rec * 100, 2),
                    "recall_std": round(float(np.std(cv_scores["test_recall"])) * 100, 2),
                    "f1_mean": round(cv_f1 * 100, 2),
                    "f1_std": round(float(np.std(cv_scores["test_f1"])) * 100, 2),
                    "roc_auc_mean": round(cv_auc * 100, 2),
                },
                "multicriteria_score": round(multicriteria * 100, 2),
                "confusion_matrix": {
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                    "matrix": [[tn, fp], [fn, tp]],
                },
                "classification_report": report,
                "feature_importance": feat_imp,
            }
        )

    ranked = sorted(models_results, key=lambda x: x["multicriteria_score"], reverse=True)
    best = ranked[0]
    best_acc = max(models_results, key=lambda m: m["test_metrics"]["accuracy"])
    best_rec = max(models_results, key=lambda m: m["test_metrics"]["recall"])
    best_f1 = max(models_results, key=lambda m: m["test_metrics"]["f1_score"])

    interpretation = (
        f"Berdasarkan evaluasi multikriteria (gabungan hold-out 80/20 dan Stratified 10-Fold CV dengan bobot "
        f"35% F1-Score, 30% Recall kelas positif, 20% Precision, dan 15% Accuracy), model terbaik adalah "
        f"{best['name']} dengan skor komposit {best['multicriteria_score']}%. "
        f"Pada uji hold-out (n={len(y_test)}), {best['name']} meraih Accuracy {best['test_metrics']['accuracy']}%, "
        f"Precision {best['test_metrics']['precision']}%, Recall {best['test_metrics']['recall']}%, dan F1-Score {best['test_metrics']['f1_score']}% "
        f"(10-Fold CV Accuracy {best['cv_metrics']['accuracy_mean']}%, F1-Score {best['cv_metrics']['f1_mean']}%)."
    )

    metadata = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "random_state": RANDOM_STATE,
        "dataset_rows": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "cv_folds": 10,
        "split_strategy": "Stratified 80/20 Train-Test Split + Stratified 10-Fold Cross-Validation",
        "best_model": {
            "key": best["key"],
            "name": best["name"],
            "multicriteria_score": best["multicriteria_score"],
            "test_metrics": best["test_metrics"],
            "cv_metrics": best["cv_metrics"],
        },
        "leaders": {
            "best_multicriteria": best["name"],
            "best_accuracy": {"name": best_acc["name"], "value": best_acc["test_metrics"]["accuracy"]},
            "best_recall": {"name": best_rec["name"], "value": best_rec["test_metrics"]["recall"]},
            "best_f1": {"name": best_f1["name"], "value": best_f1["test_metrics"]["f1_score"]},
        },
        "models": models_results,
        "interpretation": interpretation,
    }

    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return {"metadata": metadata, "pipelines": pipelines}

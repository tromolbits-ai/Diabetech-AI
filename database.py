"""Hybrid database persistence (Supabase REST for permanent Cloud + local SQLite fallback)."""

import os
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

from utils.data_loader import PROJECT_ROOT

SQLITE_DB_PATH = PROJECT_ROOT / "backend" / "database" / "diabetech.db"


def _get_supabase_config() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "")
    key = os.getenv("SUPABASE_KEY", "")
    try:
        url = url or str(st.secrets.get("SUPABASE_URL", ""))
        key = key or str(st.secrets.get("SUPABASE_KEY", ""))
    except Exception:
        pass
    return url.strip().rstrip("/"), key.strip()


def get_storage_status() -> dict[str, str]:
    """Describe active persistence backend honestly (never overclaiming local SQLite on Cloud)."""
    sb_url, sb_key = _get_supabase_config()
    if sb_url and sb_key:
        return {
            "mode": "supabase",
            "label": "Supabase PostgreSQL (Permanen)",
            "note": "Riwayat prediksi tersimpan permanen pada database cloud Supabase.",
        }
    return {
        "mode": "sqlite",
        "label": "SQLite Lokal (Sementara di Cloud)",
        "note": (
            "Menggunakan SQLite lokal (`backend/database/diabetech.db`). "
            "Di lingkungan Streamlit Community Cloud, penyimpanan file lokal bersifat sementara (ephemeral) "
            "dan dapat tereset saat container restart. Hubungkan SUPABASE_URL & SUPABASE_KEY di Secrets untuk penyimpanan permanen."
        ),
    }


def _init_sqlite() -> None:
    SQLITE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_code TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                pregnancies INTEGER NOT NULL,
                glucose REAL NOT NULL,
                blood_pressure REAL NOT NULL,
                skin_thickness REAL NOT NULL,
                insulin REAL NOT NULL,
                bmi REAL NOT NULL,
                diabetes_pedigree_function REAL NOT NULL,
                age INTEGER NOT NULL,
                svm_prediction INTEGER NOT NULL,
                svm_probability REAL,
                nb_prediction INTEGER NOT NULL,
                nb_probability REAL,
                dt_prediction INTEGER NOT NULL,
                dt_probability REAL,
                rf_prediction INTEGER NOT NULL,
                rf_probability REAL,
                primary_model TEXT NOT NULL,
                primary_prediction INTEGER NOT NULL,
                primary_probability REAL,
                consensus TEXT NOT NULL,
                explanation TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                message TEXT NOT NULL,
                intent TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_prediction_record(result: dict[str, Any]) -> bool:
    """Save prediction result to Supabase (if configured) or SQLite."""
    inp = result["input"]
    by_key = {m["key"]: m for m in result["models"]}
    primary = result["primary_model"]

    row_payload = {
        "prediction_code": result["prediction_code"],
        "created_at": result["created_at"],
        "pregnancies": int(inp["Pregnancies"]),
        "glucose": float(inp["Glucose"]),
        "blood_pressure": float(inp["BloodPressure"]),
        "skin_thickness": float(inp["SkinThickness"]),
        "insulin": float(inp["Insulin"]),
        "bmi": float(inp["BMI"]),
        "diabetes_pedigree_function": float(inp["DiabetesPedigreeFunction"]),
        "age": int(inp["Age"]),
        "svm_prediction": by_key["svm"]["prediction"],
        "svm_probability": by_key["svm"]["probability_positive"],
        "nb_prediction": by_key["naive_bayes"]["prediction"],
        "nb_probability": by_key["naive_bayes"]["probability_positive"],
        "dt_prediction": by_key["decision_tree"]["prediction"],
        "dt_probability": by_key["decision_tree"]["probability_positive"],
        "rf_prediction": by_key["random_forest"]["prediction"],
        "rf_probability": by_key["random_forest"]["probability_positive"],
        "primary_model": primary["name"],
        "primary_prediction": primary["prediction"],
        "primary_probability": primary["probability_positive"],
        "consensus": result["consensus"],
        "explanation": result["explanation"],
    }

    sb_url, sb_key = _get_supabase_config()
    if sb_url and sb_key:
        try:
            resp = httpx.post(
                f"{sb_url}/rest/v1/predictions",
                headers={
                    "apikey": sb_key,
                    "Authorization": f"Bearer {sb_key}",
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal",
                },
                json=row_payload,
                timeout=8.0,
            )
            if resp.status_code in (200, 201):
                return True
        except Exception:
            pass

    _init_sqlite()
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        cols = ", ".join(row_payload.keys())
        placeholders = ", ".join("?" for _ in row_payload)
        conn.execute(
            f"INSERT OR REPLACE INTO predictions ({cols}) VALUES ({placeholders})",
            tuple(row_payload.values()),
        )
        conn.commit()
    return True


def load_prediction_history() -> list[dict[str, Any]]:
    """Fetch stored prediction records ordered newest first."""
    sb_url, sb_key = _get_supabase_config()
    if sb_url and sb_key:
        try:
            resp = httpx.get(
                f"{sb_url}/rest/v1/predictions?select=*&order=id.desc",
                headers={"apikey": sb_key, "Authorization": f"Bearer {sb_key}"},
                timeout=8.0,
            )
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass

    try:
        _init_sqlite()
        with sqlite3.connect(SQLITE_DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def delete_prediction_by_id(record_id: int) -> bool:
    """Delete a prediction record by ID."""
    sb_url, sb_key = _get_supabase_config()
    if sb_url and sb_key:
        try:
            resp = httpx.delete(
                f"{sb_url}/rest/v1/predictions?id=eq.{record_id}",
                headers={"apikey": sb_key, "Authorization": f"Bearer {sb_key}"},
                timeout=8.0,
            )
            if resp.status_code in (200, 204):
                return True
        except Exception:
            pass

    _init_sqlite()
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (record_id,))
        conn.commit()
        return cur.rowcount > 0


def save_chat_entry(role: str, message: str, created_at: str) -> None:
    try:
        _init_sqlite()
        with sqlite3.connect(SQLITE_DB_PATH) as conn:
            conn.execute(
                "INSERT INTO chat_messages (role, message, intent, created_at) VALUES (?, ?, ?, ?)",
                (role, message, "streamlit", created_at),
            )
            conn.commit()
    except Exception:
        pass


def load_chat_history() -> list[dict[str, Any]]:
    try:
        _init_sqlite()
        with sqlite3.connect(SQLITE_DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT id, role, message, created_at FROM chat_messages ORDER BY id ASC"
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def clear_chat_entries() -> None:
    try:
        _init_sqlite()
        with sqlite3.connect(SQLITE_DB_PATH) as conn:
            conn.execute("DELETE FROM chat_messages")
            conn.commit()
    except Exception:
        pass

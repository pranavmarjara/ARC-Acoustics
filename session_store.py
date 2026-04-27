"""
session_store.py — SQLite-backed session persistence.
Stores every test run and supports longitudinal trend queries.
No ASR data. Pure acoustic features only.
"""

import sqlite3
import json
import os
from datetime import datetime
from pathlib import Path


DB_PATH = Path(__file__).parent / "arc_sessions.db"


# ─────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id  TEXT    NOT NULL,
    age         INTEGER,
    sex         TEXT,
    timestamp   TEXT    NOT NULL,

    -- Task 1: Vowel
    mpt         REAL,
    f0_mean     REAL,
    f0_sd       REAL,
    jitter      REAL,
    shimmer     REAL,
    hnr         REAL,
    vowel_verdict TEXT,

    -- Task 2: DDK
    ddk_rate       REAL,
    ddk_regularity REAL,
    ddk_verdict    TEXT,

    -- Overall
    overall_verdict TEXT,

    -- Full feature blob (JSON) for future use
    features_json TEXT
);
"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    conn.commit()
    return conn


# ─────────────────────────────────────────────
# Write
# ─────────────────────────────────────────────

def save_session(
    patient_id: str,
    age: int,
    sex: str,
    vowel_feats: dict,
    ddk_feats: dict,
    vowel_score: dict,
    ddk_score: dict,
    overall_verdict: str,
) -> int:
    conn = _connect()
    ts = datetime.now().isoformat(timespec="seconds")

    features_blob = json.dumps({
        "vowel": vowel_feats,
        "ddk": ddk_feats,
        "vowel_score": vowel_score,
        "ddk_score": ddk_score,
    })

    cur = conn.execute("""
        INSERT INTO sessions
        (patient_id, age, sex, timestamp,
         mpt, f0_mean, f0_sd, jitter, shimmer, hnr, vowel_verdict,
         ddk_rate, ddk_regularity, ddk_verdict,
         overall_verdict, features_json)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        patient_id, age, sex, ts,
        vowel_feats.get("mpt"), vowel_feats.get("f0_mean"),
        vowel_feats.get("f0_sd"), vowel_feats.get("jitter_local"),
        vowel_feats.get("shimmer_local"), vowel_feats.get("hnr"),
        vowel_score.get("verdict"),
        ddk_feats.get("ddk_rate"), ddk_feats.get("ddk_regularity"),
        ddk_score.get("verdict"),
        overall_verdict,
        features_blob,
    ))
    conn.commit()
    session_id = cur.lastrowid
    conn.close()
    return session_id


# ─────────────────────────────────────────────
# Read
# ─────────────────────────────────────────────

def get_history(patient_id: str, limit: int = 30) -> list[dict]:
    conn = _connect()
    rows = conn.execute("""
        SELECT * FROM sessions
        WHERE patient_id = ?
        ORDER BY timestamp DESC
        LIMIT ?
    """, (patient_id, limit)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_session(session_id: int) -> dict | None:
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM sessions WHERE id = ?", (session_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_patients() -> list[str]:
    conn = _connect()
    rows = conn.execute(
        "SELECT DISTINCT patient_id FROM sessions ORDER BY patient_id"
    ).fetchall()
    conn.close()
    return [r["patient_id"] for r in rows]


def count_sessions(patient_id: str) -> int:
    conn = _connect()
    n = conn.execute(
        "SELECT COUNT(*) FROM sessions WHERE patient_id = ?", (patient_id,)
    ).fetchone()[0]
    conn.close()
    return n


def get_trend(patient_id: str, metric: str, limit: int = 10) -> list[tuple]:
    """Return [(timestamp, value)] for longitudinal charts."""
    conn = _connect()
    rows = conn.execute(f"""
        SELECT timestamp, {metric}
        FROM sessions
        WHERE patient_id = ? AND {metric} IS NOT NULL
        ORDER BY timestamp ASC
        LIMIT ?
    """, (patient_id, limit)).fetchall()
    conn.close()
    return [(r[0], r[1]) for r in rows]

"""
STORAGE MODULE
==============
SQLite storage layer for flagged security alerts and periodic entity state snapshots.
Uses parameterized queries throughout.
"""

import os
import sys
import json
import sqlite3
import logging
import pandas as pd
import numpy as np

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from feature_engineering import EntityFeatureState

logger = logging.getLogger("Storage")
DEFAULT_DB_PATH = "anomaly.db"


def init_schema(conn: sqlite3.Connection):
    """
    Initializes SQLite database tables for alerts and entity snapshots.
    """
    cursor = conn.cursor()
    
    # Table 1: Flagged Alerts (only events with risk_score >= alert_threshold get a row)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            risk_score REAL NOT NULL,
            anomaly_type TEXT,
            confidence REAL,
            agreement TEXT,
            explanation_text TEXT,
            reason_codes TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Table 2: Entity State Snapshots
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS entity_snapshots (
            entity_id TEXT PRIMARY KEY,
            last_updated TEXT NOT NULL,
            state_json TEXT NOT NULL
        )
    """)
    
    conn.commit()
    logger.info("SQLite schema initialized successfully.")


def make_json_safe(obj):
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return [make_json_safe(x) for x in obj.tolist()]
    elif isinstance(obj, (list, tuple)):
        return [make_json_safe(x) for x in obj]
    elif isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    return obj


def persist_alert(conn: sqlite3.Connection, result_dict: dict):
    """
    Inserts a flagged alert event into the alerts table.
    """
    cursor = conn.cursor()
    
    agreement_str = "null"
    if result_dict.get("agreement") is True:
        agreement_str = "true"
    elif result_dict.get("agreement") is False:
        agreement_str = "false"
        
    reason_codes_safe = make_json_safe(result_dict.get("reason_codes", []))
    reason_codes_json = json.dumps(reason_codes_safe)
    
    cursor.execute("""
        INSERT INTO alerts 
        (entity_id, entity_type, timestamp, risk_score, anomaly_type, confidence, agreement, explanation_text, reason_codes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        str(result_dict.get("entity_id")),
        str(result_dict.get("entity_type", "user")),
        str(result_dict.get("timestamp")),
        float(result_dict.get("risk_score", 0.0)),
        str(result_dict.get("anomaly_type", "unknown")),
        float(result_dict.get("confidence", 0.5)),
        agreement_str,
        str(result_dict.get("explanation_text", "")),
        reason_codes_json
    ))
    conn.commit()


def save_entity_snapshot(conn: sqlite3.Connection, entity_id: str, state_obj: EntityFeatureState):
    """
    Persists a periodic snapshot of an entity's rolling state object to SQLite.
    """
    cursor = conn.cursor()
    state_dict = {
        "entity_type": getattr(state_obj, "entity_type", "user"),
        "event_count": getattr(state_obj, "event_count", 0),
        "ewma_duration_mean": getattr(state_obj, "ewma_duration_mean", 1800.0),
        "ewma_duration_std": getattr(state_obj, "ewma_duration_std", 480.0),
        "ewma_login_hour": getattr(state_obj, "ewma_login_hour", 9.0),
        "seen_resources": list(getattr(state_obj, "seen_resources", [])),
        "known_devices": list(getattr(state_obj, "known_devices", []))
    }
    
    timestamp_str = str(getattr(state_obj, "last_timestamp", "2026-01-01 00:00:00"))
    
    cursor.execute("""
        INSERT OR REPLACE INTO entity_snapshots (entity_id, last_updated, state_json)
        VALUES (?, ?, ?)
    """, (entity_id, timestamp_str, json.dumps(state_dict)))
    conn.commit()


def restore_entity_state_from_sqlite(db_path: str = DEFAULT_DB_PATH) -> tuple[dict, dict]:
    """
    Restores entity_states from SQLite entity_snapshots table at process startup.
    """
    entity_states = {}
    ip_states = {}
    
    if not os.path.exists(db_path):
        logger.info(f"No existing SQLite database found at '{db_path}'. Starting with empty entity states.")
        return entity_states, ip_states
        
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT entity_id, state_json FROM entity_snapshots")
        rows = cursor.fetchall()
        conn.close()
        
        for entity_id, state_json in rows:
            data = json.loads(state_json)
            estate = EntityFeatureState(entity_id, data.get("entity_type", "user"))
            estate.event_count = data.get("event_count", 0)
            estate.ewma_duration_mean = data.get("ewma_duration_mean", 1800.0)
            estate.ewma_duration_std = data.get("ewma_duration_std", 480.0)
            estate.ewma_login_hour = data.get("ewma_login_hour", 9.0)
            estate.seen_resources = set(data.get("seen_resources", []))
            estate.known_devices = set(data.get("known_devices", []))
            
            entity_states[entity_id] = estate
            
        logger.info(f"Restored {len(entity_states)} entity states from SQLite snapshot table.")
    except Exception as e:
        logger.error(f"Error restoring entity states from SQLite: {e}")
        
    return entity_states, ip_states


def get_alerts(db_path: str = DEFAULT_DB_PATH, limit: int = 50, entity_id: str = None) -> list[dict]:
    """
    Queries flagged alerts from SQLite, ordered by id DESC.
    """
    if not os.path.exists(db_path):
        return []
        
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    if entity_id:
        cursor.execute("""
            SELECT id, entity_id, entity_type, timestamp, risk_score, anomaly_type, confidence, agreement, explanation_text, reason_codes
            FROM alerts WHERE entity_id = ? ORDER BY id DESC LIMIT ?
        """, (entity_id, limit))
    else:
        cursor.execute("""
            SELECT id, entity_id, entity_type, timestamp, risk_score, anomaly_type, confidence, agreement, explanation_text, reason_codes
            FROM alerts ORDER BY id DESC LIMIT ?
        """, (limit,))
        
    rows = cursor.fetchall()
    conn.close()
    
    alerts = []
    for r in rows:
        alerts.append({
            "id": r[0],
            "entity_id": r[1],
            "entity_type": r[2],
            "timestamp": r[3],
            "risk_score": r[4],
            "anomaly_type": r[5],
            "confidence": r[6],
            "agreement": r[7],
            "explanation_text": r[8],
            "reason_codes": json.loads(r[9]) if r[9] else []
        })
    return alerts


def get_entity_history(db_path: str = DEFAULT_DB_PATH, entity_id: str = "") -> dict:
    """
    Queries an entity's recent alerts and risk profile for the analyst drill-down view.
    """
    alerts = get_alerts(db_path, limit=20, entity_id=entity_id)
    
    # Read snapshot
    snapshot_info = {}
    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT state_json FROM entity_snapshots WHERE entity_id = ?", (entity_id,))
        row = cursor.fetchone()
        conn.close()
        if row:
            snapshot_info = json.loads(row[0])
            
    return {
        "entity_id": entity_id,
        "recent_alerts": alerts,
        "profile_snapshot": snapshot_info
    }

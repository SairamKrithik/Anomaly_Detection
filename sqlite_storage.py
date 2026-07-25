"""
SQLITE STORAGE MODULE
=====================
Handles persistence of flagged security alerts and periodic entity state snapshots to SQLite.
Zero server setup, single file, local to FastAPI process backend.
"""

import os
import json
import sqlite3
import logging
import pandas as pd

logger = logging.getLogger("SQLiteStorage")
DB_PATH = "security_events.db"


def init_db(db_path: str = DB_PATH):
    """
    Initializes SQLite database schema for alerts and entity state history.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Table 1: Flagged Alerts
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS flagged_alerts (
            alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            risk_score REAL NOT NULL,
            anomaly_type TEXT NOT NULL,
            confidence REAL NOT NULL,
            agreement INTEGER,
            explanation_text TEXT NOT NULL,
            reason_codes TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Table 2: Entity Rolling State Snapshots
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS entity_state_snapshots (
            entity_id TEXT PRIMARY KEY,
            entity_type TEXT NOT NULL,
            event_count INTEGER NOT NULL,
            ewma_duration_mean REAL NOT NULL,
            ewma_duration_std REAL NOT NULL,
            ewma_login_hour REAL NOT NULL,
            seen_resources TEXT NOT NULL,
            known_devices TEXT NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    conn.commit()
    conn.close()
    logger.info(f"Initialized SQLite database schema at '{db_path}'.")


def save_entity_state_sqlite(entity_id: str, state_obj, db_path: str = DB_PATH):
    """
    Saves an entity's rolling state snapshot to SQLite.
    """
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    seen_res_json = json.dumps(list(getattr(state_obj, "seen_resources", [])))
    known_dev_json = json.dumps(list(getattr(state_obj, "known_devices", [])))
    
    cursor.execute("""
        INSERT OR REPLACE INTO entity_state_snapshots 
        (entity_id, entity_type, event_count, ewma_duration_mean, ewma_duration_std, ewma_login_hour, seen_resources, known_devices)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        entity_id,
        getattr(state_obj, "entity_type", "user"),
        getattr(state_obj, "event_count", 0),
        float(getattr(state_obj, "ewma_duration_mean", 1800.0)),
        float(getattr(state_obj, "ewma_duration_std", 480.0)),
        float(getattr(state_obj, "ewma_login_hour", 9.0)),
        seen_res_json,
        known_dev_json
    ))
    
    conn.commit()
    conn.close()


def load_entity_state_sqlite(entity_id: str, entity_states_dict: dict, db_path: str = DB_PATH) -> bool:
    """
    Loads an entity's rolling state snapshot from SQLite into memory entity_states dict.
    Returns True if recovered from SQLite, False otherwise.
    """
    if not os.path.exists(db_path):
        return False
        
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT entity_type, event_count, ewma_duration_mean, ewma_duration_std, ewma_login_hour, seen_resources, known_devices FROM entity_state_snapshots WHERE entity_id = ?", (entity_id,))
    row = cursor.fetchone()
    conn.close()
    
    if row is None:
        return False
        
    entity_type, event_count, ewma_mean, ewma_std, ewma_hour, seen_res_json, known_dev_json = row
    
    from feature_engineering import EntityFeatureState
    state = EntityFeatureState(entity_id, entity_type)
    state.event_count = event_count
    state.ewma_duration_mean = ewma_mean
    state.ewma_duration_std = ewma_std
    state.ewma_login_hour = ewma_hour
    state.seen_resources = set(json.loads(seen_res_json))
    state.known_devices = set(json.loads(known_dev_json))
    
    entity_states_dict[entity_id] = state
    return True

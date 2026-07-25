"""
FASTAPI BACKEND SERVICE
=======================
Main application entrypoint exposing WebSocket streaming (/stream) and REST API endpoints
(/alerts, /entities/{entity_id}/history, /health).
"""

import os
import sys
import json
import sqlite3
import logging
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.encoders import jsonable_encoder

# Ensure parent directory is in sys.path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from backend.models_loader import load_all_models
from backend.storage import init_schema, restore_entity_state_from_sqlite, get_alerts, get_entity_history
from backend.pipeline import process_event
from backend.replay import register_websocket, unregister_websocket, broadcast_event, replay_synthetic_log
from feature_engineering import DEFAULT_FEATURE_CONFIG

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FastAPIBackend")

# Load configuration
def load_config() -> dict:
    config_path = os.path.join(parent_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return json.load(f)
    return {
        "alert_threshold": 0.35,
        "low_confidence_update_threshold": 0.35,
        "replay_speed": 10.0,
        "entity_snapshot_write_interval": 20,
        "db_path": "anomaly.db",
        "port": 8000,
        "cors_origins": ["*"]
    }

config = load_config()

app = FastAPI(
    title="AI-Powered Behavioral Anomaly Detection API",
    description="Near-real-time streaming anomaly detection & attack classification service",
    version="1.0.0"
)

# Configure CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.get("cors_origins", ["*"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    """
    App Startup Hook: Loads ML models, restores SQLite entity states, initializes schema.
    Fails loudly if any required model is missing.
    """
    logger.info("Starting up Backend Service...")
    app.state.config = config
    app.state.alert_threshold = config.get("alert_threshold", 0.35)
    app.state.low_confidence_update_threshold = config.get("low_confidence_update_threshold", 0.35)
    app.state.replay_speed = config.get("replay_speed", 10.0)
    app.state.entity_snapshot_write_interval = config.get("entity_snapshot_write_interval", 20)
    app.state.feature_config = DEFAULT_FEATURE_CONFIG

    # Load models (fails loudly on error)
    models_dir = os.path.join(parent_dir, "models")
    app.state.models = load_all_models(models_dir=models_dir)

    # SQLite database connection & restore entity state
    db_path = os.path.join(parent_dir, config.get("db_path", "anomaly.db"))
    app.state.db_path = db_path
    app.state.db_conn = sqlite3.connect(db_path, check_same_thread=False)
    init_schema(app.state.db_conn)

    app.state.entity_states, app.state.ip_states = restore_entity_state_from_sqlite(db_path=db_path)
    logger.info("Startup sequence completed cleanly.")


@app.get("/health")
def health_check():
    """
    Health check endpoint for Render/Railway deployment health monitoring.
    """
    models_loaded = hasattr(app.state, "models") and app.state.models is not None
    return {
        "status": "healthy" if models_loaded else "unhealthy",
        "models_loaded": models_loaded,
        "active_entities": len(app.state.entity_states) if hasattr(app.state, "entity_states") else 0,
        "alert_threshold": app.state.alert_threshold if hasattr(app.state, "alert_threshold") else 0.35
    }


@app.get("/alerts")
def fetch_alerts(limit: int = Query(50, ge=1, le=500), entity_id: Optional[str] = None):
    """
    Returns recent flagged alerts from SQLite, ordered by id DESC.
    """
    db_path = getattr(app.state, "db_path", "anomaly.db")
    alerts = get_alerts(db_path=db_path, limit=limit, entity_id=entity_id)
    return alerts


@app.get("/entities/{entity_id}/history")
def fetch_entity_history(entity_id: str):
    """
    Returns entity's recent alerts and risk profile snapshot for analyst drill-down.
    """
    db_path = getattr(app.state, "db_path", "anomaly.db")
    history = get_entity_history(db_path=db_path, entity_id=entity_id)
    return history


@app.websocket("/stream")
async def stream_events(websocket: WebSocket):
    """
    WebSocket streaming endpoint replaying synthetic logs in near-real-time,
    scoring each event through the full two-stage ML pipeline.
    """
    await register_websocket(websocket)
    try:
        dataset_file = os.path.join(parent_dir, "synthetic_access_logs.parquet")
        replay_speed = getattr(app.state, "replay_speed", 10.0)
        
        async for raw_event in replay_synthetic_log(dataset_path=dataset_file, speed_multiplier=replay_speed):
            # Process event through feature_engineering -> Stage 1 -> Stage 2 -> SQLite
            result = process_event(app, raw_event)
            # Broadcast to all connected WebSockets
            await broadcast_event(result)
    except WebSocketDisconnect:
        unregister_websocket(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        unregister_websocket(websocket)


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", config.get("port", 8000)))
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port, reload=True)

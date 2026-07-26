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
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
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
        "alert_threshold": 0.50,
        "low_confidence_update_threshold": 0.65,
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
    allow_origins=["*"],
    allow_credentials=False,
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
    app.state.alert_threshold = config.get("alert_threshold", 0.50)
    app.state.low_confidence_update_threshold = config.get("low_confidence_update_threshold", 0.65)
    app.state.replay_speed = config.get("replay_speed", 10.0)
    app.state.entity_snapshot_write_interval = config.get("entity_snapshot_write_interval", 20)
    app.state.feature_config = DEFAULT_FEATURE_CONFIG

    # Load models (fails loudly on error)
    models_dir = os.path.join(parent_dir, "models")
    app.state.models = load_all_models(models_dir=models_dir)

    # SQLite database connection & schema
    db_path = os.path.join(parent_dir, config.get("db_path", "anomaly.db"))
    app.state.db_path = db_path
    app.state.db_conn = sqlite3.connect(db_path, check_same_thread=False)
    init_schema(app.state.db_conn)

    # Start with fresh entity states for each server session.
    # Restoring stale snapshots from a previous run can corrupt baselines
    # (e.g., event_count > 20 but empty events_deque skips cold-start damping).
    app.state.entity_states = {}
    app.state.ip_states = {}
    app.state.is_streaming = False
    logger.info("Initialized fresh entity states and set initial stream state to paused.")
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
        "alert_threshold": app.state.alert_threshold if hasattr(app.state, "alert_threshold") else 0.50,
        "is_streaming": getattr(app.state, "is_streaming", False)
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


@app.post("/stream/start")
async def start_stream():
    """
    Start or resume the live simulation replay stream.
    """
    logger.info("Received request to start/resume live stream...")
    app.state.is_streaming = True
    if not hasattr(app.state, "replay_task") or app.state.replay_task is None or app.state.replay_task.done():
        app.state.replay_task = asyncio.create_task(shared_replay_worker(app))
        logger.info("Launched new shared replay worker on stream start.")
    return {"status": "success", "is_streaming": True}


@app.post("/stream/pause")
async def pause_stream():
    """
    Pause the live simulation replay stream in-place.
    """
    logger.info("Received request to pause live stream...")
    app.state.is_streaming = False
    return {"status": "success", "is_streaming": False}


@app.post("/reset")
async def reset_simulation():
    """
    Reset simulation state: cancels active replay worker, clears in-memory entity/IP states,
    wipes database alerts and snapshots, and restarts the background replay worker in paused state.
    """
    logger.info("Received request to reset simulation state...")
    app.state.is_streaming = False
    if hasattr(app.state, "replay_task") and app.state.replay_task is not None and not app.state.replay_task.done():
        app.state.replay_task.cancel()
        app.state.replay_task = None
    
    app.state.entity_states = {}
    app.state.ip_states = {}
    
    try:
        cursor = app.state.db_conn.cursor()
        cursor.execute("DELETE FROM alerts")
        cursor.execute("DELETE FROM entity_snapshots")
        app.state.db_conn.commit()
        logger.info("Successfully wiped database tables during reset.")
    except Exception as db_err:
        logger.error(f"Error wiping database during reset: {db_err}")
        
    from backend.replay import connected_websockets
    if connected_websockets:
        app.state.replay_task = asyncio.create_task(shared_replay_worker(app))
        logger.info("Relaunched shared replay worker in paused state after reset.")
        
    return {"status": "success", "message": "Simulation reset successfully.", "is_streaming": False}


import asyncio

async def shared_replay_worker(app):
    """
    Single background worker task that reads, processes, and broadcasts
    synthetic access logs to all connected WebSocket clients.
    Resets in-memory states and database alerts tables on launch to
    ensure a clean, synchronized, real-time live simulation.
    """
    logger.info("Shared replay worker starting up...")
    app.state.entity_states = {}
    app.state.ip_states = {}
    
    # Reset SQLite database tables for a clean frontend run
    try:
        cursor = app.state.db_conn.cursor()
        cursor.execute("DELETE FROM alerts")
        cursor.execute("DELETE FROM entity_snapshots")
        app.state.db_conn.commit()
        logger.info("Cleared alerts andsnapshots database tables for worker startup.")
    except Exception as db_err:
        logger.error(f"Failed to clear database tables on worker start: {db_err}")

    try:
        dataset_file = os.path.join(parent_dir, "synthetic_access_logs.parquet")
        replay_speed = getattr(app.state, "replay_speed", 10.0)
        
        async for raw_event in replay_synthetic_log(dataset_path=dataset_file, speed_multiplier=replay_speed):
            while not getattr(app.state, "is_streaming", False):
                await asyncio.sleep(0.1)
                
            try:
                # Process event through feature_engineering -> Stage 1 -> Stage 2 -> SQLite
                result = process_event(app, raw_event)
                # Broadcast result to all active connections
                await broadcast_event(result)
            except Exception as ev_err:
                logger.error(f"Error in shared replay worker processing loop: {ev_err}")
    except asyncio.CancelledError:
        logger.info("Shared replay worker task cancelled.")
    except Exception as e:
        logger.error(f"Shared replay worker encountered error: {e}")
    finally:
        logger.info("Shared replay worker shut down.")


@app.websocket("/stream")
async def stream_events(websocket: WebSocket):
    """
    WebSocket streaming endpoint. Registers connection and starts/cancels the
    shared background replay task based on connection occupancy.
    """
    await register_websocket(websocket)
    
    # Start the shared replay task if not already running
    if not hasattr(app.state, "replay_task") or app.state.replay_task is None or app.state.replay_task.done():
        app.state.replay_task = asyncio.create_task(shared_replay_worker(app))
        logger.info("Launched new shared replay background task.")
        
    try:
        # Keep client connection open to receive broadcast payloads
        while True:
            # Block and wait for client to close/disconnect
            await websocket.receive_text()
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected inside stream handler.")
    except Exception as conn_err:
        logger.warning(f"WebSocket connection error inside stream handler: {conn_err}")
    finally:
        unregister_websocket(websocket)
        # Stop background task if no clients are listening
        from backend.replay import connected_websockets
        if not connected_websockets:
            if hasattr(app.state, "replay_task") and app.state.replay_task is not None:
                app.state.replay_task.cancel()
                app.state.replay_task = None
                logger.info("Cancelled shared replay background task because all clients disconnected.")


# ---------------------------------------------------------------------------
# Serve the production React frontend build from the backend (single-origin)
# This eliminates ALL cross-origin / CORS / hostname issues on cloud deploy.
# ---------------------------------------------------------------------------
frontend_dist = os.path.join(parent_dir, "frontend", "dist")
if os.path.isdir(frontend_dist):
    # Mount static assets (JS, CSS, images) under /assets
    assets_dir = os.path.join(frontend_dist, "assets")
    if os.path.isdir(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend-assets")

    # Catch-all: serve index.html for any non-API route (SPA client-side routing)
    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        # If the requested file exists in dist, serve it (e.g. favicon, manifest)
        file_path = os.path.join(frontend_dist, full_path)
        if full_path and os.path.isfile(file_path):
            return FileResponse(file_path)
        # Otherwise serve index.html for SPA routing
        return FileResponse(os.path.join(frontend_dist, "index.html"))

    logger.info(f"Mounted frontend static build from: {frontend_dist}")
else:
    logger.warning(f"Frontend dist directory not found at {frontend_dist}. API-only mode.")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", config.get("port", 8000)))
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port, reload=True)

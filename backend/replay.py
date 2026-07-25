"""
REPLAY GENERATOR & WEBSOCKET PUB/SUB STREAMING MODULE
=====================================================
Replays synthetic access logs on a timer with a configurable speed multiplier.
Broadcasting fanout supports multiple concurrent WebSocket clients.
"""

import os
import sys
import json
import asyncio
import logging
import pandas as pd
from fastapi import WebSocket, WebSocketDisconnect

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

logger = logging.getLogger("ReplayStream")

# Active WebSocket connections list for multi-client broadcasting
connected_websockets: set[WebSocket] = set()


async def register_websocket(websocket: WebSocket):
    await websocket.accept()
    connected_websockets.add(websocket)
    logger.info(f"WebSocket client connected. Total connected clients: {len(connected_websockets)}")


def unregister_websocket(websocket: WebSocket):
    if websocket in connected_websockets:
        connected_websockets.remove(websocket)
        logger.info(f"WebSocket client disconnected. Total connected clients: {len(connected_websockets)}")


async def broadcast_event(result_dict: dict):
    """
    Broadcasts a processed event result to all connected WebSocket clients.
    """
    if not connected_websockets:
        return
        
    # Serialize datetime/timestamp objects for JSON transmission
    serialized = {}
    for k, v in result_dict.items():
        if isinstance(v, (pd.Timestamp, pd.Series)):
            serialized[k] = str(v)
        else:
            serialized[k] = v
            
    payload = json.dumps(serialized)
    
    # Broadcast concurrently to active connections
    disconnected = []
    for ws in list(connected_websockets):
        try:
            await ws.send_text(payload)
        except Exception:
            disconnected.append(ws)
            
    for ws in disconnected:
        unregister_websocket(ws)


async def replay_synthetic_log(dataset_path: str = "synthetic_access_logs.parquet", speed_multiplier: float = 10.0):
    """
    Async generator reading synthetic access log dataset and yielding raw event dictionaries.
    Calculates simulated time diffs and sleeps according to speed_multiplier.
    """
    if not os.path.exists(dataset_path):
        root_path = os.path.join(parent_dir, dataset_path)
        if os.path.exists(root_path):
            dataset_path = root_path
        else:
            logger.error(f"Replay dataset file '{dataset_path}' not found!")
            return

    logger.info(f"Loading synthetic log dataset from '{dataset_path}' for replay...")
    if dataset_path.endswith(".parquet"):
        df = pd.read_parquet(dataset_path)
    else:
        df = pd.read_csv(dataset_path)
        
    df = df.sort_values(by="timestamp").reset_index(drop=True)
    n_rows = len(df)
    logger.info(f"Loaded {n_rows} events for replay (speed_multiplier={speed_multiplier}x).")

    prev_time = None
    for idx, row in df.iterrows():
        raw_event = row.to_dict()
        curr_time = pd.to_datetime(raw_event["timestamp"])
        
        if prev_time is not None:
            simulated_dt_seconds = (curr_time - prev_time).total_seconds()
            if simulated_dt_seconds > 0:
                # Compress time by speed_multiplier (max sleep 0.1s to maintain high demo throughput)
                sleep_time = min(0.1, simulated_dt_seconds / float(speed_multiplier * 60.0))
                await asyncio.sleep(sleep_time)
                
        prev_time = curr_time
        yield raw_event

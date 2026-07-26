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


import math
import datetime
import numpy as np

def make_json_serializable(obj):
    if obj is None:
        return None
    elif isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return obj
    elif isinstance(obj, dict):
        return {str(k): make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        return [make_json_serializable(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return [make_json_serializable(v) for v in obj.tolist()]
    elif isinstance(obj, (np.float32, np.float64, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    elif isinstance(obj, (np.int32, np.int64, np.integer)):
        return int(obj)
    elif isinstance(obj, (pd.Timestamp, datetime.datetime, datetime.date)):
        return str(obj)
    elif hasattr(obj, "to_dict"):
        return make_json_serializable(obj.to_dict())
    else:
        try:
            if pd.isna(obj):
                return None
        except Exception:
            pass
        return str(obj)


async def broadcast_event(result_dict: dict):
    """
    Broadcasts a processed event result to all connected WebSocket clients.
    """
    if not connected_websockets:
        return
        
    try:
        clean_dict = make_json_serializable(result_dict)
        payload = json.dumps(clean_dict)
    except Exception as e:
        logger.error(f"Error serializing WebSocket broadcast payload: {e}")
        return
    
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
    
    Key behaviors:
    1. Strips ground-truth 'label' from events so pipeline scores blind (real-time simulation)
    2. Preserves label in a separate '_ground_truth_label' key for dashboard display only
    3. Calculates simulated time diffs and sleeps according to speed_multiplier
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
    logger.info(f"Loaded {n_rows} events for continuous replay stream.")

    loop_count = 0
    while True:
        loop_count += 1
        logger.info(f"Starting replay stream loop #{loop_count} ({n_rows} events)...")
        prev_time = None
        
        # Shift time forward by 90 days for each subsequent loop to ensure chronological continuity
        time_shift = pd.Timedelta(days=90 * (loop_count - 1))
        
        for idx, row in df.iterrows():
            raw_event = row.to_dict()
            curr_time = pd.to_datetime(raw_event["timestamp"]) + time_shift
            raw_event["timestamp"] = str(curr_time)
            
            # Strip ground-truth label so pipeline scores blind (simulates real-time)
            ground_truth_label = raw_event.pop("label", "normal")
            # Attach as metadata for dashboard display (NOT used by feature engineering)
            raw_event["_ground_truth_label"] = ground_truth_label
            
            # Dynamic smooth sleep pacing
            if prev_time is not None:
                simulated_dt_seconds = (curr_time - prev_time).total_seconds()
                if simulated_dt_seconds > 0:
                    sleep_time = max(0.02, min(0.08, simulated_dt_seconds / float(speed_multiplier * 60.0)))
                else:
                    sleep_time = 0.02
                await asyncio.sleep(sleep_time)
            else:
                await asyncio.sleep(0.02)
                
            prev_time = curr_time
            yield raw_event


"""
PIPELINE ORCHESTRATION MODULE
==============================
Chains feature_engineering -> Stage 1 baseline scoring -> Stage 2 attack classification.
Handles anti-poisoning EWMA updates and SQLite alert persistence.
"""

import os
import sys
import logging

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from feature_engineering import build_features_online
from stage1_baseline import score_event
from stage2_classification import classify_event
from backend.storage import persist_alert, save_entity_snapshot

logger = logging.getLogger("Pipeline")


def process_event(app, raw_event: dict) -> dict:
    """
    Main pipeline orchestration function.
    Chains build_features_online -> score_event -> classify_event -> persist_alert.
    """
    entity_id = str(raw_event.get("entity_id", "unknown"))
    entity_type = str(raw_event.get("entity_type", "user"))
    
    # 1. Feature Engineering
    features = build_features_online(
        raw_event, app.state.entity_states, app.state.ip_states, app.state.feature_config, is_offline_training=False
    )
    
    # 2. Stage 1 Baseline Anomaly Scoring
    stage1_scorer = app.state.models["stage1_scorer"]
    stage1_result = score_event(
        features, entity_id, entity_type, app.state.entity_states, scorer_instance=stage1_scorer
    )
    
    result = {**raw_event, **stage1_result}
    
    # 3. Stage 2 Attack-Type Classification (if risk_score >= alert_threshold)
    risk_score = stage1_result["risk_score"]
    if risk_score >= app.state.alert_threshold:
        stage2_classifier = app.state.models["stage2_classifier"]
        stage2_result = classify_event(
            features, risk_score, stage1_result["top_contributing_features"], classifier_instance=stage2_classifier
        )
        result.update(stage2_result)
        
        # Persist ONLY flagged events to SQLite
        try:
            persist_alert(app.state.db_conn, result)
        except Exception as e:
            logger.error(f"Error persisting alert to SQLite: {e}")
            
    # 4. Anti-Poisoning Safeguard: EWMA Drift Update (ONLY if low-risk event)
    if risk_score < app.state.low_confidence_update_threshold:
        estate = app.state.entity_states.get(entity_id)
        if estate:
            # Update cumulative memory securely (prevent poisoning)
            resource = raw_event.get("resource_accessed")
            if resource:
                estate.seen_resources.add(str(resource))
            device = raw_event.get("device_fingerprint")
            if device:
                estate.known_devices.add(str(device))
                
            # Update EWMA baseline securely
            import pandas as pd
            duration = raw_event.get("session_duration")
            duration = float(duration) if duration else 1800.0
            timestamp = pd.to_datetime(raw_event["timestamp"])
            curr_hr = timestamp.hour + timestamp.minute / 60.0
            estate.update_ewma_stats(duration, curr_hr, alpha=app.state.feature_config.get("ewma_alpha", 0.05))
        
    # 5. Periodic Entity State Snapshot to SQLite
    estate = app.state.entity_states.get(entity_id)
    if estate and hasattr(estate, "event_count") and estate.event_count > 0:
        if estate.event_count % app.state.entity_snapshot_write_interval == 0:
            try:
                save_entity_snapshot(app.state.db_conn, entity_id, estate)
            except Exception as e:
                logger.error(f"Error saving entity snapshot to SQLite: {e}")
                
    return result

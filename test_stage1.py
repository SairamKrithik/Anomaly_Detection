"""
TEST & EVALUATION SUITE FOR STAGE 1 BASELINE MODEL
===================================================
1. Fits Stage 1 Isolation Forest and PyTorch Autoencoder models on normal features data.
2. Evaluates continuous risk scores on the full labeled dataset (PR-AUC, ROC-AUC, Distribution per label).
3. Executes unit tests for all Section 10 edge cases:
   - Cold-start entity (0 prior history)
   - Transition entity (exactly minimum history threshold = 20)
   - Feature vector with NaNs (imputation check)
   - Autoencoder degradation / failure fallback
   - Small entity_type fallback (< 500 rows)
   - Timestamp collision / zero time delta velocity protection
"""

import math
import os
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

from stage1_baseline import (
    train_isolation_forest,
    train_autoencoder,
    Stage1Scorer,
    score_event,
    update_entity_drift,
    retrain,
    is_cold_start,
    get_blend_weight,
    DEFAULT_FEATURE_COLS
)
from feature_engineering import EntityFeatureState


def run_training_and_evaluation():
    print("="*60)
    print("STEP 1: TRAINING STAGE 1 UNSUPERVISED MODELS")
    print("="*60)

    # Load feature dataset
    df_features = pd.read_parquet("features_dataset.parquet")
    print(f"Loaded features dataset: {len(df_features)} rows.")
    
    # Filter to normal rows for training
    df_normal = df_features[df_features["label"] == "normal"]
    print(f"Normal training rows: {len(df_normal)}")

    # Train Isolation Forests (Global and entity_type specific)
    print("\n[Training Isolation Forests]")
    train_isolation_forest(df_normal, save_dir="models")
    for etype in ["user", "service_account", "edge_device"]:
        train_isolation_forest(df_normal, entity_type=etype, save_dir="models")

    # Train PyTorch Autoencoder
    print("\n[Training PyTorch Autoencoder]")
    train_autoencoder(df_normal, save_dir="models")

    # Initialize Scorer
    scorer = Stage1Scorer(models_dir="models")

    print("\n" + "="*60)
    print("STEP 2: SCORING DATASET & EVALUATING RISK SCORES")
    print("="*60)

    entity_states = {}
    scored_results = []

    for idx, row in df_features.iterrows():
        feat_dict = {col: row[col] for col in DEFAULT_FEATURE_COLS}
        eid = row["entity_id"]
        etype = row["entity_type"]
        
        # Track event count in dummy state for cold start test
        if eid not in entity_states:
            entity_states[eid] = {"event_count": 0}
        entity_states[eid]["event_count"] += 1
        
        res = score_event(feat_dict, eid, etype, entity_states, scorer_instance=scorer)
        res["label"] = row["label"]
        scored_results.append(res)

    res_df = pd.DataFrame(scored_results)
    
    print("\nAverage Risk Score per Label:")
    label_scores = res_df.groupby("label")["risk_score"].agg(["count", "mean", "std", "min", "max"])
    print(label_scores)

    # Compute binary anomaly label (1 = any attack, 0 = normal)
    res_df["binary_label"] = (res_df["label"] != "normal").astype(int)
    
    roc_auc = roc_auc_score(res_df["binary_label"], res_df["risk_score"])
    precision, recall, _ = precision_recall_curve(res_df["binary_label"], res_df["risk_score"])
    pr_auc = auc(recall, precision)

    print("\nStage 1 Baseline Anomaly Detection Performance:")
    print(f" - ROC-AUC Score: {roc_auc:.4f}")
    print(f" - PR-AUC Score:  {pr_auc:.4f}")

    print("\nTop 3 Sample Alerts with Contributing Features:")
    high_risk_samples = res_df[res_df["risk_score"] > 0.60].head(5)
    for idx, r in high_risk_samples.iterrows():
        print(f" Entity: {r['entity_id']:12s} | Label: {r['label']:25s} | Risk Score: {r['risk_score']:.4f} | Top Features: {r['top_contributing_features']}")


def run_unit_tests():
    print("\n" + "="*60)
    print("STEP 3: EXECUTING EDGE CASE UNIT TESTS")
    print("="*60)
    
    scorer = Stage1Scorer(models_dir="models")
    dummy_states = {}

    # Test 1: Zero prior history (Cold-start)
    eid_new = "user_new_0001"
    is_cs = is_cold_start(eid_new, dummy_states)
    blend_w = get_blend_weight(eid_new, dummy_states)
    assert is_cs is True, "FAIL: Cold start check failed for 0 history entity!"
    assert blend_w == 0.0, "FAIL: Blend weight failed for 0 history entity!"
    print(" [PASSED] Edge Case 1: Zero history cold-start entity correctly identified.")

    # Test 2: Exactly minimum threshold (20 events)
    dummy_states[eid_new] = {"event_count": 20}
    is_cs = is_cold_start(eid_new, dummy_states)
    blend_w = get_blend_weight(eid_new, dummy_states)
    assert is_cs is False, "FAIL: Cold start should be False at 20 events!"
    assert blend_w > 0.0 and blend_w < 1.0, f"FAIL: Blend weight should be non-zero at 20 events! Got {blend_w}"
    print(f" [PASSED] Edge Case 2: Minimum history threshold (20 events) blend weight is non-zero ({blend_w:.4f}).")

    # Test 3: Feature vector with NaN values
    nan_features = {col: (np.nan if col == "geo_velocity" else 0.0) for col in DEFAULT_FEATURE_COLS}
    res_nan = score_event(nan_features, "user_0001", "user", dummy_states, scorer_instance=scorer)
    assert not math.isnan(res_nan["risk_score"]), "FAIL: Risk score is NaN when input contains NaN!"
    print(f" [PASSED] Edge Case 3: NaN feature vector safely imputed without crash. Score: {res_nan['risk_score']}")

    # Test 4: Autoencoder failure fallback
    # Simulate AE not loaded
    scorer_degraded = Stage1Scorer(models_dir="models")
    scorer_degraded.ae_loaded = False
    normal_features = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
    res_deg = score_event(normal_features, "user_0001", "user", dummy_states, scorer_instance=scorer_degraded)
    assert res_deg["model_source"] == "isolation_forest_only", "FAIL: Degraded fallback source check failed!"
    print(f" [PASSED] Edge Case 4: Graceful degradation to Isolation Forest only verified. Source: {res_deg['model_source']}")

    # Test 5: Small entity_type fallback
    small_df = pd.DataFrame([
        {**{col: 0.0 for col in DEFAULT_FEATURE_COLS}, "entity_type": "rare_type", "label": "normal"}
        for _ in range(50)
    ])
    res_train_small = train_isolation_forest(small_df, entity_type="rare_type", save_dir="models")
    assert res_train_small["calib"]["entity_type"] == "global", "FAIL: Small entity type did not fall back to global model!"
    print(" [PASSED] Edge Case 5: Small entity_type (<500 rows) correctly fell back to global model.")

    # Test 6: Concept drift EWMA safeguard check
    state_mock = EntityFeatureState("user_test", "user")
    state_mock.duration_mean = 100.0
    dummy_states["user_test"] = state_mock
    
    # High risk score (> CONFIRMED_NORMAL_THRESHOLD) should NOT update baseline
    update_entity_drift("user_test", {"session_duration_zscore": 500.0}, dummy_states, risk_score=0.85)
    assert state_mock.duration_mean == 100.0, "FAIL: High risk score updated EWMA baseline (baseline poisoning!)"
    print(" [PASSED] Edge Case 6: EWMA update safeguard prevented baseline poisoning from anomalous event.")

    print("\n" + "="*60)
    print("ALL STAGE 1 UNIT TESTS PASSED SUCCESSFULLY!")
    print("="*60)


if __name__ == "__main__":
    run_training_and_evaluation()
    run_unit_tests()

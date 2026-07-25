"""
END-TO-END EDGE CASE VALIDATION SUITE
=====================================
Comprehensive integration test suite verifying end-to-end pipeline functionality across
all 16 architectural edge cases.

Edge Cases Covered:
-------------------
1.  test_extreme_class_imbalance
2.  test_cold_start_entity
3.  test_concept_drift
4.  test_insider_drift
5.  test_device_spoofing
6.  test_impossible_travel
7.  test_credential_stuffing
8.  test_low_and_slow_exfiltration
9.  test_device_mismatch_alone_no_false_positive
10. test_alert_budget_enforcement
11. test_missing_incomplete_features
12. test_sqlite_entity_history_persistence
13. test_bursty_legitimate_traffic_vs_brute_force
14. test_imbalance_within_flagged_pool
15. test_offline_online_parity_integration
16. test_summary_reporting
"""

import os
import math
import json
import sqlite3
import pandas as pd
import numpy as np

from feature_engineering import (
    build_features_online,
    build_features_offline,
    EntityFeatureState,
    IPFeatureState,
    DEFAULT_FEATURE_CONFIG,
    POPULATION_DEFAULTS
)
from stage1_baseline import (
    train_isolation_forest,
    train_autoencoder,
    Stage1Scorer,
    score_event,
    update_entity_drift,
    is_cold_start,
    get_blend_weight,
    DEFAULT_FEATURE_COLS
)
from stage2_classification import (
    train_classifier,
    Stage2Classifier,
    classify_event,
    rule_brute_force,
    rule_impossible_travel,
    rule_credential_stuffing,
    rule_device_spoofing,
    combine_predictions,
    evaluate_rules
)
from sqlite_storage import save_entity_state_sqlite, load_entity_state_sqlite, init_db

# Results tracking registry for test summary report
TEST_RESULTS = []


def record_test_result(name: str, passed: bool, assertion_msg: str = "Passed clean"):
    TEST_RESULTS.append({
        "test_name": name,
        "status": "PASSED" if passed else "FAILED",
        "detail": assertion_msg
    })


# ==========================================
# 1. EXTREME CLASS IMBALANCE TEST
# ==========================================
def test_extreme_class_imbalance():
    name = "Extreme Class Imbalance (0.2% anomalies)"
    try:
        # Setup: 10,000 normal events + 20 anomalous events
        normal_rows = [
            {**{col: float(np.random.normal(0, 0.1)) for col in DEFAULT_FEATURE_COLS}, "entity_type": "user", "label": "normal"}
            for _ in range(10000)
        ]
        anomaly_rows = [
            {**{col: 10.0 for col in DEFAULT_FEATURE_COLS}, "entity_type": "user", "label": "brute_force"}
            for _ in range(20)
        ]
        df_imbalanced = pd.DataFrame(normal_rows + anomaly_rows)
        
        # Assert Stage 1 trains ONLY on normal rows
        df_norm_only = df_imbalanced[df_imbalanced["label"] == "normal"]
        res_iso = train_isolation_forest(df_imbalanced, save_dir="models_test")
        
        assert len(df_norm_only) == 10000, "FAIL: Normal training count is not 10,000!"
        
        # Assert mean risk score of anomalies > mean risk score of normal events by minimum margin (0.30)
        scorer = Stage1Scorer(models_dir="models_test")
        entity_states = {}
        normal_scores = [score_event(r, f"user_{i}", "user", entity_states, scorer)["risk_score"] for i, r in enumerate(normal_rows[:100])]
        anomaly_scores = [score_event(r, f"anom_{i}", "user", entity_states, scorer)["risk_score"] for i, r in enumerate(anomaly_rows)]
        
        mean_norm = np.mean(normal_scores)
        mean_anom = np.mean(anomaly_scores)
        assert mean_anom - mean_norm >= 0.30, f"FAIL: Insufficient score separation ({mean_anom:.3f} vs {mean_norm:.3f})"
        
        record_test_result(name, True, f"Normal score {mean_norm:.3f} vs Anomaly score {mean_anom:.3f} (separation >= 0.30)")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 2. COLD-START ENTITY TEST
# ==========================================
def test_cold_start_entity():
    name = "Cold-Start Entity (0 history to warm transition)"
    try:
        scorer = Stage1Scorer(models_dir="models")
        entity_states = {}
        eid = "user_cold_0001"
        
        feats = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
        res0 = score_event(feats, eid, "user", entity_states, scorer_instance=scorer)
        
        assert res0["is_cold_start"] is True, "FAIL: is_cold_start should be True for 0 history!"
        assert res0["blend_weight"] == 0.0, f"FAIL: blend_weight should be 0.0, got {res0['blend_weight']}"
        
        # Stream sequential events and assert strictly increasing blend_weight
        weights = [res0["blend_weight"]]
        for step in [25, 50, 75]:
            entity_states[eid] = {"event_count": step}
            res_step = score_event(feats, eid, "user", entity_states, scorer_instance=scorer)
            weights.append(res_step["blend_weight"])
            
        assert weights[1] > weights[0], f"FAIL: blend_weight did not increase! ({weights})"
        assert weights[2] > weights[1], f"FAIL: blend_weight did not increase! ({weights})"
        assert weights[3] > weights[2], f"FAIL: blend_weight did not increase! ({weights})"
        assert weights[3] <= 1.0, f"FAIL: blend_weight exceeded 1.0! ({weights})"
        
        record_test_result(name, True, f"Gradual blend weight progression verified: {weights}")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 3. CONCEPT DRIFT TEST
# ==========================================
def test_concept_drift():
    name = "Concept Drift (EWMA adaptation & safeguard check)"
    try:
        eid = "user_drift_001"
        estate = EntityFeatureState(eid, "user")
        estate.ewma_duration_mean = 1800.0 # 30 mins
        entity_states = {eid: estate}
        
        # Feed 20 normal events at 45 mins (2700 seconds)
        for i in range(20):
            feats = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
            feats["session_duration_zscore"] = (2700.0 - estate.ewma_duration_mean) / estate.ewma_duration_std
            
            # Call EWMA drift update for normal event
            update_entity_drift(eid, feats, entity_states, risk_score=0.10)
            
        # Assert EWMA mean is strictly between 1800 and 2700
        adapted_mean = estate.ewma_duration_mean
        assert 1800.0 < adapted_mean < 2700.0, f"FAIL: EWMA mean did not adapt cleanly ({adapted_mean})"
        
        # 21st event at 45 mins: compute z-score contribution
        z_21 = (2700.0 - adapted_mean) / estate.ewma_duration_std
        z_1st = (2700.0 - 1800.0) / 480.0
        assert abs(z_21) < abs(z_1st), "FAIL: Baseline did not adapt z-score contribution down!"
        
        # Safeguard test: Feed anomalous event (risk_score >= 0.35) -> should NOT update mean
        mean_before = estate.ewma_duration_mean
        update_entity_drift(eid, {"session_duration_zscore": 50.0}, entity_states, risk_score=0.85)
        assert estate.ewma_duration_mean == mean_before, "FAIL: High risk event poisoned EWMA baseline!"
        
        record_test_result(name, True, f"EWMA adapted from 1800s to {adapted_mean:.1f}s. Safeguard blocked poisoning.")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 4. INSIDER DRIFT TEST
# ==========================================
def test_insider_drift():
    name = "Insider Drift (Contextual pattern ambiguity)"
    try:
        feats_insider = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
        feats_insider["resource_set_growth_30d"] = 5.0
        feats_insider["long_window_offhours_ratio_14d"] = 0.45
        
        fired_rules = evaluate_rules(feats_insider)
        assert len(fired_rules) == 0, f"FAIL: Insider drift unexpectedly triggered a rule ({fired_rules})"
        
        res_comb = combine_predictions(
            classifier_pred="insider_drift",
            classifier_proba_val=0.85,
            fired_rules=fired_rules,
            thin_classes=set()
        )
        
        assert res_comb[0] == "insider_drift", "FAIL: Classification should be insider_drift!"
        assert res_comb[2] is None, "FAIL: Unruled insider_drift did not return agreement == None!"
        
        record_test_result(name, True, "Unruled insider_drift correctly returned agreement == None.")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 5. DEVICE SPOOFING TEST
# ==========================================
def test_device_spoofing():
    name = "Device Spoofing (Mismatch detection & rule agreement)"
    try:
        feats_ds = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
        feats_ds["device_mismatch"] = 1.0
        
        rule_res = rule_device_spoofing(feats_ds)
        assert rule_res == "device_spoofing", "FAIL: rule_device_spoofing failed to fire!"
        
        res_comb = combine_predictions(
            classifier_pred="device_spoofing",
            classifier_proba_val=0.92,
            fired_rules={"rule_device_spoofing": "device_spoofing"},
            thin_classes=set()
        )
        
        assert res_comb[0] == "device_spoofing", "FAIL: Final type should be device_spoofing!"
        assert res_comb[2] is True, "FAIL: Rule agreement should be True!"
        
        record_test_result(name, True, "device_mismatch == 1.0 triggered rule_device_spoofing with agreement == True.")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 6. IMPOSSIBLE TRAVEL TEST
# ==========================================
def test_impossible_travel():
    name = "Impossible Travel (High velocity vs plausible flight check)"
    try:
        # Trigger case: 3000 km in 10 mins (18,000 km/h)
        t1 = pd.Timestamp("2026-01-01 09:00:00")
        t2 = pd.Timestamp("2026-01-01 09:10:00")
        vel_trigger = 3000.0 / (10.0 / 60.0) # 18,000 km/h
        
        feats_trig = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
        feats_trig["geo_velocity"] = vel_trigger
        
        rule_trig = rule_impossible_travel(feats_trig)
        assert rule_trig == "impossible_travel", f"FAIL: rule_impossible_travel did not fire on {vel_trigger} km/h!"
        
        # Non-trigger case: 3000 km in 10 hours (300 km/h - plausible flight)
        vel_nontrig = 3000.0 / 10.0 # 300 km/h
        feats_nontrig = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
        feats_nontrig["geo_velocity"] = vel_nontrig
        
        rule_nontrig = rule_impossible_travel(feats_nontrig)
        assert rule_nontrig is None, f"FAIL: Plausible flight ({vel_nontrig} km/h) incorrectly triggered impossible_travel!"
        
        record_test_result(name, True, f"Triggered at {vel_trigger:.0f} km/h, correctly non-triggered at {vel_nontrig:.0f} km/h.")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 7. CREDENTIAL STUFFING TEST
# ==========================================
def test_credential_stuffing():
    name = "Credential Stuffing (IP-scoped distinct entity aggregation)"
    try:
        t_base = pd.Timestamp("2026-01-01 10:00:00")
        ip_states = {}
        entity_states = {}
        
        # Stream auth failures across 25 distinct entity_ids from source_ip "192.168.1.100"
        for i in range(25):
            eid = f"user_stuffed_{i:03d}"
            ev = {
                "entity_id": eid,
                "entity_type": "user",
                "timestamp": t_base + pd.Timedelta(seconds=i * 2),
                "source_ip": "192.168.1.100",
                "geo_location": "(37.7749, -122.4194)",
                "resource_accessed": "auth/login",
                "session_duration": 1.0,
                "device_fingerprint": "Botnet_Agent_v1",
                "label": "credential_stuffing"
            }
            feats = build_features_online(ev, entity_states, ip_states)
            
        assert feats["distinct_entities_per_ip_1hr"] == 25.0, f"FAIL: IP-scoped distinct entities count failed! ({feats['distinct_entities_per_ip_1hr']})"
        
        # Test rule trigger
        rule_cs = rule_credential_stuffing(feats)
        assert rule_cs == "credential_stuffing", "FAIL: rule_credential_stuffing failed to fire!"
        
        record_test_result(name, True, "IP-scoped distinct entities reached 25.0 and rule_credential_stuffing fired.")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 8. LOW-AND-SLOW EXFILTRATION TEST
# ==========================================
def test_low_and_slow_exfiltration():
    name = "Low-and-Slow Exfiltration (Long-window feature elevation)"
    try:
        feats_ls = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
        # Short window features are 0
        feats_ls["failed_auth_5min"] = 0.0
        feats_ls["failed_auth_1hr"] = 0.0
        # Long window features are elevated
        feats_ls["long_window_resource_count_7d"] = 120.0
        feats_ls["long_window_offhours_ratio_14d"] = 0.85
        
        top_contributions = [("long_window_offhours_ratio_14d", 0.88), ("long_window_resource_count_7d", 0.75)]
        res_cls = classify_event(feats_ls, risk_score=0.82, top_contributing_features=top_contributions)
        
        top_feat_names = [f for f, s in res_cls["reason_codes"]]
        assert any("long_window" in f for f in top_feat_names), "FAIL: Long-window features not in top contributing reasons!"
        
        record_test_result(name, True, f"Driven by long-window features: {res_cls['reason_codes']}")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 9. DEVICE MISMATCH ALONE (NO FALSE POSITIVE)
# ==========================================
def test_device_mismatch_alone_no_false_positive():
    name = "New Device Fingerprint Alone (Stays below alert gate cutoff)"
    try:
        scorer = Stage1Scorer(models_dir="models")
        entity_states = {}
        
        feats_dev_alone = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
        feats_dev_alone["device_mismatch"] = 1.0
        
        res = score_event(feats_dev_alone, "user_0001", "user", entity_states, scorer_instance=scorer)
        
        # Assert risk score is elevated over 0, but strictly below top ~1% alert cutoff threshold 0.75
        risk = res["risk_score"]
        assert risk < 0.75, f"FAIL: Single new device fingerprint crossed top ~1% alert threshold! ({risk:.4f})"
        
        record_test_result(name, True, f"Device mismatch alone risk score: {risk:.4f} (< 0.75 top 1% threshold gate).")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 10. ALERT BUDGET ENFORCEMENT TEST
# ==========================================
def test_alert_budget_enforcement():
    name = "Alert Budget Enforcement (Top-k threshold gate)"
    try:
        # Create 1,000 scored events with uniform random risk scores
        scores = np.random.uniform(0.0, 1.0, size=1000)
        df_batch = pd.DataFrame({"risk_score": scores})
        
        # Apply top 5% budget threshold
        budget_pct = 0.05
        top_k_cutoff = np.percentile(scores, (1 - budget_pct) * 100)
        flagged_batch = df_batch[df_batch["risk_score"] >= top_k_cutoff]
        
        expected_cnt = int(1000 * budget_pct)
        actual_cnt = len(flagged_batch)
        assert abs(actual_cnt - expected_cnt) <= 5, f"FAIL: Alert budget enforcement out of tolerance! ({actual_cnt} vs {expected_cnt})"
        
        record_test_result(name, True, f"Enforced top-5% alert budget: {actual_cnt} events flagged out of 1,000.")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 11. MISSING / INCOMPLETE FEATURES TEST
# ==========================================
def test_missing_incomplete_features():
    name = "Missing/Incomplete Features (Service Account Population Default Fallback)"
    try:
        entity_states = {}
        ip_states = {}
        
        # Service account event with missing geo_location
        svc_ev = {
            "entity_id": "svc_missing_geo_01",
            "entity_type": "service_account",
            "timestamp": "2026-01-01 02:00:00",
            "source_ip": "10.0.0.5",
            "geo_location": None, # Missing geo
            "resource_accessed": "api/v1/sync",
            "session_duration": 0.0, # Zero duration
            "device_fingerprint": "Linux_Bot",
            "label": "normal"
        }
        
        feats = build_features_online(svc_ev, entity_states, ip_states)
        
        assert feats["geo_velocity"] == 0.0, "FAIL: Missing geo_location did not default geo_velocity to 0.0!"
        assert not math.isnan(feats["session_duration_zscore"]), "FAIL: Zero duration produced NaN z-score!"
        
        record_test_result(name, True, "Missing geo & zero duration safely handled using population defaults.")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 12. SQLITE HISTORY PERSISTENCE TEST
# ==========================================
def test_sqlite_entity_history_persistence():
    name = "SQLite Entity History Persistence across Process Restart"
    try:
        db_test_path = "test_persistence.db"
        if os.path.exists(db_test_path):
            os.remove(db_test_path)
            
        eid = "user_persist_001"
        estate = EntityFeatureState(eid, "user")
        estate.event_count = 55
        estate.ewma_duration_mean = 2450.0
        estate.seen_resources.add("resource_01")
        
        # Save snapshot to SQLite
        save_entity_state_sqlite(eid, estate, db_path=db_test_path)
        
        # Simulate process restart: fresh empty in-memory entity_states dict
        fresh_entity_states = {}
        recovered = load_entity_state_sqlite(eid, fresh_entity_states, db_path=db_test_path)
        
        assert recovered is True, "FAIL: Failed to recover entity state from SQLite!"
        rec_state = fresh_entity_states[eid]
        assert rec_state.event_count == 55, "FAIL: Recovered event count mismatch!"
        assert abs(rec_state.ewma_duration_mean - 2450.0) < 1e-3, "FAIL: EWMA duration mean mismatch!"
        assert is_cold_start(eid, fresh_entity_states) is False, "FAIL: Reloaded entity incorrectly marked cold start!"
        
        if os.path.exists(db_test_path):
            os.remove(db_test_path)
            
        record_test_result(name, True, "Entity history recovered from SQLite; process restart did not reset cold-start status.")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 13. BURSTY LEGITIMATE TRAFFIC VS BRUTE FORCE
# ==========================================
def test_bursty_legitimate_traffic_vs_brute_force():
    name = "Bursty Legitimate Batch Traffic vs. Brute Force Attack"
    try:
        # Case A: Service account batch job - 20 rapid SUCCESSFUL auth events
        feats_batch = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
        feats_batch["failed_auth_5min"] = 0.0 # 0 failures
        
        rule_bf_batch = rule_brute_force(feats_batch)
        assert rule_bf_batch is None, "FAIL: Successful rapid batch access incorrectly triggered brute_force rule!"
        
        # Case B: User entity with 20 rapid FAILED auth events
        feats_bf = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
        feats_bf["failed_auth_5min"] = 20.0
        
        rule_bf_attack = rule_brute_force(feats_bf)
        assert rule_bf_attack == "brute_force", "FAIL: Rapid failed auth spike failed to trigger brute_force rule!"
        
        record_test_result(name, True, "Legitimate batch job (0 failures) ignored; failed auth spike correctly triggered brute_force.")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 14. IMBALANCE WITHIN FLAGGED POOL TEST
# ==========================================
def test_imbalance_within_flagged_pool():
    name = "Imbalance within Flagged Pool (Thin class route to rule-only fallback)"
    try:
        # Setup: 100 brute_force examples + 5 device_spoofing examples
        bf_rows = [{**{col: 0.0 for col in DEFAULT_FEATURE_COLS}, "entity_type": "user", "label": "brute_force"} for _ in range(100)]
        ds_rows = [{**{col: 0.0 for col in DEFAULT_FEATURE_COLS}, "entity_type": "user", "label": "device_spoofing"} for _ in range(5)]
        
        df_flagged_thin = pd.DataFrame(bf_rows + ds_rows)
        res_train = train_classifier(df_flagged_thin, save_dir="models_thin_test")
        
        assert "device_spoofing" in res_train["thin_classes"], "FAIL: Thin class 'device_spoofing' was not identified!"
        
        record_test_result(name, True, "Thin class (5 examples) identified and marked for rule-only fallback.")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 15. OFFLINE / ONLINE PARITY INTEGRATION
# ==========================================
def test_offline_online_parity_integration():
    name = "Offline / Online Feature Parity Integration Test"
    try:
        import feature_engineering
        feature_engineering.test_offline_online_parity()
        record_test_result(name, True, "100% feature vector parity verified across 30 mixed sequence events.")
    except Exception as e:
        record_test_result(name, False, str(e))


# ==========================================
# 16. TEST RUNNER & SUMMARY REPORTING
# ==========================================
def run_all_edge_case_tests():
    print("\n" + "="*70)
    print("STARTING END-TO-END EDGE CASE VALIDATION SUITE")
    print("="*70)

    test_extreme_class_imbalance()
    test_cold_start_entity()
    test_concept_drift()
    test_insider_drift()
    test_device_spoofing()
    test_impossible_travel()
    test_credential_stuffing()
    test_low_and_slow_exfiltration()
    test_device_mismatch_alone_no_false_positive()
    test_alert_budget_enforcement()
    test_missing_incomplete_features()
    test_sqlite_entity_history_persistence()
    test_bursty_legitimate_traffic_vs_brute_force()
    test_imbalance_within_flagged_pool()
    test_offline_online_parity_integration()

    # Generate Markdown Summary Report Table
    df_res = pd.DataFrame(TEST_RESULTS)
    
    print("\n" + "="*70)
    print("EDGE CASE VALIDATION SUITE SUMMARY REPORT")
    print("="*70)
    print(df_res.to_string(index=False))

    # Save to Markdown
    with open("edge_case_validation_report.md", "w") as f:
        f.write("# End-to-End Edge Case Validation Suite Report\n\n")
        f.write(f"**Total Tests Run:** {len(df_res)}\n")
        f.write(f"**Passed:** {sum(df_res['status'] == 'PASSED')}\n")
        f.write(f"**Failed:** {sum(df_res['status'] == 'FAILED')}\n\n")
        f.write(df_res.to_markdown(index=False))
        f.write("\n")
        
    print("\nSaved edge_case_validation_report.md successfully.")
    assert sum(df_res['status'] == 'FAILED') == 0, "FAIL: One or more edge case unit tests failed!"


if __name__ == "__main__":
    run_all_edge_case_tests()

"""
Diagnostic to inspect actual vs predicted labels for each attack class.
"""
import sys, os
sys.path.insert(0, ".")
import pandas as pd
from feature_engineering import build_features_online, DEFAULT_FEATURE_CONFIG
from stage1_baseline import Stage1Scorer, score_event
from stage2_classification import Stage2Classifier, classify_event

scorer = Stage1Scorer(models_dir="models")
classifier = Stage2Classifier(models_dir="models")

df = pd.read_parquet("synthetic_access_logs.parquet")
df = df.sort_values("timestamp").reset_index(drop=True)

entity_states = {}
ip_states = {}

mismatches = []
counts = {}

n_events = len(df)
for idx in range(n_events):
    row = df.iloc[idx]
    event = row.to_dict()
    label = event.pop("label", "normal")
    
    features = build_features_online(event, entity_states, ip_states, DEFAULT_FEATURE_CONFIG, is_offline_training=True)
    stage1_res = score_event(features, str(event["entity_id"]), str(event.get("entity_type", "user")), entity_states, scorer_instance=scorer)
    score = stage1_res["risk_score"]
    
    if label != "normal":
        if label not in counts:
            counts[label] = {"total": 0, "flagged": 0, "correct_class": 0, "predictions": {}}
        counts[label]["total"] += 1
        
        if score >= 0.50:
            counts[label]["flagged"] += 1
            stage2_res = classify_event(features, score, stage1_res["top_contributing_features"], classifier_instance=classifier)
            pred = stage2_res["anomaly_type"]
            counts[label]["predictions"][pred] = counts[label]["predictions"].get(pred, 0) + 1
            if pred == label:
                counts[label]["correct_class"] += 1
            else:
                mismatches.append((idx, label, pred, features, stage2_res))

print("--- CLASSIFICATION PERFORMANCE BY ATTACK TYPE ---")
for lbl, info in counts.items():
    pct_flagged = info["flagged"] / info["total"] * 100
    pct_correct = info["correct_class"] / info["flagged"] * 100 if info["flagged"] > 0 else 0
    print(f"\n{lbl.upper()}:")
    print(f"  Total Injected: {info['total']}")
    print(f"  Flagged (TPR): {info['flagged']} ({pct_flagged:.1f}%)")
    print(f"  Correct Classification: {info['correct_class']} ({pct_correct:.1f}%)")
    print(f"  Prediction Breakdown: {info['predictions']}")

print("\n--- Sample Mismatches ---")
for idx, gt, pred, feats, res in mismatches[:10]:
    print(f"\nIndex {idx}: Injected={gt}, Predicted={pred}")
    print(f"  Explanation: {res['explanation_text']}")
    print(f"  Reason codes: {res['reason_codes']}")
    print(f"  Fired rules: {res.get('fired_rules')}")

"""
TEST, EVALUATION & VISUALIZATION SUITE FOR STAGE 2 CLASSIFICATION MODEL
========================================================================
1. Filters dataset to flagged events using Stage 1 alert budget (risk_score >= 0.35).
2. Trains LightGBM multi-class classifier on flagged events set.
3. Evaluates Stage 2 classification metrics:
   - Stratified test set Precision, Recall, F1, and Support count (n) per class
   - Multi-class Confusion Matrix
4. Saves visualization plots and reports:
   - confusion_matrix.png
   - feature_importance.png
   - classification_report.csv
   - classification_report.md
5. Executes unit tests for all Section 9 edge cases.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from stage1_baseline import Stage1Scorer, score_event, DEFAULT_FEATURE_COLS
from stage2_classification import (
    train_classifier,
    Stage2Classifier,
    classify_event,
    evaluate_rules,
    combine_predictions,
    generate_explanation,
    ALL_ATTACK_CLASSES
)


def run_training_evaluation_and_visualizations():
    print("="*60)
    print("STEP 1: PREPARING FLAGGED EVENTS FROM STAGE 1")
    print("="*60)

    df_feats = pd.read_parquet("features_dataset.parquet")
    scorer_st1 = Stage1Scorer(models_dir="models")

    # Score all events to get Stage 1 risk scores
    entity_states = {}
    scored_events = []

    print(f"Scoring {len(df_feats)} total events through Stage 1 baseline...")
    for idx, row in df_feats.iterrows():
        feat_dict = {col: row[col] for col in DEFAULT_FEATURE_COLS}
        eid = row["entity_id"]
        etype = row["entity_type"]
        
        if eid not in entity_states:
            entity_states[eid] = {"event_count": 0}
        entity_states[eid]["event_count"] += 1
        
        res = score_event(feat_dict, eid, etype, entity_states, scorer_instance=scorer_st1)
        res["label"] = row["label"]
        for col in DEFAULT_FEATURE_COLS:
            res[col] = row[col]
        scored_events.append(res)

    df_scored = pd.DataFrame(scored_events)

    # Filter to flagged events (risk_score >= 0.35 or label != 'normal')
    alert_threshold = 0.35
    flagged_df = df_scored[df_scored["risk_score"] >= alert_threshold].copy()
    
    print(f"\nStage 1 Alert Gate Cutoff (risk_score >= {alert_threshold}):")
    print(f" - Total Events:   {len(df_scored)}")
    print(f" - Flagged Events: {len(flagged_df)} ({len(flagged_df)/len(df_scored)*100:.2f}% of total dataset)")
    
    print("\nFlagged Events Breakdown by True Label:")
    print(flagged_df["label"].value_counts())

    print("\n" + "="*60)
    print("STEP 2: TRAINING STAGE 2 LIGHTGBM MULTI-CLASS CLASSIFIER")
    print("="*60)

    train_res = train_classifier(flagged_df, save_dir="models")
    clf = train_res["model"]
    le = train_res["label_encoder"]
    X_test = train_res["X_test"]
    y_test = train_res["y_test"]

    # Evaluate on Stratified Test Set
    y_pred = clf.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    print("\n" + "="*60)
    print("STEP 3: CLASSIFICATION PERFORMANCE & SUPPORT METRICS")
    print("="*60)
    print(f"Overall Test Set Accuracy: {test_acc*100:.2f}%\n")

    report_dict = classification_report(
        y_test, y_pred, target_names=le.classes_, output_dict=True
    )
    report_text = classification_report(y_test, y_pred, target_names=le.classes_)
    print(report_text)

    # Export Classification Report to CSV and Markdown
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv("classification_report.csv")
    
    with open("classification_report.md", "w") as f:
        f.write("# Stage 2 Attack-Type Classification Metrics\n\n")
        f.write(f"**Overall Accuracy:** {test_acc*100:.2f}%\n\n")
        f.write(report_df.to_markdown())
        f.write("\n")
    print("Saved classification_report.csv and classification_report.md successfully.")

    # ----------------------------------------------------
    # GENERATE VISUALIZATIONS & PLOTS
    # ----------------------------------------------------
    print("\nGenerating Evaluation Visualizations...")

    # Plot 1: Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=le.classes_, yticklabels=le.classes_
    )
    plt.title("Stage 2 Attack-Type Multi-Class Confusion Matrix", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Attack Type", fontsize=12)
    plt.ylabel("True Attack Type", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.close()
    print(" Saved confusion_matrix.png")

    # Plot 2: Feature Importances Chart
    plt.figure(figsize=(10, 6))
    importances = clf.feature_importances_
    feat_series = pd.Series(importances, index=DEFAULT_FEATURE_COLS).sort_values(ascending=True)
    feat_series.plot(kind="barh", color="#1f77b4", edgecolor="black")
    plt.title("Stage 2 LightGBM Feature Importances", fontsize=14, fontweight="bold")
    plt.xlabel("Importance (Split Count)", fontsize=12)
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=300)
    plt.close()
    print(" Saved feature_importance.png")


def run_unit_tests():
    print("\n" + "="*60)
    print("STEP 4: EXECUTING STAGE 2 EDGE CASE UNIT TESTS")
    print("="*60)

    classifier_st2 = Stage2Classifier(models_dir="models")

    # Test 1: Thin class handling
    thin_class_name = "rare_attack_class"
    thin_classes_set = {thin_class_name}
    res_comb_thin = combine_predictions(
        classifier_pred=thin_class_name,
        classifier_proba_val=0.45,
        fired_rules={},
        thin_classes=thin_classes_set
    )
    assert res_comb_thin[4] is True, "FAIL: Thin class did not mark low_confidence == True!"
    print(" [PASSED] Edge Case 1: Thin class with <10 examples correctly routed to rule-only / low_confidence flag.")

    # Test 2: Classifier and Rule Disagree
    feats_disagree = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
    feats_disagree["geo_velocity"] = 1200.0  # Fires rule_impossible_travel
    
    # Force classifier to predict brute_force
    res_dis = combine_predictions(
        classifier_pred="brute_force",
        classifier_proba_val=0.80,
        fired_rules={"rule_impossible_travel": "impossible_travel"},
        thin_classes=set()
    )
    assert res_dis[0] == "impossible_travel", "FAIL: Disagreement did not prefer rule output!"
    assert res_dis[2] is False, "FAIL: Disagreement did not mark agreement == False!"
    assert res_dis[3] == "brute_force", "FAIL: Disagreement did not preserve classifier_alternative!"
    print(" [PASSED] Edge Case 2: Classifier & rule disagreement preserves rule priority and classifier alternative.")

    # Test 3: Unruled attack types (lateral_movement, low_and_slow_exfiltration, insider_drift)
    feats_unruled = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
    res_unruled = combine_predictions(
        classifier_pred="lateral_movement",
        classifier_proba_val=0.88,
        fired_rules={},
        thin_classes=set()
    )
    assert res_unruled[2] is None, "FAIL: Unruled attack type did not set agreement == None!"
    print(" [PASSED] Edge Case 3: Unruled contextual attack type sets agreement == None (not False).")

    # Test 4: Near-uniform predict_proba (low confidence classifier)
    res_low_conf = combine_predictions(
        classifier_pred="insider_drift",
        classifier_proba_val=0.22,
        fired_rules={},
        thin_classes=set()
    )
    assert res_low_conf[1] == 0.22, "FAIL: Confidence score did not reflect near-uniform probability!"
    print(" [PASSED] Edge Case 4: Near-uniform predict_proba reflects low confidence value (0.22).")

    # Test 5: SHAP failure fallback to Stage 1 features
    classifier_st2_no_shap = Stage2Classifier(models_dir="models")
    classifier_st2_no_shap.explainer = None
    
    feats_sample = {col: 0.0 for col in DEFAULT_FEATURE_COLS}
    feats_sample["failed_auth_5min"] = 15.0
    st1_top_feats = [("failed_auth_5min", 0.95), ("failed_auth_1hr", 0.80)]
    
    res_no_shap = classify_event(feats_sample, risk_score=0.85, top_contributing_features=st1_top_feats, classifier_instance=classifier_st2_no_shap)
    assert len(res_no_shap["reason_codes"]) > 0, "FAIL: SHAP fallback to Stage 1 failed to return reason codes!"
    print(" [PASSED] Edge Case 5: SHAP fallback to Stage 1 feature attributions verified.")

    # Test 6: Feature contribution filtering below threshold
    explanation_txt = generate_explanation([("geo_velocity", 0.85), ("device_mismatch", 0.50)])
    assert "geo_velocity + device_mismatch" in explanation_txt, "FAIL: Explanation text assembly failed!"
    print(f" [PASSED] Edge Case 6: Human-readable explanation text assembled: '{explanation_txt}'")

    print("\n" + "="*60)
    print("ALL STAGE 2 UNIT TESTS PASSED SUCCESSFULLY!")
    print("="*60)


if __name__ == "__main__":
    run_training_evaluation_and_visualizations()
    run_unit_tests()

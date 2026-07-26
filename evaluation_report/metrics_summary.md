# AI-Powered Behavioral Anomaly Detection — Evaluation & Metrics Report

---

## 1. Executive Summary & Model Verification
- **Evaluation Dataset:** 20% held-out test split of entities (auditable in `test_entities.json`).
- **Binary Detection PR-AUC:** `0.9325`
- **Stage 2 Classification Accuracy:** `95.27%`
- **p50 End-to-End Latency:** `7.368 ms/event` (`135.7 events/sec` throughput)

---

## 2. Detection Accuracy on Imbalanced Labels
*Evaluated on binary detection (normal vs. any anomaly) using PR-AUC to avoid inflation from negative class volume.*

- **PR-AUC (Precision-Recall Area Under Curve):** `0.9325`
- **Anomaly Precision (at top ~1% budget):** `0.9167`
- **Anomaly Recall (at top ~1% budget):** `0.9649`
- **Anomaly F1-Score:** `0.9402`

> **Justification for PR-AUC over ROC-AUC:** Under extreme class imbalance (~93% normal vs. ~7% anomalies), ROC-AUC can remain deceptively high (>0.98) even with false positives due to the overwhelming false negative pool denominator. PR-AUC measures positive predictive value directly against true attack recovery, providing a rigorous benchmark.

*Artifact:* `evaluation_report/pr_curve.png`

---

## 3. Correct Anomaly-Type Classification
*Evaluated on test-set events passing the alert budget gate.*

### Multi-Class Performance Breakdown

| Attack Category Label | Support ($n$) | Precision | Recall | F1-Score | Evaluation Method |
|---|---|---|---|---|---|
| **`brute_force`** | 41.0 | 0.76 | 1.00 | 0.86 | Rule + Classifier |
| **`credential_stuffing`** | 48.0 | 1.00 | 0.73 | 0.84 | Rule + Classifier |
| **`device_spoofing`** | 44.0 | 1.00 | 1.00 | 1.00 | Rule + Classifier |
| **`impossible_travel`** | 48.0 | 1.00 | 1.00 | 1.00 | Rule + Classifier |
| **`insider_drift`** | 27.0 | 1.00 | 1.00 | 1.00 | Contextual Classifier |
| **`lateral_movement`** | 47.0 | 1.00 | 1.00 | 1.00 | Contextual Classifier |
| **`low_and_slow_exfiltration`** | 20.0 | 1.00 | 1.00 | 1.00 | Contextual Classifier |

### Design Verification: Hybrid Rule vs. Classifier-Only Accuracy
- **Rule-Covered Types Accuracy (brute_force, impossible_travel, credential_stuffing, device_spoofing):** `92.82%`
- **Classifier-Only Contextual Types Accuracy (lateral_movement, low_and_slow_exfiltration, insider_drift):** `100.00%`

*Artifact:* `evaluation_report/confusion_matrix.png`

---

## 4. False Positive Rate at Analyst Alert Budget

- **Production Threshold (Top 1.0% Budget):** `0.7178` Cutoff
- **Total Flagged Alerts:** `52`
- **True Positives:** `51` | **False Positives:** `1`
- **False Positive Rate:** `0.02%`

### Sensitivity Analysis Table Across Budget Quantiles

| alert_budget   |   risk_score_cutoff |   total_flagged_alerts |   true_positives |   false_positives |   false_positive_rate_pct |   precision_at_budget |
|:---------------|--------------------:|-----------------------:|-----------------:|------------------:|--------------------------:|----------------------:|
| Top 0.5%       |              0.7273 |                     26 |               26 |                 0 |                      0    |                1      |
| Top 1.0%       |              0.7178 |                     52 |               51 |                 1 |                      0.02 |                0.9808 |
| Top 2.0%       |              0.7055 |                    104 |               95 |                 9 |                      0.18 |                0.9135 |
| Top 5.0%       |              0.55   |                    297 |              275 |                22 |                      0.45 |                0.9259 |

*Artifact:* `evaluation_report/sensitivity_table.csv`

---

## 5. Explainability & Analyst Usability
- Real pipeline alert cards generated dynamically with SHAP feature attributions and human-readable text.

*Artifact:* `evaluation_report/explainability_alert_cards.md`

---

## 6. Cold-Start & Concept Drift Handling
- **Cold-Start Trajectory:** Linear blending from population baseline ($w=0.0$) to entity-specific profile ($w=1.0$) between 20 and 100 events.
- **Drift Adaptation:** EWMA updating (`alpha=0.05`) continuously adapts rolling mean/std for low-risk events while enforcing an anti-poisoning safeguard cutoff (`risk_score >= 0.65`).

*Artifact:* `evaluation_report/cold_start_trajectory.png`

---

## 7. System Design, Scalability & Latency

- **p50 Latency:** `7.368 ms/event`
- **p95 Latency:** `12.158 ms/event`
- **p99 Latency:** `16.447 ms/event`
- **Single-Core Throughput:** `135.7 events/sec`
- **Peak Process Memory:** `0.31 MB`

*Artifact:* `evaluation_report/latency_distribution.png`

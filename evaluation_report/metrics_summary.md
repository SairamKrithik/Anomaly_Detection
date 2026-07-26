# AI-Powered Behavioral Anomaly Detection — Evaluation & Metrics Report

---

## 1. Executive Summary & Model Verification
- **Evaluation Dataset:** 20% held-out test split of entities (auditable in `test_entities.json`).
- **Binary Detection PR-AUC:** `0.7415`
- **Stage 2 Classification Accuracy:** `83.86%`
- **p50 End-to-End Latency:** `23.783 ms/event` (`42.0 events/sec` throughput)

---

## 2. Detection Accuracy on Imbalanced Labels
*Evaluated on binary detection (normal vs. any anomaly) using PR-AUC to avoid inflation from negative class volume.*

- **PR-AUC (Precision-Recall Area Under Curve):** `0.7415`
- **Anomaly Precision (at top ~1% budget):** `0.3125`
- **Anomaly Recall (at top ~1% budget):** `1.0000`
- **Anomaly F1-Score:** `0.4762`

> **Justification for PR-AUC over ROC-AUC:** Under extreme class imbalance (~93% normal vs. ~7% anomalies), ROC-AUC can remain deceptively high (>0.98) even with false positives due to the overwhelming false negative pool denominator. PR-AUC measures positive predictive value directly against true attack recovery, providing a rigorous benchmark.

*Artifact:* `evaluation_report/pr_curve.png`

---

## 3. Correct Anomaly-Type Classification
*Evaluated on test-set events passing the alert budget gate.*

### Multi-Class Performance Breakdown

| Attack Category Label | Support ($n$) | Precision | Recall | F1-Score | Evaluation Method |
|---|---|---|---|---|---|
| **`brute_force`** | 41.0 | 0.66 | 0.56 | 0.61 | Rule + Classifier |
| **`credential_stuffing`** | 48.0 | 0.67 | 0.42 | 0.51 | Rule + Classifier |
| **`device_spoofing`** | 44.0 | 0.65 | 1.00 | 0.79 | Rule + Classifier |
| **`impossible_travel`** | 51.0 | 1.00 | 1.00 | 1.00 | Rule + Classifier |
| **`insider_drift`** | 28.0 | 1.00 | 1.00 | 1.00 | Contextual Classifier |
| **`lateral_movement`** | 53.0 | 1.00 | 1.00 | 1.00 | Contextual Classifier |
| **`low_and_slow_exfiltration`** | 20.0 | 1.00 | 1.00 | 1.00 | Contextual Classifier |

### Design Verification: Hybrid Rule vs. Classifier-Only Accuracy
- **Rule-Covered Types Accuracy (brute_force, impossible_travel, credential_stuffing, device_spoofing):** `75.00%`
- **Classifier-Only Contextual Types Accuracy (lateral_movement, low_and_slow_exfiltration, insider_drift):** `100.00%`

*Artifact:* `evaluation_report/confusion_matrix.png`

---

## 4. False Positive Rate at Analyst Alert Budget

- **Production Threshold (Top 1.0% Budget):** `0.9537` Cutoff
- **Total Flagged Alerts:** `53`
- **True Positives:** `45` | **False Positives:** `8`
- **False Positive Rate:** `0.16%`

### Sensitivity Analysis Table Across Budget Quantiles

| alert_budget   |   risk_score_cutoff |   total_flagged_alerts |   true_positives |   false_positives |   false_positive_rate_pct |   precision_at_budget |
|:---------------|--------------------:|-----------------------:|-----------------:|------------------:|--------------------------:|----------------------:|
| Top 0.5%       |              0.9676 |                     26 |               26 |                 0 |                      0    |                1      |
| Top 1.0%       |              0.9537 |                     53 |               45 |                 8 |                      0.16 |                0.8491 |
| Top 2.0%       |              0.9358 |                    104 |               84 |                20 |                      0.41 |                0.8077 |
| Top 5.0%       |              0.8805 |                    260 |              196 |                64 |                      1.31 |                0.7538 |

*Artifact:* `evaluation_report/sensitivity_table.csv`

---

## 5. Explainability & Analyst Usability
- Real pipeline alert cards generated dynamically with SHAP feature attributions and human-readable text.

*Artifact:* `evaluation_report/explainability_alert_cards.md`

---

## 6. Cold-Start & Concept Drift Handling
- **Cold-Start Trajectory:** Linear blending from population baseline ($w=0.0$) to entity-specific profile ($w=1.0$) between 20 and 100 events.
- **Drift Adaptation:** EWMA updating (`alpha=0.05`) continuously adapts rolling mean/std for low-risk events while enforcing an anti-poisoning safeguard cutoff (`risk_score >= 0.35`).

*Artifact:* `evaluation_report/cold_start_trajectory.png`

---

## 7. System Design, Scalability & Latency

- **p50 Latency:** `23.783 ms/event`
- **p95 Latency:** `33.96 ms/event`
- **p99 Latency:** `54.801 ms/event`
- **Single-Core Throughput:** `42.0 events/sec`
- **Peak Process Memory:** `0.43 MB`

*Artifact:* `evaluation_report/latency_distribution.png`

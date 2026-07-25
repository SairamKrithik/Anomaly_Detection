# End-to-End Edge Case Validation Suite Report

**Total Tests Run:** 15
**Passed:** 15
**Failed:** 0

| test_name                                                                 | status   | detail                                                                                                                                            |
|:--------------------------------------------------------------------------|:---------|:--------------------------------------------------------------------------------------------------------------------------------------------------|
| Extreme Class Imbalance (0.2% anomalies)                                  | PASSED   | Normal score 0.299 vs Anomaly score 1.000 (separation >= 0.30)                                                                                    |
| Cold-Start Entity (0 history to warm transition)                          | PASSED   | Gradual blend weight progression verified: [0.0, 0.25, 0.5, 0.75]                                                                                 |
| Concept Drift (EWMA adaptation & safeguard check)                         | PASSED   | EWMA adapted from 1800s to 2377.4s. Safeguard blocked poisoning.                                                                                  |
| Insider Drift (Contextual pattern ambiguity)                              | PASSED   | Unruled insider_drift correctly returned agreement == None.                                                                                       |
| Device Spoofing (Mismatch detection & rule agreement)                     | PASSED   | device_mismatch == 1.0 triggered rule_device_spoofing with agreement == True.                                                                     |
| Impossible Travel (High velocity vs plausible flight check)               | PASSED   | Triggered at 18000 km/h, correctly non-triggered at 300 km/h.                                                                                     |
| Credential Stuffing (IP-scoped distinct entity aggregation)               | PASSED   | IP-scoped distinct entities reached 25.0 and rule_credential_stuffing fired.                                                                      |
| Low-and-Slow Exfiltration (Long-window feature elevation)                 | PASSED   | Driven by long-window features: [('long_window_resource_count_7d', 0.875), ('long_window_offhours_ratio_14d', 0.44), ('device_mismatch', 0.2141)] |
| New Device Fingerprint Alone (Stays below alert gate cutoff)              | PASSED   | Device mismatch alone risk score: 0.6975 (< 0.75 top 1% threshold gate).                                                                          |
| Alert Budget Enforcement (Top-k threshold gate)                           | PASSED   | Enforced top-5% alert budget: 50 events flagged out of 1,000.                                                                                     |
| Missing/Incomplete Features (Service Account Population Default Fallback) | PASSED   | Missing geo & zero duration safely handled using population defaults.                                                                             |
| SQLite Entity History Persistence across Process Restart                  | PASSED   | Entity history recovered from SQLite; process restart did not reset cold-start status.                                                            |
| Bursty Legitimate Batch Traffic vs. Brute Force Attack                    | PASSED   | Legitimate batch job (0 failures) ignored; failed auth spike correctly triggered brute_force.                                                     |
| Imbalance within Flagged Pool (Thin class route to rule-only fallback)    | PASSED   | Thin class (5 examples) identified and marked for rule-only fallback.                                                                             |
| Offline / Online Feature Parity Integration Test                          | PASSED   | 100% feature vector parity verified across 30 mixed sequence events.                                                                              |

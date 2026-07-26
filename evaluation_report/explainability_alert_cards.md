# Real Pipeline Explainability Sample Alert Cards

### Alert Card: DEVICE SPOOFING
- **Entity ID:** `svc_0022` (service_account)- **Timestamp:** `2026-01-06 23:00:00`- **Resource Accessed:** `auth/login`- **Source IP:** `192.168.1.100` | **Device:** `Standard_OS`- **Risk Score:** `0.5500` | **Confidence:** `1.0000`- **Explanation:** *"Flagged due to device_mismatch + session_duration_zscore + long_window_resource_count_7d (Verified by rule_device_spoofing)"*- **SHAP Reason Codes:** `[('device_mismatch', 1.0), ('session_duration_zscore', 0.4087), ('long_window_resource_count_7d', 0.1821)]`
---
### Alert Card: LATERAL MOVEMENT
- **Entity ID:** `user_0103` (user)- **Timestamp:** `2026-01-18 07:56:00.585413`- **Resource Accessed:** `auth/login`- **Source IP:** `192.168.1.100` | **Device:** `Standard_OS`- **Risk Score:** `0.5693` | **Confidence:** `1.0000`- **Explanation:** *"Flagged due to session_duration_zscore + device_mismatch + resource_novelty"*- **SHAP Reason Codes:** `[('session_duration_zscore', 0.7048), ('device_mismatch', 0.4633), ('resource_novelty', 0.4383)]`
---
### Alert Card: INSIDER DRIFT
- **Entity ID:** `svc_0022` (service_account)- **Timestamp:** `2026-01-22 22:58:55.496189`- **Resource Accessed:** `auth/login`- **Source IP:** `192.168.1.100` | **Device:** `Standard_OS`- **Risk Score:** `0.6601` | **Confidence:** `0.9997`- **Explanation:** *"Flagged due to session_duration_zscore + resource_novelty + long_window_resource_count_7d"*- **SHAP Reason Codes:** `[('session_duration_zscore', 0.8182), ('resource_novelty', 0.2841), ('long_window_resource_count_7d', 0.2639)]`
---
### Alert Card: IMPOSSIBLE TRAVEL
- **Entity ID:** `user_0079` (user)- **Timestamp:** `2026-01-23 11:53:55.182360`- **Resource Accessed:** `auth/login`- **Source IP:** `192.168.1.100` | **Device:** `Standard_OS`- **Risk Score:** `0.7117` | **Confidence:** `1.0000`- **Explanation:** *"Flagged due to distinct_ips_1hr + resource_novelty + geo_velocity (Verified by rule_impossible_travel)"*- **SHAP Reason Codes:** `[('distinct_ips_1hr', 0.5607), ('resource_novelty', 0.5), ('geo_velocity', 0.4972)]`
---

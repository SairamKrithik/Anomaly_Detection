# Real Pipeline Explainability Sample Alert Cards

### Alert Card: INSIDER DRIFT
- **Entity ID:** `svc_0018` (service_account)- **Timestamp:** `2026-01-01 00:56:28.672540`- **Resource Accessed:** `auth/login`- **Source IP:** `192.168.1.100` | **Device:** `Standard_OS`- **Risk Score:** `0.8697` | **Confidence:** `1.0000`- **Explanation:** *"Flagged due to resource_novelty + session_duration_zscore + long_window_resource_count_7d"*- **SHAP Reason Codes:** `[('resource_novelty', 0.5729), ('session_duration_zscore', 0.5296), ('long_window_resource_count_7d', 0.405)]`
---
### Alert Card: LATERAL MOVEMENT
- **Entity ID:** `svc_0001` (service_account)- **Timestamp:** `2026-01-01 01:55:50.397966`- **Resource Accessed:** `auth/login`- **Source IP:** `192.168.1.100` | **Device:** `Standard_OS`- **Risk Score:** `0.6491` | **Confidence:** `0.9999`- **Explanation:** *"Flagged due to session_duration_zscore + device_mismatch + off_hours_flag"*- **SHAP Reason Codes:** `[('session_duration_zscore', 0.8638), ('device_mismatch', 0.5), ('off_hours_flag', 0.4362)]`
---
### Alert Card: DEVICE SPOOFING
- **Entity ID:** `user_0174` (user)- **Timestamp:** `2026-01-01 06:45:18.098651`- **Resource Accessed:** `auth/login`- **Source IP:** `192.168.1.100` | **Device:** `Standard_OS`- **Risk Score:** `0.8352` | **Confidence:** `0.9815`- **Explanation:** *"Flagged due to long_window_resource_count_7d + session_duration_zscore + resource_novelty"*- **SHAP Reason Codes:** `[('long_window_resource_count_7d', 0.9037), ('session_duration_zscore', 0.5122), ('resource_novelty', 0.4906)]`
---
### Alert Card: LOW AND SLOW EXFILTRATION
- **Entity ID:** `device_0033` (edge_device)- **Timestamp:** `2026-01-01 08:58:23.932379`- **Resource Accessed:** `auth/login`- **Source IP:** `192.168.1.100` | **Device:** `Standard_OS`- **Risk Score:** `0.9319` | **Confidence:** `1.0000`- **Explanation:** *"Flagged due to off_hours_flag + resource_novelty + device_mismatch"*- **SHAP Reason Codes:** `[('off_hours_flag', 0.7873), ('resource_novelty', 0.493), ('device_mismatch', 0.4193)]`
---

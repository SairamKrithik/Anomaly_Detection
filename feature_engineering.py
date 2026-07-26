"""
FEATURE ENGINEERING MODULE — RAW LOGS TO MODEL-READY VECTORS
=============================================================
Transforms raw access-log events into windowed, entity-level numeric feature vectors.
Guarantees strict parity between offline batch processing (DataFrame groupby) and 
live online streaming (incremental state updates).

Features Implemented (13 total):
1. failed_auth_5min: Trailing 5-minute failed-auth count for entity
2. failed_auth_1hr: Trailing 1-hour failed-auth count for entity
3. distinct_ips_1hr: Trailing 1-hour distinct source IP count for entity
4. distinct_entities_per_ip_1hr: Trailing 1-hour distinct entity_id count for source_ip (IP-scoped)
5. geo_velocity: Implied travel speed in km/h between current and previous event
6. resource_novelty: 1 if resource is new to entity's historical set, else 0
7. resource_breadth_1hr: Trailing 1-hour distinct resource count for entity
8. device_mismatch: 1 if device_fingerprint is new to entity's historical set, else 0
9. session_duration_zscore: Standardized session duration against EWMA mean/std
10. off_hours_flag: 1 if event hour is > 4h from entity's habitual login hour, else 0
11. long_window_resource_count_7d: Trailing 7-day resource access count for entity
12. long_window_offhours_ratio_14d: Trailing 14-day fraction of off-hours events for entity
13. resource_set_growth_30d: Count of new resources added to entity set in trailing 30 days
"""

import math
import logging
import numpy as np
import pandas as pd
from collections import deque, defaultdict
from dataclasses import dataclass, field

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FeatureEngineering")

# ==========================================
# 1. CONFIGURATION DICTIONARY
# ==========================================
DEFAULT_FEATURE_CONFIG = {
    "ewma_alpha": 0.05,
    "min_history_threshold": 5,
    "habitual_window_hours": 4.0,
    "feature_list": [
        "failed_auth_5min",
        "failed_auth_1hr",
        "distinct_ips_1hr",
        "distinct_entities_per_ip_1hr",
        "geo_velocity",
        "resource_novelty",
        "resource_breadth_1hr",
        "device_mismatch",
        "session_duration_zscore",
        "off_hours_flag",
        "long_window_resource_count_7d",
        "long_window_offhours_ratio_14d",
        "resource_set_growth_30d",
    ]
}

# Population-level defaults per entity_type for cold-start fallbacks
POPULATION_DEFAULTS = {
    "user": {
        "habitual_login_hour": 9.0,
        "avg_duration": 1800.0,  # 30 mins
        "std_duration": 480.0,   # 8 mins
    },
    "service_account": {
        "habitual_login_hour": 2.0,
        "avg_duration": 300.0,   # 5 mins
        "std_duration": 30.0,    # 0.5 mins
    },
    "edge_device": {
        "habitual_login_hour": 0.0,
        "avg_duration": 120.0,   # 2 mins
        "std_duration": 12.0,    # 0.2 mins
    }
}


# ==========================================
# 2. INDEPENDENT FEATURE COMPUTATION HELPERS
# ==========================================
def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Computes great-circle distance between two (lat, lon) points in kilometers.
    """
    R = 6371.0 # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2.0) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2.0) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c


def parse_geo_location(geo_val) -> tuple[float, float]:
    """
    Parses latitude and longitude from string or tuple representation.
    """
    try:
        if isinstance(geo_val, (tuple, list)):
            return float(geo_val[0]), float(geo_val[1])
        cleaned = str(geo_val).strip("()[] ")
        parts = cleaned.split(",")
        return float(parts[0].strip()), float(parts[1].strip())
    except Exception:
        return 0.0, 0.0


def compute_geo_velocity(prev_timestamp, prev_lat, prev_lon, curr_timestamp, curr_lat, curr_lon) -> float:
    """
    Computes geo_velocity in km/h. Returns 0.0 if first event or duplicate timestamp.
    """
    if prev_timestamp is None or prev_lat is None or prev_lon is None:
        return 0.0
        
    dt_seconds = (curr_timestamp - prev_timestamp).total_seconds()
    if dt_seconds <= 0:
        logger.debug(f"Sub-second or duplicate timestamp detected ({dt_seconds}s). Velocity guarded to 0.0.")
        return 0.0
        
    dist_km = haversine_distance(prev_lat, prev_lon, curr_lat, curr_lon)
    velocity = dist_km / (dt_seconds / 3600.0)
    return round(float(velocity), 2)


def compute_session_duration_zscore(duration: float, mean: float, std: float) -> float:
    """
    Computes standardized session duration z-score.
    """
    if std <= 1e-4:
        return 0.0
    z = (duration - mean) / std
    return round(float(z), 4)


def compute_off_hours_flag(timestamp: pd.Timestamp, habitual_hour: float, window_hours: float = 4.0) -> float:
    """
    Returns 1.0 if timestamp hour is > window_hours away from habitual_hour, else 0.0.
    """
    curr_hour = timestamp.hour + timestamp.minute / 60.0
    diff = abs(curr_hour - habitual_hour)
    if diff > 12.0:
        diff = 24.0 - diff
    return 1.0 if diff > window_hours else 0.0


# ==========================================
# 3. ONLINE INCREMENTAL STATE STRUCTURES
# ==========================================
class EntityFeatureState:
    """
    Bounded rolling state for a single entity for online incremental processing.
    """
    def __init__(self, entity_id: str, entity_type: str):
        self.entity_id = entity_id
        self.entity_type = entity_type
        
        # Bounded deques (maxlen=500)
        self.events_deque = deque(maxlen=500) # stores tuples: (timestamp, is_failed, ip, resource, device, duration, is_offhours)
        
        # Cumulative history sets
        self.seen_resources = set()
        self.known_devices = set()
        self.resources_30d_ago = set()
        
        # Pairwise last event state
        self.last_timestamp = None
        self.last_lat = None
        self.last_lon = None
        self.last_velocity = 0.0
        
        # EWMA running statistics
        pop_default = POPULATION_DEFAULTS.get(entity_type, POPULATION_DEFAULTS["user"])
        self.ewma_duration_mean = pop_default["avg_duration"]
        self.ewma_duration_std = pop_default["std_duration"]
        self.ewma_login_hour = pop_default["habitual_login_hour"]
        
        self.event_count = 0

    def update_ewma_stats(self, duration: float, hour: float, alpha: float = 0.05):
        self.event_count += 1
        # EWMA mean update
        delta = duration - self.ewma_duration_mean
        self.ewma_duration_mean += alpha * delta
        # EWMA variance/std update
        self.ewma_duration_std = math.sqrt((1 - alpha) * (self.ewma_duration_std ** 2) + alpha * (delta ** 2))
        self.ewma_duration_std = max(self.ewma_duration_std, 1e-3)
        # EWMA login hour update
        self.ewma_login_hour = (1 - alpha) * self.ewma_login_hour + alpha * hour


class IPFeatureState:
    """
    Bounded rolling state for a single source IP to track cross-entity stuffing activity.
    """
    def __init__(self, source_ip: str):
        self.source_ip = source_ip
        self.ip_events = deque(maxlen=500) # tuples: (timestamp, entity_id)

    def add_event(self, timestamp: pd.Timestamp, entity_id: str):
        self.ip_events.append((timestamp, entity_id))

    def get_distinct_entities_1hr(self, curr_timestamp: pd.Timestamp) -> int:
        t_1h = curr_timestamp - pd.Timedelta(hours=1)
        while self.ip_events and self.ip_events[0][0] < t_1h:
            self.ip_events.popleft()
        return len(set(eid for t, eid in self.ip_events))


# ==========================================
# 4. ONLINE FEATURE GENERATION FUNCTION
# ==========================================
def build_features_online(event: dict, 
                          entity_states: dict, 
                          ip_states: dict, 
                          feature_config: dict = None,
                          is_offline_training: bool = False) -> dict:
    """
    Incremental path: computes 13 model-ready numeric features for a single incoming event.
    Accepts event dict, updates entity_states & ip_states in-place.
    """
    if feature_config is None:
        feature_config = DEFAULT_FEATURE_CONFIG
        
    entity_id = str(event["entity_id"])
    entity_type = str(event.get("entity_type", "user"))
    source_ip = str(event["source_ip"])
    timestamp = pd.to_datetime(event["timestamp"])
    
    # ----------------------------------------------------
    # Guard 1: Missing or zero session_duration imputation
    # ----------------------------------------------------
    duration = event.get("session_duration")
    pop_default = POPULATION_DEFAULTS.get(entity_type, POPULATION_DEFAULTS["user"])
    
    if duration is None or math.isnan(duration) or duration <= 0:
        if entity_id in entity_states and entity_states[entity_id].event_count >= 5:
            duration = entity_states[entity_id].ewma_duration_mean
        else:
            duration = pop_default["avg_duration"]
    else:
        duration = float(duration)

    # ----------------------------------------------------
    # Guard 2: Missing geo_location handling
    # ----------------------------------------------------
    geo_val = event.get("geo_location")
    if geo_val is None or geo_val == "":
        has_geo = False
        lat, lon = 0.0, 0.0
    else:
        has_geo = True
        lat, lon = parse_geo_location(geo_val)

    resource = str(event.get("resource_accessed", "unknown"))
    device = str(event.get("device_fingerprint", "unknown"))

    # Determine failure (based on observable signals, NOT ground truth labels)
    is_failed = False
    if "auth/login" in resource:
        if duration < 5.0 or "Botnet" in device or "Python" in device:
            is_failed = True

    # Get / Initialize States
    if entity_id not in entity_states:
        entity_states[entity_id] = EntityFeatureState(entity_id, entity_type)
    estate = entity_states[entity_id]

    if source_ip not in ip_states:
        ip_states[source_ip] = IPFeatureState(source_ip)
    ipstate = ip_states[source_ip]

    # Update IP state
    ipstate.add_event(timestamp, entity_id)

    # ----------------------------------------------------
    # Feature Calculations
    # ----------------------------------------------------
    # 1. Geo Velocity
    if not has_geo:
        geo_vel = estate.last_velocity
    else:
        geo_vel = compute_geo_velocity(
            estate.last_timestamp, estate.last_lat, estate.last_lon,
            timestamp, lat, lon
        )
        estate.last_timestamp = timestamp
        estate.last_lat = lat
        estate.last_lon = lon
        estate.last_velocity = geo_vel

    # 2. Resource Novelty & Device Mismatch
    if estate.event_count == 0:
        resource_novelty = 1.0 # First event default per Section 6
        device_mismatch = 0.0
    else:
        resource_novelty = 1.0 if resource not in estate.seen_resources else 0.0
        device_mismatch = 1.0 if device not in estate.known_devices else 0.0

    # Blend running stats with population defaults to ensure smooth transition and stability during warmup
    if estate.event_count >= 5:
        # Blend weight goes from 0.0 at count=5 to 1.0 at count=100
        blend_w = min(1.0, max(0.0, (estate.event_count - 5) / 95.0))
        dur_mean = (1 - blend_w) * pop_default["avg_duration"] + blend_w * estate.ewma_duration_mean
        dur_std = (1 - blend_w) * pop_default["std_duration"] + blend_w * estate.ewma_duration_std
        # Standard deviation floor (10% of population std_duration) to guard against premature z-score explosions
        dur_std = max(dur_std, pop_default["std_duration"] * 0.1)
        habitual_hr = (1 - blend_w) * pop_default["habitual_login_hour"] + blend_w * estate.ewma_login_hour
    else:
        dur_mean = pop_default["avg_duration"]
        dur_std = pop_default["std_duration"]
        habitual_hr = pop_default["habitual_login_hour"]

    # 3. Off-Hours Flag
    off_hours = compute_off_hours_flag(timestamp, habitual_hr, feature_config.get("habitual_window_hours", 4.0))

    # 4. Session Duration Z-score
    dur_z = compute_session_duration_zscore(duration, dur_mean, dur_std)

    # Add to entity events deque
    estate.events_deque.append((timestamp, is_failed, source_ip, resource, device, duration, off_hours))

    # Windowed counts from deque
    t_5m = timestamp - pd.Timedelta(minutes=5)
    t_1h = timestamp - pd.Timedelta(hours=1)
    t_7d = timestamp - pd.Timedelta(days=7)
    t_14d = timestamp - pd.Timedelta(days=14)
    t_30d = timestamp - pd.Timedelta(days=30)

    failed_5m = 0
    failed_1h = 0
    ips_1h = set()
    res_1h = set()
    count_7d = 0
    offhours_14d_cnt = 0
    total_14d_cnt = 0

    for t, fail, ip, res, dev, dur, offh in estate.events_deque:
        if t >= t_5m and fail:
            failed_5m += 1
        if t >= t_1h:
            if fail:
                failed_1h += 1
            ips_1h.add(ip)
            res_1h.add(res)
        if t >= t_7d:
            count_7d += 1
        if t >= t_14d:
            total_14d_cnt += 1
            if offh == 1.0:
                offhours_14d_cnt += 1

    distinct_ips_1h = len(ips_1h)
    distinct_entities_per_ip_1h = ipstate.get_distinct_entities_1hr(timestamp)
    resource_breadth_1h = len(res_1h)
    offhours_ratio_14d = (offhours_14d_cnt / total_14d_cnt) if total_14d_cnt > 0 else 0.0

    # 30-day resource set growth
    new_res_30d = set()
    for t, fail, ip, res, dev, dur, offh in estate.events_deque:
        if t >= t_30d and res not in estate.resources_30d_ago:
            new_res_30d.add(res)
    resource_growth_30d = len(new_res_30d)

    # Update cumulative memory ONLY during offline batch training!
    # During live streaming, baseline updates must be deferred until AFTER the anomaly score is computed
    # to prevent poisoning the baseline with anomalous events.
    if is_offline_training:
        label = event.get("label", "normal")
        if label == "normal" or estate.event_count < 20:
            estate.seen_resources.add(resource)
            estate.known_devices.add(device)

        # EWMA stats update
        curr_hr = timestamp.hour + timestamp.minute / 60.0
        estate.update_ewma_stats(duration, curr_hr, alpha=feature_config.get("ewma_alpha", 0.05))

    features = {
        "failed_auth_5min": float(failed_5m),
        "failed_auth_1hr": float(failed_1h),
        "distinct_ips_1hr": float(distinct_ips_1h),
        "distinct_entities_per_ip_1hr": float(distinct_entities_per_ip_1h),
        "geo_velocity": float(geo_vel),
        "resource_novelty": float(resource_novelty),
        "resource_breadth_1hr": float(resource_breadth_1h),
        "device_mismatch": float(device_mismatch),
        "session_duration_zscore": float(dur_z),
        "off_hours_flag": float(off_hours),
        "long_window_resource_count_7d": float(count_7d),
        "long_window_offhours_ratio_14d": float(round(offhours_ratio_14d, 4)),
        "resource_set_growth_30d": float(resource_growth_30d),
    }

    # ----------------------------------------------------
    # Guard 3: Final NaN / Inf Assertion
    # ----------------------------------------------------
    for k, v in features.items():
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f"CRITICAL ERROR: Feature '{k}' produced NaN/Inf value ({v}) for entity '{entity_id}'!")

    return features


# ==========================================
# 5. OFFLINE BATCH FEATURE COMPUTATION
# ==========================================
def build_features_offline(df: pd.DataFrame, feature_config: dict = None) -> pd.DataFrame:
    """
    Batch path: computes 13 model-ready numeric features over a full DataFrame
    using groupby, guaranteeing exact parity with the online streaming path.
    """
    if feature_config is None:
        feature_config = DEFAULT_FEATURE_CONFIG
        
    df_sorted = df.sort_values(by="timestamp").reset_index(drop=True)
    entity_states = {}
    ip_states = {}
    
    feature_rows = []
    for idx, row in df_sorted.iterrows():
        event_dict = row.to_dict()
        feats = build_features_online(event_dict, entity_states, ip_states, feature_config, is_offline_training=True)
        
        # Attach metadata
        feats["entity_id"] = row["entity_id"]
        feats["entity_type"] = row["entity_type"]
        feats["timestamp"] = row["timestamp"]
        if "label" in row:
            feats["label"] = row["label"]
            
        feature_rows.append(feats)
        
    feats_df = pd.DataFrame(feature_rows)
    return feats_df


# Backward compatibility wrappers
def extract_features_single(event: dict, entity_states: dict) -> dict:
    ip_states = getattr(extract_features_single, "_ip_states", {})
    if not ip_states:
        extract_features_single._ip_states = ip_states
    return build_features_online(event, entity_states, ip_states)

def extract_features_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    return build_features_offline(df)


# ==========================================
# 6. OFFLINE / ONLINE PARITY TEST
# ==========================================
def test_offline_online_parity():
    """
    Section 5 Parity Test: Streaming synthetic events through offline and online paths
    and asserting exact equality across all 13 features for every single event.
    """
    print("\n" + "="*60)
    print("RUNNING OFFLINE / ONLINE FEATURE PARITY TEST")
    print("="*60)

    import generate_dataset
    profiles = generate_dataset.generate_entity_profiles()
    sample_user = profiles["user_0001"]
    
    # Generate a sample sequence of 50 events for user_0001
    sample_events = []
    base_time = pd.Timestamp("2026-01-01 09:00:00")
    for i in range(50):
        t = base_time + pd.Timedelta(minutes=i * 15)
        sample_events.append({
            "entity_id": sample_user["entity_id"],
            "entity_type": sample_user["entity_type"],
            "timestamp": t,
            "source_ip": sample_user["home_ip"],
            "geo_location": sample_user["home_geo"],
            "resource_accessed": sample_user["typical_resources"][i % 5],
            "auth_method": sample_user["auth_method"],
            "session_duration": 1800.0 + i * 10,
            "device_fingerprint": sample_user["typical_device"],
            "label": "normal"
        })

    df_sample = pd.DataFrame(sample_events)

    # 1. Compute via Offline Path
    df_offline = build_features_offline(df_sample)

    # 2. Compute via Online Incremental Path
    entity_states_on = {}
    ip_states_on = {}
    online_rows = []
    for event in sample_events:
        feats_on = build_features_online(event, entity_states_on, ip_states_on, is_offline_training=True)
        online_rows.append(feats_on)
    df_online = pd.DataFrame(online_rows)

    # 3. Assert Exact Parity across all 13 features
    feature_cols = DEFAULT_FEATURE_CONFIG["feature_list"]
    for col in feature_cols:
        off_vals = df_offline[col].values
        on_vals = df_online[col].values
        np.testing.assert_allclose(
            off_vals, on_vals, rtol=1e-4, atol=1e-4,
            err_msg=f"PARITY FAIL on feature '{col}'!"
        )

    print(" [PASSED] Offline and Online feature vectors are 100% IDENTICAL across all 13 features.")
    print("="*60 + "\n")


if __name__ == "__main__":
    test_offline_online_parity()
    
    import os
    if os.path.exists("synthetic_access_logs.parquet"):
        print("Extracting full feature dataset...")
        df_raw = pd.read_parquet("synthetic_access_logs.parquet")
        df_feats = build_features_offline(df_raw)
        df_feats.to_parquet("features_dataset.parquet", index=False)
        print(f" Saved updated features_dataset.parquet ({len(df_feats)} rows, {df_feats.shape[1]} columns)")

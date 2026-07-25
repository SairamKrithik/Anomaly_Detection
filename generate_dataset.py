"""
SYNTHETIC ACCESS-LOG DATASET GENERATOR
======================================
Behavioral Anomaly Detection for Cybersecurity - Synthetic Dataset Generator

Behavioral Assumptions:
-----------------------
1. User Entities (200):
   - Habitual daily activity centered around a Gaussian distribution ~ N(9:00 AM, 1.5 hours).
   - Each user maintains a static home IPv4 address and geo-location coordinates.
   - Operates primarily on 5 typical resources selected from a shared pool of 50 resources.
   - Session duration follows a normal distribution ~ N(30 min, 8 min) in seconds.
   - ~10% of user sessions involve privileged commands.
   - ~5% of days represent absences or weekend skips.

2. Service Account Entities (30):
   - Scheduled/batch behavior with fixed off-peak hours (e.g. 01:00, 02:00, 04:00 AM) and low variance.
   - Shorter, highly predictable session durations ~ N(5 min, 0.5 min).
   - Authenticates via token or certificate.
   - Accesses API endpoints and backup resources.

3. Edge Device Entities (50):
   - Fixed hardware/firmware/MAC/protocol device fingerprints.
   - Access narrow telemetry/port resources (e.g., port_8080, telemetry_ingest).
   - Operates on strict, zero-variance periodic connection schedules.

4. Injected Attack Taxonomy (Controlled Rates: 0.5% - 3.0% per anomaly type):
   - Brute Force: Rapid failed authentication attempts (15-30 events in 30-90s) from a novel IP.
   - Impossible Travel: Consecutive sessions for an entity within 5-15 mins from geo-coordinates >3000 km apart.
   - Credential Stuffing: Shared short time window attack across 20+ entity IDs originating from 2-4 IPs with >80% failure rate.
   - Lateral Movement: Compromised entity accessing 5-10 resources outside its historical baseline.
   - Device Spoofing: Valid access session using an unauthorized/mismatched device fingerprint.
   - Low & Slow Exfiltration: Off-hours resource accesses spread over 7-14 days with abnormal cumulative volume.
   - Insider Drift: Micro-expansions in resource footprint and session duration over 30-60 days (ambiguous edge case).

Reproducibility:
----------------
- Controlled seed via `np.random.seed(42)` and `Faker.seed(42)`.
"""

import math
import os
import random
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================
RANDOM_SEED = 42

# Population counts
N_USERS = 200
N_SERVICE_ACCOUNTS = 30
N_EDGE_DEVICES = 50

SIMULATION_DAYS = 90
START_DATE = datetime(2026, 1, 1, 0, 0, 0)

# Shared pools
RESOURCE_POOL_SIZE = 50
ALL_RESOURCES = [f"resource_{i:02d}" for i in range(1, RESOURCE_POOL_SIZE + 1)]
SERVICE_RESOURCES = ["api/v1/sync", "db/backup", "auth/verify", "logs/export", "metrics/scrape"]
EDGE_RESOURCES = ["port_8080", "telemetry_ingest", "firmware_check", "mqtt_pub", "sensor_read"]

COMMAND_POOL = [
    "ls -la /var/log",
    "cat /etc/config",
    "sudo su -",
    "systemctl restart app",
    "scp data.tar.gz backup_server:",
    "curl -X POST https://api.internal/v1/sync",
    "docker exec -it web_app bash",
    "python3 run_export.py",
    "bash db_dump.sh",
    "netstat -tulpn"
]

AUTH_METHODS = ["password", "token", "certificate", "biometric"]

# Cities for impossible travel simulation (lat, lon, city_name)
GEOLOCATIONS = [
    (37.7749, -122.4194, "San Francisco, USA"),
    (51.5074, -0.1278, "London, UK"),
    (35.6762, 139.6503, "Tokyo, Japan"),
    (-33.8688, 151.2093, "Sydney, Australia"),
    (48.8566, 2.3522, "Paris, France"),
    (55.7558, 37.6173, "Moscow, Russia"),
    (-23.5505, -46.6333, "Sao Paulo, Brazil"),
]

# Target injection rates (as fraction of total expected normal sessions)
# Target per anomaly: ~1.0% to 2.0% (well within 0.5% - 3.0%)
TARGET_ANOMALY_RATES = {
    "brute_force": 0.012,
    "impossible_travel": 0.010,
    "credential_stuffing": 0.015,
    "lateral_movement": 0.012,
    "device_spoofing": 0.010,
    "low_and_slow_exfiltration": 0.010,
    "insider_drift": 0.012,
}


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    Faker.seed(seed)


# ==========================================
# STEP 1 — ENTITY PROFILE GENERATION
# ==========================================
def generate_entity_profiles():
    fake = Faker()
    set_seed(RANDOM_SEED)

    profiles = {}

    # 1. Generate 200 Users
    for i in range(1, N_USERS + 1):
        entity_id = f"user_{i:04d}"
        home_city = random.choice(GEOLOCATIONS)
        profiles[entity_id] = {
            "entity_id": entity_id,
            "entity_type": "user",
            "home_ip": fake.ipv4(),
            "home_geo": f"({home_city[0]:.4f}, {home_city[1]:.4f})",
            "home_lat": home_city[0],
            "home_lon": home_city[1],
            "habitual_login_hour": float(np.clip(np.random.normal(9.0, 1.5), 6.0, 18.0)),
            "avg_session_duration": float(np.clip(np.random.normal(30.0, 8.0), 5.0, 120.0) * 60.0), # seconds
            "typical_resources": random.sample(ALL_RESOURCES, 5),
            "typical_device": f"Win11_x64_MAC:{fake.mac_address()}_TLSv1.3",
            "auth_method": random.choice(["password", "token", "biometric"]),
        }

    # 2. Generate 30 Service Accounts
    for i in range(1, N_SERVICE_ACCOUNTS + 1):
        entity_id = f"svc_{i:04d}"
        home_city = GEOLOCATIONS[0] # Datacenter SF
        batch_hour = random.choice([1.0, 2.0, 3.0, 4.0, 23.0])
        profiles[entity_id] = {
            "entity_id": entity_id,
            "entity_type": "service_account",
            "home_ip": fake.ipv4(),
            "home_geo": f"({home_city[0]:.4f}, {home_city[1]:.4f})",
            "home_lat": home_city[0],
            "home_lon": home_city[1],
            "habitual_login_hour": float(batch_hour),
            "avg_session_duration": float(np.clip(np.random.normal(5.0, 0.5), 1.0, 15.0) * 60.0), # seconds
            "typical_resources": random.sample(SERVICE_RESOURCES, 3) + random.sample(ALL_RESOURCES, 2),
            "typical_device": f"Linux_x86_64_ServiceBot_v2.4_MAC:{fake.mac_address()}_HTTP2",
            "auth_method": random.choice(["token", "certificate"]),
        }

    # 3. Generate 50 Edge Devices
    for i in range(1, N_EDGE_DEVICES + 1):
        entity_id = f"device_{i:04d}"
        home_city = random.choice(GEOLOCATIONS)
        profiles[entity_id] = {
            "entity_id": entity_id,
            "entity_type": "edge_device",
            "home_ip": fake.ipv4(),
            "home_geo": f"({home_city[0]:.4f}, {home_city[1]:.4f})",
            "home_lat": home_city[0],
            "home_lon": home_city[1],
            "habitual_login_hour": float(i % 24), # staggered hourly connections
            "avg_session_duration": float(np.clip(np.random.normal(2.0, 0.2), 0.5, 5.0) * 60.0), # seconds
            "typical_resources": random.sample(EDGE_RESOURCES, 3),
            "typical_device": f"FreeRTOS_v10.3_MAC:{fake.mac_address()}_MQTT",
            "auth_method": random.choice(["certificate", "token"]),
        }

    return profiles


# ==========================================
# STEP 2 — NORMAL EVENT GENERATION
# ==========================================
def generate_normal_events(profiles):
    events = []
    
    for entity_id, profile in profiles.items():
        entity_type = profile["entity_type"]
        
        for day in range(SIMULATION_DAYS):
            # User day skips (~5% weekend/absence simulation)
            if entity_type == "user" and random.random() < 0.05:
                continue

            # Calculate timestamp
            base_date = START_DATE + timedelta(days=day)
            login_hour = profile["habitual_login_hour"]
            
            # Gaussian jitter: ~N(0, 20 minutes)
            jitter_minutes = np.random.normal(0.0, 20.0)
            if entity_type == "edge_device":
                jitter_minutes = np.random.normal(0.0, 1.0) # Edge devices have near-zero jitter
            elif entity_type == "service_account":
                jitter_minutes = np.random.normal(0.0, 3.0)

            event_time = base_date + timedelta(hours=login_hour, minutes=jitter_minutes)

            # Session duration jitter
            duration = max(1.0, np.random.normal(profile["avg_session_duration"], profile["avg_session_duration"] * 0.15))

            # Command sequence for privileged sessions (~10% of user/svc sessions)
            cmd_seq = None
            if entity_type in ["user", "service_account"] and random.random() < 0.10:
                cmd_seq = random.sample(COMMAND_POOL, k=random.randint(2, 4))

            events.append({
                "entity_id": entity_id,
                "entity_type": entity_type,
                "timestamp": event_time,
                "source_ip": profile["home_ip"],
                "geo_location": profile["home_geo"],
                "resource_accessed": random.choice(profile["typical_resources"]),
                "auth_method": profile["auth_method"],
                "session_duration": round(float(duration), 2),
                "command_sequence": cmd_seq,
                "device_fingerprint": profile["typical_device"],
                "label": "normal"
            })

    return events


# ==========================================
# STEP 3 — ANOMALY INJECTION LOGIC
# ==========================================
def inject_anomalies(normal_events, profiles):
    fake = Faker()
    n_normal = len(normal_events)
    injected_events = []
    injection_log = []

    print(f"Base normal sessions: {n_normal}")

    # Helper: pick random target entities
    user_entities = [eid for eid, p in profiles.items() if p["entity_type"] == "user"]
    svc_entities = [eid for eid, p in profiles.items() if p["entity_type"] == "service_account"]
    all_entities = list(profiles.keys())

    # ----------------------------------------------------
    # 1. Brute Force
    # Target count ~ 1.2% of n_normal (~280 events)
    # ----------------------------------------------------
    target_bf_events = int(n_normal * TARGET_ANOMALY_RATES["brute_force"])
    bf_episodes = max(1, target_bf_events // 20)
    for _ in range(bf_episodes):
        entity_id = random.choice(user_entities + svc_entities)
        profile = profiles[entity_id]
        attacker_ip = fake.ipv4()
        
        # Pick random timestamp during simulation
        rand_day = random.randint(10, 80)
        base_time = START_DATE + timedelta(days=rand_day, hours=random.uniform(1, 23))
        
        n_attempts = random.randint(18, 25)
        for attempt in range(n_attempts):
            t = base_time + timedelta(seconds=attempt * random.uniform(2, 4))
            injected_events.append({
                "entity_id": entity_id,
                "entity_type": profile["entity_type"],
                "timestamp": t,
                "source_ip": attacker_ip,
                "geo_location": profile["home_geo"],
                "resource_accessed": "auth/login",
                "auth_method": "password" if profile["entity_type"] == "user" else "token",
                "session_duration": round(random.uniform(0.5, 2.0), 2),
                "command_sequence": None,
                "device_fingerprint": f"Python_Requests_v2.28_MAC:{fake.mac_address()}",
                "label": "brute_force"
            })

        injection_log.append({
            "anomaly_type": "brute_force",
            "entity_id": entity_id,
            "time_window": str(base_time),
            "violated_field": f"source_ip ({attacker_ip}) & auth failure frequency (18-25 attempts in <90s)"
        })

    # ----------------------------------------------------
    # 2. Impossible Travel
    # Target count ~ 1.0% of n_normal (~240 events)
    # ----------------------------------------------------
    target_it_events = int(n_normal * TARGET_ANOMALY_RATES["impossible_travel"])
    it_count = target_it_events
    for _ in range(it_count):
        entity_id = random.choice(user_entities)
        profile = profiles[entity_id]
        
        # Pick a foreign city geographically far from home
        foreign_city = random.choice([g for g in GEOLOCATIONS if g[2] != "San Francisco, USA"])
        foreign_geo = f"({foreign_city[0]:.4f}, {foreign_city[1]:.4f})"
        foreign_ip = fake.ipv4()
        
        rand_day = random.randint(5, 85)
        base_time = START_DATE + timedelta(days=rand_day, hours=profile["habitual_login_hour"])
        
        # Session 1 (Home)
        injected_events.append({
            "entity_id": entity_id,
            "entity_type": profile["entity_type"],
            "timestamp": base_time,
            "source_ip": profile["home_ip"],
            "geo_location": profile["home_geo"],
            "resource_accessed": random.choice(profile["typical_resources"]),
            "auth_method": profile["auth_method"],
            "session_duration": 1800.0,
            "command_sequence": None,
            "device_fingerprint": profile["typical_device"],
            "label": "normal"
        })
        
        # Session 2 (Impossible Travel location 10 mins later)
        impossible_time = base_time + timedelta(minutes=random.randint(5, 12))
        injected_events.append({
            "entity_id": entity_id,
            "entity_type": profile["entity_type"],
            "timestamp": impossible_time,
            "source_ip": foreign_ip,
            "geo_location": foreign_geo,
            "resource_accessed": random.choice(profile["typical_resources"]),
            "auth_method": profile["auth_method"],
            "session_duration": 1200.0,
            "command_sequence": None,
            "device_fingerprint": profile["typical_device"],
            "label": "impossible_travel"
        })

        injection_log.append({
            "anomaly_type": "impossible_travel",
            "entity_id": entity_id,
            "time_window": str(impossible_time),
            "violated_field": f"geo_location ({foreign_geo} within 10 min of home geo {profile['home_geo']})"
        })

    # ----------------------------------------------------
    # 3. Credential Stuffing
    # Target count ~ 1.5% of n_normal (~360 events)
    # ----------------------------------------------------
    target_cs_events = int(n_normal * TARGET_ANOMALY_RATES["credential_stuffing"])
    cs_attacker_ips = [fake.ipv4() for _ in range(3)]
    
    # Generate batch of failed logins across 25 target entities
    targets_cs = random.sample(all_entities, k=min(30, len(all_entities)))
    events_per_target = max(1, target_cs_events // len(targets_cs))
    
    cs_base_time = START_DATE + timedelta(days=45, hours=3, minutes=15)
    for idx, target_id in enumerate(targets_cs):
        profile = profiles[target_id]
        for e in range(events_per_target):
            t = cs_base_time + timedelta(seconds=idx * 10 + e * 2)
            injected_events.append({
                "entity_id": target_id,
                "entity_type": profile["entity_type"],
                "timestamp": t,
                "source_ip": random.choice(cs_attacker_ips),
                "geo_location": profile["home_geo"],
                "resource_accessed": "auth/login",
                "auth_method": "password",
                "session_duration": 1.0,
                "command_sequence": None,
                "device_fingerprint": f"Botnet_Client_v1.0_MAC:{fake.mac_address()}",
                "label": "credential_stuffing"
            })
            
    injection_log.append({
        "anomaly_type": "credential_stuffing",
        "entity_id": f"Multiple ({len(targets_cs)} entities)",
        "time_window": str(cs_base_time),
        "violated_field": f"high-frequency auth failures across entities from shared IP pool ({cs_attacker_ips})"
    })

    # ----------------------------------------------------
    # 4. Lateral Movement
    # Target count ~ 1.2% of n_normal (~280 events)
    # ----------------------------------------------------
    target_lm_events = int(n_normal * TARGET_ANOMALY_RATES["lateral_movement"])
    lm_episodes = max(1, target_lm_events // 7)
    
    for _ in range(lm_episodes):
        entity_id = random.choice(user_entities + svc_entities)
        profile = profiles[entity_id]
        
        # Pick 5-8 resources OUTSIDE entity's typical resources
        foreign_resources = [r for r in ALL_RESOURCES if r not in profile["typical_resources"]]
        accessed_res = random.sample(foreign_resources, k=random.randint(5, 7))
        
        rand_day = random.randint(15, 75)
        lm_time = START_DATE + timedelta(days=rand_day, hours=profile["habitual_login_hour"] + 1)
        
        for idx, res in enumerate(accessed_res):
            t = lm_time + timedelta(minutes=idx * 3)
            injected_events.append({
                "entity_id": entity_id,
                "entity_type": profile["entity_type"],
                "timestamp": t,
                "source_ip": profile["home_ip"],
                "geo_location": profile["home_geo"],
                "resource_accessed": res,
                "auth_method": profile["auth_method"],
                "session_duration": round(random.uniform(15.0, 60.0), 2),
                "command_sequence": ["cat /etc/passwd", "netstat -tulpn", "scp data.tar.gz backup:"],
                "device_fingerprint": profile["typical_device"],
                "label": "lateral_movement"
            })

        injection_log.append({
            "anomaly_type": "lateral_movement",
            "entity_id": entity_id,
            "time_window": str(lm_time),
            "violated_field": f"resource_accessed (accessed novel untypical set: {accessed_res})"
        })

    # ----------------------------------------------------
    # 5. Device Spoofing
    # Target count ~ 1.0% of n_normal (~240 events)
    # ----------------------------------------------------
    target_ds_events = int(n_normal * TARGET_ANOMALY_RATES["device_spoofing"])
    for _ in range(target_ds_events):
        entity_id = random.choice(all_entities)
        profile = profiles[entity_id]
        
        rand_day = random.randint(5, 85)
        ds_time = START_DATE + timedelta(days=rand_day, hours=profile["habitual_login_hour"])
        spoofed_device = f"Unknown_Device_Linux_MAC:{fake.mac_address()}_Unverified"
        
        injected_events.append({
            "entity_id": entity_id,
            "entity_type": profile["entity_type"],
            "timestamp": ds_time,
            "source_ip": profile["home_ip"],
            "geo_location": profile["home_geo"],
            "resource_accessed": random.choice(profile["typical_resources"]),
            "auth_method": profile["auth_method"],
            "session_duration": round(profile["avg_session_duration"], 2),
            "command_sequence": None,
            "device_fingerprint": spoofed_device,
            "label": "device_spoofing"
        })

        injection_log.append({
            "anomaly_type": "device_spoofing",
            "entity_id": entity_id,
            "time_window": str(ds_time),
            "violated_field": f"device_fingerprint (mismatched fingerprint: {spoofed_device})"
        })

    # ----------------------------------------------------
    # 6. Low & Slow Exfiltration
    # Target count ~ 1.0% of n_normal (~240 events)
    # ----------------------------------------------------
    target_ls_events = int(n_normal * TARGET_ANOMALY_RATES["low_and_slow_exfiltration"])
    ls_episodes = max(1, target_ls_events // 10)
    
    for _ in range(ls_episodes):
        entity_id = random.choice(user_entities)
        profile = profiles[entity_id]
        
        start_day = random.randint(10, 70)
        sensitive_res = "db/backup_dump.tar.gz"
        
        # 10 days of off-hours small exfiltration accesses
        for d in range(10):
            exfil_day = start_day + d
            # Off-hours: 12 hours away from habitual login hour
            off_hour = (profile["habitual_login_hour"] + 12) % 24
            exfil_time = START_DATE + timedelta(days=exfil_day, hours=off_hour, minutes=random.randint(0, 30))
            
            injected_events.append({
                "entity_id": entity_id,
                "entity_type": profile["entity_type"],
                "timestamp": exfil_time,
                "source_ip": profile["home_ip"],
                "geo_location": profile["home_geo"],
                "resource_accessed": sensitive_res,
                "auth_method": profile["auth_method"],
                "session_duration": round(random.uniform(180.0, 450.0), 2), # longer exfil duration
                "command_sequence": ["bash db_dump.sh", "scp data.tar.gz backup_server:"],
                "device_fingerprint": profile["typical_device"],
                "label": "low_and_slow_exfiltration"
            })

        injection_log.append({
            "anomaly_type": "low_and_slow_exfiltration",
            "entity_id": entity_id,
            "time_window": f"Day {start_day} to Day {start_day+10}",
            "violated_field": f"timestamp off-hours ({off_hour}:00) & sensitive resource ({sensitive_res})"
        })

    # ----------------------------------------------------
    # 7. Insider Drift
    # Target count ~ 1.2% of n_normal (~280 events)
    # ----------------------------------------------------
    target_id_events = int(n_normal * TARGET_ANOMALY_RATES["insider_drift"])
    id_episodes = max(1, target_id_events // 14)
    
    for _ in range(id_episodes):
        entity_id = random.choice(user_entities)
        profile = profiles[entity_id]
        
        # Over 45 days, gradually expand resource set and increase duration
        drift_resources = random.sample(ALL_RESOURCES, k=5)
        for step in range(14):
            day = 30 + step * 3
            drift_time = START_DATE + timedelta(days=day, hours=profile["habitual_login_hour"] + random.uniform(-1, 1))
            
            # Gradually increasing duration
            drift_duration = profile["avg_session_duration"] * (1.0 + step * 0.15)
            drift_res = drift_resources[step % len(drift_resources)]
            
            injected_events.append({
                "entity_id": entity_id,
                "entity_type": profile["entity_type"],
                "timestamp": drift_time,
                "source_ip": profile["home_ip"],
                "geo_location": profile["home_geo"],
                "resource_accessed": drift_res,
                "auth_method": profile["auth_method"],
                "session_duration": round(float(drift_duration), 2),
                "command_sequence": None,
                "device_fingerprint": profile["typical_device"],
                "label": "insider_drift"
            })

        injection_log.append({
            "anomaly_type": "insider_drift",
            "entity_id": entity_id,
            "time_window": "Day 30 to Day 72",
            "violated_field": "gradual resource footprint creep & cumulative session duration expansion"
        })

    return injected_events, injection_log


# ==========================================
# STEP 4 — ASSEMBLE, VALIDATE, AND EXPORT
# ==========================================
def assemble_validate_export(normal_events, injected_events, profiles):
    all_events = normal_events + injected_events
    df = pd.DataFrame(all_events)

    # 1. Sort chronologically by timestamp
    df = df.sort_values(by="timestamp").reset_index(drop=True)

    # 2. Handle microsecond collisions on (entity_id, timestamp)
    dup_mask = df.duplicated(subset=["entity_id", "timestamp"], keep=False)
    if dup_mask.any():
        print(f"Resolving {dup_mask.sum()} timestamp collisions with microsecond offsets...")
        # Add slight random microsecond adjustments to timestamp to guarantee uniqueness
        df.loc[dup_mask, "timestamp"] += pd.to_timedelta(np.random.randint(1, 999999, size=dup_mask.sum()), unit="us")
        df = df.sort_values(by="timestamp").reset_index(drop=True)

    # 3. Validation checks before export
    print("\n" + "="*50)
    print("RUNNING VALIDATION CHECKS BEFORE EXPORT")
    print("="*50)

    # Check 1: No duplicate (entity_id, timestamp) pairs
    assert not df.duplicated(subset=["entity_id", "timestamp"]).any(), "FAIL: Duplicate (entity_id, timestamp) pairs found!"
    print(" [PASSED] Unique (entity_id, timestamp) constraint holds.")

    # Check 2: Every entity_id exists in profiles
    missing_entities = set(df["entity_id"]) - set(profiles.keys())
    assert len(missing_entities) == 0, f"FAIL: Unknown entity_ids in dataset: {missing_entities}"
    print(" [PASSED] All event entity_ids exist in authored entity profiles.")

    # Check 3: Label column has no nulls
    assert df["label"].isnull().sum() == 0, "FAIL: Null values found in label column!"
    print(" [PASSED] Zero nulls found in label column.")

    # Check 4: Injection rates fall within target 0.5% - 3.0% band
    n_normal_base = len(normal_events)
    label_counts = df["label"].value_counts()
    print("\nDataset Composition Summary:")
    print(f"Total Rows: {len(df)}")
    print(f"Normal Events: {label_counts.get('normal', 0)}")
    print(f"Total Anomaly Events: {len(df) - label_counts.get('normal', 0)}")
    
    print("\nAchieved Injection Rates (relative to base normal sessions):")
    all_passed = True
    for anomaly_type in TARGET_ANOMALY_RATES.keys():
        cnt = label_counts.get(anomaly_type, 0)
        achieved_rate = (cnt / n_normal_base) * 100.0
        status = "OK" if 0.5 <= achieved_rate <= 3.0 else "WARN"
        if not (0.5 <= achieved_rate <= 3.0):
            all_passed = False
        print(f" - {anomaly_type:30s}: {cnt:5d} events ({achieved_rate:5.2f}%) [{status}]")

    assert all_passed, "FAIL: One or more anomaly injection rates fall outside the 0.5% - 3.0% target band!"
    print(" [PASSED] All anomaly injection rates are within the target 0.5% - 3.0% band.")

    # 4. Prepare Exports
    output_dir = "."
    
    # Serialized version for Parquet/CSV compatibility
    # Ensure command_sequence is stored cleanly
    df_export = df.copy()
    
    # Standard Parquet Export
    df_export.to_parquet(os.path.join(output_dir, "synthetic_access_logs.parquet"), index=False)
    
    # CSV Export (convert command_sequence list to json string for CSV)
    df_csv = df_export.copy()
    df_csv["command_sequence"] = df_csv["command_sequence"].apply(lambda x: json.dumps(x) if x is not None else "")
    df_csv.to_csv(os.path.join(output_dir, "synthetic_access_logs.csv"), index=False)

    # Hidden Labels Export (for inference/testing pipeline)
    df_hidden = df_export.drop(columns=["label"])
    df_hidden.to_parquet(os.path.join(output_dir, "labels_hidden.parquet"), index=False)

    # Ground Truth Export (for evaluation joins)
    df_gt = df_export[["entity_id", "timestamp", "label"]]
    df_gt.to_parquet(os.path.join(output_dir, "ground_truth.parquet"), index=False)

    print("\n" + "="*50)
    print("DATASET EXPORT COMPLETE")
    print("="*50)
    print("Generated files:")
    print(" 1. synthetic_access_logs.parquet (Full labeled dataset)")
    print(" 2. synthetic_access_logs.csv     (Full labeled dataset in CSV format)")
    print(" 3. labels_hidden.parquet         (Features only, label column stripped)")
    print(" 4. ground_truth.parquet          (Evaluation key: entity_id, timestamp, label)")
    print("="*50)

    return df


def main():
    print("Starting Synthetic Access-Log Dataset Generation...")
    set_seed(RANDOM_SEED)

    # Step 1: Generate Entity Profiles
    print("\nStep 1: Generating entity profiles (200 users, 30 service accounts, 50 edge devices)...")
    profiles = generate_entity_profiles()

    # Step 2: Generate Normal Events
    print("\nStep 2: Simulating normal baseline events over 90 days...")
    normal_events = generate_normal_events(profiles)

    # Step 3: Inject Anomalies
    print("\nStep 3: Injecting attack taxonomy anomalies (controlled rates 0.5% - 3.0%)...")
    injected_events, injection_log = inject_anomalies(normal_events, profiles)

    # Step 4: Assemble, Validate, Export
    print("\nStep 4: Assembling, validating, and exporting datasets...")
    df = assemble_validate_export(normal_events, injected_events, profiles)

    return df


if __name__ == "__main__":
    main()

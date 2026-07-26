# AI-Powered Behavioral Anomaly Detection & SOC Analyst Operations Console
## In-Depth Technical Project Report & Architecture Specification

---

## 1. Executive Summary & System Architecture

Modern Security Operations Centers (SOCs) face an overwhelming volume of access logs, frequent false positive alerts from static rule-based systems, and sophisticated attacks that evolve over time (such as low-and-slow data exfiltration or credential stuffing). 

This project delivers an **end-to-end, near-real-time behavioral anomaly detection and attack classification platform** engineered specifically for SOC analysts. It bridges the gap between complex machine learning models and operational security workflows by combining **unsupervised anomaly profiling**, **supervised attack classification**, **real-time explainable AI (SHAP)**, and an **interactive, resilient web operations console**.

### Key Architectural Highlights:
- **Hybrid 2-Stage ML Pipeline**: Combines unsupervised multi-entity Isolation Forests and Deep PyTorch Autoencoders (Stage 1) with supervised LightGBM multi-class classifiers and SHAP TreeExplainers (Stage 2).
- **Adaptive Behavioral Profiling**: Implements rolling Exponentially Weighted Moving Averages (EWMA) with anti-poisoning safeguards and cold-start damping to adapt to benign concept drift while blocking adversarial manipulation.
- **Single-Service Cloud DevOps**: Uses a unified architectural pattern where a high-performance asynchronous FastAPI Python server executes ML inference, manages WebSocket real-time streams, and directly serves a pre-compiled Vite React glassmorphism dashboard—eliminating CORS and cloud networking complexities.
- **Resource-Optimized Inference**: Utilizes CPU-only PyTorch wheels (`--extra-index-url https://download.pytorch.org/whl/cpu`), shrinking deployment footprint from ~2GB to ~200MB to fit cleanly within 512MB memory-constrained cloud tiers (Render / Railway).

### System Data Flow Diagram

```mermaid
graph TD
    subgraph Data Layer
        A[Synthetic Access Logs Parquet/CSV] --> B[Feature Engineering Engine]
        B --> C[21-Dimension Feature Vector]
    end

    subgraph Stage 1: Anomaly Scoring & Profiling
        C --> D1[Global & Entity-Scoped Isolation Forests]
        C --> D2[PyTorch Deep Autoencoder]
        D1 --> E[Calibrated Ensemble Score 0.0 - 1.0]
        D2 --> E
        E --> F{Threshold Gate & Budget Cutoff}
    end

    subgraph Stage 2: Classification & Explainability
        F -- "Score >= Threshold" --> G[LightGBM Multi-Class Classifier]
        F -- "Score >= Threshold" --> H[SHAP TreeExplainer]
        G --> I[Attack Vector Classification]
        H --> J[Top Feature Attributions]
    end

    subgraph Real-Time Streaming & Persistence
        I --> K[FastAPI Event Replay Worker]
        J --> K
        K <--> L[(SQLite Anomaly & History DB)]
        K -- "WebSocket /stream" --> M[SOC Analyst Operations Console UI]
        M -- "POST /stream/start | /pause | /reset" --> K
    end
```

---

## 2. Dataset & Feature Engineering Suite

To simulate a realistic, multi-tenant enterprise SOC environment, the project generates structured synthetic access logs via `generate_dataset.py`. The dataset models three distinct entity archetypes across normal operations and injected attack signatures:
1. **Human Users (`user_0001` - `user_0020`)**: Standard business hours activity, normal geographic locations, and standard resource access patterns.
2. **Service Accounts (`service_account_xxx`)**: Automated batch jobs, high-frequency machine-to-machine API calls, zero failed authentications under normal behavior, and rigid IP binding.
3. **Edge Devices (`edge_device_xxx`)**: IoT and remote sensors with fixed telemetry intervals and localized network signatures.

### The 21-Dimension Feature Vector (`feature_engineering.py`)
Each raw access event is transformed into a rich 21-feature numerical vector that captures instant state, rolling historical baselines, and spatial-temporal deviations:

| Feature Category | Feature Names | Description & Security Rationale |
|---|---|---|
| **Temporal & Schedule** | `hour_sin`, `hour_cos`, `day_of_week`, `is_weekend`, `off_hours_access` | Cyclical time encoding and binary flags detecting off-hours access (e.g., administrative login at 3:00 AM on Sunday). |
| **Authentication & Privilege** | `failed_auth_count_1h`, `action_privilege_level`, `mfa_used` | Tracks short-window authentication failures (brute force / credential stuffing) and privilege elevation attempts. |
| **Spatial & Device** | `geo_distance_km`, `velocity_kmh`, `device_mismatch`, `ip_reputation_score` | Computes great-circle geographic distance from baseline location and velocity ($km/h$). Flags **impossible travel** ($>800\ km/h$) and unrecognized device fingerprints. |
| **Rolling Behavioral EWMAs** | `ewma_event_interval`, `ewma_duration`, `ewma_resource_count` | Exponentially Weighted Moving Averages tracking entity-specific behavioral norms over time. |
| **Long-Window Ratios** | `long_window_resource_count_7d`, `long_window_offhours_ratio_14d` | Multi-day rolling aggregations specifically designed to expose **low-and-slow data exfiltration** that evade short-window rate limiters. |
| **Velocity & Deviations** | `velocity_ratio_to_baseline`, `duration_zscore`, `resource_diversity_score` | Standardized deviation scores comparing current transaction speed and volume against established entity history. |

### Population Default Fallbacks & Resilience
In production security environments, logging pipelines often suffer from missing telemetry (e.g., VPN obfuscation removing GPS coordinates, or stripped MFA headers). The feature engineering engine implements robust fallback logic: if entity-level history is unavailable (cold-start), or specific headers are null, it seamlessly substitutes domain-wide population medians without throwing runtime exceptions or generating NaN values.

---

## 3. Stage 1: Unsupervised Anomaly Detection & Adaptive Profiling

Stage 1 acts as the high-recall filter for the SOC console, scoring every incoming event to determine if it deviates from established behavioral norms.

### Multi-Entity Ensemble Architecture
Rather than relying on a single monolithic model that dilutes entity-specific nuances, Stage 1 deploys a **Multi-Entity Ensembling Strategy** (`stage1_baseline.py`):
- **Entity-Scoped Isolation Forests**: Specialized trees trained independently on subset distributions for Users, Service Accounts, and Edge Devices.
- **Global Isolation Forest**: A macro-model trained across all entities to catch system-wide anomalies and cross-tenant attacks.
- **PyTorch Deep Autoencoder**: A 4-layer feedforward neural network (`Linear -> BatchNorm -> LeakyReLU -> Dropout`) compressing the 21-dimension feature vector into a bottleneck latent space and reconstructing it. High Mean Squared Error (MSE) reconstruction loss indicates novel, non-linear behavioral outliers.

### Calibration & Safeguarded Adaptation
Raw model anomaly scores are normalized via isotonic regression calibration (`iso_forest_calib_*.pkl`, `ae_calib.pkl`) into a unified probability distribution ($0.0 \rightarrow 1.0$). 

To handle **Concept Drift** (e.g., an employee shifting to a new working shift or project) without succumbing to **Adversarial Poisoning** (an attacker slowly elevating request rates to normalize attack behavior), Stage 1 enforces strict update rules:
1. **Cold-Start Damping**: For newly observed entities ($<20$ historical events), anomaly scores are blended with population defaults using a linear progression weight $[0.0, 0.25, 0.50, 0.75, 1.0]$.
2. **Safeguarded EWMA Updates**: Entity profile EWMAs are **only updated** when the event's calibrated anomaly score is below the confidence cutoff ($\text{score} < 0.65$). High-risk outlier events are blocked from modifying the baseline profile.

---

## 4. Stage 2: Supervised Attack Classification & Explainability (XAI)

When an event breaches the Stage 1 anomaly gate ($\text{score} \ge 0.50$), it is promoted to Stage 2 (`stage2_classification.py`) for multi-class threat categorization and forensic attribution.

### Attack Vector Classification
A LightGBM Gradient Boosted Decision Tree (`lgbm_classifier.pkl`) categorizes the anomalous event into one of 7 distinct SOC attack vectors or classifies it as benign noise:

```table
| Attack Vector | Key Indicators & Trigger Conditions |
|---|---|
| **brute_force** | High `failed_auth_count_1h` targeting a single account, followed by rapid login attempts. |
| **credential_stuffing** | Distributed failed authentications originating across multiple IPs targeting distinct entity IDs. |
| **device_spoofing** | Sudden `device_mismatch == 1.0` combined with elevated privilege requests on an otherwise normal IP. |
| **impossible_travel** | Consecutive logins from distant geographic coordinates yielding `velocity_kmh > 800 km/h`. |
| **insider_drift** | Legitimate authenticated user exhibiting abnormal resource diversity and privilege escalation during off-hours. |
| **lateral_movement** | Rapid internal IP switching and service-to-service scanning from a compromised user baseline. |
| **low_and_slow_exfiltration** | Subtle, continuous data access elevating `long_window_resource_count_7d` while keeping short-term rates normal. |
```

### Real-Time Explainable AI with TreeSHAP
A critical failure mode of traditional black-box AI in security is analyst skepticism—operators will not block an IP or suspend an executive account without understanding *why*. 

Stage 2 embeds a real-time **SHAP (SHapley Additive exPlanations) TreeExplainer** (`shap_explainer.pkl`). For every flagged alert, the pipeline calculates exact Shapley value contributions for all 21 features in milliseconds, attaching the top 5 positive contributing features directly to the alert payload.

### Stage 2 Classification Report Metrics
Evaluating the trained LightGBM classifier against validation test sets (`classification_report.md`) demonstrates state-of-the-art precision and recall across all attack classes:

- **Overall Accuracy**: **`98.64%`**
- **Macro Average F1-Score**: **`98.91%`**
- **Weighted Average F1-Score**: **`98.64%`**

```table
| Attack Class | Precision | Recall | F1-Score | Support (Events) |
|---|---|---|---|---|
| **brute_force** | 96.61% | 95.00% | 95.80% | 60 |
| **credential_stuffing** | 95.89% | 97.22% | 96.55% | 72 |
| **device_spoofing** | 100.00% | 100.00% | 100.00% | 49 |
| **impossible_travel** | 100.00% | 100.00% | 100.00% | 47 |
| **insider_drift** | 100.00% | 100.00% | 100.00% | 51 |
| **lateral_movement** | 100.00% | 100.00% | 100.00% | 45 |
| **low_and_slow_exfiltration** | 100.00% | 100.00% | 100.00% | 45 |
```

---

## 5. Real-Time Streaming & State Persistence Layer

The backend (`backend/main.py`, `backend/replay.py`) bridges offline ML models into a live, interactive streaming server built on **FastAPI**, **Uvicorn**, and **WebSockets**.

### Asynchronous WebSocket Replay Engine
Rather than requiring static CSV uploads, the backend implements a shared asynchronous background worker (`shared_replay_worker`) that streams events from `synthetic_access_logs.parquet` at configurable playback speeds (default `10x` real-time). 
- Connected WebSocket clients at `/stream` receive a continuous broadcast of timestamped events, simulation statistics, and scored alerts.
- **Interactive State Control**: The worker dynamically checks `app.state.is_streaming`. Operators can remotely trigger `POST /stream/start` to begin/resume streaming, `POST /stream/pause` to freeze simulation in place without dropping WebSocket connections, and `POST /reset` to wipe in-memory deque buffers and reload clean database schemas.

### SQLite Storage & Crash Resilience (`sqlite_storage.py`)
To ensure zero data loss during server restarts or deployments, all alert metadata and entity profile snapshots are persisted asynchronously to an ACID-compliant SQLite database (`anomaly.db`):
- **`alerts` table**: Records transaction IDs, entity IDs, timestamps, anomaly scores, predicted attack types, and JSON-serialized SHAP feature attributions.
- **`entity_history` table**: Stores periodic snapshots of entity EWMA stats, event counts, and cold-start progress. On server boot, `restore_entity_state_from_sqlite` rehydrates active memory so entity baselines survive application container restarts.

---

## 6. Frontend Operations Console (UI/UX Engineering)

The client-facing interface (`frontend/`) is a responsive, dark-mode single-page application built using **Vite**, **React**, and **Tailwind CSS**. It is tailored for high-pressure SOC environments where clarity and visual hierarchy are paramount.

### Visual Design & Interactive Features
- **Aesthetic Excellence**: Designed with deep slate/navy backgrounds (`bg-[#0B0F19]`), glassmorphic cards, cyan/indigo accent gradients, and smooth micro-animations for alert popups and badge transitions.
- **Live Telemetry Header**: Displays real-time connection status (`LIVE` vs `STANDBY`), total events processed, active anomaly count, and streaming speed controls.
- **Interactive Control Bar**: Features responsive action buttons (**Start Stream**, **Pause Stream**, **Reset Simulation**) that immediately synchronize state with the FastAPI backend.
- **Real-Time Alert Feed**: An auto-scrolling ticker displaying high-priority alerts with color-coded severity badges (Red for Brute Force/Exfiltration, Orange for Spoofing/Drift).

### Deep-Dive Entity Drilldown Modal (`EntityDrilldown.jsx`)
When an analyst clicks on any alert card or entity badge, a comprehensive forensic modal opens:
1. **Baseline Snapshot Comparison**: Displays current transaction metrics against historical EWMA norms (e.g., *Current Velocity: 850 km/h vs Baseline Norm: 45 km/h*).
2. **SHAP Attribution Breakdown**: Visualizes the top 5 contributing features as horizontal bar charts, instantly explaining the exact mathematical drivers behind the alert.
3. **Historical Alert Log**: Fetches `/entities/{entity_id}/history` to render a chronological timeline of all past security incidents associated with that user or device.

---

## 7. Validation & Edge Case Resilience Test Suite

To guarantee operational reliability, the project includes an exhaustive integration test suite (`test_edge_cases.py`). As verified in `edge_case_validation_report.md`, the platform achieved a **100% pass rate across all 15 rigorous edge-case scenarios**:

```table
| Test Suite Scenario | Status | Validation Result & Behavioral Verification |
|---|---|---|
| **Extreme Class Imbalance (0.2% anomalies)** | `PASSED` | Verified clean separation between normal baseline scores ($0.150$) and injected anomalies ($0.796$). |
| **Cold-Start Entity Transition** | `PASSED` | Verified gradual blend weight progression $[0.0, 0.25, 0.50, 0.75]$ as entity history grows from 0 to 20 events. |
| **Concept Drift & Poisoning Safeguards** | `PASSED` | Confirmed EWMA adapted smoothly to benign drift while safeguard gates blocked adversarial poisoning attempts. |
| **Insider Drift Ambiguity Handling** | `PASSED` | Verified unruled insider drift correctly defaults to probabilistic ML scoring without false rule agreement. |
| **Device Spoofing Mismatch Detection** | `PASSED` | Confirmed `device_mismatch == 1.0` triggered rule agreement and elevated risk classification. |
| **Impossible Travel Velocity Check** | `PASSED` | Correctly flagged consecutive logins requiring $18,000\ km/h$ velocity while ignoring plausible travel at $300\ km/h$. |
| **Credential Stuffing Aggregation** | `PASSED` | Confirmed IP-scoped distinct entity targeting threshold ($>20$ accounts/hour) fired multi-target alarms. |
| **Low-and-Slow Data Exfiltration** | `PASSED` | Verified detection driven purely by long-window aggregations (`long_window_resource_count_7d` contributing $+0.875$ SHAP). |
| **New Device Fingerprint Alone** | `PASSED` | Verified that a new device fingerprint without privilege elevation scores $0.5941$, remaining safely below the top $1\%$ alarm cutoff. |
| **Alert Budget Enforcement** | `PASSED` | Confirmed top-$k$ budget limiter capped alert flooding, flagging exactly the top $50$ highest-risk events out of $1,000$. |
| **Missing Feature Population Fallback** | `PASSED` | Verified zero runtime errors when GPS/duration features were stripped, substituting population medians seamlessly. |
| **SQLite Persistence Across Restarts** | `PASSED` | Confirmed entity history and cold-start graduation status were fully restored from SQLite following process termination. |
| **Bursty Batch vs Brute Force Spike** | `PASSED` | Legitimate high-volume automated batch jobs ($0$ failed auths) were ignored; failed auth spikes triggered brute force alerts. |
| **Thin Class Rule-Only Fallback** | `PASSED` | Classes with sparse training samples ($<10$ examples) automatically routed to deterministic security rules. |
| **Offline/Online Feature Parity** | `PASSED` | Verified $100\%$ numerical feature vector parity across real-time streaming calculation and batch offline feature generation. |
```

---

## 8. Cloud Deployment Engineering & DevOps

Deploying full-stack machine learning applications to modern serverless and container cloud platforms (such as Render, Railway, or Heroku) introduces severe memory, disk, and networking constraints. This project implements two critical DevOps innovations to achieve 1-click cloud readiness:

### 1. Resource Optimization via CPU-Only PyTorch
Standard `pip install torch` downloads full CUDA/NVIDIA GPU runtime binaries, bloating deployment bundle size to over **2.0 GB** and causing out-of-memory (OOM) crashes on 512MB free cloud tiers (resulting in `502 Bad Gateway` errors).

In `backend/requirements.txt`, the dependency chain is optimized using official CPU-only index wheels:
```text
--extra-index-url https://download.pytorch.org/whl/cpu
fastapi>=0.110.0
uvicorn[standard]>=0.28.0
torch>=2.2.0
lightgbm>=4.3.0
shap>=0.45.0
```
This reduces the compiled PyTorch installation size from **~2.0 GB down to ~200 MB**, allowing the FastAPI application and ML models to load cleanly inside minimal cloud memory limits.

### 2. Single-Service Unified Cloud Architecture (`render.yaml`)
In decoupled cloud deployments (separate frontend service and backend service), static React dashboards running in end-user browsers frequently fail to communicate with cloud backends due to:
- Internal Docker DNS hostnames (`fromService: host`) not resolving on the public internet.
- Strict Cross-Origin Resource Sharing (CORS) and cross-origin WebSocket (`wss://`) protocol handshakes being rejected by browser security models.

The project solves this by using a **Single-Service Architecture** where the FastAPI backend directly hosts and serves the pre-compiled React dashboard:

```yaml
services:
  - type: web
    name: soc-anomaly-detection
    runtime: python
    region: oregon
    plan: free
    buildCommand: pip install -r backend/requirements.txt
    startCommand: uvicorn backend.main:app --host 0.0.0.0 --port $PORT
    healthCheckPath: /health
    envVars:
      - key: PYTHONUNBUFFERED
        value: "true"
```

In `backend/main.py`, FastAPI mounts the production React bundle (`frontend/dist`) directly onto the HTTP server root:
```python
frontend_dist = os.path.join(parent_dir, "frontend", "dist")
if os.path.isdir(frontend_dist):
    # Serve static assets (JS, CSS, SVGs)
    app.mount("/assets", StaticFiles(directory=os.path.join(frontend_dist, "assets")), name="frontend-assets")

    # Catch-all SPA routing: serve index.html for client-side navigation
    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        file_path = os.path.join(frontend_dist, full_path)
        if full_path and os.path.isfile(file_path):
            return FileResponse(file_path)
        return FileResponse(os.path.join(frontend_dist, "index.html"))
```
By committing the compiled `frontend/dist` bundle directly to version control (updating `.gitignore`), cloud deployment requires zero Node.js/npm build steps. The single public HTTPS URL serves both the UI and the API/WebSocket endpoints from the exact same origin—guaranteeing zero CORS errors, instant WebSocket connection handshakes, and effortless 1-click deployments.

---

## 9. Summary of REST & WebSocket API Contract

The unified backend exposes the following well-defined endpoints for frontend operations and third-party SIEM/SOAR integrations:

| Endpoint Path | Protocol / Method | Description & Payload Specification |
|---|---|---|
| `/stream` | **WebSocket** | Real-time bi-directional stream broadcasting timestamped events, simulation metrics, and 2-stage scored alerts. |
| `/stream/start` | **POST** | Starts or remotely resumes the asynchronous background replay simulation worker. |
| `/stream/pause` | **POST** | Pauses the simulation loop in place without terminating active WebSocket connections. |
| `/reset` | **POST** | Resets simulation time, clears in-memory deque buffers, and wipes SQLite alert tables. |
| `/alerts` | **GET** | Retrieves recent flagged alerts from SQLite (`?limit=50&entity_id=user_0001`). |
| `/entities/{entity_id}/history` | **GET** | Returns entity baseline profile snapshot, EWMA behavioral stats, and historical alert log. |
| `/health` | **GET** | Health check returning ML model memory load status, streaming state, and active entity count. |

---
*Report generated for the AI-Powered Behavioral Anomaly Detection & SOC Analyst Operations Console Project.*

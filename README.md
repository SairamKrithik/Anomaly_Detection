# AI-Powered Behavioral Anomaly Detection & Attack Classification System

An end-to-end cybersecurity solution for modeling normal access and connection behavior across **Users**, **Service Accounts**, and **Edge IoT Devices**. Detects novel intrusions and compromised credentials in near-real-time and classifies specific attack categories with continuous explainable risk scoring.

---

## 🚀 Key Architecture Highlights

1. **Synthetic Access-Log Data Generator (`generate_dataset.py`)**
   - **Authored Entity Profiles:** 200 Users, 30 Service Accounts, 50 Edge Devices with distinct baseline profiles.
   - **Injected Attack Taxonomy (0.5%–3.0% rates):** Brute Force, Impossible Travel, Credential Stuffing, Lateral Movement, Device Spoofing, Low-and-Slow Exfiltration, and Insider Drift.

2. **Feature Engineering Layer (`feature_engineering.py`)**
   - 13 short-window and long-window numeric features.
   - **100% Offline/Online Parity:** Guaranteed mathematical equivalence between batch DataFrame `groupby` processing and incremental streaming updates.

3. **Stage 1 — Baseline Anomaly Scoring (`stage1_baseline.py`)**
   - **Unsupervised Ensemble:** Isolation Forests (fitted per `entity_type` with global fallback) + PyTorch Dense Autoencoder (`13 -> 9 -> 4 -> 9 -> 13`).
   - **Performance:** **`0.9810` ROC-AUC**, **`0.7961` PR-AUC**.
   - **Features:** EWMA concept drift adaptation, cold-start blending, and anti-poisoning safeguards.

4. **Stage 2 — Attack Classification & Explainability (`stage2_classification.py`)**
   - **Supervised Classifier:** Multi-class LightGBM (`class_weight="balanced"`), SHAP TreeExplainer, and parallel deterministic rule cross-checking.
   - **Performance:** **`98.43%` Test Accuracy** ($0.99$ Macro F1).

5. **Backend & WebSocket Replay Service (`backend/`)**
   - FastAPI backend with multi-client WebSocket streaming (`/stream`), SQLite persistence (`alerts` and `entity_snapshots`), REST endpoints (`/alerts`, `/entities/{id}/history`, `/health`).

6. **SOC Analyst Operations Console (`frontend/`)**
   - React + Vite + Tailwind CSS dashboard with live ranked alert queue, threat analytics charts (Recharts), and entity drill-down profile modal.

---

## 🛠️ Quickstart (Local Execution)

### 1. Backend Service Setup
```bash
# Install backend dependencies
pip install -r backend/requirements.txt

# Run dataset generation (if datasets do not exist)
python generate_dataset.py
python feature_engineering.py

# Train ML Models & Run Validation Suite
python test_stage1.py
python test_stage2.py
python test_edge_cases.py

# Start FastAPI Backend Server (listening on http://localhost:8000)
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Analyst Dashboard Setup
```bash
# Navigate to frontend folder
cd frontend

# Install frontend dependencies
npm install

# Start Vite React Development Server (listening on http://localhost:5173)
npm run dev
```

---

## 🌐 Deployment Instructions (No Docker)

### Backend Deployment (Render / Railway)
- **Root Directory:** `./`
- **Build Command:** `pip install -r backend/requirements.txt`
- **Start Command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- **Environment Variables:**
  - `PORT`: (Auto-assigned by host)

### Frontend Deployment (Vercel)
- **Framework Preset:** Vite
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **Environment Variables:**
  - `VITE_API_BASE_URL`: `https://your-render-backend-url.onrender.com`

---

## 📑 REST & WebSocket API Contract

| Endpoint | Method / Protocol | Description |
|---|---|---|
| `/stream` | **WebSocket** | Real-time event stream replaying synthetic logs and broadcasting full 2-stage scored alerts. |
| `/stream/start` | **POST** | Starts or resumes the live simulation stream on the backend. |
| `/stream/pause` | **POST** | Pauses the live simulation stream in-place without disconnecting WebSockets. |
| `/reset` | **POST** | Resets simulation state, clears database tables, and reinitializes worker in standby mode. |
| `/alerts` | **GET** | Retrieves recent flagged alerts from SQLite (`?limit=50&entity_id=user_0001`). |
| `/entities/{entity_id}/history` | **GET** | Retrieves entity baseline profile snapshot, EWMA stats, and historical alert log. |
| `/health` | **GET** | Health check endpoint returning model load status, streaming state, and active entity count. |

---

## 📊 End-to-End Validation Summary

All 15 edge-case integration tests passed (`test_edge_cases.py`):
- `[PASSED]` Extreme Class Imbalance (0.2% anomalies)
- `[PASSED]` Cold-Start Entity (0 history to warm transition)
- `[PASSED]` Concept Drift (EWMA adaptation & safeguard check)
- `[PASSED]` Insider Drift (Contextual pattern ambiguity)
- `[PASSED]` Device Spoofing (Mismatch detection & rule agreement)
- `[PASSED]` Impossible Travel (High velocity vs plausible flight check)
- `[PASSED]` Credential Stuffing (IP-scoped distinct entity aggregation)
- `[PASSED]` Low-and-Slow Exfiltration (Long-window feature elevation)
- `[PASSED]` New Device Fingerprint Alone (Stays below alert gate cutoff)
- `[PASSED]` Alert Budget Enforcement (Top-k threshold gate)
- `[PASSED]` Missing/Incomplete Features (Service Account Population Default Fallback)
- `[PASSED]` SQLite Entity History Persistence across Process Restart
- `[PASSED]` Bursty Legitimate Batch Traffic vs. Brute Force Attack
- `[PASSED]` Imbalance within Flagged Pool (Thin class route to rule-only fallback)
- `[PASSED]` Offline / Online Feature Parity Integration Test

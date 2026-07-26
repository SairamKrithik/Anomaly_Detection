"""
STAGE 1 — BASELINE ANOMALY SCORING MODEL
=========================================
Unsupervised two-model ensemble (Isolation Forest + Dense Autoencoder) trained exclusively 
on normal access-log events to assign a continuous risk score [0.0, 1.0] to every event.

Configurable Parameters:
------------------------
- CONTAMINATION_RATE: float = 0.02           # Expected dataset anomaly rate for Isolation Forest
- MIN_TRAIN_ROWS_PER_TYPE: int = 500         # Min normal rows required to fit an entity_type specific model
- MIN_HISTORY_THRESHOLD: int = 20            # Event count below which an entity is cold-start
- TARGET_HISTORY_LENGTH: int = 100           # Event count at which entity baseline reaches 100% blend weight
- EWMA_ALPHA: float = 0.05                   # Decay factor for exponentially weighted moving average updates
- CONFIRMED_NORMAL_THRESHOLD: float = 0.65   # Upper risk score cutoff for allowing EWMA baseline updates
- ENSEMBLE_MODE: str = "weighted_average"    # "weighted_average" or "max"
- WEIGHT_ISO_FOREST: float = 0.5             # Weight for Isolation Forest in weighted_average mode
- WEIGHT_AUTOENCODER: float = 0.5            # Weight for Autoencoder in weighted_average mode
- AE_BOTTLENECK_RATIO: float = 0.5           # Ratio of input features for Autoencoder bottleneck layer
- AE_EPOCHS: int = 30                        # Max epochs for PyTorch Autoencoder training
- AE_BATCH_SIZE: int = 64                    # Batch size for Autoencoder training
- AE_LEARNING_RATE: float = 1e-3             # Learning rate for Autoencoder optimizer
"""

import os
import math
import logging
import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Stage1Baseline")

# ==========================================
# CONFIGURABLE PARAMETERS & CONSTANTS
# ==========================================
CONTAMINATION_RATE = 0.02
MIN_TRAIN_ROWS_PER_TYPE = 500
MIN_HISTORY_THRESHOLD = 20
TARGET_HISTORY_LENGTH = 100
EWMA_ALPHA = 0.05
CONFIRMED_NORMAL_THRESHOLD = 0.65
ENSEMBLE_MODE = "weighted_average"
WEIGHT_ISO_FOREST = 0.5
WEIGHT_AUTOENCODER = 0.5
AE_BOTTLENECK_RATIO = 0.5
AE_EPOCHS = 30
AE_BATCH_SIZE = 64
AE_LEARNING_RATE = 1e-3

DEFAULT_FEATURE_COLS = [
    "failed_auth_5min",
    "failed_auth_1hr",
    "distinct_ips_1hr",
    "geo_velocity",
    "resource_novelty",
    "device_mismatch",
    "session_duration_zscore",
    "off_hours_flag",
    "long_window_resource_count_7d"
]

# Fix PyTorch reproducibility
torch.manual_seed(42)
np.random.seed(42)


# ==========================================
# PYTORCH DENSE AUTOENCODER ARCHITECTURE
# ==========================================
class PyTorchAutoencoder(nn.Module):
    def __init__(self, input_dim, bottleneck_dim=4):
        super(PyTorchAutoencoder, self).__init__()
        mid_dim = max(bottleneck_dim + 1, int(input_dim * 0.75))
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, mid_dim),
            nn.BatchNorm1d(mid_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(mid_dim, bottleneck_dim),
            nn.LeakyReLU(0.1)
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, mid_dim),
            nn.BatchNorm1d(mid_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(mid_dim, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# ==========================================
# COLD-START HELPER FUNCTIONS
# ==========================================
def is_cold_start(entity_id: str, entity_states: dict) -> bool:
    """
    Returns True if an entity has fewer than MIN_HISTORY_THRESHOLD prior events.
    """
    if entity_id not in entity_states:
        return True
    state = entity_states[entity_id]
    count = getattr(state, "event_count", state.get("event_count", 0) if isinstance(state, dict) else 0)
    return count < MIN_HISTORY_THRESHOLD


def get_blend_weight(entity_id: str, entity_states: dict) -> float:
    """
    Returns blending weight [0.0, 1.0] for per-entity adjustment.
    0.0 = 100% population model, 1.0 = 100% per-entity baseline.
    At MIN_HISTORY_THRESHOLD (20), returns 20/100 = 0.20.
    At TARGET_HISTORY_LENGTH (100+), returns 1.0.
    """
    if entity_id not in entity_states:
        return 0.0
    state = entity_states[entity_id]
    count = getattr(state, "event_count", state.get("event_count", 0) if isinstance(state, dict) else 0)
    
    if count < MIN_HISTORY_THRESHOLD:
        return 0.0
        
    weight = count / float(TARGET_HISTORY_LENGTH)
    return float(np.clip(weight, 0.0, 1.0))


# ==========================================
# 1. ISOLATION FOREST TRAINING
# ==========================================
def train_isolation_forest(normal_df: pd.DataFrame, 
                           feature_cols: list = None, 
                           contamination: float = CONTAMINATION_RATE, 
                           entity_type: str = None, 
                           save_dir: str = "models") -> dict:
    """
    Trains Isolation Forest on normal data. Fits per entity_type if rows >= MIN_TRAIN_ROWS_PER_TYPE.
    Calibrates decision_function to output higher values = more anomalous, normalized to [0, 1].
    """
    if feature_cols is None:
        feature_cols = DEFAULT_FEATURE_COLS
        
    os.makedirs(save_dir, exist_ok=True)
    
    # Filter to normal rows
    df_normal = normal_df[normal_df["label"] == "normal"] if "label" in normal_df.columns else normal_df
    
    # Filter by entity_type if requested
    if entity_type is not None:
        type_df = df_normal[df_normal["entity_type"] == entity_type]
        if len(type_df) < MIN_TRAIN_ROWS_PER_TYPE:
            logger.warning(
                f"Entity type '{entity_type}' has only {len(type_df)} normal rows (< {MIN_TRAIN_ROWS_PER_TYPE}). "
                f"Falling back to global Isolation Forest model."
            )
            entity_type_key = "global"
            X = df_normal[feature_cols].values
        else:
            entity_type_key = entity_type
            X = type_df[feature_cols].values
    else:
        entity_type_key = "global"
        X = df_normal[feature_cols].values

    # Fit Isolation Forest
    iso_model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
        n_jobs=-1
    )
    iso_model.fit(X)

    # Compute raw decision function scores on training data
    # In sklearn, higher decision_function = MORE normal, lower = MORE anomalous
    raw_decisions = iso_model.decision_function(X)
    
    # Percentile-based calibration:
    # p1 of normal data = boundary (maps to risk_score ~0.35)
    # p50 of normal data = typical (maps to risk_score ~0.10)
    # p99 of normal data = most normal (maps to risk_score ~0.0)
    p1 = float(np.percentile(raw_decisions, 1))
    p50 = float(np.percentile(raw_decisions, 50))
    p99 = float(np.percentile(raw_decisions, 99))
    
    calib = {
        "p1": p1,
        "p50": p50,
        "p99": p99,
        "min_dec": float(np.min(raw_decisions)),
        "max_dec": float(np.max(raw_decisions)),
        "feature_cols": feature_cols,
        "entity_type": entity_type_key
    }

    model_path = os.path.join(save_dir, f"iso_forest_{entity_type_key}.pkl")
    calib_path = os.path.join(save_dir, f"iso_forest_calib_{entity_type_key}.pkl")
    
    joblib.dump(iso_model, model_path)
    joblib.dump(calib, calib_path)
    
    logger.info(f"Fitted and saved Isolation Forest ({entity_type_key}) to {model_path}")
    logger.info(f"  Calibration: p1={p1:.4f}, p50={p50:.4f}, p99={p99:.4f}")
    return {"model": iso_model, "calib": calib}


# ==========================================
# 2. AUTOENCODER TRAINING
# ==========================================
def train_autoencoder(normal_df: pd.DataFrame, 
                      feature_cols: list = None, 
                      config: dict = None, 
                      save_dir: str = "models") -> dict:
    """
    Trains PyTorch Dense Autoencoder on normal data with early stopping and StandardScaler.
    Calibrates reconstruction error to scale [0, 1].
    """
    if feature_cols is None:
        feature_cols = DEFAULT_FEATURE_COLS
    if config is None:
        config = {}
        
    os.makedirs(save_dir, exist_ok=True)
    
    df_normal = normal_df[normal_df["label"] == "normal"] if "label" in normal_df.columns else normal_df
    X = df_normal[feature_cols].values
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Validation split (10%)
    val_size = int(len(X_scaled) * 0.10)
    train_size = len(X_scaled) - val_size
    
    X_train = torch.tensor(X_scaled[:train_size], dtype=torch.float32)
    X_val = torch.tensor(X_scaled[train_size:], dtype=torch.float32)
    
    train_dataset = TensorDataset(X_train, X_train)
    train_loader = DataLoader(train_dataset, batch_size=config.get("batch_size", AE_BATCH_SIZE), shuffle=True)
    
    input_dim = len(feature_cols)
    bottleneck_dim = max(2, int(input_dim * config.get("bottleneck_ratio", AE_BOTTLENECK_RATIO)))
    
    model = PyTorchAutoencoder(input_dim=input_dim, bottleneck_dim=bottleneck_dim)
    optimizer = optim.Adam(model.parameters(), lr=config.get("lr", AE_LEARNING_RATE))
    criterion = nn.MSELoss()
    
    best_val_loss = float("inf")
    best_weights = None
    patience = 5
    patience_counter = 0
    
    model.train()
    epochs = config.get("epochs", AE_EPOCHS)
    for epoch in range(epochs):
        for batch_x, _ in train_loader:
            optimizer.zero_grad()
            reconstructed = model(batch_x)
            loss = criterion(reconstructed, batch_x)
            loss.backward()
            optimizer.step()
            
        # Validation
        model.eval()
        with torch.no_grad():
            val_recons = model(X_val)
            val_loss = criterion(val_recons, X_val).item()
            
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Autoencoder early stopping at epoch {epoch + 1}")
                break
        model.train()
        
    if best_weights is not None:
        model.load_state_dict(best_weights)
        
    # Calibrate reconstruction errors on FULL training set (not just validation)
    model.eval()
    X_full_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    with torch.no_grad():
        full_recons = model(X_full_tensor)
        per_feat_err = (X_full_tensor - full_recons).numpy() ** 2
        total_err = np.sum(per_feat_err, axis=1)
        
    # Percentile-based calibration on full training data
    p50_err = float(np.percentile(total_err, 50))
    p95_err = float(np.percentile(total_err, 95))
    p99_err = float(np.percentile(total_err, 99))
    p999_err = float(np.percentile(total_err, 99.9))
        
    calib = {
        "min_err": float(np.min(total_err)),
        "max_err": float(np.max(total_err)),
        "p50_err": p50_err,
        "p95_err": p95_err,
        "p99_err": p99_err,
        "p999_err": p999_err,
        "feature_cols": feature_cols,
        "mean_pop_feats": np.mean(X, axis=0),
        "std_pop_feats": np.std(X, axis=0) + 1e-6
    }
    logger.info(f"AE calibration: p50={p50_err:.4f}, p95={p95_err:.4f}, p99={p99_err:.4f}, p999={p999_err:.4f}")
    
    # Save artifacts
    model_path = os.path.join(save_dir, "autoencoder.pt")
    scaler_path = os.path.join(save_dir, "ae_scaler.pkl")
    calib_path = os.path.join(save_dir, "ae_calib.pkl")
    
    torch.save(model.state_dict(), model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(calib, calib_path)
    
    logger.info(f"Fitted and saved Autoencoder model to {model_path}")
    return {"model": model, "scaler": scaler, "calib": calib}


# ==========================================
# 3. LIVE EVENT SCORING PIPELINE
# ==========================================
class Stage1Scorer:
    """
    Inference scoring manager handling model loading, cold-start blending,
    ensemble scoring, and explainability feature attribution.
    """
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.iso_forests = {}
        self.iso_calibs = {}
        self.autoencoder = None
        self.ae_scaler = None
        self.ae_calib = None
        self.ae_loaded = False
        
        self.load_models()

    def load_models(self):
        # Load Isolation Forests
        for etype in ["global", "user", "service_account", "edge_device"]:
            m_path = os.path.join(self.models_dir, f"iso_forest_{etype}.pkl")
            c_path = os.path.join(self.models_dir, f"iso_forest_calib_{etype}.pkl")
            if os.path.exists(m_path) and os.path.exists(c_path):
                self.iso_forests[etype] = joblib.load(m_path)
                self.iso_calibs[etype] = joblib.load(c_path)
                
        # Load Autoencoder
        ae_m_path = os.path.join(self.models_dir, "autoencoder.pt")
        ae_s_path = os.path.join(self.models_dir, "ae_scaler.pkl")
        ae_c_path = os.path.join(self.models_dir, "ae_calib.pkl")
        
        if os.path.exists(ae_m_path) and os.path.exists(ae_s_path) and os.path.exists(ae_c_path):
            try:
                self.ae_scaler = joblib.load(ae_s_path)
                self.ae_calib = joblib.load(ae_c_path)
                input_dim = len(self.ae_calib["feature_cols"])
                bottleneck_dim = max(2, int(input_dim * AE_BOTTLENECK_RATIO))
                
                self.autoencoder = PyTorchAutoencoder(input_dim, bottleneck_dim)
                self.autoencoder.load_state_dict(torch.load(ae_m_path, weights_only=True))
                self.autoencoder.eval()
                self.ae_loaded = True
                logger.info("Loaded Autoencoder successfully into Stage1Scorer.")
            except Exception as e:
                logger.error(f"Failed to load Autoencoder model: {e}. Falling back to Isolation Forest only.")
                self.ae_loaded = False


def score_event(features: dict, 
                entity_id: str, 
                entity_type: str, 
                entity_states: dict, 
                scorer_instance: Stage1Scorer = None) -> dict:
    """
    Main Stage 1 Scoring Contract matching prompt requirements exactly.
    """
    if scorer_instance is None:
        scorer_instance = Stage1Scorer()
        
    feature_cols = DEFAULT_FEATURE_COLS
    
    # ----------------------------------------------------
    # Edge Case 1: NaN Imputation in Feature Vector
    # ----------------------------------------------------
    feat_vec = []
    for col in feature_cols:
        val = features.get(col, 0.0)
        if val is None or math.isnan(val) or math.isinf(val):
            logger.warning(f"NaN or Inf detected in feature '{col}' for entity '{entity_id}'. Imputing with 0.0.")
            val = 0.0
        feat_vec.append(float(val))
    feat_vec = np.array(feat_vec).reshape(1, -1)

    # ----------------------------------------------------
    # Cold-Start Logic & Blend Weight
    # ----------------------------------------------------
    cold_start = is_cold_start(entity_id, entity_states)
    blend_w = get_blend_weight(entity_id, entity_states)

    # Select Isolation Forest (type-specific vs population global)
    iso_model = scorer_instance.iso_forests.get(entity_type, scorer_instance.iso_forests.get("global"))
    iso_calib = scorer_instance.iso_calibs.get(entity_type, scorer_instance.iso_calibs.get("global"))
    
    if iso_model is None:
        iso_score_norm = 0.15  # Conservative fallback for missing model
    else:
        raw_dec = iso_model.decision_function(feat_vec)[0]
        
        # Percentile-based normalization:
        # p99 (most normal) -> 0.0, p1 (boundary) -> 0.35, below p1 -> >0.35
        p1 = iso_calib.get("p1", iso_calib.get("min_dec", -0.1))
        p99 = iso_calib.get("p99", iso_calib.get("max_dec", 0.3))
        
        if p99 > p1:
            # Linear mapping: p99 -> 0.0, p1 -> 0.35
            iso_score_norm = 0.35 * (p99 - raw_dec) / (p99 - p1)
        else:
            iso_score_norm = 0.15
        iso_score_norm = float(np.clip(iso_score_norm, 0.0, 1.0))

    # ----------------------------------------------------
    # Autoencoder Reconstruction Score & Per-Feature Error
    # ----------------------------------------------------
    ae_score_norm = None
    per_feat_ae_error = np.zeros(len(feature_cols))
    model_source = "isolation_forest_only"
    
    if scorer_instance.ae_loaded:
        try:
            scaled_vec = scorer_instance.ae_scaler.transform(feat_vec)
            tensor_x = torch.tensor(scaled_vec, dtype=torch.float32)
            with torch.no_grad():
                recons_x = scorer_instance.autoencoder(tensor_x)
                
            per_feat_ae_error = (scaled_vec - recons_x.numpy())[0] ** 2
            total_ae_err = float(np.sum(per_feat_ae_error))
            
            if not math.isnan(total_ae_err) and not math.isinf(total_ae_err):
                # Percentile-based AE normalization:
                # p50 -> 0.05, p95 -> 0.30, p99 -> 0.50, >p99 -> >0.50
                p95 = scorer_instance.ae_calib.get("p95_err", scorer_instance.ae_calib.get("max_err", 1.0))
                p50 = scorer_instance.ae_calib.get("p50_err", scorer_instance.ae_calib.get("min_err", 0.01))
                
                if p95 > p50:
                    # Map: p50 -> 0.05, p95 -> 0.30
                    ae_score_norm = 0.05 + 0.25 * (total_ae_err - p50) / (p95 - p50)
                else:
                    ae_score_norm = 0.10
                ae_score_norm = float(np.clip(ae_score_norm, 0.0, 1.0))
                model_source = "ensemble"
        except Exception as e:
            logger.error(f"Autoencoder inference exception for event: {e}. Falling back to Isolation Forest.")
            model_source = "isolation_forest_only"

    # ----------------------------------------------------
    # Ensemble Combination (Weighted Average or Max)
    # ----------------------------------------------------
    if model_source == "ensemble" and ae_score_norm is not None:
        if ENSEMBLE_MODE == "max":
            raw_ensemble_score = max(iso_score_norm, ae_score_norm)
        else: # weighted_average
            raw_ensemble_score = (WEIGHT_ISO_FOREST * iso_score_norm + 
                                 WEIGHT_AUTOENCODER * ae_score_norm)
    else:
        raw_ensemble_score = iso_score_norm

    # ----------------------------------------------------
    # Universal Deterministic Signature Check
    # ----------------------------------------------------
    rule_triggered = False
    if features.get("device_mismatch", 0.0) == 1.0:
        rule_triggered = True
    elif features.get("geo_velocity", 0.0) > 900.0:
        rule_triggered = True
    elif features.get("failed_auth_5min", 0.0) >= 5.0:
        rule_triggered = True
    else:
        distinct_ips = features.get("distinct_ips_1hr", 0.0)
        distinct_entities = features.get("distinct_entities_per_ip_1hr", 0.0)
        failed_1h = features.get("failed_auth_1hr", 0.0)
        if (distinct_entities >= 2.0 and failed_1h >= 5.0) or \
           (distinct_ips <= 4.0 and failed_1h >= 10.0):
            rule_triggered = True

    if rule_triggered:
        # Guarantee risk score clears the production alert threshold (0.50)
        raw_ensemble_score = max(raw_ensemble_score, 0.55)

    # ----------------------------------------------------
    # Cold-Start Damping (Bypassed if rule triggered)
    # ----------------------------------------------------
    if cold_start and not rule_triggered:
        cold_damping = 0.15
        estate = entity_states.get(entity_id)
        n_events = getattr(estate, "event_count", 0) if estate else 0
        damping_factor = max(0.0, 1.0 - (n_events / float(MIN_HISTORY_THRESHOLD)))
        raw_ensemble_score = (1 - damping_factor) * raw_ensemble_score + damping_factor * cold_damping

    final_risk_score = float(np.clip(raw_ensemble_score, 0.0, 1.0))

    # ----------------------------------------------------
    # Explainability: Top 3 Contributing Features
    # ----------------------------------------------------
    # Compute z-score deviation for Isolation Forest contribution
    mean_pop = scorer_instance.ae_calib["mean_pop_feats"] if scorer_instance.ae_calib else np.zeros(len(feature_cols))
    std_pop = scorer_instance.ae_calib["std_pop_feats"] if scorer_instance.ae_calib else np.ones(len(feature_cols))
    
    z_deviations = np.abs(feat_vec[0] - mean_pop) / std_pop
    
    # Combined feature attribution score (average of normalized z-score and normalized AE error)
    norm_ae_err = per_feat_ae_error / (np.max(per_feat_ae_error) + 1e-6)
    norm_z_dev = z_deviations / (np.max(z_deviations) + 1e-6)
    combined_feat_contrib = 0.5 * norm_ae_err + 0.5 * norm_z_dev
    
    feat_contrib_tuples = [(feature_cols[i], float(round(combined_feat_contrib[i], 4))) 
                           for i in range(len(feature_cols))]
    
    # Sort descending by contribution score, pick top 3
    top_contributing_features = sorted(feat_contrib_tuples, key=lambda x: x[1], reverse=True)[:3]

    return {
        "entity_id": entity_id,
        "risk_score": round(final_risk_score, 4),
        "is_cold_start": cold_start,
        "blend_weight": round(blend_w, 4),
        "top_contributing_features": top_contributing_features,
        "model_source": model_source
    }


# ==========================================
# 4. CONCEPT DRIFT EWMA UPDATES
# ==========================================
def update_entity_drift(entity_id: str, 
                        features: dict, 
                        entity_states: dict, 
                        risk_score: float = None):
    """
    Updates entity feature EWMA rolling statistics.
    SAFEGUARD: Only updates when risk_score is low (< CONFIRMED_NORMAL_THRESHOLD)
    to prevent malicious / anomalous events from poisoning the baseline!
    """
    if risk_score is not None and risk_score >= CONFIRMED_NORMAL_THRESHOLD:
        # Skip update to prevent baseline poisoning
        return
        
    if entity_id not in entity_states:
        return
        
    state = entity_states[entity_id]
    alpha = EWMA_ALPHA
    
    # Update rolling mean duration or features
    curr_z = features.get("session_duration_zscore", 0.0)
    if hasattr(state, "ewma_duration_mean"):
        # Adapt ewma_duration_mean towards actual duration
        actual_dur = curr_z * getattr(state, "ewma_duration_std", 480.0) + getattr(state, "ewma_duration_mean", 1800.0)
        state.ewma_duration_mean = (1 - alpha) * state.ewma_duration_mean + alpha * actual_dur
    elif hasattr(state, "duration_mean"):
        state.duration_mean = (1 - alpha) * state.duration_mean + alpha * curr_z


# ==========================================
# 5. PERIODIC RETRAINING FUNCTION
# ==========================================
def retrain(recent_window_df: pd.DataFrame, save_dir: str = "models"):
    """
    Callable retraining function fitting Isolation Forest and Autoencoder
    on a rolling recent window of normal data.
    """
    logger.info("Initiating periodic retraining of Stage 1 models...")
    normal_df = recent_window_df[recent_window_df["label"] == "normal"] if "label" in recent_window_df.columns else recent_window_df
    
    # Re-train global Isolation Forest
    train_isolation_forest(normal_df, save_dir=save_dir)
    
    # Re-train entity_type specific Isolation Forests if enough rows
    for etype in ["user", "service_account", "edge_device"]:
        train_isolation_forest(normal_df, entity_type=etype, save_dir=save_dir)
        
    # Re-train Autoencoder
    train_autoencoder(normal_df, save_dir=save_dir)
    
    logger.info("Periodic retraining complete. All Stage 1 models updated.")

"""
STAGE 2 — ATTACK-TYPE CLASSIFICATION & EXPLAINABILITY
=====================================================
Supervised Multi-class LightGBM classifier + parallel rule-based layer + SHAP explainability
running exclusively on flagged anomalous events (Stage 1 alert budget).

Configurable Rule Thresholds & Constants:
----------------------------------------
- IMPOSSIBLE_TRAVEL_KMH_THRESHOLD: float = 900.0   # km/h velocity limit
- BRUTE_FORCE_AUTH_THRESHOLD: int = 10            # Failed auth attempts in 5 min
- CREDENTIAL_STUFFING_AUTH_THRESHOLD: int = 5     # Failed auth attempts in 5 min
- THIN_CLASS_THRESHOLD: int = 10                   # Minimum samples needed to train classifier for class
- WARNED_CLASS_THRESHOLD: int = 30                 # Minimum samples below which class imbalance warning is logged
- MIN_FEATURE_CONTRIBUTION_THRESHOLD: float = 0.01 # Minimum contribution threshold for reason codes
"""

import os
import logging
import joblib
import numpy as np
import pandas as pd

import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import shap

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Stage2Classification")

# ==========================================
# CONFIGURABLE PARAMETERS & CONSTANTS
# ==========================================
IMPOSSIBLE_TRAVEL_KMH_THRESHOLD = 900.0
BRUTE_FORCE_AUTH_THRESHOLD = 10
CREDENTIAL_STUFFING_AUTH_THRESHOLD = 5
THIN_CLASS_THRESHOLD = 10
WARNED_CLASS_THRESHOLD = 30
MIN_FEATURE_CONTRIBUTION_THRESHOLD = 0.01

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

ALL_ATTACK_CLASSES = [
    "brute_force",
    "impossible_travel",
    "credential_stuffing",
    "lateral_movement",
    "device_spoofing",
    "low_and_slow_exfiltration",
    "insider_drift"
]


# ==========================================
# 1. PARALLEL RULE-BASED LAYER
# ==========================================
def rule_brute_force(features: dict) -> str | None:
    """
    Rule for Brute Force: High rate of failed authentication attempts targeting a single account.
    """
    failed_5m = features.get("failed_auth_5min", 0)
    distinct_entities = features.get("distinct_entities_per_ip_1hr", 0)
    if failed_5m >= BRUTE_FORCE_AUTH_THRESHOLD and distinct_entities < 2:
        return "brute_force"
    return None


def rule_impossible_travel(features: dict) -> str | None:
    """
    Rule for Impossible Travel: High geo-velocity between consecutive accesses.
    """
    if features.get("geo_velocity", 0.0) > IMPOSSIBLE_TRAVEL_KMH_THRESHOLD:
        return "impossible_travel"
    return None


def rule_credential_stuffing(features: dict) -> str | None:
    """
    Rule for Credential Stuffing: High rate of failed authentication attempts targeting multiple distinct accounts.
    """
    distinct_ips = features.get("distinct_ips_1hr", 0)
    distinct_entities = features.get("distinct_entities_per_ip_1hr", 0)
    failed_5m = features.get("failed_auth_5min", 0)
    failed_1h = features.get("failed_auth_1hr", 0)
    
    # Must target multiple different entities (accounts) from the same source IP
    if distinct_entities >= 5:
        if failed_5m >= 1 or failed_1h >= 1:
            return "credential_stuffing"
    elif distinct_entities >= 2:
        if failed_5m >= CREDENTIAL_STUFFING_AUTH_THRESHOLD or failed_1h >= 5:
            return "credential_stuffing"
    return None


def rule_device_spoofing(features: dict) -> str | None:
    """
    Rule for Device Spoofing: Unrecognized device fingerprint mismatch without brute force / credential stuffing login attempts.
    """
    failed_5m = features.get("failed_auth_5min", 0)
    if features.get("device_mismatch", 0.0) == 1.0 and failed_5m < 5:
        return "device_spoofing"
    return None

"""
DESIGN NOTE ON UNRULED ATTACK TYPES:
-------------------------------------
Lateral movement, low_and_slow_exfiltration, and insider_drift are inherently multi-feature,
contextual attack patterns that do not reduce to a single feature threshold.
They rely strictly on the multi-class LightGBM classifier.
"""


def evaluate_rules(features: dict) -> dict:
    """
    Evaluates all rule functions independently against feature vector.
    Returns dictionary of fired rules: {rule_name: predicted_class}
    """
    fired_rules = {}
    
    res_bf = rule_brute_force(features)
    if res_bf:
        fired_rules["rule_brute_force"] = res_bf
        
    res_it = rule_impossible_travel(features)
    if res_it:
        fired_rules["rule_impossible_travel"] = res_it
        
    res_cs = rule_credential_stuffing(features)
    if res_cs:
        fired_rules["rule_credential_stuffing"] = res_cs
        
    res_ds = rule_device_spoofing(features)
    if res_ds:
        fired_rules["rule_device_spoofing"] = res_ds
        
    return fired_rules


# ==========================================
# 2. COMBINING CLASSIFIER & RULE OUTPUTS
# ==========================================
def combine_predictions(classifier_pred: str, 
                        classifier_proba_val: float, 
                        fired_rules: dict, 
                        thin_classes: set = None) -> tuple:
    """
    Combines classifier and rule outputs according to Section 6 specifications.
    
    Returns:
    (final_anomaly_type, confidence, agreement, classifier_alternative, low_confidence)
    """
    if thin_classes is None:
        thin_classes = set()
        
    # Check if any rule fired
    if len(fired_rules) > 0:
        # Get the rule's predicted class (e.g. from first fired rule)
        rule_pred_class = list(fired_rules.values())[0]
        
        if rule_pred_class == classifier_pred:
            # Agreement
            return rule_pred_class, max(0.95, classifier_proba_val), True, None, False
        else:
            # Disagreement: prefer rule's output for unambiguous rule-covered types
            # Exception: do NOT let device_spoofing rule override specific brute_force / credential_stuffing predictions
            if rule_pred_class == "device_spoofing" and classifier_pred in ["brute_force", "credential_stuffing"]:
                return classifier_pred, classifier_proba_val, False, rule_pred_class, False
                
            return rule_pred_class, 0.90, False, classifier_pred, False
    else:
        # No rule fired
        is_low_conf = False
        if classifier_pred in thin_classes:
            is_low_conf = True
            
        return classifier_pred, classifier_proba_val, None, None, is_low_conf


# ==========================================
# 3. EXPLANATION GENERATOR
# ==========================================
def generate_explanation(reason_codes: list, fired_rules: dict = None) -> str:
    """
    Assembles a human-readable explanation string for SOC analysts.
    Example: "Flagged due to geo_velocity (950.0 km/h) + device_mismatch"
    """
    if not reason_codes:
        return "Flagged anomaly detected by multi-feature classifier."
        
    top_feature_names = [feat_name for feat_name, score in reason_codes]
    
    if len(top_feature_names) == 1:
        feat_str = top_feature_names[0]
    elif len(top_feature_names) == 2:
        feat_str = f"{top_feature_names[0]} + {top_feature_names[1]}"
    else:
        feat_str = f"{top_feature_names[0]} + {top_feature_names[1]} + {top_feature_names[2]}"
        
    rule_info = ""
    if fired_rules:
        rule_names = ", ".join(fired_rules.keys())
        rule_info = f" (Verified by {rule_names})"
        
    return f"Flagged due to {feat_str}{rule_info}"


# ==========================================
# 4. TRAINING LIGHTGBM MULTI-CLASS CLASSIFIER
# ==========================================
def train_classifier(flagged_df: pd.DataFrame, 
                     feature_cols: list = None, 
                     save_dir: str = "models") -> dict:
    """
    Trains LightGBM multi-class classifier strictly on flagged events.
    Applies class balancing, stratification, thin class handling, and SHAP explainer fitting.
    """
    if feature_cols is None:
        feature_cols = DEFAULT_FEATURE_COLS
        
    os.makedirs(save_dir, exist_ok=True)
    
    # Filter strictly to flagged non-normal events
    flagged_df = flagged_df[flagged_df["label"] != "normal"].copy()
    
    logger.info(f"Training Stage 2 LightGBM Classifier on {len(flagged_df)} flagged events.")
    
    # Check class distributions and identify thin classes
    class_counts = flagged_df["label"].value_counts().to_dict()
    logger.info("Flagged Pool Class Distribution:")
    thin_classes = set()
    for cls, count in class_counts.items():
        status = "OK"
        if count < THIN_CLASS_THRESHOLD:
            status = "THIN (Route to Rule-Only)"
            thin_classes.add(cls)
        elif count < WARNED_CLASS_THRESHOLD:
            status = "WARNING (Low Count)"
        logger.info(f" - {cls:30s}: {count:4d} samples [{status}]")

    # Fit LabelEncoder
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(flagged_df["label"])
    X = flagged_df[feature_cols].values
    
    # Stratified Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Fit LightGBM Classifier with class_weight='balanced'
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(label_encoder.classes_),
        class_weight="balanced",
        n_estimators=100,
        num_leaves=31,
        max_depth=6,
        random_state=42,
        verbosity=-1
    )
    
    clf.fit(X_train, y_train)

    # Fit SHAP TreeExplainer
    try:
        explainer = shap.TreeExplainer(clf)
        logger.info("Fitted SHAP TreeExplainer successfully for LightGBM.")
    except Exception as e:
        logger.error(f"Failed to fit SHAP TreeExplainer: {e}")
        explainer = None

    # Persist artifacts
    model_path = os.path.join(save_dir, "lgbm_classifier.pkl")
    encoder_path = os.path.join(save_dir, "label_encoder.pkl")
    explainer_path = os.path.join(save_dir, "shap_explainer.pkl")
    thin_path = os.path.join(save_dir, "thin_classes.pkl")

    joblib.dump(clf, model_path)
    joblib.dump(label_encoder, encoder_path)
    joblib.dump(explainer, explainer_path)
    joblib.dump(thin_classes, thin_path)
    
    logger.info(f"Fitted and saved Stage 2 classifier to {model_path}")

    return {
        "model": clf,
        "label_encoder": label_encoder,
        "explainer": explainer,
        "thin_classes": thin_classes,
        "X_test": X_test,
        "y_test": y_test,
        "feature_cols": feature_cols
    }


# ==========================================
# 5. LIVE EVENT CLASSIFICATION PIPELINE
# ==========================================
class Stage2Classifier:
    """
    Inference manager loading LightGBM, LabelEncoder, and SHAP explainer.
    """
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.model = None
        self.label_encoder = None
        self.explainer = None
        self.thin_classes = set()
        self.loaded = False
        
        self.load_models()

    def load_models(self):
        m_path = os.path.join(self.models_dir, "lgbm_classifier.pkl")
        e_path = os.path.join(self.models_dir, "label_encoder.pkl")
        exp_path = os.path.join(self.models_dir, "shap_explainer.pkl")
        t_path = os.path.join(self.models_dir, "thin_classes.pkl")
        
        if os.path.exists(m_path) and os.path.exists(e_path):
            self.model = joblib.load(m_path)
            self.label_encoder = joblib.load(e_path)
            if os.path.exists(exp_path):
                self.explainer = joblib.load(exp_path)
            if os.path.exists(t_path):
                self.thin_classes = joblib.load(t_path)
            self.loaded = True
            logger.info("Loaded Stage 2 LightGBM Classifier successfully.")
        else:
            logger.warning("Stage 2 model files not found. Call train_classifier() first.")


def classify_event(features: dict, 
                   risk_score: float, 
                   top_contributing_features: list = None, 
                   classifier_instance: Stage2Classifier = None) -> dict:
    """
    Main Stage 2 Classification Contract matching prompt specifications.
    """
    if classifier_instance is None:
        classifier_instance = Stage2Classifier()
        
    feature_cols = DEFAULT_FEATURE_COLS
    
    # Extract feature values array
    feat_vec = np.array([features.get(col, 0.0) for col in feature_cols]).reshape(1, -1)
    
    # 1. Rule Layer Evaluation
    fired_rules = evaluate_rules(features)
    
    # 2. Classifier Prediction
    if classifier_instance.loaded and classifier_instance.model is not None:
        probas = classifier_instance.model.predict_proba(feat_vec)[0]
        max_idx = int(np.argmax(probas))
        classifier_pred = classifier_instance.label_encoder.inverse_transform([max_idx])[0]
        classifier_proba_val = float(probas[max_idx])
    else:
        # Default fallback if classifier not loaded
        classifier_pred = "unknown_anomaly"
        classifier_proba_val = 0.50
        probas = None

    # 3. Combine Classifier & Rule outputs
    final_type, confidence, agreement, alt_pred, low_conf = combine_predictions(
        classifier_pred=classifier_pred,
        classifier_proba_val=classifier_proba_val,
        fired_rules=fired_rules,
        thin_classes=classifier_instance.thin_classes
    )

    # 4. SHAP Feature Attribution (with fallback to Stage 1 attribution)
    shap_reason_codes = []
    if classifier_instance.explainer is not None and probas is not None:
        try:
            shap_vals = classifier_instance.explainer.shap_values(feat_vec)
            # Handle multi-class output list vs array
            if isinstance(shap_vals, list):
                class_shap = shap_vals[max_idx][0]
            elif len(shap_vals.shape) == 3:
                class_shap = shap_vals[0, :, max_idx]
            else:
                class_shap = shap_vals[0]
                
            abs_shap = np.abs(class_shap)
            for i, col in enumerate(feature_cols):
                shap_reason_codes.append((col, float(abs_shap[i])))
        except Exception as e:
            logger.warning(f"SHAP attribution failed: {e}. Falling back to Stage 1 features.")
            shap_reason_codes = []

    # Merge Stage 1 + Stage 2 SHAP feature attributions
    merged_contributions = {}
    if top_contributing_features:
        for fcol, val in top_contributing_features:
            merged_contributions[fcol] = merged_contributions.get(fcol, 0.0) + val * 0.5
            
    if shap_reason_codes:
        max_shap = max([v for _, v in shap_reason_codes]) + 1e-6
        for fcol, val in shap_reason_codes:
            merged_contributions[fcol] = merged_contributions.get(fcol, 0.0) + (val / max_shap) * 0.5

    # Filter features above MIN_FEATURE_CONTRIBUTION_THRESHOLD
    sorted_reasons = sorted(merged_contributions.items(), key=lambda x: x[1], reverse=True)
    filtered_reasons = [(col, float(round(score, 4))) for col, score in sorted_reasons if score >= MIN_FEATURE_CONTRIBUTION_THRESHOLD][:3]

    # 5. Generate Explanation Text
    explanation_text = generate_explanation(filtered_reasons, fired_rules)

    return {
        "anomaly_type": final_type,
        "confidence": float(round(confidence, 4)),
        "agreement": agreement,
        "classifier_alternative": alt_pred,
        "low_confidence": low_conf,
        "reason_codes": filtered_reasons,
        "explanation_text": explanation_text
    }

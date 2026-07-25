"""
MODELS LOADER MODULE
====================
Loads all Stage 1 (Isolation Forest, PyTorch Autoencoder) and Stage 2 (LightGBM, SHAP Explainer)
artifacts at startup. Fails loudly if any model file is missing or corrupted.
"""

import os
import sys
import logging
import joblib
import torch

# Ensure parent directory is in sys.path to import Stage 1 and Stage 2 modules
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from stage1_baseline import Stage1Scorer, PyTorchAutoencoder, AE_BOTTLENECK_RATIO
from stage2_classification import Stage2Classifier

logger = logging.getLogger("ModelsLoader")


def load_all_models(models_dir: str = "models") -> dict:
    """
    Loads all Stage 1 & Stage 2 model artifacts from disk into memory.
    Raises RuntimeError if any critical model file fails to load.
    """
    # Check directory
    if not os.path.exists(models_dir):
        # Fall back to root models if running from backend folder
        root_models = os.path.join(parent_dir, "models")
        if os.path.exists(root_models):
            models_dir = root_models
        else:
            raise RuntimeError(f"CRITICAL STARTUP FAILURE: Models directory '{models_dir}' does not exist!")

    logger.info(f"Loading Stage 1 & Stage 2 models from '{models_dir}'...")

    # Required Stage 1 artifacts
    required_s1_files = [
        "iso_forest_global.pkl", "iso_forest_calib_global.pkl",
        "autoencoder.pt", "ae_scaler.pkl", "ae_calib.pkl"
    ]
    # Required Stage 2 artifacts
    required_s2_files = [
        "lgbm_classifier.pkl", "label_encoder.pkl"
    ]

    for fname in required_s1_files + required_s2_files:
        fpath = os.path.join(models_dir, fname)
        if not os.path.exists(fpath):
            raise RuntimeError(f"CRITICAL STARTUP FAILURE: Required model artifact '{fname}' missing from '{models_dir}'!")

    try:
        stage1_scorer = Stage1Scorer(models_dir=models_dir)
        stage2_classifier = Stage2Classifier(models_dir=models_dir)
        
        if not stage1_scorer.ae_loaded:
            raise RuntimeError("CRITICAL STARTUP FAILURE: PyTorch Autoencoder failed to load!")
        if not stage2_classifier.loaded:
            raise RuntimeError("CRITICAL STARTUP FAILURE: Stage 2 LightGBM Classifier failed to load!")

        logger.info("All Stage 1 and Stage 2 models loaded successfully into memory.")
        return {
            "stage1_scorer": stage1_scorer,
            "stage2_classifier": stage2_classifier
        }
    except Exception as e:
        logger.error(f"Model loading failed: {e}")
        raise RuntimeError(f"CRITICAL STARTUP FAILURE: Exception during model instantiation: {e}")

import joblib
import numpy as np
from pathlib import Path

MODELS_DIR  = Path("../models")
SCALERS_DIR = MODELS_DIR / "scalers"

FEATURE_COLS = ["Li", "aO", "aF", "sC", "sO", "sF", "pi", "boiling"]


def lce_to_ce(lce: float) -> float:
    """Back-transform: CE (%) = (1 - 10^(-LCE)) * 100"""
    return (1.0 - 10.0 ** (-lce)) * 100.0


def predict(features: dict) -> dict:
    """
    Predict CE for a new electrolyte formulation.

    Parameters
    ----------
    features : dict with keys Li, aO, aF, sC, sO, sF, pi, Boiling
               Values in mol per 100 g electrolyte (Boiling in °C).

    Returns
    -------
    dict with predicted CE (%) for cycle (stabilized) and Aurbach methods.

    Example
    -------
    results = predict({
        "Li": 0.267, "aO": 0.133, "aF": 0.133,
        "sC": 2.033, "sO": 0.723, "sF": 2.351,
        "pi": 0.0,   "boiling": 89.6
    })
    """
    X = np.array([[features[k] for k in FEATURE_COLS]])
    results = {}

    for tag, model_file, scaler_file in [
        ("CE_cycle_stabilized (%)",  "rf_LCEs_cycle.pkl",   "scaler_LCEs_cycle.pkl"),
        ("CE_aurbach (%)",           "rf_LCE_aurbach.pkl",  "scaler_LCE_aurbach.pkl"),
    ]:
        rf  = joblib.load(MODELS_DIR  / model_file)
        sc  = joblib.load(SCALERS_DIR / scaler_file)
        lce = float(rf.predict(sc.transform(X))[0])
        results[tag] = round(lce_to_ce(lce), 3)

    return results

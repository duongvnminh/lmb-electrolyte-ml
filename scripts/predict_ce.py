import joblib
import numpy as np
from pathlib import Path

MODELS_DIR  = Path(__file__).resolve().parent.parent / "models"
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
    features : dict with keys Li, aO, aF, sC, sO, sF, pi, boiling
               Values in mol per 100 g electrolyte (boiling in °C).

    Returns
    -------
    dict with predicted CE (%) for cycle (stabilized) and Aurbach methods.

    Example
    -------
    # M47 = LiFSI-DME-TTE (1 : 1.2 : 3 mol)
    results = predict({
        "Li": 0.100860, "aO": 0.403441, "aF": 0.201721,
        "sC": 1.997035, "sO": 0.544646, "sF": 2.420648,
        "pi": 0.0,      "boiling": 90.7796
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

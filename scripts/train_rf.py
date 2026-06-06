import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from hyperparameters import (
    FEATURE_COLS, RF_PARAMS_CYCLE, RF_PARAMS_AURBACH,
    TRAIN_TEST_SPLIT, RANDOM_STATE_SPLIT,
)

CYCLE_PATH   = Path("../data/cycle.xlsx")
AURBACH_PATH = Path("../data/aurbach.xlsx")
MODELS_DIR   = Path("../models")
SCALERS_DIR  = MODELS_DIR / "scalers"
MODELS_DIR.mkdir(exist_ok=True)
SCALERS_DIR.mkdir(exist_ok=True)


def lce_transform(ce: pd.Series) -> pd.Series:
    """LCE = -log10(1 - CE/100)"""
    return -np.log10(1.0 - ce.clip(upper=99.9999) / 100.0)


def load(path: Path, target_raw: str):
    df = pd.read_excel(path)
    df = df.dropna(subset=FEATURE_COLS + [target_raw])
    X = df[FEATURE_COLS].values.astype(float)
    y = lce_transform(df[target_raw]).values
    return train_test_split(X, y, train_size=TRAIN_TEST_SPLIT,
                            random_state=RANDOM_STATE_SPLIT)


def train(X_tr, y_tr, X_te, y_te, rf_params, tag):
    scaler = MinMaxScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    rf = RandomForestRegressor(**rf_params)
    rf.fit(X_tr_s, y_tr)

    print(f"[{tag}]  R²={r2_score(y_te, rf.predict(X_te_s)):.3f}  "
          f"MAE={mean_absolute_error(y_te, rf.predict(X_te_s)):.4f}")
    return rf, scaler


# Cycle method — initial CE
X_tr, X_te, y_tr, y_te = load(CYCLE_PATH, "CEi (%)")
rf, sc = train(X_tr, y_tr, X_te, y_te, RF_PARAMS_CYCLE, "LCEi_cycle")
joblib.dump(rf, MODELS_DIR / "rf_LCEi_cycle.pkl")
joblib.dump(sc, SCALERS_DIR / "scaler_LCEi_cycle.pkl")

# Cycle method — stabilized CE
X_tr, X_te, y_tr, y_te = load(CYCLE_PATH, "CEs (%)")
rf, sc = train(X_tr, y_tr, X_te, y_te, RF_PARAMS_CYCLE, "LCEs_cycle")
joblib.dump(rf, MODELS_DIR / "rf_LCEs_cycle.pkl")
joblib.dump(sc, SCALERS_DIR / "scaler_LCEs_cycle.pkl")

# Aurbach method — average CE
X_tr, X_te, y_tr, y_te = load(AURBACH_PATH, "CE (%)")
rf, sc = train(X_tr, y_tr, X_te, y_te, RF_PARAMS_AURBACH, "LCE_aurbach")
joblib.dump(rf, MODELS_DIR / "rf_LCE_aurbach.pkl")
joblib.dump(sc, SCALERS_DIR / "scaler_LCE_aurbach.pkl")

# Trained Models

| File | Target | n | R² (all samples) | R² (test split) |
|------|--------|---|------------------|-----------------|
| `rf_LCEi_cycle.pkl`  | Initial CE — cycle method    | 323 | 0.74 | 0.20 |
| `rf_LCEs_cycle.pkl`  | Stabilized CE — cycle method | 323 | 0.84 | 0.60 |
| `rf_LCE_aurbach.pkl` | Average CE — Aurbach method  | 317 | 0.84 | 0.47 |

R² is computed on the LCE scale. "All samples" (training + test combined) is the
value reported in the paper; the test-split value is given for reference.

Each model has a paired scaler in `scalers/` — always load them together.
`splits/` lists which dataset rows (by `label`) were used for training and testing.

The models were trained with scikit-learn 1.8.0. Other versions can load them
but will show an `InconsistentVersionWarning`.

## Loading

```python
import joblib, numpy as np

model  = joblib.load("models/rf_LCEs_cycle.pkl")
scaler = joblib.load("models/scalers/scaler_LCEs_cycle.pkl")

# features: [Li, aO, aF, sC, sO, sF, pi, boiling]
# M47 = LiFSI-DME-TTE (1 : 1.2 : 3 mol)
X = np.array([[0.100860, 0.403441, 0.201721, 1.997035, 0.544646, 2.420648, 0.0, 90.7796]])
lce = model.predict(scaler.transform(X))[0]
ce  = (1 - 10 ** (-lce)) * 100
print(f"{ce:.2f}%")   # 99.15%
```

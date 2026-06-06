# Trained Models

| File | Target | n | R² (full dataset) |
|------|--------|---|-------------------|
| `rf_LCEi_cycle.pkl`  | Initial CE — cycle method    | 323 | 0.74 |
| `rf_LCEs_cycle.pkl`  | Stabilized CE — cycle method | 323 | 0.84 |
| `rf_LCE_aurbach.pkl` | Average CE — Aurbach method  | 317 | 0.84 |

Each model has a paired scaler in `scalers/` — always load them together.

## Loading

```python
import joblib, numpy as np

model  = joblib.load("models/rf_LCEs_cycle.pkl")
scaler = joblib.load("models/scalers/scaler_LCEs_cycle.pkl")

# features: [Li, aO, aF, sC, sO, sF, pi, boiling]
X = np.array([[0.267, 0.133, 0.133, 2.033, 0.723, 2.351, 0.0, 89.6]])
lce = model.predict(scaler.transform(X))[0]
ce  = (1 - 10 ** (-lce)) * 100
print(f"{ce:.2f}%")
```

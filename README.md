# Leveraging Data-Driven and Fundamental Insights for Electrolyte Innovation in Lithium Metal Batteries

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)

> Minh Van Duong, Mitchell Kaiser, Xia Cao, Trung Thien Nguyen, Au Nguyen, Phung My Loan Le, Jun Liu
> *Advanced Materials*, 2026, 0, e74635, https://doi.org/10.1002/adma.74635

![ML Workflow](docs/workflow.png)
![Solvation Structure](docs/solvation_structure.png)

---

## Repository Structure

```
lmb-electrolyte-ml/
├── data/
│   ├── cycle.xlsx           # CE dataset — cycle method (323 formulations)
│   ├── aurbach.xlsx         # CE dataset — Aurbach method (317 formulations)
│   ├── compounds.xlsx       # Chemical info for 126 molecules
│   └── sources.xlsx         # References and column notation
├── models/
│   ├── rf_LCEi_cycle.pkl
│   ├── rf_LCEs_cycle.pkl
│   ├── rf_LCE_aurbach.pkl
│   ├── scalers/
│   │   ├── scaler_LCEi_cycle.pkl
│   │   ├── scaler_LCEs_cycle.pkl
│   │   └── scaler_LCE_aurbach.pkl
│   └── splits/              # Train/test row labels for each model
├── scripts/
│   ├── hyperparameters.py
│   ├── train_rf.py
│   ├── predict_ce.py
│   └── featurize_example.py # Formulation -> 8 features
├── docs/
│   ├── feature_calculation.md
│   ├── KNOWN_ISSUES.md
│   ├── workflow.png
│   └── solvation_structure.png
├── requirements.txt
└── LICENSE
```

---

## Dataset

| File | Description |
|------|-------------|
| `data/cycle.xlsx` | CE measured with the cycle method — CEᵢ (initial) and CEₛ (stabilized) |
| `data/aurbach.xlsx` | CE measured with the modified Aurbach method — average CE |
| `data/compounds.xlsx` | Chemical information for all 126 molecules (MW, boiling point, SMILES, etc.) |
| `data/sources.xlsx` | References and column notation |

### Features

All features are computed per 100 g of electrolyte (total mass normalized).

| Feature | Description |
|---------|-------------|
| `Li` | Moles of Li⁺ |
| `aO` | Moles of O in anion salt |
| `aF` | Moles of F in anion salt |
| `sC` | Moles of C in liquid components |
| `sO` | Moles of O in liquid components |
| `sF` | Moles of F in liquid components |
| `pi` | Moles of π bonds in liquid components |
| `boiling` | Mole-weighted geometric mean boiling point of liquid components (°C) |

CE values are log-transformed before training: `LCE = -log₁₀(1 − CE/100)`

The full calculation (concentration conversion, normalization, feature formulas and
worked examples for M47 and S45) is in [docs/feature_calculation.md](docs/feature_calculation.md),
and `scripts/featurize_example.py` implements it. Known inconsistencies in the data
files are listed in [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md).

---

## Installation

```bash
pip install -r requirements.txt
```

The saved models were trained with scikit-learn 1.8.0 (pinned in `requirements.txt`).

---

## Training

```bash
cd scripts
python train_rf.py
```

Trains three RF models and saves them to `models/`. The data are split randomly 80/20
(`random_state = 7`). R² and MAE are printed on the LCE scale for all samples
(training + test combined, as reported in the paper) and for the test split only.
The train/test row labels are saved to `models/splits/`.

| Model file | Target |
|------------|--------|
| `rf_LCEi_cycle.pkl` | Initial CE (cycle method) |
| `rf_LCEs_cycle.pkl` | Stabilized CE (cycle method) |
| `rf_LCE_aurbach.pkl` | Average CE (Aurbach method) |

---

## Prediction

Run from the repository root:

```python
from scripts.predict_ce import predict

# M47 = LiFSI-DME-TTE (1 : 1.2 : 3 mol)
results = predict({
    "Li": 0.100860, "aO": 0.403441, "aF": 0.201721,
    "sC": 1.997035, "sO": 0.544646, "sF": 2.420648,
    "pi": 0.0,      "boiling": 90.7796
})
# {"CE_cycle_stabilized (%)": 99.145, "CE_aurbach (%)": 99.487}
```

---

## Citation

```bibtex
@article{duong2026electrolyte,
  title   = {Leveraging Data-Driven and Fundamental Insights for Electrolyte Innovation in Lithium Metal Batteries},
  author  = {Van Duong, Minh and Kaiser, Mitchell and Cao, Xia and Nguyen, Trung Thien and Nguyen, Au and Le, Phung My Loan and Liu, Jun},
  journal = {Advanced Materials},
  volume  = {0},
  pages   = {e74635},
  year    = {2026},
  doi     = {10.1002/adma.74635},
  url     = {https://doi.org/10.1002/adma.74635}
}
```

---

## License

MIT — see [LICENSE](LICENSE).

# Leveraging Data-Driven and Fundamental Insights for Electrolyte Innovation in Lithium Metal Batteries

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)

> Minh Van Duong, Mitchell Kaiser, Xia Cao, Trung Thien Nguyen, Au Nguyen, Phung My Loan Le, Jun Liu
> *Advanced Materials*, 2026, 0, e74635, https://doi.org/10.1002/adma.74635

![ML Workflow](docs/workflow.png)
![Solvation Structure](docs/solvation_structure.png)

---

## Contents

- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Feature Calculation](#feature-calculation)
- [CE Labels](#ce-labels)
- [Installation](#installation)
- [Training and Evaluation](#training-and-evaluation)
- [Prediction](#prediction)
- [Known Issues](#known-issues)
- [Citation](#citation)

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

---

## Feature Calculation

`scripts/featurize_example.py` implements the steps below and reproduces the worked examples.

| Symbol | Meaning |
|--------|---------|
| *i* | any component |
| *s* | salt components |
| *j* | non-salt components (solvents, diluents, liquid additives) |
| MW | molar mass (g/mol) |
| ρ | pure-component density (g/mL) |
| T<sub>b</sub> | normal boiling point (°C) |

All MW, ρ, T<sub>b</sub> and atom counts are taken from `data/compounds.xlsx`.
Table S5 and Figure S33 in the published SI correspond to Table S3 and Figure S22 in the manuscript-stage SI.

### 1. Moles before normalization, m<sub>i</sub>

**Molarity** *c* (mol of salt per 1 L of **solvent**, not per 1 L of solution), for a solvent blend with volume fractions φ<sub>j</sub>:

```
m_salt = c
m_j    = 1000·φ_j·ρ_j / MW_j
```

**Molality** *b* (mol of salt per 1 kg of solvent), for a solvent blend with mass fractions w<sub>j</sub>:

```
m_salt = b
m_j    = 1000·w_j / MW_j
```

**Molar ratio** (e.g. LiFSI-DME-TTE 1 : 1.2 : 3): m<sub>i</sub> = ratio value of component *i*.

Salt additives given in M (e.g. "+ 0.2 M LiNO3") are treated like any other salt. No solution density is needed.

### 2. Normalization to 100 g of electrolyte

```
M_base = Σ_i m_i·MW_i
```

Additives given in wt% (a<sub>k</sub> = wt% of additive *k*, based on the final total mass):

```
n_k = a_k / MW_k
κ   = (100 − Σ_k a_k) / M_base
```

No wt% additives: κ = 100 / M<sub>base</sub>

```
n_i = κ·m_i        (mol per 100 g of complete electrolyte)
```

Example: 1 M LiFSI + DMC → M<sub>base</sub> = 187.08 + 1070 = 1257.08 g, Li = 100 / 1257.08 = 0.0795.

### 3. Features

```
Li = Σ_s n_s                 (all salt components)
aO = Σ_s O_s·n_s             (O of salt anions, e.g. LiNO3, LiBOB, LiDFP)
aF = Σ_s F_s·n_s             (F of salt anions, e.g. LiPF6, LiFSI)
sC = Σ_j C_j·n_j
sO = Σ_j O_j·n_j
sF = Σ_j F_j·n_j
pi = Σ_j π_j·n_j
```

π<sub>j</sub> = number of π bonds per molecule. Each C=O, S=O, P=O and C=C counts as 1 (e.g. sulfolane = 2), and an aromatic ring counts as 3 (Kekulé).

```
x_j     = n_j / Σ_j n_j          (mole fraction among non-salt components only;
                                  salts excluded, liquid additives included)
boiling = Π_j (T_b,j)^(x_j) = exp( Σ_j x_j·ln T_b,j )      (T_b in °C)
```

Missing values: a missing atom count is treated as 0. A component with a missing T<sub>b</sub> is skipped in the boiling product.

The molar-ratio values in Table S5 (total moles including salt = 1) are only for an easy-to-read comparison of the in-house electrolytes. They are **not** model inputs. Boiling is identical on both bases.

### 4. Worked examples

| Component | MW | T<sub>b</sub> (°C) | C | O | F |
|-----------|----|-------|---|---|---|
| LiFSI | 187.08 | – | – | 4 | 2 |
| DME | 90.12 | 85 | 4 | 2 | 0 |
| TEEME (C5H9F3O2) | 158.12 | 112 | 5 | 2 | 3 |
| TTE | 232.082 | 93.2 | 5 | 1 | 8 |

**M47 = LiFSI-DME-TTE (1 : 1.2 : 3 mol)**

```
M_base  = 1·187.08 + 1.2·90.12 + 3·232.082 = 991.47 g
κ       = 100 / 991.47 = 0.100860
Li      = κ·1                    = 0.100860
aO      = κ·(4·1)                = 0.403441
aF      = κ·(2·1)                = 0.201721
sC      = κ·(4·1.2 + 5·3)        = 1.997035
sO      = κ·(2·1.2 + 1·3)        = 0.544646
sF      = κ·(0·1.2 + 8·3)        = 2.420648
pi      = 0
boiling = 85^(1.2/4.2) · 93.2^(3/4.2) = 90.7796
```

These values match Aurbach rows 74, 133 and 180.

**S45 = LiFSI-TEEME-TTE (1 : 1.3 : 3 mol)**

```
M_base  = 1·187.08 + 1.3·158.12 + 3·232.082 = 1088.882 g
κ       = 100 / 1088.882 = 0.091837
Li      = κ·1                    = 0.091837
aO      = κ·(4·1)                = 0.367349
aF      = κ·(2·1)                = 0.183675
sC      = κ·(5·1.3 + 5·3)        = 1.974502
sO      = κ·(2·1.3 + 1·3)        = 0.514289
sF      = κ·(3·1.3 + 8·3)        = 2.562261
pi      = 0
boiling = 112^(1.3/4.3) · 93.2^(3/4.3) = 98.5240
```

The predictions for these two electrolytes are shown under [Prediction](#prediction).

---

## CE Labels

**Aurbach method:** the average CE reported by the source,

```
CE = (n·Qc + Qs) / (n·Qc + QT)
```

**Cycle method:** CE<sub>i</sub> and CE<sub>s</sub> were extracted manually from the source's CE-vs-cycle plot with WebPlotDigitizer (SI Figure S2). CE<sub>s</sub> is read from a horizontal line drawn where CE has stabilized. No fixed cycle interval or numerical averaging was used.

**Log transform** (applied before training):

```
LCE = −log10(1 − CE/100)
CE  = 100·(1 − 10^(−LCE))
```

The same transform gives LCE<sub>i</sub> and LCE<sub>s</sub>.

**Source tracking:** the `ref` column (see `data/sources.xlsx`), plus capacity, electrolyte volume, temperature and conductivity where available. Figure/table locators and replicate counts were not recorded.

---

## Installation

```bash
pip install -r requirements.txt
```

The saved models were trained with scikit-learn 1.8.0 (pinned in `requirements.txt`).
RDKit is only needed for `scripts/featurize_example.py`.

---

## Training and Evaluation

```bash
cd scripts
python train_rf.py
```

Trains three RF models and saves them to `models/`:

| Model file | Target |
|------------|--------|
| `rf_LCEi_cycle.pkl` | Initial CE (cycle method) |
| `rf_LCEs_cycle.pkl` | Stabilized CE (cycle method) |
| `rf_LCE_aurbach.pkl` | Average CE (Aurbach method) |

`RandomForestRegressor` with `criterion = absolute_error`, `min_samples_leaf = 1`, `random_state = 7`:

| Model | n_estimators | max_depth |
|-------|--------------|-----------|
| Cycle (LCE<sub>i</sub>, LCE<sub>s</sub>) | 100 | 20 |
| Aurbach (LCE) | 120 | 14 |

- **Split:** random 80/20 (`train_test_split`, `random_state = 7`). No filtering or deduplication was applied. The row labels in each split are saved to `models/splits/`.
- **Scaling:** x' = (x − x<sub>min</sub>) / (x<sub>max</sub> − x<sub>min</sub>), with min/max from the training split.
- **Metrics** on the log scale (y = LCE<sub>i</sub>, LCE<sub>s</sub> or LCE), over all *N* samples (training + test combined), as reported in the paper:

```
R²  = 1 − Σ(y − ŷ)² / Σ(y − ȳ)²
MAE = (1/N)·Σ|y − ŷ|
```

`train_rf.py` prints both the all-sample metrics and the test-split metrics:

| Target | R² all samples (as reported) | Test split only (for reference) |
|--------|------------------------------|---------------------------------|
| LCE<sub>i</sub> (cycle) | 0.74 | R² ≈ 0.20, MAE ≈ 0.31 |
| LCE<sub>s</sub> (cycle) | 0.84 | R² ≈ 0.60, MAE ≈ 0.27 |
| LCE (Aurbach) | 0.84 | R² ≈ 0.47, MAE ≈ 0.26 |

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

`predict` applies each model with its paired scaler and back-transforms LCE to CE:

```
LCE_pred = model.predict( scaler.transform(X) )      X = [Li, aO, aF, sC, sO, sF, pi, boiling]
CE_pred  = 100·(1 − 10^(−LCE_pred))
```

With the released Aurbach model, M47 gives 99.49 % and S45 gives 99.47 %. M47 is in the training data (three sources), so its value is not an out-of-sample prediction. S45 is not in the dataset.

---

## Known Issues

The data files are kept exactly as used to train the released models and produce the
figures in the paper, so the issues below are documented here rather than corrected.
Correcting them would change the models and their results.

### cycle.xlsx and aurbach.xlsx

**Concentration basis.** These rows do not reproduce with steps 1–2 of the
[Feature Calculation](#feature-calculation); they were likely computed from a
molar ratio or another basis given in the source:

- cycle labels 3, 4, 78, 87, 88, 142, 149, 195–197, 312
- Aurbach labels 31, 40, 42, 43, 46, 47

**pi (π-bond count).**

- Nitrile C≡N is counted as 0.
- VC is counted as 1 (should be 2: one C=O and one C=C).
- Cycle label 126 (GBL) uses 2 per molecule (should be 1).
- Cycle label 99 (EMC) uses 0 (should be 1).

**Li.** Aurbach labels 158–161 count only the LiNO3; the LiPF6 is missing.

**Duplicates.** 28 cycle rows and 15 Aurbach rows share an identical feature vector with
another row. Because the split is random, near-duplicates can fall in both the training
and the test sets. In particular, M47 appears three times (Aurbach labels 74, 133, 180).

### compounds.xlsx

- `MP` is methyl propionate; in the paper, MP refers to 1-methoxypropane.
- In-house molecules (TEEME, MTPE, MPPE, MTEE, PTEE, DMPPE, …) are not listed.
- T<sub>b</sub> is missing for FDMH.
- The formula labels of `13_FB` and `14_FB` are wrong.
- The `cyclic` flag is wrong for n-hexane, MeTHF, MDOL, DFEC and EC.
- The ETE formula is wrong.
- The T<sub>b</sub> values of DMDC and BTP appear to be reduced-pressure values.
- In the salt block (below the `Salt` row), SMILES are stored in the `cyclic` column.
- Where `compounds.xlsx` and SI Table 2 differ (e.g. DME 85 vs 83 °C, TTE 93.2 vs 92 °C),
  `compounds.xlsx` holds the values actually used.

### Main text vs SI

- The temperature range in the main text (20–30 °C) differs from the selection checklist
  in SI Table S2 (21.5–30 °C). Table S2 is the checklist that was applied.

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

# Known issues in the public data files

The data files are kept exactly as used to train the released models and produce the
figures in the paper, so the issues below are documented here rather than corrected.
Correcting them would change the models and their results.

## cycle.xlsx and aurbach.xlsx

**Concentration basis.** These rows do not reproduce with Sections 1–2 of
[feature_calculation.md](feature_calculation.md); they were likely computed from a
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

## compounds.xlsx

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

## Main text vs SI

- The temperature range in the main text (20–30 °C) differs from the selection checklist
  in SI Table S2 (21.5–30 °C). Table S2 is the checklist that was applied.

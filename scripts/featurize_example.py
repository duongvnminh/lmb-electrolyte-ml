"""
Compute the 8 model features (Li, aO, aF, sC, sO, sF, pi, boiling) for an
electrolyte formulation, following the Feature Calculation section of README.md.

All features are in mol per 100 g of complete electrolyte; boiling is in °C.
Atom counts, MW, density and boiling points come from data/compounds.xlsx.

Run from the repository root:
    python scripts/featurize_example.py
"""
import math
from pathlib import Path

import pandas as pd
from rdkit import Chem

COMPOUNDS_PATH = Path(__file__).resolve().parent.parent / "data" / "compounds.xlsx"
FEATURE_COLS = ["Li", "aO", "aF", "sC", "sO", "sF", "pi", "boiling"]

# Pi bonds per triple bond. Each C=O, S=O, P=O and C=C counts as 1 and an
# aromatic ring as 3 (Kekulé). Note that the released datasets count nitrile
# C≡N as 0 (see Known Issues in README.md); set this to 0 to match them.
TRIPLE_BOND_PI = 2


def _num(v):
    return 0.0 if pd.isna(v) else float(v)


def load_compounds(path=COMPOUNDS_PATH):
    """Return {abbreviation: properties} for liquids and salts in compounds.xlsx."""
    df = pd.read_excel(path)
    out, in_salts = {}, False
    for _, r in df.iterrows():
        name = str(r["Liquid"]).strip()
        if name == "Salt":          # header row separating liquids from salts
            in_salts = True
            continue
        key = name.split()[0]
        out[key] = {
            "is_salt": in_salts,
            "C": _num(r["C"]), "O": _num(r["O"]), "F": _num(r["F"]),
            "Li": _num(r["Li"]),
            "MW": float(r["MW"]),
            "density": None if in_salts or pd.isna(r["density (g/mL)"]) else float(r["density (g/mL)"]),
            "boiling": None if in_salts or pd.isna(r["Boiling"]) else float(r["Boiling"]),
            # in the salt block, SMILES are stored in the 'cyclic' column
            "smiles": str(r["cyclic"] if in_salts else r["SMILES"]),
        }
    return out


def pi_bonds(smiles):
    mol = Chem.MolFromSmiles(smiles)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    n = 0
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE:
            n += 1
        elif b.GetBondType() == Chem.BondType.TRIPLE:
            n += TRIPLE_BOND_PI
    return n


def featurize(components, basis, solvent_fractions="volume", additives_wt=None,
              compounds=None):
    """
    components : dict {abbreviation: amount}
        basis "molarity": salts in mol per L of SOLVENT, solvents as fractions
                          of the solvent blend (volume or mass, see below)
        basis "molality": salts in mol per kg of solvent, solvents as fractions
        basis "ratio":    every component as a molar ratio (e.g. 1 : 1.2 : 3)
    solvent_fractions : "volume" or "mass" (used for molarity / molality)
    additives_wt : dict {abbreviation: wt%} based on the final total mass
    compounds : properties dict; defaults to load_compounds()
    """
    db = compounds or load_compounds()
    additives_wt = additives_wt or {}

    salts = {k: v for k, v in components.items() if db[k]["is_salt"]}
    solv = {k: v for k, v in components.items() if not db[k]["is_salt"]}

    # 1. moles before normalization
    m = {}
    if basis == "ratio":
        m = dict(components)
    elif basis in ("molarity", "molality"):
        tot = sum(solv.values())
        frac = {k: v / tot for k, v in solv.items()}
        if basis == "molarity":
            if solvent_fractions == "volume":          # 1000 mL of solvent blend
                mass = {k: 1000 * f * db[k]["density"] for k, f in frac.items()}
            else:                                      # mass fractions -> 1000 mL
                total_mass = 1000 / sum(f / db[k]["density"] for k, f in frac.items())
                mass = {k: f * total_mass for k, f in frac.items()}
        else:                                          # 1000 g of solvent blend
            if solvent_fractions == "volume":
                vol_mass = {k: f * db[k]["density"] for k, f in frac.items()}
                s = sum(vol_mass.values())
                mass = {k: 1000 * v / s for k, v in vol_mass.items()}
            else:
                mass = {k: 1000 * f for k, f in frac.items()}
        m.update({k: mass[k] / db[k]["MW"] for k in solv})
        m.update(salts)
    else:
        raise ValueError("basis must be 'molarity', 'molality' or 'ratio'")

    # 2. normalization to 100 g of complete electrolyte
    m_base = sum(n * db[k]["MW"] for k, n in m.items())
    kappa = (100 - sum(additives_wt.values())) / m_base
    n = {k: kappa * v for k, v in m.items()}
    for k, wt in additives_wt.items():
        n[k] = n.get(k, 0.0) + wt / db[k]["MW"]

    # 3. features
    f = dict.fromkeys(FEATURE_COLS[:-1], 0.0)
    nonsalt = {}
    for k, nk in n.items():
        c = db[k]
        if c["is_salt"]:
            f["Li"] += c["Li"] * nk
            f["aO"] += c["O"] * nk
            f["aF"] += c["F"] * nk
        else:
            f["sC"] += c["C"] * nk
            f["sO"] += c["O"] * nk
            f["sF"] += c["F"] * nk
            f["pi"] += pi_bonds(c["smiles"]) * nk
            nonsalt[k] = nk

    # mole fractions among non-salt components; components without T_b are skipped
    tot = sum(nonsalt.values())
    f["boiling"] = math.exp(sum(
        (nk / tot) * math.log(db[k]["boiling"])
        for k, nk in nonsalt.items() if db[k]["boiling"] is not None
    ))
    return f


if __name__ == "__main__":
    db = load_compounds()
    # TEEME (CF3CH2OCH2CH2OCH3) is an in-house solvent not yet listed in compounds.xlsx
    db["TEEME"] = {"is_salt": False, "C": 5, "O": 2, "F": 3, "Li": 0, "MW": 158.12,
                   "density": None, "boiling": 112.0, "smiles": "COCCOCC(F)(F)F"}

    examples = {
        "1 M LiFSI + DMC (cycle label 1)":
            featurize({"LiFSI": 1.0, "DMC": 1.0}, "molarity", compounds=db),
        "1 M LiFSI + DME (cycle label 2)":
            featurize({"LiFSI": 1.0, "DME": 1.0}, "molarity", compounds=db),
        "M47 = LiFSI-DME-TTE 1:1.2:3":
            featurize({"LiFSI": 1.0, "DME": 1.2, "TTE": 3.0}, "ratio", compounds=db),
        "S45 = LiFSI-TEEME-TTE 1:1.3:3":
            featurize({"LiFSI": 1.0, "TEEME": 1.3, "TTE": 3.0}, "ratio", compounds=db),
    }
    for name, feats in examples.items():
        print(name)
        print("   " + "  ".join(f"{k}={v:.6g}" for k, v in feats.items()))

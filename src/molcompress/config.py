"""Q-PREP configuration: canonical features, units and experiment constants.

The modelling frame deliberately uses one fixed 11-descriptor set.  Units are
kept in native QM9 units except the electronic block (HOMO/LUMO/GAP) and ZPVE,
which are converted to eV so that the HOMO-LUMO identity and the anomaly
threshold are expressed in a single physical unit.  The conversion is recorded
in ``UNITS`` and in every results table.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results_revised"

HARTREE_TO_EV = 27.211386245988
T_REF = 298.15  # K, QM9 reference temperature

# The 11 descriptors used by the model, in the order consumed by the network.
FEATURES: List[str] = [
    "A", "B", "C", "alpha", "homo", "lumo", "gap", "r2", "zpve", "cv", "u0",
]

# Columns in data/qm9_with_smiles.csv that supply those features.  The loader
# renames the eV-converted electronic columns back to the canonical names.
SOURCE_COLUMNS: Dict[str, str] = {
    "A": "A",
    "B": "B",
    "C": "C",
    "alpha": "alpha",
    "homo": "homo_ev",
    "lumo": "lumo_ev",
    "gap": "gap_ev",
    "r2": "r2",
    "zpve": "zpve_ev",
    "cv": "cv",
    "u0": "u0",
}

# Native physical units of the modelling features, with the conversion note.
UNITS: Dict[str, str] = {
    "A": "GHz",
    "B": "GHz",
    "C": "GHz",
    "alpha": "Bohr^3",
    "homo": "eV",
    "lumo": "eV",
    "gap": "eV",
    "r2": "Bohr^2",
    "zpve": "eV",
    "cv": "cal mol^-1 K^-1",
    "u0": "Hartree",
}

# Long descriptions used by the dashboard / paper table.
FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "A": "Rotational constant A (GHz)",
    "B": "Rotational constant B (GHz)",
    "C": "Rotational constant C (GHz)",
    "alpha": "Isotropic polarizability (Bohr^3)",
    "homo": "HOMO energy (eV; converted from Hartree)",
    "lumo": "LUMO energy (eV; converted from Hartree)",
    "gap": "HOMO-LUMO gap (eV; converted from Hartree)",
    "r2": "Electronic spatial extent (Bohr^2)",
    "zpve": "Zero-point vibrational energy (eV; converted from Hartree)",
    "cv": "Heat capacity at 298.15 K (cal mol^-1 K^-1)",
    "u0": "Internal energy at 0 K (Hartree)",
}

# Features whose values can cross zero: ordinary MAPE is undefined/unstable.
SIGNED_FEATURES = {"homo", "lumo", "u0"}

FEATURE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(FEATURES)}

LAMBDAS = [0.0, 0.1, 1.0, 5.0, 20.0]
ABLATIONS = ["recon_only", "recon+gap", "recon+thermo", "all"]
DEFAULT_LAMBDA = 5.0
SEEDS = [0, 1, 2, 3, 4]
SPLIT_SEED = 42
FRACTIONS = (0.70, 0.15, 0.15)
STABILITY_GAP_EV = 2.0
ANOMALY_THRESHOLD_TPR = 0.95

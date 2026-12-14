"""Build the canonical Q-PREP modelling table from the QM9 release.

Inputs (downloaded by ``scripts/fetch_data.py``):
    data/gdb9.sdf.csv          -- 133,885 rows of QM9 properties (DeepChem mirror)
    data/gdb9.sdf              -- QM9 geometries (used only to recover SMILES)
    data/uncharacterized.txt   -- the canonical 3,054 QM9 geometry-check failures

Output:
    data/qm9_with_smiles.csv   -- properties + canonical SMILES + flags + entropy

The 3,054 uncharacterised molecules are *flagged and excluded from modelling*.
They are retained in the CSV so the audit trail is explicit.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from molcompress.physics import entropy_ha_per_k, entropy_j_mol_k  # noqa: E402

RDLogger.DisableLog("rdApp.*")

DATA = ROOT / "data"

HARTREE_TO_EV = 27.211386245988
T_REF = 298.15


def read_uncharacterized(path: Path) -> set[int]:
    ids: set[int] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^\s*(\d+)\s+", line)
        if m:
            ids.add(int(m.group(1)))
    return ids


def main() -> None:
    props = pd.read_csv(DATA / "gdb9.sdf.csv")
    props["gdb_index"] = props["mol_id"].str.replace("gdb_", "", regex=False).astype(int)
    props = props.sort_values("gdb_index").reset_index(drop=True)
    print(f"properties: {len(props):,} rows")

    print("parsing SMILES from gdb9.sdf ...")
    suppl = Chem.SDMolSupplier(str(DATA / "gdb9.sdf"), sanitize=True, removeHs=False)
    smiles = []
    for i, mol in enumerate(suppl):
        if mol is None:
            smiles.append(None)
        else:
            try:
                smiles.append(Chem.MolToSmiles(mol, canonical=True))
            except Exception:
                smiles.append(None)
        if (i + 1) % 20000 == 0:
            print(f"  parsed {i + 1:,}")
    if len(smiles) != len(props):
        raise RuntimeError(f"SDF/CSV length mismatch: {len(smiles)} vs {len(props)}")
    props["smiles"] = smiles

    bad = read_uncharacterized(DATA / "uncharacterized.txt")
    props["uncharacterized"] = props["gdb_index"].isin(bad)
    props["smiles_missing"] = props["smiles"].isna()

    # Entropy is NOT one of the 11 model inputs.  It is reconstructed from the
    # QM9 thermochemical columns as S = (H_298 - G_298) / 298.15 K.  This is the
    # non-definitional target used by the optional entropy head (see
    # src/molcompress/physics.py).
    props["s_entropy_ha_per_k"] = entropy_ha_per_k(props["h298"], props["g298"])
    props["s_entropy_j_mol_k"] = entropy_j_mol_k(props["h298"], props["g298"])

    # Native QM9 units are retained in *_native columns; the modelling frame
    # uses eV for the electronic block and for ZPVE (as in the manuscript).
    for col in ("homo", "lumo", "gap"):
        props[f"{col}_ev"] = props[col] * HARTREE_TO_EV
    props["zpve_ev"] = props["zpve"] * HARTREE_TO_EV

    out = props[
        [
            "gdb_index", "mol_id", "smiles", "uncharacterized", "smiles_missing",
            "A", "B", "C", "alpha", "homo", "lumo", "gap", "r2", "zpve", "cv", "u0",
            "homo_ev", "lumo_ev", "gap_ev", "zpve_ev",
            "h298", "g298", "s_entropy_ha_per_k", "s_entropy_j_mol_k",
        ]
    ].copy()
    out.to_csv(DATA / "qm9_with_smiles.csv", index=False)

    print(f"saved {len(out):,} rows -> data/qm9_with_smiles.csv")
    print(f"uncharacterized flagged: {int(out['uncharacterized'].sum()):,}")
    print(f"missing SMILES:           {int(out['smiles_missing'].sum()):,}")
    print(f"modelling rows:           {int((~out['uncharacterized'] & ~out['smiles_missing']).sum()):,}")
    print(out[["A", "B", "C", "alpha", "homo_ev", "lumo_ev", "gap_ev", "r2", "zpve_ev", "cv", "u0"]].describe().T)


if __name__ == "__main__":
    main()

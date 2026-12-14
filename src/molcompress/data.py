"""Data integrity, canonical feature table, and leakage-free split utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from .config import (
    DATA_DIR,
    FEATURES,
    FEATURE_DESCRIPTIONS,
    FEATURE_INDEX,
    FRACTIONS,
    RESULTS_DIR,
    SIGNED_FEATURES,
    SOURCE_COLUMNS,
    SPLIT_SEED,
    UNITS,
)

RDLogger.DisableLog("rdApp.*")


# --------------------------------------------------------------------------- #
# Feature documentation
# --------------------------------------------------------------------------- #
def feature_table() -> pd.DataFrame:
    """The 11 descriptors, native units and conversion notes."""
    rows = []
    for name in FEATURES:
        note = ""
        if name in {"homo", "lumo", "gap", "zpve"}:
            note = "converted from Hartree by 27.211386245988 eV/Hartree"
        rows.append(
            {
                "feature": name,
                "description": FEATURE_DESCRIPTIONS[name],
                "unit": UNITS[name],
                "signed_or_near_zero": name in SIGNED_FEATURES,
                "conversion": note,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Dataset loading / audit
# --------------------------------------------------------------------------- #
def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the QM9-derived modelling table.

    Two exclusions are applied and logged, not silently dropped:

    * 3,054 canonical uncharacterised molecules (Corina/B3LYP geometry
      disagreement);
    * 1,819 molecules whose SDF record cannot be sanitised by RDKit and for
      which no canonical SMILES exists (96 of these overlap the uncharacterised
      set).

    The remainder is the 129,012-molecule modelling set used everywhere.
    """
    path = Path(path) if path is not None else DATA_DIR / "qm9_with_smiles.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/fetch_data.py` then "
            "`python scripts/build_dataset.py`."
        )
    df = pd.read_csv(path)
    keep = ~df["uncharacterized"].astype(bool) & ~df["smiles_missing"].astype(bool)
    df = df.loc[keep].copy()
    for canonical, source in SOURCE_COLUMNS.items():
        df[canonical] = df[source].astype(float)
    df["s_entropy_ha_per_k"] = df["s_entropy_ha_per_k"].astype(float)
    df["s_entropy_j_mol_k"] = df["s_entropy_j_mol_k"].astype(float)
    df = df.reset_index(drop=True)
    return df


def dataset_audit(df: pd.DataFrame, raw_path: str | Path | None = None) -> Dict:
    """Counts needed for the reproducibility section of the paper."""
    raw_path = Path(raw_path) if raw_path is not None else DATA_DIR / "qm9_with_smiles.csv"
    raw = pd.read_csv(raw_path, usecols=["uncharacterized", "smiles_missing"])
    unch = raw["uncharacterized"].astype(bool)
    miss = raw["smiles_missing"].astype(bool)
    unparsable_only = int((~unch & miss).sum())
    out = {
        "raw_qm9_rows": int(len(raw)),
        "uncharacterized_removed": int(unch.sum()),
        "unparsable_smiles_removed": unparsable_only,
        "overlap_uncharacterized_and_unparsable": int((unch & miss).sum()),
        "modelling_rows": int(len(df)),
        "n_features": len(FEATURES),
        "features": list(FEATURES),
        "units": dict(UNITS),
        "non_definitional_constraint": (
            "S=(H298-G298)/298.15 K from independent QM9 columns; predicted from "
            "the 3D latent (never an input). HOMO-LUMO identity enforced in eV."
        ),
    }
    return out


# --------------------------------------------------------------------------- #
# Bemis-Murcko scaffolds
# --------------------------------------------------------------------------- #
def _murcko(smiles: object, gdb_index: int) -> Tuple[str, str]:
    """Return (scaffold, grouping_key).

    Acyclic molecules (empty Murcko scaffold) and SDF rows that RDKit cannot
    sanitise get a unique grouping key.  This keeps them in the experiment
    without forcing thousands of unrelated molecules into one split.
    """
    if not isinstance(smiles, str) or not smiles:
        return "", f"UNPARSED::{gdb_index}"
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "", f"UNPARSED::{gdb_index}"
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return "", f"UNPARSED::{gdb_index}"
    if not scaffold:
        return "", f"ACYCLIC::{gdb_index}"
    return scaffold, scaffold


def attach_scaffolds(df: pd.DataFrame, cache_path: str | Path | None = None) -> pd.DataFrame:
    """Compute and cache Bemis-Murcko scaffold labels for the modelling rows."""
    cache_path = Path(cache_path) if cache_path is not None else DATA_DIR / "scaffolds.csv"
    df = df.copy()
    if cache_path.is_file():
        # Empty Murcko scaffolds (acyclic molecules) must stay as empty strings;
        # default NA parsing would turn them into NaN and force a recompute.
        cache = pd.read_csv(cache_path, keep_default_na=False)
        if "gdb_index" in cache.columns:
            merged = df.merge(
                cache[["gdb_index", "scaffold", "scaffold_group"]],
                on="gdb_index",
                how="left",
            )
            if len(merged) == len(df) and merged["scaffold_group"].notna().all():
                merged["scaffold"] = merged["scaffold"].fillna("")
                return merged
    print(f"computing Bemis-Murcko scaffolds for {len(df):,} molecules ...")
    scaffolds, groups = [], []
    for i, row in enumerate(df.itertuples(index=False)):
        s, g = _murcko(getattr(row, "smiles"), int(getattr(row, "gdb_index")))
        scaffolds.append(s)
        groups.append(g)
        if (i + 1) % 20000 == 0:
            print(f"  {i + 1:,}")
    df["scaffold"] = scaffolds
    df["scaffold_group"] = groups
    df[["gdb_index", "smiles", "scaffold", "scaffold_group"]].to_csv(cache_path, index=False)
    return df


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def _random_indices(n: int, seed: int = SPLIT_SEED) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train = int(round(FRACTIONS[0] * n))
    n_val = int(round(FRACTIONS[1] * n))
    return {
        "train": np.sort(perm[:n_train]),
        "val": np.sort(perm[n_train : n_train + n_val]),
        "test": np.sort(perm[n_train + n_val :]),
    }


def _scaffold_indices(
    groups: np.ndarray, seed: int = SPLIT_SEED
) -> Dict[str, np.ndarray]:
    n = len(groups)
    idx = np.arange(n)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=FRACTIONS[1] + FRACTIONS[2], random_state=seed)
    train, rest = next(gss1.split(idx, groups=groups))
    # Split the held-out 30% in half with a second grouped split.
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1)
    val_rel, test_rel = next(gss2.split(rest, groups=groups[rest]))
    val, test = rest[val_rel], rest[test_rel]
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def make_splits(
    df: pd.DataFrame,
    split_name: str,
    out_dir: str | Path | None = None,
    seed: int = SPLIT_SEED,
) -> Dict[str, np.ndarray]:
    """Create a 70/15/15 random or Bemis-Murcko scaffold split.

    The split is saved as .npz plus a human-readable JSON summary.  The
    scaffold split never shares a Murcko group across partitions.
    """
    if split_name not in {"random", "scaffold"}:
        raise ValueError("split_name must be 'random' or 'scaffold'")
    if split_name == "random":
        splits = _random_indices(len(df), seed=seed)
    else:
        if "scaffold_group" not in df.columns:
            raise ValueError("attach_scaffolds() must be called before a scaffold split")
        splits = _scaffold_indices(df["scaffold_group"].astype(str).to_numpy(), seed=seed)

    # Hard leakage checks.
    sets = [set(splits[k].tolist()) for k in ("train", "val", "test")]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    if split_name == "scaffold":
        g = df["scaffold_group"].astype(str).to_numpy()
        assert not (set(g[splits["train"]]) & set(g[splits["val"]]))
        assert not (set(g[splits["train"]]) & set(g[splits["test"]]))
        assert not (set(g[splits["val"]]) & set(g[splits["test"]]))

    if out_dir is not None:
        out = Path(out_dir) / "splits"
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / f"{split_name}_indices.npz",
            train=splits["train"],
            val=splits["val"],
            test=splits["test"],
        )
        summary = {
            "split": split_name,
            "seed": seed,
            "fractions": {"train": FRACTIONS[0], "val": FRACTIONS[1], "test": FRACTIONS[2]},
            "n_total": int(len(df)),
            "n_train": int(len(splits["train"])),
            "n_val": int(len(splits["val"])),
            "n_test": int(len(splits["test"])),
            "overlap": 0,
        }
        if split_name == "scaffold":
            summary["n_scaffold_groups"] = int(df["scaffold_group"].nunique())
            summary["n_scaffolds_train"] = int(df.iloc[splits["train"]]["scaffold_group"].nunique())
            summary["n_scaffolds_val"] = int(df.iloc[splits["val"]]["scaffold_group"].nunique())
            summary["n_scaffolds_test"] = int(df.iloc[splits["test"]]["scaffold_group"].nunique())
        (out / f"{split_name}_summary.json").write_text(json.dumps(summary, indent=2))
    return splits


# --------------------------------------------------------------------------- #
# Scaling: fit on train only
# --------------------------------------------------------------------------- #
def fit_scaler(
    df: pd.DataFrame,
    splits: Dict[str, np.ndarray],
    split_name: str,
    out_dir: str | Path | None = None,
    clip_features: Tuple[str, ...] = ("A", "B", "C"),
) -> Tuple[StandardScaler, Dict[str, Tuple[float, float]], Dict[str, np.ndarray]]:
    """Fit StandardScaler strictly on the training partition.

    Rotational constants A/B/C have rare numerical outliers (A can reach
    6e5 GHz while the median is ~3 GHz).  Their 0.1/99.9 percentile bounds are
    estimated on train only, applied to all partitions, and saved alongside the
    scaler.  This is clipping, not leakage.
    """
    train = df.iloc[splits["train"]]
    clip_bounds: Dict[str, Tuple[float, float]] = {}
    clipped = df[list(FEATURES)].copy()
    for f in clip_features:
        lo = float(train[f].quantile(0.001))
        hi = float(train[f].quantile(0.999))
        clip_bounds[f] = (lo, hi)
        clipped[f] = clipped[f].clip(lo, hi)
    scaler = StandardScaler().fit(clipped.iloc[splits["train"]].to_numpy())
    X = scaler.transform(clipped.to_numpy())
    arrays = {"train": X[splits["train"]], "val": X[splits["val"]], "test": X[splits["test"]]}

    if out_dir is not None:
        out = Path(out_dir) / "scalers"
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, out / f"{split_name}_standard_scaler.joblib")
        with open(out / f"{split_name}_clip_bounds.json", "w") as fh:
            json.dump(clip_bounds, fh, indent=2)
    return scaler, clip_bounds, arrays


def entropy_target(df: pd.DataFrame, splits: Dict[str, np.ndarray], scaler: StandardScaler | None = None):
    """Reproducible S = (H_298 - G_298)/298.15 target, standardised on train."""
    y = df["s_entropy_j_mol_k"].to_numpy(dtype=float)
    if scaler is None:
        scaler = StandardScaler().fit(y[splits["train"]].reshape(-1, 1))
    yz = scaler.transform(y.reshape(-1, 1)).ravel()
    return yz, scaler


def check_identity_noise(df: pd.DataFrame) -> Dict[str, float]:
    """The QM9 data's own noise floor for gap = lumo - homo (eV)."""
    residual = df["gap"].to_numpy() - (
        df["lumo"].to_numpy() - df["homo"].to_numpy()
    )
    return {
        "mean_signed_ev": float(np.mean(residual)),
        "mean_abs_ev": float(np.mean(np.abs(residual))),
        "std_ev": float(np.std(residual)),
        "max_abs_ev": float(np.max(np.abs(residual))),
    }


def prepare_split(
    df: pd.DataFrame,
    split_name: str,
    out_dir: str | Path,
    seed: int = SPLIT_SEED,
):
    """Convenience wrapper returning splits, scaler, scaled arrays and entropy."""
    splits = make_splits(df, split_name, out_dir=out_dir, seed=seed)
    scaler, clip_bounds, arrays = fit_scaler(df, splits, split_name, out_dir=out_dir)
    yz, entropy_scaler = entropy_target(df, splits)
    return {
        "splits": splits,
        "scaler": scaler,
        "clip_bounds": clip_bounds,
        "X": arrays,
        "entropy_scaled": yz,
        "entropy_scaler": entropy_scaler,
    }

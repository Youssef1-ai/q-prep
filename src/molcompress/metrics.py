"""Dimensionally honest metrics, paired tests and bootstrap confidence intervals.

There is deliberately no aggregate "physical-unit MSE": adding Hartree, eV,
GHz and cal/mol/K is not a physical quantity.  Reconstruction error is reported
in standardised units; physical fidelity is reported per descriptor in its own
native unit; the HOMO-LUMO identity residual is reported separately in eV.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import mean_absolute_error, r2_score

from .config import FEATURE_INDEX, SIGNED_FEATURES


# --------------------------------------------------------------------------- #
# Reconstruction errors
# --------------------------------------------------------------------------- #
def per_molecule_mse(X_true: np.ndarray, X_hat: np.ndarray) -> np.ndarray:
    """Mean squared error per molecule in standardised units (n,)."""
    return np.mean((np.asarray(X_true) - np.asarray(X_hat)) ** 2, axis=1)


def reconstruction_summary(X_true: np.ndarray, X_hat: np.ndarray) -> Dict[str, float]:
    err = per_molecule_mse(X_true, X_hat)
    mse = float(np.mean(err))
    return {
        "recon_mse_standardized": mse,
        "recon_rmse_standardized": float(np.sqrt(mse)),
        "per_molecule_mse_mean": float(np.mean(err)),
        "per_molecule_mse_std": float(np.std(err, ddof=1)),
        "per_molecule_mse_median": float(np.median(err)),
    }


def physical_gap_residual(X_phys: np.ndarray) -> np.ndarray:
    """Always unsigned: |gap - (lumo - homo)| in eV."""
    i = FEATURE_INDEX
    return np.abs(
        np.asarray(X_phys)[:, i["gap"]]
        - (np.asarray(X_phys)[:, i["lumo"]] - np.asarray(X_phys)[:, i["homo"]])
    )


def gap_summary(X_phys: np.ndarray, threshold_ev: float = 0.05) -> Dict[str, float]:
    r = physical_gap_residual(X_phys)
    return {
        "gap_violation_mean_ev": float(np.mean(r)),
        "gap_violation_std_ev": float(np.std(r, ddof=1)),
        "gap_violation_median_ev": float(np.median(r)),
        "gap_violation_p95_ev": float(np.percentile(r, 95)),
        "gap_violation_max_ev": float(np.max(r)),
        "gap_violation_fraction_below_threshold": float(np.mean(r < threshold_ev)),
    }


# --------------------------------------------------------------------------- #
# Per-descriptor table
# --------------------------------------------------------------------------- #
def _mape(y: np.ndarray, y_hat: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    mask = np.abs(y) > 1e-8
    if mask.sum() < max(3, int(0.99 * len(y))):
        return float("nan")
    return float(np.mean(np.abs((y[mask] - y_hat[mask]) / y[mask])) * 100.0)


def _smape(y: np.ndarray, y_hat: np.ndarray) -> float:
    denom = np.abs(y) + np.abs(y_hat)
    mask = denom > 1e-12
    if not np.any(mask):
        return float("nan")
    return float(np.mean(2.0 * np.abs(y[mask] - y_hat[mask]) / denom[mask]) * 100.0)


def per_descriptor_table(
    X_true_phys: np.ndarray,
    X_hat_phys: np.ndarray,
    feature_names: Sequence[str],
    units: Dict[str, str],
) -> pd.DataFrame:
    """R2, MAE, RMSE, MAPE (where defined) and sMAPE in native units."""
    rows = []
    for j, name in enumerate(feature_names):
        y = np.asarray(X_true_phys)[:, j]
        yh = np.asarray(X_hat_phys)[:, j]
        rows.append(
            {
                "feature": name,
                "unit": units[name],
                "n": int(len(y)),
                "R2": float(r2_score(y, yh)),
                "MAE": float(mean_absolute_error(y, yh)),
                "RMSE": float(np.sqrt(np.mean((y - yh) ** 2))),
                "MAPE_%": _mape(y, yh),
                "sMAPE_%": _smape(y, yh),
                "MAPE_defined": bool(name not in SIGNED_FEATURES and np.all(np.abs(y) > 1e-8)),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Inferential statistics
# --------------------------------------------------------------------------- #
def paired_wilcoxon(err_a: np.ndarray, err_b: np.ndarray) -> Dict[str, float]:
    a = np.asarray(err_a, dtype=float)
    b = np.asarray(err_b, dtype=float)
    if np.allclose(a, b):
        return {"statistic": 0.0, "p_value": 1.0, "n_pairs": int(len(a))}
    stat, p = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return {"statistic": float(stat), "p_value": float(p), "n_pairs": int(len(a))}


def bootstrap_improvement(
    err_new: np.ndarray,
    err_base: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """Bootstrap 95% CI for 1 - mean(err_new)/mean(err_base)."""
    a = np.asarray(err_new, dtype=float)
    b = np.asarray(err_base, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(a)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        denom = b[idx].mean()
        vals[i] = 1.0 - (a[idx].mean() / denom) if denom > 0 else np.nan
    point = 1.0 - (a.mean() / b.mean()) if b.mean() > 0 else np.nan
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return {
        "improvement_percent": float(100.0 * point),
        "ci95_low_percent": float(100.0 * lo),
        "ci95_high_percent": float(100.0 * hi),
        "n_bootstrap": int(n_boot),
    }


def holm_correction(p_values: Sequence[float]) -> List[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adjusted[idx] = running
    return adjusted.tolist()


def mean_sd(values: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "n": int(len(arr)),
    }


# --------------------------------------------------------------------------- #
# Downstream probe metrics
# --------------------------------------------------------------------------- #
def regression_metrics(y: np.ndarray, y_hat: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    return {
        "R2": float(r2_score(y, y_hat)),
        "MAE": float(mean_absolute_error(y, y_hat)),
        "RMSE": float(np.sqrt(np.mean((y - y_hat) ** 2))),
    }

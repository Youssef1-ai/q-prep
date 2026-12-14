"""Downstream 3D-latent probes: can Z predict gap and stability?"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from .config import STABILITY_GAP_EV
from .metrics import regression_metrics


def fit_ridge_probe(
    Z_train: np.ndarray,
    Z_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 1.0,
) -> Tuple[Ridge, Dict[str, float]]:
    model = Ridge(alpha=alpha)
    model.fit(Z_train, y_train)
    pred = model.predict(Z_test)
    return model, regression_metrics(y_test, pred)


def stability_probe(
    Z_train: np.ndarray,
    Z_test: np.ndarray,
    gap_train: np.ndarray,
    gap_test: np.ndarray,
    threshold: float = STABILITY_GAP_EV,
) -> Dict[str, float]:
    """Ridge score for the binary 'large-gap' stability label, with AUC."""
    y_train = (gap_train >= threshold).astype(float)
    y_test = (gap_test >= threshold).astype(float)
    model = Ridge(alpha=1.0)
    model.fit(Z_train, y_train)
    score = model.predict(Z_test)
    out = {
        "stability_threshold_ev": float(threshold),
        "stability_prevalence_test": float(np.mean(y_test)),
        "stability_score_R2": float(regression_metrics(y_test, score)["R2"]),
        "stability_score_MAE": float(regression_metrics(y_test, score)["MAE"]),
    }
    if len(np.unique(y_test)) > 1:
        out["stability_ROC_AUC"] = float(roc_auc_score(y_test, score))
    else:
        out["stability_ROC_AUC"] = float("nan")
    return out


def run_probes(
    Z_train: np.ndarray,
    Z_test: np.ndarray,
    gap_train: np.ndarray,
    gap_test: np.ndarray,
    u0_train: np.ndarray,
    u0_test: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Gap regression, thermodynamic stability (u0) regression, binary stability."""
    _, gap_metrics = fit_ridge_probe(Z_train, Z_test, gap_train, gap_test)
    _, u0_metrics = fit_ridge_probe(Z_train, Z_test, u0_train, u0_test)
    return {
        "gap": gap_metrics,
        "u0_thermodynamic_stability": u0_metrics,
        "binary_stability": stability_probe(Z_train, Z_test, gap_train, gap_test),
    }

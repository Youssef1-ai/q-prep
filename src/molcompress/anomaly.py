"""Scaled anomaly / OOD detection protocol.

Two tasks are kept separate:
  Task A -- OOD magnitude / shift (scaling, translation, noise)
  Task B -- physical identity violation (broken gap=lumo-homo, orbital swap,
             thermo/metadata incoherence)

All violation scores are non-negative (``np.abs`` everywhere).  Detector
thresholds are calibrated on the *validation* partition only.  The four
detectors are:
  rule_gap   -- algebraic |gap - (lumo-homo)| on the input
  spe        -- standardised squared prediction error
  mahal      -- Mahalanobis distance in the 3D latent
  gap_resid  -- |gap_hat - (lumo_hat-homo_hat)| after reconstruction
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .config import FEATURE_INDEX

DETECTORS = ["rule_gap", "spe", "mahal", "gap_resid"]
TASKS = ["A", "B", "all"]


# --------------------------------------------------------------------------- #
# Corruptions
# --------------------------------------------------------------------------- #
def _pick_indices(n_base: int, n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= n_base:
        return rng.choice(n_base, size=n, replace=False)
    return rng.choice(n_base, size=n, replace=True)


def corrupt_task_a(
    X: np.ndarray,
    rng: np.random.Generator,
    n: int,
    train_std: np.ndarray,
) -> Tuple[np.ndarray, List[str]]:
    """OOD magnitude: global scaling, additive shift, Gaussian noise."""
    idx = _pick_indices(len(X), n, rng)
    Xc = np.asarray(X, dtype=float)[idx].copy()
    families: List[str] = []
    d = Xc.shape[1]
    for i in range(n):
        family = ("scale", "shift", "noise")[i % 3]
        families.append(family)
        if family == "scale":
            factor = rng.uniform(2.0, 20.0)
            if rng.random() < 0.5:
                factor = 1.0 / factor
            Xc[i] *= factor
        elif family == "shift":
            k = rng.integers(3, d + 1)
            cols = rng.choice(d, size=int(k), replace=False)
            sign = rng.choice([-1.0, 1.0], size=len(cols))
            magnitude = rng.uniform(2.0, 10.0, size=len(cols))
            Xc[i, cols] += sign * magnitude * train_std[cols]
        else:
            sigma = rng.uniform(0.5, 2.0, size=d) * train_std
            Xc[i] += rng.normal(0.0, 1.0, size=d) * sigma
    return Xc, families


def corrupt_task_b(
    X: np.ndarray,
    rng: np.random.Generator,
    n: int,
    train_std: np.ndarray,
) -> Tuple[np.ndarray, List[str]]:
    """Physical identity violations.

    The first two families break ``gap = lumo - homo`` algebraically.  The
    third changes u0 without a corresponding change in the rest of the
    thermochemical descriptor vector, i.e. it destroys the learned
    thermodynamic manifold coherence of the molecule.
    """
    idx = _pick_indices(len(X), n, rng)
    Xc = np.asarray(X, dtype=float)[idx].copy()
    i_h, i_l, i_g = FEATURE_INDEX["homo"], FEATURE_INDEX["lumo"], FEATURE_INDEX["gap"]
    i_u = FEATURE_INDEX["u0"]
    families: List[str] = []
    for i in range(n):
        family = ("gap_break", "orbital_swap", "thermo_shift")[i % 3]
        families.append(family)
        if family == "gap_break":
            delta = rng.uniform(0.2, 2.0) * rng.choice([-1.0, 1.0])
            Xc[i, i_g] += delta
        elif family == "orbital_swap":
            Xc[i, [i_h, i_l]] = Xc[i, [i_l, i_h]]
        else:
            delta = rng.uniform(2.0, 10.0) * train_std[i_u] * rng.choice([-1.0, 1.0])
            Xc[i, i_u] += delta
    return Xc, families


def make_task(
    X_clean: np.ndarray,
    task: str,
    rng: np.random.Generator,
    n_per_task: int,
    train_std: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Return (X_corrupted, y=1, families) for one task."""
    if task == "A":
        Xc, fam = corrupt_task_a(X_clean, rng, n_per_task, train_std)
    elif task == "B":
        Xc, fam = corrupt_task_b(X_clean, rng, n_per_task, train_std)
    else:
        raise ValueError("task must be 'A' or 'B'")
    return Xc, np.ones(len(Xc), dtype=int), fam


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #
def latent_stats(Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.mean(Z, axis=0)
    cov = np.cov(Z, rowvar=False)
    cov = np.atleast_2d(cov) + np.eye(cov.shape[0]) * 1e-6
    return mu, np.linalg.pinv(cov)


def score_all(
    X_true_phys: np.ndarray,
    X_hat_phys: np.ndarray,
    X_true_scaled: np.ndarray,
    X_hat_scaled: np.ndarray,
    Z: np.ndarray,
    latent_mu: np.ndarray,
    latent_cov_inv: np.ndarray,
) -> Dict[str, np.ndarray]:
    """All four non-negative anomaly scores."""
    i = FEATURE_INDEX
    Xt = np.asarray(X_true_phys, dtype=float)
    Xh = np.asarray(X_hat_phys, dtype=float)
    rule_gap = np.abs(Xt[:, i["gap"]] - (Xt[:, i["lumo"]] - Xt[:, i["homo"]]))
    spe = np.sum((np.asarray(X_true_scaled) - np.asarray(X_hat_scaled)) ** 2, axis=1)
    d = np.asarray(Z, dtype=float) - np.asarray(latent_mu, dtype=float)
    mahal = np.einsum("ij,jk,ik->i", d, latent_cov_inv, d)
    gap_resid = np.abs(Xh[:, i["gap"]] - (Xh[:, i["lumo"]] - Xh[:, i["homo"]]))
    return {
        "rule_gap": np.abs(rule_gap),
        "spe": np.abs(spe),
        "mahal": np.abs(mahal),
        "gap_resid": np.abs(gap_resid),
    }


# --------------------------------------------------------------------------- #
# Threshold calibration and evaluation
# --------------------------------------------------------------------------- #
def threshold_at_tpr(neg_scores: np.ndarray, pos_scores: np.ndarray, tpr: float = 0.95) -> float:
    """Threshold giving the requested TPR on validation positives."""
    if len(pos_scores) == 0:
        return float("nan")
    return float(np.percentile(pos_scores, 100.0 * (1.0 - tpr)))


def threshold_youden(neg_scores: np.ndarray, pos_scores: np.ndarray) -> Tuple[float, float, float]:
    y = np.r_[np.zeros(len(neg_scores)), np.ones(len(pos_scores))]
    s = np.r_[neg_scores, pos_scores]
    fpr, tpr, thr = roc_curve(y, s)
    j = tpr - fpr
    k = int(np.argmax(j))
    return float(thr[k]), float(tpr[k]), float(fpr[k])


def evaluate_at_threshold(
    y: np.ndarray, scores: np.ndarray, threshold: float
) -> Dict[str, float]:
    pred = (scores >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tpr = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * tpr / max(precision + tpr, 1e-12)
    return {
        "threshold": float(threshold),
        "TPR": float(tpr),
        "FPR": float(fpr),
        "precision": float(precision),
        "F1": float(f1),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
    }


def detection_metrics(
    y: np.ndarray,
    scores: np.ndarray,
    val_neg: np.ndarray,
    val_pos: np.ndarray,
    tpr_target: float = 0.95,
) -> Dict[str, float]:
    """ROC-AUC, PR-AUC, FPR@95TPR (val-calibrated) and Youden operating point."""
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    auc = float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else float("nan")
    ap = float(average_precision_score(y, scores)) if len(np.unique(y)) > 1 else float("nan")
    thr95 = threshold_at_tpr(val_neg, val_pos, tpr=tpr_target)
    at95 = evaluate_at_threshold(y, scores, thr95)
    thy, tpr_y, fpr_y = threshold_youden(val_neg, val_pos)
    youden = evaluate_at_threshold(y, scores, thy)
    return {
        "ROC_AUC": auc,
        "PR_AUC": ap,
        "FPR_at_95TPR": float(at95["FPR"]),
        "TPR_at_95TPR_cutoff": float(at95["TPR"]),
        "threshold_95TPR": float(thr95),
        "youden_threshold": float(thy),
        "youden_val_TPR": float(tpr_y),
        "youden_val_FPR": float(fpr_y),
        "youden_test_TPR": float(youden["TPR"]),
        "youden_test_FPR": float(youden["FPR"]),
        "youden_test_F1": float(youden["F1"]),
        "n_neg": int(np.sum(y == 0)),
        "n_pos": int(np.sum(y == 1)),
    }


def curves(y: np.ndarray, scores: np.ndarray) -> Dict[str, np.ndarray]:
    fpr, tpr, _ = roc_curve(y, scores)
    prec, rec, _ = precision_recall_curve(y, scores)
    return {"fpr": fpr, "tpr": tpr, "precision": prec, "recall": rec}


def make_test_corruptions(
    X_test_phys: np.ndarray,
    X_val_phys: np.ndarray,
    train_std: np.ndarray,
    n_per_task: int = 1500,
    seed: int = 0,
) -> Dict[str, Dict]:
    """Validation (calibration) and test (evaluation) corruption sets."""
    rng = np.random.default_rng(seed)
    out = {}
    for split_name, X in (("val", X_val_phys), ("test", X_test_phys)):
        sets = {}
        for task in ("A", "B"):
            Xc, y, fam = make_task(X, task, rng, n_per_task, train_std)
            sets[task] = {"X": Xc, "y": y, "family": fam}
        Xc = np.vstack([sets["A"]["X"], sets["B"]["X"]])
        y = np.r_[sets["A"]["y"], sets["B"]["y"]]
        fam = sets["A"]["family"] + sets["B"]["family"]
        sets["all"] = {"X": Xc, "y": y, "family": fam}
        out[split_name] = sets
    return out

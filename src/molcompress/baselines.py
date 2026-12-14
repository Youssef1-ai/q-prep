"""Classical and linear baselines: PCA, Kernel PCA (RBF), and a linear AE."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import KernelPCA, PCA
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import rbf_kernel

from .models import LinearAE, TrainConfig, set_physical_buffers, train_autoencoder


# --------------------------------------------------------------------------- #
# PCA
# --------------------------------------------------------------------------- #
@dataclass
class PCABaseline:
    n_components: int = 3
    seed: int = 0

    def fit(self, X_train: np.ndarray) -> "PCABaseline":
        self.model_ = PCA(n_components=self.n_components, random_state=self.seed)
        self.model_.fit(X_train)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.model_.transform(X)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        return self.model_.inverse_transform(Z)

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Z = self.transform(X)
        return self.inverse_transform(Z), Z


# --------------------------------------------------------------------------- #
# Kernel PCA (RBF).  Exact KPCA is O(n^2) in memory; we fit the kernel on a
# fixed random training subset and evaluate out-of-sample with chunked kernels.
# --------------------------------------------------------------------------- #
class KernelPCABaseline:
    def __init__(
        self,
        gamma: float = 0.1,
        n_components: int = 3,
        max_train: int = 8000,
        seed: int = 0,
    ):
        self.gamma = float(gamma)
        self.n_components = int(n_components)
        self.max_train = int(max_train)
        self.seed = int(seed)

    def fit(self, X_train: np.ndarray) -> "KernelPCABaseline":
        rng = np.random.default_rng(self.seed)
        n = len(X_train)
        if n > self.max_train:
            idx = rng.choice(n, size=self.max_train, replace=False)
            idx.sort()
            self.fit_subset_ = idx
            X_fit = X_train[idx]
        else:
            self.fit_subset_ = np.arange(n)
            X_fit = X_train
        self.model_ = KernelPCA(
            n_components=self.n_components,
            kernel="rbf",
            gamma=self.gamma,
            fit_inverse_transform=True,
            eigen_solver="randomized",
            random_state=self.seed,
        )
        Z_fit = self.model_.fit_transform(X_fit)
        self.X_fit_ = X_fit
        self.X_transformed_fit_ = Z_fit
        self.dual_coef_ = self.model_.dual_coef_
        self.eigenvectors_ = self.model_.eigenvectors_
        self.eigenvalues_ = self.model_.eigenvalues_
        return self

    def transform(self, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        out = []
        for start in range(0, len(X), batch_size):
            K = rbf_kernel(X[start : start + batch_size], self.X_fit_, gamma=self.gamma)
            out.append((K @ self.eigenvectors_) / np.sqrt(np.maximum(self.eigenvalues_, 1e-12)))
        return np.vstack(out)

    def inverse_transform(self, Z: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        out = []
        for start in range(0, len(Z), batch_size):
            K = rbf_kernel(Z[start : start + batch_size], self.X_transformed_fit_, gamma=self.gamma)
            out.append(K @ self.dual_coef_)
        return np.vstack(out)

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Z = self.transform(X)
        return self.inverse_transform(Z), Z


def tune_kernel_pca(
    X_train: np.ndarray,
    X_val: np.ndarray,
    gammas: Iterable[float] = (0.01, 0.05, 0.1, 0.5),
    n_components: int = 3,
    max_train: int = 8000,
    seed: int = 0,
) -> Tuple[KernelPCABaseline, List[Dict]]:
    """Tune gamma on the validation partition only."""
    rows = []
    best = None
    best_mse = float("inf")
    for gamma in gammas:
        kp = KernelPCABaseline(
            gamma=gamma, n_components=n_components, max_train=max_train, seed=seed
        ).fit(X_train)
        X_hat_val, _ = kp.predict(X_val)
        mse = float(np.mean((X_val - X_hat_val) ** 2))
        rows.append({"gamma": float(gamma), "val_recon_mse_standardized": mse})
        print(f"  KernelPCA gamma={gamma:<5g} val MSE={mse:.5f}")
        if mse < best_mse:
            best_mse = mse
            best = kp
    assert best is not None
    return best, rows


# --------------------------------------------------------------------------- #
# Linear AE
# --------------------------------------------------------------------------- #
def train_linear_ae(
    X_train: np.ndarray,
    X_val: np.ndarray,
    scaler,
    gap_scale: float,
    cfg: TrainConfig,
) -> Tuple[LinearAE, object]:
    model = LinearAE(d_in=X_train.shape[1], d_lat=3)
    set_physical_buffers(
        model,
        feature_mean=scaler.mean_,
        feature_scale=scaler.scale_,
        gap_scale=gap_scale,
    )
    return train_autoencoder(model, X_train, X_val, cfg=cfg)

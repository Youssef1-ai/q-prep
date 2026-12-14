"""The single PyTorch autoencoder architecture used by every AE experiment.

``QPrepAE`` is exactly 11 -> 64 -> 32 -> 3 -> 32 -> 64 -> 11 with SiLU
activations and a *linear* output layer.  A tiny entropy head (3 -> 16 -> 1)
reads the latent and predicts S = (H_298 - G_298)/298.15; it is the only
non-definitional physical target and is used only when the thermo term is
switched on.  ``L_nonlinear`` from the original manuscript is deleted.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .config import DEFAULT_LAMBDA, FEATURE_INDEX

torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))


@dataclass
class TrainConfig:
    max_epochs: int = 120
    batch_size: int = 2048
    lr: float = 1e-3
    weight_decay: float = 0.0
    patience: int = 15
    seed: int = 0
    lam_gap: float = 0.0
    lam_thermo: float = 0.0
    verbose: bool = False


@dataclass
class TrainHistory:
    train_loss: list = field(default_factory=list)
    val_mse: list = field(default_factory=list)
    val_gap: list = field(default_factory=list)
    val_entropy: list = field(default_factory=list)
    best_epoch: int = 0

    def to_dict(self) -> Dict:
        return {
            "train_loss": [float(x) for x in self.train_loss],
            "val_mse": [float(x) for x in self.val_mse],
            "val_gap": [float(x) for x in self.val_gap],
            "val_entropy": [float(x) for x in self.val_entropy],
            "best_epoch": int(self.best_epoch),
        }


class QPrepAE(nn.Module):
    """11 -> 64 -> 32 -> 3 -> 32 -> 64 -> 11 physical autoencoder."""

    def __init__(self, d_in: int = 11, d_lat: int = 3, hidden: Tuple[int, int] = (64, 32)):
        super().__init__()
        h1, h2 = hidden
        self.encoder = nn.Sequential(
            nn.Linear(d_in, h1), nn.SiLU(),
            nn.Linear(h1, h2), nn.SiLU(),
            nn.Linear(h2, d_lat),
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_lat, h2), nn.SiLU(),
            nn.Linear(h2, h1), nn.SiLU(),
            nn.Linear(h1, d_in),  # linear output: required for physical residuals
        )
        self.entropy_head = nn.Sequential(
            nn.Linear(d_lat, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        # Physical unstandardisation buffers (differentiable; never NumPy in the loop).
        self.register_buffer("feature_mean", torch.zeros(d_in))
        self.register_buffer("feature_scale", torch.ones(d_in))
        self.register_buffer("gap_scale", torch.tensor(1e-3))
        self.register_buffer("entropy_mean", torch.tensor(0.0))
        self.register_buffer("entropy_scale", torch.tensor(1.0))

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        s_hat = self.entropy_head(z).squeeze(-1)
        return x_hat, z, s_hat

    def unscale(self, x_scaled: torch.Tensor) -> torch.Tensor:
        return x_scaled * self.feature_scale + self.feature_mean

    def physical_gap_residual(self, x_hat_scaled: torch.Tensor) -> torch.Tensor:
        x_phys = self.unscale(x_hat_scaled)
        i_gap = FEATURE_INDEX["gap"]
        i_homo = FEATURE_INDEX["homo"]
        i_lumo = FEATURE_INDEX["lumo"]
        return x_phys[:, i_gap] - (x_phys[:, i_lumo] - x_phys[:, i_homo])


class LinearAE(nn.Module):
    """11 -> 3 -> 11 linear autoencoder: a sanity check that should match PCA."""

    def __init__(self, d_in: int = 11, d_lat: int = 3):
        super().__init__()
        self.encoder = nn.Linear(d_in, d_lat)
        self.decoder = nn.Linear(d_lat, d_in)
        self.register_buffer("feature_mean", torch.zeros(d_in))
        self.register_buffer("feature_scale", torch.ones(d_in))
        self.register_buffer("gap_scale", torch.tensor(1e-3))

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z, torch.zeros(x.shape[0], device=x.device)

    def unscale(self, x_scaled: torch.Tensor) -> torch.Tensor:
        return x_scaled * self.feature_scale + self.feature_mean

    def physical_gap_residual(self, x_hat_scaled: torch.Tensor) -> torch.Tensor:
        x_phys = self.unscale(x_hat_scaled)
        i_gap = FEATURE_INDEX["gap"]
        i_homo = FEATURE_INDEX["homo"]
        i_lumo = FEATURE_INDEX["lumo"]
        return x_phys[:, i_gap] - (x_phys[:, i_lumo] - x_phys[:, i_homo])


def set_physical_buffers(
    model: nn.Module,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    gap_scale: float,
    entropy_mean: float = 0.0,
    entropy_scale: float = 1.0,
) -> None:
    with torch.no_grad():
        model.feature_mean.copy_(torch.as_tensor(feature_mean, dtype=torch.float32))
        model.feature_scale.copy_(torch.as_tensor(feature_scale, dtype=torch.float32))
        model.gap_scale.fill_(float(max(gap_scale, 1e-6)))
        if hasattr(model, "entropy_mean"):
            model.entropy_mean.fill_(float(entropy_mean))
            model.entropy_scale.fill_(float(max(entropy_scale, 1e-8)))


def _to_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def _predict_batches(model: nn.Module, X: np.ndarray, batch_size: int = 8192):
    model.eval()
    xs, zs, ss = [], [], []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = _to_tensor(X[start : start + batch_size])
            x_hat, z, s_hat = model(xb)
            xs.append(x_hat.cpu().numpy())
            zs.append(z.cpu().numpy())
            ss.append(s_hat.cpu().numpy())
    return np.vstack(xs), np.vstack(zs), np.concatenate(ss)


def predict_autoencoder(model: nn.Module, X: np.ndarray, batch_size: int = 8192):
    """Return (x_hat_standardised, z, s_hat_standardised)."""
    return _predict_batches(model, X, batch_size=batch_size)


def train_autoencoder(
    model: nn.Module,
    X_train: np.ndarray,
    X_val: np.ndarray,
    entropy_train: Optional[np.ndarray] = None,
    entropy_val: Optional[np.ndarray] = None,
    cfg: TrainConfig | None = None,
) -> Tuple[nn.Module, TrainHistory]:
    """Train one AE with the shared optimiser / schedule / early stopping.

    The early-stopping criterion is validation *reconstruction* MSE for every
    model so that physics weights cannot buy extra epochs.  The training loss
    is the only thing that changes between Vanilla AE and Q-PREP.
    """
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    Xtr = _to_tensor(X_train)
    Xva = _to_tensor(X_val)
    etr = _to_tensor(entropy_train) if entropy_train is not None else None
    eva = _to_tensor(entropy_val) if entropy_val is not None else None

    dataset = TensorDataset(Xtr, etr) if etr is not None else TensorDataset(Xtr)
    generator = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(
        dataset,
        batch_size=min(cfg.batch_size, len(dataset)),
        shuffle=True,
        drop_last=False,
        generator=generator,
    )
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    history = TrainHistory()
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    bad_epochs = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        total = 0.0
        n_seen = 0
        for batch in loader:
            xb = batch[0]
            sb = batch[1] if len(batch) > 1 else None
            opt.zero_grad(set_to_none=True)
            x_hat, z, s_hat = model(xb)
            loss = F.mse_loss(x_hat, xb)

            if cfg.lam_gap > 0.0:
                residual = model.physical_gap_residual(x_hat)
                loss = loss + cfg.lam_gap * torch.mean((residual / model.gap_scale) ** 2)

            if cfg.lam_thermo > 0.0 and sb is not None:
                loss = loss + cfg.lam_thermo * F.mse_loss(s_hat, sb)

            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(xb)
            n_seen += len(xb)
        history.train_loss.append(total / max(n_seen, 1))

        # Validation: reconstruction is the common early-stopping criterion.
        model.eval()
        with torch.no_grad():
            x_hat, z, s_hat = model(Xva)
            val_mse = float(F.mse_loss(x_hat, Xva))
            residual = model.physical_gap_residual(x_hat)
            history.val_mse.append(val_mse)
            history.val_gap.append(float(torch.mean(torch.abs(residual))))
            if eva is not None:
                history.val_entropy.append(float(F.mse_loss(s_hat, eva)))
            else:
                history.val_entropy.append(float("nan"))

        if val_mse < best_val - 1e-8:
            best_val = val_mse
            best_state = copy.deepcopy(model.state_dict())
            history.best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1

        if cfg.verbose and (epoch == 1 or epoch % 10 == 0):
            print(
                f"    epoch {epoch:3d}  train={history.train_loss[-1]:.5f}  "
                f"val_mse={val_mse:.5f}  val_gap={history.val_gap[-1]:.2e} eV"
            )
        if bad_epochs >= cfg.patience:
            if cfg.verbose:
                print(f"    early stop at epoch {epoch}; best {history.best_epoch}")
            break

    model.load_state_dict(best_state)
    return model, history


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    scaler,
    config: Dict,
    history: Optional[TrainHistory] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "model_class": type(model).__name__,
        "config": config,
        "feature_mean": model.feature_mean.cpu().numpy().tolist(),
        "feature_scale": model.feature_scale.cpu().numpy().tolist(),
        "gap_scale": float(model.gap_scale.cpu()),
        "history": history.to_dict() if history is not None else None,
        "feature_names": config.get("feature_names"),
        "scaler_mean": scaler.mean_.tolist() if scaler is not None else None,
        "scaler_scale": scaler.scale_.tolist() if scaler is not None else None,
    }
    torch.save(payload, path)
    meta_path = path.with_suffix(".json")
    meta_path.write_text(json.dumps({k: v for k, v in payload.items() if k != "state_dict"}, indent=2))


def load_checkpoint(path: str | Path, model: Optional[nn.Module] = None) -> Tuple[nn.Module, Dict]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = payload.get("config", {})
    if model is None:
        if payload.get("model_class") == "LinearAE":
            model = LinearAE(d_in=cfg.get("d_in", 11), d_lat=cfg.get("d_lat", 3))
        else:
            model = QPrepAE(
                d_in=cfg.get("d_in", 11),
                d_lat=cfg.get("d_lat", 3),
                hidden=tuple(cfg.get("hidden", (64, 32))),
            )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload

"""Optional 3-qubit PennyLane feasibility demonstration (P2-1).

Scope and claims
----------------
This script is a *feasibility* check only.  It takes the 3D latent produced by
the best Q-PREP model, rescales each dimension to [-1, 1], multiplies by pi and
embeds the result with ``AngleEmbedding`` on 3 wires, followed by
``StronglyEntanglingLayers``.  A classical linear read-out maps the three PauliZ
expectations back to the latent and is trained jointly with the circuit weights.

It runs on a state-vector simulator.  It makes **no** claim of quantum
advantage, speed-up, or superiority over the classical autoencoder; it only
demonstrates that the 3D latent is small enough to be embedded in a 3-qubit
circuit and that the resulting model can be trained end to end.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


def _load_latents(embeddings: Dict[str, pd.DataFrame], n_samples: int, seed: int = 0):
    frames = []
    for _, df in embeddings.items():
        cols = [c for c in df.columns if c.startswith("z_qprep_")]
        if cols:
            frames.append(df[cols].to_numpy(dtype=float))
    if not frames:
        raise RuntimeError("no Q-PREP latent columns found in embeddings")
    Z = np.vstack(frames)
    Z = Z[np.isfinite(Z).all(axis=1)]
    if len(Z) == 0:
        raise RuntimeError("no finite latent rows")
    rng = np.random.default_rng(seed)
    take = min(n_samples, len(Z))
    idx = np.sort(rng.choice(len(Z), size=take, replace=False))
    return Z[idx]


def _minmax_to_unit(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = Z.min(axis=0)
    hi = Z.max(axis=0)
    span = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    return 2.0 * (Z - lo) / span - 1.0, lo, span


def run_quantum_demo(
    out_dir: str | Path,
    embeddings: Dict[str, pd.DataFrame],
    n_samples: int = 200,
    n_layers: int = 2,
    steps: int = 120,
    seed: int = 0,
) -> Dict:
    import pennylane as qml
    import torch

    out = Path(out_dir)
    torch.manual_seed(seed)
    np.random.seed(seed)

    Z = _load_latents(embeddings, n_samples=n_samples, seed=seed)
    U, lo, span = _minmax_to_unit(Z)
    angles = torch.as_tensor(U * np.pi, dtype=torch.float32)
    target = torch.as_tensor(U, dtype=torch.float32)

    n_qubits = 3
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(angles_batch, weights):
        qml.AngleEmbedding(angles_batch, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    weight_shapes = {"weights": (n_layers, n_qubits, 3)}
    try:
        from pennylane.qnn import TorchLayer

        quantum_layer = TorchLayer(circuit, weight_shapes)
        readout = torch.nn.Linear(n_qubits, n_qubits)
        params = list(quantum_layer.parameters()) + list(readout.parameters())
        opt = torch.optim.Adam(params, lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            q = quantum_layer(angles)
            pred = readout(q)
            loss = torch.mean((pred - target) ** 2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = readout(quantum_layer(angles)).cpu().numpy()
        mode = "TorchLayer"
    except Exception:
        # Fallback: optimise a numpy-interface circuit with torch autograd over
        # the weights only, then fit the read-out in closed form.
        w = torch.nn.Parameter(0.1 * torch.randn(n_layers, n_qubits, 3))
        opt = torch.optim.Adam([w], lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            q = torch.stack(circuit(angles, w), dim=1)
            loss = torch.mean((q - target) ** 2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            q = torch.stack(circuit(angles, w), dim=1).cpu().numpy()
        A = np.c_[q, np.ones(len(q))]
        coef, *_ = np.linalg.lstsq(A, U, rcond=None)
        pred = A @ coef
        mode = "numpy-fallback"

    def r2(y, yhat):
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - y.mean(axis=0, keepdims=True)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    result = {
        "scope": "feasibility only; state-vector simulator; no quantum advantage claimed",
        "n_qubits": 3,
        "n_layers": n_layers,
        "n_samples": int(len(U)),
        "optimizer_steps": steps,
        "embedding": "AngleEmbedding(rotation='Y') on min-max rescaled latent * pi",
        "ansatz": "StronglyEntanglingLayers",
        "readout": "linear map of PauliZ expectations",
        "trainer": mode,
        "latent_rescale": {"lo": lo.tolist(), "span": span.tolist()},
        "pennylane_version": qml.__version__,
        "r2_latent_reconstruction_unit_box": r2(U, pred),
        "mse_latent_reconstruction_unit_box": float(np.mean((U - pred) ** 2)),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "quantum_feasibility.json").write_text(json.dumps(result, indent=2))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.6, 4.4))
        ax.scatter(U[:, 0], pred[:, 0], s=10, alpha=0.6, color="#8B5CF6")
        lim = [min(U[:, 0].min(), pred[:, 0].min()), max(U[:, 0].max(), pred[:, 0].max())]
        ax.plot(lim, lim, "--", color="#64748B", lw=1)
        ax.set_xlabel("target latent dim 1 (unit box)")
        ax.set_ylabel("3-qubit read-out")
        ax.set_title("PennyLane feasibility (3 qubits, simulator)")
        fig.tight_layout()
        fig.savefig(out / "figures" / "quantum_feasibility.png", dpi=300)
        plt.close(fig)
    except Exception:
        pass
    print(f"quantum feasibility: R2={result['r2_latent_reconstruction_unit_box']:.3f}")
    return result

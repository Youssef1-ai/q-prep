"""Scientific regression tests for the revised Q-PREP methodology.

Run with either of::

    python -m pytest tests -q
    python tests/test_physics.py

These tests are deliberately synthetic and fast; the full pipeline is tested by
``python evaluate.py --quick``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from molcompress.anomaly import evaluate_at_threshold, score_all, threshold_at_tpr  # noqa: E402
from molcompress.config import FEATURES, FEATURE_INDEX  # noqa: E402
from molcompress.data import _murcko, fit_scaler, make_splits  # noqa: E402
from molcompress.metrics import (  # noqa: E402
    bootstrap_improvement,
    paired_wilcoxon,
    per_molecule_mse,
    physical_gap_residual,
)
from molcompress.models import LinearAE, QPrepAE  # noqa: E402


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def synthetic_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gap = rng.uniform(1.0, 12.0, n)
    homo = rng.uniform(-10.0, -1.0, n)
    lumo = homo + gap
    u0 = rng.uniform(-420.0, -380.0, n)
    df = pd.DataFrame(
        {
            "gdb_index": np.arange(1, n + 1),
            "mol_id": [f"gdb_{i}" for i in range(1, n + 1)],
            "smiles": [f"C{i}" for i in range(n)],
            "A": rng.uniform(1.0, 10.0, n),
            "B": rng.uniform(0.2, 3.0, n),
            "C": rng.uniform(0.2, 2.0, n),
            "alpha": rng.uniform(30.0, 120.0, n),
            "homo": homo,
            "lumo": lumo,
            "gap": gap,
            "r2": rng.uniform(200.0, 1500.0, n),
            "zpve": rng.uniform(3.0, 7.0, n),
            "cv": rng.uniform(15.0, 45.0, n),
            "u0": u0,
        }
    )
    return df


# --------------------------------------------------------------------------- #
# Split / leakage
# --------------------------------------------------------------------------- #
def test_random_split_is_three_way_and_disjoint():
    df = synthetic_frame(1000)
    sp = make_splits(df, "random")
    tr, va, te = sp["train"], sp["val"], sp["test"]
    assert len(tr) + len(va) + len(te) == len(df)
    assert abs(len(va) - len(te)) <= 1
    assert not set(tr) & set(va)
    assert not set(tr) & set(te)
    assert not set(va) & set(te)


def test_scaffold_split_never_shares_a_scaffold():
    df = synthetic_frame(900)
    # 30 scaffolds of 30 molecules each
    df["scaffold_group"] = [f"scaf{i // 30}" for i in range(len(df))]
    sp = make_splits(df, "scaffold")
    g = df["scaffold_group"].to_numpy()
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(g[sp[a]]) & set(g[sp[b]])


def test_murcko_handles_acyclic_and_unparsable():
    s, g = _murcko("CCO", 7)
    assert s == "" and g == "ACYCLIC::7"
    s, g = _murcko(None, 8)
    assert s == "" and g == "UNPARSED::8"


# --------------------------------------------------------------------------- #
# Scaling is train-only
# --------------------------------------------------------------------------- #
def test_scaler_is_fit_on_training_rows_only():
    df = synthetic_frame(500)
    sp = make_splits(df, "random")
    scaler, bounds, arrays = fit_scaler(df.copy(), sp, "random")
    # training rows are standardised to ~zero mean / unit variance
    assert np.allclose(arrays["train"].mean(axis=0), 0.0, atol=1e-8)
    assert np.allclose(arrays["train"].std(axis=0, ddof=0), 1.0, atol=1e-6)
    # mutating held-out rows must not move the stored training statistics
    before = scaler.mean_.copy()
    altered = df.copy()
    altered.loc[sp["test"], "alpha"] = 1e6
    fit_scaler(altered, sp, "random")
    assert np.allclose(scaler.mean_, before)


# --------------------------------------------------------------------------- #
# Physical residuals are unsigned
# --------------------------------------------------------------------------- #
def test_gap_residual_is_unsigned():
    X = np.zeros((2, len(FEATURES)))
    i = FEATURE_INDEX
    # molecule 0: gap above (lumo - homo); molecule 1: gap below
    X[0, i["homo"]], X[0, i["lumo"]], X[0, i["gap"]] = -6.0, 0.0, 7.0
    X[1, i["homo"]], X[1, i["lumo"]], X[1, i["gap"]] = -6.0, 0.0, 5.0
    r = physical_gap_residual(X)
    assert np.all(r >= 0)
    assert np.allclose(r, [1.0, 1.0])


def test_anomaly_scores_are_non_negative():
    Xp = synthetic_frame(50)
    X = Xp[FEATURES].to_numpy(float)
    Z = X[:, :3]
    mu = Z.mean(axis=0)
    cov_inv = np.linalg.pinv(np.cov(Z, rowvar=False) + np.eye(3) * 1e-6)
    scores = score_all(X, X, X, X, Z, mu, cov_inv)
    for name, s in scores.items():
        assert np.all(s >= 0), name


# --------------------------------------------------------------------------- #
# Model contract
# --------------------------------------------------------------------------- #
def test_architecture_is_11_64_32_3_and_linear_output():
    model = QPrepAE(d_in=11, d_lat=3, hidden=(64, 32))
    x = torch.randn(16, 11)
    x_hat, z, s = model(x)
    assert x_hat.shape == (16, 11)
    assert z.shape == (16, 3)
    assert s.shape == (16,)
    assert isinstance(model.decoder[-1], torch.nn.Linear)
    assert all(isinstance(m, torch.nn.SiLU) for m in [model.encoder[1], model.encoder[3]])
    n_linear = sum(1 for m in model.modules() if isinstance(m, torch.nn.Linear))
    assert n_linear == 8  # encoder 3 + decoder 3 + entropy head 2


def test_linear_ae_bottleneck_is_three():
    model = LinearAE(d_in=11, d_lat=3)
    x_hat, z, s = model(torch.randn(4, 11))
    assert x_hat.shape == (4, 11) and z.shape == (4, 3) and s.shape == (4,)


def test_unscale_is_differentiable_in_the_graph():
    model = QPrepAE(d_in=11, d_lat=3)
    model.feature_mean.copy_(torch.arange(11, dtype=torch.float32))
    model.feature_scale.copy_(torch.full((11,), 2.0))
    x = torch.randn(5, 11, requires_grad=True)
    phys = model.unscale(x)
    phys.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def test_threshold_at_tpr_hits_target_on_positives():
    rng = np.random.default_rng(0)
    pos = rng.normal(5.0, 1.0, 10_000)
    thr = threshold_at_tpr(np.zeros(100), pos, tpr=0.95)
    m = evaluate_at_threshold(np.ones(len(pos)), pos, thr)
    assert 0.94 <= m["TPR"] <= 0.96


def test_paired_wilcoxon_and_bootstrap_shapes():
    rng = np.random.default_rng(1)
    a = rng.normal(1.0, 0.1, 500)
    b = rng.normal(1.5, 0.1, 500)
    w = paired_wilcoxon(a, b)
    assert 0.0 <= w["p_value"] <= 1.0
    boot = bootstrap_improvement(a, b, n_boot=200)
    assert boot["ci95_low_percent"] <= boot["improvement_percent"] <= boot["ci95_high_percent"]
    assert np.allclose(per_molecule_mse(a.reshape(-1, 1), b.reshape(-1, 1)), (a - b) ** 2)


def test_entropy_is_derived_from_independent_qm9_columns():
    from molcompress.physics import (
        entropy_ha_per_k,
        entropy_j_mol_k,
        gap_identity_residual_ev,
        gibbs_from_enthalpy_entropy,
    )

    h = np.array([-76.4, -77.0])
    g = np.array([-76.5, -77.2])
    s_ha = entropy_ha_per_k(h, g)
    assert np.allclose(s_ha, (h - g) / 298.15)
    assert np.allclose(gibbs_from_enthalpy_entropy(h, s_ha), g)
    s_j = entropy_j_mol_k(h, g)
    assert np.all(s_j > 0)
    assert np.all(gap_identity_residual_ev(np.array([6.0]), np.array([1.0]), np.array([-6.0])) >= 0)


def test_entropy_is_not_one_of_the_model_inputs():
    from molcompress.config import FEATURES

    assert "s_entropy_j_mol_k" not in FEATURES
    assert "h298" not in FEATURES and "g298" not in FEATURES
    assert len(FEATURES) == 11


# --------------------------------------------------------------------------- #
# Standalone runner
# --------------------------------------------------------------------------- #
def main() -> None:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} tests passed")


if __name__ == "__main__":
    main()

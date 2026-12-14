"""Recompute anomaly ROC/PR curves from saved checkpoints for the dashboard.

The main pipeline evaluates the detectors once and saves PNG figures plus the
metric table.  The dashboard also wants the raw curves, so this script reloads
the deterministic artefacts (splits, scalers, checkpoints, corruption seed) and
writes one CSV per (split, model, task, detector) under ``results_revised/anomaly``.

It trains nothing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from molcompress.anomaly import (  # noqa: E402
    DETECTORS,
    curves,
    latent_stats,
    make_test_corruptions,
    score_all,
)
from molcompress.config import RESULTS_DIR, SEEDS, FEATURE_INDEX  # noqa: E402
from molcompress.data import attach_scaffolds, load_dataset  # noqa: E402
from molcompress.models import load_checkpoint, predict_autoencoder  # noqa: E402
from molcompress.pipeline import _clip_array, prepare_context  # noqa: E402

RES = Path(RESULTS_DIR)
GRID = np.linspace(0.0, 1.0, 101)


def _model_fns(ctx, split, runs: pd.DataFrame):
    """Return model_key -> callable(X_scaled) -> (x_hat, z, s_hat)."""
    fns = {}

    pca_path = RES / "checkpoints" / f"{split}_pca.joblib"
    if pca_path.is_file():
        pca = joblib.load(pca_path)
        fns["pca"] = lambda Xs: (
            pca.inverse_transform(pca.transform(Xs)),
            pca.transform(Xs),
            np.zeros(len(Xs)),
        )

    kpca_path = RES / "checkpoints" / f"{split}_kpca.joblib"
    if kpca_path.is_file():
        kp = joblib.load(kpca_path)
        fns["kpca"] = lambda Xs: (
            kp.inverse_transform(kp.transform(Xs)),
            kp.transform(Xs),
            np.zeros(len(Xs)),
        )

    if "partition" in runs.columns:
        sub = runs[(runs["split"] == split) & (runs["partition"] == "val")]
    else:
        sub = runs[runs["split"] == split]
    lam_csv = RES / "tables" / f"{split}_lambda_sweep.csv"
    selected_lam = None
    if lam_csv.is_file():
        lt = pd.read_csv(lam_csv)
        selected_lam = float(lt.loc[lt["selected"], "lambda"].iloc[0])
    for key, cond in (
        ("vanilla", (sub["model"] == "vanilla")),
        ("qprep", (sub["model"] == "qprep")),
    ):
        cand = sub[cond]
        if key == "qprep" and selected_lam is not None:
            cand = cand[np.isclose(cand["lambda"], selected_lam)]
        if not len(cand):
            continue
        best = cand.sort_values("recon_mse_standardized").iloc[0]
        seed = int(best["seed"])
        lam = float(best["lambda"])
        name = f"vanilla_lam0_seed{seed}.pt" if key == "vanilla" else f"qprep_lam{lam:g}_seed{seed}.pt"
        path = RES / "checkpoints" / split / name
        if not path.is_file():
            continue
        model, _ = load_checkpoint(path)
        fns[key] = (lambda m: (lambda Xs: predict_autoencoder(m, Xs)))(model)
    return fns


def _scores(ctx, fn, X_phys, mu, cov_inv):
    Xp = _clip_array(X_phys, ctx.clip_bounds)
    Xs = ctx.scaler.transform(Xp)
    Xhat_s, Z, _ = fn(Xs)
    Xhat_p = ctx.scaler.inverse_transform(Xhat_s)
    return score_all(Xp, Xhat_p, Xs, Xhat_s, Z, mu, cov_inv)


def _interp(x, y):
    # x must be increasing for np.interp
    return np.interp(GRID, x, y)


def main() -> None:
    global RES
    ap = argparse.ArgumentParser(description="Recompute anomaly curve CSVs from checkpoints.")
    ap.add_argument("--src", default=str(RES), help="run directory (default: results_revised)")
    args = ap.parse_args()
    RES = Path(args.src).resolve()

    df = attach_scaffolds(load_dataset())
    runs = pd.read_csv(RES / "tables" / "runs_all.csv")
    anomaly = pd.read_csv(RES / "anomaly" / "anomaly_metrics.csv")
    out = RES / "anomaly"
    out.mkdir(parents=True, exist_ok=True)

    for split in ("random", "scaffold"):
        if not (RES / "splits" / f"{split}_indices.npz").is_file():
            continue
        print(f"split: {split}")
        ctx = prepare_context(df, split, RES)
        tr, va, te = ctx.splits["train"], ctx.splits["val"], ctx.splits["test"]
        sub_an = anomaly[anomaly["split"] == split]
        if not len(sub_an):
            continue
        n_per_task = int(sub_an[sub_an["task"] == "A"]["n_pos"].max())
        corrupt = make_test_corruptions(
            ctx.X_phys[te], ctx.X_phys[va], ctx.train_std,
            n_per_task=n_per_task, seed=SEEDS[0] + 11,
        )
        fns = _model_fns(ctx, split, runs)
        for model_key, fn in fns.items():
            mu, cov_inv = latent_stats(fn(ctx.X_scaled[tr])[1])
            clean_val = _scores(ctx, fn, ctx.X_phys[va], mu, cov_inv)
            clean_test = _scores(ctx, fn, ctx.X_phys[te], mu, cov_inv)

            # Per-molecule clean test scores for the audit trail.
            scores_df = pd.DataFrame({
                "mol_id": df.iloc[te]["mol_id"].to_numpy(),
                "gdb_index": df.iloc[te]["gdb_index"].to_numpy(),
            })
            for det in DETECTORS:
                scores_df[det] = clean_test[det]
            scores_df.to_csv(out / f"scores_{split}_{model_key}.csv", index=False)

            for task in ("A", "B", "all"):
                pos_test = _scores(ctx, fn, corrupt["test"][task]["X"], mu, cov_inv)
                y = np.r_[np.zeros(len(ctx.X_phys[te])), np.ones(len(pos_test["rule_gap"]))]
                for det in DETECTORS:
                    s_test = np.r_[clean_test[det], pos_test[det]]
                    c = curves(y, s_test)
                    # ROC is already on an increasing FPR grid.  The PR curve
                    # comes out with recall decreasing, so reverse it before
                    # interpolating onto the 0..1 grid used by the dashboard.
                    fpr = np.minimum(np.maximum.accumulate(c["fpr"]), 1.0)
                    rec = c["recall"][::-1]
                    prec = c["precision"][::-1]
                    dfc = pd.DataFrame({
                        "fpr": GRID,
                        "tpr": _interp(fpr, c["tpr"]),
                        "recall": GRID,
                        "precision": _interp(rec, prec),
                        "detector": det,
                    })
                    dfc.to_csv(
                        out / f"curves_{split}_{model_key}_{task}_{det}.csv",
                        index=False,
                    )
        print(f"  wrote curves for {sorted(fns)}")

    print("done ->", out)


if __name__ == "__main__":
    main()

"""End-to-end P0/P1 experiment pipeline for Q-PREP.

Run the full study:

    python evaluate.py --data data/qm9_with_smiles.csv

Everything is written under ``results_revised/``.  The pipeline is deliberately
explicit about what is fitted where:

* StandardScaler + A/B/C clip bounds: train partition only.
* Kernel-PCA gamma: validation partition only.
* Q-PREP lambda and anomaly thresholds: validation partition only.
* Test partition: opened once, for final metrics/figures.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .anomaly import (
    DETECTORS,
    TASKS,
    curves,
    detection_metrics,
    latent_stats,
    make_test_corruptions,
    score_all,
)
from .baselines import KernelPCABaseline, PCABaseline, train_linear_ae, tune_kernel_pca
from .config import (
    ABLATIONS,
    ANOMALY_THRESHOLD_TPR,
    DATA_DIR,
    DEFAULT_LAMBDA,
    FEATURES,
    FEATURE_INDEX,
    FEATURE_DESCRIPTIONS,
    FRACTIONS,
    LAMBDAS,
    RESULTS_DIR,
    SEEDS,
    SIGNED_FEATURES,
    SPLIT_SEED,
    STABILITY_GAP_EV,
    T_REF,
    UNITS,
)
from .data import (
    attach_scaffolds,
    check_identity_noise,
    dataset_audit,
    entropy_target,
    feature_table,
    fit_scaler,
    load_dataset,
    make_splits,
)
from .metrics import (
    bootstrap_improvement,
    gap_summary,
    holm_correction,
    mean_sd,
    paired_wilcoxon,
    per_descriptor_table,
    per_molecule_mse,
    physical_gap_residual,
    reconstruction_summary,
)
from .models import (
    QPrepAE,
    TrainConfig,
    TrainHistory,
    load_checkpoint,
    predict_autoencoder,
    save_checkpoint,
    set_physical_buffers,
    train_autoencoder,
)
from .probe import run_probes

MODEL_LABELS = {
    "pca": "PCA (3 components)",
    "linear": "Linear AE (3D)",
    "kpca": "Kernel PCA (RBF, 3 components)",
    "vanilla": "Vanilla AE (lambda=0)",
    "qprep": "Q-PREP (Physics-Regularized AE)",
    "recon_only": "Ablation: reconstruction only",
    "recon+gap": "Ablation: reconstruction + gap",
    "recon+thermo": "Ablation: reconstruction + entropy",
    "all": "Ablation: all terms",
}
PLOT_COLORS = {
    "pca": "#38BDF8",
    "linear": "#A78BFA",
    "kpca": "#F59E0B",
    "vanilla": "#94A3B8",
    "qprep": "#10B981",
    "recon_only": "#94A3B8",
    "recon+gap": "#38BDF8",
    "recon+thermo": "#F59E0B",
    "all": "#10B981",
}
DETECTOR_LABELS = {
    "rule_gap": "Rule-based algebraic check",
    "spe": "Reconstruction SPE",
    "mahal": "Latent Mahalanobis",
    "gap_resid": "Post-reconstruction gap residual",
}
DETECTOR_COLORS = {
    "rule_gap": "#F43F5E",
    "spe": "#38BDF8",
    "mahal": "#A78BFA",
    "gap_resid": "#10B981",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _clip_array(X: np.ndarray, clip_bounds: Dict[str, Tuple[float, float]]) -> np.ndarray:
    X = np.array(X, dtype=float, copy=True)
    for name, (lo, hi) in clip_bounds.items():
        X[:, FEATURE_INDEX[name]] = np.clip(X[:, FEATURE_INDEX[name]], lo, hi)
    return X


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _release_old_results(out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        # Keep the directory but archive the previous run for auditability.
        stamp = time.strftime("%Y%m%d_%H%M%S")
        old = out_dir.parent / f"{out_dir.name}_previous_{stamp}"
        shutil.move(str(out_dir), str(old))
        print(f"archived previous results -> {old.name}")


@dataclass
class SplitContext:
    name: str
    splits: Dict[str, np.ndarray]
    scaler: StandardScaler
    clip_bounds: Dict[str, Tuple[float, float]]
    X_phys: np.ndarray
    X_scaled: np.ndarray
    entropy_scaled: np.ndarray
    entropy_true: np.ndarray
    entropy_mean: float
    entropy_scale: float
    gap_scale: float
    train_std: np.ndarray


def prepare_context(df: pd.DataFrame, split_name: str, out_dir: Path | None) -> SplitContext:
    splits = make_splits(df, split_name, out_dir=out_dir, seed=SPLIT_SEED)
    scaler, clip_bounds, arrays = fit_scaler(df, splits, split_name, out_dir=out_dir)
    X_phys = _clip_array(df[FEATURES].to_numpy(dtype=float), clip_bounds)
    X_scaled = scaler.transform(X_phys)
    ent_true = df["s_entropy_j_mol_k"].to_numpy(dtype=float)
    ent_scaler = StandardScaler().fit(ent_true[splits["train"]].reshape(-1, 1))
    ent_scaled = ent_scaler.transform(ent_true.reshape(-1, 1)).ravel()
    train_gap = X_phys[splits["train"]][:, FEATURE_INDEX["gap"]]
    # The gap identity is enforced at the scale of one training-set standard
    # deviation of the HOMO-LUMO gap (2-3 eV), floor 0.1 eV.  Normalising by
    # the ~1e-5 eV numerical noise floor of the identity would make every
    # lambda in the sweep numerically equivalent.
    gap_scale = max(float(np.std(train_gap, ddof=1)), 0.1)
    train_std = np.std(X_phys[splits["train"]], axis=0, ddof=1)
    return SplitContext(
        name=split_name,
        splits=splits,
        scaler=scaler,
        clip_bounds=clip_bounds,
        X_phys=X_phys,
        X_scaled=X_scaled,
        entropy_scaled=ent_scaled,
        entropy_true=ent_true,
        entropy_mean=float(ent_scaler.mean_[0]),
        entropy_scale=float(ent_scaler.scale_[0]),
        gap_scale=gap_scale,
        train_std=train_std,
    )


def _metric_row(
    model: str,
    split: str,
    seed: int,
    lam: float,
    ablation: str,
    Xtrue_scaled: np.ndarray,
    Xhat_scaled: np.ndarray,
    Xtrue_phys: np.ndarray,
    Xhat_phys: np.ndarray,
    entropy_true: Optional[np.ndarray] = None,
    s_hat_scaled: Optional[np.ndarray] = None,
    entropy_mean: float = 0.0,
    entropy_scale: float = 1.0,
    best_epoch: int = 0,
    epochs: int = 0,
    partition: str = "",
) -> Dict:
    recon = reconstruction_summary(Xtrue_scaled, Xhat_scaled)
    gap = gap_summary(Xhat_phys, threshold_ev=0.05)
    row = {
        "model": model,
        "model_label": MODEL_LABELS.get(model, model),
        "split": split,
        "partition": partition,
        "seed": int(seed),
        "lambda": float(lam),
        "ablation": ablation,
        **recon,
        **gap,
        "best_epoch": int(best_epoch),
        "epochs_run": int(epochs),
    }
    if entropy_true is not None and s_hat_scaled is not None:
        s_phys = s_hat_scaled * entropy_scale + entropy_mean
        row["entropy_MAE_j_mol_k"] = float(np.mean(np.abs(s_phys - entropy_true)))
        row["entropy_R2"] = float(
            1.0
            - np.sum((entropy_true - s_phys) ** 2)
            / max(np.sum((entropy_true - entropy_true.mean()) ** 2), 1e-12)
        )
    else:
        row["entropy_MAE_j_mol_k"] = float("nan")
        row["entropy_R2"] = float("nan")
    return row


def _plot_bar(
    table: pd.DataFrame,
    x: str,
    y: str,
    yerr: Optional[str],
    path: Path,
    title: str,
    ylabel: str,
    color_map: Optional[Dict[str, str]] = None,
    rotate: int = 20,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = [color_map.get(v, "#38BDF8") for v in table[x]] if color_map else "#38BDF8"
    ax.bar(
        np.arange(len(table)),
        table[y],
        yerr=table[yerr] if yerr else None,
        color=colors,
        capsize=4,
        edgecolor="#0F172A",
        linewidth=0.6,
    )
    ax.set_xticks(np.arange(len(table)))
    ax.set_xticklabels(table[x], rotation=rotate, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _json_safe(obj):
    """Recursively replace non-finite floats with None.

    ``json.dump`` emits bare ``NaN`` by default, which is not valid JSON and
    breaks strict readers (and the "no NaNs" acceptance check for the
    consolidated artefacts).
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            cv = _json_safe(v)
            if cv is not None:
                out[str(k)] = cv
        return out
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    return obj


# --------------------------------------------------------------------------- #
# Training helpers
# --------------------------------------------------------------------------- #
def _train_qprep(
    ctx: SplitContext,
    seed: int,
    lam_gap: float,
    lam_thermo: float,
    max_epochs: int,
    batch_size: int,
    patience: int,
    verbose: bool = False,
) -> Tuple[QPrepAE, TrainHistory]:
    model = QPrepAE(d_in=len(FEATURES), d_lat=3)
    set_physical_buffers(
        model,
        feature_mean=ctx.scaler.mean_,
        feature_scale=ctx.scaler.scale_,
        gap_scale=ctx.gap_scale,
        entropy_mean=ctx.entropy_mean,
        entropy_scale=ctx.entropy_scale,
    )
    cfg = TrainConfig(
        max_epochs=max_epochs,
        batch_size=batch_size,
        lr=1e-3,
        patience=patience,
        seed=seed,
        lam_gap=lam_gap,
        lam_thermo=lam_thermo,
        verbose=verbose,
    )
    tr, va = ctx.splits["train"], ctx.splits["val"]
    return train_autoencoder(
        model,
        ctx.X_scaled[tr],
        ctx.X_scaled[va],
        entropy_train=ctx.entropy_scaled[tr],
        entropy_val=ctx.entropy_scaled[va],
        cfg=cfg,
    )


def _history_from_payload(payload: Dict) -> TrainHistory:
    """Rebuild a :class:`TrainHistory` from a checkpoint payload."""
    h = payload.get("history") or {}
    return TrainHistory(
        train_loss=list(h.get("train_loss", [])),
        val_mse=list(h.get("val_mse", [])),
        val_gap=list(h.get("val_gap", [])),
        val_entropy=list(h.get("val_entropy", [])),
        best_epoch=int(h.get("best_epoch", 0)),
    )


def _resume_ae_checkpoint(
    path: Path,
    ctx: SplitContext,
    seed: int,
    split_name: str,
    lam_gap: Optional[float] = None,
    lam_thermo: Optional[float] = None,
    variant: Optional[str] = None,
) -> Optional[Tuple[QPrepAE, TrainHistory]]:
    """Load an already-trained checkpoint, or ``None`` if it must be retrained.

    A checkpoint is only reused when its recorded configuration matches the
    requested run (split, feature set, seed, physics weights).  Anything that
    does not match — or that fails to load — falls back to training, so a
    half-written file from a killed run can never poison the results.
    """
    if not path.is_file():
        return None
    try:
        model, payload = load_checkpoint(path)
        cfg = payload.get("config") or {}
        problems: List[str] = []
        if list(cfg.get("feature_names") or []) != list(FEATURES):
            problems.append("feature set")
        if int(cfg.get("seed", -1)) != int(seed):
            problems.append("seed")
        if cfg.get("split") not in (None, split_name):
            problems.append("split")
        if variant is not None and cfg.get("variant", variant) != variant:
            problems.append("variant")
        if lam_gap is not None and abs(float(cfg.get("lam_gap", lam_gap)) - float(lam_gap)) > 1e-9:
            problems.append("lam_gap")
        if lam_thermo is not None and abs(
            float(cfg.get("lam_thermo", lam_thermo)) - float(lam_thermo)
        ) > 1e-9:
            problems.append("lam_thermo")
        if "gap_scale" in payload and abs(
            float(payload["gap_scale"]) - float(ctx.gap_scale)
        ) > 1e-6:
            problems.append("scaler")
        if problems:
            print(f" [resume skipped: {'/'.join(problems)} mismatch]", end="")
            return None
        if not (payload.get("history") or {}).get("val_mse"):
            print(" [resume: no training history]", end="")
        model.eval()
        return model, _history_from_payload(payload)
    except Exception as exc:  # corrupt or partially written checkpoint
        print(f" [resume failed: {type(exc).__name__}; retraining]", end="")
        return None


def _evaluate_ae(
    model: QPrepAE,
    ctx: SplitContext,
    split: str,
    model_name: str,
    seed: int,
    lam: float,
    ablation: str,
    history: TrainHistory,
) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = ctx.splits[split]
    Xs = ctx.X_scaled[idx]
    Xp = ctx.X_phys[idx]
    Xhat_s, Z, s_hat_s = predict_autoencoder(model, Xs)
    Xhat_p = ctx.scaler.inverse_transform(Xhat_s)
    row = _metric_row(
        model_name, ctx.name, seed, lam, ablation,
        Xs, Xhat_s, Xp, Xhat_p,
        entropy_true=ctx.entropy_true[idx] if lam > 0 else None,
        s_hat_scaled=s_hat_s if lam > 0 else None,
        entropy_mean=ctx.entropy_mean, entropy_scale=ctx.entropy_scale,
        best_epoch=history.best_epoch, epochs=len(history.val_mse),
        partition=split,
    )
    return row, Xhat_s, Xhat_p, Z, s_hat_s


def _evaluate_baseline(
    ctx: SplitContext,
    split: str,
    model_name: str,
    Xhat_s: np.ndarray,
    Z: np.ndarray,
) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray]:
    idx = ctx.splits[split]
    Xs = ctx.X_scaled[idx]
    Xp = ctx.X_phys[idx]
    Xhat_p = ctx.scaler.inverse_transform(Xhat_s)
    row = _metric_row(
        model_name, ctx.name, 0, 0.0, "", Xs, Xhat_s, Xp, Xhat_p,
        best_epoch=0, epochs=0, partition=split,
    )
    return row, Xhat_p, Z, Xhat_s


# --------------------------------------------------------------------------- #
# Main study
# --------------------------------------------------------------------------- #
def run_study(
    data_path: str | Path | None = None,
    out_dir: str | Path = RESULTS_DIR,
    seeds: Sequence[int] = tuple(SEEDS),
    max_epochs: int = 200,
    batch_size: int = 2048,
    patience: int = 15,
    quick: bool = False,
    split_list: Sequence[str] = ("random", "scaffold"),
    max_rows: Optional[int] = None,
    n_boot: int = 2000,
    n_corrupt: int = 1500,
    kpca_max_train: int = 8000,
    skip_kpca: bool = False,
    skip_quantum: bool = False,
    resume: bool = False,
    verbose: bool = True,
) -> Dict:
    out = Path(out_dir)
    _ensure_dir(out)
    _ensure_dir(out / "tables")
    _ensure_dir(out / "figures")
    _ensure_dir(out / "checkpoints")
    _ensure_dir(out / "embeddings")
    _ensure_dir(out / "anomaly")
    _ensure_dir(out / "splits")
    _ensure_dir(out / "scalers")

    if resume:
        print(f"RESUME MODE: reusing checkpoints already present in {out}")

    df = load_dataset(data_path)
    if max_rows is not None and max_rows < len(df):
        # A deterministic stratified-by-index subsample for smoke runs only.
        rng = np.random.default_rng(SPLIT_SEED)
        keep = np.sort(rng.choice(len(df), size=max_rows, replace=False))
        df = df.iloc[keep].reset_index(drop=True)
        print(f"QUICK MODE: using {len(df):,} molecules")

    audit = dataset_audit(df)
    audit["identity_noise"] = check_identity_noise(df)
    audit["quick_mode"] = bool(quick)
    audit["seeds"] = list(seeds)
    audit["epochs"] = max_epochs
    audit["batch_size"] = batch_size
    feature_table().to_csv(out / "tables" / "feature_table.csv", index=False)
    audit["feature_table"] = feature_table().to_dict(orient="records")
    (out / "tables" / "dataset_audit.json").write_text(json.dumps(audit, indent=2))

    # Keep the uncharacterised audit list (indices only; no model data).
    raw = pd.read_csv(DATA_DIR / "qm9_with_smiles.csv", usecols=["gdb_index", "mol_id", "smiles", "uncharacterized"])
    raw.loc[raw["uncharacterized"].astype(bool)].to_csv(
        out / "tables" / "uncharacterized_molecules.csv", index=False
    )

    df = attach_scaffolds(df)

    all_rows: List[Dict] = []
    per_desc_rows: List[pd.DataFrame] = []
    comparison_rows: List[Dict] = []
    lambda_rows: List[Dict] = []
    ablation_rows: List[Dict] = []
    stats_rows: List[Dict] = []
    probe_rows: List[Dict] = []
    anomaly_rows: List[Dict] = []
    threshold_rows: List[Dict] = []
    embeddings: Dict[str, pd.DataFrame] = {}
    contexts: Dict[str, SplitContext] = {}
    split_summaries: Dict[str, Dict] = {}

    for split_name in split_list:
        print(f"\n{'=' * 78}\nSPLIT: {split_name}\n{'=' * 78}")
        ctx = prepare_context(df, split_name, out)
        contexts[split_name] = ctx
        tr, va, te = ctx.splits["train"], ctx.splits["val"], ctx.splits["test"]
        split_summaries[split_name] = {
            "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
            "n_scaffolds": int(df["scaffold_group"].nunique()),
            "gap_noise_floor_eV": audit["identity_noise"]["mean_abs_ev"],
        }

        # -------------------------------------------------------------- #
        # PCA
        # -------------------------------------------------------------- #
        pca_ckpt = out / "checkpoints" / f"{split_name}_pca.joblib"
        pca = None
        if resume and pca_ckpt.is_file():
            try:
                pca = PCABaseline(n_components=3)
                pca.model_ = joblib.load(pca_ckpt)
                print("PCA ... (resumed)")
            except Exception as exc:
                print(f"PCA ... (resume failed: {type(exc).__name__}; refitting)")
                pca = None
        if pca is None:
            print("PCA ...")
            pca = PCABaseline(n_components=3).fit(ctx.X_scaled[tr])
            joblib.dump(pca.model_, pca_ckpt)
        pca_rows, pca_pred = {}, {}
        for split in ("train", "val", "test"):
            Xhat, Z = pca.predict(ctx.X_scaled[ctx.splits[split]])
            row, Xhat_p, Z, Xhat_s = _evaluate_baseline(ctx, split, "pca", Xhat, Z)
            all_rows.append(row)
            pca_rows[split] = (row, Xhat_p, Z, Xhat_s)
        comparison_rows.append(_comparison_row(pca_rows, ctx, "pca", seeds))
        per_desc_rows.append(_per_desc(pca_rows, ctx, "pca"))

        # -------------------------------------------------------------- #
        # Kernel PCA (gamma tuned on validation)
        # -------------------------------------------------------------- #
        kpca_rows: Dict[str, Tuple] = {}
        kpca_ckpt = out / "checkpoints" / f"{split_name}_kpca.joblib"
        if not skip_kpca:
            if resume and kpca_ckpt.is_file():
                kpca = joblib.load(kpca_ckpt)
                print(f"Kernel PCA (RBF) ... (resumed, gamma={kpca.gamma:g})")
            else:
                print("Kernel PCA (RBF), gamma tuned on validation ...")
                kpca, gamma_rows = tune_kernel_pca(
                    ctx.X_scaled[tr], ctx.X_scaled[va],
                    gammas=(0.01, 0.05, 0.1, 0.5),
                    n_components=3, max_train=kpca_max_train, seed=0,
                )
                for r in gamma_rows:
                    r["split"] = split_name
                _save_table(pd.DataFrame(gamma_rows), out / "tables" / f"{split_name}_kpca_gamma.csv")
                joblib.dump(kpca, kpca_ckpt)
            for split in ("train", "val", "test"):
                Xhat, Z = kpca.predict(ctx.X_scaled[ctx.splits[split]])
                row, Xhat_p, Z, Xhat_s = _evaluate_baseline(ctx, split, "kpca", Xhat, Z)
                all_rows.append(row)
                kpca_rows[split] = (row, Xhat_p, Z, Xhat_s)
            comparison_rows.append(_comparison_row(kpca_rows, ctx, "kpca", seeds))
            per_desc_rows.append(_per_desc(kpca_rows, ctx, "kpca"))

        # -------------------------------------------------------------- #
        # Linear AE (5 seeds)
        # -------------------------------------------------------------- #
        print(f"Linear AE ({len(seeds)} seeds) ...")
        linear_rows: Dict[int, Dict[str, Tuple]] = {}
        for seed in seeds:
            linear_ckpt = out / "checkpoints" / split_name / f"linear_seed{seed}.pt"
            loaded = _resume_ae_checkpoint(
                linear_ckpt, ctx, seed, split_name,
            ) if resume else None
            if loaded is None:
                model, hist = train_linear_ae(
                    ctx.X_scaled[tr], ctx.X_scaled[va], ctx.scaler, ctx.gap_scale,
                    # A linear AE needs a longer budget than the nonlinear models to
                    # reach the PCA optimum; otherwise it is compared while underfit.
                    TrainConfig(max_epochs=max(400, max_epochs), batch_size=batch_size,
                                lr=1e-3, patience=max(40, patience), seed=seed),
                )
                save_checkpoint(
                    linear_ckpt,
                    model, ctx.scaler,
                    {"d_in": len(FEATURES), "d_lat": 3, "feature_names": FEATURES,
                     "model": "linear", "split": split_name, "seed": int(seed)},
                    hist,
                )
            else:
                model, hist = loaded
                print(f"  seed={seed} (resumed)")
            for split in ("train", "val", "test"):
                Xs = ctx.X_scaled[ctx.splits[split]]
                Xhat_s, Z, s_hat = predict_autoencoder(model, Xs)
                Xhat_p = ctx.scaler.inverse_transform(Xhat_s)
                row = _metric_row(
                    "linear", ctx.name, seed, 0.0, "", Xs, Xhat_s,
                    ctx.X_phys[ctx.splits[split]], Xhat_p,
                    best_epoch=hist.best_epoch, epochs=len(hist.val_mse),
                    partition=split,
                )
                all_rows.append(row)
                linear_rows.setdefault(seed, {})[split] = (row, Xhat_p, Z, Xhat_s)
        comparison_rows.append(_comparison_row(linear_rows, ctx, "linear", seeds))
        per_desc_rows.append(_per_desc(linear_rows, ctx, "linear"))

        # -------------------------------------------------------------- #
        # Lambda sweep + Vanilla + Q-PREP + ablation
        # -------------------------------------------------------------- #
        print("Q-PREP lambda sweep (5 seeds per lambda) ...")
        lambda_runs: Dict[float, Dict[int, Dict[str, Tuple]]] = {}
        for lam in LAMBDAS:
            if lam == 0.0:
                # Vanilla AE: identical architecture, no physics term.
                abbr = "vanilla"
            else:
                abbr = "qprep"
            per_lambda: Dict[int, Dict[str, Tuple]] = {}
            for seed in seeds:
                print(f"  lambda={lam:<5g} seed={seed} ...", end="", flush=True)
                name = f"{'vanilla' if lam == 0 else 'qprep'}_lam{lam:g}"
                lam_ckpt = out / "checkpoints" / split_name / f"{name}_seed{seed}.pt"
                loaded = _resume_ae_checkpoint(
                    lam_ckpt, ctx, seed, split_name, lam_gap=lam, lam_thermo=lam,
                ) if resume else None
                if loaded is None:
                    model, hist = _train_qprep(
                        ctx, seed, lam_gap=lam, lam_thermo=lam,
                        max_epochs=max_epochs, batch_size=batch_size, patience=patience,
                        verbose=False,
                    )
                    save_checkpoint(
                        lam_ckpt,
                        model, ctx.scaler,
                        {"d_in": len(FEATURES), "d_lat": 3, "feature_names": FEATURES,
                         "model": "vanilla" if lam == 0 else "qprep",
                         "split": split_name, "seed": int(seed),
                         "lambda": float(lam), "lam_gap": float(lam), "lam_thermo": float(lam)},
                        hist,
                    )
                else:
                    model, hist = loaded
                per_lambda[seed] = {}
                for split in ("train", "val", "test"):
                    row, Xhat_s, Xhat_p, Z, s_hat = _evaluate_ae(
                        model, ctx, split, "vanilla" if lam == 0 else "qprep",
                        seed, lam, "recon_only" if lam == 0 else "all", hist,
                    )
                    all_rows.append(row)
                    per_lambda[seed][split] = (row, Xhat_p, Z, Xhat_s, s_hat)
                    if split == "val":
                        lambda_rows.append({
                            "split": split_name, "lambda": float(lam), "seed": int(seed),
                            "val_recon_mse_standardized": row["recon_mse_standardized"],
                            "val_gap_violation_mean_ev": row["gap_violation_mean_ev"],
                        })
                print(f" val MSE={per_lambda[seed]['val'][0]['recon_mse_standardized']:.4f} "
                      f"gap={per_lambda[seed]['val'][0]['gap_violation_mean_ev']:.2e}")
            lambda_runs[lam] = per_lambda

        # Select lambda on validation only.
        lambda_table = pd.DataFrame(lambda_rows)
        lambda_table = lambda_table[lambda_table["split"] == split_name]
        lam_mean = (
            lambda_table.groupby("lambda")["val_recon_mse_standardized"]
            .agg(["mean", "std", "count"]).reset_index()
        )
        # Pre-registered rule: the *physics-regularised* operating point is the
        # lambda > 0 with the best validation reconstruction MSE.  lambda = 0 is
        # the Vanilla AE baseline and is reported separately; the unconstrained
        # optimum is recorded so that a lambda=0 win is visible rather than hidden.
        unconstrained = float(lam_mean.sort_values("mean").iloc[0]["lambda"])
        positive = lam_mean[lam_mean["lambda"] > 0]
        best_lam = float(positive.sort_values("mean").iloc[0]["lambda"])
        lam_mean["selected"] = np.isclose(lam_mean["lambda"], best_lam)
        lam_mean["unconstrained_optimum"] = np.isclose(lam_mean["lambda"], unconstrained)
        lam_mean["split"] = split_name
        _save_table(lam_mean, out / "tables" / f"{split_name}_lambda_sweep.csv")
        print(
            f"  selected lambda = {best_lam:g} (best lambda>0 on validation MSE); "
            f"unconstrained optimum = {unconstrained:g}"
        )

        # Vanilla = lambda 0; Q-PREP = best lambda (all terms).
        vanilla_runs = lambda_runs[0.0]
        qprep_runs = lambda_runs[best_lam]
        comparison_rows.append(_comparison_row(vanilla_runs, ctx, "vanilla", seeds))
        comparison_rows.append(_comparison_row(qprep_runs, ctx, "qprep", seeds))
        per_desc_rows.append(_per_desc(vanilla_runs, ctx, "vanilla"))
        per_desc_rows.append(_per_desc(qprep_runs, ctx, "qprep"))

        # Ablation at the selected lambda.
        print("Ablation (5 seeds) ...")
        ablation_runs: Dict[str, Dict[int, Dict[str, Tuple]]] = {}
        ablation_runs["recon_only"] = vanilla_runs
        ablation_runs["all"] = qprep_runs
        for variant in ("recon+gap", "recon+thermo"):
            per_variant: Dict[int, Dict[str, Tuple]] = {}
            for seed in seeds:
                print(f"  {variant} seed={seed} ...", end="", flush=True)
                lam_gap = best_lam if variant in ("recon+gap", "all") else 0.0
                lam_thermo = best_lam if variant in ("recon+thermo", "all") else 0.0
                abl_ckpt = (
                    out / "checkpoints" / split_name
                    / f"{variant.replace('+','_')}_seed{seed}.pt"
                )
                loaded = _resume_ae_checkpoint(
                    abl_ckpt, ctx, seed, split_name,
                    lam_gap=lam_gap, lam_thermo=lam_thermo, variant=variant,
                ) if resume else None
                if loaded is None:
                    model, hist = _train_qprep(
                        ctx, seed, lam_gap=lam_gap, lam_thermo=lam_thermo,
                        max_epochs=max_epochs, batch_size=batch_size, patience=patience,
                    )
                    save_checkpoint(
                        abl_ckpt,
                        model, ctx.scaler,
                        {"d_in": len(FEATURES), "d_lat": 3, "feature_names": FEATURES,
                         "model": "ablation", "variant": variant, "split": split_name,
                         "seed": int(seed), "lambda": float(best_lam)},
                        hist,
                    )
                else:
                    model, hist = loaded
                per_variant[seed] = {}
                for split in ("train", "val", "test"):
                    row, Xhat_s, Xhat_p, Z, s_hat = _evaluate_ae(
                        model, ctx, split, variant, seed, best_lam, variant, hist,
                    )
                    all_rows.append(row)
                    per_variant[seed][split] = (row, Xhat_p, Z, Xhat_s, s_hat)
                print(f" val MSE={per_variant[seed]['val'][0]['recon_mse_standardized']:.4f}")
            ablation_runs[variant] = per_variant

        # Ablation summary (mean ± s.d. over seeds).
        for variant in ABLATIONS:
            runs = ablation_runs[variant]
            if not runs:
                continue
            rows = [runs[s]["test"][0] for s in seeds]
            ablation_rows.append({
                "split": split_name,
                "variant": variant,
                "model_label": MODEL_LABELS.get(variant, variant),
                "lambda": float(best_lam),
                **{f"test_mse_{k}": mean_sd([r["recon_mse_standardized"] for r in rows])[k] for k in ("mean", "sd")},
                **{f"test_gap_{k}": mean_sd([r["gap_violation_mean_ev"] for r in rows])[k] for k in ("mean", "sd")},
                **{f"test_entropy_{k}": mean_sd([r["entropy_MAE_j_mol_k"] for r in rows])[k] for k in ("mean", "sd")},
            })

        # -------------------------------------------------------------- #
        # Statistical comparison
        # -------------------------------------------------------------- #
        print("Paired Wilcoxon + bootstrap CI ...")
        err_q = np.mean([per_molecule_mse(ctx.X_scaled[te], qprep_runs[s]["test"][3]) for s in seeds], axis=0)
        baselines = {
            "pca": pca_rows,
            "kpca": kpca_rows if not skip_kpca else None,
            "vanilla": vanilla_runs,
        }
        pvals, tests = [], []
        for base_name, runs in baselines.items():
            if runs is None:
                continue
            if base_name in ("pca", "kpca"):
                err_b = per_molecule_mse(ctx.X_scaled[te], runs["test"][3])
            else:
                err_b = np.mean([per_molecule_mse(ctx.X_scaled[te], runs[s]["test"][3]) for s in seeds], axis=0)
            w = paired_wilcoxon(err_q, err_b)
            b = bootstrap_improvement(err_q, err_b, n_boot=n_boot, seed=7)
            row = {
                "split": split_name,
                "comparison": f"Q-PREP vs {MODEL_LABELS.get(base_name, base_name)}",
                "baseline": base_name,
                **w,
                **b,
            }
            tests.append(row)
            pvals.append(w["p_value"])
        if tests:
            for row, p_adj in zip(tests, holm_correction(pvals)):
                row["p_value_holm"] = float(p_adj)
            stats_rows.extend(tests)

        # -------------------------------------------------------------- #
        # Downstream 3D latent probes
        # -------------------------------------------------------------- #
        print("Downstream Ridge probes ...")
        gap_all = ctx.X_phys[:, FEATURE_INDEX["gap"]]
        u0_all = ctx.X_phys[:, FEATURE_INDEX["u0"]]
        # Probe every model that produces a 3D latent, including Q-PREP itself.
        # (The statistical-test dict above intentionally omits the linear AE;
        # reusing it here silently dropped Q-PREP and Linear AE from the probe.)
        probe_models = {
            "pca": pca_rows,
            "kpca": kpca_rows if not skip_kpca else None,
            "linear": linear_rows,
            "vanilla": vanilla_runs,
            "qprep": qprep_runs,
        }
        for base_name, runs in probe_models.items():
            if runs is None:
                continue
            if base_name in ("pca", "kpca"):
                Ztr = runs["train"][2]
                Zte = runs["test"][2]
                probe = run_probes(Ztr, Zte, gap_all[tr], gap_all[te], u0_all[tr], u0_all[te])
                for target, vals in probe.items():
                    for metric, value in vals.items():
                        probe_rows.append({
                            "split": split_name,
                            "model": base_name,
                            "model_label": MODEL_LABELS[base_name],
                            "target": target,
                            "metric": metric,
                            "mean": float(value),
                            "sd": 0.0,
                            "n_seeds": 1,
                        })
            else:
                for target in ("gap", "u0_thermodynamic_stability", "binary_stability"):
                    vals_list = []
                    for s in seeds:
                        Ztr = runs[s]["train"][2]
                        Zte = runs[s]["test"][2]
                        p = run_probes(Ztr, Zte, gap_all[tr], gap_all[te], u0_all[tr], u0_all[te])
                        vals_list.append(p[target])
                    for key in vals_list[0]:
                        mean = float(np.nanmean([v[key] for v in vals_list]))
                        sd = float(np.nanstd([v[key] for v in vals_list], ddof=1))
                        probe_rows.append({"split": split_name, "model": base_name,
                                           "model_label": MODEL_LABELS[base_name],
                                           "target": target, "metric": key,
                                           "mean": mean, "sd": sd, "n_seeds": len(seeds)})

        # -------------------------------------------------------------- #
        # Anomaly / OOD detection
        # -------------------------------------------------------------- #
        print("Anomaly/OOD detection (val-calibrated, abs scores) ...")
        n_corr = int(n_corrupt if not quick else min(n_corrupt, 200))
        corrupt = make_test_corruptions(
            ctx.X_phys[te], ctx.X_phys[va], ctx.train_std,
            n_per_task=n_corr, seed=SEEDS[0] + 11,
        )
        model_preds = _prepare_anomaly_models(
            ctx, out, split_name, seeds, pca, pca_rows,
            kpca_rows if not skip_kpca else None,
            vanilla_runs, qprep_runs,
        )
        for model_key, pred_fn in model_preds.items():
            print(f"  detectors for {model_key} ...")
            train_Z = pred_fn(ctx.X_scaled[tr])[1]
            mu, cov_inv = latent_stats(train_Z)
            clean_val = _scores_for(ctx, pred_fn, ctx.X_phys[va], ctx.scaler, ctx.clip_bounds, mu, cov_inv)
            clean_test = _scores_for(ctx, pred_fn, ctx.X_phys[te], ctx.scaler, ctx.clip_bounds, mu, cov_inv)
            for task in TASKS:
                pos_val = _scores_for(ctx, pred_fn, corrupt["val"][task]["X"], ctx.scaler, ctx.clip_bounds, mu, cov_inv)
                pos_test = _scores_for(ctx, pred_fn, corrupt["test"][task]["X"], ctx.scaler, ctx.clip_bounds, mu, cov_inv)
                y = np.r_[np.zeros(len(ctx.X_phys[te])), np.ones(len(pos_test["rule_gap"]))]
                for det in DETECTORS:
                    s_val_pos = pos_val[det]
                    s_test = np.r_[clean_test[det], pos_test[det]]
                    m = detection_metrics(
                        y, s_test, clean_val[det], s_val_pos,
                        tpr_target=ANOMALY_THRESHOLD_TPR,
                    )
                    anomaly_rows.append({
                        "split": split_name, "model": model_key,
                        "model_label": MODEL_LABELS.get(model_key, model_key),
                        "task": task, "detector": det,
                        "detector_label": DETECTOR_LABELS[det],
                        **m,
                    })
                    threshold_rows.append({
                        "split": split_name, "model": model_key, "task": task,
                        "detector": det, "threshold_95TPR": m["threshold_95TPR"],
                        "youden_threshold": m["youden_threshold"],
                    })
                    if model_key == "qprep":
                        c = curves(y, s_test)
                        _plot_anomaly_curve(c, det, f"{split_name} / Task {task}", out, n_neg=len(clean_test[det]), n_pos=len(pos_test[det]))
            # 3D-like detector comparison plot for Q-PREP
        # Save test embeddings for dashboard.
        embeddings[split_name] = _build_embeddings(ctx, df, pca_rows, kpca_rows if not skip_kpca else None, vanilla_runs, qprep_runs, seeds)
        embeddings[split_name].to_csv(out / "embeddings" / f"{split_name}_test_embeddings.csv", index=False)

        # Per-split plots.
        _plot_split_figures(ctx, out, comparison_rows, ablation_rows, lambda_table, per_desc_rows, probe_rows)

    # ------------------------------------------------------------------ #
    # Persist all tables
    # ------------------------------------------------------------------ #
    rows_df = pd.DataFrame(all_rows)
    _save_table(rows_df, out / "tables" / "runs_all.csv")
    comparison = pd.DataFrame(comparison_rows)
    _save_table(comparison, out / "tables" / "model_comparison.csv")
    per_desc = pd.concat(per_desc_rows, ignore_index=True) if per_desc_rows else pd.DataFrame()
    _save_table(per_desc, out / "tables" / "per_descriptor_table.csv")
    lambda_df = pd.DataFrame(lambda_rows) if lambda_rows else pd.DataFrame()
    _save_table(lambda_df, out / "tables" / "lambda_sweep_all.csv")
    ablation = pd.DataFrame(ablation_rows) if ablation_rows else pd.DataFrame()
    _save_table(ablation, out / "tables" / "ablation.csv")
    stats = pd.DataFrame(stats_rows) if stats_rows else pd.DataFrame()
    _save_table(stats, out / "tables" / "statistical_tests.csv")
    probe = pd.DataFrame(probe_rows) if probe_rows else pd.DataFrame()
    _save_table(probe, out / "tables" / "downstream_probe.csv")
    anomaly_df = pd.DataFrame(anomaly_rows) if anomaly_rows else pd.DataFrame()
    _save_table(anomaly_df, out / "anomaly" / "anomaly_metrics.csv")
    _save_table(pd.DataFrame(threshold_rows), out / "anomaly" / "thresholds.csv")

    # Summary JSON
    summary = _build_summary(
        audit, split_summaries, rows_df, comparison, per_desc, ablation, stats, probe, anomaly_df, lambda_df
    )
    (out / "metrics.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False)
    )
    _write_summary_md(out, summary, audit, comparison, ablation, stats, probe, anomaly_df)
    print(f"\nAll results written to {out}")

    # Optional quantum feasibility demo.
    if not skip_quantum:
        try:
            from .quantum_demo import run_quantum_demo
            run_quantum_demo(out, embeddings, n_samples=200)
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f"Quantum demo skipped/failed: {exc}")

    return summary


# --------------------------------------------------------------------------- #
# Comparison / table helpers
# --------------------------------------------------------------------------- #
def _comparison_row(runs: Dict, ctx: SplitContext, name: str, seeds: Sequence[int]) -> Dict:
    def collect(split: str, key: str):
        vals = []
        if name in ("pca", "kpca"):
            vals = [runs[split][0][key]]
        else:
            vals = [runs[s][split][0][key] for s in seeds if s in runs]
        return mean_sd(vals)

    return {
        "split": ctx.name,
        "model": name,
        "model_label": MODEL_LABELS.get(name, name),
        "test_mse_mean": collect("test", "recon_mse_standardized")["mean"],
        "test_mse_sd": collect("test", "recon_mse_standardized")["sd"],
        "val_mse_mean": collect("val", "recon_mse_standardized")["mean"],
        "val_mse_sd": collect("val", "recon_mse_standardized")["sd"],
        "test_rmse_mean": collect("test", "recon_rmse_standardized")["mean"],
        "test_rmse_sd": collect("test", "recon_rmse_standardized")["sd"],
        "test_gap_mean_ev": collect("test", "gap_violation_mean_ev")["mean"],
        "test_gap_sd_ev": collect("test", "gap_violation_mean_ev")["sd"],
        "test_gap_p95_ev": collect("test", "gap_violation_p95_ev")["mean"],
        "test_entropy_mae_mean": collect("test", "entropy_MAE_j_mol_k")["mean"],
        "test_entropy_mae_sd": collect("test", "entropy_MAE_j_mol_k")["sd"],
        "n_seeds": int(len(seeds)) if name not in ("pca", "kpca") else 1,
    }


def _per_desc(runs: Dict, ctx: SplitContext, name: str) -> pd.DataFrame:
    split = "test"
    if name in ("pca", "kpca"):
        Xhat_p = runs[split][1]
        Xhat_s = runs[split][3]
    else:
        seeds = list(runs.keys())
        Xhat_s = np.mean([runs[s][split][3] for s in seeds], axis=0)
        Xhat_p = np.mean([runs[s][split][1] for s in seeds], axis=0)
    Xp = ctx.X_phys[ctx.splits[split]]
    tab = per_descriptor_table(Xp, Xhat_p, FEATURES, UNITS)
    tab.insert(0, "model", name)
    tab.insert(0, "split", ctx.name)
    return tab


def _prepare_anomaly_models(
    ctx: SplitContext,
    out_dir: Path,
    split_name: str,
    seeds: Sequence[int],
    pca: PCABaseline,
    pca_rows: Dict,
    kpca_rows: Optional[Dict],
    vanilla_runs: Dict,
    qprep_runs: Dict,
) -> Dict[str, callable]:
    """Return model-key -> function(X_scaled) -> (x_hat_scaled, z, s_hat)."""
    models: Dict[str, callable] = {}
    models["pca"] = lambda Xs: (
        pca.inverse_transform(pca.transform(Xs)),
        pca.transform(Xs),
        np.zeros(len(Xs)),
    )
    if kpca_rows is not None:
        kp = joblib.load(Path(out_dir) / "checkpoints" / f"{split_name}_kpca.joblib")
        models["kpca"] = lambda Xs: (
            kp.inverse_transform(kp.transform(Xs)),
            kp.transform(Xs),
            np.zeros(len(Xs)),
        )
    # Best seed by validation MSE, consistent with the checkpoint naming.
    vbest = min(seeds, key=lambda s: vanilla_runs[s]["val"][0]["recon_mse_standardized"])
    qbest = min(seeds, key=lambda s: qprep_runs[s]["val"][0]["recon_mse_standardized"])
    vmodel, _ = load_checkpoint(
        Path(out_dir) / "checkpoints" / split_name / f"vanilla_lam0_seed{vbest}.pt"
    )
    qmodel, _ = load_checkpoint(
        Path(out_dir) / "checkpoints" / split_name
        / f"qprep_lam{_selected_lambda(qprep_runs):g}_seed{qbest}.pt"
    )
    models["vanilla"] = lambda Xs: predict_autoencoder(vmodel, Xs)
    models["qprep"] = lambda Xs: predict_autoencoder(qmodel, Xs)
    return models


def _selected_lambda(runs: Dict) -> float:
    return float(runs[list(runs.keys())[0]]["test"][0]["lambda"])


def _scores_for(
    ctx: SplitContext,
    pred_fn,
    X_phys: np.ndarray,
    scaler,
    clip_bounds,
    mu,
    cov_inv,
):
    Xp = _clip_array(X_phys, clip_bounds)
    Xs = scaler.transform(Xp)
    Xhat_s, Z, _ = pred_fn(Xs)
    Xhat_p = scaler.inverse_transform(Xhat_s)
    return score_all(Xp, Xhat_p, Xs, Xhat_s, Z, mu, cov_inv)


def _plot_anomaly_curve(c: Dict, det: str, title_suffix: str, out: Path, n_neg: int, n_pos: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    ax.plot(c["fpr"], c["tpr"], color=DETECTOR_COLORS[det], lw=2, label=DETECTOR_LABELS[det])
    ax.plot([0, 1], [0, 1], "--", color="#64748B", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC — {title_suffix}")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.plot(c["recall"], c["precision"], color=DETECTOR_COLORS[det], lw=2, label=DETECTOR_LABELS[det])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"PR — {title_suffix}")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    tag = title_suffix.replace(" / ", "_").replace(" ", "")
    fig.savefig(out / "figures" / f"anomaly_{tag}_{det}.png", dpi=300)
    plt.close(fig)


def _plot_split_figures(
    ctx: SplitContext,
    out: Path,
    comparison_rows: List[Dict],
    ablation_rows: List[Dict],
    lambda_table: pd.DataFrame,
    per_desc_rows: List[pd.DataFrame],
    probe_rows: List[Dict],
) -> None:
    comp = pd.DataFrame([r for r in comparison_rows if r["split"] == ctx.name])
    label_colors = {MODEL_LABELS.get(k, k): v for k, v in PLOT_COLORS.items()}
    if len(comp):
        _plot_bar(
            comp, "model_label", "test_mse_mean", "test_mse_sd",
            out / "figures" / f"model_comparison_{ctx.name}.png",
            f"Reconstruction MSE (standardised) — {ctx.name} split",
            "MSE (standardised units)", label_colors,
            rotate=25,
        )
    abl = pd.DataFrame([r for r in ablation_rows if r["split"] == ctx.name])
    if len(abl):
        _plot_bar(
            abl, "variant", "test_mse_mean", "test_mse_sd",
            out / "figures" / f"ablation_{ctx.name}.png",
            f"Term-wise ablation — {ctx.name} split (mean ± s.d., 5 seeds)",
            "Test MSE (standardised units)", PLOT_COLORS, rotate=20,
        )
    lam = lambda_table[lambda_table["split"] == ctx.name].copy()
    if len(lam):
        lam = (
            lam.groupby("lambda")["val_recon_mse_standardized"]
            .agg(["mean", "std"])
            .reset_index()
        )
        fig, ax = plt.subplots(figsize=(7, 4.4))
        ax.errorbar(lam["lambda"], lam["mean"], yerr=lam["std"], marker="o", capsize=4, color="#10B981")
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlabel("lambda")
        ax.set_ylabel("Validation reconstruction MSE")
        ax.set_title(f"Lambda sweep — {ctx.name} split")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / "figures" / f"lambda_sweep_{ctx.name}.png", dpi=300)
        plt.close(fig)
    # Per-descriptor R2 heatmap-like bar chart.
    pd_all = pd.concat([p for p in per_desc_rows if p["split"].iloc[0] == ctx.name], ignore_index=True)
    if len(pd_all):
        pca = pd_all[pd_all["model"] == "pca"]
        q = pd_all[pd_all["model"] == "qprep"]
        if len(pca) and len(q):
            fig, ax = plt.subplots(figsize=(10, 4.4))
            x = np.arange(len(pca))
            ax.bar(x - 0.2, pca["R2"], width=0.4, label="PCA", color="#38BDF8")
            ax.bar(x + 0.2, q["R2"], width=0.4, label="Q-PREP", color="#10B981")
            ax.set_xticks(x)
            ax.set_xticklabels(pca["feature"], rotation=30, ha="right")
            ax.set_ylabel("Test R² (native units)")
            ax.set_title(f"Per-descriptor R² — {ctx.name} split")
            ax.legend()
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            fig.savefig(out / "figures" / f"per_descriptor_r2_{ctx.name}.png", dpi=300)
            plt.close(fig)


def _build_embeddings(
    ctx: SplitContext,
    df: pd.DataFrame,
    pca_rows: Dict,
    kpca_rows: Optional[Dict],
    vanilla_runs: Dict,
    qprep_runs: Dict,
    seeds: Sequence[int],
) -> pd.DataFrame:
    idx = ctx.splits["test"]
    base = df.iloc[idx].reset_index(drop=True)
    out = pd.DataFrame({
        "sample_id": base["gdb_index"].to_numpy(),
        "mol_id": base["mol_id"].to_numpy(),
        "smiles": base["smiles"].to_numpy(),
    })
    for name in FEATURES:
        out[f"true_{name}"] = ctx.X_phys[idx, FEATURE_INDEX[name]]
    def add_latent(prefix: str, Z: np.ndarray):
        for k in range(Z.shape[1]):
            out[f"z_{prefix}_{k+1}"] = Z[:, k]
    add_latent("pca", pca_rows["test"][2])
    if kpca_rows is not None:
        add_latent("kpca", kpca_rows["test"][2])
    vbest = min(seeds, key=lambda s: vanilla_runs[s]["val"][0]["recon_mse_standardized"])
    qbest = min(seeds, key=lambda s: qprep_runs[s]["val"][0]["recon_mse_standardized"])
    add_latent("vanilla", vanilla_runs[vbest]["test"][2])
    add_latent("qprep", qprep_runs[qbest]["test"][2])
    for key, runs, best in (("vanilla", vanilla_runs, vbest), ("qprep", qprep_runs, qbest)):
        Xhat_s = runs[best]["test"][3]
        Xhat_p = runs[best]["test"][1]
        out[f"spe_{key}"] = np.sum((ctx.X_scaled[idx] - Xhat_s) ** 2, axis=1)
        out[f"gap_resid_{key}"] = physical_gap_residual(Xhat_p)
    out["gap_resid_input"] = physical_gap_residual(ctx.X_phys[idx])
    return out


# --------------------------------------------------------------------------- #
# Summary writers
# --------------------------------------------------------------------------- #
def _build_summary(audit, split_summaries, rows_df, comparison, per_desc, ablation, stats, probe, anomaly_df, lambda_df) -> Dict:
    out: Dict = {
        "dataset": audit,
        "splits": split_summaries,
        "comparison": comparison.to_dict(orient="records") if len(comparison) else [],
        "ablation": ablation.to_dict(orient="records") if len(ablation) else [],
        "statistics": stats.to_dict(orient="records") if len(stats) else [],
        "downstream_probe": probe.to_dict(orient="records") if len(probe) else [],
        "anomaly": anomaly_df.to_dict(orient="records") if len(anomaly_df) else [],
        "lambda_sweep": lambda_df.to_dict(orient="records") if len(lambda_df) else [],
    }
    # Headline per split/model, plus the old manuscript numbers for before/after.
    out["headline"] = {}
    for split in comparison["split"].unique() if len(comparison) else []:
        sub = comparison[comparison["split"] == split]
        out["headline"][split] = {
            r["model"]: {
                "test_mse_mean": float(r["test_mse_mean"]),
                "test_mse_sd": float(r["test_mse_sd"]),
                "test_gap_mean_ev": float(r["test_gap_mean_ev"]),
                "test_gap_sd_ev": float(r["test_gap_sd_ev"]),
                "test_rmse_mean": float(r["test_rmse_mean"]),
                "test_entropy_mae": float(r["test_entropy_mae_mean"]),
            }
            for _, r in sub.iterrows()
        }
    out["legacy_baseline"] = {
        "source": "artifacts/metrics.json (pre-revision single 80/20 run)",
        "pca_mse_standardized": 0.2389249160760175,
        "qprep_mse_standardized": 0.08742730454738994,
        "pca_physical_mixed_mse": 706.2394029527799,
        "qprep_physical_mixed_mse": 177.45787452074086,
        "pca_gap_violation_mean_ev": 7.632003023033539e-06,
        "qprep_gap_violation_mean_ev": 0.004903350055326815,
        "note": "Legacy mixed-unit physical MSE is deleted in the revised methodology.",
    }
    return out


def _fmt_num(value, spec: str = ".4f", dash: str = "—") -> str:
    """Format a possibly-missing number without printing ``nan``."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return dash
    return dash if not np.isfinite(v) else format(v, spec)


def _write_summary_md(out: Path, summary: Dict, audit: Dict, comparison: pd.DataFrame, ablation: pd.DataFrame, stats: pd.DataFrame, probe: pd.DataFrame, anomaly_df: pd.DataFrame) -> None:
    lines = ["# Q-PREP revised results — generated summary", ""]
    lines.append(f"Dataset rows modelled: **{audit['modelling_rows']:,}** "
                 f"(removed {audit['uncharacterized_removed']:,} uncharacterised QM9 molecules).")
    lines.append("")
    lines.append("## Headline model comparison")
    if len(comparison):
        lines.append("| Split | Model | Test MSE (std) | Test RMSE | Gap violation (eV) | Entropy MAE (J/mol/K) |")
        lines.append("|---|---|---|---|---|---|")
        for _, r in comparison.iterrows():
            lines.append(
                f"| {r['split']} | {r['model_label']} | {r['test_mse_mean']:.4f} ± {r['test_mse_sd']:.4f} | "
                f"{r['test_rmse_mean']:.4f} | {r['test_gap_mean_ev']:.3e} | {_fmt_num(r['test_entropy_mae_mean'], '.2f')} |"
            )
    lines.append("")
    if len(stats):
        lines.append("## Paired tests (Q-PREP vs baselines)")
        lines.append("| Split | Comparison | Wilcoxon p | Holm p | Improvement | 95% bootstrap CI |")
        lines.append("|---|---|---|---|---|---|")
        for _, r in stats.iterrows():
            lines.append(
                f"| {r['split']} | {r['comparison']} | {r['p_value']:.3e} | {_fmt_num(r.get('p_value_holm'), '.3e')} | "
                f"{r['improvement_percent']:.2f}% | [{r['ci95_low_percent']:.2f}, {r['ci95_high_percent']:.2f}]% |"
            )
    lines.append("")
    if len(ablation):
        lines.append("## Ablation (mean ± s.d. over seeds)")
        lines.append("| Split | Variant | Test MSE | Gap violation (eV) |")
        lines.append("|---|---|---|---|")
        for _, r in ablation.iterrows():
            lines.append(f"| {r['split']} | {r['variant']} | {r['test_mse_mean']:.4f} ± {r['test_mse_sd']:.4f} | "
                         f"{r['test_gap_mean']:.3e} ± {r['test_gap_sd']:.3e} |")
    lines.append("")
    if len(anomaly_df):
        lines.append("## Anomaly detection (Q-PREP, test)")
        lines.append("| Split | Task | Detector | ROC-AUC | PR-AUC | FPR@95%TPR |")
        lines.append("|---|---|---|---|---|---|")
        q = anomaly_df[anomaly_df["model"] == "qprep"]
        for _, r in q.iterrows():
            lines.append(f"| {r['split']} | {r['task']} | {r['detector']} | {r['ROC_AUC']:.3f} | "
                         f"{r['PR_AUC']:.3f} | {r['FPR_at_95TPR']:.4f} |")
    lines.append("")
    lines.append("The legacy mixed-unit 'physical MSE' is not reported anywhere in this revision. "
                 "Per-descriptor R²/MAE/MAPE tables are in `tables/per_descriptor_table.csv`.")
    (out / "SUMMARY.md").write_text("\n".join(lines))

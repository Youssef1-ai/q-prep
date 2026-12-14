"""Consolidate the revised Q-PREP run into ``results/``.

What this script produces
-------------------------
* a full copy of ``results_revised/`` (tables, figures, checkpoints, splits,
  scalers, embeddings, anomaly scores, metrics) under ``results/``;
* human-readable Markdown tables for model comparison, ablation + λ sweep,
  per-descriptor error, anomaly detection and the downstream probe;
* 300-DPI figures for reconstruction/probe, ablation, ROC/PR curves and
  per-descriptor error;
* ``results/summary_report.md`` with the before/after headline numbers.

It trains nothing and reads only saved artefacts.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import date
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results_revised"
DST = ROOT / "results"
DPI = 300

MODEL_ORDER = ["pca", "linear", "kpca", "vanilla", "qprep"]
MODEL_COLOR = {
    "pca": "#38BDF8", "linear": "#A78BFA", "kpca": "#F59E0B",
    "vanilla": "#94A3B8", "qprep": "#10B981",
}
MODEL_LABEL = {
    "pca": "PCA", "linear": "Linear AE", "kpca": "Kernel PCA",
    "vanilla": "Vanilla AE", "qprep": "Q-PREP",
}
DET_ORDER = ["rule_gap", "spe", "mahal", "gap_resid"]
DET_COLOR = {"rule_gap": "#F43F5E", "spe": "#38BDF8", "mahal": "#A78BFA", "gap_resid": "#10B981"}
DET_LABEL = {
    "rule_gap": "Rule-based algebraic", "spe": "Reconstruction SPE",
    "mahal": "Latent Mahalanobis", "gap_resid": "Post-recon. gap residual",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _pm(mean, sd, digits=4) -> str:
    if pd.isna(mean):
        return "—"
    if pd.isna(sd):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def _save(fig, name: str, subdir: str = "figures") -> None:
    out = DST / subdir
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=DPI)
    plt.close(fig)


def _md(df: pd.DataFrame, path: Path, title: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (f"# {title}\n\n" if title else "") + df.to_markdown(index=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _sanitize_json(path: Path) -> None:
    """Rewrite a JSON file with non-finite floats replaced by null."""

    def clean(obj):
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                cv = clean(v)
                if cv is not None:
                    out[str(k)] = cv
            return out
        if isinstance(obj, (list, tuple)):
            return [clean(v) for v in obj]
        if isinstance(obj, float):
            return obj if np.isfinite(obj) else None
        return obj

    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(clean(data), indent=2, allow_nan=False), encoding="utf-8")


def _copy_inputs() -> None:
    if not (SRC / "metrics.json").is_file():
        raise SystemExit(f"missing {SRC/'metrics.json'}; run `python evaluate.py` first")
    DST.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SRC, DST, dirs_exist_ok=True)
    for name in ("metrics.json", "tables/dataset_audit.json"):
        p = DST / name
        if p.is_file():
            _sanitize_json(p)
    print(f"copied {SRC.name} -> {DST.name}")


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def build_model_comparison() -> pd.DataFrame:
    comp = pd.read_csv(SRC / "tables" / "model_comparison.csv")
    stats = pd.read_csv(SRC / "tables" / "statistical_tests.csv")
    merged = comp.merge(
        stats[["split", "baseline", "p_value", "p_value_holm", "improvement_percent",
               "ci95_low_percent", "ci95_high_percent", "n_pairs"]],
        left_on=["split", "model"], right_on=["split", "baseline"], how="left",
    ).drop(columns=["baseline"])
    merged.to_csv(DST / "tables" / "model_comparison_with_tests.csv", index=False)

    rows = []
    for _, r in merged.iterrows():
        rows.append({
            "Split": r["split"],
            "Model": r["model_label"],
            "Test MSE (mean ± s.d.)": _pm(r["test_mse_mean"], r["test_mse_sd"]),
            "Test RMSE": f"{r['test_rmse_mean']:.4f}",
            "|gap−(LUMO−HOMO)| (eV)": _pm(r["test_gap_mean_ev"], r["test_gap_sd_ev"]),
            "Entropy MAE (J/mol/K)": _pm(r["test_entropy_mae_mean"], r["test_entropy_mae_sd"], 2),
            "Wilcoxon p (this model vs Q-PREP)": "—" if pd.isna(r["p_value"]) else f"{r['p_value']:.3e}",
            "Holm p": "—" if pd.isna(r["p_value_holm"]) else f"{r['p_value_holm']:.3e}",
            "Q-PREP improvement over this model": "—" if pd.isna(r["improvement_percent"]) else f"{r['improvement_percent']:.2f}%",
            "95% bootstrap CI": "—" if pd.isna(r["ci95_low_percent"]) else f"[{r['ci95_low_percent']:.2f}, {r['ci95_high_percent']:.2f}]%",
        })
    table = pd.DataFrame(rows)
    _md(table, DST / "tables" / "model_comparison.md", "Model comparison (test partition)")
    return merged


def build_ablation_lambda() -> None:
    abl = pd.read_csv(SRC / "tables" / "ablation.csv")
    lam = pd.read_csv(SRC / "tables" / "lambda_sweep_all.csv")
    abl_disp = pd.DataFrame({
        "Split": abl["split"],
        "Variant": abl["variant"],
        "λ": abl["lambda"],
        "Test MSE (mean ± s.d.)": [_pm(m, s) for m, s in zip(abl["test_mse_mean"], abl["test_mse_sd"])],
        "|gap| (eV, mean ± s.d.)": [_pm(m, s, 3) for m, s in zip(abl["test_gap_mean"], abl["test_gap_sd"])],
        "Entropy MAE (J/mol/K)": [_pm(m, s, 2) for m, s in zip(abl["test_entropy_mean"], abl["test_entropy_sd"])],
    })
    lam_disp = (
        lam.groupby(["split", "lambda"])["val_recon_mse_standardized"]
        .agg(["mean", "std"]).reset_index()
        .rename(columns={"split": "Split", "lambda": "λ", "mean": "Validation MSE (mean)", "std": "s.d."})
    )
    lam_disp["Validation MSE (mean)"] = lam_disp["Validation MSE (mean)"].map(lambda v: f"{v:.4f}")
    text = [
        "# Ablation and λ sweep",
        "",
        "## Term-wise ablation (test)",
        "",
        abl_disp.to_markdown(index=False),
        "",
        "## λ sweep (validation reconstruction MSE, mean over seeds)",
        "",
        lam_disp.to_markdown(index=False),
        "",
    ]
    (DST / "tables" / "ablation_and_lambda.md").write_text("\n".join(text), encoding="utf-8")
    lam.to_csv(DST / "tables" / "lambda_sweep.csv", index=False)


def build_per_descriptor() -> None:
    pd_all = pd.read_csv(SRC / "tables" / "per_descriptor_table.csv")
    pd_all.to_csv(DST / "tables" / "per_descriptor.csv", index=False)

    parts = ["# Per-descriptor reconstruction error (native units)", ""]
    parts.append(
        "MAPE is undefined for descriptors that can be ≤ 0 (HOMO, LUMO, U0); "
        "sMAPE is reported instead. No aggregate multi-unit error is computed.\n"
    )
    for split in ("random", "scaffold"):
        q = pd_all[(pd_all["split"] == split) & (pd_all["model"] == "qprep")]
        disp = pd.DataFrame({
            "Descriptor": q["feature"],
            "Unit": q["unit"],
            "R²": q["R2"].map(lambda v: f"{v:.3f}"),
            "MAE": q["MAE"].map(lambda v: f"{v:.4g}"),
            "RMSE": q["RMSE"].map(lambda v: f"{v:.4g}"),
            "MAPE %": q["MAPE_%"].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}"),
            "sMAPE %": q["sMAPE_%"].map(lambda v: f"{v:.1f}"),
        })
        parts += [f"## Q-PREP — {split} split", "", disp.to_markdown(index=False), ""]

        sub = pd_all[pd_all["split"] == split]
        pivot = sub.pivot_table(index="feature", columns="model", values="R2")
        pivot = pivot[[c for c in MODEL_ORDER if c in pivot.columns]]
        pivot.columns = [MODEL_LABEL[c] for c in pivot.columns]
        parts += [f"## R² by descriptor and model — {split} split", "",
                  pivot.round(3).to_markdown(), ""]
    (DST / "tables" / "per_descriptor.md").write_text("\n".join(parts), encoding="utf-8")


def build_anomaly() -> None:
    an = pd.read_csv(SRC / "anomaly" / "anomaly_metrics.csv")
    an.to_csv(DST / "tables" / "anomaly_detection.csv", index=False)
    parts = ["# Anomaly / OOD detection", "",
             "Scores are unsigned. Thresholds are calibrated on the validation "
             "partition; the test partition is used once. FPR@95%TPR is the false "
             "positive rate at the cutoff that reaches 95% TPR on validation positives.\n"]
    for split in ("random", "scaffold"):
        for model, label in (("qprep", "Q-PREP"), ("vanilla", "Vanilla AE")):
            sub = an[(an["split"] == split) & (an["model"] == model)]
            if not len(sub):
                continue
            disp = pd.DataFrame({
                "Task": sub["task"].map({"A": "A — magnitude OOD", "B": "B — identity violation", "all": "A+B pooled"}),
                "Detector": sub["detector"].map(DET_LABEL),
                "ROC-AUC": sub["ROC_AUC"].map(lambda v: f"{v:.3f}"),
                "PR-AUC": sub["PR_AUC"].map(lambda v: f"{v:.3f}"),
                "FPR@95%TPR": sub["FPR_at_95TPR"].map(lambda v: f"{v:.4f}"),
            })
            parts += [f"## {label} — {split} split", "", disp.to_markdown(index=False), ""]
    (DST / "tables" / "anomaly_detection.md").write_text("\n".join(parts), encoding="utf-8")


def build_probe() -> None:
    probe = pd.read_csv(SRC / "tables" / "downstream_probe.csv")
    probe.to_csv(DST / "tables" / "downstream_probe.csv", index=False)
    sub = probe[probe["metric"].isin(["R2", "stability_score_R2"])]
    rows = []
    for _, r in sub.iterrows():
        rows.append({
            "Split": r["split"],
            "Model": r["model_label"],
            "Target": {"gap": "gap (eV)", "u0_thermodynamic_stability": "U0 (Hartree)",
                       "binary_stability": "stability (gap ≥ 2 eV)"}.get(r["target"], r["target"]),
            "R² (mean)": f"{r['mean']:.3f}",
            "s.d.": "—" if pd.isna(r["sd"]) else f"{r['sd']:.3f}",
            "n seeds": int(r["n_seeds"]),
        })
    _md(pd.DataFrame(rows), DST / "tables" / "downstream_probe.md",
        "Downstream Ridge probe from the 3D latent")


# --------------------------------------------------------------------------- #
# Figures (300 DPI)
# --------------------------------------------------------------------------- #
def fig_reconstruction_and_probe(comp: pd.DataFrame, probe: pd.DataFrame) -> None:
    splits = ["random", "scaffold"]
    width = 0.38
    x = np.arange(len(MODEL_ORDER))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax = axes[0]
    for k, split in enumerate(splits):
        sub = comp[comp["split"] == split].set_index("model").reindex(MODEL_ORDER)
        ax.bar(x + (k - 0.5) * width, sub["test_mse_mean"], width,
               yerr=sub["test_mse_sd"], capsize=3,
               color=[MODEL_COLOR[m] for m in MODEL_ORDER],
               alpha=1.0 if split == "random" else 0.55,
               edgecolor="#0F172A", linewidth=0.5,
               label="Random" if split == "random" else "Scaffold")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABEL[m] for m in MODEL_ORDER], rotation=20, ha="right")
    ax.set_ylabel("Test MSE (standardised units)")
    ax.set_title("(a) Reconstruction error, mean ± s.d. over 5 seeds")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1]
    gap = probe[(probe["metric"] == "R2") & (probe["target"] == "gap")]
    for k, split in enumerate(splits):
        sub = gap[gap["split"] == split].set_index("model").reindex(MODEL_ORDER)
        ax.bar(x + (k - 0.5) * width, sub["mean"], width,
               yerr=sub["sd"].fillna(0.0), capsize=3,
               color=[MODEL_COLOR[m] for m in MODEL_ORDER],
               alpha=1.0 if split == "random" else 0.55,
               edgecolor="#0F172A", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABEL[m] for m in MODEL_ORDER], rotation=20, ha="right")
    ax.set_ylabel("Ridge R² for gap from 3D latent")
    ax.set_title("(b) Downstream 3D-latent probe")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "reconstruction_and_probe.png")

    # Standalone probe across the three targets.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    targets = [("gap", "gap (eV)"), ("u0_thermodynamic_stability", "U0 (Hartree)"),
               ("binary_stability", "stability (gap ≥ 2 eV)")]
    for ax, (target, label) in zip(axes, targets):
        metric = "stability_score_R2" if target == "binary_stability" else "R2"
        sub0 = probe[(probe["metric"] == metric) & (probe["target"] == target)]
        for k, split in enumerate(splits):
            sub = sub0[sub0["split"] == split].set_index("model").reindex(MODEL_ORDER)
            ax.bar(x + (k - 0.5) * width, sub["mean"], width,
                   yerr=sub["sd"].fillna(0.0), capsize=3,
                   color=[MODEL_COLOR[m] for m in MODEL_ORDER],
                   alpha=1.0 if split == "random" else 0.55,
                   edgecolor="#0F172A", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABEL[m] for m in MODEL_ORDER], rotation=25, ha="right")
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("R² (mean over seeds)")
    fig.suptitle("Downstream Ridge probe from the 3D latent — random (solid) vs scaffold (faded)")
    _save(fig, "downstream_probe.png")


def fig_ablation() -> None:
    abl = pd.read_csv(SRC / "tables" / "ablation.csv")
    variants = ["recon_only", "recon+gap", "recon+thermo", "all"]
    colors = ["#94A3B8", "#38BDF8", "#F59E0B", "#10B981"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, split in zip(axes, ["random", "scaffold"]):
        sub = abl[abl["split"] == split].set_index("variant").reindex(variants)
        ax.bar(np.arange(len(variants)), sub["test_mse_mean"],
               yerr=sub["test_mse_sd"], capsize=4, color=colors,
               edgecolor="#0F172A", linewidth=0.6)
        ax.set_xticks(np.arange(len(variants)))
        ax.set_xticklabels(variants, rotation=15)
        ax.set_title(f"{split.capitalize()} split")
        ax.set_ylabel("Test MSE (standardised)")
        ax.grid(axis="y", alpha=0.25)
        for i, (m, s) in enumerate(zip(sub["test_mse_mean"], sub["test_mse_sd"])):
            ax.text(i, m + s + 0.002, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Term-wise ablation at the selected λ (mean ± s.d. over 5 seeds)")
    _save(fig, "ablation.png")


def fig_lambda() -> None:
    lam = pd.read_csv(SRC / "tables" / "lambda_sweep_all.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for split, ls in (("random", "-o"), ("scaffold", "--s")):
        g = lam[lam["split"] == split].groupby("lambda").agg(
            mse=("val_recon_mse_standardized", "mean"),
            mse_sd=("val_recon_mse_standardized", "std"),
            gap=("val_gap_violation_mean_ev", "mean"),
        ).reset_index()
        axes[0].errorbar(g["lambda"], g["mse"], yerr=g["mse_sd"], fmt=ls, capsize=3,
                         color="#10B981" if split == "random" else "#0F766E", label=split)
        axes[1].plot(g["lambda"], g["gap"], ls, color="#F43F5E",
                     label=split)
    for ax, ylab, title in (
        (axes[0], "Validation reconstruction MSE", "(a) Reconstruction"),
        (axes[1], "Validation |gap residual| (eV)", "(b) Physical violation"),
    ):
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlabel("λ")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("λ sweep on the validation partition")
    _save(fig, "lambda_sweep.png")


def fig_per_descriptor() -> None:
    df = pd.read_csv(SRC / "tables" / "per_descriptor_table.csv")
    for split in ("random", "scaffold"):
        sub = df[df["split"] == split]
        feats = list(sub[sub["model"] == "qprep"]["feature"])
        x = np.arange(len(feats))
        width = 0.27
        fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
        for ax, metric, ylab, title in (
            (axes[0], "R2", "R² (native units)", "(a) Per-descriptor R²"),
            (axes[1], "sMAPE_%", "sMAPE (%)", "(b) Per-descriptor sMAPE"),
        ):
            for k, model in enumerate(["pca", "vanilla", "qprep"]):
                m = sub[sub["model"] == model].set_index("feature").reindex(feats)
                ax.bar(x + (k - 1) * width, m[metric], width,
                       color=MODEL_COLOR[model], label=MODEL_LABEL[model],
                       edgecolor="#0F172A", linewidth=0.4)
            ax.set_xticks(x)
            ax.set_xticklabels(feats, rotation=30, ha="right")
            ax.set_ylabel(ylab)
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(frameon=False, fontsize=8)
        fig.suptitle(f"Per-descriptor error — {split} split (test)")
        _save(fig, f"per_descriptor_errors_{split}.png")
        if split == "random":
            _save(fig, "per_descriptor_errors.png")
        # Figure consumed by the dashboard (kept at 300 DPI).
        fig2, ax = plt.subplots(figsize=(10, 4.4))
        for k, model in enumerate(["pca", "vanilla", "qprep"]):
            m = sub[sub["model"] == model].set_index("feature").reindex(feats)
            ax.bar(x + (k - 1) * width, m["R2"], width, color=MODEL_COLOR[model],
                   label=MODEL_LABEL[model], edgecolor="#0F172A", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(feats, rotation=30, ha="right")
        ax.set_ylabel("R² (native units)")
        ax.set_title(f"Per-descriptor R² — {split} split")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
        _save(fig2, f"per_descriptor_r2_{split}.png")


def fig_anomaly_curves() -> None:
    an = SRC / "anomaly"
    task_label = {
        "A": "magnitude OOD",
        "B": "physical violation",
        "all": "A+B pooled",
    }
    for split in ("random", "scaffold"):
        for task in ("A", "B", "all"):
            files = {d: an / f"curves_{split}_qprep_{task}_{d}.csv" for d in DET_ORDER}
            if not all(f.is_file() for f in files.values()):
                continue
            fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
            for det in DET_ORDER:
                c = pd.read_csv(files[det])
                axes[0].plot(c["fpr"], c["tpr"], color=DET_COLOR[det], lw=1.8, label=DET_LABEL[det])
                axes[1].plot(c["recall"], c["precision"], color=DET_COLOR[det], lw=1.8, label=DET_LABEL[det])
            axes[0].plot([0, 1], [0, 1], "--", color="#64748B", lw=1)
            axes[0].set_xlabel("False positive rate")
            axes[0].set_ylabel("True positive rate")
            axes[0].set_title(f"(a) ROC — Task {task}")
            axes[1].set_xlabel("Recall")
            axes[1].set_ylabel("Precision")
            axes[1].set_title(f"(b) Precision–recall — Task {task}")
            for ax in axes:
                ax.grid(alpha=0.25)
                ax.legend(fontsize=7, frameon=False)
            fig.suptitle(
                f"Q-PREP detector comparison — {split} split, "
                f"Task {task} ({task_label[task]})"
            )
            _save(fig, f"roc_pr_task{task}_{split}.png")
            if split == "random":
                _save(fig, f"roc_pr_task{task}.png")

            # Per-detector 300-DPI panels with the dashboard filename convention.
            for det in DET_ORDER:
                c = pd.read_csv(files[det])
                fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
                axs[0].plot(c["fpr"], c["tpr"], color=DET_COLOR[det], lw=2)
                axs[0].plot([0, 1], [0, 1], "--", color="#64748B", lw=1)
                axs[0].set_xlabel("False positive rate")
                axs[0].set_ylabel("True positive rate")
                axs[0].set_title(f"ROC — {split} / Task {task}")
                axs[1].plot(c["recall"], c["precision"], color=DET_COLOR[det], lw=2)
                axs[1].set_xlabel("Recall")
                axs[1].set_ylabel("Precision")
                axs[1].set_title(f"PR — {split} / Task {task}")
                for ax in axs:
                    ax.grid(alpha=0.25)
                _save(fig, f"anomaly_{split}_Task{task}_{det}.png")


def fig_dashboard_companions(comp: pd.DataFrame) -> None:
    """Regenerate the exact filenames the dashboard embeds, at 300 DPI."""
    for split in ("random", "scaffold"):
        sub = comp[comp["split"] == split].set_index("model").reindex(MODEL_ORDER)
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.bar(np.arange(len(MODEL_ORDER)), sub["test_mse_mean"], yerr=sub["test_mse_sd"],
               capsize=4, color=[MODEL_COLOR[m] for m in MODEL_ORDER],
               edgecolor="#0F172A", linewidth=0.6)
        ax.set_xticks(np.arange(len(MODEL_ORDER)))
        ax.set_xticklabels([MODEL_LABEL[m] for m in MODEL_ORDER], rotation=20, ha="right")
        ax.set_ylabel("Test MSE (standardised)")
        ax.set_title(f"Reconstruction MSE — {split} split")
        ax.grid(axis="y", alpha=0.25)
        _save(fig, f"model_comparison_{split}.png")


def fig_ablation_per_split() -> None:
    """Per-split ablation bars at 300 DPI (dashboard/preview filename convention)."""
    abl = pd.read_csv(SRC / "tables" / "ablation.csv")
    variants = ["recon_only", "recon+gap", "recon+thermo", "all"]
    colors = ["#94A3B8", "#38BDF8", "#F59E0B", "#10B981"]
    for split in ("random", "scaffold"):
        sub = abl[abl["split"] == split].set_index("variant").reindex(variants)
        fig, ax = plt.subplots(figsize=(7.6, 4.4))
        ax.bar(np.arange(len(variants)), sub["test_mse_mean"],
               yerr=sub["test_mse_sd"], capsize=4, color=colors,
               edgecolor="#0F172A", linewidth=0.6)
        ax.set_xticks(np.arange(len(variants)))
        ax.set_xticklabels(variants, rotation=15)
        ax.set_ylabel("Test MSE (standardised)")
        ax.set_title(f"Term-wise ablation — {split} split")
        ax.grid(axis="y", alpha=0.25)
        for i, (m, s) in enumerate(zip(sub["test_mse_mean"], sub["test_mse_sd"])):
            ax.text(i, m + s + 0.002, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
        _save(fig, f"ablation_{split}.png")


def fig_lambda_per_split() -> None:
    """Per-split λ sweep at 300 DPI (validation reconstruction MSE)."""
    for split in ("random", "scaffold"):
        path = SRC / "tables" / f"{split}_lambda_sweep.csv"
        if not path.is_file():
            continue
        lam = pd.read_csv(path)
        fig, ax = plt.subplots(figsize=(7.6, 4.4))
        ax.errorbar(lam["lambda"], lam["mean"], yerr=lam["std"], fmt="-o",
                    capsize=3, color="#10B981", label="validation MSE")
        sel = lam[lam["selected"].astype(bool)]
        if len(sel):
            ax.axvline(float(sel["lambda"].iloc[0]), color="#F43F5E", ls="--", lw=1,
                       label=f"selected λ = {float(sel['lambda'].iloc[0]):g}")
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlabel("λ")
        ax.set_ylabel("Validation reconstruction MSE")
        ax.set_title(f"λ sweep — {split} split (mean ± s.d., 5 seeds)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        _save(fig, f"lambda_sweep_{split}.png")


def markdown_all_tables() -> None:
    """Ensure every CSV table has a Markdown twin (skip hand-written summaries)."""
    written = []
    for csv in sorted((DST / "tables").glob("*.csv")):
        md = csv.with_suffix(".md")
        if md.exists():
            continue
        df = pd.read_csv(csv)
        _md(df, md)
        written.append(md.name)
    if written:
        print("markdown twins:", ", ".join(written))


# --------------------------------------------------------------------------- #
# Summary report
# --------------------------------------------------------------------------- #
def write_summary_report(comp: pd.DataFrame, probe: pd.DataFrame, anomaly: pd.DataFrame) -> None:
    metrics = json.loads((SRC / "metrics.json").read_text())
    audit = metrics["dataset"]
    legacy = metrics.get("legacy_baseline", {})
    head = metrics.get("headline", {})
    qm = lambda s: head.get(s, {}).get("qprep", {})

    def fmt_ev(v):
        return f"{v:.3e}"

    lines = [
        "# Q-PREP revised results — before vs after",
        "",
        f"Generated {date.today().isoformat()} from `results_revised/` "
        "(all figures at 300 DPI, all tables machine-readable).",
        "",
        "## 1. Dataset and protocol",
        "",
        f"* Raw QM9 rows: **{audit['raw_qm9_rows']:,}**",
        f"* Canonical uncharacterised molecules removed: **{audit['uncharacterized_removed']:,}**",
        f"* Molecules with no parsable SMILES removed: **{audit.get('unparsable_smiles_removed', 0):,}** "
        f"({audit.get('overlap_uncharacterized_and_unparsable', 0)} overlap)",
        f"* Modelled molecules: **{audit['modelling_rows']:,}**",
        f"* Splits: 70/15/15 random and 70/15/15 Bemis–Murcko scaffold",
        f"* Scaler: `StandardScaler` + A/B/C percentile clipping fitted on the training partition only",
        f"* Seeds: 5 (mean ± s.d.), paired Wilcoxon signed-rank, 2,000-sample bootstrap CIs",
        "",
        "**Non-definitional physical constraint (P1-1).** The 11 model inputs do not "
        "include `h298` or `g298`. Entropy is computed from those independent QM9 "
        "columns as `S = (H₂₉₈ − G₂₉₈)/298.15 K` and predicted from the 3D latent "
        "with an MSE head, so `G = H − TS` is never used to define `S` inside the "
        "model. The HOMO–LUMO identity is enforced separately in eV with an "
        "unsigned residual.",
        "",
        "## 2. Before vs after — headline metrics",
        "",
        "| Item | Before (single 80/20 run) | After (test, 5 seeds) |",
        "|---|---|---|",
        f"| Q-PREP reconstruction MSE (standardised) | {legacy.get('qprep_mse_standardized', float('nan')):.4f} | "
        f"random {qm('random').get('test_mse_mean', float('nan')):.4f} ± {qm('random').get('test_mse_sd', float('nan')):.4f}; "
        f"scaffold {qm('scaffold').get('test_mse_mean', float('nan')):.4f} ± {qm('scaffold').get('test_mse_sd', float('nan')):.4f} |",
        f"| Mixed-unit ‘physical MSE’ | {legacy.get('qprep_physical_mixed_mse', float('nan')):.2f} | deleted — replaced by per-descriptor R²/MAE/MAPE |",
        f"| HOMO–LUMO violation (eV) | {fmt_ev(legacy.get('qprep_gap_violation_mean_ev', float('nan')))} | "
        f"random {fmt_ev(qm('random').get('test_gap_mean_ev', float('nan')))}; "
        f"scaffold {fmt_ev(qm('scaffold').get('test_gap_mean_ev', float('nan')))} |",
        f"| Entropy handling | defined from `G = H − TS` (tautology) | `S=(H₂₉₈−G₂₉₈)/298.15` predicted from latent; "
        f"MAE {qm('random').get('test_entropy_mae', float('nan')):.1f} J/mol/K (random) |",
        f"| Validation protocol | none (test used for selection) | scaler, λ, γ, detector thresholds selected on validation |",
        f"| Seeds / uncertainty | 1 | 5 seeds, mean ± s.d., Wilcoxon + bootstrap |",
        f"| Split protocol | single random 80/20 | 70/15/15 random **and** Bemis–Murcko scaffold |",
        f"| Anomaly detection | one signed violation score | 4 unsigned detectors, ROC/PR curves, FPR@95%TPR, validation cutoff |",
        f"| Downstream probe | not reported | Ridge R² for gap / U0 / stability from the 3D latent |",
        f"| Quantum claim | “quantum-ready” | 3-qubit PennyLane simulator feasibility only (no advantage claim) |",
        "",
        "## 3. Model comparison (test)",
        "",
    ]
    rows = []
    for _, r in comp.iterrows():
        rows.append({
            "Split": r["split"],
            "Model": r["model_label"],
            "Test MSE (mean ± s.d.)": _pm(r["test_mse_mean"], r["test_mse_sd"]),
            "Gap violation (eV)": _pm(r["test_gap_mean_ev"], r["test_gap_sd_ev"], 3),
            "Entropy MAE (J/mol/K)": _pm(r["test_entropy_mae_mean"], r["test_entropy_mae_sd"], 2),
        })
    lines += [pd.DataFrame(rows).to_markdown(index=False), ""]
    lines += [
        "Blank / `—` entries are **not applicable**: PCA, Kernel PCA and the "
        "linear AE have no entropy head, because `S` is not one of the 11 "
        "reconstructed descriptors. `metrics.json` omits those keys rather "
        "than emitting `NaN`.",
        "",
    ]

    stats = pd.read_csv(SRC / "tables" / "statistical_tests.csv")
    if len(stats):
        lines += [
            "### Paired comparisons against Q-PREP",
            "",
            pd.DataFrame({
                "Split": stats["split"],
                "Comparison": stats["comparison"],
                "Wilcoxon p": stats["p_value"].map(lambda v: f"{v:.3e}"),
                "Holm p": stats["p_value_holm"].map(lambda v: f"{v:.3e}"),
                "Improvement": stats["improvement_percent"].map(lambda v: f"{v:.2f}%"),
                "95% bootstrap CI": [f"[{a:.2f}, {b:.2f}]%" for a, b in zip(stats["ci95_low_percent"], stats["ci95_high_percent"])],
            }).to_markdown(index=False),
            "",
            "Positive improvement means Q-PREP has lower per-molecule MSE. The CI is a "
            "bootstrap over molecules, not over seeds.",
            "",
        ]

    lines += ["## 4. Ablation", ""]
    abl = pd.read_csv(SRC / "tables" / "ablation.csv")
    lines += [pd.DataFrame({
        "Split": abl["split"], "Variant": abl["variant"], "λ": abl["lambda"],
        "Test MSE (mean ± s.d.)": [_pm(m, s) for m, s in zip(abl["test_mse_mean"], abl["test_mse_sd"])],
        "|gap| (eV)": [_pm(m, s, 3) for m, s in zip(abl["test_gap_mean"], abl["test_gap_sd"])],
    }).to_markdown(index=False), ""]

    lines += ["## 5. Anomaly detection (Q-PREP, test)", ""]
    q = anomaly[(anomaly["model"] == "qprep") & (anomaly["task"].isin(["A", "B"]))]
    lines += [pd.DataFrame({
        "Split": q["split"],
        "Task": q["task"].map({"A": "A — magnitude OOD", "B": "B — physical violation"}),
        "Detector": q["detector"].map(DET_LABEL),
        "ROC-AUC": q["ROC_AUC"].map(lambda v: f"{v:.3f}"),
        "PR-AUC": q["PR_AUC"].map(lambda v: f"{v:.3f}"),
        "FPR@95%TPR": q["FPR_at_95TPR"].map(lambda v: f"{v:.4f}"),
    }).to_markdown(index=False), ""]

    lines += ["## 6. Downstream 3D-latent probe (R²)", ""]
    sub = probe[probe["metric"].isin(["R2", "stability_score_R2"])]
    rows = [{
        "Split": r["split"], "Model": r["model_label"],
        "Target": {"gap": "gap", "u0_thermodynamic_stability": "U0",
                   "binary_stability": "stability"}.get(r["target"], r["target"]),
        "R²": f"{r['mean']:.3f}", "s.d.": "—" if pd.isna(r["sd"]) else f"{r['sd']:.3f}",
    } for _, r in sub.iterrows()]
    lines += [pd.DataFrame(rows).to_markdown(index=False), ""]

    qjson = SRC / "quantum_feasibility.json"
    if qjson.is_file():
        qd = json.loads(qjson.read_text())
        lines += ["## 7. Quantum feasibility (P2-1)", "",
                  f"3 qubits, {qd.get('n_samples')} samples, PennyLane {qd.get('pennylane_version')}, "
                  f"latent R² = {qd.get('r2_latent_reconstruction_unit_box'):.3f} in the unit box. "
                  "This is a simulator feasibility result; no quantum advantage is claimed.", ""]

    lines += [
        "## 8. Figures",
        "",
        "* `figures/reconstruction_and_probe.png` — reconstruction MSE and downstream probe",
        "* `figures/ablation.png` — term-wise ablation with ± s.d.",
        "* `figures/roc_pr_taskA_random.png`, `roc_pr_taskB_random.png` (and scaffold versions) — ROC/PR for all four detectors",
        "* `figures/per_descriptor_errors.png` — per-descriptor R² and sMAPE",
        "* `figures/lambda_sweep.png` — λ sweep",
        "",
        "## 9. Honest limitations",
        "",
        "* PCA preserves `gap = LUMO − HOMO` by construction; its near-zero violation "
        "is expected and is not presented as a modelling achievement.",
        "* The physics term trades reconstruction accuracy for identity consistency. "
        "On reconstruction alone Q-PREP need not beat the Vanilla AE; this is reported.",
        "* Kernel PCA is fitted on an 8,000-molecule training subset (Nyström-style).",
        "* Synthetic corruptions are diagnostic probes, not an experimental OOD benchmark.",
        "* The quantum section is a 3-qubit simulator feasibility check, not evidence of advantage.",
        "",
    ]
    (DST / "summary_report.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Paper / poster number sheet
# --------------------------------------------------------------------------- #
def _f(value, digits: int = 4, dash: str = "—") -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return dash
    if not np.isfinite(v):
        return dash
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
        return f"{v:.{digits-1}e}"
    return f"{v:.{digits}f}"


def _pm_sci(mean, sd, digits: int = 3) -> str:
    if pd.isna(mean):
        return "—"
    if pd.isna(sd) or float(sd) == 0.0:
        return f"{float(mean):.{digits}e}"
    return f"{float(mean):.{digits}e} ± {float(sd):.{digits}e}"


def write_paper_updates() -> None:
    """Write ``PAPER_AND_POSTER_UPDATES.md`` — copy-paste numbers for the paper."""
    metrics = json.loads((SRC / "metrics.json").read_text(encoding="utf-8"))
    audit = metrics["dataset"]
    split_meta = metrics["splits"]
    legacy = metrics.get("legacy_baseline", {})
    comp = pd.read_csv(SRC / "tables" / "model_comparison.csv")
    stats = pd.read_csv(SRC / "tables" / "statistical_tests.csv")
    abl = pd.read_csv(SRC / "tables" / "ablation.csv")
    per = pd.read_csv(SRC / "tables" / "per_descriptor_table.csv")
    probe = pd.read_csv(SRC / "tables" / "downstream_probe.csv")
    anom = pd.read_csv(SRC / "anomaly" / "anomaly_metrics.csv")

    def label(m: str) -> str:
        return MODEL_LABEL.get(m, m)

    def pm_row(sub, model):
        r = sub[sub["model"] == model]
        return None if not len(r) else r.iloc[0]

    lines: List[str] = []
    lines += [
        "# Q-PREP — final numbers for the paper and poster",
        "",
        f"Generated {date.today().isoformat()} from `{SRC.name}/`; every table "
        "also exists as CSV/Markdown in `results/tables/` and every figure at 300 DPI "
        "in `results/figures/`.",
        "",
        "**How to read this sheet.** All reconstruction / physical-consistency numbers "
        "are on the held-out **test** partition. Seed-based models (Linear AE, Vanilla AE, "
        "Q-PREP) are mean ± s.d. over **5 seeds**; PCA and Kernel PCA are deterministic "
        "(s.d. = 0). λ, Kernel-PCA γ and all anomaly cutoffs were selected on **validation** "
        "only. The test partition was evaluated once.",
        "",
        "## 1. Dataset and protocol (paste into Methods)",
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| Raw QM9 rows | {audit['raw_qm9_rows']:,} |",
        f"| Canonical uncharacterised molecules removed | {audit['uncharacterized_removed']:,} |",
        f"| Rows without a parsable SMILES removed | {audit.get('unparsable_smiles_removed', 0):,} |",
        f"| Overlap between those two exclusions | {audit.get('overlap_uncharacterized_and_unparsable', 0)} |",
        f"| **Modelled molecules** | **{audit['modelling_rows']:,}** |",
        f"| Input descriptors | {audit.get('n_features', 11)} (A, B, C, α, HOMO, LUMO, gap, r², ZPVE, Cv, U0) |",
        f"| Partitioning | 70/15/15 random **and** 70/15/15 Bemis–Murcko scaffold (`GroupShuffleSplit`) |",
        "| Scaling | `StandardScaler` + A/B/C percentile clipping, fitted on **train only** |",
        f"| Seeds | {int(comp['n_seeds'].max())} for learned models; mean ± s.d. reported |",
        "| λ grid (validation) | 0.0, 0.1, 1.0, 5.0, 20.0 |",
        "| Anomaly detectors | rule_gap, SPE, latent Mahalanobis, post-reconstruction gap residual |",
        "",
        "### Split sizes",
        "",
    ]
    rows = []
    for name, info in split_meta.items():
        rows.append({
            "split": name,
            "train": f"{info.get('n_train', 0):,}",
            "validation": f"{info.get('n_val', 0):,}",
            "test": f"{info.get('n_test', 0):,}",
            # A scaffold count is only meaningful for the grouped split.
            "scaffold groups": (f"{info.get('n_scaffolds', 0):,}" if name == "scaffold" else "—"),
            "gap identity noise floor (eV)": _f(info.get("gap_noise_floor_eV"), 3),
        })
    lines += [pd.DataFrame(rows).to_markdown(index=False), ""]

    # ---- headline ---------------------------------------------------------
    lines += [
        "## 2. Headline model comparison (test, mean ± s.d. over seeds)",
        "",
    ]
    rows = []
    for _, r in comp.iterrows():
        rows.append({
            "Split": r["split"],
            "Model": label(r["model"]),
            "Test MSE (standardised)": _pm(r["test_mse_mean"], r["test_mse_sd"], 4),
            "Test RMSE": _pm(r["test_rmse_mean"], r["test_rmse_sd"], 4),
            "Mean abs. gap residual (eV)": _pm_sci(r["test_gap_mean_ev"], r["test_gap_sd_ev"], 3),
            "p95 abs. gap residual (eV)": _f(r["test_gap_p95_ev"], 3),
            "Entropy MAE (J mol⁻¹ K⁻¹)": _pm(r["test_entropy_mae_mean"], r["test_entropy_mae_sd"], 2),
            "Seeds": int(r["n_seeds"]),
        })
    lines += [pd.DataFrame(rows).to_markdown(index=False), ""]
    lines += [
        "All errors are unsigned. No mixed-unit aggregate “physical MSE” is computed: "
        "the 11 descriptors have different units, so averaging them is not a physical "
        "quantity. Per-descriptor errors are in §6. “Mean abs. gap residual” is "
        "E[|gap − (LUMO − HOMO)|] in eV.",
        "",
    ]

    # ---- statistics -------------------------------------------------------
    lines += [
        "## 3. Paired statistical tests (Q-PREP vs baselines)",
        "",
    ]
    rows = []
    for _, r in stats.iterrows():
        rows.append({
            "Split": r["split"],
            "Comparison": r["comparison"],
            "Paired molecules": f"{int(r['n_pairs']):,}",
            "Wilcoxon p": _f(r["p_value"], 3),
            "Holm-corrected p": _f(r["p_value_holm"], 3),
            "Improvement (%)": f"{float(r['improvement_percent']):.2f}",
            "95% bootstrap CI (%)": f"[{float(r['ci95_low_percent']):.2f}, {float(r['ci95_high_percent']):.2f}]",
        })
    lines += [pd.DataFrame(rows).to_markdown(index=False), ""]
    lines += [
        "Positive improvement = Q-PREP has a lower per-molecule MSE than the baseline. "
        f"The CI is a {int(stats['n_bootstrap'].max()):,}-sample bootstrap over molecules "
        "(not over seeds); Holm correction is within each split.",
        "",
    ]

    # ---- lambda -----------------------------------------------------------
    lines += [
        "## 4. λ sweep on validation (λ selection protocol)",
        "",
        "Pre-registered rule: pick the λ > 0 with the lowest **validation reconstruction** "
        "MSE. λ = 0 is the Vanilla AE and is reported separately. The unconstrained optimum "
        "is recorded so the accuracy/physics trade-off is visible.",
        "",
    ]
    for split in split_meta:
        path = SRC / "tables" / f"{split}_lambda_sweep.csv"
        if not path.is_file():
            continue
        lt = pd.read_csv(path)
        rows = []
        for _, r in lt.iterrows():
            rows.append({
                "λ": _f(r["lambda"], 2),
                "Validation MSE (mean ± s.d.)": _pm(r["mean"], r["std"], 4),
                "Selected": "yes" if bool(r.get("selected", False)) else "",
                "Unconstrained optimum": "yes" if bool(r.get("unconstrained_optimum", False)) else "",
            })
        lines += [f"**{split.capitalize()} split**", "", pd.DataFrame(rows).to_markdown(index=False), ""]

    # ---- ablation ---------------------------------------------------------
    lines += [
        "## 5. Term-wise ablation (test, mean ± s.d. over seeds)",
        "",
    ]
    rows = []
    for split in split_meta:
        sub = abl[abl["split"] == split]
        base = sub[sub["variant"] == "recon_only"]
        base_mse = float(base["test_mse_mean"].iloc[0]) if len(base) else np.nan
        for _, r in sub.iterrows():
            delta = float(r["test_mse_mean"]) - base_mse
            rows.append({
                "Split": split,
                "Variant": r["variant"],
                "λ": _f(r["lambda"], 2),
                "Test MSE": _pm(r["test_mse_mean"], r["test_mse_sd"], 4),
                "ΔMSE vs recon_only": ("—" if not np.isfinite(delta) else f"{delta:+.4f}"),
                "Mean abs. gap residual (eV)": _pm_sci(r["test_gap_mean"], r["test_gap_sd"], 3),
                "Entropy MAE (J mol⁻¹ K⁻¹)": _pm(r["test_entropy_mean"], r["test_entropy_sd"], 2),
            })
    lines += [pd.DataFrame(rows).to_markdown(index=False), ""]

    # ---- per descriptor ---------------------------------------------------
    lines += [
        "## 6. Per-descriptor reconstruction error, native units (Q-PREP, test)",
        "",
        "MAPE is only defined for strictly positive descriptors; for HOMO, LUMO and U0 "
        "(which can be ≤ 0) sMAPE is the honest alternative. `n` is the test-set size.",
        "",
    ]
    for split in split_meta:
        sub = per[(per["split"] == split) & (per["model"] == "qprep")]
        if not len(sub):
            continue
        rows = []
        for _, r in sub.iterrows():
            mape_ok = bool(r.get("MAPE_defined", True))
            rows.append({
                "Descriptor": r["feature"],
                "Unit": r["unit"],
                "n": f"{int(r['n']):,}",
                "R²": _f(r["R2"], 4),
                "MAE": _f(r["MAE"], 4),
                "RMSE": _f(r["RMSE"], 4),
                "MAPE (%)": f"{float(r['MAPE_%']):.2f}" if mape_ok else "undefined (can be ≤ 0)",
                "sMAPE (%)": _f(r["sMAPE_%"], 2),
            })
        lines += [f"**{split.capitalize()} split**", "", pd.DataFrame(rows).to_markdown(index=False), ""]

    lines += [
        "### Per-descriptor R² by model (test)",
        "",
    ]
    for split in split_meta:
        sub = per[per["split"] == split]
        if not len(sub):
            continue
        piv = sub.pivot_table(index="feature", columns="model", values="R2")
        piv = piv[[m for m in MODEL_ORDER if m in piv.columns]]
        piv.columns = [label(m) for m in piv.columns]
        piv = piv.round(3).reset_index().rename(columns={"feature": "Descriptor"})
        lines += [f"**{split.capitalize()} split**", "", piv.to_markdown(index=False), ""]

    # ---- probe ------------------------------------------------------------
    lines += [
        "## 7. Downstream Ridge read-out from the 3-D latent (test)",
        "",
    ]
    rows = []
    for (split, model), g in probe.groupby(["split", "model"], sort=False):
        def val(target, metric):
            s = g[(g["target"] == target) & (g["metric"] == metric)]
            return (float(s["mean"].iloc[0]), float(s["sd"].iloc[0])) if len(s) else (np.nan, np.nan)

        gr2, gsd = val("gap", "R2")
        ur2, usd = val("u0_thermodynamic_stability", "R2")
        sr2, ssd = val("binary_stability", "stability_score_R2")
        auc, _ = val("binary_stability", "stability_ROC_AUC")
        prev, _ = val("binary_stability", "stability_prevalence_test")
        rows.append({
            "Split": split,
            "Model": label(model),
            "Gap R²": _pm(gr2, gsd, 3),
            "U0 R²": _pm(ur2, usd, 3),
            "Stability R²": _pm(sr2, ssd, 3),
            "Stability ROC-AUC": _f(auc, 3),
            "Stability prevalence (gap ≥ 2 eV)": _f(prev, 4),
        })
    lines += [pd.DataFrame(rows).to_markdown(index=False), ""]
    lines += [
        "The binary label “gap ≥ 2 eV” is almost always positive in QM9, so its AUC is "
        "near 0.5 and is not evidence either way. Gap and U0 regressions are the "
        "informative probes; R² is computed from 3 latent dimensions only.",
        "",
    ]

    # ---- anomaly ----------------------------------------------------------
    lines += [
        "## 8. Anomaly detection (test, validation-calibrated cutoffs)",
        "",
        "Two corruption tasks built from the test partition: **A** magnitude OOD "
        "(global scaling, additive shift, Gaussian noise) and **B** physical identity "
        "violation (broken gap identity, orbital swap, thermochemical shift). "
        "Thresholds are set on **validation** at 95% TPR. Scores are unsigned. "
        "Metrics below are computed for the validation-best seed of each model "
        "(anomaly detection is not seed-averaged).",
        "",
    ]
    q = anom[anom["model"] == "qprep"]
    for split in split_meta:
        sub = q[(q["split"] == split) & (q["task"].isin(["A", "B"]))]
        if not len(sub):
            continue
        rows = []
        for _, r in sub.iterrows():
            rows.append({
                "Task": r["task"],
                "Detector": DET_LABEL.get(r["detector"], r["detector"]),
                "ROC-AUC": _f(r["ROC_AUC"], 3),
                "PR-AUC": _f(r["PR_AUC"], 3),
                "FPR @ 95% TPR": _f(r["FPR_at_95TPR"], 4),
                "Test TPR @ cutoff": _f(r["TPR_at_95TPR_cutoff"], 3),
                "Validation cutoff": _f(r["threshold_95TPR"], 4),
                "n clean": f"{int(r['n_neg']):,}",
                "n corrupted": f"{int(r['n_pos']):,}",
            })
        lines += [f"**Q-PREP — {split.capitalize()} split**", "", pd.DataFrame(rows).to_markdown(index=False), ""]

    lines += ["### ROC-AUC by model and task (all four detectors)", ""]
    for split in split_meta:
        for task in ("A", "B"):
            sub = anom[(anom["split"] == split) & (anom["task"] == task)]
            if not len(sub):
                continue
            piv = sub.pivot_table(index="model", columns="detector", values="ROC_AUC")
            piv = piv.reindex([m for m in MODEL_ORDER if m in piv.index])
            piv = piv[[d for d in DET_ORDER if d in piv.columns]]
            piv.index = [label(m) for m in piv.index]
            piv.columns = [DET_LABEL.get(d, d) for d in piv.columns]
            piv = piv.round(3).reset_index().rename(columns={"index": "Model", "model": "Model"})
            lines += [
                f"**{split.capitalize()} split, Task {task}"
                f" ({'magnitude OOD' if task == 'A' else 'identity violation'})**",
                "",
                piv.to_markdown(index=False),
                "",
            ]
    lines += [
        "Honest reading: `rule_gap` is model-independent and cannot see pure scaling "
        "(the identity is preserved), so its FPR@95%TPR can be ~1.0 on Task A. That is "
        "a property of the corruption family, not a bug.",
        "",
    ]

    # ---- before / after ---------------------------------------------------
    head = metrics.get("headline", {})
    rnd = head.get("random", {})
    qr = rnd.get("qprep", {})
    vr = rnd.get("vanilla", {})
    pr = rnd.get("pca", {})
    lines += [
        "## 9. Before → after (reviewer items M1–M9)",
        "",
        "| Item | Before (single 80/20 run) | After (test, 5 seeds) |",
        "|---|---|---|",
        f"| Reconstruction MSE (standardised) | {_f(legacy.get('qprep_mse_standardized'), 4)} | "
        f"{_pm(qr.get('test_mse_mean'), qr.get('test_mse_sd'), 4)} (random), "
        f"{_pm(head.get('scaffold', {}).get('qprep', {}).get('test_mse_mean'), head.get('scaffold', {}).get('qprep', {}).get('test_mse_sd'), 4)} (scaffold) |",
        f"| “Physical MSE” (mixed units) | {_f(legacy.get('qprep_physical_mixed_mse'), 2)} | deleted; replaced by per-descriptor table |",
        f"| Gap violation (eV, unsigned) | {_f(legacy.get('qprep_gap_violation_mean_ev'), 3)} | {_pm_sci(qr.get('test_gap_mean_ev'), qr.get('test_gap_sd_ev'), 3)} |",
        f"| PCA gap violation (eV) | {_f(legacy.get('pca_gap_violation_mean_ev'), 3)} | {_pm_sci(pr.get('test_gap_mean_ev'), pr.get('test_gap_sd_ev'), 3)} (expected ≈ 0) |",
        "| Validation protocol | none (test used for selection) | scaler, λ, γ, detector cutoffs on validation |",
        "| Seeds / uncertainty | 1 | 5 seeds, mean ± s.d., Wilcoxon + bootstrap CI |",
        "| Splits | single random 80/20 | 70/15/15 random **and** Bemis–Murcko scaffold |",
        "| Anomaly detection | one signed score | 4 unsigned detectors, ROC/PR, FPR@95%TPR, validation cutoff |",
        "| Downstream probe | not reported | Ridge R² for gap / U0 / stability from the 3-D latent |",
        "| Quantum claim | “quantum-ready” | 3-qubit PennyLane simulator feasibility only, no advantage claim |",
        "",
    ]

    # ---- paste-ready statements ------------------------------------------
    b_det = q[(q["split"] == "random") & (q["task"] == "B")].sort_values("ROC_AUC", ascending=False)
    best_b = b_det.iloc[0] if len(b_det) else None
    a_det = q[(q["split"] == "random") & (q["task"] == "A")].sort_values("ROC_AUC", ascending=False)
    best_a = a_det.iloc[0] if len(a_det) else None
    lines += [
        "## 10. Paste-ready statements (paper abstract / poster bullets)",
        "",
        f"* **Dataset.** We study {audit['modelling_rows']:,} of the 133,885 QM9 molecules "
        f"(3,054 uncharacterised and the rows lacking a parsable SMILES removed, with an "
        f"explicit audit table), represented by 11 quantum-chemical descriptors.",
        f"* **Model.** Q-PREP compresses the 11 descriptors to a 3-D latent "
        "(11→64→32→3→32→64→11, SiLU activations, linear output) and reconstructs them; "
        "the loss adds an unsigned HOMO–LUMO identity penalty and an entropy head.",
        f"* **Reconstruction (random split).** Q-PREP test MSE is "
        f"{_pm(qr.get('test_mse_mean'), qr.get('test_mse_sd'), 4)} (standardised), vs "
        f"Vanilla AE {_pm(vr.get('test_mse_mean'), vr.get('test_mse_sd'), 4)} and "
        f"PCA {_pm(pr.get('test_mse_mean'), pr.get('test_mse_sd'), 4)}. "
        "Q-PREP is a physics-regularised model, not a reconstruction champion.",
        f"* **Physical consistency (random split).** Reconstruction satisfies "
        f"|gap − (LUMO − HOMO)| = {_pm_sci(qr.get('test_gap_mean_ev'), qr.get('test_gap_sd_ev'), 3)} eV "
        f"(mean ± s.d.), vs {_pm_sci(vr.get('test_gap_mean_ev'), vr.get('test_gap_sd_ev'), 3)} eV "
        "for the unregularised Vanilla AE. PCA is ≈ 0 **by construction**, because the "
        "identity is linear.",
        f"* **Non-definitional thermodynamics.** Entropy is derived as "
        "S = (H₂₉₈ − G₂₉₈)/298.15 K from two independent QM9 columns, neither of which is a "
        "model input; a latent head predicts it with MAE "
        f"{_f(qr.get('test_entropy_mae'), 1)} J mol⁻¹ K⁻¹ on the random split.",
    ]
    if best_a is not None:
        lines.append(
            f"* **Anomaly detection, Task A.** Best detector: {DET_LABEL.get(best_a['detector'], best_a['detector'])} "
            f"with ROC-AUC {_f(best_a['ROC_AUC'], 3)} and PR-AUC {_f(best_a['PR_AUC'], 3)} "
            f"on {int(best_a['n_pos']):,} corruptions against {int(best_a['n_neg']):,} clean molecules."
        )
    if best_b is not None:
        lines.append(
            f"* **Anomaly detection, Task B (identity violation).** Best detector: "
            f"{DET_LABEL.get(best_b['detector'], best_b['detector'])} with ROC-AUC "
            f"{_f(best_b['ROC_AUC'], 3)} and PR-AUC {_f(best_b['PR_AUC'], 3)} "
            f"(FPR {_f(best_b['FPR_at_95TPR'], 3)} at 95% TPR), on "
            f"{int(best_b['n_pos']):,} corruptions vs {int(best_b['n_neg']):,} clean molecules."
        )
    qp = probe[(probe["split"] == "random") & (probe["target"] == "gap") & (probe["metric"] == "R2")]
    if len(qp):
        best_probe = qp.sort_values("mean", ascending=False).iloc[0]
        lines.append(
            f"* **3-D latent carries physics.** A Ridge read-out from the 3-D latent "
            f"predicts the HOMO–LUMO gap with R² {_f(best_probe['mean'], 3)} "
            f"({label(best_probe['model'])}, random split), so the bottleneck is not "
            "merely an autoencoder artefact."
        )
    lines += [
        "",
        "### Do **not** claim",
        "",
        "* Quantum advantage, quantum speed-up, or “quantum-ready” — the PennyLane part is "
        "a 3-qubit state-vector feasibility demo with no advantage claim.",
        "* A reconstruction win over PCA: PCA is strong on MSE (and preserves the gap "
        "identity by construction).",
        "* That Q-PREP beats every baseline on every metric; the tables include the cases "
        "where it does not.",
        "",
        "## 11. Figure inventory (`results/figures/`, 300 DPI)",
        "",
        "* `reconstruction_and_probe.png` — test MSE with ± s.d. plus latent-probe R².",
        "* `ablation.png` — four ablation variants, mean ± s.d.",
        "* `roc_pr_taskA_random.png` / `roc_pr_taskB_random.png` (and scaffold versions) — "
        "four detectors, ROC and PR panels.",
        "* `per_descriptor_errors.png`, `per_descriptor_r2_random.png` / `_scaffold.png` — "
        "native-unit errors and R² per descriptor.",
        "* `lambda_sweep.png` — validation MSE and gap residual vs λ.",
        "* `model_comparison_random.png` / `_scaffold.png`, `anomaly_*_Task{A,B}_*.png` — "
        "dashboard companions.",
        "",
        "## 12. Provenance",
        "",
        f"* Run directory: `{SRC.name}/` (copied into `results/`).",
        "* Pipeline: `python evaluate.py` → `python scripts/export_anomaly_curves.py` → "
        "`python scripts/export_results.py`.",
        "* Notebook: `Q-PREP_revised_analysis.ipynb` (executed in place; outputs stored).",
        "* Regression tests: `python -m pytest tests -q` (13 tests).",
        "",
    ]
    (DST / "PAPER_AND_POSTER_UPDATES.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
def main() -> None:
    global SRC, DST
    ap = argparse.ArgumentParser(
        description="Consolidate a completed Q-PREP run into results/."
    )
    ap.add_argument("--src", default=str(SRC), help="run directory (default: results_revised)")
    ap.add_argument("--out", default=str(DST), help="destination (default: results)")
    args = ap.parse_args()
    SRC = Path(args.src).resolve()
    DST = Path(args.out).resolve()

    _copy_inputs()
    comp = build_model_comparison()
    build_ablation_lambda()
    build_per_descriptor()
    build_anomaly()
    build_probe()
    probe = pd.read_csv(SRC / "tables" / "downstream_probe.csv")
    anomaly = pd.read_csv(SRC / "anomaly" / "anomaly_metrics.csv")

    fig_reconstruction_and_probe(comp, probe)
    fig_ablation()
    fig_lambda()
    fig_per_descriptor()
    fig_anomaly_curves()
    fig_dashboard_companions(comp)
    fig_ablation_per_split()
    fig_lambda_per_split()
    write_summary_report(comp, probe, anomaly)
    write_paper_updates()
    markdown_all_tables()

    (DST / "README.md").write_text(
        "# results/\n\n"
        "Consolidated artefacts of the revised Q-PREP study.\n\n"
        "* `tables/` — CSV and Markdown tables (model comparison, ablation/λ, "
        "per-descriptor, anomaly, probe)\n"
        "* `figures/` — 300-DPI PNG figures and dashboard companions\n"
        "* `summary_report.md` — before/after headline numbers\n"
        "* `PAPER_AND_POSTER_UPDATES.md` — every final number, formatted for direct "
        "copy-paste into the paper/poster\n"
        "* `metrics.json`, `SUMMARY.md` — machine- and human-readable run summaries\n"
        "* `checkpoints/`, `splits/`, `scalers/`, `embeddings/`, `anomaly/` — "
        "reproducibility artefacts copied from the run\n",
        encoding="utf-8",
    )
    print(f"wrote consolidated results -> {DST}")


if __name__ == "__main__":
    main()

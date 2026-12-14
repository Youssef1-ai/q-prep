"""Print a compact before/after summary of a completed revised run."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_revised"


def show(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main() -> None:
    metrics = json.loads((RES / "metrics.json").read_text())
    audit = metrics["dataset"]
    show("DATASET")
    print(f"  QM9 rows audited ............. {audit['raw_qm9_rows']:,}")
    print(f"  uncharacterised removed ...... {audit['uncharacterized_removed']:,}")
    print(f"  modelled molecules .......... {audit['modelling_rows']:,}")
    print(f"  gap identity noise (mean |.|)  {audit['identity_noise']['mean_abs_ev']:.3e} eV")

    comp = pd.read_csv(RES / "tables" / "model_comparison.csv")
    show("MODEL COMPARISON (test, mean ± s.d. over 5 seeds)")
    for split in comp["split"].unique():
        print(f"\n[{split}]")
        sub = comp[comp["split"] == split]
        for _, r in sub.iterrows():
            print(
                f"  {r['model_label']:<38} MSE={r['test_mse_mean']:.4f} "
                f"± {r['test_mse_sd']:.4f}   |gap|={r['test_gap_mean_ev']:.3e} eV"
            )

    lam = pd.read_csv(RES / "tables" / "lambda_sweep_all.csv")
    show("LAMBDA SWEEP (validation)")
    for split in lam["split"].unique():
        g = lam[lam["split"] == split].groupby("lambda")["val_recon_mse_standardized"].mean()
        sel = pd.read_csv(RES / "tables" / f"{split}_lambda_sweep.csv")
        chosen = sel.loc[sel["selected"], "lambda"].iloc[0]
        print(f"\n[{split}] selected λ = {chosen:g}")
        for k, v in g.items():
            print(f"  λ={k:<5g} val MSE={v:.4f}")

    abl = pd.read_csv(RES / "tables" / "ablation.csv")
    show("ABLATION (test)")
    for _, r in abl.iterrows():
        print(
            f"  {r['split']:<9} {r['variant']:<14} MSE={r['test_mse_mean']:.4f} "
            f"± {r['test_mse_sd']:.4f}  |gap|={r['test_gap_mean']:.3e} eV"
        )

    stats = pd.read_csv(RES / "tables" / "statistical_tests.csv")
    show("PAIRED TESTS (Q-PREP vs baselines)")
    for _, r in stats.iterrows():
        print(
            f"  {r['split']:<9} {r['comparison']:<42} "
            f"p={r['p_value']:.3e}  Holm={r['p_value_holm']:.3e}  "
            f"impr={r['improvement_percent']:.2f}% "
            f"[{r['ci95_low_percent']:.2f}, {r['ci95_high_percent']:.2f}]"
        )

    probe = pd.read_csv(RES / "tables" / "downstream_probe.csv")
    show("DOWNSTREAM 3D-LATENT PROBE (R²)")
    r2 = probe[probe["metric"].isin(["R2", "stability_score_R2"])]
    for split in r2["split"].unique():
        print(f"\n[{split}]")
        print(r2[r2["split"] == split].pivot_table(index="model", columns="target", values="mean").round(3).to_string())

    an = pd.read_csv(RES / "anomaly" / "anomaly_metrics.csv")
    show("ANOMALY DETECTION (Q-PREP, test)")
    q = an[(an["model"] == "qprep") & (an["task"].isin(["A", "B"]))]
    print(q[["split", "task", "detector", "ROC_AUC", "PR_AUC", "FPR_at_95TPR"]].to_string(index=False))

    legacy = metrics.get("legacy_baseline", {})
    show("BEFORE → AFTER")
    print(f"  legacy Q-PREP MSE (single 80/20 run) .... {legacy.get('qprep_mse_standardized'):.4f}")
    head = metrics["headline"]["random"]["qprep"]
    print(f"  revised Q-PREP MSE (test, 5 seeds) ...... {head['test_mse_mean']:.4f} ± {head['test_mse_sd']:.4f}")
    print(f"  legacy mixed-unit 'physical MSE' ....... {legacy.get('qprep_physical_mixed_mse'):.2f}  (deleted)")
    print(f"  legacy gap violation ................... {legacy.get('qprep_gap_violation_mean_ev'):.3e} eV")
    print(f"  revised gap violation .................. {head['test_gap_mean_ev']:.3e} eV")


if __name__ == "__main__":
    main()

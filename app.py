"""Q-PREP revised dashboard (Streamlit).

What changed relative to the pre-revision app
---------------------------------------------
* "PINN" is gone: the model is a *Physics-Regularized Autoencoder*.
* "Quantum-Ready" claims are gone: the 3-qubit PennyLane run is labelled as a
  simulator feasibility check with no advantage claim.
* Splits are explicit (Random / Bemis-Murcko scaffold) and selected in the UI.
* Every violation score is unsigned (|.|) and reported in eV.
* Four detectors are shown with ROC/PR curves and the *validation* cutoff.
* Per-descriptor R²/MAE/MAPE replace the old mixed-unit "physical MSE".
* Ablation bars carry mean ± s.d. over seeds; Wilcoxon p-values and bootstrap
  CIs are shown alongside.
* The downstream probe reports the R² of a Ridge read-out from the 3D latent.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from molcompress.config import FEATURES, RESULTS_DIR  # noqa: E402

st.set_page_config(page_title="Q-PREP · Physics-Regularized Autoencoder", layout="wide")

DETECTOR_LABELS = {
    "rule_gap": "Rule-based algebraic check (input)",
    "spe": "Reconstruction SPE",
    "mahal": "Latent Mahalanobis",
    "gap_resid": "Post-reconstruction gap residual",
}
MODEL_LABELS = {
    "pca": "PCA (3 components)",
    "linear": "Linear AE (3D)",
    "kpca": "Kernel PCA (RBF, 3 components)",
    "vanilla": "Vanilla AE (λ = 0)",
    "qprep": "Q-PREP (Physics-Regularized AE)",
    "recon_only": "Ablation: reconstruction only",
    "recon+gap": "Ablation: reconstruction + gap",
    "recon+thermo": "Ablation: reconstruction + entropy",
    "all": "Ablation: all terms",
}


# --------------------------------------------------------------------------- #
# Artifact loading
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def read_csv(path: str, mtime: float):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def read_json(path: str, mtime: float):
    return json.loads(Path(path).read_text())


def load_csv(rel: str) -> pd.DataFrame | None:
    p = Path(rel)
    if not p.is_file():
        return None
    return read_csv(str(p), p.stat().st_mtime)


def load_json(rel: str) -> dict | None:
    p = Path(rel)
    if not p.is_file():
        return None
    return read_json(str(p), p.stat().st_mtime)


# The consolidated, presentation-ready copy lives in ``results/``.  If it has not
# been built yet, fall back to the raw pipeline output in ``results_revised/``.
# ``QPREP_RESULTS_DIR`` lets tests point the dashboard at an alternate run.
_CONSOLIDATED = Path(os.environ.get("QPREP_RESULTS_DIR", ROOT / "results"))
_RES_RAW = Path(RESULTS_DIR)
RES = _CONSOLIDATED if (_CONSOLIDATED / "metrics.json").is_file() else _RES_RAW

metrics = load_json(RES / "metrics.json")
if metrics is None:
    st.title("Q-PREP · Physics-Regularized Autoencoder")
    st.warning("Results are not ready yet — the study has not finished writing its artefacts.")
    st.markdown(
        "The dashboard reads a completed run. To produce it:\n\n"
        "```powershell\n"
        "python evaluate.py                  # 5-seed study -> results_revised/\n"
        "python scripts/export_results.py    # consolidate -> results/\n"
        "```\n\n"
        f"Looking for `metrics.json` in `{_CONSOLIDATED}` or `{_RES_RAW}`.\n\n"
        "If a run is in progress, refresh this page once the log reports "
        "`wrote consolidated results`."
    )
    st.stop()

audit = metrics.get("dataset", {})
split_info = metrics.get("splits", {})
comparison = load_csv(RES / "tables" / "model_comparison.csv")
per_desc = load_csv(RES / "tables" / "per_descriptor_table.csv")
ablation = load_csv(RES / "tables" / "ablation.csv")
stats = load_csv(RES / "tables" / "statistical_tests.csv")
probe = load_csv(RES / "tables" / "downstream_probe.csv")
anomaly = load_csv(RES / "anomaly" / "anomaly_metrics.csv")
thresholds = load_csv(RES / "anomaly" / "thresholds.csv")
features_csv = load_csv(RES / "tables" / "feature_table.csv")
lambda_sweep = load_csv(RES / "tables" / "lambda_sweep_all.csv")

splits = sorted(split_info.keys()) or ["random"]
if comparison is not None and "split" in comparison:
    splits = sorted(set(splits) | set(comparison["split"].unique()))

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("Q-PREP · Physics-Regularized Autoencoder")
st.caption(
    "11 quantum-chemical descriptors → 3D latent → reconstruction, with a "
    "HOMO–LUMO identity penalty and a thermodynamic-consistency head. "
    "All numbers below come from the saved run artifacts (`results/`)."
)

with st.sidebar:
    st.header("Controls")
    split = st.selectbox("Data split", splits, index=0)
    st.caption(
        "Random = 70/15/15 shuffle. Scaffold = Bemis–Murcko group split with "
        "no shared scaffold across partitions."
    )
    model_choices = [
        m for m in ["pca", "kpca", "vanilla", "qprep"]
        if comparison is not None and m in set(comparison["model"].unique())
    ]
    latent_model = st.selectbox(
        "Latent model (3D view)", model_choices or ["qprep"],
        format_func=lambda m: MODEL_LABELS.get(m, m),
    )
    st.divider()
    st.markdown(
        "**Scope note.** The PennyLane component is a 3-qubit simulator "
        "feasibility check. It is not evidence of quantum advantage."
    )


def fmt(value, digits=4):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(v):
        return "—"
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e4):
        return f"{v:.{digits}e}"
    return f"{v:.{digits}f}"


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_overview, tab_recon, tab_physics, tab_ablation, tab_anomaly, tab_latent, tab_quantum = st.tabs(
    [
        "Overview",
        "Reconstruction",
        "Physics fidelity",
        "Ablation & statistics",
        "Anomaly detection",
        "3D latent",
        "Quantum feasibility",
    ]
)

# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("QM9 rows audited", f"{audit.get('raw_qm9_rows', 0):,}")
    c2.metric("Uncharacterised removed", f"{audit.get('uncharacterized_removed', 0):,}")
    c3.metric("Modelled molecules", f"{audit.get('modelling_rows', 0):,}")
    c4.metric("Model input descriptors", audit.get("n_features", len(FEATURES)))

    st.subheader("Split sizes")
    rows = []
    for name, info in split_info.items():
        rows.append(
            {
                "split": name,
                "train": info.get("n_train"),
                "validation": info.get("n_val"),
                "test": info.get("n_test"),
                "scaffolds": info.get("n_scaffolds", "—"),
                "gap noise floor (eV)": info.get("gap_noise_floor_eV"),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("The 11 descriptors and their physical units")
    if features_csv is not None:
        st.dataframe(features_csv, hide_index=True, width="stretch")
    st.caption(
        "HOMO, LUMO, gap and ZPVE are converted from Hartree to eV "
        "(27.211386245988 eV/Ha) so that the identity residual and the anomaly "
        "threshold share one physical unit. α is in Bohr³, r² in Bohr², "
        "rotational constants in GHz, Cv in cal·mol⁻¹·K⁻¹, U0 in Hartree."
    )

    legacy = metrics.get("legacy_baseline", {})
    if legacy:
        st.subheader("Before → after (the reviewer’s M1–M9)")
        head = metrics.get("headline", {}).get(split, {})
        q = head.get("qprep", {})
        before_after = pd.DataFrame(
            [
                {
                    "item": "Reconstruction MSE (standardised)",
                    "before (single 80/20 run)": legacy.get("qprep_mse_standardized"),
                    "after (test, 5 seeds)": q.get("test_mse_mean"),
                },
                {
                    "item": "‘Physical MSE’ (mixed units)",
                    "before (single 80/20 run)": legacy.get("qprep_physical_mixed_mse"),
                    "after (test, 5 seeds)": "deleted — replaced by per-descriptor table",
                },
                {
                    "item": "Gap violation |gap−(LUMO−HOMO)| (eV)",
                    "before (single 80/20 run)": legacy.get("qprep_gap_violation_mean_ev"),
                    "after (test, 5 seeds)": q.get("test_gap_mean_ev"),
                },
                {
                    "item": "Validation protocol",
                    "before (single 80/20 run)": "none (test used for selection)",
                    "after (test, 5 seeds)": "70/15/15; scaler, λ, γ, thresholds on validation",
                },
                {
                    "item": "Seeds / uncertainty",
                    "before (single 80/20 run)": "1",
                    "after (test, 5 seeds)": "5 seeds, mean ± s.d., Wilcoxon + bootstrap",
                },
            ]
        )
        st.dataframe(before_after, hide_index=True, width="stretch")

    st.subheader("Headline model comparison")
    if comparison is not None:
        sub = comparison[comparison["split"] == split].copy()
        show = pd.DataFrame(
            {
                "model": sub["model_label"],
                "test MSE (std)": [f"{m:.4f} ± {s:.4f}" for m, s in zip(sub["test_mse_mean"], sub["test_mse_sd"])],
                "test RMSE (std)": [f"{m:.4f} ± {s:.4f}" for m, s in zip(sub["test_rmse_mean"], sub["test_rmse_sd"])],
                "gap violation (eV)": [f"{m:.3e} ± {s:.3e}" for m, s in zip(sub["test_gap_mean_ev"], sub["test_gap_sd_ev"])],
                "entropy MAE (J/mol/K)": [fmt(v, 2) for v in sub["test_entropy_mae_mean"]],
                "seeds": sub["n_seeds"],
            }
        )
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption(
            "MSE is in standardised units because the 11 descriptors have "
            "different physical units; averaging raw units is not a physical "
            "quantity and is no longer reported."
        )

    st.subheader("What this revision does and does not claim")
    st.markdown(
        "- The physics penalty is a **regulariser**: it buys HOMO–LUMO identity "
        "consistency, not free reconstruction accuracy.\n"
        "- PCA preserves `gap = LUMO − HOMO` *by construction* (the identity is "
        "linear), so its near-zero violation is expected, not an achievement.\n"
        "- The value of Q-PREP is therefore evaluated on physical consistency, "
        "calibration and anomaly detection — not on a headline reconstruction gain."
    )

# --------------------------------------------------------------------------- #
# Reconstruction
# --------------------------------------------------------------------------- #
with tab_recon:
    st.subheader(f"Reconstruction error — {split} split")
    if comparison is not None:
        sub = comparison[comparison["split"] == split]
        fig = px.bar(
            sub,
            x="model_label",
            y="test_mse_mean",
            error_y="test_mse_sd",
            labels={"model_label": "", "test_mse_mean": "Test MSE (standardised)"},
            color="model",
            color_discrete_map={
                "pca": "#38BDF8", "kpca": "#F59E0B", "linear": "#A78BFA",
                "vanilla": "#94A3B8", "qprep": "#10B981",
            },
        )
        fig.update_layout(showlegend=False, height=430)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Per-descriptor error in native units")
    if per_desc is not None:
        sub = per_desc[per_desc["split"] == split]
        models = sorted(sub["model"].unique())
        chosen = st.multiselect(
            "Models", models, default=[m for m in ["pca", "vanilla", "qprep"] if m in models],
            format_func=lambda m: MODEL_LABELS.get(m, m),
        )
        if chosen:
            table = sub[sub["model"].isin(chosen)].copy()
            table["model"] = table["model"].map(lambda m: MODEL_LABELS.get(m, m))
            st.dataframe(
                table[["model", "feature", "unit", "n", "R2", "MAE", "RMSE", "MAPE_%", "sMAPE_%"]],
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "MAPE is undefined for descriptors that can be ≤ 0 (HOMO, LUMO, "
                "U0); sMAPE is shown instead. No aggregate multi-unit error is "
                "computed."
            )
            pivot = table.pivot_table(index="feature", columns="model", values="R2")
            fig = px.imshow(
                pivot, text_auto=".2f", color_continuous_scale="Teal",
                labels={"color": "R²"},
            )
            st.plotly_chart(fig, width="stretch")

    st.subheader("Coefficient of determination by descriptor")
    img = RES / "figures" / f"per_descriptor_r2_{split}.png"
    if img.is_file():
        st.image(str(img), caption=f"Per-descriptor R² — {split} split (test)")

# --------------------------------------------------------------------------- #
# Physics fidelity
# --------------------------------------------------------------------------- #
with tab_physics:
    st.subheader("What is enforced, and how it is measured")
    st.markdown(
        "The physics term is `λ · mean([(ĝap − (LUMÔ − HÔMO)) / σ_gap]²)` in eV, "
        "where σ_gap is the training-set standard deviation of the gap. "
        "`L_nonlinear` from the earlier manuscript is removed: it was never "
        "defined independently of the reconstruction loss.\n\n"
        "The reported violation is **always unsigned**: "
        "`|gap − (LUMO − HOMO)|` in eV."
    )

    if lambda_sweep is not None:
        sub = lambda_sweep[lambda_sweep["split"] == split]
        g = sub.groupby("lambda").agg(
            val_mse=("val_recon_mse_standardized", "mean"),
            val_mse_sd=("val_recon_mse_standardized", "std"),
            val_gap=("val_gap_violation_mean_ev", "mean"),
        ).reset_index()
        col1, col2 = st.columns(2)
        with col1:
            fig = px.line(g, x="lambda", y="val_mse", markers=True,
                          labels={"lambda": "λ", "val_mse": "Validation reconstruction MSE"})
            fig.update_xaxes(type="log")
            fig.update_layout(height=380, title="λ sweep — reconstruction")
            st.plotly_chart(fig, width="stretch")
        with col2:
            fig = px.line(g, x="lambda", y="val_gap", markers=True,
                          labels={"lambda": "λ", "val_gap": "Validation |gap residual| (eV)"})
            fig.update_xaxes(type="log")
            fig.update_layout(height=380, title="λ sweep — physical violation")
            st.plotly_chart(fig, width="stretch")
        st.caption(
            "λ is selected on the validation partition as the best reconstruction "
            "MSE among λ > 0. The unconstrained optimum (often λ = 0) is recorded "
            "in the sweep table so that the trade-off is visible."
        )
        st.dataframe(g, hide_index=True, width="stretch")

    st.subheader("Gap identity residual on test data")
    emb = load_csv(RES / "embeddings" / f"{split}_test_embeddings.csv")
    if emb is not None:
        cols = [c for c in ["gap_resid_input", "gap_resid_vanilla", "gap_resid_qprep"] if c in emb.columns]
        long = emb[cols].melt(var_name="score", value_name="abs_residual_ev")
        long["score"] = long["score"].str.replace("gap_resid_", "").map(
            lambda s: {"input": "measured input", "vanilla": "Vanilla AE", "qprep": "Q-PREP"}.get(s, s)
        )
        fig = px.histogram(long, x="abs_residual_ev", color="score", nbins=80,
                           barmode="overlay", log_y=True,
                           labels={"abs_residual_ev": "|gap − (LUMO − HOMO)| (eV)", "score": ""})
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "All residuals are unsigned. The input curve is the QM9 data’s own "
            "noise floor; the AE curves are post-reconstruction."
        )

    st.subheader("Entropy is not definitional")
    st.markdown(
        "The earlier manuscript wrote `G = H − TS` and then *defined* `S` from it. "
        "Here `S = (H₂₉₈ − G₂₉₈)/298.15 K` is computed from independent QM9 "
        "columns and predicted by a small head on the 3D latent. The entropy head "
        "is therefore a genuine target, and the thermodynamic term is optional."
    )

# --------------------------------------------------------------------------- #
# Ablation & statistics
# --------------------------------------------------------------------------- #
with tab_ablation:
    st.subheader(f"Term-wise ablation — {split} split (mean ± s.d. over seeds)")
    if ablation is not None:
        sub = ablation[ablation["split"] == split]
        if len(sub):
            fig = px.bar(
                sub, x="variant", y="test_mse_mean", error_y="test_mse_sd",
                color="variant",
                color_discrete_map={
                    "recon_only": "#94A3B8", "recon+gap": "#38BDF8",
                    "recon+thermo": "#F59E0B", "all": "#10B981",
                },
                labels={"variant": "", "test_mse_mean": "Test MSE (standardised)"},
            )
            fig.update_layout(showlegend=False, height=400)
            st.plotly_chart(fig, width="stretch")
            st.dataframe(
                sub[["variant", "lambda", "test_mse_mean", "test_mse_sd",
                     "test_gap_mean", "test_gap_sd", "test_entropy_mean", "test_entropy_sd"]],
                hide_index=True, width="stretch",
            )
            st.caption("`recon+gap` adds the HOMO–LUMO penalty; `recon+thermo` adds the entropy head; `all` combines them.")

    st.subheader("Paired Wilcoxon signed-rank + bootstrap 95% CI")
    if stats is not None:
        sub = stats[stats["split"] == split]
        if len(sub):
            view = pd.DataFrame(
                {
                    "comparison": sub["comparison"],
                    "Wilcoxon p": [fmt(p) for p in sub["p_value"]],
                    "Holm p": [fmt(p) for p in sub["p_value_holm"]],
                    "improvement vs baseline": [f"{v:.2f}%" for v in sub["improvement_percent"]],
                    "95% CI": [f"[{lo:.2f}%, {hi:.2f}%]" for lo, hi in zip(sub["ci95_low_percent"], sub["ci95_high_percent"])],
                    "paired molecules": sub["n_pairs"],
                }
            )
            st.dataframe(view, hide_index=True, width="stretch")
            st.caption(
                "Positive improvement means Q-PREP has lower per-molecule MSE. "
                "The CI is a 2,000-sample bootstrap over molecules, not over seeds."
            )

    st.subheader("Downstream Ridge probe from the 3D latent")
    if probe is not None:
        sub = probe[
            (probe["split"] == split)
            & (probe["metric"].isin(["R2", "stability_score_R2"]))
        ]
        if len(sub):
            table = sub.pivot_table(index="model_label", columns="target", values="mean")
            table.columns = [
                {"gap": "gap (eV)", "u0_thermodynamic_stability": "U0 (Hartree)",
                 "binary_stability": "stability (gap ≥ 2 eV)"}.get(c, c)
                for c in table.columns
            ]
            st.dataframe(table.round(3), width="stretch")
            st.caption(
                "R² of a Ridge read-out trained on the 3D latent. For seed-based "
                "models the value is the mean over seeds (s.d. in the CSV)."
            )

# --------------------------------------------------------------------------- #
# Anomaly detection
# --------------------------------------------------------------------------- #
with tab_anomaly:
    st.subheader("Two corruption tasks, four detectors")
    st.markdown(
        "**Task A — magnitude OOD:** global scaling, additive shift, Gaussian "
        "noise. **Task B — physical identity violation:** broken "
        "`gap = LUMO − HOMO`, orbital swap, thermochemical shift. "
        "Thresholds are calibrated on the **validation** partition only; the test "
        "partition is opened once. All scores are non-negative."
    )

    if anomaly is not None:
        models = sorted(anomaly["model"].unique())
        col1, col2 = st.columns([1, 1])
        with col1:
            task = st.selectbox("Task", ["A", "B", "all"], index=0,
                                format_func=lambda t: {"A": "Task A — magnitude OOD",
                                                       "B": "Task B — identity violation",
                                                       "all": "Both tasks pooled"}[t])
        with col2:
            chosen_model = st.selectbox(
                "Model", models, index=models.index("qprep") if "qprep" in models else 0,
                format_func=lambda m: MODEL_LABELS.get(m, m),
            )

        sub = anomaly[(anomaly["split"] == split) & (anomaly["model"] == chosen_model) & (anomaly["task"] == task)]
        if len(sub):
            view = pd.DataFrame(
                {
                    "detector": sub["detector"].map(lambda d: DETECTOR_LABELS.get(d, d)),
                    "ROC-AUC": [fmt(v, 3) for v in sub["ROC_AUC"]],
                    "PR-AUC": [fmt(v, 3) for v in sub["PR_AUC"]],
                    "FPR @ 95% TPR (validation cutoff)": [fmt(v, 4) for v in sub["FPR_at_95TPR"]],
                    "test TPR @ cutoff": [fmt(v, 3) for v in sub["TPR_at_95TPR_cutoff"]],
                    "validation cutoff": [fmt(v) for v in sub["threshold_95TPR"]],
                }
            )
            st.dataframe(view, hide_index=True, width="stretch")

            st.caption(
                "FPR@95%TPR is calibrated on validation positives. A detector that "
                "cannot see a corruption family (e.g. the algebraic rule under pure "
                "scaling, which preserves the identity) will flag clean molecules "
                "at that operating point — that is the finding, not a bug. "
                "Detectors are evaluated on the best-validation seed of each model."
            )

        st.subheader("ROC and precision–recall curves")
        curve_files = sorted(
            (RES / "anomaly").glob(f"curves_{split}_{chosen_model}_{task}_*.csv")
        )
        if not curve_files:
            st.info(
                "Curve CSVs not found for this selection. Run "
                "`python scripts/export_anomaly_curves.py` after the pipeline "
                "(it recomputes scores from the saved checkpoints)."
            )
        else:
            frames = [pd.read_csv(f) for f in curve_files]
            allc = pd.concat(frames, ignore_index=True)
            allc["detector"] = allc["detector"].map(lambda d: DETECTOR_LABELS.get(d, d))
            fig = px.line(allc, x="fpr", y="tpr", color="detector",
                          labels={"fpr": "False positive rate", "tpr": "True positive rate"})
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1,
                          line=dict(dash="dash", color="#94A3B8"))
            fig.update_layout(height=420, title="ROC")
            st.plotly_chart(fig, width="stretch")

            fig = px.line(allc, x="recall", y="precision", color="detector",
                          labels={"recall": "Recall", "precision": "Precision"})
            fig.update_layout(height=420, title="Precision–recall")
            st.plotly_chart(fig, width="stretch")
            st.caption(
                "Curves are interpolated on a 101-point grid from the saved "
                "per-molecule scores; the operating point marked in the table is "
                "the validation cutoff."
            )

        if thresholds is not None:
            st.subheader("Validation-calibrated cutoffs")
            tsub = thresholds[(thresholds["split"] == split) & (thresholds["model"] == chosen_model)]
            if len(tsub):
                st.dataframe(tsub, hide_index=True, width="stretch")

# --------------------------------------------------------------------------- #
# 3D latent
# --------------------------------------------------------------------------- #
with tab_latent:
    emb = load_csv(RES / "embeddings" / f"{split}_test_embeddings.csv")
    if emb is None:
        st.info("No embedding file for this split.")
    else:
        zcols = [c for c in emb.columns if c.startswith(f"z_{latent_model}_")]
        if len(zcols) < 3:
            st.warning("This model has no 3D latent in the embedding file.")
        else:
            colour_options = [
                "true_gap",
                "true_u0",
                "gap_resid_input",
                f"spe_{latent_model}",
                f"gap_resid_{latent_model}",
            ]
            colour_options = [c for c in colour_options if c in emb.columns]
            color_by = st.selectbox(
                "Colour by",
                colour_options,
                format_func=lambda c: {
                    "true_gap": "HOMO–LUMO gap (eV)",
                    "true_u0": "U0 (Hartree)",
                    "gap_resid_input": "input |gap residual| (eV)",
                    f"spe_{latent_model}": "reconstruction SPE",
                    f"gap_resid_{latent_model}": "post-reconstruction |gap residual| (eV)",
                }.get(c, c),
            )
            plot = emb.copy()
            plot["stability"] = np.where(plot["true_gap"] >= 2.0, "gap ≥ 2 eV", "gap < 2 eV")
            fig = px.scatter_3d(
                plot, x=zcols[0], y=zcols[1], z=zcols[2],
                color=color_by, symbol="stability",
                hover_data=["mol_id"],
                labels={zcols[0]: "z₁", zcols[1]: "z₂", zcols[2]: "z₃"},
                color_continuous_scale="Teal" if plot[color_by].dtype != object else None,
            )
            fig.update_traces(marker=dict(size=3, opacity=0.75))
            fig.update_layout(height=650, margin=dict(l=0, r=0, t=30, b=0))
            st.plotly_chart(fig, width="stretch")
            st.caption(
                "Colours other than the two gap-residual options are physical "
                "targets, not model outputs. The test partition is plotted; no "
                "training molecule appears here."
            )

# --------------------------------------------------------------------------- #
# Quantum feasibility
# --------------------------------------------------------------------------- #
with tab_quantum:
    q = load_json(RES / "quantum_feasibility.json")
    st.subheader("3-qubit PennyLane feasibility check (P2-1)")
    st.warning(
        "Scope: this is a feasibility demonstration on a state-vector simulator. "
        "It is **not** evidence of quantum advantage, quantum speed-up, or "
        "superiority over the classical autoencoder. The earlier ‘Quantum-Ready’ "
        "claim has been removed."
    )
    if q is None:
        st.info("No `quantum_feasibility.json` found (the demo is optional and is skipped in quick runs).")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Qubits", q.get("n_qubits"))
        c2.metric("Samples", q.get("n_samples"))
        c3.metric("Latent R² (unit box)", fmt(q.get("r2_latent_reconstruction_unit_box"), 3))
        st.json(q)
        img = RES / "figures" / "quantum_feasibility.png"
        if img.is_file():
            st.image(str(img), caption="Read-out vs target latent (first dimension), 3-qubit simulator")

st.divider()
st.caption(
    "Q-PREP revision · leakage-free splits · train-only scaler · 5 seeds · "
    "unsigned physical residuals · validation-calibrated detectors · "
    "no mixed-unit aggregate error."
)

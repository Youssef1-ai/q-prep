# Q-PREP — Physics-Regularized Autoencoder for QM9

Compressing **11 quantum-chemical descriptors** of a molecule into a **3-dimensional
latent vector** — and back — while a differentiable penalty forces the reconstruction
to obey the HOMO–LUMO identity `gap = lumo − homo` in electron-volts, and a second head
predicts a **non-definitional** thermodynamic quantity (entropy) from the same 3D code.

This is the revised Q-PREP study (v2). The earlier version called the model a "PINN"
and advertised "quantum-ready" compression; both claims are removed here. The model is
an **autoencoder with physics regularization**, and the PennyLane component is a
3-qubit **simulator feasibility check only**.

---

## Why this matters

Screening large chemical libraries means touching enormous tables of quantum-chemical
properties: QM9 alone is 133,885 molecules × 11 descriptors, and each descriptor costs
seconds to hours of DFT to produce. Two practical problems follow, and this project
targets both:

1. **Compact, information-dense representations.** A 3D code that still reconstructs
   all 11 properties is cheap to store, index, visualize and feed to downstream models.
   Here it retains substantially more information than a 3-component PCA (56–58 % lower
   reconstruction error, p < 10⁻³⁰⁰), i.e. geometry, polarizability, orbital energies and
   thermodynamic quantities survive a 3.7× dimensionality reduction.
2. **Physical consistency is not optional in chemistry.** Generic compression treats
   descriptors as independent coordinates and happily produces reconstructions that
   violate known physics. Q-PREP builds the identity into the training objective, so
   the latent space is regularized toward reconstructions that are chemically
   self-consistent — which is exactly what makes the same model usable as a
   **sanity checker** for user-supplied or generated molecules: a corrupted or edited
   row (wrong gap, swapped orbitals, shifted thermochemistry) gets a high
   reconstruction error and is flagged. On synthetic corruptions the reconstruction
   detector reaches **ROC-AUC 0.998** (magnitude corruptions) and **0.899**
   (identity-breaking corruptions), versus 0.836 / 0.830 for a hand-written algebraic
   rule.

The honest caveat, stated up front: in QM9 `gap` is *defined* as `lumo − homo`, so any
affine model preserves the identity by construction. PCA's ~10⁻⁵ eV violation is not an
achievement. The physics term earns its keep as a **regularizer of the compressed
representation** and as a **stability filter outside the dataset manifold** — not as a
headline "PINN beats PCA" claim, and not as a substitute for DFT.

---

## The idea of the algorithm

```
11 descriptors → 64 → 32 → [ 3 ] → 32 → 64 → 11   (SiLU, linear output)
```

* **Inputs (11):** rotational constants `A, B, C` (GHz), isotropic polarizability
  `alpha` (Bohr³), frontier orbital energies `homo`, `lumo` and `gap` (eV), electronic
  spatial extent `r2` (Bohr²), zero-point vibrational energy `zpve` (eV), heat capacity
  `cv` (cal·mol⁻¹·K⁻¹), internal energy `u0` (Hartree). Electronic descriptors and ZPVE
  are converted from Hartree with 27.211386245988 eV/Ha so every term in the physics
  loss shares one unit.
* **Training loss:**

  ```
  L = MSE(x, x̂)  +  λ · mean( [(ĝap − (LUMÔ − HÔMO)) / σ_gap]² )  +  λ · MSE(S, Ŝ)
  ```

  The gap penalty is applied to the **reconstruction**, computed **after unscaling**
  (differentiable torch buffers, not NumPy) so gradients reach the encoder. λ is swept
  over `{0, 0.1, 1, 5, 20}` and the physics operating point is chosen on **validation**
  reconstruction MSE.
* **Entropy head (non-definitional):** `S = (H₂₉₈ − G₂₉₈)/298.15 K` is computed from two
  QM9 columns that are **never model inputs**, and is predicted from the 3D latent. The
  network predicts entropy instead of restating `G = H − TS`.
* **Leakage-free protocol:** 70/15/15 splits, both **random** and **Bemis–Murcko
  scaffold** (GroupShuffleSplit on RDKit scaffolds); scaler and A/B/C clip bounds fitted
  on **training rows only**; 5 seeds; paired Wilcoxon tests with Holm correction and
  2,000-sample bootstrap confidence intervals.
* **Baselines:** PCA (3), Kernel PCA (RBF, 3), Linear AE (3D), Vanilla AE (λ = 0).
* **Anomaly detection:** four detectors — algebraic `rule_gap`, reconstruction SPE,
  latent Mahalanobis, post-reconstruction gap residual — with thresholds calibrated on
  validation only. Two synthetic corruption families: **A** (magnitude/OOD) and **B**
  (broken physical identity).

---

## Results (test set, 5 seeds, mean ± s.d.)

### Reconstruction and physical consistency

| Split | Model | Test MSE (std. units) | Gap violation (eV) | Entropy MAE (J·mol⁻¹·K⁻¹) |
|---|---|---|---|---|
| random | PCA (3 comp.) | 0.2393 | 8.2×10⁻⁶ | — |
| random | Kernel PCA (RBF) | 0.5990 | 4.1×10⁻⁵ | — |
| random | Linear AE (3D) | 0.2392 ± 0.0000 | 1.8×10⁻³ | — |
| random | Vanilla AE (λ = 0) | 0.1036 ± 0.0018 | 1.25×10⁻² | — |
| random | **Q-PREP** | **0.1046 ± 0.0014** | **7.3×10⁻³ ± 3.4×10⁻⁴** | **7.38 ± 0.08** |
| scaffold | PCA (3 comp.) | 0.2713 | 8.4×10⁻⁶ | — |
| scaffold | Kernel PCA (RBF) | 0.6243 | 3.8×10⁻⁵ | — |
| scaffold | Linear AE (3D) | 0.2698 ± 0.0024 | 1.2×10⁻² | — |
| scaffold | Vanilla AE (λ = 0) | 0.1086 ± 0.0023 | 1.1×10⁻² | — |
| scaffold | **Q-PREP** | **0.1130 ± 0.0032** | **7.7×10⁻³ ± 7.0×10⁻⁴** | **7.72 ± 0.12** |

Paired tests (per-molecule MSE, Holm-corrected):

* vs **PCA**: **+56.3 %** improvement, 95 % CI [55.5, 57.0] (random) and **+58.4 %**,
  CI [57.7, 59.0] (scaffold), p ≈ 0.
* vs **Kernel PCA**: +82.5 % (random), +81.9 % (scaffold), p ≈ 0.
* vs **Vanilla AE**: **−1.0 %** (random, p = 1.1×10⁻⁸) and −4.0 % (scaffold,
  p = 4.0×10⁻¹⁰³). The physics term costs a small amount of pure reconstruction —
  reported, not hidden. What it buys is a **41 % lower gap violation** (random) with a
  10× tighter seed-to-seed spread.

### Ablation (λ = 0.1, test)

| Split | Variant | Test MSE | Gap violation (eV) | Entropy MAE |
|---|---|---|---|---|
| random | recon only | 0.1036 | 1.25×10⁻² | — |
| random | recon + gap | 0.1023 | 7.9×10⁻³ | — |
| random | recon + entropy | 0.1047 | 1.29×10⁻² | 31.0 |
| random | **all terms** | 0.1046 | **7.3×10⁻³** | **7.38** |

Each term does what it claims: the gap penalty halves the violation, the entropy head
cuts entropy error ~4×, and the combination gives the best of both.

### Downstream probes (Ridge on the 3D latent, random split)

| Target | Q-PREP R² | PCA R² |
|---|---|---|
| gap | 0.569 | 0.811 |
| u0 (thermodynamic stability proxy) | 0.450 | 0.476 |

PCA is (unsurprisingly) a stronger linear probe for a linear target — an honest
negative result, left in.

### Anomaly detection (Q-PREP, test)

| Split | Task | rule_gap | reconstruction SPE | latent Mahalanobis |
|---|---|---|---|---|
| random | A (magnitude) | 0.836 | **0.998** | 0.814 |
| random | B (identity) | 0.830 | **0.899** | 0.433 |
| scaffold | A (magnitude) | 0.822 | **0.998** | 0.832 |
| scaffold | B (identity) | 0.838 | **0.899** | 0.720 |

FPR@95 % TPR for SPE: 0.0065 (Task A) and 0.56 (Task B) on the random split. A
hand-written algebraic check needs the molecule's own gap and is blind to magnitude
corruption (FPR = 1.0); the autoencoder catches both families without being told the
rule.

---

## Repository layout

| Path | Purpose |
|---|---|
| `src/molcompress/` | `config.py` (features, units, constants), `data.py` (loading, splits, scaling), `models.py` (`QPrepAE`, baselines), `physics.py` (gap penalty, entropy), `metrics.py`, `baselines.py`, `probe.py`, `anomaly.py`, `pipeline.py` (orchestration), `quantum_demo.py` |
| `evaluate.py` | CLI study driver (`--quick`, `--resume`, split/seed selection) |
| `app.py` | Streamlit dashboard (viability screener + model comparison + anomaly curves) |
| `scripts/` | `fetch_data.py`, `build_dataset.py`, `export_results.py`, `export_anomaly_curves.py`, `run_study.ps1`, `summarize_revision.py`, `build_addendum.py` |
| `tests/test_physics.py` | identity, leakage and split-integrity assertions |
| `results_revised/` | **all reported results** (see below) |
| `results_revised/tables/` | feature table, dataset audit, model comparison, per-descriptor fidelity, ablation, λ sweep, statistical tests, downstream probe, uncharacterized-molecule list |
| `results_revised/figures/` | 300-DPI figures: comparison, per-descriptor R², ablation, λ sweep, ROC/PR curves, quantum feasibility |
| `results_revised/anomaly/` | `anomaly_metrics.csv`, validation thresholds, ROC/PR curve grids |
| `results_revised/splits/`, `scalers/` | reproducible split indices and train-only scaler statistics |
| `results_revised/SUMMARY.md` | generated human-readable summary of every table |
| `Q-PREP_revised_analysis.ipynb` | executed audit notebook (dataset, splits, sanity checks, final tables) |
| `Q-PREP_Reviewer_Report.pdf` / `Q-PREP_Fix_Plan.pdf` | the review that motivated v2 and the point-by-point fix plan |

`results_revised/checkpoints/` and `results_revised/embeddings/` are **not** committed
(they are regenerated by `evaluate.py`); everything needed to read, re-plot or audit the
reported numbers is committed.

---

## Reproducing

```powershell
python -m pip install -r requirements.txt

python scripts/fetch_data.py          # QM9 sdf + official uncharacterised list
python scripts/build_dataset.py       # data/qm9_with_smiles.csv

python evaluate.py                    # full study -> results_revised/
python evaluate.py --quick            # ~3-minute smoke test
python evaluate.py --resume           # continue an interrupted study

python -m pytest tests -q
streamlit run app.py                  # dashboard on results_revised/
```

Data: `data/qm9_with_smiles.csv` is built from the public QM9 release
(`gdb9.sdf` + `gdb9.sdf.csv`); it is excluded from the repository because
`gdb9.sdf` alone is 224 MB.

---

## Method details

1. **Dataset.** 133,885 QM9 rows → remove the 3,054 canonical uncharacterised
   molecules and 1,819 rows without parsable SMILES (96 overlap) → **129,012 modelled
   molecules**. All exclusions are logged (`tables/dataset_audit.json`,
   `tables/uncharacterized_molecules.csv`).
2. **Identity noise floor** in the raw data: |gap − (lumo − homo)| = 6.9×10⁻⁴ eV mean,
   2.7×10⁻³ eV max — the measurement resolution every method is judged against.
3. **Splits.** Random 70/15/15 and Bemis–Murcko scaffold 70/15/15; scaffold groups never
   cross partitions (asserted in code and tests).
4. **Scaling.** `StandardScaler` and A/B/C percentile clip bounds fitted on train only,
   persisted in `scalers/`.
5. **Architectures.** One documented `QPrepAE`: `11 → 64 → 32 → 3 → 32 → 64 → 11`,
   SiLU, linear output. Baselines: PCA, Kernel PCA (RBF, γ tuned on validation,
   8,000-row Nyström-style fit), Linear AE, Vanilla AE (λ = 0).
6. **Metrics.** Reconstruction MSE in standardized units (primary, scale-independent);
   fidelity per descriptor in native units (R², MAE, RMSE, MAPE/sMAPE); gap residual
   reported separately in eV. The legacy mixed-unit "physical MSE" is gone.
7. **Statistics.** Per-molecule paired Wilcoxon signed-rank vs each baseline; Holm
   correction across comparisons; 2,000-sample bootstrap 95 % CI for relative
   improvement.
8. **Quantum (optional).** 3-qubit `AngleEmbedding` + `StronglyEntanglingLayers` on the
   latent rescaled to [−1, 1] and multiplied by π — a simulator feasibility check, not
   a claim of quantum advantage.

---

## Limitations (stated, not hidden)

* The QM9 gap identity is exact in the data, so **any affine model** (PCA, Linear AE)
  preserves it by construction. PCA's near-zero violation is not an achievement.
* The physics penalty trades a small amount of reconstruction accuracy for identity
  consistency; on reconstruction alone Q-PREP need not beat a Vanilla AE.
* Kernel PCA is fitted on an 8,000-molecule training subset (kernel memory), so it is a
  Nyström-style baseline, not the exact full-data solution.
* Synthetic corruptions are diagnostic probes, not a substitute for an experimental OOD
  benchmark.
* The quantum section is a 3-qubit simulator check. It says nothing about quantum
  advantage.

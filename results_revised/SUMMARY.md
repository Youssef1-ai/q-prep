# Q-PREP revised results — generated summary

Dataset rows modelled: **129,012** (removed 3,054 uncharacterised QM9 molecules).

## Headline model comparison
| Split | Model | Test MSE (std) | Test RMSE | Gap violation (eV) | Entropy MAE (J/mol/K) |
|---|---|---|---|---|---|
| random | PCA (3 components) | 0.2393 ± 0.0000 | 0.4892 | 8.166e-06 | — |
| random | Kernel PCA (RBF, 3 components) | 0.5990 ± 0.0000 | 0.7739 | 4.129e-05 | — |
| random | Linear AE (3D) | 0.2392 ± 0.0000 | 0.4891 | 1.775e-03 | — |
| random | Vanilla AE (lambda=0) | 0.1036 ± 0.0018 | 0.3219 | 1.253e-02 | — |
| random | Q-PREP (Physics-Regularized AE) | 0.1046 ± 0.0014 | 0.3235 | 7.311e-03 | 7.38 |
| scaffold | PCA (3 components) | 0.2713 ± 0.0000 | 0.5208 | 8.424e-06 | — |
| scaffold | Kernel PCA (RBF, 3 components) | 0.6243 ± 0.0000 | 0.7901 | 3.766e-05 | — |
| scaffold | Linear AE (3D) | 0.2698 ± 0.0024 | 0.5194 | 1.154e-02 | — |
| scaffold | Vanilla AE (lambda=0) | 0.1086 ± 0.0023 | 0.3295 | 1.106e-02 | — |
| scaffold | Q-PREP (Physics-Regularized AE) | 0.1130 ± 0.0032 | 0.3361 | 7.656e-03 | 7.72 |

## Paired tests (Q-PREP vs baselines)
| Split | Comparison | Wilcoxon p | Holm p | Improvement | 95% bootstrap CI |
|---|---|---|---|---|---|
| random | Q-PREP vs PCA (3 components) | 0.000e+00 | 0.000e+00 | 56.27% | [55.54, 57.05]% |
| random | Q-PREP vs Kernel PCA (RBF, 3 components) | 0.000e+00 | 0.000e+00 | 82.53% | [82.05, 83.02]% |
| random | Q-PREP vs Vanilla AE (lambda=0) | 1.095e-08 | 1.095e-08 | -0.99% | [-1.62, -0.41]% |
| scaffold | Q-PREP vs PCA (3 components) | 0.000e+00 | 0.000e+00 | 58.35% | [57.71, 59.00]% |
| scaffold | Q-PREP vs Kernel PCA (RBF, 3 components) | 0.000e+00 | 0.000e+00 | 81.90% | [81.47, 82.34]% |
| scaffold | Q-PREP vs Vanilla AE (lambda=0) | 3.991e-103 | 3.991e-103 | -4.04% | [-4.56, -3.54]% |

## Ablation (mean ± s.d. over seeds)
| Split | Variant | Test MSE | Gap violation (eV) |
|---|---|---|---|
| random | recon_only | 0.1036 ± 0.0018 | 1.253e-02 ± 3.265e-03 |
| random | recon+gap | 0.1023 ± 0.0024 | 7.910e-03 ± 2.843e-03 |
| random | recon+thermo | 0.1047 ± 0.0013 | 1.290e-02 ± 3.340e-03 |
| random | all | 0.1046 ± 0.0014 | 7.311e-03 ± 3.366e-04 |
| scaffold | recon_only | 0.1086 ± 0.0023 | 1.106e-02 ± 3.047e-03 |
| scaffold | recon+gap | 0.1075 ± 0.0010 | 5.682e-03 ± 1.941e-03 |
| scaffold | recon+thermo | 0.1127 ± 0.0030 | 1.365e-02 ± 5.019e-03 |
| scaffold | all | 0.1130 ± 0.0032 | 7.656e-03 ± 7.027e-04 |

## Anomaly detection (Q-PREP, test)
| Split | Task | Detector | ROC-AUC | PR-AUC | FPR@95%TPR |
|---|---|---|---|---|---|
| random | A | rule_gap | 0.836 | 0.732 | 1.0000 |
| random | A | spe | 0.998 | 0.981 | 0.0065 |
| random | A | mahal | 0.814 | 0.487 | 0.7694 |
| random | A | gap_resid | 0.737 | 0.395 | 0.8623 |
| random | B | rule_gap | 0.830 | 0.712 | 1.0000 |
| random | B | spe | 0.899 | 0.737 | 0.5605 |
| random | B | mahal | 0.433 | 0.070 | 0.9976 |
| random | B | gap_resid | 0.491 | 0.083 | 0.9529 |
| random | all | rule_gap | 0.833 | 0.751 | 1.0000 |
| random | all | spe | 0.949 | 0.892 | 0.3802 |
| random | all | mahal | 0.624 | 0.365 | 0.9851 |
| random | all | gap_resid | 0.614 | 0.328 | 0.9353 |
| scaffold | A | rule_gap | 0.822 | 0.719 | 1.0000 |
| scaffold | A | spe | 0.998 | 0.975 | 0.0103 |
| scaffold | A | mahal | 0.832 | 0.548 | 0.8204 |
| scaffold | A | gap_resid | 0.778 | 0.501 | 0.8757 |
| scaffold | B | rule_gap | 0.838 | 0.713 | 1.0000 |
| scaffold | B | spe | 0.899 | 0.725 | 0.6092 |
| scaffold | B | mahal | 0.720 | 0.234 | 0.9260 |
| scaffold | B | gap_resid | 0.679 | 0.422 | 0.9096 |
| scaffold | all | rule_gap | 0.830 | 0.743 | 1.0000 |
| scaffold | all | spe | 0.948 | 0.885 | 0.4240 |
| scaffold | all | mahal | 0.776 | 0.522 | 0.8987 |
| scaffold | all | gap_resid | 0.729 | 0.535 | 0.8955 |

The legacy mixed-unit 'physical MSE' is not reported anywhere in this revision. Per-descriptor R²/MAE/MAPE tables are in `tables/per_descriptor_table.csv`.
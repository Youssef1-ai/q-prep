"""Command-line entry point for the revised Q-PREP study.

Examples
--------
Full run (5 seeds, both splits, Kernel PCA, quantum demo)::

    python evaluate.py

Fast smoke run::

    python evaluate.py --quick

The revision addresses the reviewer report: leakage-free 3-way splits, a
train-only scaler, a single documented architecture, dimensionally honest
metrics, paired tests with bootstrap CIs, validation-calibrated anomaly
detectors, and an optional 3-qubit PennyLane feasibility demo.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from molcompress.config import RESULTS_DIR, SEEDS  # noqa: E402
from molcompress.pipeline import run_study  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the revised Q-PREP pipeline.")
    p.add_argument("--data", default=None, help="path to data/qm9_with_smiles.csv")
    p.add_argument("--out", default=str(RESULTS_DIR), help="output directory")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--splits", nargs="+", default=["random", "scaffold"],
                   choices=["random", "scaffold"])
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--corruptions", type=int, default=1500,
                   help="corrupted molecules per task for the test set")
    p.add_argument("--kpca-max-train", type=int, default=8000)
    p.add_argument("--skip-kpca", action="store_true")
    p.add_argument("--skip-quantum", action="store_true")
    p.add_argument("--quick", action="store_true",
                   help="small subsample and short training for a smoke test")
    p.add_argument("--resume", action="store_true",
                   help="reuse checkpoints already present in --out instead of retraining")
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    kwargs = dict(
        data_path=a.data,
        out_dir=a.out,
        seeds=tuple(a.seeds),
        max_epochs=a.epochs,
        batch_size=a.batch_size,
        patience=a.patience,
        quick=a.quick,
        split_list=tuple(a.splits),
        max_rows=a.max_rows,
        n_boot=a.bootstrap,
        n_corrupt=a.corruptions,
        kpca_max_train=a.kpca_max_train,
        skip_kpca=a.skip_kpca,
        skip_quantum=a.skip_quantum or a.quick,
        resume=a.resume,
        verbose=not a.quiet,
    )
    if a.quick:
        kwargs.update(
            max_rows=a.max_rows or 6000,
            seeds=tuple(a.seeds[:2]),
            max_epochs=min(a.epochs, 8),
            patience=min(a.patience, 3),
            n_boot=min(a.bootstrap, 200),
            n_corrupt=min(a.corruptions, 200),
            kpca_max_train=min(a.kpca_max_train, 2000),
        )
    run_study(**kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

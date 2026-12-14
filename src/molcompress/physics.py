"""Non-definitional thermodynamic constraints (reviewer item P1-1).

Why this module exists
----------------------
The earlier manuscript wrote ``G = H - T*S`` and then *defined* ``S`` from that
same identity.  That is not a constraint: it is a tautology, and it cannot
penalise a physically inconsistent prediction.

The revised model uses a genuinely non-definitional target.  QM9 publishes
``h298`` and ``g298`` as independent electronic-structure outputs.  The entropy
used for training is derived from those columns:

    S = (H_298 - G_298) / T_REF,        T_REF = 298.15 K

``H_298`` and ``G_298`` are **not** among the 11 model inputs.  A small head
maps the 3D latent to ``S`` and is trained with an MSE term, so the network must
predict a thermodynamic quantity it never receives, rather than restating
``G = H - T*S``.

The optional consistency check below evaluates ``G`` reconstructed from an
independently predicted ``H`` and ``S``.  It is reported as a diagnostic, not
used as the training loss, precisely because the identity is definitional once
two of the three quantities are fixed.
"""
from __future__ import annotations

from typing import Union

import numpy as np

from .config import HARTREE_TO_EV, T_REF

ArrayLike = Union[float, np.ndarray]


def entropy_ha_per_k(h298_ha: ArrayLike, g298_ha: ArrayLike, temperature: float = T_REF) -> np.ndarray:
    """S = (H_298 - G_298)/T in Hartree/K (non-definitional target)."""
    return (np.asarray(h298_ha, dtype=float) - np.asarray(g298_ha, dtype=float)) / float(temperature)


def entropy_j_mol_k(h298_ha: ArrayLike, g298_ha: ArrayLike, temperature: float = T_REF) -> np.ndarray:
    """S in J mol^-1 K^-1.

    Hartree -> eV with 27.211386245988, then eV per K -> J/mol with the
    elementary charge times Avogadro's number (96,485.33212 C/mol).
    """
    return entropy_ha_per_k(h298_ha, g298_ha, temperature) * HARTREE_TO_EV * 96485.33212


def gibbs_from_enthalpy_entropy(h298_ha: ArrayLike, s_ha_per_k: ArrayLike, temperature: float = T_REF) -> np.ndarray:
    """Diagnostic only: G = H - T*S in Hartree."""
    return np.asarray(h298_ha, dtype=float) - float(temperature) * np.asarray(s_ha_per_k, dtype=float)


def gap_identity_residual_ev(gap_ev: ArrayLike, lumo_ev: ArrayLike, homo_ev: ArrayLike) -> np.ndarray:
    """Unsigned |gap - (LUMO - HOMO)| in eV.  Never returns a signed value."""
    return np.abs(
        np.asarray(gap_ev, dtype=float)
        - (np.asarray(lumo_ev, dtype=float) - np.asarray(homo_ev, dtype=float))
    )


def describe() -> str:
    """One-paragraph statement used by the report and dashboard."""
    return (
        "Non-definitional constraint (P1-1): S is computed from independent QM9 "
        "columns as S=(H298-G298)/298.15 K and is not one of the 11 model inputs. "
        "A latent->S head is trained with MSE, so the model predicts entropy "
        "rather than restating G=H-TS. The HOMO-LUMO identity is enforced "
        "separately in eV with an unsigned residual."
    )

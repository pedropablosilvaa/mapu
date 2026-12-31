"""Permutation matrices shared by the significance tests."""

from typing import Optional, Union

import numpy as np
import pandas as pd

# Tolerance vegan uses so that ties count as "at least as extreme".
EPS = np.sqrt(np.finfo(float).eps)

Rng = Union[np.random.Generator, int, None]
Permutations = Union[int, np.ndarray]


def permutation_matrix(
    permutations: Permutations,
    n: int,
    strata: Optional[np.ndarray] = None,
    rng: Rng = None,
) -> np.ndarray:
    """
    Orders of ``n`` observations, one permutation per row, counted from 0.

    ``permutations`` is their number, or a ready matrix that is only checked.
    With ``strata`` observations only move within their stratum.
    """
    if np.ndim(permutations) == 2:
        orders = np.asarray(permutations)
        if orders.shape[1] != n:
            raise ValueError(
                f"permutations have {orders.shape[1]} columns, expected {n}"
            )
        if np.any(np.sort(orders, axis=1) != np.arange(n)):
            raise ValueError(f"every permutation must have 0 to {n - 1} once")
        return orders.astype(np.intp)
    if np.ndim(permutations) or permutations != int(permutations) or permutations < 0:
        raise ValueError(
            f"permutations must be a number or a matrix, got {permutations!r}"
        )
    rng = np.random.default_rng(rng)
    orders = np.tile(np.arange(n), (int(permutations), 1))
    if strata is None:
        return rng.permuted(orders, axis=1)
    strata = np.asarray(strata)
    if strata.shape != (n,):
        raise ValueError(f"strata has shape {strata.shape}, expected ({n},)")
    if pd.isna(strata).any():
        raise ValueError("strata contains missing values")
    for level in pd.unique(strata):
        member = np.flatnonzero(strata == level)
        orders[:, member] = rng.permuted(orders[:, member], axis=1)
    return orders


def p_value(simulated: np.ndarray, observed) -> Union[float, np.ndarray]:
    """One-sided permutation p-value of each column of ``simulated``."""
    extreme = np.sum(np.asarray(simulated) >= np.asarray(observed) - EPS, axis=0)
    return (extreme + 1) / (len(simulated) + 1)

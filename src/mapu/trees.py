"""Diversity measured on dendrograms and taxonomic trees."""

from typing import Union

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, is_monotonic, linkage
from scipy.spatial.distance import squareform

from mapu.vegdist import _labelled

_Table = Union[np.ndarray, pd.DataFrame]


def taxa2dist(x: pd.DataFrame, varstep: bool = False, check: bool = True) -> _Table:
    """
    Taxonomic distances between species.

    Mimics `vegan::taxa2dist` (Clarke & Warwick 1998, 2001).

    Parameters
    ----------
    x : pd.DataFrame or array-like
        Classification (species x levels), such as genus, family and order.
    varstep : bool, default False
        Make the step between levels proportional to the loss of richness
        instead of constant.
    check : bool, default True
        Leave out levels that are constant or different for every species.

    Returns
    -------
    np.ndarray or pd.DataFrame
        Distances in the format of :func:`vegdist`, at most 100.
    """
    table = x if isinstance(x, pd.DataFrame) else pd.DataFrame(np.asarray(x))
    if table.isna().to_numpy().any():
        raise ValueError("the classification has missing values")
    codes = table.apply(lambda level: pd.factorize(level)[0]).to_numpy()
    n = len(codes)
    richness = np.array([len(np.unique(level)) for level in codes.T])
    if check:
        keep = (richness < n) & (richness > 1)
        codes, richness = codes[:, keep], richness[keep]
    # Finest level first; vegan reverses the increasing order, and so its ties
    order = np.argsort(richness, kind="stable")[::-1]
    codes, richness = codes[:, order], richness[order]
    if varstep:
        steps = -np.diff(np.r_[n, richness, 1]) / np.r_[n, richness]
        steps = steps / steps.sum() * 100
    else:
        count = len(richness) + check
        steps = np.full(count, 100 / count)
    if not check:
        steps = np.r_[0, steps]
    i, j = np.triu_indices(n, 1)
    different = codes[i] != codes[j]
    distances = steps[0] + different @ steps[1 : len(richness) + 1]
    return _labelled(distances, x)


def treeheight(tree: Union[np.ndarray, dict]) -> float:
    """
    Total length of the branches of a tree.

    Mimics `vegan::treeheight`.

    Parameters
    ----------
    tree : np.ndarray or dict
        Linkage matrix of `scipy.cluster.hierarchy.linkage`, or result of
        :func:`spantree`.

    Returns
    -------
    float
    """
    if isinstance(tree, dict):
        return float(np.sum(tree["dists"]))
    tree = np.asarray(tree, dtype=float)
    heights, n = tree[:, 2], len(tree) + 1
    if np.any(heights < 0):
        raise ValueError("negative heights: the tree cannot be measured")
    node = np.r_[np.zeros(n), heights]
    return float(np.sum(np.abs(heights[:, None] - node[tree[:, :2].astype(int)])))


def _cophenetic(tree: np.ndarray, method: str) -> np.ndarray:
    tree = np.asarray(tree, dtype=float)
    if tree.ndim != 2 or tree.shape[1] != 4:
        raise ValueError("tree must be a linkage matrix with 4 columns")
    if method not in ("average", "single", "complete"):
        raise ValueError(
            f"method must be 'average', 'single' or 'complete', got {method!r}"
        )
    if not is_monotonic(tree):
        raise ValueError("trees with reversals cannot be handled")
    return squareform(cophenet(tree))


def _subtree_height(distances: np.ndarray, present: np.ndarray, method: str) -> float:
    if present.sum() < 2:
        return 0.0
    part = distances[np.ix_(present, present)]
    return treeheight(linkage(squareform(part, checks=False), method))


def _species(x: _Table, distances: np.ndarray) -> np.ndarray:
    data = np.asarray(x, dtype=float)
    if data.ndim != 2 or data.shape[1] != len(distances):
        raise ValueError(
            f"x must have one column per leaf of the tree ({len(distances)}),"
            f" got shape {data.shape}"
        )
    return data > 0


def treedive(
    x: _Table, tree: np.ndarray, method: str = "average"
) -> Union[np.ndarray, pd.Series]:
    """
    Functional diversity: height of the tree of the species of each site.

    Mimics `vegan::treedive` (Petchey & Gaston 2006).

    Parameters
    ----------
    x : array-like
        Community data matrix, with species in the order of the leaves.
    tree : np.ndarray
        Linkage matrix of the species, from `scipy.cluster.hierarchy.linkage`.
    method : str, default "average"
        Method used to build ``tree``: "average", "single" or "complete".

    Returns
    -------
    np.ndarray or pd.Series
        Height for each site: 0 with one species, NaN with none.
    """
    distances = _cophenetic(tree, method)
    present = _species(x, distances)
    out = np.array(
        [
            _subtree_height(distances, site, method) if site.any() else np.nan
            for site in present
        ]
    )
    return pd.Series(out, index=x.index) if isinstance(x, pd.DataFrame) else out


def treedist(
    x: _Table, tree: np.ndarray, relative: bool = True, method: str = "average"
) -> _Table:
    """
    Functional dissimilarity of sites from a tree of species.

    Mimics `vegan::treedist`: how much the height of the tree grows when two
    sites are pooled.

    Parameters
    ----------
    x, tree, method
        See :func:`treedive`.
    relative : bool, default True
        Divide by the height of the tree of the pooled sites.

    Returns
    -------
    np.ndarray or pd.DataFrame
        Dissimilarities in the format of :func:`vegdist`.
    """
    distances = _cophenetic(tree, method)
    present = _species(x, distances)
    own = np.array([_subtree_height(distances, site, method) for site in present])
    i, j = np.triu_indices(len(present), 1)
    pooled = np.array(
        [
            _subtree_height(distances, present[a] | present[b], method)
            for a, b in zip(i, j)
        ]
    )
    out = 2 * pooled - own[i] - own[j]
    if relative:
        out = np.divide(out, pooled, out=np.zeros_like(out), where=pooled > 0)
    return _labelled(np.where(pooled > 0, out, 0), x)

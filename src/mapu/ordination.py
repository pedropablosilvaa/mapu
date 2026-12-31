from importlib import import_module
import numpy as np
import pandas as pd
from itertools import combinations
from typing import Optional, Tuple, Union
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from mapu._design import ModelTerms, model_terms
from mapu.vegdist import _shortest_paths
from mapu._result import Result


def cmdscale(
    D: Union[np.ndarray, pd.DataFrame], k: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Classical Multidimensional Scaling (PCoA / cmdscale).

    This function mimics `stats::cmdscale` often used in R for PCoA.

    Parameters
    ----------
    D : array-like
        Distance matrix (can be square 2D or condensed 1D).
    k : int, default 2
        Number of dimensions.

    Returns
    -------
    points : np.ndarray
        Coordinates of the points.
    eig : np.ndarray
        Eigenvalues.
    """
    D = np.asarray(D)

    # If D is a condensed distance matrix, make it square
    if D.ndim == 1:
        D = squareform(D)

    # Double centering
    n = D.shape[0]
    # D^2
    D2 = D**2
    # Centering matrix: H = I - 1/n * J
    H = np.eye(n) - np.ones((n, n)) / n
    # B = -1/2 * H * D^2 * H
    B = -0.5 * H.dot(D2).dot(H)

    # Eigen decomposition (using eigh for symmetric matrices)
    eigvals, eigvecs = np.linalg.eigh(B)

    # Sort eigenvalues and eigenvectors in descending order
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # Keep only top k positive eigenvalues
    w = np.where(eigvals > 0)[0]
    if len(w) < k:
        k = len(w)

    eigvals_k = eigvals[:k]
    eigvecs_k = eigvecs[:, :k]

    # Compute coordinates: vectors * sqrt(values)
    points = eigvecs_k * np.sqrt(eigvals_k)

    return points, eigvals


_Table = Union[np.ndarray, pd.DataFrame, pd.Series, ModelTerms]


def _terms(data: _Table, n: int, name: str) -> ModelTerms:
    """Explanatory variables of a model for ``n`` sites."""
    terms = model_terms(data, name=name)
    if len(terms) != n:
        raise ValueError(f"{name} has {len(terms)} rows, expected {n}")
    return terms


def _basis(x: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the columns of ``x``, dropping collinear ones."""
    norms = np.linalg.norm(x, axis=0)
    x = x[:, norms > 0] / norms[norms > 0]
    if x.shape[1] == 0:
        return x
    u, d, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, d > 1e-7 * d[0]]


def _axes(y: np.ndarray, total: float, row_w: np.ndarray, col_w: np.ndarray) -> dict:
    """Eigenvalues and orthonormal scores of ``y``."""
    u, d, vt = np.linalg.svd(y, full_matrices=False)
    keep = d**2 > max(total, np.finfo(float).tiny) * 1e-12
    with np.errstate(divide="ignore"):
        species = np.where(col_w > 0, 1 / np.sqrt(col_w), 0.0)
    return {
        "eigenvalues": d[keep] ** 2,
        "tot.chi": float(np.sum(d[keep] ** 2)),
        "rank": int(keep.sum()),
        "u": u[:, keep] / np.sqrt(row_w)[:, None],
        "v": vt[keep].T * species[:, None],
    }


def _ordinate(
    y: np.ndarray,
    constraints: Optional[_Table],
    conditions: Optional[_Table],
    method: str,
    row_w: np.ndarray,
    col_w: np.ndarray,
) -> dict:
    """
    Constrained and partial ordination of a centred, scaled matrix.

    ``y`` must already include the square roots of the weights. Predictors are
    centred by the row weights, so that they are orthogonal to the intercept.
    """
    n = len(y)
    root = np.sqrt(row_w)[:, None]

    def predictors(terms):
        centre = np.average(terms.values, axis=0, weights=row_w)
        return (terms.values - centre) * root

    if constraints is not None:
        constraints = _terms(constraints, n, "Y")
    if conditions is not None:
        conditions = _terms(conditions, n, "Z")
    fit = {
        "y": y,
        "constraints": constraints,
        "conditions": conditions,
        "row_w": row_w,
        "col_w": col_w,
    }
    total = float(np.sum(y**2))
    out = {"method": method, "tot.chi": total, "pCCA": None, "CCA": None}
    z = np.empty((n, 0))
    if conditions is not None:
        z = _basis(predictors(conditions))
        fitted = z @ (z.T @ y)
        y = y - fitted
        out["pCCA"] = {"tot.chi": float(np.sum(fitted**2)), "rank": z.shape[1]}
    if constraints is not None:
        x = predictors(constraints)
        size = np.linalg.norm(x, axis=0)
        x = x - z @ (z.T @ x)
        # What is left of a predictor explained by the conditions is noise
        x[:, np.linalg.norm(x, axis=0) <= 1e-7 * size] = 0
        q = _basis(x)
        fitted = q @ (q.T @ y)
        axes = _axes(fitted, total, row_w, col_w)
        axes["qrank"] = q.shape[1]
        axes["wa"] = (y @ (axes["v"] * np.sqrt(col_w)[:, None])) / np.sqrt(
            axes["eigenvalues"]
        )
        axes["wa"] = axes["wa"] / root
        norm = np.linalg.norm(x, axis=0)
        x = x / np.where(norm > 0, norm, 1)
        axes["biplot"] = pd.DataFrame(x.T @ (axes["u"] * root), index=constraints.names)
        out["CCA"] = axes
        y = y - fitted
    out["CA"] = _axes(y, total, row_w, col_w)
    out["_fit"] = fit
    return Result(out)


def rda(
    x: Union[np.ndarray, pd.DataFrame],
    Y: Optional[_Table] = None,
    Z: Optional[_Table] = None,
    scale: bool = False,
) -> dict:
    """
    Redundancy analysis, or principal components analysis without constraints.

    Mimics `vegan::rda`.

    Parameters
    ----------
    x : array-like
        Community data matrix (sites x species).
    Y : array-like, optional
        Constraints. Text and categorical columns are treated as factors.
    Z : array-like, optional
        Conditions, whose effect is removed before the analysis (partial RDA).
    scale : bool, default False
        Scale species to unit variance.

    Returns
    -------
    dict
        - "method": "rda"
        - "tot.chi": total variance, including that of the conditions
        - "pCCA": "tot.chi" and "rank" of the conditions, or None
        - "CCA": constrained component, or None
        - "CA": residual (unconstrained) component

        Components have "eigenvalues", "tot.chi", "rank", and orthonormal site
        ("u") and species ("v") scores. "CCA" also has "wa" (site scores from
        species), "biplot" (correlations of constraints with the axes) and
        "qrank" (degrees of freedom of the constraints). Use :func:`scores` for
        scores scaled for plotting. The sign of an axis is arbitrary.
    """
    x_arr = np.asarray(x, dtype=float)
    n, p = x_arr.shape
    if n <= 1:
        raise ValueError("Cannot perform RDA on less than 2 samples.")
    centred = x_arr - x_arr.mean(axis=0)
    if scale:
        sd = x_arr.std(axis=0, ddof=1)
        centred = np.divide(centred, sd, out=np.zeros_like(centred), where=sd > 0)
    return _ordinate(centred / np.sqrt(n - 1), Y, Z, "rda", np.ones(n), np.ones(p))


def cca(
    x: Union[np.ndarray, pd.DataFrame],
    Y: Optional[_Table] = None,
    Z: Optional[_Table] = None,
) -> dict:
    """
    Constrained correspondence analysis, or correspondence analysis.

    Mimics `vegan::cca`.

    Parameters
    ----------
    x : array-like
        Community data matrix; non-negative, without empty sites.
    Y : array-like, optional
        Constraints. Text and categorical columns are treated as factors.
    Z : array-like, optional
        Conditions, whose effect is removed before the analysis (partial CCA).

    Returns
    -------
    dict
        Same format as :func:`rda`, plus "rowsum" and "colsum" (proportions of
        the total used as weights). Without constraints or conditions there is
        also "eigenvalues", a shortcut to ``["CA"]["eigenvalues"]``. Species
        that never occur have zero scores.

    Raises
    ------
    ValueError
        If data have negative values or empty sites.
    """
    x_arr = np.asarray(x, dtype=float)
    if np.any(x_arr < 0):
        raise ValueError("Correspondence analysis requires non-negative data.")
    row = x_arr.sum(axis=1)
    if np.any(row == 0):
        raise ValueError(f"sites {np.flatnonzero(row == 0).tolist()} are empty")
    total = row.sum()
    row, col = row / total, x_arr.sum(axis=0) / total
    expected = np.outer(row, col)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(expected > 0, (x_arr / total - expected) / np.sqrt(expected), 0)

    out = _ordinate(y, Y, Z, "cca", row, col)
    out.update(rowsum=row, colsum=col)
    if Y is None and Z is None:
        out["eigenvalues"] = out["CA"]["eigenvalues"]
    return out


def scores(model: dict, choices: int = 2, scaling: Union[str, int] = "species") -> dict:
    """
    Scaled scores of an ordination, ready for plotting.

    Mimics `vegan::scores` for :func:`rda`, :func:`cca`, :func:`capscale` and
    :func:`dbrda`.

    Parameters
    ----------
    model : dict
        Result of one of those functions.
    choices : int, default 2
        Number of axes. Constrained axes come first.
    scaling : {"species", "sites", "symmetric", "none"} or int
        Scores that carry the eigenvalues; vegan's numbers 2, 1, 3 and 0 also
        work.

    Returns
    -------
    dict
        "sites" and "species", arrays with one column per axis; there are no
        species in :func:`capscale` and :func:`dbrda`. Constrained
        models add "constraints" (linear combinations of the constraints) and
        "biplot" (arrow heads).
    """
    number = {"none": 0, "sites": 1, "species": 2, "symmetric": 3}.get(scaling, scaling)
    if number not in (0, 1, 2, 3):
        raise ValueError(f"unknown scaling {scaling!r}")
    constrained, residual = model["CCA"], model["CA"]
    parts = [part for part in (constrained, residual) if part]
    # Axes of negative eigenvalues, which come last, have no scores
    eig = [part["eigenvalues"][: part["u"].shape[1]] for part in parts]
    eig = np.concatenate(eig)[:choices]
    sites = np.hstack([part.get("wa", part["u"]) for part in parts])[:, :choices]
    species = np.hstack([part["v"] for part in parts])[:, :choices]

    linear = model["method"] != "cca"
    slope = np.sqrt(eig / model["tot.chi"]) if linear else np.sqrt(eig)
    constant = 1.0
    if linear and number != 0:
        constant = ((len(sites) - 1) * model["tot.chi"]) ** 0.25
    site_power, species_power = {0: (0, 0), 1: (1, 0), 2: (0, 1), 3: (0.5, 0.5)}[number]
    site_scale = constant * slope**site_power
    out = {
        "sites": sites * site_scale,
        "species": species * constant * slope**species_power,
    }
    if model["method"] in ("capscale", "dbrda"):
        del out["species"]  # their data are dissimilarities
    if constrained:
        k = min(choices, constrained["u"].shape[1])
        out["constraints"] = constrained["u"][:, :k] * site_scale[:k]
        out["biplot"] = constrained["biplot"].iloc[:, :k] * slope[:k] ** site_power
    return Result(out)


def wascores(
    x: Union[np.ndarray, pd.DataFrame],
    w: Union[np.ndarray, pd.DataFrame],
    expand: bool = False,
) -> pd.DataFrame:
    """
    Weighted Averages Scores for Species.

    Mimics `vegan::wascores`. Computes the weighted averages of site scores
    for species.

    Parameters
    ----------
    x : array-like
        Ordination site scores (n_sites, n_dimensions).
    w : array-like
        Community abundances matrix (n_sites, n_species).
    expand : bool
        If True, expand scores so that their weighted variance equals that of the
        site scores (equivalent to vegan's `expand=TRUE`).

    Returns
    -------
    pd.DataFrame
        Species scores (n_species, n_dimensions).
    """
    x_arr = np.asarray(x, dtype=float)
    w_arr = np.asarray(w, dtype=float)

    # Check dimensions
    if x_arr.shape[0] != w_arr.shape[0]:
        raise ValueError(
            "Number of rows in site scores must match number of rows in community abundances."
        )

    # w.T (species x sites) @ x (sites x dims) -> (species x dims)
    # divided by sum of abundances per species
    col_sums = np.sum(w_arr, axis=0)[:, np.newaxis]

    with np.errstate(divide="ignore", invalid="ignore"):
        wa = np.where(col_sums > 0, w_arr.T.dot(x_arr) / col_sums, 0)

    if expand:
        # Variances weighted by site and species totals, as in vegan
        site_w, species_w = w_arr.sum(axis=1), w_arr.sum(axis=0)
        site_centre = np.average(x_arr, axis=0, weights=site_w)
        centre = np.average(wa, axis=0, weights=species_w)
        var_sites = np.average((x_arr - site_centre) ** 2, axis=0, weights=site_w)
        var_wa = np.average((wa - centre) ** 2, axis=0, weights=species_w)

        # Scaling factor: sqrt(var_sites / var_wa)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(var_wa > 0, np.sqrt(var_sites / var_wa), 1.0)

        wa = (wa - centre) * scale + centre

    species_names = [f"Sp{i+1}" for i in range(w_arr.shape[1])]
    if isinstance(w, pd.DataFrame):
        species_names = w.columns

    dim_names = [f"Dim{i+1}" for i in range(x_arr.shape[1])]
    if isinstance(x, pd.DataFrame):
        dim_names = x.columns

    return pd.DataFrame(wa, index=species_names, columns=dim_names)


def isomap(dist: Union[np.ndarray, pd.DataFrame], k: int = 5, ndim: int = 2) -> dict:
    """
    Isometric feature mapping ordination.

    Mimics `vegan::isomap` with the ``k`` criterion: keeps the ``k`` shortest
    dissimilarities of each point (and any tied with the last one), rebuilds the
    rest as shortest paths, and applies metric scaling.

    Parameters
    ----------
    dist : array-like
        Dissimilarities, condensed or square.
    k : int, default 5
        Number of shortest dissimilarities kept for a point.
    ndim : int, default 2
        Number of dimensions.

    Returns
    -------
    dict
        "points": coordinates; "dist": square matrix of path lengths.

    Raises
    ------
    ValueError
        If the retained dissimilarities do not connect all points.
    """
    d = np.array(dist, dtype=float)
    if d.ndim == 1:
        d = squareform(d)
    n = len(d)
    if not 1 <= k < n:
        raise ValueError(f"k must be between 1 and {n - 1}, got {k}")

    np.fill_diagonal(d, np.inf)
    limit = np.sort(d, axis=1)[:, k - 1]
    keep = d <= limit[:, None] * (1 + 1e-12)
    keep |= keep.T
    if connected_components(keep, directed=False)[0] > 1:
        raise ValueError(f"data are fragmented with k={k}; use a larger k")
    paths = _shortest_paths(d, keep)

    points, _ = cmdscale(paths, k=ndim)
    return Result({"points": points, "dist": paths})


def _adjusted_dissimilarity(
    dist: Union[np.ndarray, pd.DataFrame], sqrt_dist: bool, add: Union[bool, str]
) -> np.ndarray:
    """Square dissimilarities, optionally made Euclidean."""
    d = np.array(dist, dtype=float)
    if d.ndim == 1:
        d = squareform(d)
    if d.ndim != 2 or d.shape[0] != d.shape[1] or not np.allclose(d, d.T):
        raise ValueError(f"dist must be condensed or symmetric, got shape {d.shape}")
    if np.isnan(d).any():
        raise ValueError("dist contains missing values")
    if sqrt_dist:
        d = np.sqrt(d)
    if add is True:
        add = "lingoes"
    if add not in (False, None, "lingoes", "cailliez"):
        raise ValueError(f"add must be 'lingoes', 'cailliez' or a bool, got {add!r}")
    if not add:
        return d
    if add == "lingoes":
        constant = max(-np.linalg.eigvalsh(_gower(d)).min(), 0.0)
        d = np.sqrt(d**2 + 2 * constant)
    else:
        n = len(d)
        zero, eye = np.zeros((n, n)), np.eye(n)
        # -d / 2 in place of -d**2 / 2: Cailliez (1983), as in stats::cmdscale
        linear = _gower(np.sqrt(d))
        block = np.block([[zero, 2 * _gower(d)], [-eye, -4 * linear]])
        d = d + max(np.linalg.eigvals(block).real.max(), 0.0)
    np.fill_diagonal(d, 0)
    return d


def _gower(d: np.ndarray) -> np.ndarray:
    """Double-centred matrix of -d**2 / 2."""
    g = -0.5 * d**2
    g = g - g.mean(axis=0)
    g = g - g.mean(axis=1, keepdims=True)
    return (g + g.T) / 2


def capscale(
    dist: Union[np.ndarray, pd.DataFrame],
    Y: Optional[_Table] = None,
    Z: Optional[_Table] = None,
    sqrt_dist: bool = False,
    add: Union[bool, str] = False,
) -> dict:
    """
    Constrained analysis of principal coordinates.

    Mimics `vegan::capscale`: a redundancy analysis of the principal
    coordinates with positive eigenvalues.

    Parameters
    ----------
    dist : array-like
        Dissimilarities, condensed or square.
    Y, Z : array-like, optional
        Constraints and conditions, see :func:`rda`.
    sqrt_dist : bool, default False
        Take square roots of the dissimilarities first.
    add : bool or {"lingoes", "cailliez"}, default False
        Add a constant that makes all eigenvalues non-negative; True means
        "lingoes".

    Returns
    -------
    dict
        Same format as :func:`rda`. Eigenvalues are sums of squares, or
        variances if some dissimilarity is 4 or more, as in vegan. "tot.chi"
        discounts negative eigenvalues, so the components can add up to more.
    """
    d = _adjusted_dissimilarity(dist, sqrt_dist, add)
    n = len(d)
    points, _ = cmdscale(d, k=n - 1)
    total = np.sum(d**2) / (2 * n)  # includes negative eigenvalues
    averaged = d.max() >= 4 + np.sqrt(np.finfo(float).eps)
    if averaged:
        points = points / np.sqrt(n - 1)
        total /= n - 1
    weights = np.ones(n), np.ones(points.shape[1])
    out = _ordinate(points, Y, Z, "capscale", *weights)
    out["tot.chi"] = float(total)
    out["averaged"] = bool(averaged)
    return out


def _signed_axes(g: np.ndarray) -> dict:
    """Eigenvalues of a symmetric matrix, with scores of both signs apart."""
    eig, u = np.linalg.eigh(g)
    eig, u = eig[::-1], u[:, ::-1]
    keep = np.abs(eig) > np.sqrt(np.finfo(float).eps) * np.abs(eig).max(initial=0)
    eig, u = eig[keep], u[:, keep]
    return {
        "eigenvalues": eig,
        "tot.chi": float(eig.sum()),
        "rank": len(eig),
        "u": u[:, eig > 0],
        "v": np.empty((0, int(np.sum(eig > 0)))),
        "imaginary.u": u[:, eig < 0],
    }


def dbrda(
    dist: Union[np.ndarray, pd.DataFrame],
    Y: Optional[_Table] = None,
    Z: Optional[_Table] = None,
    sqrt_dist: bool = False,
    add: Union[bool, str] = False,
) -> dict:
    """
    Distance-based redundancy analysis.

    Mimics `vegan::dbrda`. Dissimilarities are decomposed directly, so that,
    unlike in :func:`capscale`, components include negative eigenvalues and add
    up to the total.

    Parameters
    ----------
    dist : array-like
        Dissimilarities, condensed or square.
    Y, Z : array-like, optional
        Constraints and conditions, see :func:`rda`.
    sqrt_dist : bool, default False
        Take square roots of the dissimilarities first.
    add : bool or {"lingoes", "cailliez"}, default False
        Add a constant that makes all eigenvalues non-negative; True means
        "lingoes".

    Returns
    -------
    dict
        Same format as :func:`rda`, without species scores. Eigenvalues are
        sums of squares, or variances if some dissimilarity is 4 or more.
        Negative ones come last; their axes are in "imaginary.u".

    References
    ----------
    McArdle, B.H. & Anderson, M.J. (2001) Ecology 82, 290-297.
    """
    d = _adjusted_dissimilarity(dist, sqrt_dist, add)
    n = len(d)
    averaged = d.max() >= 4 + np.finfo(float).eps
    if averaged:
        d = d / np.sqrt(n - 1)
    g = _gower(d)
    constraints = None if Y is None else _terms(Y, n, "Y")
    conditions = None if Z is None else _terms(Z, n, "Z")
    out = {
        "method": "dbrda",
        "tot.chi": float(np.trace(g)),
        "pCCA": None,
        "CCA": None,
        "averaged": bool(averaged),
        "_fit": {
            "gower": g,
            "constraints": constraints,
            "conditions": conditions,
            "row_w": np.ones(n),
            "col_w": np.ones(n),
        },
    }

    def residual(g, q):
        g = g - q @ (q.T @ g)
        return g - (g @ q) @ q.T

    z = np.empty((n, 0))
    if conditions is not None:
        z = _basis(conditions.values - conditions.values.mean(axis=0))
        out["pCCA"] = {"tot.chi": float(np.sum(z * (g @ z))), "rank": z.shape[1]}
        g = residual(g, z)
    if constraints is not None:
        x = constraints.values - constraints.values.mean(axis=0)
        size = np.linalg.norm(x, axis=0)
        x = x - z @ (z.T @ x)
        x[:, np.linalg.norm(x, axis=0) <= 1e-7 * size] = 0
        q = _basis(x)
        axes = _signed_axes(q @ (q.T @ g @ q) @ q.T)
        axes["qrank"] = q.shape[1]
        positive = axes["eigenvalues"][: axes["u"].shape[1]]
        axes["wa"] = g @ axes["u"] / positive
        norm = np.linalg.norm(x, axis=0)
        x = x / np.where(norm > 0, norm, 1)
        axes["biplot"] = pd.DataFrame(x.T @ axes["u"], index=constraints.names)
        out["CCA"] = axes
        g = residual(g, q)
    out["CA"] = _signed_axes((g + g.T) / 2)
    return Result(out)


def pca(x: Union[np.ndarray, pd.DataFrame]) -> dict:
    """
    Principal component analysis: :func:`rda` without constraints.

    Parameters
    ----------
    x : array-like
        Data matrix (sites x variables). Variables are centred, not scaled.

    Returns
    -------
    dict
        Same as :func:`rda`.
    """
    return rda(x)


def tolerance(
    x: Union[np.ndarray, pd.DataFrame],
    site_scores: np.ndarray,
    species_scores: np.ndarray,
    useN2: bool = True,
) -> np.ndarray:
    """
    Species tolerances: spread of each species along ordination axes.

    Mimics `vegan::tolerance` for species. To reproduce it, use the
    "constraints" (or "sites", without constraints) and "species" that
    :func:`scores` gives for a :func:`cca`.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    site_scores : array-like
        Scores of sites (sites x axes).
    species_scores : array-like
        Scores of species (species x axes).
    useN2 : bool, default True
        Correct the bias of species with few occurrences, using Hill's
        effective number of occurrences N2.

    Returns
    -------
    np.ndarray
        Weighted root mean square deviations (species x axes); 0 for species
        that occur in one site or none.
    """
    x_arr = np.asarray(x, dtype=float)
    sites = np.asarray(site_scores, dtype=float)
    species = np.asarray(species_scores, dtype=float)
    expected = (x_arr.shape[0], x_arr.shape[1])
    if (len(sites), len(species)) != expected or sites.shape[1] != species.shape[1]:
        raise ValueError(
            f"scores of shape {sites.shape} and {species.shape} do not match x,"
            f" which has {expected[0]} sites and {expected[1]} species"
        )
    totals = x_arr.sum(axis=0)
    share = np.divide(x_arr, totals, out=np.zeros_like(x_arr), where=totals > 0)
    squared = (sites[:, None, :] - species[None, :, :]) ** 2
    variance = np.einsum("ij,ijk->jk", share, squared)
    if useN2:
        correction = 1 - np.sum(share**2, axis=0)  # 1 - 1 / N2
        correction[correction < 1e-8] = np.inf
        variance = variance / correction[:, None]
    return np.sqrt(variance)


def varpart(x: Union[np.ndarray, pd.DataFrame], *env_matrices: _Table) -> dict:
    """
    Partition of the variation of community data by sets of predictors.

    Mimics `vegan::varpart` for two to four sets, using adjusted R squared of
    redundancy analysis.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    *env_matrices : array-like
        Two to four sets of predictors. Text and categorical columns are
        treated as factors.

    Returns
    -------
    dict
        "fractions": DataFrame with column "R2.adj". It has the total of each
        combination of sets ("X1", "X1+X2"), then the parts that belong to one
        set only ("Unique_X1"), the parts shared by exactly the named sets
        ("Shared", or "Shared_X1&X2" with more than two sets) and
        "Unexplained". Shared parts can be negative.
    """
    k = len(env_matrices)
    if not 2 <= k <= 4:
        raise ValueError(f"varpart needs 2 to 4 sets of predictors, got {k}")
    x_arr = np.asarray(x, dtype=float)
    n = len(x_arr)
    y = x_arr - x_arr.mean(axis=0)
    total = np.sum(y**2)
    predictors = [_terms(e, n, f"X{i + 1}").values for i, e in enumerate(env_matrices)]
    sets = [s for size in range(1, k + 1) for s in combinations(range(k), size)]

    r2 = {(): 0.0}
    for members in sets:
        design = np.hstack([predictors[i] for i in members])
        q = _basis(design - design.mean(axis=0))
        residual_df = n - 1 - q.shape[1]
        if residual_df <= 0:
            raise ValueError("too many predictors for the number of sites")
        explained = np.sum((q.T @ y) ** 2) / total
        r2[members] = 1 - (1 - explained) * (n - 1) / residual_df

    def exclusive(members):
        """Variation shared by these sets and no other, by inclusion-exclusion."""
        others = tuple(i for i in range(k) if i not in members)
        value = -r2[others]
        for size in range(1, len(members) + 1):
            for part in combinations(members, size):
                value += (-1) ** (size + 1) * r2[tuple(sorted(others + part))]
        return value

    label = lambda members, sep: sep.join(f"X{i + 1}" for i in members)  # noqa: E731
    rows = {label(s, "+"): r2[s] for s in sets}
    for s in sets:
        if len(s) == 1:
            name = f"Unique_{label(s, '')}"
        else:
            name = "Shared" if k == 2 else f"Shared_{label(s, '&')}"
        rows[name] = exclusive(s)
    rows["Unexplained"] = 1 - r2[tuple(range(k))]
    return Result({"fractions": pd.Series(rows, name="R2.adj").to_frame()})


def prc(
    response: Union[np.ndarray, pd.DataFrame],
    treatment: Union[np.ndarray, list, pd.Series],
    time: Union[np.ndarray, list, pd.Series],
) -> dict:
    """
    Principal response curves.

    Mimics `vegan::prc`: a partial RDA of the treatment effect at each time,
    after removing the overall effect of time. The first treatment level is the
    control.

    Parameters
    ----------
    response : array-like
        Community data matrix.
    treatment : array-like
        Treatment of each site.
    time : array-like
        Sampling time of each site.

    Returns
    -------
    dict
        Same format as :func:`rda`, with time as the condition.
    """
    time = pd.Series(np.asarray(time)).astype(str)
    times = pd.get_dummies(time, dtype=float).to_numpy()
    treatments = pd.get_dummies(treatment, drop_first=True, dtype=float).to_numpy()
    if treatments.shape[1] == 0:
        raise ValueError("treatment must have at least 2 levels")
    effects = np.column_stack(
        [times[:, [t]] * treatments for t in range(times.shape[1])]
    )
    return rda(response, effects, time)


# Functions that used to be defined here
_MOVED = {
    "metaMDS": "mds",
    "envfit": "fitting",
    "procrustes": "fitting",
    "anova_rda": "constrained",
}


def __getattr__(name: str):
    if name in _MOVED:
        return getattr(import_module(f"mapu.{_MOVED[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

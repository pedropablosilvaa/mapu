import numpy as np
import pandas as pd
from itertools import combinations
from typing import Optional, Tuple, Union
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.isotonic import isotonic_regression
from mapu.transform import wisconsin
from mapu.vegdist import _shortest_paths, vegdist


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


def _mono_mds(
    diss: np.ndarray, start: np.ndarray, max_iter: int
) -> Tuple[np.ndarray, float]:
    """Minimise Kruskal's stress 1 with primary treatment of ties."""
    n, k = start.shape
    ii, jj = np.triu_indices(n, k=1)
    # Sort by dissimilarity once; only tied pairs are reordered later.
    order = np.argsort(diss, kind="stable")
    ii, jj, diss = ii[order], jj[order], diss[order]
    same = diss[1:] == diss[:-1]
    tied = np.flatnonzero(np.r_[False, same] | np.r_[same, False])

    def objective(flat):
        # One row per axis: whole rows are contiguous and faster to combine
        points = flat.reshape(n, k).T
        diff = points.take(ii, axis=1) - points.take(jj, axis=1)
        dist = np.sqrt(np.einsum("ij,ij->j", diff, diff))
        if len(tied):
            # Ordering ties by current distance leaves them unconstrained
            order = np.arange(len(dist))
            order[tied] = tied[np.lexsort((dist[tied], diss[tied]))]
            fitted = np.empty_like(dist)
            fitted[order] = isotonic_regression(dist[order])
        else:
            fitted = isotonic_regression(dist)

        residual = dist - fitted
        scale = dist @ dist
        stress = np.sqrt(residual @ residual / scale)
        if stress < 1e-10:
            return stress, np.zeros_like(flat)
        slope = (residual - stress**2 * dist) / (scale * stress)
        pull = diff * np.divide(slope, dist, out=np.zeros_like(dist), where=dist > 0)
        grad = [np.bincount(ii, p, n) - np.bincount(jj, p, n) for p in pull]
        return stress, np.column_stack(grad).ravel()

    # Stress ignores scale, so start from unit root mean square radius.
    start = start - start.mean(axis=0)
    start = start / np.sqrt(np.mean(np.sum(start**2, axis=1)))
    result = minimize(
        objective,
        start.ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-10, "gtol": 1e-7},
    )
    return result.x.reshape(n, k), float(result.fun)


def metaMDS(
    x: Union[np.ndarray, pd.DataFrame],
    distance: str = "bray",
    k: int = 2,
    n_init: int = 20,
    max_iter: int = 300,
    trymax: Optional[int] = None,
    autotransform: bool = True,
    rng: Union[np.random.Generator, int, None] = None,
) -> dict:
    """
    Non-metric multidimensional scaling (NMDS) with several starts.

    Mimics `vegan::metaMDS`: transforms the data if needed, minimises Kruskal's
    stress 1 from metric scaling and from random starts, and rotates the best
    solution to principal components.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    distance : str, default "bray"
        Dissimilarity index, see :func:`vegdist`.
    k : int, default 2
        Number of dimensions.
    n_init : int, default 20
        Number of random starts, in addition to the metric scaling start.
    max_iter : int, default 300
        Maximum number of iterations for each start.
    trymax : int, optional
        vegan's name for ``n_init``; takes precedence over it.
    autotransform : bool, default True
        Take square roots if the maximum of ``x`` is above 50, and apply
        :func:`wisconsin` if it is above 9. Ignored for data with negatives.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        "points": coordinates; "stress": Kruskal's stress 1; "distance": the
        index used; "k": number of dimensions.

    Notes
    -----
    Unlike vegan, points have unit root mean square radius instead of
    half-change scaling, and species scores are not returned; get them with
    :func:`wascores`.
    """
    if trymax is not None:
        n_init = trymax
    rng = np.random.default_rng(rng)

    data = np.asarray(x, dtype=float)
    if autotransform and data.min() >= 0:
        largest = data.max()
        if largest > 50:
            data = np.sqrt(data)
        if largest > 9:
            data = wisconsin(data)
    # Rounding makes equal dissimilarities exactly tied.
    diss = np.round(vegdist(data, method=distance), 12)
    n = len(data)

    metric, _ = cmdscale(diss, k=k)
    starts = [metric] if metric.shape[1] == k else []
    starts += [rng.uniform(-1, 1, size=(n, k)) for _ in range(max(n_init, 1))]
    points, stress = min(
        (_mono_mds(diss, start, max_iter) for start in starts), key=lambda s: s[1]
    )

    points = points - points.mean(axis=0)
    points = points @ np.linalg.svd(points, full_matrices=False)[2].T
    points = points / np.sqrt(np.mean(np.sum(points**2, axis=1)))
    return {"points": points, "stress": stress, "distance": distance, "k": k}


from scipy.spatial import procrustes as scipy_procrustes


def procrustes(X: np.ndarray, Y: np.ndarray) -> dict:
    """
    Procrustes Rotation.

    Mimics `vegan::procrustes(..., symmetric=TRUE)`.
    Rotates configuration Y to maximum similarity with X.

    Parameters
    ----------
    X : np.ndarray
        Target matrix.
    Y : np.ndarray
        Matrix to be rotated.

    Returns
    -------
    dict
        "m2": The symmetric Procrustes sum of squares.
        "X": Standarized target matrix.
        "Yrot": Rotated matrix Y.
    """
    X_std, Y_rot, disparity = scipy_procrustes(X, Y)
    return {"m2": disparity, "X": X_std, "Yrot": Y_rot}


_Table = Union[np.ndarray, pd.DataFrame, pd.Series]


def _model_matrix(terms: _Table, n: int, name: str) -> Tuple[np.ndarray, list]:
    """Numeric predictors; categorical columns become treatment contrasts."""
    if isinstance(terms, pd.Series):
        terms = terms.to_frame()
    if not isinstance(terms, pd.DataFrame):
        terms = np.asarray(terms)
        terms = pd.DataFrame(terms.reshape(-1, 1) if terms.ndim == 1 else terms)
        terms = terms.infer_objects()
        terms.columns = [f"{name}{i + 1}" for i in range(terms.shape[1])]
    if len(terms) != n:
        raise ValueError(f"{name} has {len(terms)} rows, expected {n}")
    coded = pd.get_dummies(terms, drop_first=True, dtype=float)
    values = coded.to_numpy(dtype=float)
    if np.isnan(values).any() or terms.isna().to_numpy().any():
        raise ValueError(f"{name} contains missing values")
    return values, [str(c) for c in coded.columns]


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

    def predictors(terms, name):
        values, names = _model_matrix(terms, n, name)
        centre = np.average(values, axis=0, weights=row_w)
        return (values - centre) * root, names

    total = float(np.sum(y**2))
    out = {"method": method, "tot.chi": total, "pCCA": None, "CCA": None}
    z = np.empty((n, 0))
    if conditions is not None:
        z = _basis(predictors(conditions, "Z")[0])
        fitted = z @ (z.T @ y)
        y = y - fitted
        out["pCCA"] = {"tot.chi": float(np.sum(fitted**2)), "rank": z.shape[1]}
    if constraints is not None:
        x, names = predictors(constraints, "Y")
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
        axes["biplot"] = pd.DataFrame(x.T @ (axes["u"] * root), index=names)
        out["CCA"] = axes
        y = y - fitted
    out["CA"] = _axes(y, total, row_w, col_w)
    return out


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


def envfit(
    X: np.ndarray,
    env: pd.DataFrame,
    permutations: int = 999,
    rng: Union[np.random.Generator, int, None] = None,
) -> dict:
    """
    Fit environmental vectors onto an ordination.

    Mimics `vegan::envfit` for numeric variables; factors are not supported.

    Parameters
    ----------
    X : array-like
        Ordination scores (sites x axes).
    env : array-like
        Numeric environmental variables (sites x variables).
    permutations : int, default 999
        Number of permutations.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        "vectors": unit vectors, one row per variable; "r2": squared
        correlations; "pvals": p-values. Constant variables have a zero vector,
        zero r2 and a NaN p-value.
    """
    points = np.asarray(X, dtype=float)
    try:
        variables = np.asarray(env, dtype=float)
    except ValueError:
        raise ValueError("envfit only supports numeric variables") from None
    points = points - points.mean(axis=0)
    variables = variables - variables.mean(axis=0)
    size = np.linalg.norm(variables, axis=0)
    unit = np.divide(variables, size, out=np.zeros_like(variables), where=size > 0)

    slopes = (np.linalg.pinv(points) @ unit).T
    length = np.linalg.norm(slopes, axis=1, keepdims=True)
    vectors = np.divide(slopes, length, out=np.zeros_like(slopes), where=length > 0)

    q = _basis(points)
    r2 = np.sum((q.T @ unit) ** 2, axis=0)
    rng = np.random.default_rng(rng)
    count = np.ones(len(r2))
    for _ in range(permutations):
        permuted = np.sum((q.T @ unit[rng.permutation(len(unit))]) ** 2, axis=0)
        count += permuted >= r2 - np.sqrt(np.finfo(float).eps)
    pvals = np.where(size > 0, count / (permutations + 1), np.nan)
    return {"vectors": vectors, "r2": r2, "pvals": pvals}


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

    Mimics `vegan::scores` for :func:`rda`, :func:`cca` and :func:`capscale`.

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
        species in :func:`capscale`. Constrained
        models add "constraints" (linear combinations of the constraints) and
        "biplot" (arrow heads).
    """
    number = {"none": 0, "sites": 1, "species": 2, "symmetric": 3}.get(scaling, scaling)
    if number not in (0, 1, 2, 3):
        raise ValueError(f"unknown scaling {scaling!r}")
    constrained, residual = model["CCA"], model["CA"]
    parts = [part for part in (constrained, residual) if part]
    eig = np.concatenate([part["eigenvalues"] for part in parts])[:choices]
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
    if model["method"] == "capscale":
        del out["species"]  # its axes are principal coordinates, not species
    if constrained:
        k = min(choices, constrained["rank"])
        out["constraints"] = constrained["u"][:, :k] * site_scale[:k]
        out["biplot"] = constrained["biplot"].iloc[:, :k] * slope[:k] ** site_power
    return out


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
    return {"points": points, "dist": paths}


def capscale(
    dist: Union[np.ndarray, pd.DataFrame],
    Y: Optional[_Table] = None,
    Z: Optional[_Table] = None,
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

    Returns
    -------
    dict
        Same format as :func:`rda`. Eigenvalues are sums of squares, or
        variances if some dissimilarity is 4 or more, as in vegan. "tot.chi"
        discounts negative eigenvalues, so the components can add up to more.
    """
    d = np.asarray(dist, dtype=float)
    if d.ndim == 1:
        d = squareform(d)
    n = len(d)
    points, _ = cmdscale(d, k=n - 1)
    total = np.sum(d**2) / (2 * n)  # includes negative eigenvalues
    if d.max() >= 4 + np.sqrt(np.finfo(float).eps):
        points = points / np.sqrt(n - 1)
        total /= n - 1
    weights = np.ones(n), np.ones(points.shape[1])
    out = _ordinate(points, Y, Z, "capscale", *weights)
    out["tot.chi"] = float(total)
    return out


def anova_rda(
    x: Union[np.ndarray, pd.DataFrame],
    Y: _Table,
    permutations: int = 999,
    Z: Optional[_Table] = None,
    rng: Union[np.random.Generator, int, None] = None,
) -> dict:
    """
    Permutation test for the constraints of a redundancy analysis.

    Mimics `vegan::anova.cca` for :func:`rda`, testing all constraints
    together.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    Y, Z : array-like
        Constraints and conditions, see :func:`rda`.
    permutations : int, default 999
        Number of permutations. With conditions, residuals are permuted.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        "F": pseudo-F; "p_value"; "df_model" and "df_res": degrees of freedom.
        F and the p-value are NaN if there are no degrees of freedom left.
    """
    x_arr = np.asarray(x, dtype=float)
    n = len(x_arr)
    y = x_arr - x_arr.mean(axis=0)
    z = np.empty((n, 0))
    if Z is not None:
        z = _model_matrix(Z, n, "Z")[0]
        z = _basis(z - z.mean(axis=0))
        y = y - z @ (z.T @ y)
    constraints = _model_matrix(Y, n, "Y")[0]
    constraints = constraints - constraints.mean(axis=0)
    size = np.linalg.norm(constraints, axis=0)
    constraints = constraints - z @ (z.T @ constraints)
    constraints[:, np.linalg.norm(constraints, axis=0) <= 1e-7 * size] = 0
    q = _basis(constraints)

    df_model, df_res = q.shape[1], n - 1 - q.shape[1] - z.shape[1]
    if df_model == 0 or df_res <= 0:
        return {"F": np.nan, "p_value": np.nan, "df_model": df_model, "df_res": df_res}
    total = np.sum(y**2)

    def pseudo_f(y):
        explained = np.sum((q.T @ y) ** 2)
        residual = total - np.sum((z.T @ y) ** 2) - explained
        return explained / df_model / (residual / df_res)

    rng = np.random.default_rng(rng)
    observed = pseudo_f(y)
    simulated = np.array([pseudo_f(y[rng.permutation(n)]) for _ in range(permutations)])
    eps = np.sqrt(np.finfo(float).eps)
    p_value = (np.sum(simulated >= observed - eps) + 1.0) / (permutations + 1.0)
    return {"F": observed, "p_value": p_value, "df_model": df_model, "df_res": df_res}


def pca(x: Union[np.ndarray, pd.DataFrame]) -> dict:
    """
    Principal Component Analysis wrapper.

    Syntactic wrapper identical structurally mapping boundaries resolving to
    `vegan::rda(x)` mathematically without hierarchical constraints.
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
    predictors = [
        _model_matrix(e, n, f"X{i + 1}")[0] for i, e in enumerate(env_matrices)
    ]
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
    return {"fractions": pd.Series(rows, name="R2.adj").to_frame()}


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

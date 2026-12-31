"""Fit external information and other configurations to an ordination."""

from typing import Optional, Union

import numpy as np
import pandas as pd
from matplotlib.path import Path
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from scipy.spatial import procrustes as scipy_procrustes

from mapu._permute import EPS, Permutations, Rng, p_value, permutation_matrix
from mapu._result import Result


def _weighted_centre(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return (x - np.average(x, axis=0, weights=weights)) * np.sqrt(weights)[:, None]


def _check_weights(weights, n: int) -> np.ndarray:
    if weights is None:
        return np.ones(n)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (n,) or not np.all(weights >= 0) or not weights.any():
        raise ValueError(f"weights must be {n} non-negative numbers")
    return weights


def _fit_vectors(points, variables, orders, weights) -> dict:
    x = _weighted_centre(points, weights)
    size = np.ptp(variables, axis=0)
    p = _weighted_centre(variables, weights)
    p[:, size == 0] = 0
    slopes = (np.linalg.pinv(x) @ p).T
    length = np.linalg.norm(slopes, axis=1, keepdims=True)
    vectors = np.divide(slopes, length, out=np.zeros_like(slopes), where=length > 0)

    u, d, _ = np.linalg.svd(x, full_matrices=False)
    q = u[:, d > 1e-7 * d[0]]

    def squared_correlation(p):
        # vegan centres again after weighting, which only matters with weights
        fitted = q @ (q.T @ p)
        fitted = fitted - fitted.mean(axis=0)
        p = p - p.mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.sum(fitted * p, axis=0) ** 2 / (
                np.sum(fitted**2, axis=0) * np.sum(p**2, axis=0)
            )
        return np.nan_to_num(r2)

    r2 = squared_correlation(p)
    simulated = np.empty((len(orders), len(r2)))
    for i, order in enumerate(orders):
        simulated[i] = squared_correlation(_weighted_centre(variables[order], weights))
    pvals = np.where(size > 0, p_value(simulated, r2), np.nan)
    return Result(vectors=vectors, r2=r2, p_value=pvals, pvals=pvals)


def _fit_factors(points, factors: pd.DataFrame, orders, weights) -> dict:
    centred = points - np.average(points, axis=0, weights=weights)
    total = np.sum(weights[:, None] * centred**2)
    centroids, names, r2, pvals = [], [], [], []
    for name, column in factors.items():
        levels = pd.Categorical(column).remove_unused_categories()
        member = np.asarray(levels.codes)[:, None] == np.arange(len(levels.categories))
        member = member.astype(float)

        def explained(member):
            """Between-group sum of squares, with one stack of groupings."""
            mass = np.einsum("...ij,i->...j", member, weights)
            sums = np.swapaxes(member, -1, -2) @ (weights[:, None] * centred)
            with np.errstate(divide="ignore", invalid="ignore"):
                part = np.where(mass > 0, np.sum(sums**2, axis=-1) / mass, 0)
            return part.sum(axis=-1) / total

        mass = member.T @ weights
        centroids.append(member.T @ (weights[:, None] * points) / mass[:, None])
        names += [f"{name}_{level}" for level in levels.categories]
        observed = explained(member)
        blocks = np.array_split(orders, 1 + orders.size * member.shape[1] // 10**7)
        simulated = np.concatenate([explained(member[block]) for block in blocks])
        r2.append(observed)
        pvals.append(p_value(simulated, observed))
    axes = [f"Dim{i + 1}" for i in range(points.shape[1])]
    return {
        "centroids": pd.DataFrame(np.vstack(centroids), index=names, columns=axes),
        "r2": pd.Series(r2, index=factors.columns, dtype=float),
        "pvals": pd.Series(pvals, index=factors.columns, dtype=float),
    }


def envfit(
    X: Union[np.ndarray, pd.DataFrame],
    env: Union[np.ndarray, pd.DataFrame, pd.Series],
    permutations: Permutations = 999,
    rng: Rng = None,
    strata: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
) -> dict:
    """
    Fit environmental vectors and factors onto an ordination.

    Mimics `vegan::envfit`.

    Parameters
    ----------
    X : array-like
        Ordination scores (sites x axes).
    env : array-like
        Environmental variables (sites x variables). Text and categorical
        columns of a DataFrame are factors.
    permutations : int or array-like, default 999
        Number of permutations, or a matrix with one permutation of the sites
        (counted from 0) per row.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.
    strata : array-like, optional
        Groups within which sites are permuted.
    weights : array-like, optional
        Weights of the sites: "rowsum" for the scores of a :func:`cca`.

    Returns
    -------
    dict
        For numeric variables, "vectors": unit vectors, one row per variable;
        "r2": squared correlations; "p_value", also as "pvals": p-values. Constant variables have
        a zero vector, zero r2 and a NaN p-value. "permutations": their number.
        "factors" is None without
        factors, or a dict with "centroids" (one row per level), "r2" and
        "pvals".
    """
    points = np.asarray(X, dtype=float)
    if isinstance(env, pd.Series):
        env = env.to_frame("X1" if env.name is None else env.name)
    if not isinstance(env, pd.DataFrame):
        env = np.asarray(env)
        env = pd.DataFrame(env.reshape(len(env), -1)).infer_objects()
    n = len(points)
    if len(env) != n:
        raise ValueError(f"env has {len(env)} rows, expected {n}")
    if np.isnan(points).any() or env.isna().to_numpy().any():
        raise ValueError("X or env contains missing values")
    weights = _check_weights(weights, n)
    orders = permutation_matrix(permutations, n, strata, rng)
    numeric = np.array([pd.api.types.is_numeric_dtype(t) for t in env.dtypes])
    out = _fit_vectors(
        points, env.loc[:, numeric].to_numpy(dtype=float), orders, weights
    )
    out["permutations"] = len(orders)
    out["factors"] = None
    if not numeric.all():
        out["factors"] = _fit_factors(points, env.loc[:, ~numeric], orders, weights)
    return out


def procrustes(X: np.ndarray, Y: np.ndarray) -> dict:
    """
    Procrustes rotation of one configuration to another.

    Mimics `vegan::procrustes(..., symmetric=TRUE)`. Use :func:`protest` to
    test its significance.

    Parameters
    ----------
    X : array-like
        Target configuration (sites x axes).
    Y : array-like
        Configuration that is rotated.

    Returns
    -------
    dict
        "m2": symmetric Procrustes sum of squares; "X": standardised target;
        "Yrot": rotated configuration.
    """
    X_std, Y_rot, disparity = scipy_procrustes(X, Y)
    return Result({"m2": disparity, "X": X_std, "Yrot": Y_rot})


def protest(
    X: Union[np.ndarray, pd.DataFrame],
    Y: Union[np.ndarray, pd.DataFrame],
    permutations: Permutations = 999,
    strata: Optional[np.ndarray] = None,
    rng: Rng = None,
) -> dict:
    """
    Permutation test of the agreement of two configurations.

    Mimics `vegan::protest`.

    Parameters
    ----------
    X, Y : array-like
        Configurations of the same sites. The numbers of axes can differ.
    permutations : int or array-like, default 999
        Number of permutations, or a matrix with one permutation of the sites
        (counted from 0) per row.
    strata : array-like, optional
        Groups within which sites are permuted.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        "statistic": correlation of the symmetric Procrustes rotation; "m2":
        its sum of squares, ``1 - statistic**2``; "p_value"; "permutations".

    References
    ----------
    Peres-Neto, P.R. & Jackson, D.A. (2001) Oecologia 129, 169-178.
    """

    def standardized(x, name):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or np.isnan(x).any():
            raise ValueError(f"{name} must be a matrix without missing values")
        x = x - x.mean(axis=0)
        size = np.linalg.norm(x)
        if size == 0:
            raise ValueError(f"all points of {name} are the same")
        return x / size

    x, y = standardized(X, "X"), standardized(Y, "Y")
    if len(x) != len(y):
        raise ValueError(f"X has {len(x)} sites, but Y has {len(y)}")
    orders = permutation_matrix(permutations, len(x), strata, rng)

    def correlation(y):
        return np.linalg.svd(x.T @ y, compute_uv=False).sum(axis=-1)

    observed = float(correlation(y))
    blocks = np.array_split(orders, 1 + orders.size * y.shape[1] // 10**7)
    simulated = np.concatenate([correlation(y[block]) for block in blocks])
    return Result(
        {
            "statistic": observed,
            "m2": 1 - observed**2,
            "p_value": float(p_value(simulated, observed)),
            "permutations": len(orders),
        }
    )


class _ThinPlate:
    """Truncated thin plate spline basis in two dimensions (Wood 2003)."""

    def __init__(self, points: np.ndarray, k: int):
        self.centre = points.mean(axis=0)
        x = points - self.centre
        self.knots = np.unique(x, axis=0)
        if len(self.knots) < k:
            raise ValueError(
                f"{len(self.knots)} different points are too few for {k} knots"
            )
        eig, u = np.linalg.eigh(self._radial(self.knots))
        largest = np.argsort(-np.abs(eig), kind="stable")[:k]
        eig, u = eig[largest], u[:, largest]
        # Wiggly functions cannot contain any plane
        planes = np.column_stack([np.ones(len(self.knots)), self.knots])
        q, _ = np.linalg.qr(u.T @ planes, mode="complete")
        free = q[:, 3:]
        self.weights = u @ free
        self.penalty = free.T * eig @ free
        self.scale = np.sqrt(np.mean(x**2, axis=0))

    def _radial(self, x: np.ndarray) -> np.ndarray:
        squared = np.sum((x[:, None, :] - self.knots[None]) ** 2, axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(squared > 0, squared * np.log(squared), 0) / (16 * np.pi)

    def __call__(self, points: np.ndarray) -> tuple:
        """Linear and wiggly functions at some points."""
        x = points - self.centre
        return x / self.scale, self._radial(x) @ self.weights


def _reml(y: np.ndarray, fixed: np.ndarray, blocks: list, weights: np.ndarray) -> tuple:
    """
    Fit a Gaussian model with one variance for each random block, by REML.

    Blocks must be scaled so that their coefficients have equal variances.
    Returns fixed and random coefficients, and the effective degrees of freedom.
    """
    root = np.sqrt(weights)[:, None]
    fixed, y = fixed * root, y * root[:, 0]
    random = [block * root for block in blocks]
    n, m = fixed.shape
    # Rotating the sites changes nothing, and leaves zeros in all but a few rows
    rotated = np.linalg.qr(np.column_stack([fixed, y, *random]), mode="r")
    fixed, y, random = rotated[:, :m], rotated[:, m], rotated[:, m + 1 :]
    ends = np.cumsum([block.shape[1] for block in blocks])[:-1]
    random = np.split(random, ends, axis=1)
    products = np.array([block @ block.T for block in random])

    def solve(log_ratio):
        """Criterion, its gradient, and the inverse of the variance."""
        ratio = np.exp(log_ratio)
        v = np.eye(len(y)) + np.tensordot(ratio, products, 1)
        chol = np.linalg.inv(np.linalg.cholesky(v))
        inverse = chol.T @ chol
        inner = fixed.T @ inverse @ fixed
        projected = inverse - inverse @ fixed @ np.linalg.solve(
            inner, fixed.T @ inverse
        )
        pull = projected @ y
        error = y @ pull
        value = (n - m) * np.log(error) + np.linalg.slogdet(inner)[1]
        value -= 2 * np.sum(np.log(np.diag(chol)))
        traces = np.einsum("ij,kij->k", projected, products)
        gradient = ratio * (traces - (n - m) * (products @ pull @ pull) / error)
        return value, gradient, projected, inverse

    size = [n / np.trace(p) for p in products]
    best = None
    # The criterion can have several minima, also at zero or infinite variances
    for start in np.ndindex(*[3] * len(products)):
        start = np.log(size) + 6.0 * (np.array(start) - 1)
        bounds = [(s - 16, s + 16) for s in np.log(size)]
        fit = minimize(
            lambda r: solve(r)[:2],
            start,
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-13},
        )
        if best is None or fit.fun < best.fun - 1e-9:
            best = fit
    _, _, projected, inverse = solve(best.x)
    beta = np.linalg.solve(fixed.T @ inverse @ fixed, fixed.T @ inverse @ y)
    pull = inverse @ (y - fixed @ beta)
    coefs = [np.exp(r) * block.T @ pull for r, block in zip(best.x, random)]
    # The smoother matrix is I - projected, with the intercept left out
    return beta, coefs, float(len(y) - np.trace(projected) - 1)


def ordisurf(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    knots: int = 10,
    select: bool = True,
    npoints: int = 31,
    weights: Optional[np.ndarray] = None,
    ax=None,
    plot: bool = False,
) -> dict:
    """
    Smooth surface of a variable on an ordination.

    Mimics `vegan::ordisurf` for its default model: a Gaussian additive model
    with an isotropic thin plate spline, whose smoothness is chosen by REML.

    Parameters
    ----------
    X : array-like
        Scores of the sites on two axes.
    y : array-like
        Variable to fit, one value per site.
    knots : int, default 10
        Size of the spline basis. 0 or 1 fit a plane, and 2 a quadratic surface.
    select : bool, default True
        Also shrink the linear trend, so that a variable unrelated to the
        ordination gives a flat surface.
    npoints : int, default 31
        Number of rows and columns of the grid of predictions.
    weights : array-like, optional
        Weights of the sites: "rowsum" for the scores of a :func:`cca`.
    ax : matplotlib.axes.Axes, optional
        Draw points and contours there.
    plot : bool, default False
        Draw them on a new figure.

    Returns
    -------
    dict
        "x", "y": grid coordinates; "z": predictions (rows follow "x"), NaN
        outside the convex hull of the points; "fitted": values at the sites;
        "edf": effective degrees of freedom of the surface; "deviance_explained".

    References
    ----------
    Wood, S.N. (2003) Journal of the Royal Statistical Society B 65, 95-114.
    """
    points, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"X must have two columns, got shape {points.shape}")
    if y.shape != (len(points),):
        raise ValueError(f"y has shape {y.shape}, expected ({len(points)},)")
    if np.isnan(points).any() or np.isnan(y).any():
        raise ValueError("X or y contains missing values")
    if knots < 0 or 2 < knots < 4:
        raise ValueError("knots must be 0, 1, 2 or at least 4")
    weights = _check_weights(weights, len(y))
    weights = weights / weights.mean()

    if knots <= 2:
        centre, scale = points.mean(axis=0), points.std(axis=0)

        def design(p):
            a, b = ((p - centre) / scale).T
            columns = [np.ones(len(p)), a, b]
            return np.column_stack(columns + [a**2, b**2, a * b] * (knots == 2))

        root = np.sqrt(weights)
        beta = np.linalg.lstsq(design(points) * root[:, None], y * root, rcond=None)[0]
        edf = float(len(beta) - 1)

        def predict(p):
            return design(p) @ beta

    else:
        spline = _ThinPlate(points, knots)
        linear, wiggly = spline(points)
        # Coefficients of the wiggly part get the identity as penalty
        eig, u = np.linalg.eigh(spline.penalty)
        whiten = u / np.sqrt(eig)
        shift = np.average(wiggly @ whiten, axis=0)
        wiggly = wiggly @ whiten - shift
        ones = np.ones((len(y), 1))
        if select:
            fixed, random = ones, [wiggly, linear]
        else:
            fixed, random = np.hstack([ones, linear]), [wiggly]
        beta, coefs, edf = _reml(y, fixed, random, weights)
        slope = coefs[1] if select else beta[1:]

        def predict(p):
            linear, wiggly = spline(p)
            return beta[0] + linear @ slope + (wiggly @ whiten - shift) @ coefs[0]

    fitted = predict(points)
    low, high = points.min(axis=0), points.max(axis=0)
    gx, gy = (np.linspace(low[i], high[i], npoints) for i in range(2))
    grid = np.column_stack([np.repeat(gx, npoints), np.tile(gy, npoints)])
    z = predict(grid)
    hull = points[ConvexHull(points).vertices]
    # One more cell, so that contours reach all points
    hull = hull + np.sign(hull - hull.mean(axis=0)) * (high - low) / (npoints - 1)
    z[~Path(hull).contains_points(grid)] = np.nan
    z = z.reshape(npoints, npoints)

    centre = np.average(y, weights=weights)
    residual = np.sum(weights * (y - fitted) ** 2)
    out = {
        "x": gx,
        "y": gy,
        "z": z,
        "fitted": fitted,
        "edf": edf,
        "deviance_explained": float(1 - residual / np.sum(weights * (y - centre) ** 2)),
    }
    if plot or ax is not None:
        if ax is None:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots()
        ax.scatter(*points.T, s=12, facecolors="none", edgecolors="black")
        if np.ptp(z[np.isfinite(z)]) > EPS:
            lines = ax.contour(gx, gy, z.T, colors="tab:red", linewidths=1)
            ax.clabel(lines, fontsize=8)
    return Result(out)

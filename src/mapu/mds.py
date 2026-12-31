"""Non-metric multidimensional scaling and its diagnostics."""

from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.isotonic import isotonic_regression

from mapu import _compiled
from mapu._result import Result
from mapu.ordination import cmdscale, wascores
from mapu.transform import wisconsin
from mapu.vegdist import maximum_dissimilarity, vegdist

_Rng = Union[np.random.Generator, int, None]


class _Shepard:
    """Dissimilarities in increasing order, and how distances are fitted to them."""

    def __init__(self, diss: np.ndarray, form: int, weak: bool, linear: bool):
        n = int(round((1 + np.sqrt(1 + 8 * len(diss))) / 2))
        ii, jj = np.triu_indices(n, k=1)
        self.n, self.form, self.weak, self.linear = n, form, weak, linear
        # Sort by dissimilarity once; only tied pairs are reordered later.
        self.order = np.argsort(diss, kind="stable")
        self.ii, self.jj = ii[self.order], jj[self.order]
        self.diss = diss[self.order]
        same = self.diss[1:] == self.diss[:-1]
        self.tied = np.flatnonzero(np.r_[False, same] | np.r_[same, False])
        self.group = np.r_[0, np.cumsum(~same)]
        # Where each group of tied pairs starts, and the end
        self.starts = np.r_[0, np.flatnonzero(~same) + 1, len(diss)]

    def fit(self, dist: np.ndarray) -> np.ndarray:
        """Distances that follow the order of the dissimilarities."""
        if self.linear:
            centred = self.diss - self.diss.mean()
            slope = centred @ dist / (centred @ centred)
            return dist.mean() + slope * centred
        if not len(self.tied):
            return isotonic_regression(dist)
        if not self.weak:
            size = np.bincount(self.group)
            means = np.bincount(self.group, dist) / size
            return isotonic_regression(means, sample_weight=size)[self.group]
        # Ordering ties by current distance leaves them unconstrained
        order = np.arange(len(dist))
        order[self.tied] = self.tied[
            np.lexsort((dist[self.tied], self.diss[self.tied]))
        ]
        fitted = np.empty_like(dist)
        fitted[order] = isotonic_regression(dist[order])
        return fitted

    def scale(self, dist: np.ndarray) -> Tuple[np.ndarray, float]:
        """Distances as they enter the denominator of stress, and their sum."""
        reference = dist if self.form == 1 else dist - dist.mean()
        return reference, float(reference @ reference)

    def distances(self, points: np.ndarray) -> np.ndarray:
        diff = points[self.ii] - points[self.jj]
        return np.sqrt(np.einsum("ij,ij->i", diff, diff))

    def stress(self, points: np.ndarray) -> float:
        dist = self.distances(points)
        residual = dist - self.fit(dist)
        return float(np.sqrt(residual @ residual / self.scale(dist)[1]))


def _stress_arrays(flat: np.ndarray, k: int, shepard: _Shepard) -> tuple:
    """Same as `_compiled.stress_loops`, with array operations."""
    ii, jj, n = shepard.ii, shepard.jj, len(flat) // k
    # One row per axis: whole rows are contiguous and faster to combine
    points = flat.reshape(n, k).T
    diff = points.take(ii, axis=1) - points.take(jj, axis=1)
    dist = np.sqrt(np.einsum("ij,ij->j", diff, diff))
    residual = dist - shepard.fit(dist)
    reference, scale = shepard.scale(dist)
    stress = np.sqrt(residual @ residual / scale)
    if stress < 1e-10:
        return stress, np.zeros_like(flat)
    slope = (residual - stress**2 * reference) / (scale * stress)
    pull = diff * np.divide(slope, dist, out=np.zeros_like(dist), where=dist > 0)
    grad = [np.bincount(ii, p, n) - np.bincount(jj, p, n) for p in pull]
    return stress, np.column_stack(grad).ravel()


def _minimize_stress(
    shepard: _Shepard, start: np.ndarray, max_iter: int
) -> Tuple[np.ndarray, float]:
    """Best configuration that can be reached from ``start``, and its stress."""
    # Stress ignores scale, so start from unit root mean square radius.
    start = start - start.mean(axis=0)
    start = start / np.sqrt(np.mean(np.sum(start**2, axis=1)))
    k = start.shape[1]
    if _compiled.HAVE_NUMBA:
        objective, ties = None, (shepard.form, shepard.weak, shepard.linear)
        args = k, shepard.ii, shepard.jj, shepard.diss, shepard.starts, *ties
    else:
        objective, args = _stress_arrays, (k, shepard)
    flat, stress = _compiled.minimize_stress(
        start.ravel(), args, int(max_iter), 1e-10, 1e-7, objective
    )
    return flat.reshape(-1, k), float(stress)


def _principal_axes(points: np.ndarray) -> np.ndarray:
    points = points - points.mean(axis=0)
    return points @ np.linalg.svd(points, full_matrices=False)[2].T


def _condensed(dist: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
    dist = np.asarray(dist, dtype=float)
    if dist.ndim == 2:
        if dist.shape[0] != dist.shape[1] or not np.allclose(dist, dist.T):
            raise ValueError(f"dist must be symmetric, got shape {dist.shape}")
        dist = squareform(dist, checks=False)
    if np.isnan(dist).any():
        raise ValueError("dist contains missing values")
    if not np.any(dist > 0):
        raise ValueError("dist cannot be all zero: all points are identical")
    return dist


def _nmds_result(points, stress, shepard, **extra) -> dict:
    dist = shepard.distances(points)
    back = np.argsort(shepard.order)
    return Result(
        {
            "points": points,
            "stress": stress,
            "k": points.shape[1],
            **extra,
            "diss": shepard.diss[back],
            "dist": dist[back],
            "dhat": shepard.fit(dist)[back],
            "stress_type": shepard.form,
        }
    )


def monoMDS(
    dist: Union[np.ndarray, pd.DataFrame],
    y: Optional[np.ndarray] = None,
    k: int = 2,
    model: str = "global",
    max_iter: int = 500,
    weakties: bool = True,
    stress: int = 1,
    scaling: bool = True,
    pc: bool = True,
    rng: _Rng = None,
) -> dict:
    """
    Multidimensional scaling from one starting configuration.

    Mimics `vegan::monoMDS` for its models "global" and "linear". Use
    :func:`metaMDS` to try several starts.

    Parameters
    ----------
    dist : array-like
        Dissimilarities, condensed or square.
    y : array-like, optional
        Starting configuration (sites x k); random by default.
    k : int, default 2
        Number of dimensions, if ``y`` is not given.
    model : {"global", "linear"}
        Fit distances to dissimilarities by a monotone step function, or by a
        straight line (metric scaling).
    max_iter : int, default 500
        Maximum number of iterations.
    weakties : bool, default True
        Let equal dissimilarities have different fitted distances.
    stress : {1, 2}
        Kruskal's stress formula: relative to the sum of squared distances, or
        to their variation around the mean.
    scaling : bool, default True
        Scale points to unit root mean square radius.
    pc : bool, default True
        Rotate points to principal components.
    rng : numpy.random.Generator or int, optional
        Random generator or seed of the starting configuration.

    Returns
    -------
    dict
        "points": coordinates; "stress"; "k"; "model"; "diss", "dist" and
        "dhat": dissimilarities, distances and fitted distances, condensed.

    References
    ----------
    Kruskal, J.B. (1964) Psychometrika 29, 1-27 and 115-129.
    """
    if model not in ("global", "linear"):
        raise ValueError(f"model must be 'global' or 'linear', got {model!r}")
    if stress not in (1, 2):
        raise ValueError(f"stress must be 1 or 2, got {stress!r}")
    shepard = _Shepard(_condensed(dist), stress, weakties, model == "linear")
    if y is None:
        y = np.random.default_rng(rng).uniform(-1, 1, size=(shepard.n, k))
    y = np.asarray(y, dtype=float)
    if y.ndim != 2 or len(y) != shepard.n:
        raise ValueError(f"y has shape {y.shape}, expected {shepard.n} rows")
    points, value = _minimize_stress(shepard, y, max_iter)
    points = points - points.mean(axis=0)
    if pc:
        points = _principal_axes(points)
    if scaling:
        points = points / np.sqrt(np.mean(np.sum(points**2, axis=1)))
    return _nmds_result(points, value, shepard, model=model)


def _half_change(points: np.ndarray, diss: np.ndarray, ceiling: float) -> np.ndarray:
    """Scale so that similarity halves, on average, in one unit of distance."""
    dist = vegdist(points, "euclidean")
    near = diss < 0.8 * ceiling
    if np.isfinite(ceiling) and near.sum() >= 10:
        slope, intercept = np.polyfit(dist[near], diss[near], 1)
        if slope > 0 and ceiling > intercept:
            return points / ((ceiling - intercept) / 2 / slope)
    # Without a ceiling, give distances the range of the dissimilarities
    return points / (dist.max() / diss.max())


def metaMDS(
    x: Union[np.ndarray, pd.DataFrame],
    distance: Optional[str] = "bray",
    k: int = 2,
    n_init: int = 20,
    max_iter: int = 300,
    trymax: Optional[int] = None,
    autotransform: bool = True,
    rng: _Rng = None,
) -> dict:
    """
    Non-metric multidimensional scaling (NMDS) with several starts.

    Mimics `vegan::metaMDS`: transforms the data if needed, minimises Kruskal's
    stress 1 from metric scaling and from random starts, rotates the best
    solution to principal components, scales it to half-change units and adds
    species scores.

    Parameters
    ----------
    x : array-like
        Community data matrix, or dissimilarities if ``distance`` is None.
    distance : str or None, default "bray"
        Dissimilarity index, see :func:`vegdist`. None if ``x`` already has
        dissimilarities, condensed or square.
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
        "points": coordinates; "stress": Kruskal's stress 1; "species":
        expanded weighted averages of the points, or None for dissimilarities;
        "distance": the index used; "k": number of dimensions; "diss", "dist"
        and "dhat": dissimilarities, distances and fitted distances, condensed.

    Notes
    -----
    Half-change scaling needs an index with a known maximum. With others,
    distances get the range of the dissimilarities.
    """
    if trymax is not None:
        n_init = trymax
    rng = np.random.default_rng(rng)

    data, ceiling = None, np.nan
    if distance is None:
        diss = _condensed(x)
    else:
        data = np.asarray(x, dtype=float)
        if autotransform and data.min() >= 0:
            largest = data.max()
            if largest > 50:
                data = np.sqrt(data)
            if largest > 9:
                data = wisconsin(data)
        # Rounding makes equal dissimilarities exactly tied.
        diss = np.round(vegdist(data, method=distance), 12)
        ceiling = maximum_dissimilarity(distance)
    shepard = _Shepard(diss, form=1, weak=True, linear=False)

    metric, _ = cmdscale(diss, k=k)
    starts = [metric] if metric.shape[1] == k else []
    starts += [rng.uniform(-1, 1, size=(shepard.n, k)) for _ in range(max(n_init, 1))]
    points, stress = min(
        (_minimize_stress(shepard, start, max_iter) for start in starts),
        key=lambda s: s[1],
    )
    points = _half_change(_principal_axes(points), diss, ceiling)
    species = None
    if data is not None and data.min() >= 0:
        columns = x.columns if isinstance(x, pd.DataFrame) else None
        species = wascores(points, pd.DataFrame(data, columns=columns), expand=True)
        if columns is None:
            species.index = [f"Sp{i + 1}" for i in range(data.shape[1])]
    return _nmds_result(points, stress, shepard, species=species, distance=distance)


def stressplot(nmds: dict, ax=None, plot: bool = True) -> dict:
    """
    Shepard diagram: ordination distances against dissimilarities.

    Mimics `vegan::stressplot` for :func:`metaMDS` and :func:`monoMDS`.

    Parameters
    ----------
    nmds : dict
        Result of one of those functions.
    ax : matplotlib.axes.Axes, optional
        Where to plot; by default, a new figure.
    plot : bool, default True
        False only returns the numbers.

    Returns
    -------
    dict
        "x", "y" and "yf": dissimilarities, distances and fitted distances, by
        increasing dissimilarity; "nonmetric_r2": 1 - stress squared;
        "linear_r2": squared correlation of distances and fitted values; "ax":
        the axes, or None.
    """
    if "dhat" not in nmds:
        raise ValueError("stressplot needs the result of metaMDS or monoMDS")
    order = np.lexsort((nmds["dhat"], nmds["diss"]))
    x, y, fitted = (nmds[name][order] for name in ("diss", "dist", "dhat"))
    out = {
        "x": x,
        "y": y,
        "yf": fitted,
        "nonmetric_r2": 1 - nmds["stress"] ** 2,
        "linear_r2": float(np.corrcoef(y, fitted)[0, 1] ** 2),
        "ax": None,
    }
    if plot:
        if ax is None:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots()
        ax.scatter(x, y, s=12, facecolors="none", edgecolors="tab:blue")
        ax.step(x, fitted, where="post", color="tab:red")
        ax.set(xlabel="Observed dissimilarity", ylabel="Ordination distance")
        text = (
            f"Non-metric fit, $R^2$ = {out['nonmetric_r2']:.3f}\n"
            f"Linear fit, $R^2$ = {out['linear_r2']:.3f}"
        )
        ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top")
        out["ax"] = ax
    return Result(out)


def _point_stress(nmds: dict) -> np.ndarray:
    """Contribution of each point: their squares add up to squared stress."""
    dist = nmds["dist"]
    reference = dist if nmds["stress_type"] == 1 else dist - dist.mean()
    share = (dist - nmds["dhat"]) ** 2 / np.sum(reference**2)
    return np.sqrt(squareform(share).sum(axis=0) / 2)


def MDSrotate(nmds: dict, vec: Union[np.ndarray, pd.DataFrame, pd.Series]) -> dict:
    """
    Rotate an NMDS so that its first axis is parallel to a variable.

    Mimics `vegan::MDSrotate`. Distances among points do not change.

    Parameters
    ----------
    nmds : dict
        Result of :func:`metaMDS` or :func:`monoMDS`.
    vec : array-like
        One value per site, or up to ``k - 1`` columns of them for the first
        axes. A factor is replaced with its discriminant axes.

    Returns
    -------
    dict
        Copy of ``nmds`` with rotated "points" and "species".
    """
    points = np.array(nmds["points"], dtype=float)
    k = points.shape[1]
    if k < 2:
        raise ValueError("rotation needs at least two dimensions")
    vec = np.asarray(vec)
    if not np.issubdtype(vec.dtype, np.number):
        try:
            vec = vec.astype(float)
        except ValueError:
            if vec.ndim != 1:
                raise ValueError("only one factor can be used") from None
            vec = LinearDiscriminantAnalysis().fit_transform(points, vec)[:, : k - 1]
    vec = vec.astype(float).reshape(len(vec), -1)
    if len(vec) != len(points):
        raise ValueError(f"vec has {len(vec)} rows, expected {len(points)}")
    used = vec.shape[1]
    if used >= k:
        raise ValueError(f"vec can have at most {k - 1} columns, got {used}")

    rotation = np.eye(k)
    for v in range(used):
        for other in range(v + 1, k):
            current = points @ rotation
            current = current - current.mean(axis=0)
            slope = np.linalg.lstsq(current, vec[:, v] - vec[:, v].mean(), rcond=None)
            cosine, sine = slope[0][[v, other]] / np.hypot(*slope[0][[v, other]])
            turn = np.eye(k)
            turn[np.ix_([v, other], [v, other])] = [[cosine, -sine], [sine, cosine]]
            rotation = rotation @ turn
    if k - used > 1:
        # Axes that remain free go to their principal components
        free = (points @ rotation)[:, used:]
        turn = np.eye(k)
        turn[used:, used:] = np.linalg.svd(
            free - free.mean(axis=0), full_matrices=False
        )[2].T
        rotation = rotation @ turn
    out = {**nmds, "points": points @ rotation}
    if nmds.get("species") is not None:
        species = nmds["species"]
        out["species"] = pd.DataFrame(
            species.to_numpy() @ rotation, index=species.index, columns=species.columns
        )
    return Result(out)

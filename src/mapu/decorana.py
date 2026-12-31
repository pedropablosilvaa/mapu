"""
Detrended correspondence analysis.

Follows the FORTRAN program DECORANA (Hill & Gauch 1980) as modified by Oksanen
and Minchin (1997) for the R package vegan, including its constants, so that
results agree with it.
"""

import warnings
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
from mapu._result import Result

_N_AXES = 4
_ZERO = 1e-7
# The original constant is in single precision
_TOL = float(np.float32(0.000005))


def downweight(x: Union[np.ndarray, pd.DataFrame], fraction: float = 5):
    """
    Reduce the weight of rare species.

    Mimics `vegan::downweight`: abundances of species less frequent than the
    most frequent one divided by ``fraction`` are reduced in proportion to
    their frequency.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    fraction : float, default 5
        Threshold; 5 and 1/5 mean the same.

    Returns
    -------
    array-like
        Reduced data, of the same type as ``x``.
    """
    if fraction <= 0:
        raise ValueError(f"fraction must be positive, got {fraction}")
    if fraction < 1:
        fraction = 1 / fraction
    data = np.asarray(x, dtype=float)
    # Effective number of occurrences, Hill's N2
    frequency = data.sum(axis=0) ** 2 / (np.sum(data**2, axis=0) + 1e-10)
    out = data * np.minimum(frequency / (frequency.max() / fraction), 1)
    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    return out


def _segments(x: np.ndarray, mk: int) -> np.ndarray:
    """Segment of each site; two empty ones are left at both ends."""
    width = (x.max() - x.min()) / (mk - 4)
    if width == 0:
        return np.full(len(x), 2)
    return np.clip(((x - x.min()) / width).astype(int) + 2, 2, mk - 3)


def _detrend(x: np.ndarray, row: np.ndarray, segment: np.ndarray, mk: int):
    """Subtract a running mean along the segments of an earlier axis."""
    z = np.bincount(segment, x * row, minlength=mk)
    zn = np.bincount(segment, row, minlength=mk)
    mean = np.zeros(mk)
    mean[1:-1] = (z[:-2] + z[1:-1] + z[2:]) / (zn[:-2] + zn[1:-1] + zn[2:] + 1e-12)
    trend = np.zeros(mk)
    trend[2:-2] = (mean[1:-3] + mean[2:-2] + mean[3:-1]) / 3
    return x - trend[segment]


def _smooth(z: np.ndarray) -> np.ndarray:
    """Running means until all values have been positive for three rounds."""
    rounds = 1
    for _ in range(50):
        if z[1] == 0 or np.any(z[2:] <= 0):
            rounds = 0
        padded = np.r_[z[0], z, z[-1]]
        z = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
        rounds += 1
        if rounds == 4:
            break
    return z


class _Decorana:
    def __init__(self, data: np.ndarray, basic: bool, rescale: int, mk: int, short):
        self.data, self.basic, self.rescale = data, basic, rescale
        self.mk, self.short = mk + 4, short
        self.row, self.col = data.sum(axis=1), np.maximum(data.sum(axis=0), 1e-11)
        self.total = self.col.sum()
        # Sites with few species have a small variance of species scores
        self.spread = 1 - np.minimum(np.sum(data**2, axis=1) / self.row**2, 0.9999)
        self.axes, self.segments = [], []

    def _scatter(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Weighted squares of species scores around the score of each site."""
        return self.row * x**2 - 2 * x * (self.data @ y) + self.data @ y**2

    def average(self, y: np.ndarray) -> np.ndarray:
        """Site scores as weighted averages of species scores."""
        return self.data @ y / self.row

    def step(self, y: np.ndarray) -> np.ndarray:
        """One round of reciprocal averaging, away from earlier axes."""
        x = self.average(y)
        if self.basic:
            for axis in self.axes:
                x = x - np.sum(self.row * x * axis) * axis
        else:
            # Down to the first axis and back, because each step undoes others
            order = {0: [], 1: [0], 2: [0, 1, 0], 3: [0, 1, 2, 1, 0]}[len(self.axes)]
            for i in order:
                x = _detrend(x, self.row, self.segments[i], self.mk)
        return self.data.T @ x

    def next_axis(self) -> tuple:
        """Eigenvalue, site and species scores of the next axis."""
        n, col, total = len(self.col), self.col, self.total
        y = np.arange(1.0, n + 1)
        y[0] = float(np.float32(1.1))
        y = self.step(y)
        for iteration in range(1001):
            y = y - np.sum(y * col) / total
            y = y / np.sqrt(np.sum(y**2 * col))
            # Tridiagonal matrix of a few steps of the Lanczos method
            basis, tri = [y], np.zeros((_N_AXES, _N_AXES))
            for i in range(_N_AXES):
                product = self.step(basis[i])
                tri[i, i] = np.sum(product * basis[i])
                if i == _N_AXES - 1:
                    break
                rest = product / col - product.sum() / total
                for other in basis:
                    rest = rest - np.sum(product * other) * other
                size = np.sqrt(np.sum(rest**2 * col))
                if i == 0:
                    residual = size
                if size <= _TOL:
                    break
                tri[i, i + 1] = tri[i + 1, i] = size
                basis.append(rest / size)
            if residual < _TOL or iteration == 1000:
                break
            weights = self._leading(tri)
            y = sum(w * b for w, b in zip(weights, basis))
        if residual > _TOL:
            warnings.warn(
                f"axis {len(self.axes) + 1} did not converge: its residual is"
                f" {residual:.2g}",
                stacklevel=3,
            )
        eig = tri[0, 0]
        if -y.min() > y.max():
            y = -y
        x = self.average(y)
        if self.rescale and eig <= 0.999:
            for _ in range(self.rescale):
                x, y = self._stretch(x, y)
            return eig, x, y
        largest, smallest = y.max(), y.min()
        length = np.sqrt(np.sum(self.row * x**2))
        x, y = x / length, y / length
        if eig > 0.999:
            sd = max(largest, -smallest) / length
        else:
            sd = np.sqrt(self._scatter(x, y).sum() / total)
        return eig, x, y / sd

    @staticmethod
    def _leading(tri: np.ndarray) -> np.ndarray:
        """Leading eigenvector by the power method, as in the original."""
        vector = np.array([1.0, 0.1, 0.01, 0.001])
        for i in range(1, 101):
            once = tri @ vector
            vector = tri @ once
            size = np.sqrt(vector @ vector)
            vector = vector / size
            if i % 5 == 0:
                change = np.linalg.norm(vector - once / np.sqrt(size))
                if change < _TOL * 0.05:
                    break
        return vector

    def _dispersion(self, x: np.ndarray, y: np.ndarray, mk: int) -> tuple:
        """Within-site variance of species scores, by segments of the axis."""
        low = x.min()
        width = (x.max() - low) / mk
        x, y = x - low, y - low
        squares = self._scatter(x, y) / self.row
        segment = np.clip((x / width).astype(int), 0, mk - 1)
        variance = _smooth(np.bincount(segment, squares, minlength=mk) - 1e-20)
        number = _smooth(np.bincount(segment, self.spread, minlength=mk) - 1e-20)
        return x, y, variance / number

    def _stretch(self, x: np.ndarray, y: np.ndarray) -> tuple:
        """Rescale the axis so that species have the same width along it."""
        for final in (False, True):
            x, y, variance = self._dispersion(x, y, 20)
            sd = np.sqrt(variance.mean())
            x, y = x / sd, y / sd
            length = max(x.max(), 0)
            if length < self.short or final:
                break
            mk = int(np.clip(int(length * 5) + 1, 10, 45))
            x, y, variance = self._dispersion(x, y, mk)
            step = 1 / np.sqrt(0.2 / length + variance)
            step = step * length / step.sum()
            ends = np.r_[0, np.cumsum(step)]
            width = length / mk
            segment = np.clip((y / width).astype(int), 0, mk - 1)
            y = ends[segment] + step[segment] * (y / width - segment)
            x = self.average(y)
        return x, y

    def run(self) -> tuple:
        eigenvalues, species = [], []
        for _ in range(_N_AXES):
            eig, x, y = self.next_axis()
            if not eig >= _ZERO:
                eig, x, y = 0.0, np.zeros_like(x), np.zeros_like(y)
            eigenvalues.append(eig)
            species.append(y)
            self.axes.append(x)
            self.segments.append(_segments(x, self.mk))
        return np.array(eigenvalues), np.column_stack(species)


def decorana(
    veg: Union[np.ndarray, pd.DataFrame],
    iweigh: bool = False,
    iresc: int = 4,
    ira: bool = False,
    mk: int = 26,
    short: float = 0,
    before: Optional[Sequence[float]] = None,
    after: Optional[Sequence[float]] = None,
) -> dict:
    """
    Detrended correspondence analysis (DCA).

    Mimics `vegan::decorana`.

    Parameters
    ----------
    veg : array-like
        Community data matrix; non-negative, without empty sites.
    iweigh : bool, default False
        Reduce the weight of rare species, see :func:`downweight`.
    iresc : int, default 4
        Number of rescaling cycles; 0 for no rescaling.
    ira : bool, default False
        Basic reciprocal averaging (orthogonal correspondence analysis) instead
        of detrending.
    mk : int, default 26
        Number of segments for detrending, from 10 to 46.
    short : float, default 0
        Shortest gradient that is rescaled.
    before, after : sequence of float, optional
        Piecewise transformation: non-zero abundances are interpolated from the
        values ``before`` to those of ``after``.

    Returns
    -------
    dict
        "evals": eigenvalues of the axes on their own; "evals_ortho": additive
        eigenvalues, whose sum is part of "totchi"; "evals_decorana": values of
        the original program (the last two are None with ``ira``); "rproj" and
        "cproj": scores of sites and species, DataFrames with four axes;
        "origin": weighted averages of the site scores; "totchi": total inertia;
        "axis_lengths": ranges of the site scores. With rescaling, scores and
        lengths are in standard deviations of species turnover.

    References
    ----------
    Hill, M.O. & Gauch, H.G. (1980) Vegetatio 42, 47-58.
    Oksanen, J. & Minchin, P.R. (1997) Journal of Vegetation Science 8, 447-454.
    """
    data = np.array(veg, dtype=float)
    if data.ndim != 2 or not np.all(data >= 0):
        raise ValueError("veg must be a non-negative matrix without missing values")
    if (before is None) != (after is None):
        raise ValueError("before and after must be given together")
    if before is not None:
        if len(before) != len(after):
            raise ValueError("before and after must have the same length")
        if np.any(np.diff(before) < 0):
            raise ValueError("before must be sorted")
        present = data > 0
        data[present] = np.interp(data[present], before, after)
    if iweigh:
        data = downweight(data)
    empty = np.flatnonzero(data.sum(axis=1) <= 0)
    if len(empty):
        raise ValueError(f"sites {empty.tolist()} are empty")
    if iresc < 0:
        raise ValueError(f"iresc must not be negative, got {iresc}")

    engine = _Decorana(
        data, bool(ira), 0 if ira else int(iresc), int(np.clip(mk, 10, 46)), short
    )
    original, species = engine.run()
    sites = data @ species / engine.row[:, None]

    row, col = engine.row / engine.total, engine.col / engine.total
    origin = row @ sites
    expected = np.outer(row, col)
    chi = (data / data.sum() - expected) / np.sqrt(expected)
    totchi = float(np.sum(chi**2))
    if ira:
        evals, additive, original = original, None, None
    else:
        x = (sites - origin) * np.sqrt(row)[:, None]
        y = (species - origin) * np.sqrt(col)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            evals = np.sum(x**2, axis=0) / np.sum(y**2, axis=0)
        evals = np.where(np.isfinite(evals) & (evals >= _ZERO), evals, 0)
        q = np.linalg.qr(y)[0]
        additive = np.zeros(_N_AXES)
        additive[: q.shape[1]] = np.sum((chi @ q) ** 2, axis=0)
        additive[additive < _ZERO] = 0

    names = [f"{'RA' if ira else 'DCA'}{i + 1}" for i in range(_N_AXES)]
    labelled = isinstance(veg, pd.DataFrame)
    return Result(
        {
            "evals": evals,
            "evals_ortho": additive,
            "evals_decorana": original,
            "rproj": pd.DataFrame(
                sites, index=veg.index if labelled else None, columns=names
            ),
            "cproj": pd.DataFrame(
                species, index=veg.columns if labelled else None, columns=names
            ),
            "origin": origin,
            "totchi": totchi,
            "axis_lengths": np.ptp(sites, axis=0),
        }
    )

"""Nestedness of communities, and tests based on null models."""

from typing import Callable, Optional, Union

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import gammaln

from mapu import _nullmodels
from mapu._permute import Rng
from mapu.stats import oecosimu
from mapu.vegdist import _labelled, _shared_and_own
from mapu._result import Result

_Table = Union[np.ndarray, pd.DataFrame]


def _presence(x: _Table) -> np.ndarray:
    data = np.asarray(x, dtype=float)
    if data.ndim != 2 or np.isnan(data).any():
        raise ValueError("data must be a matrix without missing values")
    return (data > 0).astype(np.int64)


def nestedchecker(x: _Table) -> dict:
    """
    Number of checkerboard units (Stone & Roberts 1990).

    Mimics `vegan::nestedchecker`. A checkerboard is a pair of species and a
    pair of sites where each site has only one of the species.

    Parameters
    ----------
    x : array-like
        Community data matrix; only presence matters.

    Returns
    -------
    dict
        "checkerboards" and "C.score", their mean for a pair of species.
    """
    data = _presence(x)
    shared = data.T @ data
    own = np.diag(shared)
    units = (own[:, None] - shared) * (own - shared)
    total = int(np.triu(units, 1).sum())
    pairs = data.shape[1] * (data.shape[1] - 1) / 2
    return Result(
        {"checkerboards": total, "C.score": total / pairs if pairs else np.nan}
    )


def nestedn0(x: _Table) -> dict:
    """
    Nestedness measure N0 (Patterson & Atmar 1986).

    Mimics `vegan::nestedn0`: number of times that a species is missing from a
    site richer than the poorest site where it occurs.

    Parameters
    ----------
    x : array-like
        Community data matrix; only presence matters.

    Returns
    -------
    dict
        "N0": the statistic; "n0": its value for each species; "spmin": richness
        of the poorest site of each species.
    """
    data = _presence(x)
    richness = data.sum(axis=1)[:, None]
    # Species that never occur are missing from nowhere
    smallest = np.where(data > 0, richness, np.iinfo(np.int64).max).min(axis=0)
    absent = np.sum((data == 0) & (richness > smallest), axis=0)
    return Result({"N0": int(absent.sum()), "n0": absent, "spmin": smallest})


def nesteddisc(x: _Table, niter: int = 200, rng: Rng = None) -> dict:
    """
    Discrepancy of a community from perfect nestedness (Brualdi & Sanderson 1999).

    Mimics `vegan::nesteddisc`.

    Parameters
    ----------
    x : array-like
        Community data matrix; only presence matters.
    niter : int, default 200
        Orders tried for each set of equally frequent species, since the
        statistic depends on it.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        "discrepancy": number of absences that a perfectly nested matrix with
        the same sites would not have; "order": order of the species.
    """
    data = _presence(x)
    rng = np.random.default_rng(rng)
    frequency = data.sum(axis=0)
    richness = data.sum(axis=1)[:, None]
    order = np.argsort(-frequency, kind="stable")
    data = data[:, order]
    expected = np.arange(data.shape[1]) < richness

    def discrepancy(columns, where):
        """Absences where presence is expected, for each order of a few columns."""
        return np.sum(expected[:, None, where] & (data[:, columns] == 0), axis=(0, -1))

    best = np.arange(data.shape[1])
    for value in np.unique(frequency):
        where = np.flatnonzero(frequency[order] == value)
        if len(where) < 2:
            continue
        tries = np.vstack([where, rng.permuted(np.tile(where, (niter, 1)), axis=1)])
        values = discrepancy(tries, where)
        best[where] = tries[np.argmin(values)]
    total = int(np.sum(expected & (data[:, best] == 0)))
    return Result({"discrepancy": total, "order": order[best]})


def _fill_line(x: np.ndarray, p: float) -> np.ndarray:
    """Boundary of a perfectly nested matrix (Rodriguez-Girones & Santamaria)."""
    return 1 - (1 - (1 - x) ** p) ** (1 / p)


def nestedtemp(x: _Table, rng: Rng = None) -> dict:
    """
    Matrix temperature, a measure of nestedness.

    Mimics `vegan::nestedtemp` (Rodriguez-Girones & Santamaria 2006): 0 is a
    perfectly nested matrix, and 100 a random one.

    Parameters
    ----------
    x : array-like
        Community data matrix; only presence matters.
    rng : numpy.random.Generator or int, optional
        Random generator or seed. Rows and columns with equal ranks are ordered
        at random, so that results vary a little.

    Returns
    -------
    dict
        "temperature"; "fill": proportion of presences; "p": shape of the
        boundary; "comm": presences packed to the corner; "u": squared relative
        distance of each surprise to the boundary; "rows" and "columns": packed
        order; "smooth": x and y of the boundary.
    """
    comm = _presence(x)
    n, m = comm.shape
    if not 0 < comm.sum() < comm.size:
        raise ValueError("data must have both presences and absences")
    rng = np.random.default_rng(rng)

    def random_rank(values):
        rank = np.empty(len(values), dtype=float)
        # Rounding keeps ties that floating point sums could break
        order = np.lexsort((rng.random(len(values)), np.round(values, 9)))
        rank[order] = np.arange(1, len(values) + 1)
        return rank

    def pack(data, ranks):
        """Rank columns from the ranks of rows."""
        size = len(data)
        presence = np.sum((data * ranks[:, None]) ** 2, axis=0)
        absence = np.sum((size - (1 - data) * ranks[:, None] + 1) ** 2, axis=0)
        return random_rank(-(presence + absence))

    def mean_rank(values):
        return pd.Series(values).rank().to_numpy()

    if m >= n:
        i = mean_rank(-comm.sum(axis=1))
    else:
        i = pack(comm.T, mean_rank(-comm.sum(axis=0)))
    for _ in range(8):
        j = pack(comm, i)
        i = pack(comm.T, j)
    if m < n:
        j = pack(comm, i)
    rows, columns = np.argsort(i), np.argsort(j)
    comm = comm[np.ix_(rows, columns)]

    fill = comm.mean()

    def excess(log_p):
        # The integral of the boundary has a closed form with gamma functions
        p = np.exp(log_p)
        return 1 - np.exp(2 * gammaln(1 + 1 / p) - gammaln(1 + 2 / p)) - fill

    p = float(np.exp(brentq(excess, np.log(1e-3), np.log(1e6), xtol=1e-12)))
    r, c = (np.arange(1, n + 1) - 0.5) / n, (np.arange(1, m + 1) - 0.5) / m
    # Crossing of the boundary and the diagonal through each cell, by bisection
    offset = c - r[:, None]
    low, high = np.zeros((n, m)), np.ones((n, m))
    for _ in range(50):
        middle = (low + high) / 2
        above = _fill_line(middle, p) - offset - middle > 0
        low, high = np.where(above, middle, low), np.where(above, high, middle)
    u = (r[:, None] - (low + high) / 2) / (1 - np.abs(offset))
    u[((u < 0) & (comm == 1)) | ((u > 0) & (comm == 0))] = 0
    u = u**2
    grid = np.linspace(0, 1, 51)
    if isinstance(x, pd.DataFrame):
        labels = {"index": x.index[rows], "columns": x.columns[columns]}
        comm, u = pd.DataFrame(comm, **labels), pd.DataFrame(u, **labels)
    return Result(
        {
            "temperature": float(100 * np.sum(np.asarray(u)) / (n * m) / 0.04145),
            "fill": float(fill),
            "p": p,
            "comm": comm,
            "u": u,
            "rows": rows,
            "columns": columns,
            "smooth": {"x": grid, "y": _fill_line(grid, p)},
        }
    )


def _baselga(x: _Table) -> tuple:
    data = _presence(x)
    shared, own = _shared_and_own(data)
    i, j = np.triu_indices(len(data), 1)
    b, c = (own[i] - shared[i, j]), (own[j] - shared[i, j])
    a = data.sum() - np.sum(data.sum(axis=0) > 0)
    return a, np.sum(np.minimum(b, c)), np.sum(np.abs(b - c)), np.sum(b + c)


def nestedbetasor(x: _Table) -> dict:
    """
    Turnover and nestedness components of Sorensen beta diversity.

    Mimics `vegan::nestedbetasor` (Baselga 2010), for all sites together.

    Parameters
    ----------
    x : array-like
        Community data matrix; only presence matters.

    Returns
    -------
    dict
        "turnover", "nestedness" and their sum, "sorensen".
    """
    a, smallest, difference, total = _baselga(x)
    return Result(
        {
            "turnover": smallest / (smallest + a),
            "nestedness": a / (smallest + a) * difference / (2 * a + total),
            "sorensen": total / (2 * a + total),
        }
    )


def nestedbetajac(x: _Table) -> dict:
    """
    Turnover and nestedness components of Jaccard beta diversity.

    Mimics `vegan::nestedbetajac` (Baselga 2012), for all sites together.

    Parameters
    ----------
    x : array-like
        Community data matrix; only presence matters.

    Returns
    -------
    dict
        "turnover", "nestedness" and their sum, "jaccard".
    """
    a, smallest, difference, total = _baselga(x)
    return Result(
        {
            "turnover": 2 * smallest / (2 * smallest + a),
            "nestedness": a / (2 * smallest + a) * difference / (a + total),
            "jaccard": total / (a + total),
        }
    )


def raupcrick(
    x: _Table,
    null: str = "r1",
    nsimul: int = 999,
    chase: bool = False,
    rng: Rng = None,
) -> _Table:
    """
    Raup-Crick dissimilarity with a chosen null model.

    Mimics `vegan::raupcrick`: probability of sharing at least as many species
    as observed. ``vegdist(x, "raup")`` is the version with equally likely
    species, which needs no simulation.

    Parameters
    ----------
    x : array-like
        Community data matrix; only presence matters.
    null : str, default "r1"
        Binary null model, see :func:`oecosimu`. "r1" keeps the richness of
        sites and draws species in proportion to their frequency.
    nsimul : int, default 999
        Number of simulated matrices.
    chase : bool, default False
        Use the definition of Chase et al. (2011): one minus the probability of
        sharing at most as many species as observed.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    np.ndarray or pd.DataFrame
        Dissimilarities in the format of :func:`vegdist`.
    """
    if null not in _nullmodels.BINARY:
        raise ValueError(
            f"null must be one of {sorted(_nullmodels.BINARY)}, got {null!r}"
        )
    data = _nullmodels.prepare(np.asarray(x), null)
    rng = np.random.default_rng(rng)
    pairs = np.triu_indices(len(data), 1)
    observed = (data @ data.T)[pairs]
    count = np.ones(len(observed))
    for matrix in _nullmodels.simulate(data, null, nsimul, rng, thin=1):
        shared = (matrix @ matrix.T)[pairs]
        count += shared <= observed if chase else shared >= observed
    p = count / (nsimul + 1)
    return _labelled(1 - p if chase else p, x)


def hiersimu(
    y: _Table,
    x: Optional[_Table],
    statistic: Callable,
    location: str = "mean",
    relative: bool = False,
    drop_highest: bool = False,
    nsimul: int = 99,
    method: str = "r2dtable",
    burnin: int = 0,
    thin: int = 1,
    rng: Rng = None,
) -> dict:
    """
    Test a statistic at the levels of a nested sampling design.

    Mimics `vegan::hiersimu`: communities are added up within the units of each
    level, and the average of the statistic is compared with a null model.

    Parameters
    ----------
    y : array-like
        Community data matrix.
    x : array-like or None
        Levels of the design (sites x levels), from the finest to the coarsest.
        None compares sites with their total.
    statistic : callable
        Takes a community matrix and returns one value per row.
    location : {"mean", "median"}
        Average of the units of a level.
    relative : bool, default False
        Divide by the value of the highest level.
    drop_highest : bool, default False
        Leave out the highest level if it is a single unit.
    nsimul, method, burnin, thin
        See :func:`oecosimu`.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        Same as :func:`oecosimu`, with one value per level, and "levels", their
        names.
    """
    if location not in ("mean", "median"):
        raise ValueError(f"location must be 'mean' or 'median', got {location!r}")
    n = len(y)
    if x is None:
        x = pd.DataFrame({"level_1": np.arange(n), "level_2": 1})
    elif not isinstance(x, pd.DataFrame):
        x = pd.DataFrame(np.asarray(x))
        x.columns = [f"level_{i + 1}" for i in range(x.shape[1])]
    if len(x) != n:
        raise ValueError(f"x has {len(x)} rows, expected {n}")
    if x.isna().to_numpy().any():
        raise ValueError("x contains missing values")
    codes = [pd.factorize(column)[0] for _, column in x.items()]
    for fine, coarse in zip(codes, codes[1:]):
        if len(set(zip(fine, coarse))) != fine.max() + 1:
            raise ValueError("levels of x are not nested from finest to coarsest")
    names = [str(c) for c in x.columns]
    if drop_highest and codes[-1].max() == 0:
        codes, names = codes[:-1], names[:-1]
    if relative and len(codes) == 1:
        raise ValueError("relative=True needs more than one level")
    average = np.mean if location == "mean" else np.median

    def evaluate(matrix):
        matrix = np.asarray(matrix)
        out = []
        for code in codes:
            pooled = np.zeros((code.max() + 1, matrix.shape[1]), dtype=matrix.dtype)
            np.add.at(pooled, code, matrix)
            out.append(average(np.asarray(statistic(pooled), dtype=float)))
        out = np.array(out)
        return out / out[-1] if relative else out

    result = oecosimu(
        np.asarray(y), evaluate, method, nsimul, burnin=burnin, thin=thin, rng=rng
    )
    return Result({**result, "levels": names})

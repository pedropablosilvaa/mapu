"""Null models: random matrices that keep some properties of the data.

Models have the names of `vegan::make.commsim`. Binary models return 0/1
matrices; count models end in "_ind" (individuals are moved), "_samp" (cells
are moved) or "_both", or keep both margins.
"""

import numpy as np

from mapu import _compiled


def _r00(x, rng):
    return rng.permutation(x.ravel()).reshape(x.shape)


def _r0(x, rng):
    return rng.permuted(x, axis=1)


def _weighted_rows(x, weights, rng):
    """Keep row totals, drawing columns without replacement by their weights."""
    with np.errstate(divide="ignore"):
        # The largest of log weight plus Gumbel noise is such a draw
        keys = np.log(weights) + rng.gumbel(size=x.shape)
    rank = np.argsort(np.argsort(-keys, axis=1), axis=1)
    return (rank < x.sum(axis=1)[:, None]).astype(x.dtype)


def _r1(x, rng):
    return _weighted_rows(x, x.sum(axis=0), rng)


def _r2(x, rng):
    return _weighted_rows(x, x.sum(axis=0) ** 2, rng)


def _c0(x, rng):
    return rng.permuted(x, axis=0)


def _scatter(totals, size, rng):
    """Distribute each total at random among ``size`` cells, one row each."""
    return rng.multinomial(totals, np.full(size, 1 / size), size=len(totals))


def _r00_ind(x, rng):
    return _scatter([x.sum()], x.size, rng).reshape(x.shape)


def _r0_ind(x, rng):
    return _scatter(x.sum(axis=1), x.shape[1], rng)


def _c0_ind(x, rng):
    return _scatter(x.sum(axis=0), x.shape[0], rng).T


def _refill(values, rng):
    """Share a total among the non-zero cells, at least one in each."""
    out = np.zeros_like(values)
    used = values > 0
    k = used.sum()
    if k:
        out[used] = 1 + rng.multinomial(values.sum() - k, np.full(k, 1 / k))
    return out


def _r00_both(x, rng):
    return _r00(_refill(x.ravel(), rng).reshape(x.shape), rng)


def _r0_both(x, rng):
    return _r0(np.array([_refill(row, rng) for row in x]), rng)


def _c0_both(x, rng):
    return _r0_both(x.T, rng).T


def _r2dtable(x, rng):
    """Random counts with the row and column totals of ``x``."""
    n, p = x.shape
    rows = np.repeat(np.arange(n), x.sum(axis=1))
    cols = np.repeat(np.arange(p), x.sum(axis=0))
    return np.bincount(rows * p + rng.permutation(cols), minlength=n * p).reshape(n, p)


class _Swapper:
    """Applies the swaps of ``_compiled`` to random submatrices."""

    def __init__(self, shape, rng, block=4096):
        if min(shape) < 2:
            raise ValueError("swap methods need at least two rows and two columns")
        self.shape, self.rng, self.block = shape, rng, block
        self.at, self.submatrices = block, None

    def _draw(self):
        """Two different random rows and columns for each submatrix."""
        (n, p), rng, block = self.shape, self.rng, self.block
        i, k = rng.integers(n, size=block), rng.integers(p, size=block)
        j = (i + rng.integers(1, n, size=block)) % n
        m = (k + rng.integers(1, p, size=block)) % p
        self.at, self.submatrices = 0, tuple(self.native(v) for v in (i, j, k, m))

    @staticmethod
    def native(values):
        """Type that is fastest to index: lists, unless loops are compiled."""
        return values if _compiled.HAVE_NUMBA else values.tolist()

    def run(self, method, out, todo):
        """Repeat ``method`` on ``out``, in place, until nothing is left to do."""
        while todo:
            if self.at == self.block:
                self._draw()
            todo, self.at = method(out, *self.submatrices, self.at, todo)


def _curveball(rows, pairs, steps):
    """Strona et al. (2014): two sites trade species that only one of them has."""
    for _ in range(steps):
        i, j, rng = next(pairs)
        first, second = rows[i], rows[j]
        only_first = first & ~second
        only_second = second & ~first
        available = np.flatnonzero(only_first | only_second)
        take = rng.permutation(available)[: only_first.sum()]
        first[available], second[available] = False, True
        first[take], second[take] = True, False


def _quasiswap(x, rng):
    """Miklos & Podani (2004): make a random table binary by 2 x 2 swaps."""
    table = _r2dtable(x, rng)
    swapper = _Swapper(x.shape, rng)
    out = swapper.native(table)
    swapper.run(_compiled.quasiswap, out, int(np.sum(table[table > 1] - 1)))
    return np.asarray(out)


def _quasiswap_count(x, rng):
    """Random table with the margins of ``x``, swapped until it has its fill."""
    table = _r2dtable(x, rng)
    swapper = _Swapper(x.shape, rng)
    out = swapper.native(table)
    missing = int(np.count_nonzero(x)) - int(np.count_nonzero(table))
    swapper.run(_compiled.quasiswap_count, out, missing)
    return np.asarray(out)


_INDEPENDENT = {
    "r00": _r00,
    "r0": _r0,
    "r1": _r1,
    "r2": _r2,
    "c0": _c0,
    "quasiswap": _quasiswap,
    "r00_ind": _r00_ind,
    "r0_ind": _r0_ind,
    "c0_ind": _c0_ind,
    "r00_samp": _r00,
    "r0_samp": _r0,
    "c0_samp": _c0,
    "r00_both": _r00_both,
    "r0_both": _r0_both,
    "c0_both": _c0_both,
    "r2dtable": _r2dtable,
    "quasiswap_count": _quasiswap_count,
}
_SEQUENTIAL = {
    "swap": _compiled.swap,
    "tswap": _compiled.tswap,
    "swap_count": _compiled.swap_count,
}
BINARY = frozenset(
    {"r00", "r0", "r1", "r2", "c0", "quasiswap", "swap", "tswap", "curveball"}
)
METHODS = sorted([*_INDEPENDENT, *_SEQUENTIAL, "curveball"])


def prepare(x: np.ndarray, method: str) -> np.ndarray:
    """Validate data for a null model, and make them binary if it is."""
    if method not in METHODS:
        raise ValueError(f"unknown null model {method!r}; use one of {METHODS}")
    x = np.asarray(x, dtype=float)
    if not np.all(x >= 0):
        raise ValueError("null models need non-negative data without missing values")
    if method in BINARY:
        return (x > 0).astype(np.int64)
    if method.endswith("_samp"):
        return x
    if np.any(x != np.floor(x)):
        raise ValueError(f"null model {method!r} needs counts (integers)")
    return x.astype(np.int64)


def simulate(x, method, nsimul, rng, burnin=0, thin=1):
    """Yield ``nsimul`` matrices from ``x``, the result of :func:`prepare`."""
    if thin < 1 or burnin < 0:
        raise ValueError("thin must be at least 1 and burnin at least 0")
    if method in _INDEPENDENT:
        for _ in range(nsimul):
            yield _INDEPENDENT[method](x, rng)
        return
    if method == "curveball":
        yield from _simulate_curveball(x, nsimul, rng, burnin, thin)
        return
    # Without any possible swap the search would never end
    if method != "tswap" and not _can_swap(x, method):
        raise ValueError(f"no swap is possible in these data with {method!r}")
    step, swapper = _SEQUENTIAL[method], _Swapper(x.shape, rng)
    state = swapper.native(x.copy())
    swapper.run(step, state, int(burnin))
    for _ in range(nsimul):
        swapper.run(step, state, int(thin))
        yield np.array(state)


def _simulate_curveball(x, nsimul, rng, burnin, thin):
    if len(x) < 2:
        raise ValueError("curveball needs at least two rows")

    def pairs():
        while True:
            i = rng.integers(len(x))
            yield i, (i + rng.integers(1, len(x))) % len(x), rng

    state, stream = x > 0, pairs()
    _curveball(state, stream, burnin)
    for _ in range(nsimul):
        _curveball(state, stream, thin)
        yield state.astype(np.int64)


def _can_swap(x, method):
    for i in range(len(x) - 1):
        a, rest = x[i], x[i + 1 :]
        if method == "swap":
            only_a = ((a > 0) & (rest == 0)).any(axis=1)
            only_b = ((a == 0) & (rest > 0)).any(axis=1)
            if np.any(only_a & only_b):
                return True
            continue
        for b in rest:
            k, m = np.meshgrid(np.arange(len(a)), np.arange(len(a)), indexing="ij")
            move = np.minimum(a[k], b[m])
            gain = 1 * (a[m] == 0) + (b[k] == 0) - (a[k] == move) - (b[m] == move)
            if np.any((k != m) & (move > 0) & (gain == 0)):
                return True
    return False

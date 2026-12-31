"""Null models: random matrices that keep some properties of the data.

Models have the names of `vegan::make.commsim`. Binary models return 0/1
matrices; count models end in "_ind" (individuals are moved), "_samp" (cells
are moved) or "_both", or keep both margins.
"""

import numpy as np


def _r00(x, rng):
    return rng.permutation(x.ravel()).reshape(x.shape)


def _r0(x, rng):
    return rng.permuted(x, axis=1)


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


def _submatrices(shape, rng, block=4096):
    """Endless stream of two different random rows and columns."""
    n, p = shape
    if n < 2 or p < 2:
        raise ValueError("swap methods need at least two rows and two columns")
    while True:
        i, k = rng.integers(n, size=block), rng.integers(p, size=block)
        j = (i + rng.integers(1, n, size=block)) % n
        m = (k + rng.integers(1, p, size=block)) % p
        yield from zip(i.tolist(), j.tolist(), k.tolist(), m.tolist())


def _quasiswap(x, rng):
    """Miklos & Podani (2004): make a random table binary by 2 x 2 swaps."""
    out = _r2dtable(x, rng).tolist()
    excess = sum(v - 1 for row in out for v in row if v > 1)
    pairs = _submatrices(x.shape, rng)
    while excess:
        i, j, k, m = next(pairs)
        first, second = out[i], out[j]
        a, b, c, d = first[k], first[m], second[k], second[m]
        # Never increase the sum of squares, which is least for 0/1 data
        if a > 0 and d > 0 and a + d - b - c >= 2:
            first[k], first[m], second[k], second[m] = a - 1, b + 1, c + 1, d - 1
            excess += (b > 0) + (c > 0) - (a > 1) - (d > 1)
    return np.array(out)


def _quasiswap_count(x, rng):
    """Random table with the margins of ``x``, swapped until it has its fill."""
    target = int(np.count_nonzero(x))
    out = _r2dtable(x, rng)
    missing = target - int(np.count_nonzero(out))
    out = out.tolist()
    pairs = _submatrices(x.shape, rng)
    while missing:
        i, j, k, m = next(pairs)
        first, second = out[i], out[j]
        a, b, c, d = first[k], first[m], second[k], second[m]
        move = min(a, d)
        if not move:
            continue
        gain = (b == 0) + (c == 0) - (a == move) - (d == move)
        # Accept steps towards the target, and neutral ones to avoid dead ends
        if gain == 0 or (gain > 0) == (missing > 0) and abs(gain) <= abs(missing):
            first[k], first[m] = a - move, b + move
            second[k], second[m] = c + move, d - move
            missing -= gain
    return np.array(out)


def _swap(out, pairs, steps):
    """Make ``steps`` checkerboard swaps in a binary list matrix."""
    done = 0
    while done < steps:
        i, j, k, m = next(pairs)
        first, second = out[i], out[j]
        if first[k] and second[m] and not first[m] and not second[k]:
            first[k], first[m], second[k], second[m] = 0, 1, 1, 0
            done += 1


def _tswap(out, pairs, steps):
    """Try ``steps`` submatrices, swapping those that allow it."""
    for _ in range(steps):
        i, j, k, m = next(pairs)
        first, second = out[i], out[j]
        if first[k] != first[m] and first[k] == second[m] and first[m] == second[k]:
            first[k], first[m] = first[m], first[k]
            second[k], second[m] = second[m], second[k]


def _swap_count(out, pairs, steps):
    """Make ``steps`` swaps of counts that keep margins and fill."""
    done = 0
    while done < steps:
        i, j, k, m = next(pairs)
        first, second = out[i], out[j]
        a, b, c, d = first[k], first[m], second[k], second[m]
        move = min(a, d)
        if move and (b == 0) + (c == 0) == (a == move) + (d == move):
            first[k], first[m] = a - move, b + move
            second[k], second[m] = c + move, d - move
            done += 1


_INDEPENDENT = {
    "r00": _r00,
    "r0": _r0,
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
_SEQUENTIAL = {"swap": _swap, "tswap": _tswap, "swap_count": _swap_count}
BINARY = frozenset({"r00", "r0", "c0", "quasiswap", "swap", "tswap"})
METHODS = sorted([*_INDEPENDENT, *_SEQUENTIAL])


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
    # Without any possible swap the search would never end
    if method != "tswap" and not _can_swap(x, method):
        raise ValueError(f"no swap is possible in these data with {method!r}")
    step, pairs = _SEQUENTIAL[method], _submatrices(x.shape, rng)
    state = x.tolist()
    step(state, pairs, burnin)
    for _ in range(nsimul):
        step(state, pairs, thin)
        yield np.array(state)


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

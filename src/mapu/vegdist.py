"""Dissimilarity indices and functions that work on dissimilarities."""

import ast
from typing import Callable, Optional, Union

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import pdist, squareform
from scipy.stats import hypergeom

from mapu.transform import decostand
from mapu._result import Result


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide without warnings; 0 / 0 is NaN, as in vegan."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return numerator / denominator


def _upper(square: np.ndarray) -> np.ndarray:
    """Condensed form of a symmetric matrix, ignoring its diagonal."""
    return square[np.triu_indices(len(square), k=1)]


def _by_row(x: np.ndarray, index: Callable) -> np.ndarray:
    """Condensed result of ``index(site, later_sites)`` for every site.

    Working one site at a time keeps memory at sites x species.
    """
    parts = [index(x[i], x[i + 1 :]) for i in range(len(x) - 1)]
    return np.concatenate(parts) if parts else np.empty(0)


def _pair_sums(x: np.ndarray) -> tuple:
    """Totals of both sites and the shared minimum for every pair."""
    totals = x.sum(axis=1)
    ii, jj = np.triu_indices(len(x), k=1)
    a, b = totals[ii], totals[jj]
    return a, b, (a + b - pdist(x, "cityblock")) / 2


def _bray(x):
    a, b, shared = _pair_sums(x)
    return _ratio(a + b - 2 * shared, a + b)


def _kulczynski(x):
    a, b, shared = _pair_sums(x)
    return 1 - (_ratio(shared, a) + _ratio(shared, b)) / 2


def _canberra(x):
    def index(site, others):
        total = np.abs(site) + np.abs(others)
        used = total > 0
        terms = np.divide(
            np.abs(site - others), total, out=np.zeros_like(total), where=used
        )
        return _ratio(terms.sum(axis=1), used.sum(axis=1))

    return _by_row(x, index)


def _clark(x):
    def index(site, others):
        total = site + others
        used = (site != 0) | (others != 0)
        terms = np.divide(site - others, total, out=np.zeros_like(total), where=used)
        return np.sqrt(_ratio((terms**2).sum(axis=1), used.sum(axis=1)))

    return _by_row(x, index)


def _gower(x):
    span = np.ptp(x, axis=0)
    return pdist(x / np.where(span > 0, span, 1.0), "cityblock") / x.shape[1]


def _alt_gower(x):
    absent = (x == 0).astype(float)
    used = x.shape[1] - _upper(absent @ absent.T)
    return _ratio(pdist(x, "cityblock"), used)


def _morisita_family(x, dominance):
    totals = x.sum(axis=1)
    cross = 2 * (x @ x.T)
    scale = (dominance[:, None] + dominance) * np.outer(totals, totals)
    return 1 - _upper(_ratio(cross, scale))


def _morisita(x):
    totals = x.sum(axis=1)
    out = _morisita_family(x, _ratio((x * (x - 1)).sum(axis=1), totals * (totals - 1)))
    return np.maximum(out, 0)


def _horn(x):
    return _morisita_family(x, _ratio((x**2).sum(axis=1), x.sum(axis=1) ** 2))


def _binomial(x):
    def index(site, others):
        n = site + others
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = (
                np.where(site > 0, site * np.log(site / n), 0)
                + np.where(others > 0, others * np.log(others / n), 0)
            ) / n + np.log(2)
        return np.where(n > 0, terms, 0).sum(axis=1)

    return _by_row(x, index)


def _cao(x):
    def index(site, others):
        used = (site > 0) | (others > 0)
        # Cao et al. (1997) replace zeros by 0.1
        first = np.where(site > 0, site, 0.1)
        second = np.where(others > 0, others, 0.1)
        n = first + second
        terms = np.log(n / 2) - (first * np.log(second) + second * np.log(first)) / n
        return _ratio(np.where(used, terms, 0).sum(axis=1), used.sum(axis=1))

    return np.maximum(_by_row(x, index), 0)


def _chao(x):
    totals = x.sum(axis=1)
    present, once, twice = ((x > 0) * 1.0, (x == 1) * 1.0, (x == 2) * 1.0)
    # For site i (rows) in species of site j (columns): individuals of i in
    # shared species, and number of species seen once or twice in j
    shared = x @ present.T
    f1 = present @ once.T
    f2 = np.maximum(present @ twice.T, 1)
    factor = np.maximum(totals - 1, 0) / np.maximum(totals, 1)
    unseen = factor * f1 / (2 * f2) * (x @ once.T)
    # Estimated share of the individuals of i in species shared with j
    coverage = np.minimum(_ratio(shared + unseen, totals[:, None]), 1)
    u, v = _upper(coverage), _upper(coverage.T)
    none = ~((u > 0) & (v > 0))  # also true for empty sites
    return np.where(none, 1.0, 1 - _ratio(u * v, u + v - u * v))


def _species_counts(x):
    """Richness of both sites and number of shared species for every pair."""
    presence = (x > 0).astype(float)
    richness = presence.sum(axis=1)
    ii, jj = np.triu_indices(len(x), k=1)
    return richness[ii], richness[jj], _upper(presence @ presence.T)


def _mountford(x):
    a, b, shared = _species_counts(x)
    a, b = np.minimum(a, b), np.maximum(a, b)
    # Few combinations of counts are different: solve each one once
    base = x.shape[1] + 1
    keys, where = np.unique((a * base + b) * base + shared, return_inverse=True)
    shared = keys % base
    a, b = keys // base**2, keys // base % base

    # Bisection of exp(a m) + exp(b m) = 1 + exp((a + b - shared) m), divided
    # by its last term. The difference is positive between zero and the root.
    low, high = np.zeros(len(keys)), np.full(len(keys), np.log(2))
    for _ in range(52):
        middle = (low + high) / 2
        positive = (
            np.expm1((shared - b) * middle)
            + np.expm1((shared - a) * middle)
            - np.expm1((shared - a - b) * middle)
        ) > 0
        low = np.where(positive, middle, low)
        high = np.where(positive, high, middle)
    index = np.select(
        [a == 0, shared == 0, shared == a], [np.nan, 0.0, np.log(2)], (low + high) / 2
    )
    return np.log(2) - index[where]


def _raup(x):
    a, b, shared = _species_counts(x)
    return hypergeom.sf(shared - 1, x.shape[1], a, b)


def _mahalanobis(x):
    try:
        inverse = np.linalg.inv(np.atleast_2d(np.cov(x, rowvar=False)))
    except np.linalg.LinAlgError:
        raise ValueError(
            "Covariance matrix is singular, cannot compute Mahalanobis distance."
        ) from None
    return pdist(x, "mahalanobis", VI=inverse)


def _jaccard(x):
    bray = _bray(x)
    return 2 * bray / (1 + bray)


def _euclidean_of(method):
    return lambda x: pdist(decostand(x, method), "euclidean")


_INDICES = {
    "manhattan": lambda x: pdist(x, "cityblock"),
    "euclidean": lambda x: pdist(x, "euclidean"),
    "canberra": _canberra,
    "clark": _clark,
    "bray": _bray,
    "kulczynski": _kulczynski,
    "jaccard": _jaccard,
    "gower": _gower,
    "altGower": _alt_gower,
    "morisita": _morisita,
    "horn": _horn,
    "mountford": _mountford,
    "raup": _raup,
    "binomial": _binomial,
    "chao": _chao,
    "cao": _cao,
    "mahalanobis": _mahalanobis,
    "chisq": _euclidean_of("chi.square"),
    "chord": _euclidean_of("normalize"),
    "hellinger": _euclidean_of("hellinger"),
    "aitchison": None,  # needs ``pseudocount``
    "robust.aitchison": _euclidean_of("rclr"),
    "cosine": lambda x: pdist(x, "cosine"),  # not in vegan
}


# Largest possible value of an index. Those left out have none.
_MAXIMUM = {
    **dict.fromkeys(
        (
            "canberra",
            "clark",
            "bray",
            "kulczynski",
            "jaccard",
            "morisita",
            "horn",
            "raup",
            "chao",
            "cosine",
        ),
        1.0,
    ),
    "mountford": np.log(2),
    "chord": np.sqrt(2),
    "hellinger": np.sqrt(2),
}


def maximum_dissimilarity(method: str) -> float:
    """Dissimilarity of sites without shared species, or NaN if it varies."""
    return _MAXIMUM.get(method, np.nan)


def vegdist(
    x: Union[np.ndarray, pd.DataFrame],
    method: str = "bray",
    binary: bool = False,
    diag: bool = False,
    upper: bool = False,
    pseudocount: float = 0.0,
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Dissimilarity indices for community data.

    Mimics `vegan::vegdist` and has all of its indices.

    Parameters
    ----------
    x : array-like
        Community data matrix (sites x species), without missing values.
    method : str, default "bray"
        "manhattan", "euclidean", "canberra", "clark", "bray", "kulczynski",
        "jaccard", "gower", "altGower", "morisita", "horn", "mountford",
        "raup", "binomial", "chao", "cao", "mahalanobis", "chisq", "chord",
        "hellinger", "aitchison" or "robust.aitchison". "cosine" is also
        available, although vegan does not have it.
    binary : bool, default False
        Convert data to presence/absence first.
    diag : bool, default False
        Kept for compatibility with R; it has no effect.
    upper : bool, default False
        Return a square matrix for array input.
    pseudocount : float, default 0
        Added to the data by "aitchison", which needs positive values.

    Returns
    -------
    np.ndarray or pd.DataFrame
        A labelled square DataFrame for DataFrame input. For array input, a
        condensed vector like SciPy's ``pdist``, or a square array if
        ``upper`` is True.

    Raises
    ------
    ValueError
        If ``method`` is unknown, data are missing, or "morisita" is used with
        data that are not counts.
    """
    if method not in _INDICES:
        raise ValueError(
            f"Method {method!r} is not supported; use one of {sorted(_INDICES)}"
        )
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim != 2:
        raise ValueError(f"x must be two-dimensional, got shape {x_arr.shape}")
    if np.isnan(x_arr).any():
        raise ValueError("x contains missing values")
    if binary:
        x_arr = (x_arr > 0).astype(float)
    if method == "morisita" and (binary or np.any(x_arr != np.floor(x_arr))):
        raise ValueError("method 'morisita' needs counts (integers)")

    if method == "aitchison":
        clr = decostand(x_arr, "clr", pseudocount=pseudocount)
        condensed = pdist(clr, "euclidean")
    else:
        condensed = _INDICES[method](x_arr)

    return _labelled(condensed, x, upper)


def _labelled(condensed: np.ndarray, x, square: bool = False):
    """Dissimilarities of the sites of ``x``: square and labelled for DataFrames."""
    if isinstance(x, pd.DataFrame):
        values = squareform(condensed, checks=False)
        return pd.DataFrame(values, index=x.index, columns=x.index)
    return squareform(condensed, checks=False) if square else condensed


def _shared_and_own(presence: np.ndarray) -> tuple:
    """Number of species shared by each pair of sites, and of each site."""
    shared = presence @ presence.T
    return shared, np.diag(shared)


def _lande(a, b, c):
    """Difference of information between a pooled pair and its sites."""
    total = 2 * a + b + c
    own = (a + b) * np.log(a + b) + (a + c) * np.log(a + c)
    return np.log(total) - 2 * a * np.log(2) / total - own / total


# Koleff et al. (2003): a species in both sites, b and c in only one of them
_BETA = {
    "w": lambda a, b, c: (b + c) / (2 * a + b + c),
    "-1": lambda a, b, c: (b + c) / (2 * a + b + c),
    "c": lambda a, b, c: (b + c) / 2,
    "wb": lambda a, b, c: b + c,
    "r": lambda a, b, c: 2 * b * c / ((a + b + c) ** 2 - 2 * b * c),
    "I": _lande,
    "e": lambda a, b, c: np.exp(_lande(a, b, c)) - 1,
    "t": lambda a, b, c: (b + c) / (2 * a + b + c),
    "me": lambda a, b, c: (b + c) / (2 * a + b + c),
    "j": lambda a, b, c: a / (a + b + c),
    "sor": lambda a, b, c: 2 * a / (2 * a + b + c),
    "m": lambda a, b, c: (2 * a + b + c) * (b + c) / (a + b + c),
    "-2": lambda a, b, c: np.minimum(b, c) / (np.maximum(b, c) + a),
    "co": lambda a, b, c: (a * c + a * b + 2 * b * c) / (2 * (a + b) * (a + c)),
    "cc": lambda a, b, c: (b + c) / (a + b + c),
    "g": lambda a, b, c: (b + c) / (a + b + c),
    "-3": lambda a, b, c: np.minimum(b, c) / (a + b + c),
    "l": lambda a, b, c: (b + c) / 2,
    "19": lambda a, b, c: 2 * (b * c + 1) / (a + b + c) / (a + b + c - 1),
    "hk": lambda a, b, c: (b + c) / (2 * a + b + c),
    "rlb": lambda a, b, c: a / (a + c),
    "sim": lambda a, b, c: np.minimum(b, c) / (np.minimum(b, c) + a),
    "gl": lambda a, b, c: 2 * np.abs(b - c) / (2 * a + b + c),
    "z": lambda a, b, c: (np.log(2) - np.log(2 * a + b + c) + np.log(a + b + c))
    / np.log(2),
}


def betadiver(
    x: Union[np.ndarray, pd.DataFrame],
    method: Optional[str] = None,
    order: bool = False,
) -> Union[np.ndarray, pd.DataFrame, dict]:
    """
    Pairwise beta diversity: the 24 indices reviewed by Koleff et al. (2003).

    Mimics `vegan::betadiver`.

    Parameters
    ----------
    x : array-like
        Community data matrix (sites x species); only presence matters.
    method : str, optional
        "w", "-1", "c", "wb", "r", "I", "e", "t", "me", "j", "sor", "m", "-2",
        "co", "cc", "g", "-3", "l", "19", "hk", "rlb", "sim", "gl" or "z". Some
        of them, like "j" and "sor", are similarities.
    order : bool, default False
        Sort sites by increasing number of species first, which matters for
        the asymmetric "rlb".

    Returns
    -------
    np.ndarray, pd.DataFrame or dict
        Index in the format of :func:`vegdist`. Without ``method``, a dict with
        "a", the number of shared species, and "b" and "c", those found only in
        the later and in the earlier site of the pair.

    References
    ----------
    Koleff, P., Gaston, K.J. & Lennon, J.J. (2003) Journal of Animal Ecology 72,
    367-382.
    """
    if method is not None and method not in _BETA:
        raise ValueError(f"unknown method {method!r}; use one of {list(_BETA)}")
    presence = (np.asarray(x, dtype=float) > 0).astype(float)
    if order:
        ranks = np.argsort(presence.sum(axis=1), kind="stable")
        presence = presence[ranks]
        if isinstance(x, pd.DataFrame):
            x = x.iloc[ranks]
    shared, own = _shared_and_own(presence)
    i, j = np.triu_indices(len(presence), 1)
    a = shared[i, j]
    b, c = own[j] - a, own[i] - a
    if method is None:
        return Result(
            {name: _labelled(v, x) for name, v in (("a", a), ("b", b), ("c", c))}
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        return _labelled(_BETA[method](a, b, c), x)


_FORMULA_FUNCTIONS = {
    name: getattr(np, name)
    for name in ("sqrt", "log", "log2", "log10", "exp", "abs", "minimum", "maximum")
}
_FORMULA_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


def _evaluate_formula(formula: str, terms: dict) -> np.ndarray:
    """Evaluate arithmetic on ``terms``; anything but arithmetic is an error."""
    source = formula.replace("^", "**").replace("np.", "")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except SyntaxError:
        raise ValueError(f"cannot parse formula {formula!r}") from None
    for node in ast.walk(tree):
        allowed = isinstance(node, _FORMULA_NODES)
        if isinstance(node, ast.Name):
            allowed = node.id in terms or node.id in _FORMULA_FUNCTIONS
        elif isinstance(node, ast.Constant):
            allowed = isinstance(node.value, (int, float))
        elif isinstance(node, ast.Call):
            allowed = isinstance(node.func, ast.Name) and not node.keywords
        if not allowed:
            raise ValueError(
                f"formula {formula!r} may only use numbers, arithmetic, "
                f"{sorted(terms)} and {sorted(_FORMULA_FUNCTIONS)}"
            )
    code = compile(tree, "<formula>", "eval")
    with np.errstate(divide="ignore", invalid="ignore"):
        return eval(code, {"__builtins__": {}}, {**_FORMULA_FUNCTIONS, **terms})


def designdist(
    x: Union[np.ndarray, pd.DataFrame],
    method: str = "(A+B-2*J)/(A+B)",
    terms: str = "binary",
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Design your own dissimilarity index.

    Mimics `vegan::designdist`.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    method : str
        Arithmetic formula. A and B are the terms of the two sites, J their
        shared term, P the number of species and N the number of sites. Both
        ``**`` and R's ``^`` are powers; ``sqrt``, ``log``, ``exp`` and a few
        other functions are available.
    terms : str, default "binary"
        How A, B and J are found: "binary" (numbers of species), "quadratic"
        (sums of squares and cross-products) or "minimum" (totals and minima).

    Returns
    -------
    array-like
        Square matrix, labelled for DataFrame input.

    Raises
    ------
    ValueError
        If ``terms`` is unknown or the formula is not plain arithmetic.
    """
    x_arr = np.asarray(x, dtype=float)
    n, p = x_arr.shape
    if terms == "binary":
        x_arr = (x_arr > 0).astype(float)
    if terms in ("binary", "quadratic"):
        shared = x_arr @ x_arr.T
        own = np.diag(shared)
    elif terms == "minimum":
        own = x_arr.sum(axis=1)
        manhattan = squareform(pdist(x_arr, "cityblock"))
        shared = (own[:, None] + own - manhattan) / 2.0
    else:
        raise ValueError(
            f"terms must be 'binary', 'quadratic' or 'minimum', got {terms!r}"
        )
    values = {
        "A": np.broadcast_to(own[:, None], (n, n)),
        "B": np.broadcast_to(own, (n, n)),
        "J": shared,
        "N": n,
        "P": p,
    }
    out = np.array(np.broadcast_to(_evaluate_formula(method, values), (n, n)))
    np.fill_diagonal(out, 0)
    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(out, index=x.index, columns=x.index)
    return out


def _shortest_paths(d: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Shortest path lengths using only the ``keep`` entries of square ``d``.

    A sparse graph is needed because SciPy reads a zero in a dense one, such as
    the dissimilarity of two identical sites, as a missing connection.
    """
    rows, cols = np.nonzero(keep)
    graph = csr_matrix((d[rows, cols], (rows, cols)), shape=d.shape)
    return shortest_path(graph, method="D", directed=False)


def stepacross(
    d: Union[np.ndarray, pd.DataFrame], toolong: float = 1.0
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Replace long dissimilarities by shortest paths through other sites.

    Mimics `vegan::stepacross` with its default ``path="shortest"``. Sites without
    shared species all have the same maximum dissimilarity; paths through
    intermediate sites tell them apart.

    Parameters
    ----------
    d : array-like
        Dissimilarities, condensed or square.
    toolong : float, default 1.0
        Dissimilarities of at least this value are replaced. All others can be
        replaced too if a path is shorter.

    Returns
    -------
    array-like
        Square dissimilarities; a DataFrame if ``d`` is one.
    """
    d_arr = np.asarray(d, dtype=float)
    is_df = isinstance(d, pd.DataFrame)

    if d_arr.ndim == 1:
        d_arr = squareform(d_arr)

    out = _shortest_paths(d_arr, d_arr < toolong)

    if is_df:
        return pd.DataFrame(out, index=d.index, columns=d.columns)
    return out

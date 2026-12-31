import numpy as np
import pandas as pd
from itertools import combinations
from typing import Callable, Optional, Union
from scipy.stats import pearsonr, rankdata, spearmanr
from scipy.stats import t as student
from scipy.spatial.distance import squareform
from mapu import _nullmodels
from mapu._permute import EPS, Permutations, Rng, p_value, permutation_matrix
from mapu.vegdist import vegdist
from mapu._result import Result

_EPS, _Rng = EPS, Rng


def _group_codes(grouping, n: int) -> tuple:
    """Integer code of the group of each observation, and the group sizes."""
    grouping = np.asarray(grouping)
    if len(grouping) != n:
        raise ValueError(f"grouping has length {len(grouping)}, expected {n}")
    if pd.isna(grouping).any():
        raise ValueError("grouping contains missing values")
    _, codes, sizes = np.unique(grouping, return_inverse=True, return_counts=True)
    if len(sizes) < 2:
        raise ValueError("grouping must have at least 2 levels")
    return codes, sizes


def _within_sums(square: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """
    Sum of the pairwise values within each group, for many groupings at once.

    ``square`` is symmetric with a zero diagonal and ``codes`` has one grouping
    per row. Returns groupings x groups.
    """
    n, g = len(square), codes.max() + 1
    out = np.empty((len(codes), g))
    block = max(1, 2_000_000 // (n * g))
    for start in range(0, len(codes), block):
        part = codes[start : start + block]
        member = (part[:, None, :] == np.arange(g)[:, None]).reshape(-1, n)
        member = member.astype(float)
        sums = np.einsum("ij,ij->i", member @ square, member) / 2
        out[start : start + block] = sums.reshape(-1, g)
    return out


def _permuted(codes: np.ndarray, permutations, strata, rng: _Rng) -> np.ndarray:
    return codes[permutation_matrix(permutations, len(codes), strata, rng)]


def _square_dissimilarity(x, distance: str) -> np.ndarray:
    return squareform(vegdist(np.asarray(x), method=distance), checks=False)


def anosim(
    x: Union[np.ndarray, pd.DataFrame],
    grouping: np.ndarray,
    distance: str = "bray",
    permutations: Permutations = 999,
    rng: _Rng = None,
    strata: Optional[np.ndarray] = None,
) -> dict:
    """
    Analysis of similarities (ANOSIM).

    Mimics `vegan::anosim`.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    grouping : array-like
        Factor for grouping observations.
    distance : str, default "bray"
        Distance metric to use.
    permutations : int or array-like, default 999
        Number of permutations, or a matrix with one permutation of the sites
        (counted from 0) per row.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.
    strata : array-like, optional
        Groups within which sites are permuted.

    Returns
    -------
    dict
        - "statistic": The R statistic
        - "p_value", also as "significance"
        - "permutations": Total number of permutations
    """
    dist = _square_dissimilarity(x, distance)
    n = len(dist)
    codes, sizes = _group_codes(grouping, n)
    ranks = squareform(rankdata(squareform(dist, checks=False)))
    pairs = n * (n - 1) / 2
    n_within = np.sum(sizes * (sizes - 1) / 2)
    if n_within == 0:
        raise ValueError("at least one group must have 2 observations")
    total = pairs * (pairs + 1) / 2

    def statistic(codes):
        within = _within_sums(ranks, codes).sum(axis=1)
        between_mean = (total - within) / (pairs - n_within)
        return (between_mean - within / n_within) / (pairs / 2)

    observed = statistic(codes[None])[0]
    simulated = statistic(_permuted(codes, permutations, strata, rng))
    return Result(
        {
            "statistic": observed,
            "p_value": (p := p_value(simulated, observed)),
            "significance": p,
            "permutations": len(simulated),
        }
    )


def _standardized_ranks(dist, method: str) -> np.ndarray:
    """Square matrix whose products with another one are correlations."""
    dist = np.asarray(dist, dtype=float)
    if dist.ndim == 2:
        dist = squareform(dist, checks=False)
    if method == "spearman":
        dist = rankdata(dist)
    dist = dist - dist.mean()
    # Unit length, so that the correlation is a sum of products
    return squareform(dist / np.linalg.norm(dist))


def _permuted_products(x, others: list, orders: np.ndarray) -> np.ndarray:
    """Correlations of permuted ``x`` with other standardized matrices."""
    # Only one triangle is needed, and moving the data once is the slow part
    rows, cols = np.triu_indices(len(x), 1)
    others = np.stack([other[rows, cols] for other in others])
    flat, n = x.ravel(), len(x)
    out = np.empty((len(orders), len(others)))
    for i, order in enumerate(orders):
        out[i] = others @ flat[order[rows] * n + order[cols]]
    return out


def mantel(
    xdis: Union[np.ndarray, pd.DataFrame],
    ydis: Union[np.ndarray, pd.DataFrame],
    method: str = "pearson",
    permutations: Permutations = 999,
    rng: _Rng = None,
    strata: Optional[np.ndarray] = None,
) -> dict:
    """
    Mantel test: correlation between two dissimilarity matrices.

    Mimics `vegan::mantel`.

    Parameters
    ----------
    xdis, ydis : array-like
        Dissimilarities, condensed or square.
    method : str, default "pearson"
        "pearson" or "spearman".
    permutations : int or array-like, default 999
        Number of permutations, or a matrix with one permutation of the sites
        (counted from 0) per row.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.
    strata : array-like, optional
        Groups within which sites are permuted.

    Returns
    -------
    dict
        - "statistic": The Mantel correlation
        - "p_value", also as "significance": one-sided
        - "permutations": Total number of permutations
    """
    if method not in ("pearson", "spearman"):
        raise ValueError("Method must be 'pearson' or 'spearman'")
    x, y = (_standardized_ranks(d, method) for d in (xdis, ydis))
    if x.shape != y.shape:
        raise ValueError("Distance matrices must have the same number of elements.")
    orders = permutation_matrix(permutations, len(x), strata, rng)
    observed = np.vdot(x, y) / 2
    simulated = _permuted_products(x, [y], orders)[:, 0]
    return Result(
        {
            "statistic": observed,
            "p_value": (p := p_value(simulated, observed)),
            "significance": p,
            "permutations": len(orders),
        }
    )


def mantel_partial(
    xdis: Union[np.ndarray, pd.DataFrame],
    ydis: Union[np.ndarray, pd.DataFrame],
    zdis: Union[np.ndarray, pd.DataFrame],
    method: str = "pearson",
    permutations: Permutations = 999,
    rng: _Rng = None,
    strata: Optional[np.ndarray] = None,
) -> dict:
    """
    Partial Mantel test: correlation of two dissimilarities given a third one.

    Mimics `vegan::mantel.partial`, which permutes the first matrix.

    Parameters
    ----------
    xdis, ydis, zdis : array-like
        Dissimilarities, condensed or square. The effect of ``zdis`` is removed.
    method, permutations, rng, strata
        See :func:`mantel`.

    Returns
    -------
    dict
        Same as :func:`mantel`, with the partial correlation.
    """
    if method not in ("pearson", "spearman"):
        raise ValueError("Method must be 'pearson' or 'spearman'")
    x, y, z = (_standardized_ranks(d, method) for d in (xdis, ydis, zdis))
    if not x.shape == y.shape == z.shape:
        raise ValueError("Distance matrices must have the same number of elements.")
    yz = np.vdot(y, z) / 2

    def partial(xy, xz):
        return (xy - xz * yz) / np.sqrt(1 - xz**2) / np.sqrt(1 - yz**2)

    orders = permutation_matrix(permutations, len(x), strata, rng)
    observed = partial(np.vdot(x, y) / 2, np.vdot(x, z) / 2)
    simulated = partial(*_permuted_products(x, [y, z], orders).T)
    return Result(
        {
            "statistic": observed,
            "p_value": (p := p_value(simulated, observed)),
            "significance": p,
            "permutations": len(orders),
        }
    )


def adonis(
    x: Union[np.ndarray, pd.DataFrame],
    grouping: np.ndarray,
    distance: str = "bray",
    permutations: Permutations = 999,
    rng: _Rng = None,
    strata: Optional[np.ndarray] = None,
) -> dict:
    """
    Permutational multivariate analysis of variance (PERMANOVA).

    Mimics `vegan::adonis2` with one factor. Use :func:`adonis2` for several
    terms, interactions and continuous variables.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    grouping : array-like
        Factor for grouping observations.
    distance : str, default "bray"
        Distance metric to use.
    permutations : int or array-like, default 999
        Number of permutations, or a matrix with one permutation of the sites
        (counted from 0) per row.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.
    strata : array-like, optional
        Groups within which sites are permuted.

    Returns
    -------
    dict
        "statistic", also as "F.Model": pseudo-F
        "p_value", also as "significance"
        "R2": R-squared value
        "permutations": total permutations used
    """
    squared = _square_dissimilarity(x, distance) ** 2
    n = len(squared)
    codes, sizes = _group_codes(grouping, n)
    df_model, df_residual = len(sizes) - 1, n - len(sizes)
    if df_residual == 0:
        raise ValueError("every observation is its own group")
    total = squared.sum() / (2 * n)

    def pseudo_f(codes):
        residual = (_within_sums(squared, codes) / sizes).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = (total - residual) / df_model / (residual / df_residual)
        return f, 1 - residual / total

    f_obs, r2 = (v[0] for v in pseudo_f(codes[None]))
    f_perm, _ = pseudo_f(_permuted(codes, permutations, strata, rng))
    return Result(
        {
            "statistic": f_obs,
            "p_value": (p := p_value(f_perm, f_obs)),
            "F.Model": f_obs,
            "R2": r2,
            "significance": p,
            "permutations": len(f_perm),
        }
    )


def mrpp(
    x: Union[np.ndarray, pd.DataFrame],
    grouping: np.ndarray,
    distance: str = "bray",
    permutations: Permutations = 999,
    rng: _Rng = None,
    strata: Optional[np.ndarray] = None,
) -> dict:
    """
    Multi-response permutation procedure (MRPP).

    Mimics `vegan::mrpp`, whose default distance is "euclidean".

    Parameters
    ----------
    x : array-like
        Community data matrix.
    grouping : array-like
        Factor for grouping observations.
    distance : str, default "bray"
        Distance metric to use.
    permutations : int or array-like, default 999
        Number of permutations, or a matrix with one permutation of the sites
        (counted from 0) per row.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.
    strata : array-like, optional
        Groups within which sites are permuted.

    Returns
    -------
    dict
        "statistic", also as "delta": weighted mean within-group distance
        "E.delta": Expected delta, the mean of the permutations
        "p_value", also as "significance"
    """
    dist = _square_dissimilarity(x, distance)
    codes, sizes = _group_codes(grouping, len(dist))
    if sizes.min() < 2:
        raise ValueError("every group must have at least 2 observations")
    # Mean distance in each group, weighted by group size
    weights = sizes / len(dist) / (sizes * (sizes - 1) / 2)

    observed = float(_within_sums(dist, codes[None])[0] @ weights)
    simulated = (
        _within_sums(dist, _permuted(codes, permutations, strata, rng)) @ weights
    )
    return Result(
        {
            "statistic": observed,
            "p_value": (p := p_value(-simulated, -observed)),
            "delta": observed,
            "E.delta": simulated.mean() if len(simulated) else np.nan,
            "significance": p,
            "permutations": len(simulated),
        }
    )


def simper(x: pd.DataFrame, grouping: np.ndarray) -> dict:
    """
    Similarity Percentages.

    Mimics `vegan::simper` using Bray-Curtis.
    Finds the average contribution of each species to the dissimilarity
    between two groups. For simplicity, tests between the first two unique groups found.

    Parameters
    ----------
    x : pd.DataFrame
        Community data matrix.
    grouping : array-like
        Factor for grouping.

    Returns
    -------
    dict
        Dictionary containing average species contributions.
    """
    x_arr = np.asarray(x, dtype=float)
    grouping = np.asarray(grouping)
    groups = np.unique(grouping)

    if len(groups) < 2:
        raise ValueError("simper requires at least 2 groups")

    # Pick first two groups
    g1 = groups[0]
    g2 = groups[1]

    x1 = x_arr[grouping == g1]
    x2 = x_arr[grouping == g2]

    n_species = x_arr.shape[1]
    contributions = np.zeros(n_species)
    count = 0

    # Calculate for each pair between g1 and g2
    for i in range(x1.shape[0]):
        for j in range(x2.shape[0]):
            sum_total = np.sum(x1[i] + x2[j])
            if sum_total > 0:
                diffs = np.abs(x1[i] - x2[j])
                contributions += diffs / sum_total
            count += 1

    if count > 0:
        contributions /= count

    return Result({col: val for col, val in zip(x.columns, contributions)})


def _spatial_median(points: np.ndarray) -> np.ndarray:
    """Point with the smallest summed Euclidean distance to all ``points``."""
    from scipy.optimize import minimize

    def objective(centre):
        diff = centre - points
        dist = np.sqrt(np.sum(diff**2, axis=1))
        unit = np.divide(
            diff, dist[:, None], out=np.zeros_like(diff), where=dist[:, None] > 0
        )
        return dist.sum(), unit.sum(axis=0)

    start = np.median(points, axis=0)
    return minimize(objective, start, jac=True, method="BFGS", options={"gtol": 1e-8}).x


def betadisper(
    x: Union[np.ndarray, pd.DataFrame],
    grouping: np.ndarray,
    distance: str = "bray",
    type: str = "median",
    bias_adjust: bool = False,
) -> dict:
    """
    Multivariate homogeneity of group dispersions.

    Mimics the distances of `vegan::betadisper`.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    grouping : array-like
        Group of each site.
    distance : str, default "bray"
        Dissimilarity index, see :func:`vegdist`.
    type : str, default "median"
        Group centre: spatial "median" or "centroid".
    bias_adjust : bool, default False
        Correct the smaller distances of small groups by
        ``sqrt(n / (n - 1))``.

    Returns
    -------
    dict
        "distances": distance of each site to its group centre; "group": group
        of each site; "group_distances": their mean by group, a Series;
        "vectors" and "centroids": principal coordinates of sites and centres;
        "eig": eigenvalues. Test the result with :func:`permutest_betadisper`.

    Notes
    -----
    Distances are found in principal coordinate space. Axes with negative
    eigenvalues are imaginary, so their squared distance is subtracted; the
    absolute value of the difference is used (Anderson 2006).
    """
    if type not in ("median", "centroid"):
        raise ValueError(f"type must be 'median' or 'centroid', got {type!r}")
    dist = squareform(vegdist(np.asarray(x), method=distance))
    n = len(dist)
    grouping = np.asarray(grouping)
    if len(grouping) != n:
        raise ValueError(f"grouping has length {len(grouping)}, expected {n}")

    centring = np.eye(n) - 1.0 / n
    eig, vec = np.linalg.eigh(-0.5 * centring @ dist**2 @ centring)
    keep = np.abs(eig) > _EPS * np.abs(eig).max()
    eig, points = eig[keep], vec[:, keep] * np.sqrt(np.abs(eig[keep]))

    centre_of = _spatial_median if type == "median" else lambda p: p.mean(axis=0)
    squared = np.zeros(n)
    groups = np.unique(grouping)
    centroids = np.zeros((len(groups), len(eig)))
    for i, group in enumerate(groups):
        member = grouping == group
        if member.sum() < 2:
            centroids[i] = points[member]  # a single site is its own centre
            continue
        for sign in (1, -1):
            used = np.sign(eig) == sign
            axes = points[np.ix_(member, used)]
            if axes.size:
                centroids[i, used] = centre = centre_of(axes)
                squared[member] += sign * np.sum((axes - centre) ** 2, axis=1)
        if bias_adjust:
            squared[member] *= member.sum() / (member.sum() - 1)
    distances = np.sqrt(np.abs(squared))
    order = np.argsort(-eig, kind="stable")
    return Result(
        {
            "distances": distances,
            "group": grouping,
            "group_distances": pd.Series(
                [distances[grouping == g].mean() for g in groups], index=groups
            ),
            "vectors": points[:, order],
            "centroids": pd.DataFrame(centroids[:, order], index=groups),
            "eig": eig[order],
        }
    )


def permutest_betadisper(
    model: dict,
    pairwise: bool = False,
    permutations: Permutations = 999,
    rng: _Rng = None,
    strata: Optional[np.ndarray] = None,
) -> dict:
    """
    Permutation test of the homogeneity of group dispersions.

    Mimics `vegan::permutest` for the result of :func:`betadisper`.

    Parameters
    ----------
    model : dict
        Result of :func:`betadisper`.
    pairwise : bool, default False
        Also compare each pair of groups with a permuted t test.
    permutations : int or array-like, default 999
        Number of permutations, or a matrix with one permutation of the sites
        (counted from 0) per row.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.
    strata : array-like, optional
        Groups within which sites are permuted.

    Returns
    -------
    dict
        "statistic", "p_value" and "permutations" of the F test;
        "table": analysis of variance of the distances, with columns "Df",
        "SumOfSqs", "F" and "Pr(>F)"; "pairwise": None, or a table with "t", the
        parametric p-value "p" and the permuted "Pr(perm)" of each pair.
    """
    distances = np.asarray(model["distances"], dtype=float)
    n = len(distances)
    codes, sizes = _group_codes(model["group"], n)
    member = (codes[:, None] == np.arange(len(sizes))).astype(float)
    df = len(sizes) - 1, n - len(sizes)
    if df[1] <= 0:
        raise ValueError("every observation is its own group")
    orders = permutation_matrix(permutations, n, strata, rng)

    def analysis(values):
        """Sums of squares between and within groups, one row per data set."""
        values = values - values.mean(axis=-1, keepdims=True)
        between = np.sum((values @ member) ** 2 / sizes, axis=-1)
        return between, np.sum(values**2, axis=-1) - between

    def f_ratio(between, within):
        with np.errstate(divide="ignore", invalid="ignore"):
            return (between / df[0]) / (within / df[1])

    between, within = analysis(distances)
    observed = f_ratio(between, within)
    residual = distances - (distances @ member / sizes)[codes]
    simulated = f_ratio(*analysis(residual[orders]))
    table = pd.DataFrame(
        {
            "Df": df,
            "SumOfSqs": [between, within],
            "F": [observed, np.nan],
            "Pr(>F)": [p_value(simulated, observed), np.nan],
        },
        index=["Groups", "Residuals"],
    )
    out = Result(
        statistic=float(observed),
        p_value=float(table.iloc[0, -1]),
        permutations=len(orders),
        table=table,
        pairwise=None,
    )
    if not pairwise:
        return out

    def moments(values):
        mean = values @ member / sizes
        return mean, (values**2) @ member - sizes * mean**2

    names = [str(g) for g in np.unique(model["group"])]
    mean, squares = moments(distances)
    means, all_squares = moments(distances[orders])
    rows = {}
    for i, j in combinations(range(len(sizes)), 2):
        freedom = sizes[i] + sizes[j] - 2

        def t_ratio(mean, squares):
            pooled = (squares[..., i] + squares[..., j]) / freedom
            error = np.sqrt(pooled * (1 / sizes[i] + 1 / sizes[j]))
            return (mean[..., i] - mean[..., j]) / error

        with np.errstate(divide="ignore", invalid="ignore"):
            t = t_ratio(mean, squares)
            extreme = np.abs(t_ratio(means, all_squares)) >= np.abs(t) - _EPS
        rows[f"{names[i]}-{names[j]}"] = {
            "t": t,
            "p": 2 * student.sf(np.abs(t), freedom) if freedom else np.nan,
            "Pr(perm)": (extreme.sum() + 1) / (len(orders) + 1),
        }
    out["pairwise"] = pd.DataFrame.from_dict(rows, orient="index")
    return out


def meandist(
    dist: Union[np.ndarray, pd.DataFrame], grouping: np.ndarray
) -> pd.DataFrame:
    """
    Mean distance within and between groups.

    Mimics `vegan::meandist`.
    Finds the mean within-group distances (diagonal) and between-group distances (off-diagonal).

    Parameters
    ----------
    dist : array-like
        A square distance matrix or condensed distance array.
    grouping : array-like
        Factor for grouping.

    Returns
    -------
    pd.DataFrame
        A symmetric GxG matrix containing the mean distances.
    """
    from scipy.spatial.distance import is_valid_y, squareform

    dist_arr = np.asarray(dist, dtype=float)
    if dist_arr.ndim == 1:
        if not is_valid_y(dist_arr):
            raise ValueError("Input 1D array is not a valid condensed distance matrix.")
        d_sq = squareform(dist_arr)
    else:
        d_sq = dist_arr

    grouping = np.asarray(grouping)
    groups = np.unique(grouping)
    g = len(groups)

    out = np.zeros((g, g))

    for i in range(g):
        for j in range(i, g):
            idx_i = grouping == groups[i]
            idx_j = grouping == groups[j]

            submat = d_sq[np.ix_(idx_i, idx_j)]

            if i == j:
                # Within group: mean of upper triangle (excluding diagonal 0s)
                n_k = np.sum(idx_i)
                if n_k > 1:
                    # extract upper triangle elements
                    triu_elements = submat[np.triu_indices(n_k, k=1)]
                    val = np.mean(triu_elements)
                else:
                    val = 0.0
            else:
                # Between group: mean of entire submatrix block
                val = np.mean(submat)

            out[i, j] = val
            out[j, i] = val

    return pd.DataFrame(out, index=groups, columns=groups)


def bioenv(
    x: Union[np.ndarray, pd.DataFrame],
    env: pd.DataFrame,
    method: str = "spearman",
    index: str = "bray",
    max_vars: int = None,
) -> dict:
    """
    Best subset of environmental variables with maximum correlation
    with community dissimilarities.

    Mimics `vegan::bioenv`.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    env : pd.DataFrame
        Continuous environmental variables.
    method : str
        Correlation method: "spearman" (default) or "pearson".
    index : str
        Dissimilarity index for community data.
    max_vars : int
        Maximum number of variables in a subset. Default is all.

    Returns
    -------
    dict
        "max_corr": Maximum correlation achieved.
        "best_subset": Tuple of the best environmental variable indices (0-indexed).
        "best_subset_names": List of names if env is a DataFrame.
    """
    x_arr = np.asarray(x, dtype=float)
    is_df = isinstance(env, pd.DataFrame)
    env_arr = np.asarray(env, dtype=float)

    n_sites, n_env = env_arr.shape

    if max_vars is None:
        max_vars = n_env

    # Pre-scale environmental data to unit variance (classic vegan behavior)
    env_scaled = (env_arr - np.mean(env_arr, axis=0)) / np.std(env_arr, axis=0, ddof=1)

    # 1. Base Community Distance (condensed)
    dx = vegdist(x_arr, method=index, upper=False)

    def get_corr(d1, d2):
        if method == "pearson":
            return pearsonr(d1, d2)[0]
        else:
            return spearmanr(d1, d2)[0]

    best_corr = -1.0
    best_combo = ()

    from scipy.spatial.distance import pdist

    for k in range(1, max_vars + 1):
        for combo in combinations(range(n_env), k):
            sub_env = env_scaled[:, combo]
            dy = pdist(sub_env, metric="euclidean")

            corr = get_corr(dx, dy)
            if corr > best_corr:
                best_corr = corr
                best_combo = combo

    result = {
        "max_corr": best_corr,
        "best_subset": best_combo,
    }

    if is_df:
        result["best_subset_names"] = [env.columns[i] for i in best_combo]

    return Result(result)


def _null_matrices(x, method, times, rng, burnin=0, thin=1) -> list:
    data = _nullmodels.prepare(np.asarray(x), method)
    rng = np.random.default_rng(rng)
    out = list(_nullmodels.simulate(data, method, times, rng, burnin, thin))
    if isinstance(x, pd.DataFrame):
        out = [pd.DataFrame(m, index=x.index, columns=x.columns) for m in out]
    return out


def permatfull(
    m: Union[np.ndarray, pd.DataFrame],
    times: int = 99,
    fixedmar: str = "both",
    shuffle: str = "both",
    mtype: str = "count",
    rng: _Rng = None,
) -> list:
    """
    Random community matrices with some margins fixed.

    Mimics `vegan::permatfull`, without strata.

    Parameters
    ----------
    m : array-like
        Community data matrix.
    times : int, default 99
        Number of matrices.
    fixedmar : str, default "both"
        Totals to keep: "none", "rows", "columns" or "both".
    shuffle : str, default "both"
        What to move in count data: individuals ("ind"), cells ("samp") or
        "both". It has no effect if both margins are fixed.
    mtype : str, default "count"
        "count", or "prab" for presence/absence.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    list
        Matrices of the same type as ``m``.
    """
    prefixes = {"none": "r00", "rows": "r0", "columns": "c0", "both": None}
    if fixedmar not in prefixes:
        raise ValueError(f"fixedmar must be one of {list(prefixes)}, got {fixedmar!r}")
    if shuffle not in ("ind", "samp", "both"):
        raise ValueError(f"shuffle must be 'ind', 'samp' or 'both', got {shuffle!r}")
    if mtype not in ("count", "prab"):
        raise ValueError(f"mtype must be 'count' or 'prab', got {mtype!r}")
    prefix = prefixes[fixedmar]
    if mtype == "prab":
        method = prefix or "quasiswap"
    else:
        method = f"{prefix}_{shuffle}" if prefix else "r2dtable"
    return _null_matrices(m, method, times, rng)


def oecosimu(
    x: Union[np.ndarray, pd.DataFrame],
    statistic: Callable,
    method: str = "permatfull",
    nsimul: int = 99,
    burnin: int = 0,
    thin: int = 1,
    alternative: str = "two.sided",
    rng: _Rng = None,
) -> dict:
    """
    Compare a statistic with its distribution under a null model.

    Mimics `vegan::oecosimu`.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    statistic : callable
        Takes a community matrix and returns a number, an array, or a dict of
        numbers such as the result of :func:`nestednodf`.
    method : str, default "permatfull"
        Null model, with the names of `vegan::make.commsim`. Binary: "r00",
        "r0", "r1", "r2", "c0", "quasiswap", "swap", "tswap", "curveball".
        Counts: "r2dtable",
        "quasiswap_count", "swap_count", and "r00", "r0" or "c0" followed by
        "_ind", "_samp" or "_both". "permatfull" is the same as "r00_samp".
    nsimul : int, default 99
        Number of simulated matrices.
    burnin, thin : int
        For the sequential "swap", "tswap", "curveball" and "swap_count"; see
        :func:`permatswap`.
    alternative : str, default "two.sided"
        "two.sided", "less" or "greater".
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        "statistic": observed values; "means": means of the simulations;
        "z": standardized effect sizes, NaN if simulations do not vary;
        "p_value", also as "pval": p-values;
        "permutations": ``nsimul``; "simulated": one row per simulation.

    Notes
    -----
    Binary models also evaluate the observed statistic on binary data.
    """
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError(
            "alternative must be 'two.sided', 'less' or 'greater',"
            f" got {alternative!r}"
        )
    method = "r00_samp" if method == "permatfull" else method
    data = _nullmodels.prepare(np.asarray(x), method)
    rng = np.random.default_rng(rng)

    def evaluate(matrix):
        if isinstance(x, pd.DataFrame):
            matrix = pd.DataFrame(matrix, index=x.index, columns=x.columns)
        value = statistic(matrix)
        value = list(value.values()) if isinstance(value, dict) else value
        return np.asarray(value, dtype=float)

    observed = evaluate(data)
    simulated = np.stack(
        [
            evaluate(matrix)
            for matrix in _nullmodels.simulate(data, method, nsimul, rng, burnin, thin)
        ]
    )
    means = simulated.mean(axis=0)
    sd = simulated.std(axis=0, ddof=1)
    varies = sd > _EPS * np.maximum(np.abs(means), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(varies, (observed - means) / sd, np.nan)
    less = np.sum(simulated <= observed + _EPS, axis=0) + 1
    greater = np.sum(simulated >= observed - _EPS, axis=0) + 1
    count = {
        "less": less,
        "greater": greater,
        "two.sided": 2 * np.minimum(less, greater),
    }[alternative]
    return Result(
        {
            "statistic": observed,
            "means": means,
            "z": z,
            "p_value": (p := np.minimum(count / (nsimul + 1), 1)),
            "pval": p,
            "permutations": nsimul,
            "simulated": simulated,
        }
    )


def indval(
    x: Union[np.ndarray, pd.DataFrame], group: Union[np.ndarray, list, pd.Series]
) -> dict:
    """
    Indicator Species Analysis (Dufrene & Legendre 1997).

    Follows the published definition, the product of specificity and fidelity.
    It is not part of vegan and does not test significance.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    group : array-like
        Group assignments per site (categorical vector).

    Returns
    -------
    dict
        DataFrames (groups x species). "indval": indicator values, in percent;
        "A": specificity, the mean abundance in the group divided by the sum of
        the means of all groups; "B": fidelity, the share of the sites of the
        group where the species occurs.
    """
    x_arr = np.asarray(x, dtype=float)
    g_arr = np.asarray(group)

    if x_arr.shape[0] != len(g_arr):
        raise ValueError("Group array length must match number of sites.")

    unique_groups = np.unique(g_arr)
    n_groups = len(unique_groups)
    n_species = x_arr.shape[1]

    A = np.zeros((n_groups, n_species))
    B = np.zeros((n_groups, n_species))

    # Pre-compute totals for A
    group_means = np.zeros((n_groups, n_species))
    for i, g in enumerate(unique_groups):
        idx = g_arr == g
        group_means[i, :] = np.mean(x_arr[idx, :], axis=0)

    sum_means = np.sum(group_means, axis=0)

    for i, g in enumerate(unique_groups):
        idx = g_arr == g
        n_g = np.sum(idx)

        # A: Specificity (mean abundance in group / sum of mean abundances across groups)
        with np.errstate(divide="ignore", invalid="ignore"):
            A[i, :] = np.where(sum_means > 0, group_means[i, :] / sum_means, 0)

        # B: Fidelity (proportion of sites in group where species is present)
        b_present = (x_arr[idx, :] > 0).astype(float)
        B[i, :] = np.sum(b_present, axis=0) / n_g if n_g > 0 else 0

    ind_vals = A * B * 100.0

    col_names = (
        x.columns
        if isinstance(x, pd.DataFrame)
        else [f"Sp_{i}" for i in range(n_species)]
    )
    group_names = [str(g) for g in unique_groups]

    return Result(
        {
            "indval": pd.DataFrame(ind_vals, index=group_names, columns=col_names),
            "A": pd.DataFrame(A, index=group_names, columns=col_names),
            "B": pd.DataFrame(B, index=group_names, columns=col_names),
        }
    )


def permatswap(
    x: Union[np.ndarray, pd.DataFrame],
    times: int = 99,
    burnin: int = 0,
    thin: int = 1,
    method: str = "quasiswap",
    mtype: str = "count",
    rng: _Rng = None,
) -> list:
    """
    Random community matrices with fixed totals and number of empty cells.

    Mimics `vegan::permatswap`, without strata and its methods "swsh",
    "abuswap" and "backtrack".

    Parameters
    ----------
    x : array-like
        Community data matrix.
    times : int, default 99
        Number of matrices.
    burnin : int, default 0
        Steps made before the first matrix, for sequential methods.
    thin : int, default 1
        Steps between matrices, for sequential methods. Consecutive matrices
        are very similar with small values.
    method : str, default "quasiswap"
        "quasiswap" gives independent matrices. "swap", and "tswap" for
        presence/absence, are sequential.
    mtype : str, default "count"
        "count", or "prab" for presence/absence.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    list
        Matrices of the same type as ``x``.
    """
    models = {
        "count": {"quasiswap": "quasiswap_count", "swap": "swap_count"},
        "prab": {"quasiswap": "quasiswap", "swap": "swap", "tswap": "tswap"},
    }
    if mtype not in models:
        raise ValueError(f"mtype must be 'count' or 'prab', got {mtype!r}")
    if method not in models[mtype]:
        raise ValueError(
            f"method must be one of {list(models[mtype])} for {mtype!r} data,"
            f" got {method!r}"
        )
    return _null_matrices(x, models[mtype][method], times, rng, burnin, thin)


def mantel_correlog(
    D_eco: Union[np.ndarray, pd.DataFrame],
    D_geo: Union[np.ndarray, pd.DataFrame],
    n_classes: int = 10,
    permutations: int = 99,
    rng: _Rng = None,
) -> pd.DataFrame:
    """
    Mantel correlogram: correlation of two distances by distance classes.

    Mimics `vegan::mantel.correlog` with equally wide classes.

    Parameters
    ----------
    D_eco : array-like
        Ecological dissimilarities, condensed or square.
    D_geo : array-like
        Geographical distances, condensed or square.
    n_classes : int, default 10
        Number of distance classes.
    permutations : int, default 99
        Number of permutations.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    pd.DataFrame
        One row per class: "class_dist" (midpoint), "mantel_r" and "p_value".
        Classes without variation are left out.
    """
    rng = np.random.default_rng(rng)
    D_e = np.asarray(D_eco, dtype=float)
    D_g = np.asarray(D_geo, dtype=float)

    if D_e.ndim == 2 and D_e.shape[0] == D_e.shape[1]:
        D_e = np.asarray(squareform(D_e, checks=False))
    if D_g.ndim == 2 and D_g.shape[0] == D_g.shape[1]:
        D_g = np.asarray(squareform(D_g, checks=False))

    bins = np.linspace(np.min(D_g), np.max(D_g), n_classes + 1)
    results = []

    for i in range(n_classes):
        lower = bins[i]
        upper = bins[i + 1]

        # 0 if in bin, 1 outside (creates standard structure correlating similarities linearly)
        mask_bins = (~((D_g >= lower) & (D_g <= upper))).astype(float)

        if np.std(mask_bins) == 0:
            continue

        res = mantel(D_e, mask_bins, permutations=permutations, rng=rng)
        class_dist = (lower + upper) / 2.0

        results.append(
            {
                "class_dist": class_dist,
                "mantel_r": res["statistic"],
                "p_value": res["significance"],
            }
        )

    return pd.DataFrame(results)


def dispindmorisita(x: Union[np.ndarray, pd.DataFrame]) -> pd.DataFrame:
    """
    Morisita index of dispersion of each species.

    Mimics `vegan::dispindmorisita`, without its critical values and standardized
    index. The index is 1 for random (Poisson) counts, larger for clumped species
    and smaller for uniform ones.

    Parameters
    ----------
    x : array-like
        Community counts (sites x species).

    Returns
    -------
    pd.DataFrame
        Column "imor", one row per species; NaN for species with less than two
        individuals.
    """
    x_arr = np.asarray(x, dtype=float)
    is_df = isinstance(x, pd.DataFrame)

    n_plots = x_arr.shape[0]
    N = np.sum(x_arr, axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        num = n_plots * np.sum(x_arr * (x_arr - 1), axis=0)
        den = N * (N - 1)
        Im = np.where(N > 1, num / den, np.nan)

    df_out = pd.DataFrame({"imor": Im})
    if is_df:
        df_out.index = x.columns
    return df_out


def nestednodf(x: Union[np.ndarray, pd.DataFrame], order: bool = True) -> dict:
    """
    Nestedness from overlap and decreasing fill (Almeida-Neto et al. 2008).

    Mimics `vegan::nestednodf` for presence/absence data.

    Parameters
    ----------
    x : array-like
        Community data matrix; only presence matters.
    order : bool, default True
        Sort rows and columns by decreasing totals first.

    Returns
    -------
    dict
        "N.columns", "N.rows" and "NODF", for columns, rows and both, from 0 to 100
        (perfectly nested).
    """
    x_inc = (np.asarray(x) > 0).astype(int)

    if order:
        row_sums = x_inc.sum(axis=1)
        r_idx = np.argsort(-row_sums, kind="mergesort")
        x_inc = x_inc[r_idx, :]

        col_sums = x_inc.sum(axis=0)
        c_idx = np.argsort(-col_sums, kind="mergesort")
        x_inc = x_inc[:, c_idx]

    r, c = x_inc.shape
    row_sums = x_inc.sum(axis=1)
    col_sums = x_inc.sum(axis=0)

    # Row overlaps
    overlap_rows = x_inc @ x_inc.T
    row_sums_i = row_sums[:, None]
    row_sums_j = row_sums[None, :]
    valid_rows = row_sums_i > row_sums_j
    ii, jj = np.triu_indices(r, k=1)

    valid_pairs_r = valid_rows[ii, jj]
    overlaps_r = overlap_rows[ii, jj]
    denominators_r = row_sums[jj]

    with np.errstate(divide="ignore", invalid="ignore"):
        vals_r = np.where(
            valid_pairs_r & (denominators_r > 0),
            100.0 * overlaps_r / denominators_r,
            0.0,
        )

    # Column overlaps
    overlap_cols = x_inc.T @ x_inc
    col_sums_i = col_sums[:, None]
    col_sums_j = col_sums[None, :]
    valid_cols = col_sums_i > col_sums_j
    ii_c, jj_c = np.triu_indices(c, k=1)

    valid_pairs_c = valid_cols[ii_c, jj_c]
    overlaps_c = overlap_cols[ii_c, jj_c]
    denominators_c = col_sums[jj_c]

    with np.errstate(divide="ignore", invalid="ignore"):
        vals_c = np.where(
            valid_pairs_c & (denominators_c > 0),
            100.0 * overlaps_c / denominators_c,
            0.0,
        )

    N_rows = np.mean(vals_r) if len(vals_r) > 0 else 0.0
    N_cols = np.mean(vals_c) if len(vals_c) > 0 else 0.0
    N_total = (
        np.mean(np.concatenate([vals_r, vals_c]))
        if (len(vals_r) + len(vals_c)) > 0
        else 0.0
    )

    return Result({"N.columns": N_cols, "N.rows": N_rows, "NODF": N_total})

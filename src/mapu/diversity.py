import warnings

import numpy as np
import pandas as pd
from typing import Union


def diversity(
    x: Union[np.ndarray, pd.DataFrame],
    index: str = "shannon",
    margin: int = 1,
    base: float = np.e,
) -> np.ndarray:
    """
    Calculate ecological diversity indices.

    This function mimics the behavior of `vegan::diversity` in R.

    Parameters
    ----------
    x : array-like
        Community data, a matrix-like object where rows are typically samples
        and columns are species (if margin=1).
    index : str, default "shannon"
        Diversity index, one of "shannon", "simpson", or "invsimpson".
    margin : int, default 1
        Margin for which the index is computed.
        1 = rows (samples), 2 = columns (species).
    base : float, default np.e
        The logarithm base used in shannon.

    Returns
    -------
    np.ndarray
        Array of diversity values for each sample/row.
    """
    x_arr = np.asarray(x, dtype=float)

    if margin == 2:
        x_arr = x_arr.T

    # Check for negative values
    if np.any(x_arr < 0):
        raise ValueError("Data cannot contain negative values.")

    # Row totals
    totals = np.sum(x_arr, axis=1)

    # Avoid division by zero by replacing 0 totals with 1 (or ignoring them safely)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = x_arr / totals[:, np.newaxis]

    if index == "shannon":
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = np.log(p) / np.log(base)
            # p*log(p) is 0 when p is 0.
            x_logp = p * logp
            x_logp[np.isnan(x_logp)] = 0.0

        return -np.sum(x_logp, axis=1)

    elif index == "simpson":
        return 1.0 - np.sum(p**2, axis=1)

    elif index == "invsimpson":
        sum_p2 = np.sum(p**2, axis=1)
        # Avoid division by zero
        out = np.empty_like(sum_p2)
        zero_mask = sum_p2 == 0
        out[zero_mask] = np.nan
        out[~zero_mask] = 1.0 / sum_p2[~zero_mask]
        return out

    elif index == "simpson.unb":
        # Unbiased Simpson
        # D = 1 - sum(x * (x-1)) / (N * (N-1))
        x_counts = (
            x_arr  # Assuming integer counts, but works with floats structurally too
        )
        N = totals
        with np.errstate(divide="ignore", invalid="ignore"):
            # sum(p*p) in unbiased form
            out = 1.0 - np.sum(x_counts * (x_counts - 1), axis=1) / (N * (N - 1))
        # Handle nan for N <= 1
        out = np.where(N <= 1, np.nan, out)
        return out

    else:
        raise ValueError(f"Unknown index {index}")


def specnumber(x: Union[np.ndarray, pd.DataFrame], margin: int = 1) -> np.ndarray:
    """
    Calculate the number of species (species richness).

    Parameters
    ----------
    x : array-like
        Community data matrix.
    margin : int, default 1
        1 = rows, 2 = columns.

    Returns
    -------
    np.ndarray
        Number of species present (count of non-zero entries).
    """
    x_arr = np.asarray(x, dtype=float)
    if margin == 2:
        x_arr = x_arr.T
    return np.sum(x_arr > 0, axis=1)


def specaccum(
    x: Union[np.ndarray, pd.DataFrame],
    method: str = "random",
    permutations: int = 100,
    rng: Union[np.random.Generator, int, None] = None,
) -> dict:
    """
    Species Accumulation Curves.

    Mimics `vegan::specaccum(method="random")`.

    Parameters
    ----------
    x : array-like
        Community data matrix (rows are sites, columns are species).
    method : str
        Currently only "random" method is implemented.
    permutations : int
        Number of random permutations for the "random" method.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        "sites": Array of site indices (1 to N)
        "richness": Mean accumulated species richness across permutations
        "sd": Standard deviation of accumulated richness
    """
    x_arr = np.asarray(x)
    n_sites, n_species = x_arr.shape

    if method != "random":
        raise ValueError("Only method='random' is supported right now.")

    accum_matrix = np.zeros((permutations, n_sites))

    rng = np.random.default_rng(rng)
    for p in range(permutations):
        # random ordering of sites
        perm = rng.permutation(n_sites)
        shuffled_x = x_arr[perm]

        # Binary occurrence
        occ = (shuffled_x > 0).astype(int)

        # Cumulative sum across sites
        cum_occ = np.cumsum(occ, axis=0)

        # For each step, count how many species have cumulative occurrence > 0
        richness = np.sum(cum_occ > 0, axis=1)
        accum_matrix[p, :] = richness

    mean_richness = np.mean(accum_matrix, axis=0)
    sd_richness = np.std(accum_matrix, axis=0, ddof=1)

    return {
        "sites": np.arange(1, n_sites + 1),
        "richness": mean_richness,
        "sd": sd_richness,
    }


from scipy.special import gammaln


def rarefy(x: Union[np.ndarray, pd.DataFrame], sample: int) -> np.ndarray:
    """
    Expected species richness in random subsamples of each site.

    Mimics `vegan::rarefy` (Hurlbert 1971).

    Parameters
    ----------
    x : array-like
        Community counts (sites x species).
    sample : int
        Number of individuals in the subsample.

    Returns
    -------
    np.ndarray
        Expected richness of each site. Sites with fewer individuals than
        ``sample`` give their observed richness, with a warning.
    """
    x_arr = np.asarray(x, dtype=float)
    if np.any(x_arr.sum(axis=1) < sample):
        warnings.warn(
            f"some sites have fewer than {sample} individuals; their observed"
            " richness is returned",
            stacklevel=2,
        )
    return _inclusion_probability(x_arr, sample).sum(axis=1)


def renyi(
    x: Union[np.ndarray, pd.DataFrame],
    scales: Union[list, np.ndarray] = (0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, np.inf),
    hill: bool = False,
) -> pd.DataFrame:
    """
    Renyi diversities, or Hill numbers.

    Mimics `vegan::renyi`.

    Parameters
    ----------
    x : array-like
        Community data matrix (sites x species).
    scales : sequence of float
        Orders. 0 gives log richness, 1 Shannon, 2 log inverse Simpson and
        infinity the Berger-Parker index.
    hill : bool, default False
        Return Hill numbers, the exponentials of the diversities.

    Returns
    -------
    pd.DataFrame
        Sites x scales. Empty sites have 0 diversity.
    """
    x_arr = np.asarray(x, dtype=float)
    scales = np.atleast_1d(np.asarray(scales, dtype=float))
    totals = x_arr.sum(axis=1, keepdims=True)
    p = np.divide(x_arr, totals, out=np.zeros_like(x_arr), where=totals > 0)
    present = p > 0
    log_p = np.log(p, out=np.full_like(p, -np.inf), where=present)

    out = np.zeros((len(x_arr), len(scales)))
    occupied = present.any(axis=1)
    logs, shares = log_p[occupied], p[occupied]
    largest = logs.max(axis=1, keepdims=True, initial=-np.inf)
    for j, a in enumerate(scales):
        if a == 0:
            value = np.log(np.sum(shares > 0, axis=1))
        elif a == 1:
            value = -np.sum(shares * np.where(shares > 0, logs, 0), axis=1)
        elif np.isinf(a):
            value = -largest[:, 0]
        else:
            # Relative to the largest share, so that high orders do not vanish
            relative = np.exp(a * (logs - largest)).sum(axis=1)
            value = (a * largest[:, 0] + np.log(relative)) / (1 - a)
        out[occupied, j] = value
    if hill:
        out = np.exp(out)
    columns = ["Inf" if np.isinf(a) else str(a) for a in scales]
    index = x.index if isinstance(x, pd.DataFrame) else None
    return pd.DataFrame(out, index=index, columns=columns)


from scipy.optimize import brentq


def fisher_alpha(x: Union[np.ndarray, pd.DataFrame], margin: int = 1) -> np.ndarray:
    """
    Fisher's log-series alpha.

    Mimics `vegan::fisher.alpha`.
    Estimates the parameter alpha in S = alpha * ln(1 + N/alpha).
    """
    x_arr = np.asarray(x, dtype=float)
    if margin == 2:
        x_arr = x_arr.T

    N = np.sum(x_arr, axis=1)
    # species richness S (number of non-zero entries)
    S = np.sum(x_arr > 0, axis=1)

    alphas = np.zeros(len(N))

    for i in range(len(N)):
        n_i = N[i]
        s_i = S[i]

        # Vegan returns NA if S == 0 or S == 1 or N <= S
        if s_i <= 1 or n_i <= s_i:
            alphas[i] = np.nan
            continue

        # Target function S - alpha * log(1 + N/alpha) = 0
        def f(a):
            return s_i - a * np.log(1.0 + n_i / a)

        # Bracketing
        # For lower bound, vegan uses 1e-4 or similar, we can use 1e-6
        # For upper bound, vegan uses N. S is max N, alpha can be larger than N for very diverse systems?
        # A simple large number is fine. Scipy's brentq requires f(a)*f(b) < 0
        low = 1e-8
        high = n_i

        while f(high) > 0 and high < 1e12:
            high *= 10

        try:
            alphas[i] = brentq(f, low, high)
        except ValueError:
            alphas[i] = np.nan

    return alphas


def specpool(x: Union[np.ndarray, pd.DataFrame]) -> pd.DataFrame:
    """
    Extrapolated species richness in a species pool.

    Mimics `vegan::specpool` by estimating the true species richness
    from community incidence frequencies. Computes Chao2 and Jackknife 1.

    Parameters
    ----------
    x : array-like
        Community data matrix (rows are sites, columns are species).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns "Species" (Observed), "chao", "jack1".
    """
    x_arr = np.asarray(x, dtype=float)

    # Binarize to incidence (presence/absence)
    inc = (x_arr > 0).astype(int)

    m = inc.shape[0]  # Number of sites
    if m == 0:
        return pd.DataFrame({"Species": [0], "chao": [np.nan], "jack1": [np.nan]})

    # Frequencies of each species across sites
    freqs = np.sum(inc, axis=0)

    S_obs = np.sum(freqs > 0)
    Q1 = np.sum(freqs == 1)
    Q2 = np.sum(freqs == 2)

    # Chao2
    if Q2 > 0:
        chao2 = S_obs + ((m - 1) / m) * (Q1**2) / (2 * Q2)
    else:
        chao2 = S_obs + ((m - 1) / m) * (Q1 * (Q1 - 1)) / 2

    # Jackknife 1
    jack1 = S_obs + Q1 * ((m - 1) / m)

    return pd.DataFrame({"Species": [S_obs], "chao": [chao2], "jack1": [jack1]})


def taxondive(
    x: Union[np.ndarray, pd.DataFrame], dis: Union[np.ndarray, pd.DataFrame]
) -> pd.DataFrame:
    """
    Taxonomic diversity and distinctness.

    Mimics `vegan::taxondive`. Computes taxonomic indices characterizing
    the community using a taxonomic or phylogenetic distance matrix.

    Parameters
    ----------
    x : array-like
        Community data matrix (rows are sites, columns are species).
    dis : array-like
        Square or condensed distance matrix indexing taxonomic distances
        among species.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns "Species" (Richness), "Delta", "Delta_star", "Delta_plus".
    """
    from scipy.spatial.distance import is_valid_y, squareform

    x_arr = np.asarray(x, dtype=float)
    dis_arr = np.asarray(dis, dtype=float)

    if dis_arr.ndim == 1 and is_valid_y(dis_arr):
        d_sq = squareform(dis_arr)
    else:
        d_sq = dis_arr

    n_sites, n_species = x_arr.shape
    if d_sq.shape[0] != n_species:
        raise ValueError(
            "Dimensions of taxonomic distance matrix must match number of species in community matrix."
        )

    res_S = np.zeros(n_sites)
    res_D = np.zeros(n_sites)
    res_Dstar = np.zeros(n_sites)
    res_Dplus = np.zeros(n_sites)

    for i in range(n_sites):
        w = x_arr[i]
        b = w > 0
        S = np.sum(b)
        res_S[i] = S

        if S < 2:
            res_D[i] = np.nan
            res_Dstar[i] = np.nan
            res_Dplus[i] = np.nan
            continue

        n = np.sum(w)

        # Submatrix of distances for present species
        d_sub = d_sq[np.ix_(b, b)]

        # Sum of distances for Delta+
        # Summing upper triangle
        sum_d_plus = np.sum(d_sub[np.triu_indices(S, k=1)])
        # Delta+ = mean taxonomic distance among presence/absence
        res_Dplus[i] = (2.0 * sum_d_plus) / (S * (S - 1))

        # Weighted distances
        # w_sub is weights of present species
        w_sub = w[b]

        # w_i w_j D_ij
        wd = np.outer(w_sub, w_sub) * d_sub
        sum_wd = np.sum(wd[np.triu_indices(S, k=1)])

        # Delta (Taxonomic Diversity)
        res_D[i] = (2.0 * sum_wd) / (n * (n - 1)) if n > 1 else 0

        # Delta* (Taxonomic Distinctness)
        # Denominator is sum of w_i w_j
        sum_w_cross = np.sum(np.outer(w_sub, w_sub)[np.triu_indices(S, k=1)])
        res_Dstar[i] = sum_wd / sum_w_cross if sum_w_cross > 0 else 0

    index_names = x.index if isinstance(x, pd.DataFrame) else None

    return pd.DataFrame(
        {
            "Species": res_S,
            "Delta": res_D,
            "Delta_star": res_Dstar,
            "Delta_plus": res_Dplus,
        },
        index=index_names,
    )


def rad_null(x: Union[np.ndarray, pd.DataFrame]) -> Union[np.ndarray, pd.DataFrame]:
    """
    Fits Broken Stick rank-abundance distributions.

    Mimics `vegan::radfit` (null model). Evaluates theoretically bounded
    null abundances across ranked species distributions natively for each plot.

    Parameters
    ----------
    x : array-like
        Community data matrix.

    Returns
    -------
    array-like
        Expected abundance array structured by decreasing rank.
    """
    x_arr = np.atleast_2d(np.asarray(x, dtype=float))
    out = np.zeros_like(x_arr)

    for i in range(x_arr.shape[0]):
        row = x_arr[i]
        b = row > 0
        S = np.sum(b)
        N = np.sum(row)

        if S > 0:
            ranks = np.arange(1, S + 1)
            # Broken stick expectation: E[r] = N / S * sum_{j=r}^S (1/j)
            inv_seq = 1.0 / ranks
            expectations = (N / S) * np.cumsum(inv_seq[::-1])[::-1]
            out[i, :S] = expectations

    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(
            out, index=x.index, columns=[f"Rank_{j+1}" for j in range(x.shape[1])]
        )

    return out


def rad_preempt(x: Union[np.ndarray, pd.DataFrame]) -> Union[np.ndarray, pd.DataFrame]:
    """
    Fit the niche preemption (geometric) rank-abundance model.

    Mimics `vegan::rad.preempt` with its default Poisson error: the abundance
    at rank r is ``J * alpha * (1 - alpha)**(r - 1)``, where J is the site
    total and alpha is estimated by maximum likelihood.

    Parameters
    ----------
    x : array-like
        Community data matrix, or the counts of one site.

    Returns
    -------
    array-like
        Fitted abundances by decreasing rank, one row per site, padded with
        zeros beyond the number of species of the site.
    """
    x_arr = np.atleast_2d(np.asarray(x, dtype=float))
    out = np.zeros_like(x_arr)

    for i, row in enumerate(x_arr):
        abundances = np.sort(row[row > 0])[::-1]
        S = len(abundances)
        if S == 0:
            continue
        if S == 1:
            out[i, 0] = abundances[0]
            continue
        steps = np.arange(S)
        J = abundances.sum()
        weighted_steps = np.sum(abundances * steps)

        def neg_loglik(logit):
            # log(alpha) and log(1 - alpha), stable for any logit
            log_a, log_b = -np.logaddexp(0, -logit), -np.logaddexp(0, logit)
            fitted_total = -J * np.expm1(S * log_b)
            return fitted_total - J * log_a - weighted_steps * log_b

        logit = minimize_scalar(
            neg_loglik, bounds=(-30, 30), method="bounded", options={"xatol": 1e-9}
        ).x
        alpha = 1 / (1 + np.exp(-logit))
        out[i, :S] = J * alpha * (1 - alpha) ** steps

    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(
            out, index=x.index, columns=[f"Rank_{j+1}" for j in range(x.shape[1])]
        )
    return out


def adipart(
    x: Union[np.ndarray, pd.DataFrame],
    index: str = "shannon",
    group: Union[np.ndarray, list, pd.Series] = None,
) -> dict:
    """
    Additive Diversity Partitioning.

    Mimics `vegan::adipart`. Partitions structurally variances explicitly
    generating local Alpha nested bounds offsetting strictly matching Gamma representations,
    mapping structurally linear Beta variances limits explicitly natively.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    index : str
        Diversity string mapped recursively ("shannon", "simpson").
    group : array-like
        Site categorical distributions identifying grouping clusters.

    Returns
    -------
    dict
        "alpha": Intra-class cluster mean structures.
        "beta": Dis-similarity representations mapping constraints.
        "gamma": Globally mapped variance limit structure bounds.
    """
    x_arr = np.asarray(x, dtype=float)
    if group is None:
        return {}

    g_arr = np.asarray(group)
    unique_groups = np.unique(g_arr)

    pooled_gamma = np.sum(x_arr, axis=0)

    # We must explicitly convert 1D array pool into [1, p] shape
    # to evaluate diversity across a 1-site pseudo pool safely natively
    gamma_val = np.asarray(diversity(pooled_gamma.reshape(1, -1), index=index)).item()

    group_alphas = []

    for g in unique_groups:
        idx = g_arr == g
        pooled_alpha = np.sum(x_arr[idx, :], axis=0).reshape(1, -1)
        a_val = np.asarray(diversity(pooled_alpha, index=index)).item()
        group_alphas.append(a_val)

    mean_alpha = np.mean(group_alphas)
    beta = gamma_val - mean_alpha

    return {"alpha": mean_alpha, "beta": beta, "gamma": gamma_val}


def multipart(
    x: Union[np.ndarray, pd.DataFrame],
    index: str = "shannon",
    group: Union[np.ndarray, list, pd.Series] = None,
) -> dict:
    """
    Multiplicative diversity partitioning.

    Mimics `vegan::multipart` for one grouping level. Diversities are Hill
    numbers (effective numbers of species), so beta is the effective number of
    distinct groups.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    index : str, default "shannon"
        "shannon" (vegan's ``scales = 1``), or "simpson" / "invsimpson"
        (vegan's ``scales = 2``).
    group : array-like
        Group of each site; sites are pooled within groups.

    Returns
    -------
    dict
        "alpha": mean diversity of the groups; "beta": gamma / alpha;
        "gamma": diversity of the pooled data. Empty if ``group`` is None.
    """
    if group is None:
        return {}
    if index not in ("shannon", "simpson", "invsimpson"):
        raise ValueError(
            f"index must be 'shannon', 'simpson' or 'invsimpson', got {index!r}"
        )
    x_arr = np.asarray(x, dtype=float)
    g_arr = np.asarray(group)

    def hill(pooled):
        if index == "shannon":
            return np.exp(diversity(pooled, index="shannon"))
        return diversity(pooled, index="invsimpson")

    pooled = np.array([x_arr[g_arr == g].sum(axis=0) for g in np.unique(g_arr)])
    alpha = float(np.mean(hill(pooled)))
    gamma = float(hill(x_arr.sum(axis=0, keepdims=True))[0])
    return {"alpha": alpha, "beta": gamma / alpha, "gamma": gamma}


from scipy.optimize import minimize_scalar


def rad_zipf(x: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
    """
    Fit the Zipf rank-abundance model.

    Mimics `vegan::rad.zipf` with its default Poisson error: the abundance at
    rank r is ``J * p1 * r**gamma``, fitted as a log-linear model.

    Parameters
    ----------
    x : array-like
        Counts of one site. A matrix is pooled over sites.

    Returns
    -------
    np.ndarray
        Fitted abundances by decreasing rank, one per species present.

    Raises
    ------
    RuntimeError
        If the iterative fit does not converge.
    """
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim > 1:
        x_arr = np.sum(x_arr, axis=0)
    y = np.sort(x_arr[x_arr > 0])[::-1]
    if len(y) < 3:
        return y  # two parameters fit up to two ranks exactly

    design = np.column_stack([np.ones(len(y)), np.log(np.arange(1, len(y) + 1))])
    mu = y.copy()
    # Iteratively reweighted least squares for a Poisson log-linear model
    for _ in range(100):
        root = np.sqrt(mu)
        response = np.log(mu) + (y - mu) / mu
        coef = np.linalg.lstsq(design * root[:, None], response * root, rcond=None)[0]
        new = np.exp(design @ coef)
        if np.allclose(new, mu, rtol=1e-10, atol=0):
            return new
        mu = new
    raise RuntimeError("rad_zipf did not converge")


def tsallis(
    x: Union[np.ndarray, pd.DataFrame],
    scales: Union[float, list] = 1.0,
    norm: bool = False,
) -> Union[np.ndarray, pd.Series, pd.DataFrame]:
    """
    Tsallis entropy.

    Mimics `vegan::tsallis`.

    Parameters
    ----------
    x : array-like
        Community data matrix (sites x species).
    scales : float or list of float, default 1.0
        Order q. 0 gives richness minus one, 1 Shannon and 2 Simpson.
    norm : bool, default False
        Divide by the maximum for the number of species of the site.

    Returns
    -------
    array-like
        One value per site for a single scale, otherwise sites x scales.
    """
    x_arr = np.asarray(x, dtype=float)
    is_df = isinstance(x, pd.DataFrame)

    totals = np.sum(x_arr, axis=1, keepdims=True)
    p = np.divide(x_arr, totals, out=np.zeros_like(x_arr), where=totals > 0)
    present = p > 0
    log_p = np.log(p, out=np.zeros_like(p), where=present)
    richness = present.sum(axis=1)

    scales_list = [scales] if np.isscalar(scales) else list(scales)
    out = np.zeros((x_arr.shape[0], len(scales_list)))

    with np.errstate(divide="ignore", invalid="ignore"):
        for k, q in enumerate(scales_list):
            if q == 1:
                out[:, k] = -np.sum(p * log_p, axis=1)
                maximum = np.log(richness)
            else:
                # Absent species must not count: 0 ** 0 is 1.
                powers = np.where(present, np.exp(q * log_p), 0.0)
                out[:, k] = (1.0 - np.sum(powers, axis=1)) / (q - 1.0)
                maximum = (richness ** (1.0 - q) - 1.0) / (1.0 - q)
            if norm:
                out[:, k] /= maximum

    if out.shape[1] == 1:
        return pd.Series(out[:, 0], index=x.index) if is_df else out[:, 0]
    if is_df:
        return pd.DataFrame(out, index=x.index, columns=[str(s) for s in scales_list])
    return out


def rrarefy(
    x: Union[np.ndarray, pd.DataFrame],
    sample: Union[int, np.ndarray],
    rng: Union[np.random.Generator, int, None] = None,
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Draw a random subsample of individuals from each site.

    Mimics `vegan::rrarefy`: sampling is without replacement.

    Parameters
    ----------
    x : array-like
        Community counts (sites x species).
    sample : int or array-like
        Number of individuals to draw, the same or one number for each site.
        Sites with fewer individuals are returned unchanged.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    array-like
        Counts, same type and labels as ``x``.
    """
    x_arr = np.asarray(x, dtype=float)
    if not np.all((x_arr >= 0) & (x_arr == np.floor(x_arr))):
        raise ValueError("rrarefy needs non-negative integer counts")
    counts = x_arr.astype(np.int64)
    size = np.broadcast_to(np.asarray(sample), len(counts))
    if np.any(size < 0):
        raise ValueError("sample must not be negative")
    rng = np.random.default_rng(rng)
    out = counts.copy()
    for i in np.flatnonzero(counts.sum(axis=1) > size):
        out[i] = rng.multivariate_hypergeometric(counts[i], size[i])
    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    return out


def estimateR(x: Union[np.ndarray, pd.DataFrame]) -> pd.DataFrame:
    """
    Extrapolated richness estimator.

    Mimics `vegan::estimateR`. Structurally computes explicitly missing
    Chao1 and ACE theoretical populations limits seamlessly relying strictly on
    singletons and doubletons dynamically mapped across spatial plots inherently.
    """
    x_arr = np.asarray(x, dtype=float)
    is_df = isinstance(x, pd.DataFrame)

    n_sites, n_species = x_arr.shape
    results = []

    for i in range(n_sites):
        row = x_arr[i]
        S_obs = np.sum(row > 0)
        f1 = np.sum(row == 1)
        f2 = np.sum(row == 2)

        # Bias-corrected Chao1, as in vegan
        S_chao1 = S_obs + f1 * (f1 - 1) / (2.0 * (f2 + 1))

        abund_thresh = 10
        abund_mask = row > abund_thresh
        rare_mask = (row > 0) & (row <= abund_thresh)

        S_abund = np.sum(abund_mask)
        S_rare = np.sum(rare_mask)
        N_rare = np.sum(row[rare_mask])

        if N_rare > 0:
            C_ace = 1.0 - f1 / N_rare
            f_counts = [np.sum(row == j) for j in range(1, abund_thresh + 1)]
            sum_f = sum(
                j * (j - 1) * f_counts[j - 1] for j in range(1, abund_thresh + 1)
            )

            if C_ace > 0 and N_rare > 1:
                gamma2 = max(
                    S_rare / C_ace * sum_f / (N_rare * (N_rare - 1)) - 1.0, 0.0
                )
                S_ace = S_abund + S_rare / C_ace + f1 / C_ace * gamma2
            else:
                S_ace = S_obs
        else:
            S_ace = S_obs

        results.append({"S.obs": S_obs, "S.chao1": S_chao1, "S.ACE": S_ace})

    df_out = (
        pd.DataFrame(results).T if not is_df else pd.DataFrame(results, index=x.index).T
    )
    # vegan typically returns sites as columns for estimateR!
    return df_out


def _lchoose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def _inclusion_probability(x: np.ndarray, sample: int) -> np.ndarray:
    if sample < 0:
        raise ValueError(f"sample must not be negative, got {sample}")
    total = x.sum(axis=1, keepdims=True)
    others = total - x
    # Absence is possible only if the other species can fill the subsample
    possible = others >= sample
    with np.errstate(invalid="ignore"):
        log_absent = _lchoose(others, sample) - _lchoose(total, sample)
    absent = np.exp(log_absent, out=np.zeros_like(x), where=possible)
    return np.where(x > 0, 1 - absent, 0.0)


def drarefy(
    x: Union[np.ndarray, pd.DataFrame], sample: int
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Probability that each species occurs in a random subsample of its site.

    Mimics `vegan::drarefy`.

    Parameters
    ----------
    x : array-like
        Community counts (sites x species).
    sample : int
        Number of individuals in the subsample.

    Returns
    -------
    array-like
        Probabilities, same type and labels as ``x``.
    """
    out = _inclusion_probability(np.asarray(x, dtype=float), sample)
    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    return out


def _accumulate(x, permutations, rng, statistic, columns) -> dict:
    """Average a statistic of pooled sites over random orders of the sites."""
    x_arr = np.asarray(x, dtype=float)
    rng = np.random.default_rng(rng)
    results = np.stack(
        [statistic(x_arr[rng.permutation(len(x_arr))]) for _ in range(permutations)]
    )
    sites = np.arange(1, len(x_arr) + 1)
    mean = pd.DataFrame(results.mean(axis=0), index=sites, columns=columns)
    return {"sites": sites, "mean": mean, "results": results}


def renyiaccum(
    x: Union[np.ndarray, pd.DataFrame],
    permutations: int = 100,
    scales: Union[float, list] = (0, 1, 2, 4, 8, np.inf),
    rng: Union[np.random.Generator, int, None] = None,
) -> dict:
    """
    Accumulation of Renyi diversity as sites are pooled in random order.

    Mimics `vegan::renyiaccum`.

    Parameters
    ----------
    x : array-like
        Community data matrix (sites x species).
    permutations : int, default 100
        Number of random orders.
    scales : float or sequence of float
        Orders of diversity, see :func:`renyi`.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        "sites": number of pooled sites; "mean": DataFrame of mean diversities
        (sites x scales); "results": array (permutations x sites x scales).
    """
    scales = [scales] if np.isscalar(scales) else list(scales)

    def statistic(ordered):
        return renyi(np.cumsum(ordered, axis=0), scales=scales).to_numpy()

    return _accumulate(x, permutations, rng, statistic, [str(s) for s in scales])


def tsallisaccum(
    x: Union[np.ndarray, pd.DataFrame],
    permutations: int = 100,
    scales: Union[float, list] = (0, 1, 2),
    norm: bool = False,
    rng: Union[np.random.Generator, int, None] = None,
) -> dict:
    """
    Accumulation of Tsallis diversity as sites are pooled in random order.

    Mimics `vegan::tsallisaccum`.

    Parameters
    ----------
    x : array-like
        Community data matrix (sites x species).
    permutations : int, default 100
        Number of random orders.
    scales : float or sequence of float
        Orders of diversity, see :func:`tsallis`.
    norm : bool, default False
        Divide by the maximum possible for the number of species.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        Same format as :func:`renyiaccum`.
    """
    scales = [scales] if np.isscalar(scales) else list(scales)

    def statistic(ordered):
        pooled = np.cumsum(ordered, axis=0)
        values = np.asarray(tsallis(pooled, scales=scales, norm=norm))
        return values.reshape(len(ordered), len(scales))

    return _accumulate(x, permutations, rng, statistic, [str(s) for s in scales])


def poolaccum(
    x: Union[np.ndarray, pd.DataFrame],
    permutations: int = 100,
    rng: Union[np.random.Generator, int, None] = None,
) -> dict:
    """
    Accumulation of extrapolated richness as sites are pooled in random order.

    Mimics `vegan::poolaccum`.

    Parameters
    ----------
    x : array-like
        Community data matrix (sites x species).
    permutations : int, default 100
        Number of random orders.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        Same format as :func:`renyiaccum`. Columns are the observed richness
        "S" and the estimators "chao", "jack1", "jack2" and "boot".
    """

    def statistic(ordered):
        n = np.arange(1, len(ordered) + 1)
        freq = np.cumsum(ordered > 0, axis=0)
        richness = np.sum(freq > 0, axis=1)
        f1, f2 = np.sum(freq == 1, axis=1), np.sum(freq == 2, axis=1)
        chao = np.where(f2 > 0, f1**2 / (2 * np.maximum(f2, 1)), f1 * (f1 - 1) / 2)
        missed = np.where(freq > 0, 1 - freq / n[:, None], 0) ** n[:, None]
        out = np.column_stack(
            [
                richness,
                richness + (n - 1) / n * chao,
                richness + f1 * (n - 1) / n,
                richness
                + f1 * (2 * n - 3) / n
                - f2 * (n - 2) ** 2 / (n * np.maximum(n - 1, 1)),
                richness + missed.sum(axis=1),
            ]
        )
        out[0] = richness[0]  # nothing to extrapolate from a single site
        return out

    columns = ["S", "chao", "jack1", "jack2", "boot"]
    return _accumulate(x, permutations, rng, statistic, columns)


def radfit(x: Union[np.ndarray, pd.DataFrame]) -> dict:
    """
    Fit rank-abundance models to pooled counts.

    Mimics `vegan::radfit` for the null, preemption and Zipf models.

    Parameters
    ----------
    x : array-like
        Counts of one site. A matrix is pooled over sites.

    Returns
    -------
    dict
        "models": fitted abundances, one row per rank and column per model;
        "RSS": residual sum of squares of each model; "observed": abundances
        by decreasing rank. Plot the result with :func:`plot_rad`.
    """
    x_arr = np.asarray(x, dtype=float)
    pooled = np.sum(x_arr, axis=0) if x_arr.ndim == 2 else x_arr
    observed = np.sort(pooled[pooled > 0])[::-1]

    models = pd.DataFrame(
        {
            "Null": np.atleast_2d(rad_null(observed))[0],
            "Preempt": rad_preempt(observed)[0],
            "Zipf": rad_zipf(observed),
        },
        index=np.arange(1, len(observed) + 1),
    )
    rss = models.sub(observed, axis=0).pow(2).sum().to_frame("RSS")
    return {"models": models, "RSS": rss, "observed": observed}

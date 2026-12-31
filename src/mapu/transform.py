import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from typing import Optional, Union
from mapu._result import Result

# Margin used by vegan when none is given: 1 = sites, 2 = species.
_DEFAULT_MARGIN = {"max": 2, "freq": 2, "range": 2, "standardize": 2}


def decostand(
    x: Union[np.ndarray, pd.DataFrame],
    method: str,
    margin: Optional[int] = None,
    logbase: float = 2.0,
    pseudocount: float = 0.0,
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Standardization methods for community ecology.

    Mimics `vegan::decostand`, except for its "alr" method.

    Parameters
    ----------
    x : array-like
        Community data matrix (sites x species).
    method : str
        - "total": divide by the margin total.
        - "max": divide by the margin maximum.
        - "freq": divide by the total and multiply by the number of non-zero
          items, so that these average one.
        - "normalize": make the sum of squares one.
        - "range": rescale to 0-1; constant margins become 0.
        - "rank", "rrank": increasing ranks of non-zero items, with averages
          for ties; "rrank" divides them by their maximum.
        - "standardize": zero mean and unit variance.
        - "pa": presence/absence.
        - "chi.square": chi-square standardization.
        - "hellinger": square root of "total".
        - "log": ``log(x) + 1`` for positive values, zeros are kept.
        - "clr": centred log ratio; needs positive data.
        - "rclr": robust clr, which leaves zeros as zeros.
    margin : int, optional
        1 = rows (sites), 2 = columns (species). As in vegan, the default
        depends on the method: 2 for "max", "freq", "range" and "standardize",
        otherwise 1.
    logbase : float, default 2.0
        Logarithm base for "log".
    pseudocount : float, default 0
        Added to the data by "clr".

    Returns
    -------
    array-like
        Transformed data, same type and labels as ``x``. Empty or constant
        margins become 0 (vegan gives NaN for constant ones in "standardize").

    Raises
    ------
    ValueError
        If the method or margin is unknown, or data are not valid for it.
    """
    x_arr = np.asarray(x, dtype=float)
    if margin is None:
        margin = _DEFAULT_MARGIN.get(method, 1)
    if margin not in (1, 2):
        raise ValueError(f"margin must be 1 or 2, got {margin!r}")
    if margin == 2:
        x_arr = x_arr.T

    def divide(values, by):
        return np.divide(values, by, out=np.zeros_like(x_arr), where=by != 0)

    totals = x_arr.sum(axis=1, keepdims=True)
    present = x_arr > 0
    if method in ("hellinger", "log", "rank", "rrank", "rclr") and np.any(x_arr < 0):
        raise ValueError(f"method {method!r} needs non-negative data")

    if method == "total":
        out = divide(x_arr, totals)
    elif method == "max":
        out = divide(x_arr, x_arr.max(axis=1, keepdims=True))
    elif method == "freq":
        out = divide(x_arr, totals) * present.sum(axis=1, keepdims=True)
    elif method == "normalize":
        out = divide(x_arr, np.sqrt(np.sum(x_arr**2, axis=1, keepdims=True)))
    elif method == "range":
        low = x_arr.min(axis=1, keepdims=True)
        out = divide(x_arr - low, x_arr.max(axis=1, keepdims=True) - low)
    elif method in ("rank", "rrank"):
        # Zeros take the lowest ranks; removing them leaves ranks from 1.
        zeros = np.sum(~present, axis=1, keepdims=True)
        out = np.where(present, rankdata(x_arr, axis=1) - zeros, 0.0)
        if method == "rrank":
            out = divide(out, out.max(axis=1, keepdims=True))
    elif method == "standardize":
        centred = x_arr - x_arr.mean(axis=1, keepdims=True)
        sd = x_arr.std(axis=1, ddof=1, keepdims=True)
        constant = np.ptp(x_arr, axis=1, keepdims=True) == 0
        out = divide(centred, np.where(constant, 0, sd))
    elif method == "pa":
        out = present.astype(float)
    elif method == "chi.square":
        species = np.sqrt(x_arr.sum(axis=0, keepdims=True))
        out = divide(x_arr, totals * species) * np.sqrt(x_arr.sum())
    elif method == "hellinger":
        out = np.sqrt(divide(x_arr, totals))
    elif method == "log":
        logs = np.log(x_arr, out=np.zeros_like(x_arr), where=present)
        out = np.where(present, logs / np.log(logbase) + 1, 0.0)
    elif method == "clr":
        shifted = x_arr + pseudocount
        if np.any(shifted <= 0):
            raise ValueError("method 'clr' needs positive data; use a pseudocount")
        logs = np.log(shifted)
        out = logs - logs.mean(axis=1, keepdims=True)
    elif method == "rclr":
        logs = np.log(x_arr, out=np.zeros_like(x_arr), where=present)
        count = np.maximum(present.sum(axis=1, keepdims=True), 1)
        out = np.where(present, logs - logs.sum(axis=1, keepdims=True) / count, 0.0)
    else:
        raise ValueError(f"Unknown decostand method: {method!r}")

    if margin == 2:
        out = out.T
    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    return out


def wisconsin(x: Union[np.ndarray, pd.DataFrame]) -> Union[np.ndarray, pd.DataFrame]:
    """
    Wisconsin double standardization.

    Mimics `vegan::wisconsin`.
    Divides species by their maxima, and sites by their totals.

    Parameters
    ----------
    x : array-like
        Community data matrix.

    Returns
    -------
    Transformed array or DataFrame.
    """
    is_df = isinstance(x, pd.DataFrame)
    x_arr = np.asarray(x, dtype=float)

    # 1. Species divided by maxima
    max_vals = np.max(x_arr, axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        step1 = np.where(max_vals == 0, 0, x_arr / max_vals)

    # 2. Sites divided by totals
    totals = np.sum(step1, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(totals == 0, 0, step1 / totals)

    if is_df:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    return out


def beals(
    x: Union[np.ndarray, pd.DataFrame], include: bool = True
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Beals smoothing: estimated probability of occurrence of each species.

    Mimics `vegan::beals` with ``type = 0`` (presence/absence).

    Parameters
    ----------
    x : array-like
        Community data matrix (sites x species).
    include : bool, default True
        Include the target species when averaging its conditional
        probabilities (Beals 1984). ``False`` leaves it out.

    Returns
    -------
    array-like
        Probabilities, same type and labels as ``x``. Sites with no species
        to average over get 0.
    """
    presence = (np.asarray(x, dtype=float) > 0).astype(float)
    richness = np.sum(presence, axis=1, keepdims=True)
    occurrences = np.sum(presence, axis=0)
    joint = presence.T @ presence

    # conditional[k, j]: probability of species j where species k occurs
    with np.errstate(divide="ignore", invalid="ignore"):
        conditional = np.where(
            occurrences[:, None] > 0, joint / occurrences[:, None], 0.0
        )
    total = presence @ conditional
    count = np.broadcast_to(richness, total.shape)
    if not include:
        # A present species contributes P(j | j) = 1 to its own total.
        total = total - presence
        count = count - presence

    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(count > 0, total / count, 0.0)

    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    return out


def dispweight(
    x: Union[np.ndarray, pd.DataFrame],
    groups: Union[np.ndarray, list, pd.Series, None] = None,
    nsimul: int = 999,
    plimit: float = 0.05,
    rng: Union[np.random.Generator, int, None] = None,
) -> dict:
    """
    Dispersion weighting of species counts.

    Mimics `vegan::dispweight`. Each species is divided by its index of
    dispersion (variance / mean within groups), but only when it is
    significantly overdispersed. Significance is found by distributing the
    individuals of each species at random among the sites of a group.

    Parameters
    ----------
    x : array-like
        Community counts (sites x species); must be non-negative integers.
    groups : array-like, optional
        Group of each site. By default all sites form one group.
    nsimul : int, default 999
        Number of simulations.
    plimit : float, default 0.05
        Species with a p-value above this limit are not weighted.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        "x": weighted data; "D": index of dispersion; "p": p-values;
        "weights": multipliers applied to each species.

    Raises
    ------
    ValueError
        If data are not counts or ``groups`` has the wrong length.

    Notes
    -----
    Simulations equal to the observed statistic count as at least as extreme.
    vegan 2.6-10 intends the same but misses some because of rounding, so it
    can weight very rare species (total of 1 or 2) that are not significant.
    """
    x_arr = np.asarray(x, dtype=float)
    if np.any(x_arr < 0) or np.any(x_arr != np.floor(x_arr)):
        raise ValueError("dispweight needs non-negative integer counts")
    n_sites, n_species = x_arr.shape
    groups = np.zeros(n_sites, dtype=int) if groups is None else np.asarray(groups)
    if len(groups) != n_sites:
        raise ValueError(f"groups has length {len(groups)}, expected {n_sites}")
    rng = np.random.default_rng(rng)

    chisq = np.zeros(n_species)
    simulated = np.zeros((nsimul, n_species))
    df = np.zeros(n_species)
    for group in np.unique(groups):
        counts = x_arr[groups == group]
        size = len(counts)
        for j in np.flatnonzero(counts.sum(axis=0)):
            total = counts[:, j].sum()
            mean = total / size
            chisq[j] += np.sum((counts[:, j] - mean) ** 2) / mean
            draws = rng.multinomial(int(total), np.full(size, 1 / size), nsimul)
            simulated[:, j] += np.sum((draws - mean) ** 2, axis=1) / mean
            df[j] += size - 1

    eps = np.sqrt(np.finfo(float).eps)
    p = (np.sum(simulated >= chisq - eps, axis=0) + 1) / (nsimul + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        D = chisq / df
        weights = np.where((p <= plimit) & (D > 0), 1 / D, 1.0)
    out = x_arr * weights

    if isinstance(x, pd.DataFrame):
        out = pd.DataFrame(out, index=x.index, columns=x.columns)
        D, p, weights = (pd.Series(v, index=x.columns) for v in (D, p, weights))
    return Result({"x": out, "D": D, "p": p, "weights": weights})


def coverscale(
    x: Union[np.ndarray, pd.DataFrame], scale: str = "braun.blanquet"
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Convert percentage cover to the classes of a cover scale.

    Mimics `vegan::coverscale` with ``character = FALSE``: classes are returned
    as integers, not as the symbols used in printed tables.

    Parameters
    ----------
    x : array-like
        Percentage cover, from 0 to 100.
    scale : str, default "braun.blanquet"
        "braun.blanquet", "domin", "hult" (Hult-Sernander) or "hill". Case is
        ignored.

    Returns
    -------
    array-like
        Integer classes, same type and labels as ``x``; 0 means absent.

    Raises
    ------
    ValueError
        If ``scale`` is unknown or cover is outside 0-100.
    """
    # Lower limit of each class; a value on a limit belongs to the upper class.
    limits = {
        "braun.blanquet": [0, 0.1, 1, 5, 25, 50, 75],
        "domin": [0, 0.01, 0.1, 1, 5, 10, 25, 33, 50, 75, 90],
        "hult": [0, 100 / 16, 100 / 8, 25, 50],
        "hill": [0, 2, 5, 10, 20],
    }
    key = str(scale).lower()
    if key not in limits:
        raise ValueError(f"scale must be one of {sorted(limits)}, got {scale!r}")
    x_arr = np.asarray(x, dtype=float)
    if not np.all((x_arr >= 0) & (x_arr <= 100)):
        raise ValueError("cover must be between 0 and 100, without missing values")

    out = np.where(x_arr > 0, np.digitize(x_arr, limits[key]), 0)
    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    return out


def _abbreviate(name: str, length: int) -> str:
    """Shorten a word like R's ``abbreviate``.

    Drops lower case vowels, then other lower case letters, then anything,
    always from the end and never the first character.
    """
    rules = (
        lambda c: c in "aeiou",
        lambda c: c.islower(),
        lambda c: True,
    )
    chars = list(name)
    for droppable in rules:
        for i in range(len(chars) - 1, 0, -1):
            if len(chars) <= length:
                return "".join(chars)
            if droppable(chars[i]):
                del chars[i]
    return "".join(chars)


def make_cepnames(
    names: Union[list, np.ndarray, pd.Series], seconditem: bool = False
) -> list:
    """
    Abbreviate species names to eight characters.

    Mimics `vegan::make.cepnames` of vegan 2.6: joins the first four letters of
    the first and last words, as in Cornell Ecology Programs.

    Parameters
    ----------
    names : sequence of str
        Species names.
    seconditem : bool, default False
        Use the second word instead of the last one, for example to skip the
        names of subspecies.

    Returns
    -------
    list of str
        Unique names. Repeated ones get a suffix: ".1", ".2" and so on.
        Long single words that differ only at the end may be shortened
        differently from vegan.
    """
    short = []
    for name in names:
        name = str(name).replace("-", "")
        words = re.sub(r"[^\w.]|_", ".", name)
        if not re.match(r"[^\W\d_]|\.(?!\d)", name):
            words = "X" + words  # what R does to make a valid name
        words = re.sub(r"\.\.+", ".", words).rstrip(".").split(".")
        if len(words) > 1:
            words = [w[:4] for w in words]
            short.append(words[0] + words[1 if seconditem else -1])
        else:
            short.append(words[0])

    # Different words must stay different: allow longer ones if needed
    distinct = list(dict.fromkeys(short))
    lengths = dict.fromkeys(distinct, 8)
    while True:
        abbreviated = {w: _abbreviate(w, lengths[w]) for w in distinct}
        seen, repeated = set(), []
        for word, value in abbreviated.items():
            if value in seen:
                repeated.append(word)
            seen.add(value)
        if not repeated:
            break
        for word in repeated:
            lengths[word] += 1

    out, used, suffix = [], set(), {}
    taken = set(abbreviated.values())
    for word in short:
        name = abbreviated[word]
        if name in used:
            number = suffix.get(name, 1)
            while f"{name}.{number}" in taken:
                number += 1
            suffix[name] = number + 1
            name = f"{name}.{number}"
        used.add(name)
        taken.add(name)
        out.append(name)
    return out

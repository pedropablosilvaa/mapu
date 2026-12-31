"""Significance tests, summaries and model building for constrained ordination."""

from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

from mapu._design import ModelTerms, model_terms
from mapu._permute import Permutations, Rng, p_value, permutation_matrix
from mapu.mds import _point_stress
from mapu.ordination import (
    _basis,
    _gower,
    _Table,
    _adjusted_dissimilarity,
    _terms,
    capscale,
    cca,
    dbrda,
    rda,
)
from mapu.vegdist import vegdist
from mapu._result import Result

_COLUMN = {"cca": "ChiSquare", "rda": "Variance"}
_AXIS_NAMES = {
    "rda": ("RDA", "PC"),
    "cca": ("CCA", "CA"),
    "capscale": ("CAP", "MDS"),
    "dbrda": ("dbRDA", "MDS"),
}


class _Fit:
    """
    Data of a model, ready for permutation tests.

    The response is kept as a factor ``f`` with the sign of each column, so
    that ``(f * sign) @ f.T`` are its cross-products. Sums of squares explained
    by an orthonormal basis ``q`` are then ``sum(sign * (q.T @ f) ** 2)`` both
    for tables and for dissimilarities.
    """

    def __init__(self, model: dict):
        if "_fit" not in model:
            raise ValueError("model must be the result of rda, cca, capscale or dbrda")
        fit = model["_fit"]
        self.method = model["method"]
        self.root = np.sqrt(fit["row_w"])
        self.weights = fit["row_w"] / fit["row_w"].sum()
        self.weighted = self.method == "cca"
        if "gower" in fit:
            eig, u = np.linalg.eigh(fit["gower"])
            keep = np.abs(eig) > 1e-14 * np.abs(eig).max(initial=0)
            self.sign = np.sign(eig[keep])
            self.f = u[:, keep] * np.sqrt(np.abs(eig[keep]))
        else:
            self.f = fit["y"]
            if self.f.shape[1] > self.f.shape[0]:
                u, d, _ = np.linalg.svd(self.f, full_matrices=False)
                self.f = u * d
            self.sign = np.ones(self.f.shape[1])
        self.n = len(self.f)
        self.constraints: Optional[ModelTerms] = fit["constraints"]
        self.conditions: Optional[ModelTerms] = fit["conditions"]
        self.z = np.empty((self.n, 0))
        if self.conditions is not None:
            self.z = _basis(self.predictors(self.conditions.values))

    def predictors(self, x: np.ndarray) -> np.ndarray:
        """Centre columns by the weights and apply them, also in stacks."""
        centre = np.tensordot(self.weights, x, (0, -2))[..., None, :]
        return (x - centre) * self.root[:, None]

    def explained(self, q: np.ndarray) -> np.ndarray:
        """Sum of squares for each column of a basis, also in stacks."""
        return ((np.swapaxes(q, -1, -2) @ self.f) ** 2) @ self.sign

    @property
    def total(self) -> float:
        return float(np.sum(self.f**2 @ self.sign))


def _independent(x: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Columns that are not a combination of earlier ones, like R's qr()."""
    q, kept = np.empty((len(x), 0)), []
    for j, column in enumerate(x.T):
        for _ in range(2):  # the second pass removes rounding error
            column = column - q @ (q.T @ column)
        norm = np.linalg.norm(column)
        if norm > 1e-7 * size[j]:
            q = np.column_stack([q, column / norm])
            kept.append(j)
    return np.array(kept, dtype=int)


class _Test:
    """Sequential sums of squares of groups of columns, observed or permuted."""

    def __init__(self, fit: _Fit, groups: list, z: Optional[np.ndarray] = None):
        self.fit = fit
        self.z = fit.z if z is None else _basis(np.hstack([fit.z, z]))
        columns = np.concatenate([np.asarray(g, dtype=int) for g in groups])
        owner = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
        x = fit.constraints.values[:, columns]
        kept = self._independent(x, self.z)
        self.x = x[:, kept]
        # Permuted columns can differ from the extra conditions z, even if the
        # observed ones do not
        self.x_permuted = x[:, self._independent(x, fit.z)]
        self.df = np.bincount(owner[kept], minlength=len(groups))
        self.stops = np.cumsum(self.df)
        self.df_residual = fit.n - 1 - self.z.shape[1] - len(kept)
        self.q = self._bases(self.x)

    def _independent(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        x = self.fit.predictors(x)
        return _independent(x - z @ (z.T @ x), np.linalg.norm(x, axis=0))

    def _bases(self, x: np.ndarray) -> np.ndarray:
        x = self.fit.predictors(x)
        return np.linalg.qr(x - self.z @ (self.z.T @ x))[0]

    def _sums(self, scores: np.ndarray, sign: np.ndarray, first: bool) -> tuple:
        """From basis x data products to sums of squares by group and overall."""
        by_column = scores**2 @ sign
        cumulative = np.cumsum(by_column, axis=-1)
        cumulative = np.concatenate(
            [np.zeros_like(cumulative[..., :1]), cumulative], axis=-1
        )
        overall = cumulative[..., -1]
        if first:
            products = (scores * sign) @ np.swapaxes(scores, -1, -2)
            return np.linalg.eigvalsh(products)[..., -1:], overall
        bounds = np.concatenate([[0], self.stops])
        return np.diff(cumulative[..., bounds], axis=-1), overall

    def observed(self, first: bool = False) -> tuple:
        """Sum of squares of each group, and the residual one."""
        fit = self.fit
        sums, overall = self._sums(self.q.T @ fit.f, fit.sign, first)
        conditioned = fit.explained(self.z).sum()
        return sums, fit.total - conditioned - overall

    def permuted(
        self, orders: np.ndarray, model: str = "reduced", first: bool = False
    ) -> tuple:
        """The same as :meth:`observed`, with one row per permutation."""
        fit, z = self.fit, self.z
        f = fit.f
        if model != "direct":
            f = f - z @ (z.T @ f)
        if model == "full":
            f = f - self.q @ (self.q.T @ f)
        total = float(np.sum(f**2 @ fit.sign))
        n, r = f.shape
        m = self.x_permuted.shape[1]
        block = max(1, 4_000_000 // (n * max(m, 1) + m * r + 1))
        sums, residual = [], []
        for start in range(0, len(orders), block):
            # Moving the predictors backwards equals moving the data forwards
            back = np.argsort(orders[start : start + block], axis=1)
            if fit.weighted:
                # Weights and conditions belong to the data and move with them
                q, left = self._bases(self.x_permuted[back]), f - z @ (z.T @ f)
                available = np.sum(left**2)
            else:
                q, left = self.q[back], f
                available = total - np.sum(
                    (np.swapaxes(z[back], 1, 2) @ f) ** 2 @ fit.sign, axis=1
                )
            part, overall = self._sums(np.swapaxes(q, 1, 2) @ left, fit.sign, first)
            sums.append(part)
            residual.append(available - overall)
        if not sums:
            return np.empty((0, 1 if first else len(self.df))), np.empty(0)
        return np.concatenate(sums), np.concatenate(residual)

    def f_test(self, orders: np.ndarray, model: str = "reduced", first=False) -> tuple:
        """Sums of squares, residual sum, F, and F of each permutation."""
        df = np.ones(1) if first else self.df
        with np.errstate(divide="ignore", invalid="ignore"):
            sums, residual = self.observed(first)
            f = sums / df / (residual / self.df_residual)
            part, left = self.permuted(orders, model, first)
            f_perm = part / df / (left[:, None] / self.df_residual)
        return sums, residual, f, f_perm


def _constrained(model: dict) -> dict:
    if not model.get("CCA") or model["CCA"]["rank"] == 0:
        raise ValueError("model has no constraints, or they explain nothing")
    return model["CCA"]


def anova_cca(
    model: dict,
    permutations: Permutations = 999,
    by: Optional[str] = None,
    permute: str = "reduced",
    strata: Optional[np.ndarray] = None,
    cutoff: float = 1.0,
    rng: Rng = None,
) -> pd.DataFrame:
    """
    Permutation tests for constrained ordination.

    Mimics `vegan::anova.cca` for the results of :func:`rda`, :func:`cca`,
    :func:`capscale` and :func:`dbrda`.

    Parameters
    ----------
    model : dict
        Result of one of those functions, with constraints.
    permutations : int or array-like, default 999
        Number of permutations, or a matrix with one permutation of the sites
        (counted from 0) per row.
    by : {None, "terms", "margin", "axis", "onedf"}
        What to test: all constraints together, each term after the previous
        ones, each term after all others, each axis, or each contrast after the
        previous ones. Use :func:`model_terms` for interactions; "margin" skips
        the main effects that are part of one.
    permute : {"reduced", "direct", "full"}
        Permute the data after removing the conditions, the data as they are,
        or the residuals of the full model. It is vegan's ``model``.
    strata : array-like, optional
        Groups within which sites are permuted.
    cutoff : float, default 1
        With ``by="axis"``, stop after the first p-value that reaches it.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    pd.DataFrame
        One row per effect and one for the residuals. Columns are "Df", the
        inertia ("Variance", "ChiSquare" or "SumOfSqs"), "F" and "Pr(>F)". F
        and p-value are NaN if no residual degrees of freedom are left.

    Raises
    ------
    ValueError
        If the model has no constraints or an option is unknown.

    Notes
    -----
    Results equal those of vegan 2.6-10. The exception is the last axis of a
    :func:`cca`, whose p-value was always close to 1 in that version because of
    an error in its degrees of freedom.
    """
    if by not in (None, "terms", "margin", "axis", "onedf"):
        raise ValueError(f"unknown value of by: {by!r}")
    if permute not in ("reduced", "direct", "full"):
        raise ValueError(f"unknown value of permute: {permute!r}")
    constrained = _constrained(model)
    fit = _Fit(model)
    orders = permutation_matrix(permutations, fit.n, strata, rng)
    terms = fit.constraints
    columns = np.arange(len(terms.names))

    if by == "axis":
        return _test_axes(model, fit, orders, permute, cutoff)
    if by == "margin":
        rows = []
        for term in terms.marginal():
            last = terms.assign == terms.labels.index(term)
            test = _Test(fit, [columns[~last], columns[last]])
            sums, residual, f, f_perm = test.f_test(orders, permute)
            rows.append((term, test.df[1], sums[1], f[1], p_value(f_perm[:, 1], f[1])))
    else:
        groups, labels = {
            None: ([columns], ["Model"]),
            "terms": (
                [columns[terms.assign == i] for i in range(len(terms.labels))],
                terms.labels,
            ),
            "onedf": ([[c] for c in columns], terms.names),
        }[by]
        test = _Test(fit, groups)
        sums, residual, f, f_perm = test.f_test(orders, permute)
        rows = list(zip(labels, test.df, sums, f, p_value(f_perm, f)))
    # Terms explained by earlier ones have nothing to test
    rows = [row for row in rows if row[1] > 0]
    return _anova_table(rows, test.df_residual, residual, _inertia_name(model))


def _inertia_name(model: dict) -> str:
    if model["method"] in _COLUMN:
        return _COLUMN[model["method"]]
    return "Variance" if model.get("averaged") else "SumOfSqs"


def _anova_table(rows: list, df_residual: int, residual: float, name: str):
    if df_residual <= 0:
        rows = [(label, df, ss, np.nan, np.nan) for label, df, ss, _, _ in rows]
    rows = rows + [("Residual", df_residual, float(residual), np.nan, np.nan)]
    labels, *values = zip(*rows)
    table = pd.DataFrame(
        dict(zip(["Df", name, "F", "Pr(>F)"], values)), index=list(labels)
    )
    return table.astype({"Df": int})


def _test_axes(model, fit, orders, permute, cutoff) -> pd.DataFrame:
    """Test each axis after making the previous ones conditions."""
    eig, axes = model["CCA"]["eigenvalues"], model["CCA"]["u"]
    if np.any(eig < 0):
        raise ValueError(
            "by='axis' cannot be used if constraints have negative eigenvalues"
        )
    everything = [np.arange(len(fit.constraints.names))]
    full = _Test(fit, everything)
    _, residual = full.observed()
    df_residual = fit.n - 1 - fit.z.shape[1] - len(eig)
    rows, p = [], 0.0
    for i, value in enumerate(eig):
        p_axis = np.nan
        if p < cutoff:
            test = _Test(fit, everything, axes[:, :i] * fit.root[:, None])
            _, _, f, f_perm = test.f_test(orders, permute, first=True)
            # A later axis cannot be more significant than an earlier one
            p = p_axis = max(p, float(np.ravel(p_value(f_perm, f))[0]))
        rows.append(
            (
                f"{_AXIS_NAMES[model['method']][0]}{i + 1}",
                1,
                value,
                value / (residual / df_residual) if df_residual > 0 else np.nan,
                p_axis,
            )
        )
    return _anova_table(rows, df_residual, residual, _inertia_name(model))


def anova_rda(
    x: Union[np.ndarray, pd.DataFrame],
    Y: _Table,
    permutations: Permutations = 999,
    Z: Optional[_Table] = None,
    rng: Rng = None,
) -> dict:
    """
    Permutation test for all constraints of a redundancy analysis.

    A shortcut to :func:`anova_cca` with :func:`rda`, which can also test
    separate terms and axes and other methods.

    Parameters
    ----------
    x : array-like
        Community data matrix.
    Y, Z : array-like
        Constraints and conditions, see :func:`rda`.
    permutations : int or array-like, default 999
        Number of permutations, or a matrix with one per row. With conditions,
        residuals are permuted.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        "statistic", also as "F": pseudo-F; "p_value"; "permutations"; "df_model" and "df_res": degrees of freedom.
        F and the p-value are NaN if there are no degrees of freedom left.
    """
    fit = _Fit(rda(x, Y, Z))
    test = _Test(fit, [np.arange(len(fit.constraints.names))])
    df_model, df_res = int(test.df[0]), test.df_residual
    out = Result(
        statistic=np.nan,
        p_value=np.nan,
        permutations=0,
        F=np.nan,
        df_model=df_model,
        df_res=df_res,
    )
    if df_model and df_res > 0:
        orders = permutation_matrix(permutations, fit.n, rng=rng)
        _, _, f, f_perm = test.f_test(orders)
        out.update(
            statistic=float(f[0]),
            F=float(f[0]),
            p_value=float(p_value(f_perm, f)[0]),
            permutations=len(orders),
        )
    return out


def adonis2(
    x: Union[np.ndarray, pd.DataFrame],
    data: _Table,
    formula: Optional[str] = None,
    distance: Optional[str] = "bray",
    permutations: Permutations = 999,
    by: Optional[str] = None,
    strata: Optional[np.ndarray] = None,
    sqrt_dist: bool = False,
    add: Union[bool, str] = False,
    conditions: Optional[_Table] = None,
    rng: Rng = None,
) -> pd.DataFrame:
    """
    Permutational multivariate analysis of variance with several terms.

    Mimics `vegan::adonis2`.

    Parameters
    ----------
    x : array-like
        Community data matrix, or dissimilarities if ``distance`` is None.
    data : array-like
        Explanatory variables. Text and categorical columns are factors.
    formula : str, optional
        Terms of the model, such as ``"A1 + Management * Use"``; see
        :func:`model_terms`. By default, the main effects of all columns.
    distance : str or None, default "bray"
        Dissimilarity index, see :func:`vegdist`. None if ``x`` already has
        dissimilarities, condensed or square.
    permutations : int or array-like, default 999
        Number of permutations, or a matrix with one permutation of the sites
        (counted from 0) per row.
    by : {None, "terms", "margin", "onedf"}
        Test all terms together, each term after the previous ones, each after
        all others, or each contrast after the previous ones.
    strata : array-like, optional
        Groups within which sites are permuted, for instance blocks.
    sqrt_dist, add
        Adjustments of the dissimilarities, see :func:`dbrda`.
    conditions : array-like, optional
        Variables whose effect is removed first (partial analysis).
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    pd.DataFrame
        One row per effect, "Residual" and "Total", with columns "Df",
        "SumOfSqs", "R2", "F" and "Pr(>F)".

    References
    ----------
    Anderson, M.J. (2001) Austral Ecology 26, 32-46.
    """
    if by == "axis":
        raise ValueError("by='axis' needs a model: use anova_cca with dbrda")
    if distance is not None:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1 or (
            x.shape[0] == x.shape[1] and not x.diagonal().any() and np.allclose(x, x.T)
        ):
            raise ValueError("x looks like dissimilarities: use distance=None")
        x = vegdist(x, method=distance)
    d = _adjusted_dissimilarity(x, sqrt_dist, add)
    n = len(d)
    # Unlike dbrda, no eigen analysis is needed and large values are not scaled
    gower = _gower(d)
    terms = _terms(model_terms(data, formula), n, "data")
    if not terms.names:
        raise ValueError("data has no explanatory variables")
    model = {
        "method": "dbrda",
        "CCA": {"rank": 1},
        "_fit": {
            "gower": gower,
            "constraints": terms,
            "conditions": (
                None if conditions is None else _terms(conditions, n, "conditions")
            ),
            "row_w": np.ones(n),
        },
    }
    table = anova_cca(model, permutations, by, strata=strata, rng=rng)
    total = float(np.trace(gower))
    table.loc["Total"] = [n - 1, total, np.nan, np.nan]
    table.insert(2, "R2", table["SumOfSqs"] / total)
    return table.astype({"Df": int})


def eigenvals(model: dict, summary: bool = False) -> Union[pd.Series, pd.DataFrame]:
    """
    Eigenvalues of an ordination, constrained axes first.

    Mimics `vegan::eigenvals`.

    Parameters
    ----------
    model : dict
        Result of :func:`rda`, :func:`cca`, :func:`capscale` or :func:`dbrda`.
    summary : bool, default False
        Add the proportion explained by each axis.

    Returns
    -------
    pd.Series or pd.DataFrame
        Eigenvalues named by axis. With ``summary``, a table with columns
        "Eigenvalue", "Proportion Explained" and "Cumulative Proportion".
    """
    parts = [part for part in (model["CCA"], model["CA"]) if part]
    names = _AXIS_NAMES[model["method"]][-len(parts) :]
    labels = []
    for part, name in zip(parts, names):
        positive = int(np.sum(part["eigenvalues"] > 0))
        labels += [f"{name}{i + 1}" for i in range(positive)]
        labels += [f"i{name}{i + 1}" for i in range(part["rank"] - positive)]
    values = np.concatenate([part["eigenvalues"] for part in parts])
    if not summary:
        return pd.Series(values, index=labels, name="Eigenvalue")
    share = values / values.sum()
    return pd.DataFrame(
        {
            "Eigenvalue": values,
            "Proportion Explained": share,
            "Cumulative Proportion": np.cumsum(share),
        },
        index=labels,
    )


def _adjusted_r2(r2: float, n: int, m: int) -> float:
    return 1 - (1 - r2) * (n - 1) / (n - m - 1) if n - m - 1 > 0 else np.nan


def RsquareAdj(model: dict, permutations: Permutations = 1000, rng: Rng = None) -> dict:
    """
    R squared of the constraints, and its adjusted value.

    Mimics `vegan::RsquareAdj`.

    Parameters
    ----------
    model : dict
        Result of :func:`rda`, :func:`cca`, :func:`capscale` or :func:`dbrda`,
        with constraints.
    permutations : int or array-like, default 1000
        Used only by :func:`cca`, whose R squared is adjusted with the mean of
        permuted data (Peres-Neto et al. 2006). Other methods use Ezekiel's
        formula.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        "r_squared" and "adj_r_squared". The latter is NaN if there are too
        many constraints. In partial models it is the adjusted value of
        conditions and constraints together minus that of the conditions.

    References
    ----------
    Peres-Neto, P.R. et al. (2006) Ecology 87, 2614-2625.
    """
    constrained, conditioned = _constrained(model), model["pCCA"]
    fit = _Fit(model)
    total = fit.total  # capscale: without the negative eigenvalues of tot.chi
    r2 = constrained["tot.chi"] / total
    m, p = constrained["qrank"], conditioned["rank"] if conditioned else 0
    out = Result(r_squared=float(r2), adj_r_squared=np.nan)
    if fit.n - 1 - m - p <= 0:
        return out
    # vegan divides by the total that includes negative eigenvalues here
    r2_conditions = conditioned["tot.chi"] / model["tot.chi"] if conditioned else 0.0
    if model["method"] != "cca":
        both = _adjusted_r2(r2 + r2_conditions, fit.n, m + p)
        out["adj_r_squared"] = float(both - _adjusted_r2(r2_conditions, fit.n, p))
        return out

    orders = permutation_matrix(permutations, fit.n, rng=rng)
    test = _Test(fit, [np.arange(len(fit.constraints.names))])
    if not p:
        expected = test.permuted(orders)[0].mean() / total
        out["adj_r_squared"] = float(1 - (1 - r2) / (1 - expected))
        return out

    def expected_r2(q):
        return np.mean([fit.explained(q[np.argsort(o)]).sum() for o in orders]) / total

    both = expected_r2(np.hstack([fit.z, test.q]))
    both = 1 - (1 - r2 - r2_conditions) / (1 - both)
    conditions = 1 - (1 - r2_conditions) / (1 - expected_r2(fit.z))
    out["adj_r_squared"] = float(both - conditions)
    return out


def vif_cca(model: dict) -> pd.Series:
    """
    Variance inflation factors of the constraints and conditions.

    Mimics `vegan::vif.cca`. Values above 10 mean that a variable is almost a
    combination of others.

    Parameters
    ----------
    model : dict
        Result of :func:`rda`, :func:`cca`, :func:`capscale` or :func:`dbrda`,
        with constraints.

    Returns
    -------
    pd.Series
        One value per column of the model (factors have one per contrast),
        conditions first. NaN for columns that are a combination of earlier
        ones.
    """
    _constrained(model)
    fit = _Fit(model)
    parts = [part for part in (fit.conditions, fit.constraints) if part is not None]
    names = [name for part in parts for name in part.names]
    x = fit.predictors(np.hstack([part.values for part in parts]))
    size = np.linalg.norm(x, axis=0)
    kept = _independent(x, size)
    x = x[:, kept] / size[kept]
    out = np.full(len(names), np.nan)
    out[kept] = np.diag(np.linalg.inv(x.T @ x))
    return pd.Series(out, index=names, name="vif")


def _components(model: dict) -> dict:
    """Data explained by conditions, constraints and residuals, and the total."""
    fit, stored = _Fit(model), model["_fit"]
    data = stored["gower"] if "gower" in stored else stored["y"]

    def project(q):
        fitted = q @ (q.T @ data)
        return (fitted @ q) @ q.T if "gower" in stored else fitted

    out = {"initial": data}
    if fit.conditions is not None:
        out["pCCA"] = project(fit.z)
    q = fit.z
    if model["CCA"]:
        own = _Test(fit, [np.arange(len(fit.constraints.names))]).q
        out["CCA"] = project(own)
        q = np.hstack([fit.z, own])
    rest = data - q @ (q.T @ data)
    out["CA"] = rest - (rest @ q) @ q.T if "gower" in stored else rest
    return out


def _by_item(data: np.ndarray, display: str, dissimilarity: bool) -> np.ndarray:
    if dissimilarity:
        return np.diag(data).copy()
    return np.sum(data**2, axis=0 if display == "species" else 1)


def _check_display(model: dict, display: str) -> bool:
    """Validate what to show; True if the model is of dissimilarities."""
    if display not in ("species", "sites"):
        raise ValueError(f"display must be 'species' or 'sites', got {display!r}")
    if model["method"] in ("capscale", "dbrda") and display == "species":
        raise ValueError(f"{model['method']} has no species; use display='sites'")
    return model["method"] == "dbrda"


def inertcomp(
    model: dict,
    display: str = "species",
    unity: bool = False,
    proportional: bool = False,
) -> pd.DataFrame:
    """
    Inertia of each species or site, by component of the model.

    Mimics `vegan::inertcomp`.

    Parameters
    ----------
    model : dict
        Result of :func:`rda`, :func:`cca`, :func:`capscale` or :func:`dbrda`.
    display : {"species", "sites"}
        What the rows are. Models of dissimilarities only have sites.
    unity : bool, default False
        Scale each component to sum to 1.
    proportional : bool, default False
        Give the proportion of each row instead of its inertia.

    Returns
    -------
    pd.DataFrame
        Columns "pCCA", "CCA" and "CA", those that the model has.
    """
    if unity and proportional:
        raise ValueError("unity and proportional cannot be both True")
    dissimilarity = _check_display(model, display)
    parts = _components(model)
    out = pd.DataFrame(
        {
            name: _by_item(parts[name], display, dissimilarity)
            for name in ("pCCA", "CCA", "CA")
            if name in parts
        }
    )
    if unity:
        out = out / out.sum()
    if proportional:
        out = out.div(out.sum(axis=1), axis=0)
    return out


def goodness(
    model: dict,
    choices: Optional[int] = None,
    display: str = "species",
    component: str = "CCA",
    addprevious: bool = False,
) -> np.ndarray:
    """
    Proportion of the inertia of species or sites explained by the first axes.

    Mimics `vegan::goodness` for constrained ordination. For the results of
    :func:`metaMDS` and :func:`monoMDS` it is the stress of each site instead:
    large values are poorly fitted sites, and their squares add up to the
    squared stress.

    Parameters
    ----------
    model : dict
        Result of :func:`rda`, :func:`cca`, :func:`dbrda`, :func:`metaMDS` or
        :func:`monoMDS`. The last two ignore the other arguments.
    choices : int, optional
        Number of axes; all by default.
    display : {"species", "sites"}
        What the rows are. :func:`dbrda` only has sites.
    component : {"CCA", "CA"}
        Constrained or residual axes. It is vegan's ``model``.
    addprevious : bool, default False
        Include what earlier components explain. Ignored for :func:`dbrda`.

    Returns
    -------
    np.ndarray
        Cumulative proportions (species or sites x axes). NaN for species that
        never occur.
    """
    if "dhat" in model:
        return _point_stress(model)
    if component not in ("CCA", "CA"):
        raise ValueError(f"component must be 'CCA' or 'CA', got {component!r}")
    if not model[component]:
        raise ValueError(f"model has no component {component!r}")
    if model["method"] == "capscale":
        raise ValueError("goodness is not available for capscale; use dbrda")
    dissimilarity = _check_display(model, display)
    axes, parts = model[component], _components(model)
    fit = model["_fit"]
    eig = axes["eigenvalues"][:choices]
    k = len(eig)
    u = axes["u"] * np.sqrt(fit["row_w"])[:, None]
    if dissimilarity:
        u = np.hstack([u, axes["imaginary.u"]])[:, :k]
        explained = np.cumsum(u**2 * eig, axis=1)
    else:
        previous = np.zeros_like(parts["initial"])
        if addprevious:
            for name in ("pCCA", "CCA")[: 2 if component == "CA" else 1]:
                previous = previous + parts.get(name, 0)
        v = axes["v"] * np.sqrt(fit["col_w"])[:, None]
        if display == "species":
            explained = np.cumsum(v[:, :k] ** 2 * eig, axis=1)
            explained += np.sum(previous**2, axis=0)[:, None]
        else:
            explained = np.empty((len(u), k))
            for i in range(k):
                previous = previous + np.outer(u[:, i], v[:, i]) * np.sqrt(eig[i])
                explained[:, i] = np.sum(previous**2, axis=1)
    total = _by_item(parts["initial"], display, dissimilarity)
    with np.errstate(divide="ignore", invalid="ignore"):
        return explained / total[:, None]


_METHODS = {"rda": rda, "cca": cca, "capscale": capscale, "dbrda": dbrda}


class _Stepper:
    """A response and candidate terms, to compare models with some of them."""

    def __init__(self, x, scope, start, method, conditions, orders_args):
        if method not in _METHODS:
            raise ValueError(f"method must be one of {list(_METHODS)}, got {method!r}")
        self.scope = model_terms(scope)
        self.start = list(start)
        unknown = [t for t in self.start if t not in self.scope.labels]
        if unknown:
            raise ValueError(f"start has terms {unknown} that are not in scope")
        self.method, self.response = _METHODS[method], x
        self.conditions = None if conditions is None else model_terms(conditions)
        self.n = len(self.scope)
        self.orders_args = orders_args
        # Counts of cca are not proportions: its deviance is a chi-square
        self.multiplier = np.sum(np.asarray(x)) if method == "cca" else self.n - 1

    def orders(self):
        permutations, rng = self.orders_args
        return permutation_matrix(permutations, self.n, rng=rng)

    def fit(self, terms: list, extra_conditions: Sequence = ()) -> dict:
        constraints = self.scope.subset(terms) if terms else None
        conditions = self.conditions
        if extra_conditions:
            extra = self.scope.subset(extra_conditions)
            if conditions is not None:
                extra = _join(conditions, extra)
            conditions = extra
        return self.method(self.response, constraints, conditions)

    def aic(self, model: dict) -> float:
        used = sum(
            part[key]
            for part, key in ((model["pCCA"], "rank"), (model["CCA"], "qrank"))
            if part
        )
        deviance = max(model["CA"]["tot.chi"] * self.multiplier, 1e-300)
        return self.n * np.log(deviance / self.n) + 2 * (used + 1)

    def addable(self, terms: list) -> list:
        """Terms whose main effects are already in the model."""
        inside = {self.scope.factors(t) for t in terms}
        all_sets = {self.scope.factors(t) for t in self.scope.labels}
        out = []
        for term in self.scope.labels:
            own = self.scope.factors(term)
            needed = {s for s in all_sets if s < own}
            if own not in inside and needed <= inside:
                out.append(term)
        return out

    def test_add(self, terms: list, term: str) -> tuple:
        """Degrees of freedom, AIC, F and p-value of adding a term."""
        aic = self.aic(self.fit(terms + [term]))
        model = self.fit([term], terms)
        if not model["CCA"]["qrank"]:
            return 0, aic, np.nan, np.nan
        table = anova_cca(model, self.orders())
        return int(table["Df"].iloc[0]), aic, *table.iloc[0, 2:]

    def test_drops(self, terms: list) -> list:
        """The same for dropping each term that can be dropped."""
        table = anova_cca(self.fit(terms), self.orders(), by="margin")
        rows = []
        for term in self.scope.subset(terms).marginal():
            aic = self.aic(self.fit([t for t in terms if t != term]))
            if term in table.index:
                row = table.loc[term]
                rows.append((term, (int(row["Df"]), aic, *row.iloc[2:])))
            else:
                rows.append((term, (0, aic, np.nan, np.nan)))
        return rows


def _join(a: ModelTerms, b: ModelTerms) -> ModelTerms:
    return ModelTerms(
        np.hstack([a.values, b.values]),
        a.names + b.names,
        np.concatenate([a.assign, b.assign + len(a.labels)]),
        a.labels + b.labels,
    )


_STEP_COLUMNS = ["Df", "AIC", "F", "Pr(>F)"]


def ordistep(
    x: Union[np.ndarray, pd.DataFrame],
    scope: _Table,
    start: Sequence[str] = (),
    method: str = "rda",
    direction: str = "both",
    p_in: float = 0.05,
    p_out: float = 0.1,
    permutations: Permutations = 199,
    steps: int = 50,
    conditions: Optional[_Table] = None,
    rng: Rng = None,
) -> dict:
    """
    Choose constraints step by step with permutation tests.

    Mimics `vegan::ordistep`.

    Parameters
    ----------
    x : array-like
        Community data matrix, or dissimilarities for "capscale" and "dbrda".
    scope : array-like
        Candidate variables, one term per column. Use :func:`model_terms` to
        include interactions.
    start : sequence of str, default ()
        Terms of the initial model.
    method : {"rda", "cca", "capscale", "dbrda"}
        Ordination method.
    direction : {"both", "forward", "backward"}
        Add terms, drop them, or both. "backward" usually starts with all of
        them.
    p_in : float, default 0.05
        Largest p-value to add a term.
    p_out : float, default 0.1
        A term is dropped if its p-value is larger.
    permutations : int or array-like, default 199
        Number of permutations of each test, or a matrix with one per row.
    steps : int, default 50
        Maximum number of steps.
    conditions : array-like, optional
        Variables whose effect is always removed.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        "terms": chosen terms; "model": ordination with them; "anova": table
        with one row per step ("+ term" or "- term") and columns "Df", "AIC",
        "F" and "Pr(>F)".

    Notes
    -----
    P-values are not corrected for the number of candidates, so that selection
    from many variables finds some by chance. See :func:`ordiR2step`.
    """
    if direction not in ("both", "forward", "backward"):
        raise ValueError(f"unknown direction {direction!r}")
    # One generator for all tests, so that they are independent
    rng = np.random.default_rng(rng)
    step = _Stepper(x, scope, start, method, conditions, (permutations, rng))
    terms, history = list(step.start), []
    for _ in range(steps):
        changed = False
        if direction != "forward" and terms:
            rows = step.test_drops(terms)
            # Redundant terms first, then the least significant and lowest AIC
            term, row = min(
                rows, key=lambda r: (not np.isnan(r[1][3]), -r[1][3], r[1][1])
            )
            if np.isnan(row[3]) or row[3] > p_out:
                terms.remove(term)
                history.append((f"- {term}", *row))
                changed = True
        candidates = step.addable(terms)
        if direction != "backward" and candidates:
            rows = [(term, step.test_add(terms, term)) for term in candidates]
            rows = [r for r in rows if not np.isnan(r[1][3])]
            if rows:
                term, row = min(rows, key=lambda r: (r[1][3], r[1][1]))
                if row[3] <= p_in:
                    terms.append(term)
                    history.append((f"+ {term}", *row))
                    changed = True
        if not changed:
            break
    return Result(
        {
            "terms": terms,
            "model": step.fit(terms),
            "anova": _history_table(history, _STEP_COLUMNS),
        }
    )


def _history_table(history: list, columns: list) -> pd.DataFrame:
    return pd.DataFrame(
        [row[1:] for row in history], index=[row[0] for row in history], columns=columns
    )


def ordiR2step(
    x: Union[np.ndarray, pd.DataFrame],
    scope: _Table,
    start: Sequence[str] = (),
    method: str = "rda",
    p_in: float = 0.05,
    r2_scope: bool = True,
    permutations: Permutations = 499,
    r2_permutations: Permutations = 1000,
    conditions: Optional[_Table] = None,
    rng: Rng = None,
) -> dict:
    """
    Forward selection of constraints by adjusted R squared.

    Mimics `vegan::ordiR2step`: adds the term that raises adjusted R squared
    most, while it is significant and the model with all candidates is not
    exceeded (Blanchet et al. 2008).

    Parameters
    ----------
    x, scope, start, method, conditions
        See :func:`ordistep`.
    p_in : float, default 0.05
        Largest p-value to add a term.
    r2_scope : bool, default True
        Stop before exceeding the adjusted R squared of all candidates.
    permutations : int or array-like, default 499
        Permutations of the test of each step.
    r2_permutations : int or array-like, default 1000
        Permutations to adjust R squared, only used by "cca".
    rng : numpy.random.Generator or int, optional
        Random generator or seed.

    Returns
    -------
    dict
        Same as :func:`ordistep`; "anova" also has the column "R2.adj", and a
        last row for all candidates if ``r2_scope`` is True.

    Raises
    ------
    ValueError
        If there are too many candidates to adjust R squared.

    References
    ----------
    Blanchet, F.G., Legendre, P. & Borcard, D. (2008) Ecology 89, 2623-2632.
    """
    rng = np.random.default_rng(rng)
    step = _Stepper(x, scope, start, method, conditions, (permutations, rng))
    r2_orders = r2_permutations
    if method == "cca":
        # The same permutations for all models make them comparable
        r2_orders = permutation_matrix(r2_permutations, step.n, rng=rng)

    def adjusted(terms):
        if not terms:
            return 0.0
        return RsquareAdj(step.fit(terms), r2_orders)["adj_r_squared"]

    limit = np.inf
    if r2_scope:
        limit = adjusted(step.scope.labels)
        if np.isnan(limit):
            raise ValueError(
                "R squared of all candidates cannot be adjusted: there are too many"
                " for the number of sites; drop some or use r2_scope=False"
            )
    terms, history = list(step.start), []
    current = adjusted(terms)
    while True:
        gains = {t: adjusted(terms + [t]) for t in step.addable(terms)}
        gains = {t: r2 for t, r2 in gains.items() if not np.isnan(r2)}
        if not gains:
            break
        best = max(gains, key=gains.get)
        if not current < gains[best] <= limit:
            break
        row = step.test_add(terms, best)
        if not row[3] <= p_in:
            break
        terms.append(best)
        current = gains[best]
        history.append((f"+ {best}", current, *row))
    if history and r2_scope:
        history.append(("<All variables>", limit, *[np.nan] * 4))
    return Result(
        {
            "terms": terms,
            "model": step.fit(terms),
            "anova": _history_table(history, ["R2.adj", *_STEP_COLUMNS]),
        }
    )

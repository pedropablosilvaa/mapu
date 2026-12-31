"""Explanatory variables of a model, and the terms their columns belong to."""

from dataclasses import dataclass
from itertools import combinations
from typing import Optional, Union

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ModelTerms:
    """
    Numeric columns of a model, made by :func:`model_terms`.

    Attributes
    ----------
    values : np.ndarray
        Observations x columns, without intercept.
    names : list of str
        Name of each column.
    assign : np.ndarray
        Index in ``labels`` of the term of each column.
    labels : list of str
        Terms, in the order in which they enter the model.
    """

    values: np.ndarray
    names: list
    assign: np.ndarray
    labels: list

    def __len__(self) -> int:
        return len(self.values)

    def factors(self, term: str) -> frozenset:
        """Variables that take part in a term."""
        return frozenset(term.split(":"))

    def subset(self, terms) -> "ModelTerms":
        """Keep only some terms, in the given order."""
        index = [self.labels.index(t) for t in terms]
        order = [np.flatnonzero(self.assign == i) for i in index]
        columns = np.concatenate(order) if order else np.empty(0, dtype=int)
        return ModelTerms(
            self.values[:, columns],
            [self.names[c] for c in columns],
            np.repeat(np.arange(len(index)), [len(o) for o in order]),
            list(terms),
        )

    def marginal(self) -> list:
        """Terms that are not part of an interaction in the model."""
        sets = [self.factors(t) for t in self.labels]
        return [
            t for t, s in zip(self.labels, sets) if not any(s < other for other in sets)
        ]


def _parse(formula: str, columns: list) -> list:
    """Terms of a formula as tuples of variables, lower orders first."""
    terms = []
    for part in formula.lstrip("~ ").split("+"):
        part = part.strip()
        if part == ".":
            terms += [(c,) for c in columns]
            continue
        if "*" in part and ":" in part:
            raise ValueError(f"use either '*' or ':' in term {part!r}, not both")
        names = tuple(v.strip() for v in part.replace("*", ":").split(":"))
        for name in names:
            if name not in columns:
                raise ValueError(f"unknown variable {name!r}; data have {columns}")
        if len(set(names)) < len(names):
            raise ValueError(f"variable repeated in term {part!r}")
        smallest = 1 if "*" in part else len(names)
        for size in range(smallest, len(names) + 1):
            terms += list(combinations(names, size))
    unique = {frozenset(t): t for t in reversed(terms)}
    unique = [t for t in terms if unique.pop(frozenset(t), None)]
    present = {frozenset(t) for t in unique}
    for term in unique:
        for size in range(1, len(term)):
            for lower in combinations(term, size):
                if frozenset(lower) not in present:
                    raise ValueError(
                        f"term {':'.join(term)!r} needs {':'.join(lower)!r} in the model"
                    )
    return sorted(unique, key=len)


def _contrasts(column: pd.Series, name: str) -> tuple:
    """Numeric variables as they are, categories as treatment contrasts."""
    if pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
        return column.to_numpy(dtype=float)[:, None], [str(name)]
    levels = pd.Categorical(column).remove_unused_categories()
    coded = pd.get_dummies(levels, drop_first=True, dtype=float)
    return coded.to_numpy(), [f"{name}_{level}" for level in coded.columns]


def model_terms(
    data: Union[np.ndarray, pd.DataFrame, pd.Series, ModelTerms],
    formula: Optional[str] = None,
    name: str = "X",
) -> ModelTerms:
    """
    Explanatory variables with interactions, for constrained ordination.

    Functions such as :func:`rda` and :func:`adonis2` accept the result
    wherever they accept a table of explanatory variables. A table alone means
    the main effects of its columns, in order.

    Parameters
    ----------
    data : array-like
        Explanatory variables (sites x variables). Text and categorical columns
        are treated as factors.
    formula : str, optional
        Right-hand side of an R formula, such as ``"A1 + Management * Use"``.
        ``a:b`` is an interaction, ``a*b`` is ``a + b + a:b`` and ``.`` means
        all columns. An interaction needs its main effects in the model.
    name : str, default "X"
        Prefix of the names of array columns.

    Returns
    -------
    ModelTerms
        Coded columns and the terms they belong to.

    Raises
    ------
    ValueError
        If the formula is not valid or data are missing.
    """
    if isinstance(data, ModelTerms):
        if formula is not None:
            raise ValueError("a formula needs a table, not model terms")
        return data
    if isinstance(data, pd.Series):
        data = data.to_frame(name if data.name is None else data.name)
    if not isinstance(data, pd.DataFrame):
        data = np.asarray(data)
        data = pd.DataFrame(data.reshape(-1, 1) if data.ndim == 1 else data)
        data = data.infer_objects()
        data.columns = [f"{name}{i + 1}" for i in range(data.shape[1])]
    data = data.set_axis([str(c) for c in data.columns], axis=1)
    if data.columns.has_duplicates:
        raise ValueError(f"{name} has repeated column names")

    if formula is None:
        terms = [(c,) for c in data.columns]
    else:
        terms = _parse(formula, list(data.columns))
    used = dict.fromkeys(v for term in terms for v in term)
    for variable in used:
        if data[variable].isna().any():
            raise ValueError(f"{name} contains missing values in {variable!r}")
    main = {v: _contrasts(data[v], v) for v in used}
    values, names, assign = [np.empty((len(data), 0))], [], []
    for i, term in enumerate(terms):
        columns, labels = main[term[0]]
        for variable in term[1:]:
            other, other_labels = main[variable]
            columns = (columns[:, :, None] * other[:, None, :]).reshape(len(data), -1)
            labels = [f"{a}:{b}" for a in labels for b in other_labels]
        values.append(columns)
        names += labels
        assign += [i] * len(labels)
    return ModelTerms(
        np.hstack(values),
        names,
        np.array(assign, dtype=int),
        [":".join(term) for term in terms],
    )

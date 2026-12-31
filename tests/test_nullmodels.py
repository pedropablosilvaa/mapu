"""Null models, random subsampling and permutation tests."""

import numpy as np
import pandas as pd
import pytest

import mapu
from mapu import _nullmodels

GROUPS = np.repeat(["a", "b"], 10)
# Properties that each model keeps
KEEPS = {
    "r00": "fill",
    "r0": "rows fill",
    "r1": "rows fill",
    "r2": "rows fill",
    "c0": "cols fill",
    "curveball": "rows cols fill",
    "quasiswap": "rows cols fill",
    "swap": "rows cols fill",
    "tswap": "rows cols fill",
    "r00_ind": "total",
    "r0_ind": "rows",
    "c0_ind": "cols",
    "r00_samp": "values",
    "r0_samp": "rows values",
    "c0_samp": "cols values",
    "r00_both": "total fill",
    "r0_both": "rows fill",
    "c0_both": "cols fill",
    "r2dtable": "rows cols",
    "quasiswap_count": "rows cols fill",
    "swap_count": "rows cols fill",
}
PROPERTY = {
    "total": np.sum,
    "rows": lambda x: x.sum(axis=1),
    "cols": lambda x: x.sum(axis=0),
    "fill": np.count_nonzero,
    "values": lambda x: np.sort(x, axis=None),
}


@pytest.fixture(scope="module")
def dune():
    return mapu.load_dune()


def test_every_model_is_covered():
    assert sorted(KEEPS) == _nullmodels.METHODS


@pytest.mark.parametrize("method", KEEPS)
def test_null_model_invariants(method, dune):
    x = _nullmodels.prepare(dune.to_numpy(), method)
    before = x.copy()
    rng = np.random.default_rng(0)
    matrices = list(_nullmodels.simulate(x, method, 5, rng, thin=20))
    np.testing.assert_array_equal(x, before)
    assert any((m != x).any() for m in matrices)
    for m in matrices:
        assert m.shape == x.shape and m.min() >= 0
        if method in _nullmodels.BINARY:
            assert m.max() == 1
        for name in KEEPS[method].split():
            np.testing.assert_array_equal(PROPERTY[name](m), PROPERTY[name](x))


@pytest.mark.parametrize("method", ["quasiswap", "swap", "tswap", "curveball"])
def test_binary_models_sample_uniformly(method):
    """The six 4 x 4 permutation-like tables of a 3 x 3 identity matrix."""
    rng = np.random.default_rng(1)
    draws = _nullmodels.simulate(np.eye(3, dtype=int), method, 3000, rng, thin=5)
    counts = pd.Series([m.tobytes() for m in draws]).value_counts()
    assert len(counts) == 6
    assert counts.between(400, 600).all()


def test_swap_without_checkerboards_fails_instead_of_hanging():
    nested = np.triu(np.ones((4, 4), dtype=int))
    for method in ("swap", "swap_count"):
        with pytest.raises(ValueError, match="no swap is possible"):
            list(_nullmodels.simulate(nested, method, 1, np.random.default_rng(0)))
    # The only matrix with these margins is the data
    out = mapu.permatswap(nested, 2, mtype="prab", rng=0)
    np.testing.assert_array_equal(out, [nested, nested])


def test_permat_functions(dune):
    for func in (mapu.permatfull, mapu.permatswap):
        first, second = (func(dune, 2, rng=5) for _ in "ab")
        assert first[0].index.equals(dune.index)
        assert first[0].columns.equals(dune.columns)
        pd.testing.assert_frame_equal(first[1], second[1])
        assert not first[0].equals(first[1])
    with pytest.raises(ValueError, match="fixedmar"):
        mapu.permatfull(dune, fixedmar="row")
    with pytest.raises(ValueError, match="'swsh'"):
        mapu.permatswap(dune, method="swsh")
    with pytest.raises(ValueError, match="integers"):
        mapu.permatfull(dune + 0.5)
    with pytest.raises(ValueError, match="non-negative"):
        mapu.permatfull(dune - 1)


def test_oecosimu_statistics_and_alternatives(dune):
    def checkerboards(x):
        x = np.asarray(x)
        shared = x @ x.T
        alone = np.diag(shared)[:, None] - shared
        return np.triu(alone * alone.T, 1).sum()

    out = {
        a: mapu.oecosimu(dune, checkerboards, "r00", 99, alternative=a, rng=1)
        for a in ("less", "greater", "two.sided")
    }
    less, greater = float(out["less"]["pval"]), float(out["greater"]["pval"])
    assert less + greater >= 1.01 - 1e-12
    assert float(out["two.sided"]["pval"]) == min(1, 2 * min(less, greater))
    assert out["less"]["simulated"].shape == (99,)


def test_oecosimu_of_a_constant_statistic(dune):
    out = mapu.oecosimu(dune, np.count_nonzero, "quasiswap", 9, rng=0)
    assert np.isnan(out["z"]) and out["pval"] == 1
    with pytest.raises(ValueError, match="'other'"):
        mapu.oecosimu(dune, np.sum, "other")
    with pytest.raises(ValueError, match="alternative"):
        mapu.oecosimu(dune, np.sum, alternative="both")


def test_rrarefy(dune):
    out = mapu.rrarefy(dune, 20, rng=2)
    totals = dune.sum(axis=1)
    np.testing.assert_array_equal(out.sum(axis=1), np.minimum(totals, 20))
    assert (out <= dune).all().all() and out.index.equals(dune.index)
    sizes = np.arange(20)
    np.testing.assert_array_equal(
        mapu.rrarefy(dune.to_numpy(), sizes, rng=2).sum(axis=1),
        np.minimum(totals, sizes),
    )
    with pytest.raises(ValueError, match="integer"):
        mapu.rrarefy(dune / 2, 5)


@pytest.mark.parametrize("func", [mapu.adonis, mapu.anosim, mapu.mrpp])
def test_group_tests(func, dune):
    """Small p-values for separate groups, any p-value for random ones."""
    shifted = dune.to_numpy() + 20 * np.outer(GROUPS == "a", np.arange(30) < 10)
    first, second = (func(shifted, GROUPS, rng=3) for _ in "ab")
    assert first == second and first["significance"] == 0.001
    random = np.random.default_rng(0).permutation(GROUPS)
    assert func(dune, random, rng=3)["significance"] > 0.05
    with pytest.raises(ValueError, match="2 levels"):
        func(dune, ["a"] * 20)
    with pytest.raises(ValueError, match="length 3"):
        func(dune, GROUPS[:3])


def test_mantel_accepts_square_and_condensed(dune):
    x = dune.to_numpy()
    d1, d2 = mapu.vegdist(x), mapu.vegdist(x, "euclidean")
    first = mapu.mantel(d1, d2, permutations=99, rng=0)
    square = mapu.vegdist(dune), mapu.vegdist(dune, "euclidean")
    assert first == mapu.mantel(*square, permutations=99, rng=0)
    assert first["statistic"] == pytest.approx(np.corrcoef(d1, d2)[0, 1])
    assert first["significance"] == 0.01
    with pytest.raises(ValueError, match="same number"):
        mapu.mantel(d1, d2[:3])


def test_indval_by_hand():
    """Specificity times fidelity, as defined by Dufrene & Legendre (1997)."""
    x = pd.DataFrame({"only_a": [4, 2, 0, 0], "both": [3, 1, 1, 0]})
    out = mapu.indval(x, ["a", "a", "b", "b"])
    # Mean abundances of "both" are 2 and 0.5; it is in half of the sites of b
    expected = pd.DataFrame(
        {"only_a": [100, 0], "both": [80, 20 * 0.5]}, index=["a", "b"], dtype=float
    )
    pd.testing.assert_frame_equal(out["indval"], expected)


@pytest.mark.parametrize(
    "func",
    [mapu.specaccum, mapu.renyiaccum, mapu.tsallisaccum, mapu.poolaccum],
)
def test_accumulators_are_reproducible(func, dune):
    options = {"method": "random"} if func is mapu.specaccum else {}
    first, second, other = (
        func(dune, permutations=5, rng=s, **options) for s in (1, 1, 2)
    )
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    assert any(not np.array_equal(first[k], other[k]) for k in first)


def test_mantel_correlog_is_reproducible(dune):
    d = mapu.vegdist(dune)
    first, second = (mapu.mantel_correlog(d, d, 3, 19, rng=7) for _ in "ab")
    pd.testing.assert_frame_equal(first, second)


def test_cascadekm_is_reproducible(dune):
    first, second = (mapu.cascadeKM(dune, 2, 4, n_init=1, rng=6) for _ in "ab")
    pd.testing.assert_frame_equal(first["partitions"], second["partitions"])

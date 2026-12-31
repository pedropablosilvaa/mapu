"""Tests of DCA, nestedness, trees, species curves and the result type."""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import linkage

import mapu

NESTED = np.triu(np.ones((6, 6), dtype=int))


@pytest.fixture(scope="module")
def dune():
    return mapu.load_dune()


@pytest.fixture(scope="module")
def env():
    return mapu.load_dune_env()


# -- result type ---------------------------------------------------------------


def test_result_attributes(dune, env):
    out = mapu.adonis(dune, env["Management"], permutations=9, rng=0)
    assert isinstance(out, dict)
    assert out.F_Model == out["F.Model"] == out.statistic
    assert out.p_value == out["significance"]
    assert "F_Model" in dir(out)
    with pytest.raises(AttributeError, match="nothing"):
        out.nothing
    for clone in (copy.deepcopy(out), pickle.loads(pickle.dumps(out)), out.copy()):
        assert type(clone) is type(out) and clone == out


@pytest.mark.parametrize("name", ["anosim", "adonis", "mrpp"])
def test_group_tests_have_standard_keys(name, dune, env):
    out = getattr(mapu, name)(dune, env["Management"], permutations=19, rng=0)
    assert {"statistic", "p_value", "permutations"} <= set(out)
    assert out["permutations"] == 19 and out["p_value"] == out["significance"]


# -- decorana ------------------------------------------------------------------


def test_decorana_labels_and_types(dune):
    labelled, plain = mapu.decorana(dune), mapu.decorana(dune.to_numpy())
    assert list(labelled["rproj"].index) == list(dune.index)
    assert list(labelled["cproj"].index) == list(dune.columns)
    np.testing.assert_array_equal(labelled["rproj"], plain["rproj"])


def test_orthogonal_decorana_is_correspondence_analysis(dune):
    out = mapu.decorana(dune, ira=True)
    np.testing.assert_allclose(
        out["evals"], mapu.cca(dune)["CA"]["eigenvalues"][:4], rtol=1e-8
    )


@pytest.mark.parametrize(
    "options, message",
    [
        ({"iresc": -1}, "-1"),
        ({"before": [1, 2]}, "together"),
        ({"before": [2, 1], "after": [1, 2]}, "sorted"),
        ({"before": [1, 2], "after": [1]}, "same length"),
    ],
)
def test_decorana_validation(options, message, dune):
    with pytest.raises(ValueError, match=message):
        mapu.decorana(dune, **options)


def test_decorana_rejects_bad_data(dune):
    empty = dune.to_numpy(copy=True)
    empty[3] = 0
    with pytest.raises(ValueError, match=r"\[3\]"):
        mapu.decorana(empty)
    with pytest.raises(ValueError, match="non-negative"):
        mapu.decorana(-empty)


# -- beta diversity and nestedness ---------------------------------------------


def test_betadiver(dune):
    labelled = mapu.betadiver(dune, "sor")
    assert labelled.shape == (20, 20) and list(labelled.index) == list(dune.index)
    bray = mapu.vegdist((dune > 0).astype(float).to_numpy())
    np.testing.assert_allclose(mapu.betadiver(dune.to_numpy(), "sor"), 1 - bray)
    with pytest.raises(ValueError, match="nothing"):
        mapu.betadiver(dune, "nothing")


def test_perfectly_nested_data():
    assert mapu.nestedchecker(NESTED)["checkerboards"] == 0
    assert mapu.nestedn0(NESTED)["N0"] == 0
    assert mapu.nesteddisc(NESTED, rng=0)["discrepancy"] == 0
    assert mapu.nestedtemp(NESTED, rng=0)["temperature"] < 1
    assert mapu.nestedbetasor(NESTED)["turnover"] == 0


def test_nestedtemp_packs_the_data(dune):
    out = mapu.nestedtemp(dune, rng=1)
    original = (dune > 0).astype(int)
    expected = original.iloc[out["rows"], out["columns"]]
    pd.testing.assert_frame_equal(out["comm"], expected, check_dtype=False)
    assert 0 < out["temperature"] < 100
    with pytest.raises(ValueError, match="absences"):
        mapu.nestedtemp(np.ones((3, 3)))


def test_nesteddisc_order_gives_the_discrepancy(dune):
    out = mapu.nesteddisc(dune, rng=0)
    data = (dune.to_numpy() > 0)[:, out["order"]]
    expected = np.arange(data.shape[1]) < data.sum(axis=1)[:, None]
    assert np.sum(expected & ~data) == out["discrepancy"]


def test_raupcrick_and_hiersimu_are_reproducible(dune, env):
    first, second = (mapu.raupcrick(dune, nsimul=99, rng=4) for _ in "ab")
    pd.testing.assert_frame_equal(first, second)
    assert first.to_numpy().min() >= 0 and first.to_numpy().max() <= 1
    with pytest.raises(ValueError, match="r2dtable"):
        mapu.raupcrick(dune, null="r2dtable")

    levels = pd.DataFrame({"site": range(20), "use": env["Management"], "all": 1})
    out = mapu.hiersimu(dune, levels, mapu.specnumber, nsimul=9, rng=0)
    assert out["levels"] == ["site", "use", "all"]
    np.testing.assert_allclose(out["statistic"][[0, 2]], [9.85, 30])
    assert (
        len(mapu.hiersimu(dune, levels, mapu.specnumber, drop_highest=True)["z"]) == 2
    )
    with pytest.raises(ValueError, match="nested"):
        mapu.hiersimu(dune, levels[["use", "site"]], mapu.specnumber)


# -- trees ---------------------------------------------------------------------


def test_trees(dune):
    x = dune.to_numpy()
    tree = linkage(x.T, "average")
    everything = np.ones((1, x.shape[1]))
    whole = mapu.treedive(everything, tree)
    np.testing.assert_allclose(whole, mapu.treeheight(tree))
    few = np.zeros((2, x.shape[1]))
    few[1, 0] = 1
    np.testing.assert_array_equal(mapu.treedive(few, tree), [np.nan, 0])
    assert mapu.treedive(dune, tree).index.equals(dune.index)
    labelled = mapu.treedist(dune, tree)
    np.testing.assert_allclose(
        labelled.to_numpy()[np.triu_indices(20, 1)], mapu.treedist(x, tree)
    )


@pytest.mark.parametrize(
    "columns, method, message",
    [(5, "average", "one column per leaf"), (30, "ward", "ward")],
)
def test_tree_validation(columns, method, message, dune):
    tree = linkage(dune.to_numpy().T, "average")
    with pytest.raises(ValueError, match=message):
        mapu.treedive(np.ones((2, columns)), tree, method)


def test_taxa2dist():
    taxa = pd.DataFrame({"genus": list("aabc"), "family": list("xxxy")}, list("pqrs"))
    out = mapu.taxa2dist(taxa)
    assert list(out.columns) == list("pqrs")
    np.testing.assert_allclose(out.loc["p"], [0, 100 / 3, 200 / 3, 100])
    with pytest.raises(ValueError, match="missing"):
        mapu.taxa2dist(taxa.replace("c", None))


# -- species curves ------------------------------------------------------------


def test_specaccum_methods(dune):
    exact = mapu.specaccum(dune)
    np.testing.assert_allclose(exact["richness"][[0, -1]], [9.85, 30])
    assert exact["sd"][-1] < 1e-6
    collector = mapu.specaccum(dune, "collector")
    assert collector["sd"] is None and collector["richness"][-1] == 30
    with pytest.raises(ValueError, match="nothing"):
        mapu.specaccum(dune, "nothing")
    with pytest.raises(ValueError, match="integers"):
        mapu.specaccum(dune / 2, "rarefaction")


def test_rarecurve_ends_at_the_observed_richness(dune):
    curves = mapu.rarecurve(dune, step=7)
    last = curves.groupby("Site", sort=False).last()
    np.testing.assert_allclose(last["Species"], mapu.specnumber(dune))
    np.testing.assert_array_equal(last["Sample"], dune.sum(axis=1))
    with pytest.raises(ValueError, match="step"):
        mapu.rarecurve(dune, step=0)


def test_rarecurve_plot(dune):
    plt = pytest.importorskip("matplotlib.pyplot")
    _, ax = plt.subplots()
    mapu.rarecurve(dune, step=10, sample=15, ax=ax)
    assert len(ax.lines) == 21
    plt.close("all")


def test_species_abundance_fits(dune):
    pooled = dune.sum()
    fisher = mapu.fisherfit(pooled)
    np.testing.assert_allclose(
        fisher["alpha"], mapu.fisher_alpha(pooled.to_numpy()[None])[0]
    )
    preston = mapu.prestonfit(pooled)
    np.testing.assert_allclose(preston["freq"].sum(), 30)
    np.testing.assert_allclose(preston["fitted"].sum(), 30)  # Poisson likelihood
    for func in (mapu.fisherfit, mapu.prestonfit):
        with pytest.raises(ValueError, match="integers"):
            func(pooled / 7)
    with pytest.raises(ValueError, match="singletons"):
        mapu.fisherfit([1, 1, 1])


# -- tests of significance -----------------------------------------------------


def test_mantel_partial(dune, env):
    x, y = mapu.vegdist(dune), mapu.vegdist(env[["A1"]].to_numpy(), "euclidean")
    z = np.random.default_rng(0).random(190)
    out = mapu.mantel_partial(x, y, z, permutations=99, rng=0)
    plain = mapu.mantel(x, y, permutations=99, rng=0)
    assert abs(out["statistic"] - plain["statistic"]) < 0.05
    strata = mapu.mantel(x, y, permutations=99, rng=0, strata=env["Management"])
    assert strata["statistic"] == plain["statistic"]
    with pytest.raises(ValueError, match="same number"):
        mapu.mantel_partial(x, y, z[:45])


def test_permutest_betadisper(dune, env):
    model = mapu.betadisper(dune, env["Management"])
    out = mapu.permutest_betadisper(model, pairwise=True, permutations=99, rng=0)
    assert out["statistic"] == out["table"]["F"].iloc[0]
    assert len(out["pairwise"]) == 6
    assert mapu.permutest_betadisper(model, permutations=9)["pairwise"] is None

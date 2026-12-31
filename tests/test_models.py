"""Tests of constrained models, MANOVA and model building."""

import numpy as np
import pandas as pd
import pytest

import mapu
from mapu._permute import permutation_matrix


@pytest.fixture(scope="module")
def dune():
    return mapu.load_dune()


@pytest.fixture(scope="module")
def env():
    return mapu.load_dune_env()


@pytest.fixture(scope="module")
def model(dune, env):
    return mapu.rda(dune, env[["A1", "Management"]])


def test_permutations_within_strata():
    strata = np.repeat(["a", "b"], [4, 6])
    orders = permutation_matrix(50, 10, strata, rng=0)
    assert orders.shape == (50, 10)
    np.testing.assert_array_equal(np.sort(orders, axis=1), np.tile(range(10), (50, 1)))
    assert np.all(orders[:, :4] < 4) and np.all(orders[:, 4:] >= 4)


@pytest.mark.parametrize(
    "permutations, strata, message",
    [
        (np.zeros((2, 5), int), None, "every permutation"),
        (np.zeros((2, 3), int), None, "3 columns, expected 5"),
        (-1, None, "-1"),
        (2.5, None, "2.5"),
        (9, [1, 2], "expected \\(5,\\)"),
        (9, [1, 1, None, 2, 2], "missing"),
    ],
)
def test_permutation_validation(permutations, strata, message):
    with pytest.raises(ValueError, match=message):
        permutation_matrix(permutations, 5, strata)


def test_model_terms(env):
    terms = mapu.model_terms(env, "A1 + Management*Moisture")
    assert terms.labels == ["A1", "Management", "Moisture", "Management:Moisture"]
    assert len(terms.names) == terms.values.shape[1] == len(terms.assign)
    assert mapu.model_terms(env, ".").labels == list(env.columns)
    with pytest.raises(ValueError, match="nothere"):
        mapu.model_terms(env, "A1 + nothere")


@pytest.mark.parametrize("by", [None, "terms", "margin", "axis", "onedf"])
def test_anova_cca_partitions(model, by):
    table = mapu.anova_cca(model, 49, by=by, rng=1)
    assert table.index[-1] == "Residual"
    assert table["Pr(>F)"].iloc[:-1].between(0.02, 1).all()
    assert np.isnan(table["Pr(>F)"].iloc[-1])
    if by != "margin":  # marginal effects do not add up
        inertia = table.iloc[:, 1].sum()
        np.testing.assert_allclose(inertia, model["tot.chi"])
    pd.testing.assert_frame_equal(table, mapu.anova_cca(model, 49, by=by, rng=1))


def test_anova_cca_validation(model):
    with pytest.raises(ValueError, match="nothing"):
        mapu.anova_cca(model, by="nothing")
    with pytest.raises(ValueError):
        mapu.anova_cca(mapu.rda(np.eye(5)))


def test_adonis2_agrees_with_adonis(dune, env):
    one = mapu.adonis(dune, env["Management"], permutations=9, rng=0)
    table = mapu.adonis2(dune, env, "Management", permutations=9, rng=0)
    np.testing.assert_allclose(table["F"].iloc[0], one["F.Model"])
    np.testing.assert_allclose(table["R2"].sum() - 1, 1)


def test_adonis2_input_types_and_strata(dune, env):
    labelled = mapu.vegdist(dune)
    with pytest.raises(ValueError, match="distance=None"):
        mapu.adonis2(labelled, env)
    options = {"permutations": 19, "by": "terms", "rng": 3}
    tables = [
        mapu.adonis2(x, env, "A1 + Use", method, strata=env["Management"], **options)
        for x, method in (
            (dune, "bray"),
            (dune.to_numpy(), "bray"),
            (labelled, None),
            (mapu.vegdist(dune.to_numpy()), None),
        )
    ]
    for table in tables[1:]:
        pd.testing.assert_frame_equal(tables[0], table)


def test_dbrda_of_euclidean_distances_is_rda(dune, env):
    x = mapu.vegdist(dune, "euclidean")
    distance, linear = mapu.dbrda(x, env[["A1"]]), mapu.rda(dune, env[["A1"]])
    np.testing.assert_allclose(
        distance["CCA"]["eigenvalues"], linear["CCA"]["eigenvalues"]
    )


def test_summaries_add_up(dune, env, model):
    explained = mapu.RsquareAdj(model)
    ratio = model["CCA"]["tot.chi"] / model["tot.chi"]
    np.testing.assert_allclose(explained["r_squared"], ratio)
    assert explained["adj_r_squared"] < explained["r_squared"]
    np.testing.assert_allclose(mapu.eigenvals(model).sum(), model["tot.chi"])
    parts = mapu.inertcomp(model, "sites")
    np.testing.assert_allclose(parts.to_numpy().sum(), model["tot.chi"])
    fit = mapu.goodness(model, display="species")
    assert np.all(np.diff(fit, axis=1) >= -1e-12)


def test_vif_of_orthogonal_and_aliased_variables(dune):
    x = pd.DataFrame({"a": np.tile([-1.0, 1], 10), "b": np.repeat([-1.0, 1], 10)})
    np.testing.assert_allclose(mapu.vif_cca(mapu.rda(dune, x)), 1)
    aliased = mapu.vif_cca(mapu.rda(dune, x.assign(c=x["a"] + x["b"])))
    assert np.isnan(aliased).any()


def test_ordistep_keeps_only_a_real_effect():
    rng = np.random.default_rng(5)
    data = pd.DataFrame(rng.normal(size=(30, 3)), columns=["noise1", "real", "noise2"])
    y = np.outer(data["real"], [3, -2, 4]) + rng.normal(size=(30, 3))
    for direction in ("forward", "both"):
        out = mapu.ordistep(y, data, direction=direction, permutations=199, rng=1)
        assert out["terms"] == ["real"]
    assert mapu.ordiR2step(y, data, permutations=199, rng=1)["terms"] == ["real"]

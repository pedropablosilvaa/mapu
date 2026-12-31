"""Constrained ordination: properties that hold for any data."""

import numpy as np
import pandas as pd
import pytest

import mapu


@pytest.fixture(scope="module")
def dune():
    return mapu.load_dune()


@pytest.fixture(scope="module")
def env():
    return mapu.load_dune_env()


@pytest.mark.parametrize("func", [mapu.rda, mapu.cca])
def test_components_add_up_and_scores_are_orthonormal(func, dune, env):
    out = func(dune, env[["A1", "Management"]], env["Moisture"])
    parts = [out[name]["tot.chi"] for name in ("pCCA", "CCA", "CA")]
    assert sum(parts) == pytest.approx(out["tot.chi"])
    weights = out.get("rowsum", np.ones(20))
    u = np.hstack([out["CCA"]["u"], out["CA"]["u"]])
    np.testing.assert_allclose(
        u.T @ (u * weights[:, None]), np.eye(u.shape[1]), atol=1e-10
    )


def test_factor_equals_its_dummy_variables(dune, env):
    factor = mapu.rda(dune, env["Management"])
    dummies = pd.get_dummies(env["Management"], dtype=float)  # one is redundant
    other = mapu.rda(dune, dummies.to_numpy())
    assert factor["CCA"]["qrank"] == other["CCA"]["qrank"] == 3
    np.testing.assert_allclose(
        factor["CCA"]["eigenvalues"], other["CCA"]["eigenvalues"]
    )


def test_constraint_explained_by_conditions_has_no_effect(dune, env):
    out = mapu.rda(dune, env["A1"], env[["A1"]] * 3 + 1)
    assert out["CCA"]["qrank"] == out["CCA"]["rank"] == 0
    test = mapu.anova_rda(dune, env["A1"], 9, Z=env[["A1"]])
    assert np.isnan(test["F"]) and test["df_model"] == 0


def test_input_is_not_modified(dune, env):
    before, env_before = dune.copy(), env.copy()
    mapu.cca(dune, env)
    pd.testing.assert_frame_equal(dune, before)
    pd.testing.assert_frame_equal(env, env_before)


def test_cca_with_absent_species_and_empty_site(dune):
    padded = dune.assign(absent=0)
    out = mapu.cca(padded)
    np.testing.assert_allclose(out["eigenvalues"], mapu.cca(dune)["eigenvalues"])
    assert (out["CA"]["v"][-1] == 0).all()
    with pytest.raises(ValueError, match=r"\[1\] are empty"):
        mapu.cca([[1, 2], [0, 0], [3, 1]])
    with pytest.raises(ValueError, match="non-negative"):
        mapu.cca([[1, -2], [2, 1]])


def test_rda_scale_ignores_constant_species(dune):
    padded = dune.assign(constant=4)
    assert mapu.rda(padded, scale=True)["tot.chi"] == pytest.approx(dune.shape[1])


def test_predictor_validation(dune, env):
    with pytest.raises(ValueError, match="Y has 5 rows, expected 20"):
        mapu.rda(dune, env["A1"][:5])
    missing = env["A1"].astype(float).copy()
    missing.iloc[3] = np.nan
    with pytest.raises(ValueError, match="Y contains missing"):
        mapu.rda(dune, missing)
    with pytest.raises(ValueError, match="Z contains missing"):
        mapu.rda(dune, env["A1"], pd.Series([None, *"abababababababababa"]))


def test_scores_scaling(dune, env):
    model = mapu.rda(dune, env["A1"])
    for number, name in enumerate(["none", "sites", "species", "symmetric"]):
        np.testing.assert_array_equal(
            mapu.scores(model, scaling=number)["sites"],
            mapu.scores(model, scaling=name)["sites"],
        )
    # One constrained axis: the second one is residual and has no constraints
    out = mapu.scores(model, choices=2)
    assert out["sites"].shape == (20, 2) and out["constraints"].shape == (20, 1)
    with pytest.raises(ValueError, match="'other'"):
        mapu.scores(model, scaling="other")


def test_biplot_scaling_reproduces_the_data(dune):
    """Sites times species is the best approximation of centred data."""
    model = mapu.rda(dune)
    out = mapu.scores(model, model["CA"]["rank"], scaling="sites")
    product = out["sites"] @ out["species"].T
    centred = (dune - dune.mean()).to_numpy()
    ratio = product[centred != 0] / centred[centred != 0]
    np.testing.assert_allclose(ratio, ratio[0])


def test_capscale_of_euclidean_distances_is_rda(dune, env):
    distances = mapu.vegdist(dune, "euclidean")
    np.testing.assert_allclose(
        mapu.capscale(distances, env["Management"])["CCA"]["eigenvalues"],
        mapu.rda(dune, env["Management"])["CCA"]["eigenvalues"],
    )


def test_varpart_fractions_add_up(dune, env):
    sets = [env["A1"], env["Moisture"], env["Management"], env["Manure"]]
    for k in (2, 3, 4):
        table = mapu.varpart(dune, *sets[:k])["fractions"]["R2.adj"]
        parts = table[table.index.str.startswith(("Unique", "Shared", "Unexpl"))]
        assert len(parts) == 2**k
        assert parts.sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="2 to 4"):
        mapu.varpart(dune, env["A1"])
    with pytest.raises(ValueError, match="too many"):
        mapu.varpart(dune, np.eye(20), env["A1"])


def test_anova_rda_detects_effect_and_is_reproducible(dune, env):
    first, second = (mapu.anova_rda(dune, env["Moisture"], 199, rng=4) for _ in "ab")
    assert first == second and first["p_value"] < 0.05
    saturated = mapu.anova_rda(dune, np.eye(20), 9)
    assert np.isnan(saturated["p_value"]) and saturated["df_res"] == 0


def test_tolerance_validation_and_single_occurrence():
    x = np.array([[1, 0], [1, 0], [1, 3]])
    sites = np.array([[-1.0], [0], [1]])
    out = mapu.tolerance(x, sites, np.array([[0.0], [1]]))
    np.testing.assert_allclose(out, [[1], [0]])
    with pytest.raises(ValueError, match="do not match"):
        mapu.tolerance(x, sites[:2], sites[:2])


def test_envfit(dune, env):
    points = mapu.cmdscale(mapu.vegdist(dune))[0]
    table = pd.DataFrame({"axis1": points[:, 0], "constant": 1.0})
    out = mapu.envfit(points, table, 19, rng=0)
    np.testing.assert_allclose(out["vectors"], [[1, 0], [0, 0]], atol=1e-9)
    np.testing.assert_allclose(out["r2"], [1, 0], atol=1e-9)
    assert out["pvals"][0] == 0.05 and np.isnan(out["pvals"][1])
    assert out["factors"] is None
    mixed = mapu.envfit(points, env, 19, rng=0)
    assert list(mixed["factors"]["r2"].index) == [
        "Moisture",
        "Management",
        "Use",
        "Manure",
    ]

"""Tests of external fits and nonmetric scaling, with and without numba."""

import numpy as np
import pandas as pd
import pytest

import mapu
from mapu import _compiled, _nullmodels, mds


@pytest.fixture(scope="module")
def dune():
    return mapu.load_dune()


@pytest.fixture(scope="module")
def env():
    return mapu.load_dune_env()


@pytest.fixture(scope="module")
def nmds(dune):
    return mapu.metaMDS(dune, rng=1)


@pytest.fixture
def interpreted(monkeypatch):
    """Run as if numba was not installed."""
    monkeypatch.setattr(_compiled, "HAVE_NUMBA", False)
    for name, value in list(vars(_compiled).items()):
        if hasattr(value, "py_func"):
            monkeypatch.setattr(_compiled, name, value.py_func)
    steps = {name: getattr(_compiled, name) for name in _nullmodels._SEQUENTIAL}
    monkeypatch.setattr(_nullmodels, "_SEQUENTIAL", steps)


def test_nmds_does_not_depend_on_numba(dune, nmds, interpreted):
    other = mapu.metaMDS(dune, rng=1)
    np.testing.assert_allclose(other["stress"], nmds["stress"], rtol=1e-8)
    np.testing.assert_allclose(other["points"], nmds["points"], atol=1e-4)


@pytest.mark.parametrize(
    "method", ["quasiswap", "quasiswap_count", "swap", "tswap", "swap_count"]
)
def test_null_models_do_not_depend_on_numba(method, dune, request):
    x = _nullmodels.prepare(dune.to_numpy(), method)

    def draw():
        rng = np.random.default_rng(3)
        return list(_nullmodels.simulate(x, method, 3, rng, burnin=5, thin=7))

    first = draw()
    request.getfixturevalue("interpreted")
    np.testing.assert_array_equal(first, draw())


@pytest.mark.parametrize("form", [1, 2])
@pytest.mark.parametrize("weak, linear", [(True, False), (False, False), (True, True)])
def test_stress_gradient(form, weak, linear):
    rng = np.random.default_rng(0)
    # Rounded, so that there are ties
    shepard = mds._Shepard(np.round(rng.random(45), 1), form, weak, linear)
    ties = shepard.starts, form, weak, linear
    args = (2, shepard.ii, shepard.jj, shepard.diss, *ties)
    x = rng.normal(size=20)
    value, grad = _compiled.stress_loops(x, *args)
    other_value, other_grad = mds._stress_arrays(x, 2, shepard)
    np.testing.assert_allclose(value, other_value)
    np.testing.assert_allclose(grad, other_grad, atol=1e-12)
    step = 1e-6 * np.eye(20)
    numeric = [
        (
            _compiled.stress_loops(x + s, *args)[0]
            - _compiled.stress_loops(x - s, *args)[0]
        )
        / 2e-6
        for s in step
    ]
    np.testing.assert_allclose(grad, numeric, atol=1e-6)


def test_metaMDS_result(dune, nmds):
    assert nmds["points"].shape == (20, 2)
    assert list(nmds["species"].index) == list(dune.columns)
    np.testing.assert_allclose(nmds["points"].mean(axis=0), 0, atol=1e-12)
    residual = nmds["dist"] - nmds["dhat"]
    stress = np.sqrt(np.sum(residual**2) / np.sum(nmds["dist"] ** 2))
    np.testing.assert_allclose(stress, nmds["stress"])
    given = mapu.metaMDS(mapu.vegdist(dune), distance=None, rng=1)
    assert given["species"] is None
    np.testing.assert_allclose(given["stress"], nmds["stress"], rtol=1e-6)


def test_goodness_and_stressplot(nmds):
    points = mapu.goodness(nmds)
    np.testing.assert_allclose(np.sum(points**2), nmds["stress"] ** 2)
    out = mapu.stressplot(nmds, plot=False)
    np.testing.assert_allclose(out["nonmetric_r2"], 1 - nmds["stress"] ** 2)


def test_monoMDS_recovers_a_map():
    points = np.random.default_rng(1).normal(size=(12, 2))
    out = mapu.monoMDS(mapu.vegdist(points, "euclidean"), y=points + 0.01)
    assert out["stress"] < 1e-3
    with pytest.raises(ValueError, match="symmetric"):
        mapu.monoMDS(np.arange(9.0).reshape(3, 3))


def test_MDSrotate_puts_variable_on_first_axis(nmds, env):
    moisture = env["Moisture"].astype(float)
    turned = mapu.MDSrotate(nmds, moisture)
    np.testing.assert_allclose(
        mapu.vegdist(turned["points"], "euclidean"),
        mapu.vegdist(nmds["points"], "euclidean"),
    )
    # The variable increases along the first axis only
    centred = moisture - moisture.mean()
    slope = np.linalg.lstsq(turned["points"], centred, rcond=None)[0]
    assert slope[0] > 0 and abs(slope[1]) < 1e-10


def test_protest(dune):
    points = mapu.cmdscale(mapu.vegdist(dune))[0]
    turn = np.array([[0.0, -3.0], [3.0, 0.0]])
    same = mapu.protest(points, points @ turn + 5, 99, rng=0)
    np.testing.assert_allclose(same["statistic"], 1)
    assert same["p_value"] == 0.01 and same["permutations"] == 99
    noise = mapu.protest(points, np.random.default_rng(1).normal(size=(20, 2)), 99)
    assert noise["statistic"] < 0.8


def test_envfit_separates_factors(nmds, env):
    out = mapu.envfit(nmds["points"], env[["A1", "Management"]], 49, rng=0)
    assert out["vectors"].shape == (1, 2)
    centroids = out["factors"]["centroids"]
    member = (env["Management"] == "BF").to_numpy()
    np.testing.assert_allclose(centroids.iloc[0], nmds["points"][member].mean(axis=0))
    pd.testing.assert_series_equal(out["factors"]["pvals"], out.factors["pvals"])


def test_ordisurf_of_a_plane_is_the_plane():
    points = np.random.default_rng(2).normal(size=(40, 2))
    y = 3 + 2 * points[:, 0] - points[:, 1]
    for knots in (10, 1, 2):
        out = mapu.ordisurf(points, y, knots=knots)
        np.testing.assert_allclose(out["fitted"], y, atol=1e-3)
    with pytest.raises(ValueError, match="knots"):
        mapu.ordisurf(points, y, knots=-1)

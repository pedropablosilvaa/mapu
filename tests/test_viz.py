"""Plots draw the right geometry on the right axes."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import mapu  # noqa: E402

SQUARE = np.array([[0, 0], [2, 0], [2, 2], [0, 2], [1, 1]], dtype=float)
POINTS = np.vstack([SQUARE, SQUARE + 10])
GROUPS = ["a"] * 5 + ["b"] * 5


@pytest.fixture
def ax():
    figure, axes = plt.subplots()
    yield axes
    plt.close(figure)


def test_ordihull_and_skipped_groups(ax):
    line = [[0, 0], [1, 1], [2, 2]]
    points = np.vstack([POINTS, line, [[5, 5]]])
    assert mapu.ordihull(points, GROUPS + ["line"] * 3 + ["one"], ax=ax) is ax
    fills = ax.patches[::2]
    assert len(fills) == 2
    corners = {tuple(p) for p in fills[0].get_xy()}
    assert corners == {(0, 0), (2, 0), (2, 2), (0, 2)}


def test_ordiellipse_radius(ax):
    mapu.ordiellipse(POINTS, GROUPS, ax=ax)
    first = ax.patches[0]
    np.testing.assert_allclose(first.center, [1, 1])
    assert first.width == pytest.approx(2)  # variance is 1 on both axes
    mapu.ordiellipse(POINTS, GROUPS, ax=ax, kind="se", conf=0.95)
    chi = np.sqrt(-2 * np.log(0.05))  # quantile with 2 degrees of freedom
    assert ax.patches[4].width == pytest.approx(2 * chi / np.sqrt(5))
    with pytest.raises(ValueError, match="'ehull'"):
        mapu.ordiellipse(POINTS, GROUPS, ax=ax, kind="ehull")
    with pytest.raises(ValueError, match="95"):
        mapu.ordiellipse(POINTS, GROUPS, ax=ax, conf=95)


def test_ordiellipse_orientation(ax):
    points = np.array([[0, 0], [1, 1.1], [2, 1.9], [3, 3]])
    mapu.ordiellipse(points, ["a"] * 4, ax=ax)
    ellipse = ax.patches[0]
    assert ellipse.width > ellipse.height
    assert ellipse.angle % 180 == pytest.approx(45, abs=2)


def test_ordispider(ax):
    mapu.ordispider(POINTS, GROUPS, ax=ax)
    segments = ax.collections[1].get_segments()
    assert len(segments) == 5
    np.testing.assert_allclose([s[0] for s in segments], [[11, 11]] * 5)
    np.testing.assert_allclose([s[1] for s in segments], SQUARE + 10)


@pytest.mark.parametrize("func", [mapu.ordihull, mapu.ordiellipse, mapu.ordispider])
def test_group_validation(func, ax):
    with pytest.raises(ValueError, match="length 2, expected 10"):
        func(POINTS, ["a", "b"], ax=ax)
    with pytest.raises(ValueError, match="2 dimensions"):
        func(POINTS[:, 0], GROUPS, ax=ax)


def test_plot_rad_of_radfit(ax):
    counts = mapu.load_dune().iloc[0]
    fit = mapu.radfit(counts)
    assert mapu.plot_rad(fit, ax=ax) is ax
    assert len(ax.lines) == fit["models"].shape[1]
    observed = np.asarray(ax.collections[0].get_offsets())[:, 1]
    np.testing.assert_array_equal(observed, np.sort(counts[counts > 0])[::-1])
    with pytest.raises(ValueError, match="'Rank'"):
        mapu.plot_rad(pd.DataFrame({"x": [1]}), ax=ax)

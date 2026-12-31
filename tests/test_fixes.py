"""Behaviour that parity with vegan on ``dune`` does not show."""

import numpy as np
import pandas as pd
import pytest

import mapu

GROUPS = np.repeat(["a", "b"], 10)


@pytest.fixture(scope="module")
def dune():
    return mapu.load_dune()


@pytest.mark.parametrize(
    "func, options",
    [
        (mapu.adonis, {"rng": 1}),
        (mapu.anosim, {"rng": 1}),
        (mapu.mrpp, {"rng": 1}),
        (mapu.betadisper, {}),
    ],
)
def test_dataframe_and_array_agree(func, options, dune):
    from_frame = func(dune, GROUPS, **options)
    from_array = func(dune.to_numpy(), GROUPS, **options)
    for key, value in from_frame.items():
        np.testing.assert_array_equal(value, from_array[key])


def test_betadisper_single_site_group_and_validation(dune):
    groups = np.array(["a"] + ["b"] * 19)
    assert mapu.betadisper(dune, groups)["distances"][0] == 0
    with pytest.raises(ValueError, match="mean"):
        mapu.betadisper(dune, groups, type="mean")
    with pytest.raises(ValueError, match="length 3"):
        mapu.betadisper(dune, groups[:3])


def test_beals_ignores_empty_site_and_absent_species():
    x = np.array([[1, 1, 0], [0, 0, 0], [1, 0, 0]])
    np.testing.assert_allclose(
        mapu.beals(x), [[0.75 + 0.25, 0.75, 0], [0] * 3, [1, 0.5, 0]]
    )


def test_coverscale_labels_and_errors(dune):
    out = mapu.coverscale(dune, "hill")
    assert out.columns.equals(dune.columns) and out.index.equals(dune.index)
    with pytest.raises(ValueError, match="scale"):
        mapu.coverscale([1], "unknown")
    for bad in (-1, 101, np.nan):
        with pytest.raises(ValueError, match="cover"):
            mapu.coverscale([bad])


def test_decostand_default_margin_can_be_overridden(dune):
    assert (mapu.decostand(dune, "max").max(axis=0) == 1).all()
    assert (mapu.decostand(dune, "max", margin=1).max(axis=1) == 1).all()
    with pytest.raises(ValueError, match="margin"):
        mapu.decostand(dune, "max", margin=3)


def test_dispweight_only_weights_overdispersed_species():
    x = np.column_stack(
        [np.r_[40, np.zeros(9)], np.full(10, 4), np.eye(10)[0], np.zeros(10)]
    )
    out = mapu.dispweight(x, rng=1)
    np.testing.assert_allclose(out["weights"], [1 / 40, 1, 1, 1])
    assert out["p"][2] == 1  # one individual is always in a single site
    with pytest.raises(ValueError, match="integer"):
        mapu.dispweight(x + 0.5)


def test_tsallis_handles_empty_site():
    x = np.array([[1, 1, 0], [2, 0, 0]])
    np.testing.assert_allclose(
        mapu.tsallis(x, [0, 1, 2]), [[1, np.log(2), 0.5], [0] * 3]
    )


def test_tsallisaccum_single_scale_and_norm(dune):
    out = mapu.tsallisaccum(dune, permutations=3, scales=2, norm=True)["mean"]
    expected = mapu.tsallis(dune.sum().to_numpy()[None], 2, norm=True)[0]
    assert out.iloc[-1, 0] == pytest.approx(expected)


def test_multipart_of_disjoint_groups_is_their_number():
    x = np.array([[5, 5, 0, 0], [0, 0, 5, 5]])
    for index in ("shannon", "simpson"):
        out = mapu.multipart(x, index, ["a", "b"])
        assert (out["alpha"], out["beta"]) == pytest.approx((2, 2))
    with pytest.raises(ValueError, match="index"):
        mapu.multipart(x, "other", ["a", "b"])


def test_rad_models_recover_exact_series_and_ignore_absent_species():
    geometric = 1000 * 0.5 ** np.arange(12)
    fitted = mapu.rad_preempt(np.r_[geometric, 0, 0])[0]
    np.testing.assert_allclose(fitted[:12], geometric, rtol=2e-2)
    zipf = 100 / np.arange(1, 11) ** 1.5
    np.testing.assert_allclose(mapu.rad_zipf(zipf), zipf)
    assert mapu.radfit(np.r_[zipf, 0, 0])["models"].shape == (10, 3)


@pytest.mark.parametrize("func", [mapu.rad_preempt, mapu.rad_zipf])
def test_rad_models_with_one_species(func):
    assert np.ravel(func(np.array([7.0])))[0] == 7


def test_isomap_rejects_fragmented_data_and_keeps_duplicates():
    line = np.array([[0.0], [1], [10], [11]])
    with pytest.raises(ValueError, match="fragmented"):
        mapu.isomap(mapu.vegdist(line, "euclidean"), k=1)
    twins = np.array([[0.0], [0], [1], [2]])
    paths = mapu.isomap(mapu.vegdist(twins, "euclidean"), k=2, ndim=1)["dist"]
    np.testing.assert_allclose(paths[0], [0, 0, 1, 2], atol=1e-12)


def test_metamds_is_reproducible_centred_and_leaves_input_alone(dune):
    before = dune.copy()
    first, second = (mapu.metaMDS(dune, n_init=2, rng=3) for _ in range(2))
    np.testing.assert_array_equal(first["points"], second["points"])
    np.testing.assert_allclose(first["points"].mean(axis=0), 0, atol=1e-12)
    pd.testing.assert_frame_equal(dune, before)


def test_metamds_recovers_a_plane():
    xy = np.random.default_rng(0).uniform(size=(15, 2))
    out = mapu.metaMDS(xy, distance="euclidean", autotransform=False, rng=0)
    assert out["stress"] < 0.01


def test_prc_needs_two_treatments(dune):
    with pytest.raises(ValueError, match="2 levels"):
        mapu.prc(dune, ["a"] * 20, GROUPS)

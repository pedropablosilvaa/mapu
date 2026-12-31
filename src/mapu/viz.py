from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import ConvexHull
from scipy.stats import chi2
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse
from typing import Iterator, List, Optional, Tuple, Union


def ordiplot(
    points: np.ndarray,
    groups: Optional[Union[List, pd.Series, np.ndarray]] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "Ordination Plot",
    cmap: str = "tab10",
    **kwargs,
) -> plt.Axes:
    """
    Base plot for ordination results (NMDS, PCA, RDA, etc.).
    Mimics `vegan::ordiplot`.

    Parameters
    ----------
    points : np.ndarray
        Coordinates of the points.
    groups : array-like, optional
        Grouping categories for coloring.
    ax : plt.Axes, optional
        Matplotlib axes to plot on.
    title : str
        Title of the plot.
    cmap : str
        Seaborn palette name for coloring groups.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    points = np.asarray(points)
    if points.shape[1] < 2:
        raise ValueError("points must have at least 2 dimensions")

    x, y = points[:, 0], points[:, 1]

    if groups is not None:
        sns.scatterplot(x=x, y=y, hue=groups, palette=cmap, ax=ax, **kwargs)
    else:
        ax.scatter(x, y, c="black", **kwargs)

    ax.set_title(title)
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")

    return ax


def _by_group(points, groups, cmap) -> Iterator[Tuple[np.ndarray, tuple]]:
    """Points on the first two axes and the colour of each group."""
    points, groups = np.asarray(points, dtype=float), np.asarray(groups)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError("points must have at least 2 dimensions")
    if len(groups) != len(points):
        raise ValueError(f"groups has length {len(groups)}, expected {len(points)}")
    names = np.unique(groups)
    for name, color in zip(names, sns.color_palette(cmap, len(names))):
        yield points[groups == name, :2], color


def _add_shape(ax, make, color, alpha, **kwargs):
    """Draw a patch as a transparent fill with a solid outline."""
    ax.add_patch(make(fill=True, alpha=alpha, color=color, **kwargs))
    ax.add_patch(make(fill=False, color=color))
    ax.autoscale_view()


def ordihull(
    points: np.ndarray,
    groups: Union[List, pd.Series, np.ndarray],
    ax: Optional[plt.Axes] = None,
    alpha: float = 0.2,
    cmap: str = "tab10",
    **kwargs,
) -> plt.Axes:
    """
    Add convex hulls of groups to an ordination plot.

    Mimics `vegan::ordihull`.

    Parameters
    ----------
    points : array-like
        Ordination scores; the first two axes are used.
    groups : array-like
        Group of each point. Groups with fewer than 3 points, or with all
        points on a line, are skipped.
    ax : matplotlib Axes, optional
        Axes to draw on, by default the current ones.
    alpha : float, default 0.2
        Opacity of the fill.
    cmap : str, default "tab10"
        Seaborn palette.
    **kwargs
        Passed to the filled polygon.
    """
    ax = plt.gca() if ax is None else ax
    for pts, color in _by_group(points, groups, cmap):
        if np.linalg.matrix_rank(pts - pts.mean(axis=0)) < 2:
            continue
        corners = pts[ConvexHull(pts).vertices]
        _add_shape(ax, partial(plt.Polygon, corners), color, alpha, **kwargs)
    return ax


def ordiellipse(
    points: np.ndarray,
    groups: Union[List, pd.Series, np.ndarray],
    ax: Optional[plt.Axes] = None,
    alpha: float = 0.2,
    cmap: str = "tab10",
    kind: str = "sd",
    conf: Optional[float] = None,
    **kwargs,
) -> plt.Axes:
    """
    Add dispersion ellipses of groups to an ordination plot.

    Mimics `vegan::ordiellipse` without its enclosing ellipses ("ehull").

    Parameters
    ----------
    points : array-like
        Ordination scores; the first two axes are used.
    groups : array-like
        Group of each point. Groups with fewer than 3 points are skipped.
    ax : matplotlib Axes, optional
        Axes to draw on, by default the current ones.
    alpha : float, default 0.2
        Opacity of the fill.
    cmap : str, default "tab10"
        Seaborn palette.
    kind : str, default "sd"
        "sd" for the standard deviation of points, or "se" for the standard
        error of their mean.
    conf : float, optional
        Confidence level, such as 0.95. By default ellipses have a radius of
        one standard deviation or error.
    **kwargs
        Passed to the filled ellipse.
    """
    if kind not in ("sd", "se"):
        raise ValueError(f"kind must be 'sd' or 'se', got {kind!r}")
    if conf is not None and not 0 < conf < 1:
        raise ValueError(f"conf must be between 0 and 1, got {conf}")
    ax = plt.gca() if ax is None else ax
    for pts, color in _by_group(points, groups, cmap):
        n = len(pts)
        if n < 3:
            continue
        cov = np.cov(pts, rowvar=False)
        if kind == "se":
            cov = cov / n
        radius = 1.0 if conf is None else np.sqrt(chi2.ppf(conf, 2))
        values, vectors = np.linalg.eigh(cov)
        width, height = 2 * radius * np.sqrt(np.maximum(values[::-1], 0))
        angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
        shape = partial(Ellipse, pts.mean(axis=0), width, height, angle=angle)
        _add_shape(ax, shape, color, alpha, **kwargs)
    return ax


def ordispider(
    points: np.ndarray,
    groups: Union[List, pd.Series, np.ndarray],
    ax: Optional[plt.Axes] = None,
    cmap: str = "tab10",
    **kwargs,
) -> plt.Axes:
    """
    Add lines from each point to the centroid of its group.

    Mimics `vegan::ordispider`.

    Parameters
    ----------
    points : array-like
        Ordination scores; the first two axes are used.
    groups : array-like
        Group of each point.
    ax : matplotlib Axes, optional
        Axes to draw on, by default the current ones.
    cmap : str, default "tab10"
        Seaborn palette.
    **kwargs
        Passed to the line collections, one for each group.
    """
    ax = plt.gca() if ax is None else ax
    for pts, color in _by_group(points, groups, cmap):
        centroid = pts.mean(axis=0)
        lines = [(centroid, point) for point in pts]
        ax.add_collection(LineCollection(lines, colors=[color], **kwargs))
    ax.autoscale_view()
    return ax


def plot_specaccum(
    spec_result: dict, ax: Optional[plt.Axes] = None, **kwargs
) -> plt.Axes:
    """
    Plot species accumulation curves with standard deviation.
    Mimics `plot.specaccum` in vegan.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    sites = spec_result["sites"]
    richness = spec_result["richness"]
    sd = spec_result.get("sd", None)

    ax.plot(sites, richness, color="black", label="Richness", **kwargs)

    if sd is not None:
        ax.fill_between(
            sites, richness - sd, richness + sd, alpha=0.2, color="blue", label="±1 SD"
        )

    ax.set_xlabel("Number of Sites")
    ax.set_ylabel("Species Richness")
    ax.set_title("Species Accumulation Curve")
    ax.legend()

    return ax


def plot_rad(
    rad_result: Union[dict, pd.DataFrame], ax: Optional[plt.Axes] = None, **kwargs
) -> plt.Axes:
    """
    Plot observed and fitted rank-abundance distributions.

    Mimics `plot.radfit` in vegan.

    Parameters
    ----------
    rad_result : dict or DataFrame
        Result of :func:`radfit`, or a table with columns "Rank", "Observed"
        and one for each model.
    ax : matplotlib Axes, optional
        Axes to draw on, by default new ones.
    **kwargs
        Passed to the lines of the models.
    """
    if isinstance(rad_result, dict):
        table = rad_result["models"].copy()
        table.insert(0, "Observed", rad_result["observed"])
        table.insert(0, "Rank", table.index)
        rad_result = table
    if "Rank" not in rad_result.columns or "Observed" not in rad_result.columns:
        raise ValueError("rad_result must contain 'Rank' and 'Observed' columns")
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))

    rank = rad_result["Rank"]
    ax.scatter(rank, rad_result["Observed"], color="black", label="Observed", zorder=5)
    models = [c for c in rad_result.columns if c not in ("Rank", "Observed")]
    for name, color in zip(models, sns.color_palette("Set1", len(models))):
        ax.plot(rank, rad_result[name], label=name, color=color, **kwargs)

    ax.set_yscale("log")
    ax.set_xlabel("Rank")
    ax.set_ylabel("Abundance")
    ax.set_title("Rank-Abundance Distribution")
    ax.legend()
    return ax

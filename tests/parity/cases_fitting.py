"""Parity cases for external fits, Procrustes tests and MDS diagnostics."""

from __future__ import annotations

from .case import Case

_PCOA = "m.cmdscale(m.vegdist(X))[0]"
_R_NMDS = "{{set.seed(1); o <- metaMDS(dune, trace=0, trymax=50); {}}}"
_NMDS = "m.metaMDS(dune, trymax=20, rng=1)"
# Scores of a cca, whose sites have weights
_R_CCA = "scores(cca(dune), display='sites', scaling=1)"
_CCA = "m.scores(m.cca(dune), scaling='sites')['sites']"


def _surface(suffix: str, y: str, r: str = "", py: str = "", rtol=1e-3) -> list:
    """Surface at the sites and on the grid."""
    # The sign of an axis is arbitrary, and the grid depends on it
    fit = (
        "ordisurf({p <- cmdscale(vegdist(dune)); sweep(p, 2, sign(p[1, ]), '*')},"
        f" envnum${y}, plot=FALSE{r})"
    )
    ours = f"(lambda p: m.ordisurf(p * np.sign(p[0]), envnum['{y}']{py}))({_PCOA})"
    return [
        Case(
            f"ordisurf-{suffix}",
            "ordisurf",
            f"with({fit}, c(fitted.values, sum(edf) - 1))",
            f"(lambda s: np.r_[s['fitted'], s['edf']])({ours})",
            rtol=rtol,
            atol=1e-3,
        ),
        Case(
            f"ordisurf-{suffix}-grid",
            "ordisurf",
            f"{fit}$grid$z",
            f"(lambda s: s['z'])({ours})",
            rtol=rtol,
            atol=1e-3,
        ),
    ]


FITTING = [
    *[
        Case(
            f"envfit-factors{suffix}",
            "envfit",
            f"with(envfit({r_x}, dune.env[c('A1', 'Management', 'Use')],"
            f" permutations=perms{r_w}), c(vectors$r, vectors$pvals, factors$r,"
            " factors$pvals, abs(factors$centroids)))",
            "(lambda e: np.r_[e['r2'], e['pvals'], e['factors']['r2'],"
            " e['factors']['pvals'],"
            " np.abs(e['factors']['centroids']).to_numpy().ravel(order='F')])"
            f"(m.envfit({x}, env[['A1', 'Management', 'Use']], perms{w}))",
        )
        for suffix, r_x, r_w, x, w in (
            ("", "cmdscale(vegdist(dune))", "", _PCOA, ""),
            (
                "-weighted",
                _R_CCA,
                ", w=weights(cca(dune))",
                _CCA,
                ", weights=X.sum(axis=1)",
            ),
        )
    ],
    Case(
        "envfit-vectors-weighted",
        "envfit",
        f"abs(envfit({_R_CCA}, envnum, permutations=perms,"
        " w=weights(cca(dune)))$vectors$arrows)",
        f"np.abs(m.envfit({_CCA}, envnum, 9, weights=X.sum(axis=1))['vectors'])",
    ),
    *[
        Case(
            f"protest{suffix}",
            "protest",
            f"with(protest(cmdscale(vegdist(dune)), {r}, permutations=perms),"
            " c(t0, ss, signif))",
            "(lambda p: [p['statistic'], p['m2'], p['p_value']])"
            f"(m.protest({_PCOA}, {py}, perms))",
        )
        for suffix, r, py in (
            ("", "cmdscale(dist(dune))", "m.cmdscale(m.vegdist(X, 'euclidean'))[0]"),
            ("-environment", "envnum[, 2:3]", "envnum.iloc[:, 1:]"),
        )
    ],
    *_surface("A1", "A1"),
    *_surface("Moisture", "Moisture"),
    *_surface("no-select", "Moisture", ", select=FALSE", ", select=False"),
    *_surface("knots-15", "Moisture", ", knots=15", ", knots=15"),
    *_surface("plane", "Moisture", ", knots=1", ", knots=1", rtol=1e-6),
    *_surface("quadratic", "Moisture", ", knots=2", ", knots=2", rtol=1e-6),
    # -- multidimensional scaling ---------------------------------------------
    Case(
        "metaMDS-half-change",
        "metaMDS",
        _R_NMDS.format("dist(o$points)"),
        f"m.vegdist({_NMDS}['points'], 'euclidean')",
        rtol=1e-2,
        atol=1e-2,
    ),
    Case(
        "metaMDS-species",
        "metaMDS",
        _R_NMDS.format("dist(o$species)"),
        f"m.vegdist({_NMDS}['species'].to_numpy(), 'euclidean')",
        rtol=1e-2,
        atol=1e-2,
    ),
    Case(
        "metaMDS-euclidean-scale",
        "metaMDS",
        "{set.seed(1); max(dist(metaMDS(dune, 'euclidean', autotransform=FALSE,"
        " trace=0)$points))}",
        "m.vegdist(m.metaMDS(X, 'euclidean', autotransform=False, rng=1)['points'],"
        " 'euclidean').max()",
    ),
    *[
        Case(
            f"monoMDS-{suffix}",
            "monoMDS",
            "{set.seed(1); d <- vegdist(dune); min(sapply(1:40, function(i)"
            f" monoMDS(d, maxit=2000, smin=1e-7, sfgrmin=1e-9{r})$stress))}}",
            "min(m.monoMDS(m.vegdist(X), rng=i, max_iter=2000"
            f"{py})['stress'] for i in range(40))",
            rtol=1e-3,
        )
        for suffix, r, py in (
            ("global", "", ""),
            ("stress2", ", stress=2", ", stress=2"),
            ("strong-ties", ", weakties=FALSE", ", weakties=False"),
            ("linear", ", model='linear'", ", model='linear'"),
            ("3-axes", ", k=3", ", k=3"),
        )
    ],
    Case(
        "stressplot",
        "stressplot",
        _R_NMDS.format(
            "pdf(NULL); s <- stressplot(o); c(1 - sum((s$y-s$yf)^2)/sum(s$y^2),"
            " cor(s$y, s$yf)^2)"
        ),
        f"(lambda s: [s['nonmetric_r2'], s['linear_r2']])(m.stressplot({_NMDS},"
        " plot=False))",
        rtol=1e-4,
    ),
    Case(
        "goodness-metaMDS",
        "goodness",
        _R_NMDS.format("goodness(o)"),
        f"m.goodness({_NMDS})",
        rtol=1e-2,
        atol=1e-3,
    ),
    Case(
        "MDSrotate",
        "MDSrotate",
        _R_NMDS.format("abs(MDSrotate(o, envnum$Moisture)$points)"),
        f"np.abs(m.MDSrotate({_NMDS}, envnum['Moisture'])['points'])",
        rtol=1e-2,
        atol=1e-2,
    ),
]

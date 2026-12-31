"""Parity cases for DCA, nestedness, trees, species curves and Mantel tests."""

from __future__ import annotations

from .case import Case

_BETA = (
    "w -1 c wb r I e t me j sor m -2 co cc g -3 l 19 hk rlb sim gl z".split()
)  # vegan's order
_TREE = "linkage(m.vegdist(X.T, 'euclidean'), 'average')"
_R_TREE = "hclust(dist(t(dune)), 'average')"
_R_TAXA = (
    "data.frame(g=rep(1:15, each=2), f=rep(1:6, each=5), o=rep(1:2, each=15), k=1)"
)
_TAXA = (
    "pd.DataFrame({'g': np.repeat(np.arange(15), 2), 'f': np.repeat(np.arange(6), 5),"
    " 'o': np.repeat([0, 1], 15), 'k': 1})"
)
_R_LEVELS = "data.frame(site=1:20, block=rep(1:4, each=5), all=1)"
_LEVELS = "pd.DataFrame({'site': range(20), 'block': np.repeat(range(4), 5), 'all': 1})"


def _decorana(suffix: str, r: str = "", py: str = "") -> list:
    fit, ours = f"decorana(dune{r})", f"m.decorana(dune{py})"
    values = "c(evals, totchi, origin{})".format("" if "ira" in r else ", evals.ortho")
    keys = ["evals", "totchi", "origin"] + ([] if "ira" in r else ["evals_ortho"])
    # The method stops iterating at a residual of 5e-6
    return [
        Case(
            f"decorana-{suffix}",
            "decorana",
            f"with({fit}, {values})",
            f"(lambda d: np.hstack([d[k] for k in {keys}]))({ours})",
            rtol=1e-6,
            atol=1e-6,
        ),
        Case(
            f"decorana-{suffix}-scores",
            "decorana",
            f"with({fit}, rbind(rproj, cproj))",
            f"(lambda d: np.vstack([d['rproj'], d['cproj']]))({ours})",
            rtol=1e-6,
            atol=1e-6,
        ),
    ]


COMMUNITY = [
    *_decorana("default"),
    *_decorana("downweighted", ", iweigh=1", ", iweigh=True"),
    *_decorana("orthogonal", ", ira=1", ", ira=True"),
    *_decorana("not-rescaled", ", iresc=0", ", iresc=0"),
    *_decorana("short", ", mk=15, iresc=2, short=3", ", mk=15, iresc=2, short=3"),
    *_decorana(
        "transformed",
        ", before=c(1, 5, 9), after=c(1, 3, 4)",
        ", before=[1, 5, 9], after=[1, 3, 4]",
    ),
    Case("downweight", "downweight", "downweight(dune)", "m.downweight(dune)"),
    # -- beta diversity -------------------------------------------------------
    *[
        Case(
            f"betadiver-{name}",
            "betadiver",
            f"betadiver(dune, {name!r})",
            f"m.betadiver(X, {name!r})",
        )
        for name in _BETA
    ],
    Case(
        "betadiver-abc",
        "betadiver",
        "unlist(betadiver(dune))",
        "np.concatenate(list(m.betadiver(X).values()))",
    ),
    Case(
        "betadiver-ordered",
        "betadiver",
        "betadiver(dune, 'rlb', order=TRUE)",
        "m.betadiver(X, 'rlb', order=True)",
    ),
    # -- nestedness -----------------------------------------------------------
    Case(
        "nestedchecker",
        "nestedchecker",
        "with(nestedchecker(dune), c(statistic, C.score))",
        "list(m.nestedchecker(dune).values())",
    ),
    Case(
        "nestedn0",
        "nestedn0",
        "with(nestedn0(dune), c(statistic, n0, spmin))",
        "np.hstack(list(m.nestedn0(dune).values()))",
    ),
    Case(
        "nesteddisc",
        "nesteddisc",
        "{set.seed(1); nesteddisc(dune, niter=2000)$statistic}",
        "m.nesteddisc(dune, niter=2000, rng=1)['discrepancy']",
    ),
    Case(
        "nestedtemp",
        "nestedtemp",
        "{set.seed(1); t <- replicate(300, unlist(nestedtemp(dune)[c('statistic',"
        " 'fill', 'p')])); rowMeans(t)}",
        "np.mean([[t[k] for k in ('temperature', 'fill', 'p')] for t in"
        " (m.nestedtemp(dune, rng=i) for i in range(300))], axis=0)",
        rtol=2e-3,  # ties are broken at random
    ),
    Case(
        "nestedbetasor",
        "nestedbetasor",
        "nestedbetasor(dune)",
        "list(m.nestedbetasor(dune).values())",
    ),
    Case(
        "nestedbetajac",
        "nestedbetajac",
        "nestedbetajac(dune)",
        "list(m.nestedbetajac(dune).values())",
    ),
    *[
        Case(
            f"raupcrick{suffix}",
            "raupcrick",
            f"{{set.seed(1); raupcrick(dune, nsimul=9999{r})}}",
            f"m.raupcrick(X, nsimul=9999{py}, rng=1)",
            rtol=0,
            atol=0.03,  # standard error of 0.005 on each side, 190 values
        )
        for suffix, r, py in (
            ("", "", ""),
            ("-chase", ", chase=TRUE", ", chase=True"),
            ("-r2", ", null='r2'", ", null='r2'"),
        )
    ],
    *[
        Case(
            f"oecosimu-{null}",
            "oecosimu",
            f"{{set.seed(1); oecosimu(dune, nestedchecker, {null!r}, nsimul=2000"
            f"{thin})$oecosimu$means}}",
            "m.oecosimu(dune, lambda x: m.nestedchecker(x)['checkerboards'],"
            f" {null!r}, 2000{thin}, rng=1)['means']",
            rtol=0.01,
        )
        for null, thin in (("r1", ""), ("r2", ""), ("curveball", ", thin=20"))
    ],
    Case(
        "hiersimu",
        "hiersimu",
        "{set.seed(1); h <- hiersimu(dune, "
        + _R_LEVELS
        + ", diversity, nsimul=999); c(h$statistic, h$oecosimu$means)}",
        "(lambda h: np.r_[h['statistic'], h['means']])(m.hiersimu(dune, "
        + _LEVELS
        + ", m.diversity, nsimul=999, rng=1))",
        rtol=2e-3,
    ),
    Case(
        "hiersimu-relative",
        "hiersimu",
        f"hiersimu(dune, {_R_LEVELS}, diversity, relative=TRUE, nsimul=9)$statistic",
        f"m.hiersimu(dune, {_LEVELS}, m.diversity, relative=True,"
        " nsimul=9)['statistic']",
    ),
    # -- trees ----------------------------------------------------------------
    *[
        Case(
            f"taxa2dist{suffix}",
            "taxa2dist",
            f"as.matrix(taxa2dist({_R_TAXA}{r}))",
            f"m.taxa2dist({_TAXA}{py})",
        )
        for suffix, r, py in (
            ("", "", ""),
            ("-varstep", ", varstep=TRUE", ", varstep=True"),
            ("-unchecked", ", check=FALSE", ", check=False"),
        )
    ],
    Case(
        "treeheight", "treeheight", f"treeheight({_R_TREE})", f"m.treeheight({_TREE})"
    ),
    Case(
        "treeheight-spantree",
        "treeheight",
        "treeheight(spantree(vegdist(dune)))",
        "m.treeheight(m.spantree(m.vegdist(X)))",
    ),
    Case(
        "treedive",
        "treedive",
        f"treedive(dune, {_R_TREE}, verbose=FALSE)",
        f"m.treedive(dune, {_TREE})",
    ),
    Case(
        "treedive-single",
        "treedive",
        "treedive(dune, hclust(dist(t(dune)), 'single'), verbose=FALSE)",
        "m.treedive(X, linkage(m.vegdist(X.T, 'euclidean'), 'single'), 'single')",
    ),
    Case(
        "treedist", "treedist", f"treedist(dune, {_R_TREE})", f"m.treedist(X, {_TREE})"
    ),
    Case(
        "treedist-raw",
        "treedist",
        f"treedist(dune, {_R_TREE}, relative=FALSE)",
        f"m.treedist(X, {_TREE}, relative=False)",
    ),
    # -- species curves and abundance models ----------------------------------
    *[
        Case(
            f"specaccum-{method}",
            "specaccum",
            f"with(specaccum(dune, {method!r}), c(sites, richness{sd}))",
            f"(lambda s: np.hstack([s[k] for k in {keys}]))"
            f"(m.specaccum(dune, {method!r}))",
            rtol=1e-6,
        )
        for method, sd, keys in (
            ("exact", ", sd", ("sites", "richness", "sd")),
            ("coleman", ", sd", ("sites", "richness", "sd")),
            ("rarefaction", ", sd", ("sites", "richness", "sd")),
            ("collector", "", ("sites", "richness")),
        )
    ],
    Case(
        "specaccum-random",
        "specaccum",
        "with(specaccum(dune, 'random', permutations=perms), c(richness, sd))",
        "(lambda s: np.r_[s['richness'], s['sd']])(m.specaccum(dune, 'random', perms))",
    ),
    Case(
        "rarecurve",
        "rarecurve",
        "unlist(rarecurve(dune, step=4, tidy=TRUE)[c('Sample', 'Species')])",
        "m.rarecurve(dune, step=4)[['Sample', 'Species']]",
    ),
    Case(
        "fisherfit",
        "fisherfit",
        "with(fisherfit(colSums(dune)), c(estimate, nuisance, fisher))",
        "(lambda f: np.r_[f['alpha'], f['nuisance'], f['fisher']])"
        "(m.fisherfit(dune.sum()))",
        rtol=1e-4,  # vegan stops the root search at 1.2e-4
    ),
    *[
        Case(
            f"prestonfit{suffix}",
            "prestonfit",
            f"with(prestonfit(colSums(dune){r}), c(coefficients, freq, fitted))",
            "(lambda f: np.r_[f['mode'], f['width'], f['S0'], f['freq'],"
            f" f['fitted']])(m.prestonfit(dune.sum(){py}))",
            rtol=1e-6,
        )
        for suffix, r, py in (
            ("", "", ""),
            ("-unsplit", ", tiesplit=FALSE", ", tiesplit=False"),
        )
    ],
    # -- tests with the same permutations on both sides -----------------------
    *[
        Case(
            f"mantel-{method}-permuted",
            "mantel",
            f"with(mantel(vegdist(dune), dist(envnum), {method!r}, perms),"
            " c(statistic, signif))",
            "(lambda t: [t['statistic'], t['significance']])(m.mantel(m.vegdist(X),"
            f" m.vegdist(envnum.values, 'euclidean'), {method!r}, perms))",
        )
        for method in ("pearson", "spearman")
    ],
    *[
        Case(
            f"mantel_partial-{method}",
            "mantel_partial",
            "with(mantel.partial(vegdist(dune), dist(envnum$Manure),"
            f" dist(envnum$Moisture), {method!r}, perms), c(statistic, signif))",
            "(lambda t: [t['statistic'], t['significance']])(m.mantel_partial("
            "m.vegdist(X), m.vegdist(envnum[['Manure']].values, 'euclidean'),"
            f" m.vegdist(envnum[['Moisture']].values, 'euclidean'), {method!r}, perms))",
        )
        for method in ("pearson", "spearman")
    ],
    Case(
        "anosim-permuted",
        "anosim",
        "with(anosim(vegdist(dune), dune.env$Management, perms), c(statistic, signif))",
        "(lambda t: [t['statistic'], t['significance']])"
        "(m.anosim(X, env['Management'], permutations=perms))",
    ),
    Case(
        "mrpp-permuted",
        "mrpp",
        "with(mrpp(vegdist(dune), dune.env$Management, perms), c(delta, Pvalue))",
        "(lambda t: [t['delta'], t['significance']])"
        "(m.mrpp(X, env['Management'], distance='bray', permutations=perms))",
    ),
    Case(
        "permutest_betadisper",
        "permutest_betadisper",
        "{t <- permutest(betadisper(vegdist(dune), dune.env$Management,"
        " type='centroid'), pairwise=TRUE, permutations=perms);"
        " c(t$tab$F[1], t$tab[1, 6], t$pairwise$observed, t$pairwise$permuted)}",
        "(lambda t: np.r_[t['table'].iloc[0, 2:], t['pairwise']['p'],"
        " t['pairwise']['Pr(perm)']])(m.permutest_betadisper(m.betadisper(X,"
        " env['Management'], type='centroid'), True, perms))",
    ),
    Case(
        "betadisper-groups",
        "betadisper",
        "with(betadisper(vegdist(dune), dune.env$Management, type='centroid'),"
        " c(group.distances, eig, abs(centroids)))",
        "(lambda b: np.r_[b['group_distances'], b['eig'],"
        " np.abs(b['centroids']).to_numpy().ravel(order='F')])"
        "(m.betadisper(X, env['Management'], type='centroid'))",
    ),
]

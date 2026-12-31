"""Single source of truth for mapu <-> vegan parity cases.

Each case pairs an R expression with the equivalent Python expression. The same
cases drive the frozen fixtures, the pytest parity suite, the live report and
the benchmarks, so a comparison is only ever declared once.

Names available to the R expressions: ``dune``, ``dune.env``, ``envnum`` and
``Y``. Names available to the Python expressions: ``m`` (mapu), ``np``,
``dune`` (DataFrame), ``X`` (its ndarray), ``env``, ``envnum``, ``Y`` and
``axes()`` (an empty plot).
``perms`` is the same permutation matrix on both sides (counted from 1 in R),
so that p-values can be compared exactly.
Matrices are flattened column-major on both sides.
"""

from __future__ import annotations

from typing import Any, Optional

import matplotlib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial import ConvexHull

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import mapu  # noqa: E402

from .case import KNOWN_ISSUES, Case  # noqa: E402, F401
from .cases_community import COMMUNITY  # noqa: E402
from .cases_constrained import CONSTRAINED  # noqa: E402
from .cases_fitting import FITTING  # noqa: E402


def namespace() -> dict[str, Any]:
    """Return the variables visible to the Python expressions."""
    dune = mapu.load_dune()
    env = mapu.load_dune_env()
    envnum = pd.DataFrame(
        {
            "A1": env["A1"].astype(float),
            "Moisture": env["Moisture"].astype(float),
            "Manure": env["Manure"].astype(float),
        }
    )
    return {
        "m": mapu,
        "np": np,
        "pd": pd,
        "dune": dune,
        "X": dune.to_numpy(dtype=float),
        "env": env,
        "ConvexHull": ConvexHull,
        "linkage": linkage,
        "axes": lambda: plt.figure(clear=True, num="parity").gca(),
        "envnum": envnum,
        "Y": envnum[["A1"]].to_numpy(),
        "perms": np.array(
            [
                np.argsort((np.arange(1, 21) * i * 7919 + i**2 * 31) % 10007)
                for i in range(1, 200)
            ]
        ),
        "tab": lambda t: t.to_numpy(dtype=float),
    }


# R counterpart of ``namespace``. Factors go through as.character so that the
# labels, not the internal level codes, are converted to numbers.
R_SETUP = """
suppressPackageStartupMessages(library(vegan))
pdf(NULL)  # vegan draws while it computes: do not leave Rplots.pdf behind
data(dune); data(dune.env)
num <- function(x) as.numeric(as.character(x))
envnum <- data.frame(A1 = dune.env$A1, Moisture = num(dune.env$Moisture),
                     Manure = num(dune.env$Manure))
Y <- as.matrix(envnum[, "A1", drop = FALSE])
codes <- function(x) utf8ToInt(paste(x, collapse = "|"))
unord <- function(x) factor(as.character(x))
perms <- t(sapply(1:199, function(i) order((1:20 * i * 7919 + i^2 * 31) %% 10007)))
flat <- function(x) as.numeric(if (is.data.frame(x)) as.matrix(x) else x)
"""


def flatten(value: Any) -> np.ndarray:
    """Flatten any result column-major, like R's ``as.numeric``."""
    return np.asarray(value, dtype=float).ravel(order="F")


def reference(value: list) -> np.ndarray:
    """Convert frozen R values, where missing ones are strings, to numbers."""
    return np.array([np.nan if v in ("NA", "NaN") else v for v in value], float)


def evaluate(case: Case, ns: Optional[dict[str, Any]] = None) -> np.ndarray:
    """Evaluate the Python side of ``case`` (trusted, repo-owned code)."""
    np.random.seed(0)
    return flatten(eval(case.py, dict(ns or namespace())))


def _vegdist(method: str) -> Case:
    return Case(
        f"vegdist-{method}",
        "vegdist",
        f'vegdist(dune, "{method}")',
        f'm.vegdist(X, "{method}")',
    )


def _decostand(method: str, margin: int) -> Case:
    return Case(
        f"decostand-{method}-{margin}",
        "decostand",
        f'decostand(dune, "{method}", MARGIN={margin})',
        f'm.decostand(dune, "{method}", margin={margin})',
    )


_R_PARTIAL = "{}(dune ~ A1 + Management + Condition(Moisture), dune.env{})"
_PY_PARTIAL = "m.{}({}, env[['A1', 'Management']], env['Moisture'])"
# Reads as a vector in R and, without the "c", as a tuple in Python
_NAMES = (
    "c('Aa maderoi', 'Poa sp.', 'Cladina rangiferina', 'Cladonia cornuta',"
    " 'Cladonia cornuta var. groenlandica', 'Cladonia rangiformis',"
    " 'Bryoerythrophyllum', 'Ab b', '1abc def', 'x_y-z w', 'Aa maderoi',"
    " 'UPPERCASEWORD', '(foo) bar')"
)


CASES: list[Case] = [
    # -- data ---------------------------------------------------------------
    Case("dune", "load_dune", "dune", "dune"),
    Case("dune-env", "load_dune_env", "envnum", "envnum"),
    # -- diversity ----------------------------------------------------------
    *[
        Case(
            f"diversity-{i}",
            "diversity",
            f'diversity(dune, "{i}")',
            f'm.diversity(dune, "{i}")',
        )
        for i in ("shannon", "simpson", "invsimpson")
    ],
    Case(
        "diversity-simpson.unb",
        "diversity",
        "simpson.unb(dune)",
        'm.diversity(dune, "simpson.unb")',
    ),
    Case("specnumber", "specnumber", "specnumber(dune)", "m.specnumber(dune)"),
    Case("rarefy", "rarefy", "rarefy(dune, 15)", "m.rarefy(dune, 15)"),
    Case("drarefy", "drarefy", "drarefy(dune, 15)", "m.drarefy(dune, 15)"),
    Case("renyi", "renyi", "renyi(dune)", "m.renyi(dune)"),
    Case(
        "tsallis",
        "tsallis",
        "tsallis(dune, scales=c(0,1,2))",
        "m.tsallis(dune, scales=[0,1,2])",
    ),
    Case(
        "fisher_alpha",
        "fisher_alpha",
        "fisher.alpha(dune)",
        "m.fisher_alpha(dune)",
        rtol=1e-4,
    ),
    Case(
        "specpool",
        "specpool",
        'specpool(dune)[c("Species","chao","jack1")]',
        'm.specpool(dune)[["Species","chao","jack1"]]',
    ),
    Case(
        "estimateR",
        "estimateR",
        'estimateR(dune)[c("S.obs","S.chao1","S.ACE"),]',
        "m.estimateR(dune)",
    ),
    Case(
        "taxondive",
        "taxondive",
        "with(taxondive(dune, vegdist(t(dune))), c(Species, D, Dstar, Dplus))",
        "m.taxondive(dune, m.vegdist(X.T))",
    ),
    Case(
        "poolaccum-last",
        "poolaccum",
        'specpool(dune)[c("Species","chao","jack1","jack2","boot")]',
        "m.poolaccum(dune, permutations=2)['mean'].iloc[-1]",
    ),
    Case(
        "renyiaccum-last",
        "renyiaccum",
        "renyi(colSums(dune), scales=c(0,1,2,4,8,Inf))",
        "m.renyiaccum(dune, permutations=2)['mean'].iloc[-1]",
    ),
    Case(
        "tsallisaccum-last",
        "tsallisaccum",
        "tsallis(colSums(dune), scales=c(0,1,2))",
        "m.tsallisaccum(dune, permutations=2)['mean'].iloc[-1]",
    ),
    Case(
        "specaccum",
        "specaccum",
        'specaccum(dune, "exact")$richness',
        "m.specaccum(dune, 'random', permutations=4000, rng=1)['richness']",
        rtol=0.01,
    ),
    Case(
        "rad_null", "rad_null", "fitted(rad.null(dune[2,]))", "m.rad_null(X[1])[0][:10]"
    ),
    Case(
        "rad_preempt",
        "rad_preempt",
        "fitted(rad.preempt(dune[2,]))",
        "m.rad_preempt(X[1])[0][:10]",
        rtol=1e-4,
    ),
    Case(
        "rad_zipf",
        "rad_zipf",
        "fitted(rad.zipf(dune[2,]))",
        "m.rad_zipf(X[1])",
        rtol=1e-4,
    ),
    Case(
        "radfit",
        "radfit",
        "sapply(radfit(colSums(dune))$models[c('Null','Preemption','Zipf')], fitted)",
        "m.radfit(dune)['models']",
        rtol=1e-4,
    ),
    Case(
        "adipart",
        "adipart",
        "adipart(dune, data.frame(a=dune.env$Management, b=1), index='shannon',"
        " nsimul=5)$statistic[c('alpha.1','beta.1','gamma')]",
        "list(m.adipart(dune, 'shannon', env['Management']).values())",
    ),
    Case(
        "multipart",
        "multipart",
        "multipart(dune, data.frame(a=dune.env$Management, b=1), scales=1,"
        " nsimul=5)$statistic[c('alpha.1','beta.1','gamma')]",
        "list(m.multipart(dune, 'shannon', env['Management']).values())",
    ),
    Case(
        "multipart-simpson",
        "multipart",
        "multipart(dune, data.frame(a=dune.env$Management, b=1), scales=2,"
        " nsimul=5)$statistic[c('alpha.1','beta.1','gamma')]",
        "list(m.multipart(dune, 'simpson', env['Management']).values())",
    ),
    Case(
        "tsallis-norm",
        "tsallis",
        "tsallis(dune, scales=c(0,0.5,1,2), norm=TRUE)",
        "m.tsallis(dune, scales=[0,0.5,1,2], norm=True)",
    ),
    # -- dissimilarities ----------------------------------------------------
    *[
        _vegdist(i)
        for i in (
            "manhattan",
            "euclidean",
            "canberra",
            "clark",
            "bray",
            "kulczynski",
            "jaccard",
            "gower",
            "altGower",
            "morisita",
            "horn",
            "mountford",
            "raup",
            "binomial",
            "chao",
            "cao",
            "chisq",
            "chord",
            "hellinger",
        )
    ],
    *[
        Case(
            f"vegdist-{i}-edges",
            "vegdist",
            "suppressWarnings(vegdist(rbind(c(1,2,3,0,0,1), c(1,2,0,0,4,1),"
            f' c(0,0,0,3,3,0), c(1,2,3,0,0,0), 0), "{i}"))',
            "m.vegdist(np.array([[1,2,3,0,0,1], [1,2,0,0,4,1], [0,0,0,3,3,0],"
            f' [1,2,3,0,0,0], [0]*6]), "{i}")',
        )
        for i in (
            "canberra",
            "clark",
            "bray",
            "kulczynski",
            "jaccard",
            "gower",
            "altGower",
            "morisita",
            "horn",
            "mountford",
            "raup",
            "binomial",
            "chao",
            "cao",
        )
    ],
    *[
        Case(
            f"vegdist-{i}-binary",
            "vegdist",
            f'vegdist(dune, "{i}", binary=TRUE)',
            f'm.vegdist(X, "{i}", binary=True)',
        )
        for i in ("canberra", "clark", "kulczynski", "horn", "binomial", "gower")
    ],
    Case(
        "designdist-symbols",
        "designdist",
        'as.matrix(designdist(dune, "1-(J^2/(A*B))+P/N", "minimum"))',
        'm.designdist(dune, "1-(J^2/(A*B))+P/N", "minimum")',
    ),
    Case(
        "vegdist-aitchison",
        "vegdist",
        'vegdist(dune, "aitchison", pseudocount=1)',
        'm.vegdist(X, "aitchison", pseudocount=1)',
    ),
    Case(
        "vegdist-robust.aitchison",
        "vegdist",
        'vegdist(dune, "robust.aitchison")',
        'm.vegdist(X, "robust.aitchison")',
    ),
    Case(
        "vegdist-mahalanobis",
        "vegdist",
        'vegdist(dune[,1:5], "mahalanobis")',
        'm.vegdist(X[:,:5], "mahalanobis")',
    ),
    Case(
        "vegdist-jaccard-binary",
        "vegdist",
        'vegdist(dune, "jaccard", binary=TRUE)',
        'm.vegdist(X, "jaccard", binary=True)',
    ),
    *[
        Case(
            f"designdist-{t}",
            "designdist",
            f'as.matrix(designdist(dune, "(A+B-2*J)/(A+B)", "{t}"))',
            f'm.designdist(dune, "(A+B-2*J)/(A+B)", "{t}")',
        )
        for t in ("binary", "quadratic", "minimum")
    ],
    Case(
        "designdist-default",
        "designdist",
        "as.matrix(designdist(dune))",
        "m.designdist(dune)",
    ),
    Case(
        "stepacross",
        "stepacross",
        "as.matrix(stepacross(vegdist(dune), trace=FALSE))",
        "m.stepacross(m.vegdist(dune))",
    ),
    Case(
        "stepacross-duplicate-site",
        "stepacross",
        "as.matrix(stepacross(vegdist(dune[c(1:20,1),]), trace=FALSE))",
        "m.stepacross(m.vegdist(X[[*range(20), 0]]))",
    ),
    # -- transformations ----------------------------------------------------
    _decostand("total", 1),
    _decostand("max", 2),
    _decostand("freq", 2),
    _decostand("normalize", 1),
    _decostand("range", 2),
    _decostand("rank", 1),
    _decostand("standardize", 2),
    _decostand("range", 1),
    _decostand("rank", 2),
    _decostand("rclr", 1),
    _decostand("pa", 1),
    _decostand("chi.square", 1),
    _decostand("hellinger", 1),
    _decostand("log", 1),
    Case(
        "decostand-max-default-margin",
        "decostand",
        'decostand(dune, "max")',
        'm.decostand(dune, "max")',
    ),
    Case("wisconsin", "wisconsin", "wisconsin(dune)", "m.wisconsin(dune)"),
    Case("beals", "beals", "beals(dune)", "m.beals(dune)"),
    Case(
        "dispweight",
        "dispweight",
        # Excludes borderline species, and those where vegan miscounts ties.
        "{set.seed(1); dispweight(dune)[,-c(6,9,13,27,29)]}",
        "np.delete(m.dispweight(dune, rng=1)['x'].to_numpy(), [5,8,12,26,28], axis=1)",
    ),
    *[
        Case(
            f"coverscale-{scale}",
            "coverscale",
            "unlist(coverscale(c(0,.05,.1,.5,1,2,5,6.25,10,12.5,20,25,33,50,75,90,100),"
            f' "{scale}", character=FALSE))',
            "m.coverscale(np.array([0,.05,.1,.5,1,2,5,6.25,10,12.5,20,25,33,50,75,90,"
            f'100]), "{scale}")',
        )
        for scale in ("Braun.Blanquet", "Domin", "Hult", "Hill")
    ],
    Case(
        "beals-exclude",
        "beals",
        "beals(dune, include=FALSE)",
        "m.beals(dune, include=False)",
    ),
    Case(
        "dispweight-D",
        "dispweight",
        "attr(dispweight(dune, dune.env$Management, nsimul=9), 'D')",
        "m.dispweight(dune, env['Management'], nsimul=9)['D']",
    ),
    Case(  # vegan 2.6-10 fails with method "rrank"
        "decostand-rrank",
        "decostand",
        '{r <- as.matrix(decostand(dune, "rank")); r / apply(r, 1, max)}',
        'm.decostand(dune, "rrank")',
    ),
    Case(
        "decostand-clr",
        "decostand",
        'decostand(dune, "clr", pseudocount=1)',
        'm.decostand(dune, "clr", pseudocount=1)',
    ),
    Case(
        "decostand-freq-sites",
        "decostand",
        'decostand(dune, "freq", MARGIN=1)',
        'm.decostand(dune, "freq", margin=1)',
    ),
    # -- ordination ---------------------------------------------------------
    Case(
        "cmdscale",
        "cmdscale",
        "abs(cmdscale(vegdist(dune), k=2))",
        "np.abs(m.cmdscale(m.vegdist(X), k=2)[0])",
    ),
    Case(
        "metaMDS-stress",
        "metaMDS",
        "{set.seed(1); metaMDS(dune, trace=0, trymax=50)$stress}",
        "m.metaMDS(dune, trymax=20, rng=1)['stress']",
        rtol=1e-4,
    ),
    Case("rda-pca", "rda", "rda(dune)$CA$eig", "m.rda(dune)['CA']['eigenvalues']"),
    Case("pca", "pca", "rda(dune)$CA$eig", "m.pca(dune)['CA']['eigenvalues']"),
    Case(
        "rda-constrained",
        "rda",
        "with(rda(dune ~ A1, envnum), c(CCA$eig, CA$eig))",
        "np.r_[m.rda(dune, Y)['CCA']['eigenvalues'], m.rda(dune, Y)['CA']['eigenvalues']]",
    ),
    Case("cca-ca", "cca", "cca(dune)$CA$eig", "m.cca(dune)['eigenvalues']"),
    Case(
        "cca-constrained",
        "cca",
        "cca(dune ~ A1, envnum)$CCA$eig",
        "m.cca(dune, Y)['CCA']['eigenvalues']",
    ),
    Case(
        "capscale",
        "capscale",
        "with(capscale(dune ~ A1, envnum, distance='bray'), c(CCA$eig, CA$eig))",
        "(lambda r: np.r_[r['CCA']['eigenvalues'], r['CA']['eigenvalues']])"
        "(m.capscale(m.vegdist(X), Y))",
    ),
    Case(
        "anova_rda-F",
        "anova_rda",
        "anova(rda(dune ~ A1, envnum))$F[1]",
        "m.anova_rda(dune, Y, permutations=9)['F']",
    ),
    Case(
        "envfit-r2",
        "envfit",
        "envfit(cmdscale(vegdist(dune)), envnum, permutations=9)$vectors$r",
        "m.envfit(m.cmdscale(m.vegdist(X))[0], envnum, permutations=9)['r2']",
    ),
    Case(
        "procrustes-symmetric",
        "procrustes",
        "procrustes(cmdscale(vegdist(dune)), cmdscale(vegdist(dune,'jaccard',"
        "binary=TRUE)), symmetric=TRUE)$ss",
        "m.procrustes(m.cmdscale(m.vegdist(X))[0],"
        " m.cmdscale(m.vegdist(X,'jaccard',binary=True))[0])['m2']",
    ),
    Case("wascores", "wascores", "wascores(envnum, dune)", "m.wascores(envnum, dune)"),
    Case(
        "wascores-expand",
        "wascores",
        "wascores(envnum, dune, expand=TRUE)",
        "m.wascores(envnum, dune, expand=True)",
    ),
    Case(
        "isomap",
        "isomap",
        "dist(isomap(vegdist(dune), ndim=2, k=5)$points)",
        "m.vegdist(m.isomap(m.vegdist(X), k=5)['points'], 'euclidean')",
        rtol=1e-6,
    ),
    Case(
        "varpart",
        "varpart",
        "varpart(dune, envnum['A1'], envnum['Moisture'])$part$indfract$Adj.R.squared",
        "m.varpart(dune, envnum[['A1']], envnum[['Moisture']])['fractions']"
        "['R2.adj'][['Unique_X1','Unique_X2','Shared','Unexplained']]",
    ),
    Case(
        "prc",
        "prc",
        "prc(dune, unord(dune.env$Use), unord(dune.env$Manure))$CCA$eig",
        "m.prc(dune, env['Use'], env['Manure'])['CCA']['eigenvalues']",
    ),
    Case(
        "metaMDS-autotransform",
        "metaMDS",
        "{set.seed(1); metaMDS(dune^2, trace=0, trymax=50)$stress}",
        "m.metaMDS(dune**2, rng=1)['stress']",
        rtol=1e-3,
    ),
    Case(
        "metaMDS-shape",
        "metaMDS",
        "{set.seed(1); d <- dist(metaMDS(dune, trace=0, trymax=50)$points); d/max(d)}",
        "(lambda d: d / d.max())(m.vegdist(m.metaMDS(dune, rng=1)['points'], 'euclidean'))",
        rtol=0,
        atol=1e-2,  # iterative solution of a flat objective
    ),
    Case(
        "capscale-large-distances",
        "capscale",
        "capscale(dune ~ A1, envnum, distance='manhattan')$CCA$eig",
        "m.capscale(m.vegdist(X, 'manhattan'), Y)['CCA']['eigenvalues']",
    ),
    Case(
        "isomap-k3",
        "isomap",
        "dist(isomap(vegdist(dune), ndim=2, k=3)$points)",
        "m.vegdist(m.isomap(m.vegdist(X), k=3)['points'], 'euclidean')",
        rtol=1e-6,
    ),
    # -- tests and group comparisons ---------------------------------------
    Case(
        "anosim",
        "anosim",
        "anosim(dune, dune.env$Management, permutations=9)$statistic",
        "m.anosim(dune, env['Management'], permutations=9)['statistic']",
    ),
    Case(
        "mantel",
        "mantel",
        "mantel(vegdist(dune), dist(envnum), permutations=9)$statistic",
        "m.mantel(m.vegdist(X), m.vegdist(envnum.values,'euclidean'),"
        " permutations=9)['statistic']",
    ),
    *[
        Case(
            f"adonis-{kind}",
            "adonis",
            "with(adonis2(dune ~ Management, dune.env, permutations=9),"
            " c(F[1], R2[1]))",
            f"(lambda r: [r['F.Model'], r['R2']])"
            f"(m.adonis({arg}, env['Management'], permutations=9))",
        )
        for kind, arg in (("ndarray", "X"), ("dataframe", "dune"))
    ],
    *[
        Case(
            f"mrpp-{kind}",
            "mrpp",
            "mrpp(dune, dune.env$Management, permutations=9, distance='bray')$delta",
            f"m.mrpp({arg}, env['Management'], permutations=9)['delta']",
        )
        for kind, arg in (("ndarray", "X"), ("dataframe", "dune"))
    ],
    Case(
        "simper-first-pair",
        "simper",
        "simper(dune, as.character(dune.env$Management), permutations=0)[['BF_HF']]$average",
        "list(m.simper(dune, env['Management']).values())",
    ),
    *[
        Case(
            f"betadisper-{t}",
            "betadisper",
            f"betadisper(vegdist(dune), dune.env$Management, type='{t}')$distances",
            py,
            rtol=1e-5 if t == "median" else 1e-7,  # the median is iterative
        )
        for t, py in (
            (
                "centroid",
                "m.betadisper(X, env['Management'], type='centroid')['distances']",
            ),
            (
                "median",
                "m.betadisper(X, env['Management'], type='median')['distances']",
            ),
        )
    ],
    Case(
        "betadisper-dataframe",
        "betadisper",
        "betadisper(vegdist(dune), dune.env$Management, type='median')$distances",
        "m.betadisper(dune, env['Management'])['distances']",
        rtol=1e-5,
    ),
    Case(
        "meandist",
        "meandist",
        "unclass(meandist(vegdist(dune), dune.env$Management))",
        "m.meandist(m.vegdist(dune), env['Management'])",
    ),
    Case(
        "bioenv",
        "bioenv",
        "with(bioenv(dune, envnum), max(sapply(models, function(z) z$est)))",
        # Spearman ranks of near-tied distances depend on rounding.
        "m.bioenv(dune, envnum)['max_corr']",
        rtol=1e-3,
    ),
    Case(
        "mantel_correlog",
        "mantel_correlog",
        "mantel.correlog(vegdist(dune), dist(envnum), cutoff=FALSE, nperm=9)"
        "$mantel.res[,'Mantel.cor']",
        "m.mantel_correlog(m.vegdist(X), m.vegdist(envnum.values,'euclidean'),"
        " n_classes=9)['mantel_r']",
    ),
    Case(
        "dispindmorisita",
        "dispindmorisita",
        "dispindmorisita(dune)$imor",
        "m.dispindmorisita(dune)['imor']",
    ),
    Case(
        "nestednodf",
        "nestednodf",
        "nestednodf(dune)$statistic[c('N.columns','N.rows','NODF')]",
        "list(m.nestednodf(dune).values())",
    ),
    # -- constrained ordination ----------------------------------------------
    Case(
        "rda-scale",
        "rda",
        "rda(dune, scale=TRUE)$CA$eig",
        "m.rda(dune, scale=True)['CA']['eigenvalues']",
    ),
    *[
        Case(
            f"{f}-partial",
            f,
            f"with({r}, c(CCA$eig, CA$eig, tot.chi, pCCA$tot.chi, CCA$tot.chi,"
            " CCA$qrank, pCCA$rank))",
            f"(lambda r: np.r_[r['CCA']['eigenvalues'], r['CA']['eigenvalues'],"
            " r['tot.chi'], r['pCCA']['tot.chi'], r['CCA']['tot.chi'],"
            f" r['CCA']['qrank'], r['pCCA']['rank']])({py})",
        )
        for f, r, py in (
            ("rda", _R_PARTIAL.format("rda", ""), _PY_PARTIAL.format("rda", "dune")),
            ("cca", _R_PARTIAL.format("cca", ""), _PY_PARTIAL.format("cca", "dune")),
            (
                "capscale",
                _R_PARTIAL.format("capscale", ", distance='bray'"),
                _PY_PARTIAL.format("capscale", "m.vegdist(dune)"),
            ),
        )
    ],
    Case(
        "capscale-unconstrained",
        "capscale",
        "capscale(dune ~ 1, distance='bray')$CA$eig",
        "m.capscale(m.vegdist(dune))['CA']['eigenvalues']",
    ),
    Case(  # aliased constraint: a copy of A1 adds no degrees of freedom
        "rda-collinear",
        "rda",
        "with(rda(dune ~ A1 + I(2*A1), envnum), c(CCA$eig, CCA$qrank))",
        "(lambda r: np.r_[r['CCA']['eigenvalues'], r['CCA']['qrank']])"
        "(m.rda(dune, np.c_[Y, 2 * Y]))",
    ),
    *[
        Case(
            f"scores-{f}-{scaling}",
            "scores",
            f"with(scores({f}(dune ~ A1 + Management, dune.env), 1:2,"
            f" display=c('wa','sp','lc','bp'), scaling='{scaling}'),"
            " abs(rbind(sites, species, constraints, biplot)))",
            "(lambda s: np.abs(np.vstack([s['sites'], s['species'],"
            " s['constraints'], s['biplot']])))"
            f"(m.scores(m.{f}(dune, env[['A1', 'Management']]), scaling='{scaling}'))",
        )
        for f in ("rda", "cca")
        for scaling in ("none", "sites", "species", "symmetric")
    ],
    Case(
        "scores-pca",
        "scores",
        "abs(do.call(rbind, scores(rda(dune), 1:3, display=c('sites','species'))[c('sites','species')]))",
        "(lambda s: np.abs(np.vstack([s['sites'], s['species']])))"
        "(m.scores(m.pca(dune), 3))",
    ),
    Case(
        "scores-capscale",
        "scores",
        "abs(scores(capscale(dune ~ A1 + Management, dune.env, distance='bray'),"
        " 1:2, display='wa'))",
        "np.abs(m.scores(m.capscale(m.vegdist(dune),"
        " env[['A1', 'Management']]))['sites'])",
    ),
    *[
        Case(
            f"tolerance-N2-{flag}",
            "tolerance",
            "tolerance(cca(dune ~ A1 + Management, dune.env), which='species',"
            f" useN2={flag.upper()})",
            "(lambda s: m.tolerance(dune, s['constraints'], s['species'],"
            f" useN2={flag}))(m.scores(m.cca(dune, env[['A1', 'Management']])))",
        )
        for flag in ("True", "False")
    ],
    Case(
        "varpart-3",
        "varpart",
        "varpart(dune, ~A1, ~Moisture, ~Management, data=dune.env)"
        "$part$indfract$Adj.R.square[c(1:3,4,6,5,7,8)]",
        "m.varpart(dune, env['A1'], env['Moisture'], env['Management'])"
        "['fractions']['R2.adj'].iloc[7:]",
    ),
    Case(
        "varpart-4",
        "varpart",
        "sum(abs(varpart(dune, ~A1, ~Moisture, ~Management, ~Manure,"
        " data=dune.env)$part$indfract$Adj.R.square))",
        "m.varpart(dune, env['A1'], env['Moisture'], env['Management'],"
        " env['Manure'])['fractions']['R2.adj'].iloc[15:].abs().sum()",
    ),
    Case(
        "anova_rda-partial-F",
        "anova_rda",
        "with(anova(rda(dune ~ A1 + Management + Condition(Moisture), dune.env),"
        " permutations=9), c(F[1], Df))",
        "(lambda r: [r['F'], r['df_model'], r['df_res']])"
        "(m.anova_rda(dune, env[['A1', 'Management']], 9, Z=env['Moisture']))",
    ),
    Case(
        "betadisper-bias",
        "betadisper",
        "betadisper(vegdist(dune), dune.env$Management, type='centroid',"
        " bias.adjust=TRUE)$distances",
        "m.betadisper(X, env['Management'], type='centroid',"
        " bias_adjust=True)['distances']",
    ),
    Case(
        "mantel-spearman",
        "mantel",
        "mantel(vegdist(dune), dist(envnum$A1), 'spearman', permutations=9)$statistic",
        "m.mantel(m.vegdist(dune), m.vegdist(Y, 'euclidean'), 'spearman',"
        " permutations=9)['statistic']",
        rtol=1e-5,  # near-tied distances
    ),
    # -- null models: means of simulations on both sides ----------------------
    *[
        Case(
            f"oecosimu-{model}",
            "oecosimu",
            f"{{set.seed(1); s <- function(x) c(nestednodf(x)$statistic, sum(x^2));"
            f" rowMeans(oecosimu(dune, s, '{model}', nsimul={r_n}, thin={thin},"
            " burnin=1000)$oecosimu$simulated)}",
            "m.oecosimu(X, lambda x: [*m.nestednodf(x).values(), (x**2).sum()],"
            f" '{model}', nsimul={n}, thin={thin}, burnin=1000, rng=1)['means']",
            rtol=0.02,
        )
        for model, n, thin, r_n in (
            ("r00", 400, 1, 1000),
            ("r0", 400, 1, 1000),
            ("c0", 400, 1, 1000),
            ("quasiswap", 60, 1, 1000),
            ("tswap", 400, 500, 1000),
            ("r00_ind", 400, 1, 1000),
            ("r0_ind", 400, 1, 1000),
            ("c0_ind", 400, 1, 1000),
            ("r00_samp", 400, 1, 1000),
            ("r0_samp", 400, 1, 1000),
            ("c0_samp", 400, 1, 1000),
            ("r00_both", 400, 1, 1000),
            ("r0_both", 400, 1, 1000),
            ("c0_both", 400, 1, 1000),
            ("r2dtable", 400, 1, 1000),
            ("quasiswap_count", 200, 1, 1000),
            ("swap_count", 400, 100, 1000),
        )
    ],
    *[
        Case(
            f"permatfull-{margin}-{shuffle}",
            "permatfull",
            f"{{set.seed(1); p <- permatfull(dune, '{margin}', '{shuffle}',"
            " times=1000)$perm; mean(sapply(p, function(x) sum(x^2)))}",
            f"np.mean([(x**2).sum() for x in m.permatfull(X, 1000, '{margin}',"
            f" '{shuffle}', rng=1)])",
            rtol=0.02,
        )
        for margin, shuffle in (
            ("none", "ind"),
            ("rows", "both"),
            ("columns", "samp"),
            ("both", "both"),
        )
    ],
    Case(
        "permatswap",
        "permatswap",
        "{set.seed(1); p <- permatswap(dune, times=1000)$perm;"
        " c(mean(sapply(p, function(x) sum(x^2))), sum(p[[1]] > 0))}",
        "(lambda p: [np.mean([(x**2).sum() for x in p]), (p[0] > 0).sum()])"
        "(m.permatswap(X, 200, rng=1))",
        rtol=0.02,
    ),
    Case(
        "rrarefy",
        "rrarefy",
        "drarefy(dune, 10)",
        "np.mean([m.rrarefy(X, 10, rng=i) > 0 for i in range(1500)], axis=0)",
        rtol=0,
        atol=0.06,
    ),
    # -- others -------------------------------------------------------------
    Case(
        "rarefy-small-sites",
        "rarefy",
        "suppressWarnings(rarefy(dune, 30))",
        "m.rarefy(dune, 30)",
    ),
    Case("renyi-hill", "renyi", "renyi(dune, hill=TRUE)", "m.renyi(dune, hill=True)"),
    *[
        Case(
            f"make_cepnames-{name}",
            "make_cepnames",
            f"codes(make.cepnames({_NAMES}, {str(name == 'second').upper()}))",
            f"[ord(c) for c in '|'.join(m.make_cepnames([*{_NAMES[1:]}],"
            f" {name == 'second'}))]",
        )
        for name in ("last", "second")
    ],
    *[
        Case(
            f"ordiellipse-{kind}-{conf}",
            "ordiellipse",
            "{pdf(NULL); p <- cmdscale(vegdist(dune)); plot(p);"
            " summary(ordiellipse(p, dune.env$Management, draw='none',"
            f" kind='{kind}'{conf and f', conf={conf}'}))['Area',]}}",
            "[np.pi * e.width * e.height / 4 for e in"
            " m.ordiellipse(m.cmdscale(m.vegdist(X))[0], env['Management'], axes(),"
            f" kind='{kind}'{conf and f', conf={conf}'}).patches[::2]]",
        )
        for kind, conf in (("sd", ""), ("se", ""), ("se", "0.95"))
    ],
    Case(
        "ordihull",
        "ordihull",
        "{pdf(NULL); p <- cmdscale(vegdist(dune)); plot(p);"
        " summary(ordihull(p, dune.env$Management, draw='none'))['Area',]}",
        "[ConvexHull(h.get_xy()[:-1]).volume for h in"
        " m.ordihull(m.cmdscale(m.vegdist(X))[0], env['Management'], axes())"
        ".patches[::2]]",
    ),
    # -- trees --------------------------------------------------------------
    Case(
        "spantree",
        "spantree",
        "sum(spantree(vegdist(dune))$dist)",
        "m.spantree(m.vegdist(X))['sum']",
    ),
    Case(
        "spantree-duplicate-site",
        "spantree",
        "with(spantree(vegdist(dune[c(1:20,1),])), c(length(dist), sum(dist)))",
        "(lambda t: [len(t['dists']), t['sum']])"
        "(m.spantree(m.vegdist(X[[*range(20), 0]])))",
    ),
    Case(
        "cophenetic-duplicate-site",
        "cophenetic",
        "cophenetic(spantree(vegdist(dune[c(1:20,1),])))",
        "m.cophenetic(m.vegdist(X[[*range(20), 0]]))",
    ),
    Case(
        "cophenetic",
        "cophenetic",
        "cophenetic(spantree(vegdist(dune)))",
        "m.cophenetic(m.vegdist(X))",
    ),
    Case(
        "cascadeKM",
        "cascadeKM",
        "{set.seed(1); cascadeKM(dune, 2, 5, iter=200)$results['calinski',]}",
        "m.cascadeKM(dune, 2, 5, n_init=100, rng=1)['results']['CH_score']",
        rtol=0.01,
    ),
    *CONSTRAINED,
    *FITTING,
    *COMMUNITY,
]

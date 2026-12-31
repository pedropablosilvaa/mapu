"""Parity cases for tests and model building in constrained ordination."""

from __future__ import annotations

from .case import Case

_ENV = "env[['A1', 'Management']]"
_BRAY = "m.vegdist(dune)"
# name -> R model, Python model. The response of the last two is a dissimilarity.
_MODELS = {
    "rda": ("rda(dune ~ {})", "m.rda(dune, {})"),
    "cca": ("cca(dune ~ {})", "m.cca(dune, {})"),
    "capscale": (
        "capscale(vegdist(dune) ~ {})",
        "m.capscale(m.vegdist(dune), {})",
    ),
    "dbrda": ("dbrda(vegdist(dune) ~ {})", "m.dbrda(m.vegdist(dune), {})"),
}


def _model(name: str, partial: bool = False) -> tuple:
    r, py = _MODELS[name]
    r_terms = "A1 + Management" + (" + Condition(Moisture)" if partial else "")
    r = r.format(r_terms).replace("~ " + r_terms, f"~ {r_terms}, dune.env")
    return r, py.format(_ENV + (", env['Moisture']" if partial else ""))


def _anova(name: str, by: str, partial: bool = False, model: str = "reduced") -> Case:
    r, py = _model(name, partial)
    by_r = f"'{by}'" if by else "NULL"
    return Case(
        f"anova_cca-{name}{'-partial' * partial}-{by or 'all'}-{model}",
        "anova_cca",
        f"anova({r}, permutations=perms, by={by_r}, model='{model}')",
        f"tab(m.anova_cca({py}, perms, by={by or None!r}, permute='{model}'))",
    )


# The last axis is left out: its p-value is wrong in vegan 2.6-10
_CCA_AXES = Case(
    "anova_cca-cca-axis",
    "anova_cca",
    f"anova({_model('cca')[0]}, permutations=perms, by='axis')[1:3, ]",
    f"tab(m.anova_cca({_model('cca')[1]}, perms, by='axis').iloc[:3])",
)


def _adonis(suffix: str, r: str, py: str, r_x="dune", py_x="dune") -> Case:
    return Case(
        f"adonis2-{suffix}",
        "adonis2",
        f"adonis2({r_x} ~ {r}, permutations=perms)",
        f"tab(m.adonis2({py_x}, {py}, permutations=perms))",
    )


CONSTRAINED = [
    # -- permutation tests ----------------------------------------------------
    *[
        _anova(name, by)
        for name in _MODELS
        for by in ("", "terms", "margin", "onedf", "axis")
        if (name, by) not in (("dbrda", "axis"), ("cca", "axis"))
    ],
    _CCA_AXES,
    *[_anova(name, "", partial=True) for name in _MODELS],
    *[_anova(name, "margin", partial=True) for name in ("rda", "dbrda")],
    *[_anova("rda", "terms", partial, "full") for partial in (False, True)],
    _anova("rda", "terms", True, "direct"),
    _adonis("all", "A1 + Management, dune.env, by=NULL", _ENV),
    _adonis("terms", "A1 + Management, dune.env, by='terms'", f"{_ENV}, by='terms'"),
    _adonis(
        "interaction",
        "A1 * Management, dune.env, by='terms'",
        "env, 'A1 * Management', by='terms'",
    ),
    _adonis(
        "interaction-margin",
        "Use + A1 * Management, dune.env, by='margin'",
        "env, 'Use + A1 * Management', by='margin'",
    ),
    _adonis(
        "sqrt",
        "A1, dune.env, sqrt.dist=TRUE",
        "env['A1'], sqrt_dist=True",
    ),
    _adonis("lingoes", "A1, dune.env, add='lingoes'", "env['A1'], add='lingoes'"),
    _adonis("cailliez", "A1, dune.env, add='cailliez'", "env['A1'], add='cailliez'"),
    _adonis(
        "dissimilarities",
        "A1, dune.env",
        "env['A1'], distance=None",
        "vegdist(dune, 'manhattan')",
        "m.vegdist(X, 'manhattan')",
    ),
    # -- distance-based RDA ---------------------------------------------------
    *[
        Case(
            f"dbrda{suffix}",
            "dbrda",
            f"with(dbrda(vegdist(dune, '{index}') ~ A1 + Management +"
            f" Condition(Moisture), dune.env{r}),"
            " c(CCA$eig, CA$eig, tot.chi, pCCA$tot.chi, CCA$tot.chi, CA$tot.chi,"
            " CCA$rank, CCA$qrank, CA$rank))",
            "(lambda r: np.r_[r['CCA']['eigenvalues'], r['CA']['eigenvalues'],"
            " r['tot.chi'], r['pCCA']['tot.chi'], r['CCA']['tot.chi'],"
            " r['CA']['tot.chi'], r['CCA']['rank'], r['CCA']['qrank'],"
            f" r['CA']['rank']])(m.dbrda(m.vegdist(X, '{index}'), {_ENV},"
            f" env['Moisture']{py}))",
            atol=1e-8,
        )
        for suffix, index, r, py in (
            ("", "bray", "", ""),
            ("-manhattan", "manhattan", "", ""),
            ("-sqrt", "bray", ", sqrt.dist=TRUE", ", sqrt_dist=True"),
            ("-lingoes", "bray", ", add='lingoes'", ", add='lingoes'"),
            ("-cailliez", "bray", ", add='cailliez'", ", add='cailliez'"),
        )
    ],
    Case(
        "scores-dbrda",
        "scores",
        "abs(do.call(rbind, scores(dbrda(vegdist(dune) ~ A1 + Management, dune.env),"
        " 1:2, display=c('wa','lc','bp'))[c('sites','constraints','biplot')]))",
        "(lambda s: np.abs(np.vstack([s['sites'], s['constraints'], s['biplot']])))"
        f"(m.scores(m.dbrda({_BRAY}, {_ENV})))",
    ),
    Case(
        "capscale-lingoes",
        "capscale",
        "capscale(vegdist(dune) ~ A1, dune.env, add='lingoes')$CCA$eig",
        "m.capscale(m.vegdist(dune), env['A1'], add='lingoes')['CCA']['eigenvalues']",
    ),
    # -- summaries ------------------------------------------------------------
    *[
        Case(
            f"RsquareAdj-{name}{'-partial' * partial}",
            "RsquareAdj",
            f"unlist(RsquareAdj({_model(name, partial)[0]}{r}))",
            f"list(m.RsquareAdj({_model(name, partial)[1]}{py}).values())",
        )
        for name in _MODELS
        for partial in (False, True)
        for r, py in [
            (", permutations=perms", ", perms") if name == "cca" else ("", "")
        ]
    ],
    *[
        Case(
            f"vif_cca-{name}",
            "vif_cca",
            f"vif.cca({name}(dune ~ A1 + Management + Condition(envnum$Moisture),"
            " dune.env))",
            f"m.vif_cca(m.{name}(dune, {_ENV}, envnum['Moisture']))",
        )
        for name in ("rda", "cca")
    ],
    *[
        Case(
            f"inertcomp-{name}-{display}{suffix}",
            "inertcomp",
            f"inertcomp({_model(name, True)[0]}, '{display}'{r})",
            f"tab(m.inertcomp({_model(name, True)[1]}, '{display}'{py}))",
        )
        for name, display, suffix, r, py in (
            ("rda", "species", "", "", ""),
            ("rda", "sites", "-prop", ", proportional=TRUE", ", proportional=True"),
            ("cca", "species", "-unity", ", unity=TRUE", ", unity=True"),
            ("cca", "sites", "", "", ""),
            ("capscale", "sites", "", "", ""),
            ("dbrda", "sites", "", "", ""),
        )
    ],
    *[
        Case(
            f"goodness-{name}-{display}-{part}{'-previous' * previous}",
            "goodness",
            f"goodness({_model(name, True)[0]}, choices=1:3, display='{display}',"
            f" model='{part}', addprevious={str(previous).upper()})",
            f"m.goodness({_model(name, True)[1]}, 3, '{display}', '{part}',"
            f" {previous})",
        )
        for name, display, part, previous in (
            ("rda", "species", "CCA", False),
            ("rda", "sites", "CA", True),
            ("cca", "species", "CA", True),
            ("cca", "sites", "CCA", False),
            ("dbrda", "sites", "CA", False),
        )
    ],
    *[
        Case(
            f"eigenvals-{name}",
            "eigenvals",
            f"t(summary(eigenvals({_model(name)[0]})))",
            f"tab(m.eigenvals({_model(name)[1]}, summary=True))",
            atol=1e-8,
        )
        for name in _MODELS
    ],
    # -- model building -------------------------------------------------------
    *[
        Case(
            f"ordistep-{name}-{direction}",
            "ordistep",
            f"ordistep({r}, ~ A1 + Moisture + Management + Use + Manure,"
            f" direction='{direction}', permutations=perms, trace=0)$anova",
            f"tab(m.ordistep({py}, env, method='{name}', direction='{direction}',"
            f" permutations=perms, start={start})['anova'])",
        )
        for name, direction, r, py, start in (
            ("rda", "both", "rda(dune ~ 1, dune.env)", "dune", ()),
            ("cca", "both", "cca(dune ~ 1, dune.env)", "dune", ()),
            (
                "dbrda",
                "forward",
                "dbrda(vegdist(dune) ~ 1, dune.env)",
                "m.vegdist(dune)",
                (),
            ),
            (
                "rda",
                "backward",
                "rda(dune ~ A1 + Moisture + Management + Use + Manure, dune.env)",
                "dune",
                ("A1", "Moisture", "Management", "Use", "Manure"),
            ),
        )
    ],
    *[
        Case(
            f"ordiR2step-{name}",
            "ordiR2step",
            f"ordiR2step({name}(dune ~ 1, dune.env), ~ A1 + Moisture + Management"
            " + Use, permutations=perms, R2permutations=perms, trace=0)$anova",
            f"tab(m.ordiR2step(dune, env.drop(columns='Manure'), method='{name}',"
            " permutations=perms, r2_permutations=perms)['anova'])",
        )
        for name in ("rda", "cca")
    ],
]

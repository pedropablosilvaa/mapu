# mapu

[![CI](https://github.com/pedropablosilvaa/mapu/actions/workflows/ci.yml/badge.svg)](https://github.com/pedropablosilvaa/mapu/actions/workflows/ci.yml)
[![Docs](https://github.com/pedropablosilvaa/mapu/actions/workflows/docs.yml/badge.svg)](https://pedropablosilvaa.github.io/mapu/)
[![Python Versions](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue)](https://github.com/pedropablosilvaa/mapu)
[![License: GPL v2](https://img.shields.io/badge/License-GPL_v2-blue.svg)](https://www.gnu.org/licenses/old-licenses/gpl-2.0.html)

A native Python implementation of the classic R package [`vegan`](https://cran.r-project.org/web/packages/vegan/index.html) for community ecology.

This package aims to provide ecologists and data scientists using Python with rapid, pure-Python ports of popular `vegan` functions, including diversity indices, distance matrices (`vegdist`), ordination techniques, and multivariate statistical tests.

---

## Installation

You can install `mapu` using `pip`:

```bash
pip install mapu
```

Loops of `metaMDS`, `monoMDS` and the swap null models run up to 10 times
faster with the optional [numba](https://numba.pydata.org), and give the same results:

```bash
pip install "mapu[fast]"
```

Or using [`uv`](https://github.com/astral-sh/uv) for ultra-fast dependency resolution and installation:

```bash
uv pip install mapu
```

### Development Installation

To install from source for development using `uv`:

```bash
git clone https://github.com/pedropablosilvaa/mapu.git
cd mapu
uv venv
source .venv/bin/activate  # On Unix/macOS
uv pip install -e ".[dev,docs]"
```

---

## Features

The library currently supports a wide array of functions mirroring R `vegan`:

- **Built-in Datasets**: `load_dune()`, `load_dune_env()` (Dutch Dune Meadow vegetation data verified directly against R `vegan`).
- **Diversity**: `diversity`, `specnumber`, `fisher_alpha`, `renyi`, `tsallis`, `estimateR`, `specpool`, `taxondive` (with `taxa2dist`), `treedive`, and the partitions `adipart` and `multipart`.
- **Rarefaction and accumulation**: `rarefy`, `rrarefy`, `drarefy`, `rarecurve`, `specaccum`, `poolaccum`.
- **Species abundance models**: `radfit`, `fisherfit`, `prestonfit`.
- **Dissimilarity**: `vegdist` (all 22 indices of `vegan`, such as Bray-Curtis, Jaccard, Gower, Chao, Raup-Crick and Aitchison), `betadiver` (24 beta diversity indices), `designdist`, `raupcrick`, `treedist`, `stepacross`.
- **Ordination**:
  - *Unconstrained*: NMDS (`metaMDS`, `monoMDS`), PCoA (`cmdscale`), PCA (`pca`), detrended correspondence analysis (`decorana`), `isomap`.
  - *Constrained and partial*: `rda`, `cca`, `capscale`, `dbrda`, with `scores`, `varpart` and `prc`.
  - *Tests and selection*: `anova_cca` for the model or by terms, margins or axes; `ordistep`, `ordiR2step`; `RsquareAdj`, `vif_cca`, `goodness`, `inertcomp`, `eigenvals`.
  - *Interpretation*: `envfit` for vectors and factors, `ordisurf`, `procrustes` and `protest`, `stressplot`, `MDSrotate`, `wascores`, `tolerance`.
- **Hypothesis tests**: `adonis2` (PERMANOVA with several terms, interactions and strata), `anosim`, `mrpp`, `betadisper` with `permutest_betadisper`, `mantel`, `mantel_partial`, `mantel_correlog`, `simper`, `bioenv`, `indval`.
- **Null models and nestedness**: `oecosimu`, `permatfull`, `permatswap` and `hiersimu` with 21 null models; `nestedtemp`, `nestednodf`, `nestedchecker`, `nesteddisc`, `nestedn0`, `nestedbetasor`, `nestedbetajac`.
- **Transformation**: `decostand` (14 methods), `wisconsin`, `downweight`, `dispweight`, `beals`, `coverscale`.
- **Clustering**: `spantree`, `cophenetic`, `cascadeKM`, `treeheight`.
- **Plots**: `ordiplot`, `ordihull`, `ordiellipse`, `ordispider`, `plot_specaccum`, `plot_rad`.

Not every argument of `vegan` is ported; the documentation of each function says
what is missing.

### Results

Functions with several results return a dict whose items are also attributes:
`nmds["points"]` or `nmds.points`. Significance tests always have `statistic`,
`p_value` and `permutations`.

```python
import mapu

dune, env = mapu.load_dune(), mapu.load_dune_env()

mapu.adonis2(dune, env, "A1 + Management", by="terms", rng=1)

model = mapu.dbrda(mapu.vegdist(dune), env[["A1", "Management"]])
mapu.anova_cca(model, by="margin", rng=1)
```

---

## Quick Tutorial: Replicating R `vegan`

Below is an overview of replicating the classic R `vegan` workflow using the built-in Dutch Dune Meadow dataset. For the full in-depth walkthrough, see the dedicated [Tutorial](tutorial.md).

```python
from mapu import (
    load_dune,
    load_dune_env,
    diversity,
    specnumber,
    vegdist,
    metaMDS,
    anosim,
)

# 1. Load dune vegetation and environmental datasets
dune = load_dune()
dune_env = load_dune_env()

# 2. Compute diversity indices (matching R vegan)
simpson_div = diversity(dune, index="simpson")
shannon_div = diversity(dune, index="shannon")
richness = specnumber(dune)

# 3. Compute Bray-Curtis distance matrix
bray_dist = vegdist(dune, method="bray")

# 4. Perform NMDS ordination
nmds = metaMDS(dune, distance="bray", k=2, trymax=20)
print("NMDS Stress:", nmds["stress"])

# 5. Test management effects with ANOSIM
management = dune_env["Management"].values
anosim_result = anosim(dune, grouping=management, distance="bray", permutations=999)
print(f"ANOSIM R: {anosim_result['statistic']:.4f}, p-value: {anosim_result['significance']:.4f}")
```

---

## License

mapu is a derivative of vegan and, like it, is licensed under the GNU General
Public License, version 2.

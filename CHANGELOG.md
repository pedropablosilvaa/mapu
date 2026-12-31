# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed results

These functions returned values that differed from vegan. Re-run analyses that
used them.

- `metaMDS`: new optimiser that reaches vegan's stress (0.1183 on `dune`, was
  0.1211). Transforms data with large values like vegan (`autotransform=True`),
  rotates to principal components and makes 20 random starts by default, not 10.
- `capscale`: eigenvalues are no longer divided by n - 1, unless some
  dissimilarity reaches 4, as in vegan.
- `betadisper`: distances to the spatial median by default; use
  `type="centroid"` for the previous centre. Imaginary axes use the absolute
  value instead of being cut at zero.
- `decostand`: `"freq"` is multiplied by the number of occurrences, and the
  default margin of `"max"` and `"freq"` is now species (2).
- `designdist`: default `terms` is `"binary"`, was `"quadratic"`.
- `beals`: includes the target species by default; `include=False` leaves it out
  and now divides by the number of remaining species.
- `dispweight`: only weights species that are significantly overdispersed; "D"
  is no longer raised to 1.
- `coverscale`: converts cover to classes. It did the opposite.
- `multipart`: partitions Hill numbers instead of entropies.
- `tsallis`: absent species no longer count at scale 0.
- `estimateR`: bias-corrected Chao1. `poolaccum`: small-sample Chao correction.
- `rad_preempt`, `rad_zipf`, `radfit`: Poisson maximum likelihood; `rad_zipf`
  fits Zipf, not Zipf-Mandelbrot.
- `prc`: includes the treatment effect at the first time.
- `isomap`: keeps tied neighbours, and raises an error on fragmented data.
- `wascores(expand=True)`: weighted variances.
- `permatfull`: keeps row and column totals by default and returns 99 matrices;
  it shuffled all cells and returned 1. Use `fixedmar="none", shuffle="samp"`
  for the old behaviour.
- `permatswap`: returns counts by default; it silently returned presence/absence.
  Use `mtype="prab"` for that.
- `oecosimu`: z is NaN, not 0, if simulations do not vary.
- `ordiellipse`: draws ellipses of one standard deviation by default. It ignored
  `kind`, and now has "se" and `conf`.
- `tolerance`: corrects the bias of rare species by default; `useN2=False`
  returns the previous values.
- `make_cepnames`: same algorithm as vegan 2.6, with unique names.
- `decostand`: "standardize" and "range" work on species by default.
- `capscale`: "tot.chi" discounts negative eigenvalues.
- `vegdist`: "mountford", "raup", "chao", "cao", "binomial", "altGower", "clark"
  and "morisita" follow vegan's definitions, also for empty sites.
- Permutation p-values of `anosim`, `mantel`, `adonis`, `mrpp` and `anova_rda`
  count ties within rounding error.

### Fixed

- `adonis`, `mrpp` and `betadisper` crashed on DataFrame input.
- `stepacross`, `spantree` and `cophenetic` were wrong with identical sites.
- `radfit` crashed when a species was absent.
- `tsallisaccum` ignored `norm` and failed with a single scale.
- `rda`, `varpart` and `anova_rda` counted collinear constraints as degrees of
  freedom.
- `plot_rad` failed with the result of `radfit`.
- `designdist` no longer evaluates arbitrary Python code in `method`.
- `rrarefy` rejects data that are not counts.

### Added

- Constrained and partial `cca`, partial `rda` and `capscale` (`Z`),
  `rda(scale=True)`, factors as constraints, and scores, biplot and ranks in the
  results. New function `scores` scales them as vegan does.
- `vegdist`: "chisq", "aitchison" and "robust.aitchison"; `decostand`: "rank",
  "rrank", "clr" and "rclr".
- `varpart` with three and four sets of predictors.
- 18 null models in `oecosimu`, with p-values, `alternative`, `burnin` and
  `thin`; `fixedmar`, `shuffle`, `mtype`, `method` and `thin` in `permatfull` and
  `permatswap`.
- `hill` in `renyi`, `bias_adjust` in `betadisper`, `seconditem` in
  `make_cepnames`.
- `rng` in every function that uses random numbers. They no
  longer depend on `np.random.seed`: pass `rng=1` to repeat a result.
- `norm` in `tsallis`; `groups`, `nsimul`
  and `plimit` in `dispweight`; "hult" and "hill" in `coverscale`.

### Performance

- Permutation tests (`anosim`, `adonis`, `mrpp`, `mantel`, `envfit`,
  `anova_rda`), `rarefy`, `renyi` and `poolaccum` are vectorised. Compare with
  vegan using `python tools/benchmark.py`.

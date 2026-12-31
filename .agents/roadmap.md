# Roadmap

Curated by hand. Counts and per-function status are in `map/mapu.tsv`; reasons
are in `KNOWN_ISSUES` in `tests/parity/case.py`. Delete items when done.

## Decisions only the owner can make

- **Python versions.** 3.9 and 3.10 are past end of life; CI tests 3.9 to 3.12.
- **Author e-mail.** `pyproject.toml` has only a name; PyPI does not need more.

Settled: the licence is GPL-2 (2026-12), and results are `Result` dicts with
standard keys.

## 1. Limits of what is published

1. `simper` only compares the first two groups, without permutations.
2. `indval` is not in vegan (it is in labdsv): it is only checked by hand.
3. `permatfull`, `permatswap` and `oecosimu` lack strata and the models "swsh",
   "abuswap" and "backtrack".
4. `estimateR` and `specpool` lack standard errors; `dispindmorisita` lacks
   critical values; `taxondive` lacks expected values and Lambda+.
5. `adipart` and `multipart` have one level and no test; `hiersimu` does both.
6. `ordisurf` only fits Gaussian models; `monoMDS` lacks "local" and "hybrid".
7. `specaccum` lacks weights and `conditioned=False`.
8. The p-value of the last axis in `anova_cca(by="axis")` differs from vegan
   2.6-10 on purpose: vegan has a mistake there. See the docstring.
9. Partial models permute as vegan 2.6-10; vegan 2.7-2 changed this.

## 2. Missing functionality

`pcnm`, `CCorA`, `kendall.global`, `contribdiv`, `clamtest`, `SSarrhenius` and
the other self-starting models, `fitspecaccum`, `ordiresids`, `linestack`,
`orditorp`, `biplot` and `ordiarrows`, `rad.lognormal`, `rad.zipfbrot`,
`avgdist`, `simulate` for constrained models. More data sets (`varespec`, `mite`,
`BCI`). `awk -F'\t' '$2=="-"{print $1}' map/vegan.tsv` has the full list.

## 3. Performance

Times with numba against vegan (`tools/benchmark.py`). Slower than vegan:
`decorana` (5 times at 200 sites, 24 ms), `monoMDS` (2 times), `ordisurf` (1.4)
and `metaMDS` at 200 sites (1.2; it reaches a lower stress). With 20 sites,
`vegdist("mountford")` and "cao" are also slower, by less than 0.4 ms. Refining
only the best starts of `metaMDS` was tried: 15 to 30% faster, but it found a
worse stress in 3 of 20 runs.

## 4. Library hygiene

- `site/` and `coverage.xml` are generated but tracked; `uv.lock` is ignored.
- No `py.typed`, type checker or coverage threshold.

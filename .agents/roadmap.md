# Roadmap

Curated by hand. Counts and per-function status are in `map/mapu.tsv`; reasons
are in `KNOWN_ISSUES` in `tests/parity/cases.py`. Delete items when done.

## Decisions only the owner can make

- **Licence.** vegan is GPL-2; mapu is published as MIT. Code translated from
  vegan is normally a derivative work and would have to be GPL-2 compatible.
  The bundled `dune` data also comes from vegan. Settle before promoting mapu.
- **Result type.** Functions return ad-hoc dicts with inconsistent keys
  (`significance`, `p_value`, `pvals`). Changing to one result class is
  breaking, so it is cheapest before 1.0.
- **Python versions.** 3.9 and 3.10 are past end of life; CI tests 3.9 to 3.12.

## 1. Limits of what is published

1. `metaMDS` lacks half-change scaling and species scores; `betadisper` returns
   only distances.
2. `specaccum` only has the "random" method; vegan's default is "exact".
3. `indval` is not in vegan (it is in labdsv): it is only checked by hand.
4. `permatfull`, `permatswap` and `oecosimu` lack strata and the models "swsh",
   "abuswap", "backtrack" and "curveball".
5. Many docstrings in `cluster.py`, `diversity.py` and `stats.py` are vague:
   rewrite them when you work on a function.

## 2. Main missing functionality

In order; later items build on earlier ones.

1. On top of the constrained core (`_ordinate` in `ordination.py`): `eigenvals`,
   `RsquareAdj`, `vif.cca`, `goodness`, `inertcomp`, `anova.cca` for `cca` and
   `capscale` and by term/axis/margin, `dbrda`, `ordistep`, `ordiR2step`.
2. `adonis2` with several terms, strata and `by=`. Today one factor only.
3. Public `monoMDS` (stress 2, weak ties), `MDSrotate`, `stressplot`, `protest`.
4. `envfit` with factors (`factorfit`), `ordisurf`.
5. On top of `_nullmodels.py`: `raupcrick`, `nestedtemp`, `hiersimu`.
6. `decorana`, `betadiver`, `permutest` for `betadisper`, `mantel.partial`,
   `rarecurve`, `fisherfit`, `prestonfit`, `treedive`, `taxa2dist`.

## 3. Performance

Slower than vegan at 200 sites x 100 species (`tools/benchmark.py`): `metaMDS`
(2 times; 13 times at 20 sites) and the quasiswap null models (3 to 5 times).
Both are loops of small steps that need compiled code. Refining only the best
starts of `metaMDS` was tried: 15 to 30% faster, but it found a worse stress in 3
of 20 runs. With 20 sites, `vegdist("mountford")` and "cao" are also slower, by
less than 0.4 ms.

## 4. Library hygiene

- `site/` and `coverage.xml` are generated but tracked; `uv.lock` is ignored.
- No `py.typed`, type checker or coverage threshold.
- Placeholder author e-mail in `pyproject.toml`.

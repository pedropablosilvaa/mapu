# mapu: agent guide

`mapu` is a public Python library that ports the R package
[vegan](https://github.com/vegandevs/vegan) (community ecology). Correct means
*numerically equal to vegan*, and that is measured, not assumed.

## Find things without reading whole files

The source modules are up to 1,000 lines. Look up first, then read only the
range you need.

| Question | Do this |
|---|---|
| Where is a mapu function, does it match vegan? | `grep '^rarefy\b' .agents/map/mapu.tsv` |
| Which R, Rd and C/Fortran files define a vegan function? | `grep '^rarefy\b' .agents/map/vegan.tsv` |
| What is not ported? | `awk -F'\t' '$2=="-"{print $1}' .agents/map/vegan.tsv` |
| Why does a function differ from vegan? | `grep -n rarefy tests/parity/cases.py` (`KNOWN_ISSUES`) |
| What should be done next? | `.agents/roadmap.md` |
| How do I do a kind of task? | the matching skill, below |

`parity` in `mapu.tsv` counts passing cases only: `ok 1/1` means one call on one
dataset agrees, not that every argument is ported. `untested` means nobody has
compared it with R.

Do not read these; they are generated or bulky: `site/`, `dist/`, `uv.lock`,
`coverage.xml`, `tests/fixtures/*.json`, and the data literals in
`src/mapu/datasets.py`.

## Layout

```
src/mapu/          diversity, vegdist, transform, ordination, stats, cluster, viz, datasets
                   _nullmodels.py: private engine of oecosimu, permatfull, permatswap
tests/             unit tests; tests/parity/cases.py is the only list of vegan comparisons
tests/fixtures/    frozen vegan output, so tests need no R
tools/             parity.py, benchmark.py, build_index.py (not shipped in the wheel)
.agents/map/       generated lookup tables    .agents/skills/  task workflows
../vegan/          R sources, read-only       ../dune.csv, ../comparison/  first benchmark, superseded
```

## Commands

Run from this directory.

```bash
uv sync --all-extras                         # set up
uv run pytest --no-cov -q                    # all tests, seconds
uv run pytest --no-cov -q -k rarefy          # one function
uv run ruff check . && uv run black .        # lint and format
uv run python tools/parity.py report rarefy  # live comparison with R
uv run python tools/parity.py freeze rarefy  # refresh fixtures from R
uv run python tools/benchmark.py --only rarefy
uv run python tools/build_index.py           # after adding, moving or fixing functions
```

`pytest` without `--no-cov` rewrites the tracked `coverage.xml`; restore it with
`git checkout coverage.xml`.

## Two vegan versions

- **Oracle:** the vegan installed in R, 2.6-10. All fixtures come from it.
- **Sources:** `../vegan` is the 2.8-0 development version.

If the code you read and the numbers you get disagree, check
`../vegan/NEWS.md` for a change between the two before suspecting mapu.

## Rules

1. **Evidence before claims.** Say "matches vegan" only for what a parity case
   covers. Never loosen a tolerance, edit a fixture by hand or add a
   `KNOWN_ISSUES` entry to make a test pass.
2. **Every numerical change has a parity case.** Fixing a known issue makes its
   strict xfail fail; remove the entry in the same change.
3. **Match vegan's names, defaults and semantics.** Dots become underscores.
   Document any intentional difference in the docstring.
4. **Accept DataFrame and ndarray, and test both.** `vegdist` returns a *square
   DataFrame* for a DataFrame but a *condensed vector* for an ndarray. Internal
   callers must pass `np.asarray(x)`. SciPy graph routines read a zero
   dissimilarity as "no edge"; use the helpers in `vegdist.py` and `cluster.py`.
5. **Stochastic code takes `rng=None`** and calls `np.random.default_rng(rng)`.
   Never use the global `np.random` state.
6. **Permutation p-values** are `(sum(perm >= obs - sqrt(eps)) + 1) / (n + 1)`,
   as in vegan.
7. **No bare `except`, no silent fallbacks.** Raise `ValueError` with the
   offending value.
8. **Vectorise, then measure.** Speed claims come from `tools/benchmark.py`.
9. **Licence.** vegan is GPL-2 and mapu declares MIT. Until the owner settles
   this (see roadmap), do not copy or transliterate vegan's R, C or Fortran
   code: work from the help page, the cited paper and the observed numbers.
10. **Public API is a promise.** Do not rename, remove or change a default in
    `mapu.__all__` without telling the user it is breaking.

Do not commit, push, tag or publish unless the user asks.

## Skills

In `.agents/skills/` (`.claude/skills` links there).

| Skill | Use it to |
|---|---|
| `port-function` | port a vegan function or fix one that differs, end to end |
| `vegan-parity` | compare with R, add cases, freeze fixtures, diagnose a difference |
| `write-tests` | write unit, property, edge-case and stochastic tests |
| `benchmark` | time mapu against vegan and optimise |
| `api-review` | check a public function's signature, errors, typing and docs |
| `release` | prepare a version for PyPI |

## Done means

- [ ] parity cases pass for the arguments you touched, for DataFrame and ndarray
- [ ] `pytest`, `ruff check` and `black --check` are clean
- [ ] docstring is complete; README and docs claim nothing untested
- [ ] `tools/build_index.py` was run

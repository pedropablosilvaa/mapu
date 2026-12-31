---
name: vegan-parity
description: Compare mapu numerically with R vegan, add or change parity cases, freeze R reference fixtures, and diagnose why a result differs. Use whenever a claim about matching vegan is needed, or a parity test fails.
---

# Parity with vegan

`tests/parity/cases*.py` pair an R expression with a Python one. pytest checks
the Python side against frozen R values; `tools/parity.py` runs R itself.

## Add a case

```python
Case("rarefy-se", "rarefy", "rarefy(dune, 15, se=TRUE)", "m.rarefy(dune, 15, se=True)"),
```

The fields are: unique id, name in `mapu.__all__`, R, Python. Then:

```bash
uv run python tools/parity.py report rarefy   # look at the difference
uv run python tools/parity.py freeze rarefy   # store R's values
uv run pytest --no-cov -q tests/parity -k rarefy
```

- Results are flattened column-major on both sides; make row and column order agree.
- Compare every returned quantity users rely on, not just the statistic.
- `dune` is small integer counts. Also try zeros, ties, non-integer values or
  another dataset when the algorithm is sensitive to them.
- Ordination axes have arbitrary sign: compare `abs()`, distances between
  points, or eigenvalues.
- Default tolerance is `rtol=1e-7`. Raise it only for iterative or simulated
  results, and state the reason beside the case.
- Random permutations cannot match R's. Compare the observed statistic exactly,
  and test the p-value as described in `write-tests`.

## Diagnose a difference

First suspect the case: argument order, defaults, factor codes read as numbers,
or matrix orientation. Run both expressions separately. Then:

| Pattern | Likely cause |
|---|---|
| constant ratio | scaling: `n` or `n - 1`, log base, squared or not |
| only some rows | zeros, ties, empty sites, absent species |
| only defaults differ | vegan's default depends on the method or on the data |
| all differ slightly | different algorithm or convergence criterion |
| around 1e-4, rank-based | near-tied distances broken by rounding |
| code read and numbers disagree | sources are 2.8-0, installed vegan is 2.6-10 |

To see vegan's intermediate values, run the pieces with `Rscript --vanilla -e`.

## Known issues

A case that fails because mapu is wrong stays, with its confirmed cause in
`KNOWN_ISSUES`; write "cause not confirmed" if you did not prove it. The xfail is
strict, so fixing mapu forces you to remove the entry. A case that used to pass
is a regression: fix the code.

If the installed vegan changed version, `freeze` refuses a filter. Freeze
everything and review each changed value as a behaviour change in vegan.

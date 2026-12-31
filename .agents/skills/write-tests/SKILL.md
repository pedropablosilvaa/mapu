---
name: write-tests
description: Write or improve mapu tests - unit, invariant, edge-case, input-type, permutation and plotting tests. Use when adding tests, raising coverage or reproducing a bug.
---

# Tests for mapu

Agreement with vegan belongs in `tests/parity/cases.py` (skill `vegan-parity`).
Write tests here for what parity cannot show. Put them in
`tests/test_<module>.py`, and name them for the behaviour they protect.

For a bug, write the failing test first.

## What to cover

1. **Hand-checked value**: a tiny input whose answer follows from the formula.
2. **Invariants**: for example, dissimilarities are symmetric with a zero
   diagonal; `renyi` at scale 1 equals Shannon; constrained plus residual
   inertia equals total; site order does not change a statistic.
3. **Input types**: DataFrame and ndarray give the same numbers, labels survive,
   and the input is not modified.
4. **Edges**: empty site, absent species, one site, one species, one group, NaN,
   negatives, non-integer counts. Look up what vegan does and assert that.
5. **Errors**: `pytest.raises(ValueError, match=...)` for each validation.

Parametrise instead of copying. Assert numbers, not only shapes or types: a test
that passes for a wrong result is worse than none.

## Randomness

- Pass a fixed seed through `rng`. For older functions that use the global
  state, call `np.random.seed` inside the test.
- Same seed, same result; different seed, same observed statistic.
- The p-value lies in `[1/(n+1), 1]`, is small for clearly separated groups and
  is not small when all groups are drawn from one distribution.
- Compare simulated means with an exact value where one exists, using a
  tolerance based on the standard error.

## Plots

Use the Agg backend. Check that the function returns the axes, uses a given
`ax`, and draws the expected number of artists. Do not compare images.

## Check

```bash
uv run pytest --no-cov -q -k NAME
uv run pytest -q --cov-report=term-missing && git checkout coverage.xml
```

Keep the whole suite within seconds: 99 permutations are enough. Break the code
on purpose once to see the new test fail.

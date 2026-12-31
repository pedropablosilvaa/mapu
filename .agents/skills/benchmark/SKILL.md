---
name: benchmark
description: Measure mapu's run time against R vegan fairly, add benchmarks, and optimise slow functions without changing results. Use for questions about speed, "is mapu faster than vegan", or performance work.
---

# Benchmark and optimise

```bash
uv run python tools/benchmark.py                                # about 80 s; --sizes 20 for a quick look
uv run python tools/benchmark.py --only rarefy --sizes 20 200 1000
uv run python tools/benchmark.py --only rarefy --json /tmp/before.json
```

Never run two at once or alongside other heavy work: they distort each other.

## Add a benchmark

Add an entry to `BENCHMARKS`: parity case id, R expression, Python expression.
`x`/`X` is the community, `g` the groups, `d` and `d2` two dissimilarities.

Both sides must do the same work: same arguments, same permutations, same extra
output. Check vegan's defaults, which may compute more. The function needs a
passing parity case, because the speed of a wrong result means nothing.

## Read the results

- `vegan / mapu` above 1 means mapu is faster.
- Report sizes, versions and machine with any number. At 20 sites you mostly
  measure call overhead; look at how time grows with size.
- Treat differences below about 20% as noise unless they repeat.
- Do not summarise with one average. State which functions are slower.

`../comparison/master_benchmark.py` is the first benchmark. It has no warm-up,
one size and only ten calls per function, so do not quote its figures.

## Optimise

1. Save a baseline with `--json` and profile with `python -m cProfile -s cumtime`.
2. Prefer, in order: a better algorithm; computing once outside the permutation
   loop; array operations or matrix products; SciPy compiled routines. Adding
   Numba, Cython or another dependency is the user's decision.
3. Watch memory: broadcasting sites x sites x species does not scale. Process in
   blocks.
4. Run the parity tests, then compare with the baseline at two sizes or more.
   Drop the change if the gain is small and the code is harder to read.

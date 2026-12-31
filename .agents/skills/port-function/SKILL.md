---
name: port-function
description: Port a vegan (R) function to mapu, extend a partly ported one, or fix one whose results differ from vegan. Use for requests like "port adonis2", "add the Mountford index", "fix capscale" or "what should we port next".
---

# Port or fix a vegan function

If no function was named, take the next item in `.agents/roadmap.md`. Fixes to
published functions come before new ports.

## 1. Locate

```bash
grep '^NAME\b' .agents/map/vegan.tsv .agents/map/mapu.tsv
```

Read the help page `../vegan/man/<man>` first: arguments, details, value and
references. Then consult the listed R and native files for defaults, edge cases
and algorithm choices. Read AGENTS.md rule 9 on licensing before you do: learn
the behaviour. The code may be adapted, with credit; NumPy usually needs another
structure.

## 2. Scope

Write down which arguments you will support. An unsupported argument or method
must raise `ValueError` or `NotImplementedError`; never ignore it silently.

If the port needs something missing (`ordConstrained`, `nullmodel`), port that
first instead of approximating it.

## 3. Write the parity cases first

Follow `vegan-parity`. Cover the default call, each supported option and both
input types, freeze the R values, and see the cases fail for the right reason.

## 4. Implement

- Put it in the module of its family; keep one public function per vegan function.
- Validate, convert once with `np.asarray(x, dtype=float)`, compute on arrays,
  then restore labels at the end.
- Write the plain vectorised NumPy version. Optimise only with `benchmark`.
- Do not substitute a scikit-learn or SciPy routine because the name matches.
  Its algorithm, scaling or tie handling may differ: that is why earlier
  versions of `metaMDS` and `isomap` disagreed with vegan. Use it only if parity holds.

## 5. Finish

1. Remove the function's `KNOWN_ISSUES` entries, if any.
2. Add unit tests with `write-tests`.
3. Export new functions in `src/mapu/__init__.py` (import and `__all__`), and
   check the signature with `api-review`.
4. Add a renamed function to `RENAMED` in `tools/build_index.py`, then run it.
5. Update `.agents/roadmap.md` and the feature list in the README.
6. Go through "Done means" in AGENTS.md.

Report what matches vegan, with the largest difference, and what is unsupported.

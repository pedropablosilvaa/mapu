---
name: api-review
description: Review a public mapu function or module against the library's standards for signatures, defaults, input handling, errors, typing, docstrings and compatibility. Use before exporting a function or when asked to review API quality.
---

# Review the public API

Find the location and signature in `.agents/map/mapu.tsv` and vegan's usage in
its help page. Report findings by severity with `file:line`. Fix them only if
asked to, or if you wrote the function in this task.

## Correctness for users

- Names, order and defaults follow vegan; every difference is documented.
- Unknown options and unsupported arguments raise. Nothing is accepted and ignored.
- DataFrame and ndarray work, labels are kept, and inputs are never modified.
- Shapes, group lengths, negatives and NaN are validated, and the message states
  the offending value.
- Results are reproducible through `rng`.
- Distance input: both condensed and square are accepted, or the error says which.

## Python quality

- No mutable default arguments, bare `except`, `print`, global state or import
  inside a function without a reason.
- Options are keyword-only (`*`) in new functions.
- Annotations describe the real return type. `vegdist` is annotated as ndarray
  but may return a DataFrame.
- Repeated logic, such as square to condensed conversion, lives in one private helper.
- Code runs on the oldest Python in `pyproject.toml`.

## Documentation

NumPy-style docstring: summary, Parameters, Returns with every dict key, Raises,
Notes with the formula and differences from vegan, References, and an example
that runs. `mkdocs.yml` is set to `docstring_style: google` although the
docstrings are NumPy style; check how the page renders.

README and docs must not list anything without a passing parity case.

## Compatibility

Renames, removals, new defaults, new return keys or types are breaking. Say so,
and suggest a `DeprecationWarning` for one minor version. A fix that changes
numbers is allowed, but must be stated in the release notes.

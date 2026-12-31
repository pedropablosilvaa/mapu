---
name: release
description: Prepare a mapu version for PyPI - release checks, version bump, changelog, build and wheel test. Use when the user wants to release, publish or check whether the package is ready.
---

# Prepare a release

Publishing a GitHub release triggers `.github/workflows/publish.yml`, which
uploads to PyPI. That cannot be undone: a version number is never reusable.
Prepare everything, then ask. Do not tag, push or create the release yourself
unless the user asks for that step.

## 1. Ready?

- Working tree is clean and CI is green on `main`.
- `uv run pytest --no-cov -q`, `uv run ruff check .` and `uv run black --check .` pass.
- `uv run python tools/parity.py report` shows 0 unexpected.
- `uv run python tools/build_index.py --check` is up to date.
- Tell the user which `KNOWN_ISSUES` would ship, and the open owner decisions in
  `.agents/roadmap.md`. The licence question should be settled first.

## 2. Version and changelog

The version is written twice: `pyproject.toml` and `src/mapu/__init__.py`. Keep
them equal. Follow semantic versioning; before 1.0, breaking changes raise the
minor version.

Add an entry to `CHANGELOG.md` (create it in Keep a Changelog format if missing).
List changed numerical results separately, because users must re-run analyses.

## 3. Build and test the artifact

```bash
out=$(mktemp -d)
uv build --out-dir "$out"
uvx twine check "$out"/*.whl "$out"/*.tar.gz
tar tzf "$out"/*.tar.gz | head -50
uv run --isolated --no-project --with "$out"/*.whl \
  python -c "import mapu; print(mapu.__version__, mapu.diversity(mapu.load_dune())[:3])"
```

Expect `0.x.y [1.44048174 2.25251628 2.19374929]`. Look for files that should not
be in the archive; `site/` currently ends up in the sdist.

## 4. Docs

`uv run --extra docs mkdocs build --strict --site-dir "$(mktemp -d)"`

## 5. Hand over

Give the user the version, the changelog entry, the check results and the
remaining steps: commit, push, then create the GitHub release `vX.Y.Z`.

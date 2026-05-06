# CLAUDE.md

Guidance for Claude Code working in this repo.

## Project overview

`mfa` is the code accompanying the ICML 2026 workshop paper *Meta-Feature Analysis of Tabular Foundation Models*. It implements a pipeline that correlates dataset meta-features (e.g., log sample size, redundancy, attribute-entropy skewness) with pairwise performance gaps between model families on the TabArena benchmark.

The package depends on a sibling checkout at `../tabarena/` (not on PyPI). `pyproject.toml` exposes `tabarena` as a dependency; `[tool.pytest.ini_options].pythonpath` adds `../tabarena/tabarena` so tests resolve without an editable install when running directly.

## Build, test, lint

All commands run from this directory (`mfa/`):

```bash
# Install (assumes the shared tabarena/.venv is active — see README)
pip install -e ".[notebooks,predictive,dev]"

# Tests
pytest tests/ -v
pytest tests/test_pipeline.py::test_run_analysis_smoke -v   # single test

# Lint / format
ruff check src/ tests/
ruff format src/ tests/
```

Python 3.11–3.13.

## Architecture

`src/mfa/pipeline.py::run_analysis(config)` orchestrates 5 cached stages:

1. **Load raw results** (`data/loader.py`) — TabArena HPO frames; filters by `method_subtype`.
2. **Compute meta-features** (`metafeatures/`) — `basic`, `irregularity`, optional `redundancy` and `pymfe`.
3. **Compute pairwise gaps** (`gaps/`) — `NormalizedScorer`, best-in-group per split, `delta_norm` between group pairs.
4. **Aggregate** (`aggregation.py`) — joins meta-features with gaps; if `unit=dataset`, collapses folds to dataset means.
5. **Statistical tests** (`stats/`) — Spearman/Pearson with bootstrap CIs, Benjamini-Hochberg FDR, optional OLS/Ridge multivariate.

Configs live in `configs/*.yaml`; result types and enums in `src/mfa/types.py`; YAML parsing in `src/mfa/config.py`.

Caching is content-hash based in `.mfa_cache/`. Each stage's hash chains from its upstream stage hash + its own config parameters. The hash does **not** track source code — delete `.mfa_cache/` after editing pipeline modules.

## Important caveats

- **Use `unit: dataset` for inference.** Folds within a dataset share training data, so `unit: fold` inflates statistical power. Fold-level analysis is exploratory only.
- **Filter by the `method_subtype` column**, not by name suffix. Valid values: `"default"`, `"tuned"`, `"tuned_ensemble"`.
- **Imputed TabArena rows are dropped from gap computation.** TabArena marks failed runs (OOM, timeout) with an `imputed` flag and a placeholder metric; the loader nulls those values. This is non-random missingness — when many splits are dropped, sanity-check on the both-real intersection.

## Code style

Ruff with `line-length = 120`, target `py311`, rules `E, F, I, UP, B`. Frozen dataclasses for config and result types. `src/mfa/` setuptools layout.

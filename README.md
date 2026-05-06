# `mfa` — Meta-Feature Analysis of Tabular Foundation Models

Code for the ICML 2026 workshop paper *Meta-Feature Analysis of Tabular Foundation Models*. This repo reproduces every analysis, figure, and table in the paper, plus the underlying pipeline that correlates dataset meta-features with pairwise performance gaps between model families on the [TabArena](https://github.com/autogluon/tabarena) benchmark.

---

## Repository layout

```
mfa/
├── src/mfa/                    # Python package (pipeline, stats, meta-feature extractors)
│   ├── data/                   #   load + filter TabArena HPO results
│   ├── gaps/                   #   pairwise best-vs-best gap computation
│   ├── metafeatures/           #   basic / irregularity / redundancy / pymfe extractors
│   └── stats/                  #   correlations, FDR correction, multivariate models
├── tests/                      # pytest suite (19 modules, ~4.3k lines)
├── configs/                    # 6 YAML configs — one per pairwise comparison in the paper
├── notebooks/                  # 5 paper-essential notebooks (analysis + figure/table generation)
├── scripts/
│   ├── warm_cache.py           # CLI to populate .mfa_cache/ ahead of notebook runs
│   └── warm_cache.sh           # SLURM sbatch wrapper around warm_cache.py
├── pyproject.toml
├── ruff.toml
└── CLAUDE.md
```

---

## Prerequisites

- Python **3.11–3.13**
- A sibling checkout of [TabArena](https://github.com/autogluon/tabarena) at `../tabarena/`. Pin the commit you used:
  ```bash
  git -C ../tabarena rev-parse HEAD
  ```
- Optional: SLURM, if you want to use `scripts/warm_cache.sh` to pre-populate the cache on a cluster.

---

## Installation

There are two supported paths. **The recommended path reuses the TabArena uv-managed environment**, since the paper notebooks need TabPFN/PyTorch/AutoGluon and those are already installed there.

### Option A — Recommended: shared `tabarena/.venv`

```bash
# 1. Make sure the TabArena venv exists (one-time)
cd ../tabarena && uv sync && cd -

# 2. Activate it
source ../tabarena/.venv/bin/activate

# 3. Editable-install this package + the extras you want
pip install -e ".[notebooks,predictive,dev]"

# Optional extras:
pip install -e ".[pymfe]"     # adds the pymfe meta-feature set
```

### Option B — Clean dedicated venv

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ../tabarena/tabarena            # TabArena as editable dep
pip install -e ".[notebooks,predictive,dev]"
```

This is heavier (TabPFN + PyTorch are large installs) but keeps `mfa` isolated from TabArena's other dependencies.

### Optional-extra groups

| Extra | Adds | Needed for |
|---|---|---|
| `notebooks` | matplotlib, seaborn, ipython, jupyterlab, nbconvert, python-dotenv | All 5 notebooks |
| `predictive` | tabpfn, torch, xgboost | `02_mfa.ipynb`, `08_main_report_predictive_figures.ipynb` |
| `pymfe` | pymfe | Configs that enable the `pymfe` meta-feature set |
| `dev` | pytest, ruff | Running tests / linting |
| `all` | union of all of the above | Full setup |

---

## Secrets

`02_mfa.ipynb` and `08_main_report_predictive_figures.ipynb` call the TabPFN inference service and need an API token. Create a `.env` file in this directory (the `.gitignore` excludes it):

```
TABPFN_TOKEN=your-token-here
```

The notebooks load it via `python-dotenv`. Never commit `.env`.

---

## Reproducing the paper

### 1. Warm the analysis cache

The pipeline downloads task data from OpenML and TabArena HPO results from S3, then computes meta-features per split. This is slow on a cold cache (hours, parallelizable). Warm it once:

```bash
# Local (any machine, will use all cores by default)
python scripts/warm_cache.py --config configs/config_0.yaml

# SLURM cluster
sbatch scripts/warm_cache.sh                          # full run
sbatch scripts/warm_cache.sh --datasets qsar-biodeg   # smoke test on one dataset
```

Cache output lands in `./.mfa_cache/` and is content-hash keyed — re-running with the same config is instant. Repeat for each config you intend to analyse (typically all six for full paper reproduction).

### 2. Run the notebooks in order

| # | Notebook | Role |
|---|---|---|
| 1 | `01_mfa.ipynb` | Primary methodology + univariate dataset-level association analysis. Builds reduced meta-feature matrices, applies BH-FDR, reports robust associations under the predefined rule (BH-FDR `q < 0.05`, bootstrap sign consistency `>= 0.90`). Exports handoff matrices to `.mfa_cache/notebook_handoff/` for `02_mfa`. |
| 2 | `02_mfa.ipynb` | Predictive generalization analysis. Leave-one-dataset-out evaluation of ridge / shallow tree / XGBoost against a dummy mean baseline, on the matrices fixed by `01_mfa`. |
| 3 | `03_mfa.ipynb` | Multivariable sensitivity analysis. Checks that univariate signs survive joint adjustment for a small set of a-priori controls (`n_samples`, `n_features`, `n_classes`). |
| 4 | `08_main_report_predictive_figures.ipynb` | Generates the predictive-modelling figures used in the paper. |
| 5 | `09_main_report_tables.ipynb` | Generates the summary tables used in the paper. |

Outputs land in `figures/` and as inline notebook output (both gitignored).

### 3. Configs

Each YAML in `configs/` defines one pairwise comparison. They share the same shape (groups, comparisons, analysis settings, meta-feature selection, statistical settings, cache settings) and differ only in which model families they pit against each other.

| File | Comparison |
|---|---|
| `config_0.yaml` | mlp-based **vs** tree-based (NN vs GBDT) — the headline comparison |
| `config_1.yaml` | foundation-model family **vs** standard (transformer-based vs everything non-foundational) |
| `config_2.yaml` | TabICL v2 **vs** TabPFN v2.6 |
| `config_3.yaml` | RealTabPFN v2.5 **vs** TabPFN v2.6 |
| `config_4.yaml` | TabPFN old (V2_GPU) **vs** TabPFN v2.6 |
| `config_5.yaml` | TabICL old (GPU) **vs** TabICL v2 |

Edit a config and re-run; the content hash will produce a fresh cache directory automatically.

---

## Methodology in brief

For each configured comparison (`group_a` vs `group_b`), `run_analysis()` runs:

1. **Load and filter TabArena results** — by `method_subtype == analysis.method_variant`. Imputed rows (failed runs) are nulled and dropped from gap computation.
2. **Decode splits and normalize errors** — selection-time errors via `selection_error_column` (val), evaluation-time via `error_column` (test).
3. **Pairwise best-vs-best gaps per split** — `delta_norm = best_a_norm_error - best_b_norm_error`. Positive ⇒ `group_a` performs worse.
4. **Split-level meta-features** — `basic` always; `irregularity`, `redundancy`, `pymfe` opt-in.
5. **Join + aggregate** — merge meta-features and gaps on `(dataset, repeat, fold)`, then collapse to dataset means if `analysis.unit=dataset`.
6. **Univariate correlations** — Spearman or Pearson per predictor, with optional bootstrap CI.
7. **Multiple testing correction** — BH or Holm per comparison.
8. **Optional multivariate model** — OLS or ridge, only when exactly one comparison is configured.

Two non-obvious caveats:

- **Use `unit: dataset`** for inference. Folds within a dataset share training data, so `unit: fold` inflates statistical power; treat it as exploratory.
- **Imputation is non-random** (correlates with `n`, class imbalance, etc.). When many splits are dropped from a comparison, sanity-check on the both-real intersection.

---

## Development

```bash
pytest tests/ -v                       # full suite
pytest tests/test_pipeline.py -v       # one module
ruff check src/ tests/                 # lint
ruff format src/ tests/                # format
```

The package follows a `src/mfa/` setuptools layout. `pyproject.toml`'s `[tool.pytest.ini_options].pythonpath` resolves the sibling `tabarena/` checkout without an editable install.

---

## Reproducibility checklist

When reporting results, pin all of the following:

- TabArena commit: `git -C ../tabarena rev-parse HEAD`
- This repo's commit: `git rev-parse HEAD`
- The YAML config file used (committed under `configs/`)
- The `config_hash` field on the returned `AnalysisResult` (uniquely identifies the cache entry)
- Python version and the resolved package versions (e.g., `pip freeze > pinned-requirements.txt`)

---

## Citation

```bibtex
@inproceedings{mfa2026,
  title  = {Meta-Feature Analysis of Tabular Foundation Models},
  author = {TBD},
  year   = {2026},
  booktitle = {ICML 2026 Workshop on TBD},
}
```

(Final BibTeX will be added once the paper is accepted.)

---

## License

TBD — to be added before public release.

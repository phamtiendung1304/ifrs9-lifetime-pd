# Technical Documentation

## Module map

| Module | Responsibility |
|---|---|
| `src/data/simulate.py` | Synthetic loan master, monthly DPD panel, survival dataset construction |
| `src/data/preprocessing.py` | One-hot encoding, lifelines/scikit-survival input formatting, train/test split |
| `src/models/cox_model.py` | Cox PH fit, proportional-hazards assumption test, risk score / survival function extraction |
| `src/models/rsf_model.py` | RSF fit, grid-search tuning, permutation importance, risk score / survival function extraction |
| `src/models/evaluation.py` | C-index, Integrated Brier Score, time-dependent AUC, performance table |
| `src/models/ecl.py` | Survival function → marginal PD term structure → IFRS 9 staging → Expected Credit Loss |
| `src/visualization/plots.py` | Kaplan-Meier, correlation heatmap, dynamic AUC, PD term structure, feature importance plots |
| `src/utils/io.py` | Shared path constants and figure/table save helpers |

## Reproducibility

All random number generation flows through explicit `random_state` /
`np.random.seed` arguments, defaulting to `42`. Re-running notebooks 01→04 in
order with default arguments reproduces the results reported in the root
`README.md`.

## Dependency rationale

- `lifelines`: the de facto standard Python package for Cox PH and
  Kaplan-Meier estimation, with built-in Schoenfeld-residual PH testing.
- `scikit-survival`: provides `RandomSurvivalForest` plus the censoring-aware
  metrics (`concordance_index_censored`, `integrated_brier_score`,
  `cumulative_dynamic_auc`) not available in plain `scikit-learn`.

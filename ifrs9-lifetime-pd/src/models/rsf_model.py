"""
Random Survival Forest (RSF) wrapper for Lifetime PD estimation.

RSF is a non-parametric, ensemble tree-based survival model that
relaxes the proportional-hazards assumption: it does not require the
covariate effect on the hazard to be constant over time or to enter
the hazard multiplicatively, at the cost of reduced interpretability
relative to Cox PH.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, KFold
from sksurv.ensemble import RandomSurvivalForest


def fit_rsf(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_estimators: int = 100,
    min_samples_split: int = 10,
    min_samples_leaf: int = 5,
    max_features: str = "sqrt",
    random_state: int = 42,
) -> RandomSurvivalForest:
    """Fit a baseline Random Survival Forest with sensible defaults.

    Parameters
    ----------
    X_train, y_train
        Output of `train_test_split_survival`.

    Returns
    -------
    RandomSurvivalForest
        Fitted model.
    """
    rsf = RandomSurvivalForest(
        n_estimators=n_estimators,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        n_jobs=-1,
        random_state=random_state,
    )
    rsf.fit(X_train, y_train)
    return rsf


def tune_rsf(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    param_grid: dict[str, list[Any]] | None = None,
    cv_splits: int = 3,
    random_state: int = 42,
) -> GridSearchCV:
    """Hyperparameter-tune RSF via grid search with the model's native
    concordance-index scorer (RandomSurvivalForest.score).

    Parameters
    ----------
    param_grid : dict, optional
        Defaults to {'n_estimators': [50, 100, 200],
                      'max_depth': [5, 10, None],
                      'min_samples_leaf': [5, 10, 20]} if not provided.

    Returns
    -------
    GridSearchCV
        Fitted search object; `.best_estimator_` holds the tuned RSF.
    """
    if param_grid is None:
        param_grid = {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, None],
            "min_samples_leaf": [5, 10, 20],
        }

    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    grid = GridSearchCV(
        RandomSurvivalForest(n_jobs=-1, random_state=random_state),
        param_grid,
        cv=cv,
    )
    grid.fit(X_train, y_train)
    return grid


def compute_permutation_importance(
    model: RandomSurvivalForest,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Permutation importance (drop in C-index) for each covariate.

    Returns
    -------
    pd.DataFrame
        Single column 'Importance' indexed by feature name, sorted
        ascending (largest importance at the bottom, convenient for
        horizontal bar plots).
    """
    result = permutation_importance(
        model, X_test, y_test, n_repeats=n_repeats, random_state=random_state, n_jobs=-1
    )
    importances = pd.DataFrame(
        result.importances_mean, index=X_test.columns, columns=["Importance"]
    ).sort_values(by="Importance", ascending=True)
    return importances


def predict_survival_function(model: RandomSurvivalForest, X: pd.DataFrame, times):
    """Predicted survival probabilities S(t | x) at the given time grid.

    Returns
    -------
    np.ndarray
        Shape (n_obs, len(times)).
    """
    surv_funcs = model.predict_survival_function(X)
    return np.row_stack([fn(times) for fn in surv_funcs]).astype(np.float64)


def predict_risk_scores(model: RandomSurvivalForest, X: pd.DataFrame) -> np.ndarray:
    """Cumulative-risk scores used for ranking-based metrics."""
    return model.predict(X)

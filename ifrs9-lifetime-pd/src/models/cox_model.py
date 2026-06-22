"""
Cox Proportional Hazards model wrapper for Lifetime PD estimation.

The Cox PH model assumes a multiplicative, time-invariant effect of
covariates on the baseline hazard:

    h(t | x) = h0(t) * exp(beta' x)

This module wraps fitting, the proportional-hazards assumption test
(via Schoenfeld residuals, delegated to `lifelines`), and survival/
hazard-ratio extraction needed for the PD term-structure construction
in `src/models/ecl.py`.
"""

from __future__ import annotations

import pandas as pd
from lifelines import CoxPHFitter


def fit_cox_ph(df_model: pd.DataFrame) -> CoxPHFitter:
    """Fit a Cox Proportional Hazards model.

    Parameters
    ----------
    df_model : pd.DataFrame
        Model-ready frame containing `Time`, `Event`, and numeric/
        one-hot-encoded covariates.

    Returns
    -------
    CoxPHFitter
        Fitted lifelines CoxPHFitter instance.
    """
    cph = CoxPHFitter()
    cph.fit(df_model, duration_col="Time", event_col="Event")
    return cph


def check_proportional_hazards_assumption(
    cph: CoxPHFitter, df_model: pd.DataFrame, p_value_threshold: float = 0.05
):
    """Run lifelines' Schoenfeld-residual test of the PH assumption.

    Parameters
    ----------
    cph : CoxPHFitter
        Fitted model.
    df_model : pd.DataFrame
        Same frame used for fitting.
    p_value_threshold : float
        Significance threshold below which a covariate is flagged as
        violating proportional hazards.

    Returns
    -------
    The lifelines StatisticalResult / summary object from
    `check_assumptions` (printed plots are suppressed; pass
    show_plots=True at the call site in a notebook if visual
    diagnostics are required).
    """
    return cph.check_assumptions(
        df_model, p_value_threshold=p_value_threshold, show_plots=False
    )


def predict_risk_scores(cph: CoxPHFitter, X: pd.DataFrame):
    """Partial hazard (relative risk) scores, used for ranking-based metrics
    such as the concordance index and cumulative dynamic AUC."""
    return cph.predict_partial_hazard(X).values


def predict_survival_function(cph: CoxPHFitter, X: pd.DataFrame, times):
    """Predicted survival probabilities S(t | x) at the given time grid.

    Returns
    -------
    pd.DataFrame
        Rows indexed by `times`, columns indexed by observation.
    """
    return cph.predict_survival_function(X, times=times)

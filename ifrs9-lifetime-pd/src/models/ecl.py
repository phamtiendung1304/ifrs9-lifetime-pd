"""
PD Term Structure and IFRS 9 Expected Credit Loss (ECL) Framework.

This module bridges the survival-analysis output (S(t), the
probability of *not* having defaulted by month t) and the IFRS 9
credit-loss measurement framework, which requires:

1.  A Lifetime PD Term Structure: the marginal probability of default
    in each future period, conditional on survival to the start of
    that period.
2.  A 12-month PD and a Lifetime PD, used respectively for Stage 1
    and Stage 2/3 exposures under IFRS 9 (paragraph 5.5.17 and
    Appendix A definitions of 12-month and lifetime ECL).
3.  An Expected Credit Loss calculation:

        ECL = sum_t  PD(t) * LGD * EAD(t) / (1 + r)^t

    where PD(t) is the *marginal* (unconditional, period-t) default
    probability, LGD is the Loss Given Default, EAD(t) is the
    Exposure at Default at the start of period t, and r is the
    effective interest rate used for discounting (IFRS 9 paragraph
    5.5.17(a)).

Definitions
-----------
Survival function:      S(t) = P(T > t)
Marginal PD in period t: pd(t) = S(t-1) - S(t)
Cumulative (lifetime) PD up to horizon H: PD_lifetime(H) = 1 - S(H)
12-month PD: PD_12m = 1 - S(12)

Both the Cox PH and the Random Survival Forest produce an estimate of
S(t | x) for an individual loan with covariates x; this module is
model-agnostic and accepts either model's survival-function output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def survival_matrix_to_pd_term_structure(
    surv_matrix: np.ndarray, times: np.ndarray
) -> pd.DataFrame:
    """Convert a matrix of survival probabilities into a marginal PD term structure.

    Parameters
    ----------
    surv_matrix : np.ndarray, shape (n_obs, n_times)
        S(t | x) for each observation (rows) at each time in `times`
        (columns), as returned by `cox_model.predict_survival_function`
        (transposed to this orientation) or
        `rsf_model.predict_survival_function`.
    times : np.ndarray
        Time grid (months) corresponding to the columns of `surv_matrix`.
        Assumed sorted ascending; an implicit S(0) = 1 is prepended.

    Returns
    -------
    pd.DataFrame, shape (n_obs, n_times)
        Marginal PD(t) = S(t_{k-1}) - S(t_k) for each observation,
        columns labelled by `times`. Each row sums to 1 - S(t_last),
        i.e. the cumulative PD up to the final horizon.
    """
    s = np.column_stack([np.ones(surv_matrix.shape[0]), surv_matrix])
    pd_term = s[:, :-1] - s[:, 1:]
    pd_term = np.clip(pd_term, a_min=0.0, a_max=None)  # numerical noise guard
    return pd.DataFrame(pd_term, columns=[f"PD_t{int(t)}" for t in times])


def lifetime_pd(surv_matrix: np.ndarray) -> np.ndarray:
    """Cumulative (lifetime) PD at the final modelled horizon: 1 - S(T_max).

    Parameters
    ----------
    surv_matrix : np.ndarray, shape (n_obs, n_times)

    Returns
    -------
    np.ndarray, shape (n_obs,)
    """
    return 1.0 - surv_matrix[:, -1]


def twelve_month_pd(surv_matrix: np.ndarray, times: np.ndarray, horizon: int = 12) -> np.ndarray:
    """12-month PD: 1 - S(12), interpolated linearly if 12 is not an
    exact grid point in `times`.

    Used for Stage 1 exposures under IFRS 9, where only default events
    possible within the next 12 months are recognised.

    Parameters
    ----------
    surv_matrix : np.ndarray, shape (n_obs, n_times)
    times : np.ndarray, shape (n_times,)
    horizon : int
        Reporting horizon in months (12 for the standard 12-month PD).

    Returns
    -------
    np.ndarray, shape (n_obs,)
    """
    if horizon in times:
        idx = int(np.where(times == horizon)[0][0])
        s_h = surv_matrix[:, idx]
    else:
        s_h = np.array(
            [np.interp(horizon, times, surv_matrix[i, :]) for i in range(surv_matrix.shape[0])]
        )
    return 1.0 - s_h


def assign_ifrs9_stage(
    twelve_m_pd: np.ndarray,
    significant_increase_threshold: float | None = None,
    dpd_30_flag: np.ndarray | None = None,
) -> np.ndarray:
    """Heuristic IFRS 9 staging based on 12-month PD level and/or a
    30-days-past-due backstop.

    This is a simplified staging rule for research purposes. In
    practice, "significant increase in credit risk" (SICR, Stage 2
    trigger) is assessed relative to the PD estimated *at origination*
    for the same facility, not an absolute threshold; the absolute
    threshold below is a common simplification used when an
    origination-PD vintage curve is not available.

    Parameters
    ----------
    twelve_m_pd : np.ndarray
        12-month PD per loan.
    significant_increase_threshold : float, optional
        12-month PD above which a loan is moved to Stage 2 (absolute
        threshold simplification). Defaults to the 75th percentile of
        `twelve_m_pd` if not supplied.
    dpd_30_flag : np.ndarray of bool, optional
        Backstop indicator: loans currently 30+ days past due are
        always at least Stage 2 (IFRS 9 paragraph 5.5.11 rebuttable
        presumption).

    Returns
    -------
    np.ndarray of int
        1 = Stage 1 (12-month ECL), 2 = Stage 2 (lifetime ECL,
        performing), 3 is not assigned here (requires an explicit
        default flag, not just a PD level).
    """
    if significant_increase_threshold is None:
        significant_increase_threshold = float(np.percentile(twelve_m_pd, 75))

    stage = np.where(twelve_m_pd > significant_increase_threshold, 2, 1)

    if dpd_30_flag is not None:
        stage = np.where(dpd_30_flag, np.maximum(stage, 2), stage)

    return stage


def compute_ecl(
    pd_term_structure: pd.DataFrame,
    lgd: float,
    ead: float | np.ndarray,
    discount_rate: float = 0.0,
    stage: np.ndarray | None = None,
    horizon_12m_cols: int = 1,
) -> pd.DataFrame:
    """Compute 12-month and lifetime Expected Credit Loss per loan.

        ECL = sum_t  PD(t) * LGD * EAD(t) / (1 + r)^t

    Parameters
    ----------
    pd_term_structure : pd.DataFrame, shape (n_obs, n_periods)
        Marginal PD(t) per period, as returned by
        `survival_matrix_to_pd_term_structure`. Columns assumed
        ordered chronologically.
    lgd : float
        Loss Given Default, in [0, 1]. Assumed constant across periods
        and loans in this simplified framework; in production this
        would itself be a model (collateral-, product-, and
        vintage-dependent).
    ead : float or np.ndarray, shape (n_obs,)
        Exposure at Default. A scalar applies the same EAD to every
        loan and period (straight-line amortisation is not modelled);
        an array applies a loan-specific constant EAD.
    discount_rate : float
        Effective monthly discount rate r. Default 0.0 (undiscounted),
        appropriate for short tenors or as a simplifying assumption;
        set to the facility's EIR/12 for a monthly compounding
        approximation.
    stage : np.ndarray of int, optional
        IFRS 9 stage per loan (1, 2, or 3), as from `assign_ifrs9_stage`.
        If provided, Stage 1 loans use only the first
        `horizon_12m_cols` periods (12-month ECL); Stage 2/3 loans use
        the full term structure (lifetime ECL). If not provided, the
        lifetime ECL is returned for all loans.
    horizon_12m_cols : int
        Number of leading columns of `pd_term_structure` that
        correspond to the first 12 months (1 if each column already
        represents one full year-equivalent bucket; adjust if your
        term-structure grid is finer than annual).

    Returns
    -------
    pd.DataFrame
        Columns: ECL_12m, ECL_lifetime, ECL_final (the IFRS 9
        stage-dependent measurement actually recognised), and the
        Stage used, one row per loan.
    """
    n_periods = pd_term_structure.shape[1]
    discount_factors = np.array(
        [1.0 / ((1 + discount_rate) ** (t + 1)) for t in range(n_periods)]
    )

    weighted_pd = pd_term_structure.values * discount_factors  # shape (n_obs, n_periods)

    ecl_lifetime = weighted_pd.sum(axis=1) * lgd * ead
    ecl_12m = weighted_pd[:, :horizon_12m_cols].sum(axis=1) * lgd * ead

    result = pd.DataFrame(
        {
            "ECL_12m": ecl_12m,
            "ECL_lifetime": ecl_lifetime,
        }
    )

    if stage is not None:
        result["Stage"] = stage
        result["ECL_final"] = np.where(stage == 1, result["ECL_12m"], result["ECL_lifetime"])
    else:
        result["Stage"] = np.nan
        result["ECL_final"] = result["ECL_lifetime"]

    return result


def portfolio_ecl_summary(ecl_table: pd.DataFrame) -> pd.DataFrame:
    """Aggregate loan-level ECL into a portfolio-level summary by stage.

    Parameters
    ----------
    ecl_table : pd.DataFrame
        Output of `compute_ecl`, must contain `Stage` and `ECL_final`.

    Returns
    -------
    pd.DataFrame
        Count of loans, total ECL, and average ECL per loan, by stage.
    """
    summary = (
        ecl_table.groupby("Stage")["ECL_final"]
        .agg(["count", "sum", "mean"])
        .rename(columns={"count": "N_Loans", "sum": "Total_ECL", "mean": "Avg_ECL_per_Loan"})
    )
    summary.loc["Portfolio Total"] = [
        ecl_table.shape[0],
        ecl_table["ECL_final"].sum(),
        ecl_table["ECL_final"].mean(),
    ]
    return summary

"""
Survival-model evaluation metrics.

Per the project's methodological standard, only metrics appropriate
for censored time-to-event data are used:

- Concordance Index (C-index): rank-correlation between predicted risk
  and observed event ordering, the survival-analysis analogue of AUC.
- Integrated Brier Score (IBS): a proper, time-integrated calibration
  score that penalizes both discrimination and calibration error.
- Time-dependent (cumulative/dynamic) AUC: discrimination at specific
  horizons, important for assessing the PD term structure at each
  IFRS 9 reporting tenor.

Classification metrics (accuracy, precision, recall, F1) are
deliberately not used: they are not valid for right-censored data
without strong and typically unrealistic assumptions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sksurv.metrics import (
    concordance_index_censored,
    cumulative_dynamic_auc,
    integrated_brier_score,
)


def safe_evaluation_times(
    df_model: pd.DataFrame, y_test: np.ndarray, lower_pct: float = 20, upper_pct: float = 80, n_points: int = 8
) -> np.ndarray:
    """Choose a time grid for IBS/AUC evaluation that lies safely within
    both the training-time range and the test-set follow-up range.

    Using percentiles of the observed `Time` distribution (rather than
    fixed calendar points) avoids extrapolation past the data's
    support, which is the most common cause of numerical errors in
    `integrated_brier_score` / `cumulative_dynamic_auc`.
    """
    times = np.percentile(df_model["Time"], np.linspace(lower_pct, upper_pct, n_points))
    times = np.unique(times)  # percentiles can collide on coarse/discrete Time values
    test_min, test_max = y_test["Survival_in_months"].min(), y_test["Survival_in_months"].max()
    times = times[(times > test_min) & (times < test_max)]
    if len(times) < 2:
        times = np.unique(np.linspace(test_min + 1, test_max - 1, 5))
    return times


def compute_concordance_index(y_test: np.ndarray, risk_scores: np.ndarray) -> float:
    """C-index for a single model's risk scores on the test set."""
    return concordance_index_censored(
        y_test["Status"], y_test["Survival_in_months"], risk_scores
    )[0]


def compute_integrated_brier_score(
    y_train: np.ndarray, y_test: np.ndarray, surv_matrix: np.ndarray, times: np.ndarray
) -> float:
    """Integrated Brier Score over the supplied time grid."""
    return integrated_brier_score(y_train, y_test, surv_matrix, times)


def compute_cumulative_dynamic_auc(
    y_train: np.ndarray, y_test: np.ndarray, risk_scores: np.ndarray, times: np.ndarray
):
    """Time-dependent AUC values and their (weighted) mean.

    Returns
    -------
    (auc_values, mean_auc)
    """
    auc_values, mean_auc = cumulative_dynamic_auc(y_train, y_test, risk_scores, times)
    return auc_values, mean_auc


def build_performance_table(
    cindex_cox: float, cindex_rsf: float, ibs_cox: float, ibs_rsf: float
) -> pd.DataFrame:
    """Side-by-side comparison table for Cox PH vs RSF."""
    return pd.DataFrame(
        {
            "Chỉ số đánh giá": [
                "Concordance Index (C-index) ↑",
                "Integrated Brier Score (IBS) ↓",
            ],
            "Mô hình Cox PH": [cindex_cox, ibs_cox],
            "Mô hình Random Survival Forests (RSF)": [cindex_rsf, ibs_rsf],
        }
    )

"""
Plotting utilities for EDA, model diagnostics, and IFRS 9 outputs.

All functions return the created matplotlib Figure/Axes so notebooks
can further customise or save them via `src.utils.io.save_figure`.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter


def plot_kaplan_meier(
    durations: pd.Series, events: pd.Series, by: pd.Series | None = None, title: str = "Kaplan-Meier Survival Curve"
):
    """Kaplan-Meier survival curve, optionally stratified by a grouping variable.

    Parameters
    ----------
    durations, events : pd.Series
        Time and Event columns of the survival dataset.
    by : pd.Series, optional
        Grouping variable (e.g. LoaiSanPham) to plot separate curves
        for each level.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    kmf = KaplanMeierFitter()

    if by is None:
        kmf.fit(durations, event_observed=events, label="Toàn bộ danh mục")
        kmf.plot_survival_function(ax=ax)
    else:
        for level in by.unique():
            mask = by == level
            kmf.fit(durations[mask], event_observed=events[mask], label=str(level))
            kmf.plot_survival_function(ax=ax)

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Kỳ hạn theo dõi khoản vay (Tháng)")
    ax.set_ylabel("Xác suất chưa vỡ nợ S(t)")
    ax.grid(True, linestyle=":", alpha=0.6)
    return fig, ax


def plot_correlation_heatmap(df: pd.DataFrame, title: str = "Correlation Heatmap"):
    """Correlation heatmap for the numeric covariates of the survival dataset."""
    corr = df.select_dtypes(include=[np.number]).corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    return fig, ax


def plot_dynamic_auc_comparison(
    times: np.ndarray, auc_cox: np.ndarray, mean_auc_cox: float, auc_rsf: np.ndarray, mean_auc_rsf: float
):
    """Cumulative dynamic AUC comparison between Cox PH and RSF."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(times, auc_cox, marker="o", linestyle="--", color="crimson", label=f"Cox PH (Mean AUC = {mean_auc_cox:.3f})")
    ax.plot(times, auc_rsf, marker="s", linestyle="-", color="navy", label=f"Random Survival Forests (Mean AUC = {mean_auc_rsf:.3f})")
    ax.set_xlabel("Kỳ hạn theo dõi khoản vay (Tháng)", fontsize=12)
    ax.set_ylabel("Diện tích dưới đường cong (AUC)", fontsize=12)
    ax.set_title("So sánh Cumulative Dynamic AUC giữa Cox PH và RSF", fontsize=14, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=11)
    ax.set_ylim(0.4, 1.0)
    return fig, ax


def plot_pd_term_structure(pd_term_structure: pd.DataFrame, sample_loans: list[int] | None = None, title: str = "Lifetime PD Term Structure"):
    """Plot marginal PD(t) curves for a sample of loans (or the portfolio average)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(pd_term_structure.shape[1])
    labels = pd_term_structure.columns

    if sample_loans is None:
        ax.plot(x, pd_term_structure.mean(axis=0), marker="o", color="darkorange", linewidth=2, label="Trung bình danh mục")
    else:
        for i in sample_loans:
            ax.plot(x, pd_term_structure.iloc[i, :], marker="o", alpha=0.7, label=f"Khoản vay #{i}")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel("Kỳ hạn (mốc thời gian)")
    ax.set_ylabel("Xác suất vỡ nợ biên (Marginal PD)")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_feature_importance(importances: pd.DataFrame, title: str = "Feature Importance"):
    """Horizontal bar chart of permutation importance (or any single-column importance frame)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    importances.plot(kind="barh", legend=False, color="teal", ax=ax)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Mức độ sụt giảm C-index khi biến bị xáo trộn")
    ax.grid(axis="x", linestyle="--", alpha=0.7)
    fig.tight_layout()
    return fig, ax

"""
Synthetic consumer-loan data simulation for Lifetime PD research.

This module generates a synthetic monthly-performance panel for a
consumer-lending portfolio and derives a survival-analysis-ready
dataset (Time, Event) following the standard credit-risk definition
of default: 90+ Days Past Due (DPD >= 90), consistent with the
Basel / IFRS 9 default convention.

The data-generating process is a Weibull proportional-hazards model
calibrated on three observable covariates (income, credit score,
product type), which is the same family of process assumed by the
Cox Proportional Hazards estimator used downstream. This is a
deliberate modelling choice for research purposes: it lets us treat
Cox PH as the "correctly specified" baseline and study how a
non-parametric, assumption-free learner (Random Survival Forests)
performs when the true process is(is not) of that form.

All functions are deterministic given a random seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_DPD_THRESHOLD = 90  # Basel/IFRS 9 default trigger: 90+ days past due


def simulate_loan_master(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """Simulate loan-level demographic and origination characteristics.

    Parameters
    ----------
    n_samples : int
        Number of consumer loans to simulate.
    random_state : int
        Seed for NumPy's global RNG, to guarantee reproducibility.

    Returns
    -------
    pd.DataFrame
        One row per loan with columns:
        ID_KhoanVay, Tuoi, ThuNhap, DiemTinDung, KyHan, LoaiSanPham.
    """
    np.random.seed(random_state)

    loan_ids = [f"HĐ_{i:04d}" for i in range(1, n_samples + 1)]
    tuoi = np.random.randint(20, 60, size=n_samples)
    thu_nhap = np.round(np.random.gamma(shape=5, scale=3, size=n_samples) + 5, 1)
    diem_tin_dung = np.random.randint(400, 850, size=n_samples)
    ky_han = np.random.choice([12, 24, 36], size=n_samples, p=[0.3, 0.5, 0.2])
    loai_san_pham = np.random.choice(
        ["Vay_Tien_Mat", "Vay_Mua_Xe", "Vay_Tra_Gop"],
        size=n_samples,
        p=[0.5, 0.2, 0.3],
    )

    return pd.DataFrame(
        {
            "ID_KhoanVay": loan_ids,
            "Tuoi": tuoi,
            "ThuNhap": thu_nhap,
            "DiemTinDung": diem_tin_dung,
            "KyHan": ky_han,
            "LoaiSanPham": loai_san_pham,
        }
    )


def assign_theoretical_default_time(
    df_master: pd.DataFrame, shape_p: float = 1.5
) -> pd.DataFrame:
    """Assign a latent (theoretical) default time via a Weibull AFT process.

    A linear risk index is built from income, credit score, age, and
    product type, then mapped to a Weibull-distributed default time
    using inverse-CDF sampling. Higher risk -> shorter time-to-default.

    Parameters
    ----------
    df_master : pd.DataFrame
        Output of `simulate_loan_master`.
    shape_p : float
        Weibull shape parameter. shape_p > 1 implies hazard increasing
        over the loan's life (consistent with seasoning effects
        commonly observed in consumer-loan portfolios).

    Returns
    -------
    pd.DataFrame
        `df_master` with an added integer column
        `Thang_Vo_No_Ly_Thuyet` (theoretical month of default).
    """
    df = df_master.copy()

    risk_score = (
        -0.05 * df["ThuNhap"]
        - 0.01 * df["DiemTinDung"]
        + 0.02 * df["Tuoi"]
        + (df["LoaiSanPham"] == "Vay_Tien_Mat").astype(int) * 0.5
    )

    lambda_i = np.exp(-risk_score / 2)
    theoretical_time = lambda_i * (
        -np.log(np.random.uniform(0, 1, len(df)))
    ) ** (1 / shape_p)

    df["Thang_Vo_No_Ly_Thuyet"] = np.ceil(theoretical_time).astype(int)
    return df


def simulate_monthly_performance(df_master: pd.DataFrame) -> pd.DataFrame:
    """Simulate a monthly Days-Past-Due (DPD) performance log per loan.

    For each loan, generates one row per observed month up to the
    earlier of (a) its theoretical default month or (b) its contractual
    term (KyHan). DPD escalates in the final two months before default
    to mimic a realistic delinquency-roll pattern; otherwise DPD is
    drawn from a benign distribution.

    Parameters
    ----------
    df_master : pd.DataFrame
        Output of `assign_theoretical_default_time`, must contain
        `KyHan` and `Thang_Vo_No_Ly_Thuyet`.

    Returns
    -------
    pd.DataFrame
        Monthly panel with columns: ID_KhoanVay, Thang_Thu, DPD.
    """
    monthly_records = []

    for _, row in df_master.iterrows():
        vid = row["ID_KhoanVay"]
        k_han = row["KyHan"]
        v_no_thang = row["Thang_Vo_No_Ly_Thuyet"]

        is_defaulted = v_no_thang <= k_han
        thang_quan_sat = v_no_thang if is_defaulted else k_han

        for t in range(1, thang_quan_sat + 1):
            if is_defaulted and t == v_no_thang:
                dpd = np.random.randint(90, 120)
            elif is_defaulted and t == v_no_thang - 1:
                dpd = np.random.randint(30, 60)
            else:
                dpd = np.random.choice([0, 5, 15, 30], p=[0.85, 0.08, 0.05, 0.02])

            monthly_records.append({"ID_KhoanVay": vid, "Thang_Thu": t, "DPD": dpd})

    return pd.DataFrame(monthly_records)


def build_survival_dataset(
    df_master: pd.DataFrame,
    df_monthly: pd.DataFrame,
    dpd_threshold: int = DEFAULT_DPD_THRESHOLD,
) -> pd.DataFrame:
    """Convert a monthly DPD panel into a survival-analysis dataset.

    Default (Event = 1) is triggered the first month DPD crosses the
    regulatory threshold (default 90 days). Loans that never cross the
    threshold are right-censored at their last observed month
    (Event = 0), which is the standard treatment for survival data
    built from a fixed-term performance window.

    Parameters
    ----------
    df_master : pd.DataFrame
        Loan-level demographic table (must contain the feature columns
        to be carried into the final dataset).
    df_monthly : pd.DataFrame
        Output of `simulate_monthly_performance`.
    dpd_threshold : int
        DPD value at or above which a loan is classified as defaulted.

    Returns
    -------
    pd.DataFrame
        One row per loan with columns:
        ID_KhoanVay, Time, Event, Tuoi, ThuNhap, DiemTinDung, KyHan,
        LoaiSanPham.
    """
    df_default_check = (
        df_monthly[df_monthly["DPD"] >= dpd_threshold]
        .groupby("ID_KhoanVay")
        .first()
        .reset_index()[["ID_KhoanVay", "Thang_Thu"]]
        .rename(columns={"Thang_Thu": "Thang_Vo_No_ThucTe"})
    )

    df_max_time = (
        df_monthly.groupby("ID_KhoanVay")["Thang_Thu"]
        .max()
        .reset_index()
        .rename(columns={"Thang_Thu": "Thang_Cuoi_Cung"})
    )

    df_target = pd.merge(df_max_time, df_default_check, on="ID_KhoanVay", how="left")
    df_target["Event"] = np.where(df_target["Thang_Vo_No_ThucTe"].notna(), 1, 0)
    df_target["Time"] = np.where(
        df_target["Event"] == 1,
        df_target["Thang_Vo_No_ThucTe"],
        df_target["Thang_Cuoi_Cung"],
    )

    df_final = pd.merge(
        df_target[["ID_KhoanVay", "Time", "Event"]],
        df_master[["ID_KhoanVay", "Tuoi", "ThuNhap", "DiemTinDung", "KyHan", "LoaiSanPham"]],
        on="ID_KhoanVay",
    )
    return df_final


def generate_full_dataset(
    n_samples: int = 1000, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """End-to-end synthetic data pipeline: master -> monthly panel -> survival dataset.

    Returns
    -------
    tuple of (df_master, df_monthly, df_survival)
    """
    df_master = simulate_loan_master(n_samples=n_samples, random_state=random_state)
    df_master = assign_theoretical_default_time(df_master)
    df_monthly = simulate_monthly_performance(df_master)
    df_survival = build_survival_dataset(df_master, df_monthly)
    return df_master, df_monthly, df_survival

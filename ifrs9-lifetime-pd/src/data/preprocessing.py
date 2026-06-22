"""
Preprocessing utilities to convert the raw survival dataset into the
two input formats required downstream:

1. A `lifelines`-compatible DataFrame (one-hot encoded, numeric) for
   the Cox Proportional Hazards model.
2. A `scikit-survival`-compatible (X, y_structured) pair, where y is a
   structured NumPy array with fields ('Status', 'Survival_in_months'),
   for the Random Survival Forest model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def prepare_model_frame(df_survival: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categoricals and cast booleans to int for modeling.

    Parameters
    ----------
    df_survival : pd.DataFrame
        Output of `build_survival_dataset` (must contain ID_KhoanVay,
        Time, Event, and feature columns including LoaiSanPham).

    Returns
    -------
    pd.DataFrame
        Model-ready frame without the loan ID column.
    """
    df_model = df_survival.drop(columns=["ID_KhoanVay"])
    df_model = pd.get_dummies(df_model, columns=["LoaiSanPham"], drop_first=True)

    for col in df_model.columns:
        if df_model[col].dtype == "bool":
            df_model[col] = df_model[col].astype(int)

    return df_model


def to_structured_survival_target(df_model: pd.DataFrame) -> np.ndarray:
    """Build a scikit-survival structured target array from Event/Time columns.

    Parameters
    ----------
    df_model : pd.DataFrame
        Must contain `Event` (0/1) and `Time` (numeric) columns.

    Returns
    -------
    np.ndarray
        Structured array with dtype [('Status', '?'), ('Survival_in_months', '<f8')].
    """
    return np.array(
        list(zip(df_model["Event"].astype(bool), df_model["Time"].astype(float))),
        dtype=[("Status", "?"), ("Survival_in_months", "<f8")],
    )


def train_test_split_survival(
    df_model: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
):
    """Split features/target into train and test sets for survival modeling.

    Returns
    -------
    X_train, X_test, y_train, y_test
        y_train/y_test are scikit-survival structured arrays.
    """
    X = df_model.drop(columns=["Time", "Event"])
    y_structured = to_structured_survival_target(df_model)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_structured, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test

"""Small I/O helpers shared across notebooks."""

from __future__ import annotations

from pathlib import Path

import matplotlib.figure
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS_FIGURES = PROJECT_ROOT / "outputs" / "figures"
OUTPUTS_TABLES = PROJECT_ROOT / "outputs" / "tables"
OUTPUTS_PREDICTIONS = PROJECT_ROOT / "outputs" / "predictions"


def save_figure(fig: matplotlib.figure.Figure, name: str, dpi: int = 150) -> Path:
    """Save a matplotlib figure into outputs/figures/<name>.png."""
    OUTPUTS_FIGURES.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS_FIGURES / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def save_table(df: pd.DataFrame, name: str) -> Path:
    """Save a DataFrame into outputs/tables/<name>.csv."""
    OUTPUTS_TABLES.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS_TABLES / f"{name}.csv"
    df.to_csv(path, index=False)
    return path

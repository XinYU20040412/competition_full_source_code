from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from .constants import DEFAULT_DATA_PATH, DEFAULT_SHEET, FEATURE_COLUMNS, RAW_DATA_START_ROW, TARGET_COLUMN


CANONICAL_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


def load_dataset(
    data_path: Optional[Path] = None,
    sheet_name: str = DEFAULT_SHEET,
    start_row: int = RAW_DATA_START_ROW,
) -> pd.DataFrame:
    """Load and clean experimental data from the original Excel file."""
    file_path = Path(data_path) if data_path else DEFAULT_DATA_PATH
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    raw = pd.read_excel(file_path, sheet_name=sheet_name, header=None)
    subset = raw.iloc[start_row:, 1:5].copy()
    subset.columns = CANONICAL_COLUMNS

    clean = subset.apply(pd.to_numeric, errors="coerce").dropna(how="any")
    clean = clean.reset_index(drop=True)
    return clean


def save_dataframe(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

"""Shared data checks and loading helpers for project notebooks."""

from pathlib import Path
import subprocess
import sys
from collections.abc import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DOWNLOADER = PROJECT_ROOT / "src" / "00_download_data.py"
SOURCE_FILES = {
    "train": "train.csv",
    "test": "test.csv",
    "stores": "stores.csv",
    "oil": "oil.csv",
    "holidays_events": "holidays_events.csv",
    "transactions": "transactions.csv",
}
DATE_TABLES = {"train", "test", "oil", "holidays_events", "transactions"}


def ensure_source_data() -> Path:
    """Report source-data availability and download required files if missing."""
    data_dir = RAW_DATA_DIR
    missing = [
        filename
        for filename in SOURCE_FILES.values()
        if not (data_dir / filename).is_file()
    ]
    if missing:
        print(f"Missing {', '.join(missing)}; running the Kaggle downloader.")
        subprocess.run(
            [sys.executable, str(DOWNLOADER)],
            cwd=PROJECT_ROOT,
            check=True,
        )
        missing = [
            filename
            for filename in SOURCE_FILES.values()
            if not (data_dir / filename).is_file()
        ]
    else:
        print("All six required source CSVs are available in data/raw.")

    if missing:
        raise FileNotFoundError(
            f"data download completed, but these files are still missing from "
            f"data/raw: {', '.join(missing)}"
        )
    return data_dir


def load_source_tables(
    names: Iterable[str],
) -> dict[str, pd.DataFrame]:
    """Load selected competition CSVs after checking all source files exist."""
    data_dir = ensure_source_data()
    tables: dict[str, pd.DataFrame] = {}
    for name in names:
        if name not in SOURCE_FILES:
            raise ValueError(f"unknown source table: {name}")
        parse_dates = ["date"] if name in DATE_TABLES else None
        tables[name] = pd.read_csv(
            data_dir / SOURCE_FILES[name],
            parse_dates=parse_dates,
        )
    return tables

"""Download and extract the Favorita competition data with the Kaggle CLI."""

from pathlib import Path
import subprocess
import sys


COMPETITION = "store-sales-time-series-forecasting"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
REQUIRED_FILES = (
    "train.csv",
    "test.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
)


def missing_source_files(data_dir: Path = DATA_DIR) -> list[str]:
    """Return required source files that are not present."""
    return [filename for filename in REQUIRED_FILES if not (data_dir / filename).is_file()]


def download_data(data_dir: Path = DATA_DIR) -> None:
    """Download and extract the competition files if any are missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    missing = missing_source_files(data_dir)
    if not missing:
        print(f"All required source files are already present in {data_dir}.")
        return

    print(f"Missing {', '.join(missing)}; downloading competition data.")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "kaggle",
            "competitions",
            "download",
            COMPETITION,
            "-p",
            str(data_dir),
            "--unzip",
        ],
        check=True,
    )

    missing = missing_source_files(data_dir)
    if missing:
        raise FileNotFoundError(
            f"Kaggle download finished, but required files are still missing from "
            f"{data_dir}: {', '.join(missing)}."
        )
    print(f"Downloaded all required source files to {data_dir}.")


def main() -> None:
    """Run the data download step."""
    download_data()


if __name__ == "__main__":
    main()

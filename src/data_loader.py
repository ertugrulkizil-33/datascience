"""Dataset download and raw CSV loading utilities."""

import io
import urllib.request
import zipfile

import pandas as pd

from src import config


def download_dataset(force: bool = False) -> None:
    """Download and extract Diabetes 130-US Hospitals from UCI.

    Parameters
    ----------
    force : bool
        If True, re-download even when the CSV already exists locally.
    """
    if config.RAW_CSV_PATH.exists() and not force:
        print(f"Dataset already exists: {config.RAW_CSV_PATH}")
        return

    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading: {config.DATASET_URL}")
    with urllib.request.urlopen(config.DATASET_URL) as response:
        payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(config.RAW_DATA_DIR)
    print(f"Extracted to: {config.RAW_DATA_DIR}")


def load_raw_data() -> pd.DataFrame:
    """Load raw CSV with domain-aware missing value handling.

    ``keep_default_na=False`` is mandatory: pandas treats 'None' as NaN by
    default, whereas here 'None' is a valid clinical category ("test not
    performed"). Only '?' is parsed as missing.
    """
    if not config.RAW_CSV_PATH.exists():
        download_dataset()

    return pd.read_csv(
        config.RAW_CSV_PATH,
        na_values=config.NA_VALUES,
        keep_default_na=False,
        low_memory=False,
    )


def add_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """Encode '<30' day readmission as 1 and all other outcomes as 0."""
    df = df.copy()
    df[config.TARGET] = (
        df[config.TARGET_RAW] == config.POSITIVE_LABEL
    ).astype(int)
    return df


if __name__ == "__main__":
    download_dataset()
